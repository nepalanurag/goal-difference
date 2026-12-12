"""Fit: per-league Dixon-Coles + ML models with recency weighting.

Two models per league:
  Statistical  Dixon-Coles per league: team attack/defense strengths, home
               advantage, low-score correction rho, and time-decay xi, all
               fit by weighted MLE (L-BFGS-B, mean-zero identifiability
               constraints). 1X2 comes from a 10x10 scoreline grid with the
               tau correction on the 0-0, 1-0, 0-1, 1-1 cells. The old
               PoissonRegressor GLM stays as a fallback if DC fails to
               converge.
  ML           XGBoost vs LightGBM vs regularized multinomial ridge on the
               odds-free lagged features; the better walk-forward log-loss on
               the active (full or PAM) feature set wins per league and is
               reported as "ML".
  Ensemble     Causal OOF logarithmic opinion pool + temperature/bias calibrator
               softmax(w_dc * log(p_dc) + w_ml * log(p_ml) + b), with the DC
               scoreline grid reshaped to those marginals so the Poisson score
               structure survives the blend.

Every refresh refits on the full history with exponential recency weights,
so the model tracks form instead of going stale.
Walk-forward (TimeSeriesSplit) scores DC vs XGB vs LightGBM vs ensemble vs
a naive historical-rates baseline vs de-vigged market odds on log loss,
Brier, RPS and accuracy; all are reported honestly on the track-record
page. A calibration table (predicted deciles vs observed rates) is saved
per league.

Saves data/params_{league}.json (DC params, fit date, data hash,
walk-forward table), data/calibration_{league}.json, and model artifacts
under data/models/.

Usage: python -m etl.fit [--leagues ...] [--skip-walkforward]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import date, datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, softmax
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor, RidgeCV
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import storage
from .config import settings
from .features import feature_columns, feature_logic_version
from .logging_setup import get_logger

log = get_logger(__name__)


def _ml_n_jobs() -> int:
    """Threads per ML model. fit runs leagues in parallel processes, so
    each model must stay single-threaded there or 4 workers x 4 threads
    thrash a 4-core runner and walk-forward takes tens of minutes.
    pam_select is sequential and keeps the default 4."""
    try:
        return max(1, int(os.environ.get("GOALDIFF_ML_N_JOBS", "4")))
    except ValueError:
        return 4

LABELS = [0, 1, 2]  # away, draw, home
EPS = 1e-6

# Legacy linear-pool weights (kept for 2-arg blend_ensemble backward compat).
ENSEMBLE_W_ML = 0.6
ENSEMBLE_W_DC = 0.4

DC_L2 = 0.08
LOG_POOL_REG_W = 0.02
LOG_POOL_REG_B = 2.5
COVID_START = "2020-05-01"
COVID_END = "2021-06-30"
RED_CARD_LIKELIHOOD_WEIGHT = 0.5
RIDGE_C_CANDIDATES = (0.001, 0.003, 0.006, 0.015)
ORDINAL_L2 = 80.0


def brier_score_3(y: np.ndarray, p: np.ndarray) -> float:
    """Multiclass Brier: mean over matches of the squared error summed over
    the 3 one-hot outcomes (uniform baseline 2/3, matching the literature)."""
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def ranked_probability_score(y: np.ndarray, p: np.ndarray) -> float:
    """RPS for ordinal outcomes away < draw < home."""
    cdf_p = np.cumsum(p, axis=1)[:, :2]
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    cdf_o = np.cumsum(oh, axis=1)[:, :2]
    return float(0.5 * np.mean(np.sum((cdf_p - cdf_o) ** 2, axis=1)))


def recency_weights(dates: pd.Series) -> np.ndarray:
    """Exponential decay weights: half-life = settings.recency_half_life_days."""
    last = pd.to_datetime(dates).max()
    days_ago = (last - pd.to_datetime(dates)).dt.total_seconds() / 86400.0
    return 0.5 ** (days_ago / settings.recency_half_life_days)


def scoreline_to_1x2(lh: float, la: float) -> tuple[float, float, float]:
    """Bivariate Poisson scoreline matrix -> (p_away, p_draw, p_home)."""
    lh, la = max(float(lh), EPS), max(float(la), EPS)
    pa = pd_ = ph = 0.0
    for h in range(10):
        pmf_h = poisson.pmf(h, lh)
        for a in range(10):
            p = pmf_h * poisson.pmf(a, la)
            if h > a:
                ph += p
            elif h == a:
                pd_ += p
            else:
                pa += p
    tot = pa + pd_ + ph
    return pa / tot, pd_ / tot, ph / tot


# ----------------------------------------------------------------------------
# Dixon-Coles, fit per league by weighted MLE.
# ----------------------------------------------------------------------------
DC_GRID_SIZE = 10


# xi candidates: half-lives ~1386 / 693 / 385 / 231 / 139 days.
DC_XI_CANDIDATES = (0.0005, 0.001, 0.0018, 0.003, 0.005)


def _normalize_probs(p: np.ndarray) -> np.ndarray:
    """Clip and row-normalize probability matrix (or 1D vector)."""
    arr = np.asarray(p, dtype=float)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr.reshape(1, -1)
    arr = np.clip(arr, EPS, 1.0 - EPS)
    arr = arr / arr.sum(axis=1, keepdims=True)
    return arr[0] if was_1d else arr


def fit_dixon_coles(homes: list[str], aways: list[str],
                    hg: np.ndarray, ag: np.ndarray,
                    dates: pd.Series, xi: float,
                    l2: float = DC_L2,
                    has_red: np.ndarray | None = None,
                    include_covid: bool = True,
                    use_tau: bool = True) -> dict | None:
    """Weighted MLE of per-league DC params with time-decay xi, COVID dummy,
    red-card down-weighting (0.5x), and staleness/small-sample L2 shrinkage.

    Returns the params dict, or None when the optimizer fails.
    """
    teams = sorted(set(homes) | set(aways))
    if not teams or len(hg) == 0:
        return None
    tix = {t: i for i, t in enumerate(teams)}
    hi = np.array([tix[t] for t in homes])
    ai = np.array([tix[t] for t in aways])
    hg = np.asarray(hg, dtype=float)
    ag = np.asarray(ag, dtype=float)
    dts = pd.to_datetime(dates)
    max_dt = dts.max()
    days_ago = (max_dt - dts).dt.total_seconds().to_numpy() / 86400.0
    n = len(teams)

    w_raw = np.exp(-xi * days_ago)
    if has_red is not None:
        red_arr = np.asarray(has_red, dtype=float) > 0.0
        w_raw = w_raw * np.where(red_arr, RED_CARD_LIKELIHOOD_WEIGHT, 1.0)
    w_mean = float(w_raw.mean())
    w = (w_raw / w_mean) if w_mean > 0 else np.ones_like(w_raw)

    # Effective weighted matches and last-seen recency per team (for shrinkage & MC SE).
    eff_raw = np.zeros(n, dtype=float)
    np.add.at(eff_raw, hi, w_raw)
    np.add.at(eff_raw, ai, w_raw)
    last_dt_map: dict[str, pd.Timestamp] = {}
    for t_h, t_a, dt_v in zip(homes, aways, dts):
        if t_h not in last_dt_map or dt_v > last_dt_map[t_h]:
            last_dt_map[t_h] = dt_v
        if t_a not in last_dt_map or dt_v > last_dt_map[t_a]:
            last_dt_map[t_a] = dt_v
    years_stale = np.array([
        max(0.0, ((max_dt - last_dt_map[t]).days / 365.25) - 1.0)
        for t in teams
    ], dtype=float)
    team_l2_scale = (
        (1.0 + 0.5 * np.minimum(years_stale, 4.0))
        * np.clip(10.0 / np.maximum(eff_raw, 2.0), 1.0, 2.5)
    )

    covid_mask = ((dts >= COVID_START) & (dts <= COVID_END)).to_numpy()
    use_covid = bool(include_covid and covid_mask.any() and (~covid_mask).any())
    covid_f = covid_mask.astype(float)

    m00 = (hg == 0) & (ag == 0)
    m10 = (hg == 1) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m11 = (hg == 1) & (ag == 1)
    pois_h = gammaln(hg + 1.0)
    pois_a = gammaln(ag + 1.0)
    off = 3 if use_covid else 2

    def _weighted_ll(theta: np.ndarray) -> np.ndarray:
        ha, rho = theta[0], theta[1]
        ha_vec = ha + (theta[2] * covid_f if use_covid else 0.0)
        att, dfn = theta[off:off + n], theta[off + n:off + 2 * n]
        lh = np.exp(ha_vec + att[hi] - dfn[ai])
        la = np.exp(att[ai] - dfn[hi])
        if use_tau:
            tau = np.ones_like(hg)
            tau[m00] = 1.0 - lh[m00] * la[m00] * rho
            tau[m10] = 1.0 + la[m10] * rho
            tau[m01] = 1.0 + lh[m01] * rho
            tau[m11] = 1.0 - rho
            tau = np.clip(tau, 1e-9, None)
            tau_ll = np.log(tau)
        else:
            tau_ll = 0.0
        return (hg * np.log(np.clip(lh, EPS, None)) - lh - pois_h
                + ag * np.log(np.clip(la, EPS, None)) - la - pois_a
                + tau_ll)

    def nll(theta: np.ndarray) -> float:
        att, dfn = theta[off:off + n], theta[off + n:off + 2 * n]
        pen = 0.5 * l2 * float(
            np.mean(team_l2_scale * (att ** 2))
            + np.mean(team_l2_scale * (dfn ** 2))
        )
        if use_covid:
            pen += 0.5 * 0.05 * float(theta[2] ** 2)
        return float(-np.mean(w * _weighted_ll(theta))) + pen

    x0 = np.zeros(off + 2 * n)
    x0[0] = 0.2
    x0[1] = -0.05 if use_tau else 0.0
    rho_bounds = (-0.15, 0.15) if use_tau else (0.0, 0.0)
    bounds = [(-1.0, 1.0), rho_bounds]
    if use_covid:
        bounds.append((-1.0, 1.0))
    bounds.extend([(-2.5, 2.5)] * (2 * n))
    try:
        res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 500})
    except Exception:
        return None
    if not res.success or not np.isfinite(res.fun):
        return None

    raw_att, raw_dfn = res.x[off:off + n], res.x[off + n:off + 2 * n]
    ma, md = float(raw_att.mean()), float(raw_dfn.mean())
    att_dict = {t: float(v) for t, v in zip(teams, raw_att - ma)}
    dfn_dict = {t: float(v) for t, v in zip(teams, raw_dfn - md)}
    active_teams = [t for t in teams if (max_dt - last_dt_map[t]).days <= 400]
    prior_pool = active_teams if len(active_teams) >= 4 else teams
    prior_att = float(np.quantile([att_dict[t] for t in prior_pool], 0.25))
    prior_dfn = float(np.quantile([dfn_dict[t] for t in prior_pool], 0.25))
    return {
        "teams": teams,
        "attack": att_dict,
        "defense": dfn_dict,
        "base": float(ma - md),
        "home_adv": float(res.x[0]),
        "covid_ha": float(res.x[2]) if use_covid else 0.0,
        "rho": float(res.x[1]),
        "xi": float(xi),
        "l2": float(l2),
        "prior_attack": prior_att,
        "prior_defense": prior_dfn,
        "eff_matches": {t: float(v) for t, v in zip(teams, eff_raw)},
        "neg_loglik": float(-np.sum(w * _weighted_ll(res.x))),
        "n_matches": int(len(hg)),
    }


def select_dc_xi(df: pd.DataFrame,
                 candidates: tuple[float, ...] = DC_XI_CANDIDATES,
                 n_splits: int = 3) -> float:
    """Pick time-decay xi on `df` via inner TimeSeriesSplit DC log-loss."""
    if len(df) < 60:
        return 0.0018
    eff_splits = min(n_splits, max(2, len(df) // 40))
    y = df["result"].to_numpy()
    tscv = TimeSeriesSplit(n_splits=eff_splits)
    scores: dict[float, list[float]] = {xi: [] for xi in candidates}
    for tr, te in tscv.split(df):
        for xi in candidates:
            m = DixonColesModel()
            if m.fit(df.iloc[tr], xi=xi):
                p = _normalize_probs(m.predict_proba(df.iloc[te]))
                scores[xi].append(log_loss(y[te], p, labels=LABELS))
    mean = {xi: float(np.mean(v)) for xi, v in scores.items() if v}
    if not mean:
        log.warning("dc_xi_select_failed")
        return 0.0018
    best = min(mean, key=mean.get)
    log.info("dc_xi_selected", xi=best,
             logloss={k: round(v, 4) for k, v in mean.items()})
    return best


def dc_scoreline_grid(lh: float, la: float, rho: float,
                      size: int = DC_GRID_SIZE) -> np.ndarray:
    """10x10 scoreline grid with the Dixon-Coles tau correction on the four
    low-score cells, normalized to sum to 1.0."""
    lh, la = max(float(lh), EPS), max(float(la), EPS)
    grid = np.outer(poisson.pmf(np.arange(size), lh),
                    poisson.pmf(np.arange(size), la))
    tau = np.ones_like(grid)
    tau[0, 0] = 1.0 - lh * la * rho
    tau[1, 0] = 1.0 + la * rho
    tau[0, 1] = 1.0 + lh * rho
    tau[1, 1] = 1.0 - rho
    out = grid * np.clip(tau, 1e-9, None)
    s = float(out.sum())
    return out / s if s > 0 else out


def grid_to_1x2(grid: np.ndarray) -> np.ndarray:
    """Scoreline grid -> (p_away, p_draw, p_home)."""
    pa = pd_ = ph = 0.0
    for h in range(grid.shape[0]):
        for a in range(grid.shape[1]):
            if h > a:
                ph += grid[h, a]
            elif h == a:
                pd_ += grid[h, a]
            else:
                pa += grid[h, a]
    tot = pa + pd_ + ph
    return np.array([pa / tot, pd_ / tot, ph / tot])


def reshape_grid_to_marginals(grid: np.ndarray,
                              target: np.ndarray) -> np.ndarray:
    """Rescale a DC scoreline grid so its 1X2 marginals equal `target`.

    Each cell is scaled by the ratio for its outcome class (away/draw/home),
    so the within-class score shape from the Poisson structure survives the
    blend. By construction the reshaped grid's 1X2 equals the target."""
    cur = grid_to_1x2(grid)
    out = grid.astype(float).copy()
    for h in range(out.shape[0]):
        for a in range(out.shape[1]):
            k = 0 if h < a else (1 if h == a else 2)
            out[h, a] *= target[k] / cur[k] if cur[k] > 1e-12 else 0.0
    s = out.sum()
    return out / s if s > 0 else out


def ensemble_expected_goals(
    xg_h: np.ndarray, xg_a: np.ndarray, rho: float, p_ens: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute scoreline-implied expected goals aligned to calibrated Ensemble 1X2."""
    r = np.arange(DC_GRID_SIZE, dtype=float)
    out_h = np.empty(len(xg_h), dtype=float)
    out_a = np.empty(len(xg_a), dtype=float)
    for i, (lh, la, pe) in enumerate(zip(xg_h, xg_a, p_ens)):
        grid = reshape_grid_to_marginals(dc_scoreline_grid(float(lh), float(la), rho), pe)
        out_h[i] = float((grid.sum(axis=1) * r).sum())
        out_a[i] = float((grid.sum(axis=0) * r).sum())
    return out_h, out_a


def _dc_probs_batch(lh: np.ndarray, la: np.ndarray, rho: float,
                    size: int = DC_GRID_SIZE) -> np.ndarray:
    """Vectorized Dixon-Coles 1X2 probabilities for batches of expected goals."""
    lh_c = np.clip(np.asarray(lh, dtype=float), EPS, 10.0)
    la_c = np.clip(np.asarray(la, dtype=float), EPS, 10.0)
    k = np.arange(size)[None, :]
    ph = poisson.pmf(k, lh_c[:, None])
    pa = poisson.pmf(k, la_c[:, None])
    grid = np.einsum("ni,nj->nij", ph, pa)
    if rho != 0.0:
        grid[:, 0, 0] *= np.clip(1.0 - lh_c * la_c * rho, 1e-9, None)
        grid[:, 1, 0] *= np.clip(1.0 + la_c * rho, 1e-9, None)
        grid[:, 0, 1] *= np.clip(1.0 + lh_c * rho, 1e-9, None)
        grid[:, 1, 1] *= np.clip(1.0 - rho, 1e-9, None)
    tot = np.clip(grid.sum(axis=(1, 2)), EPS, None)
    grid = grid / tot[:, None, None]
    p_home = np.tril(grid, k=-1).sum(axis=(1, 2))
    p_draw = np.trace(grid, axis1=1, axis2=2)
    p_away = np.triu(grid, k=1).sum(axis=(1, 2))
    return _normalize_probs(np.stack([p_away, p_draw, p_home], axis=1))


def fit_log_pool(p_dc: np.ndarray, p_ml: np.ndarray, y: np.ndarray,
                 sample_weight: np.ndarray | None = None,
                 reg_w: float = LOG_POOL_REG_W,
                 reg_b: float = LOG_POOL_REG_B) -> dict:
    """Fit regularized logarithmic opinion pool + bias calibrator:
    softmax(w_dc * log(p_dc) + w_ml * log(p_ml) + b)."""
    default = {"method": "log_pool", "w_dc": 0.5, "w_ml": 0.5, "b": [0.0, 0.0, 0.0]}
    y_arr = np.asarray(y, dtype=int)
    if len(y_arr) < 10:
        return default
    ldc = np.log(_normalize_probs(p_dc))
    lml = np.log(_normalize_probs(p_ml))
    if sample_weight is None:
        w = np.ones(len(y_arr), dtype=float)
    else:
        w = np.asarray(sample_weight, dtype=float)
        wm = float(w.mean())
        w = w / wm if wm > 0 else np.ones(len(y_arr), dtype=float)

    idx = np.arange(len(y_arr))

    def obj(theta: np.ndarray) -> float:
        wd, wm_ = theta[0], theta[1]
        b = theta[2:5]
        z = wd * ldc + wm_ * lml + b[None, :]
        nll = -float(np.mean(w * (z[idx, y_arr] - logsumexp(z, axis=1))))
        pen = (0.5 * reg_w * float((wd - 0.5) ** 2 + (wm_ - 0.5) ** 2)
               + 0.5 * reg_b * float(np.sum(b ** 2)))
        return nll + pen

    x0 = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    bounds = [(0.0, 2.0), (0.0, 2.0), (-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)]
    try:
        res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
    except Exception:
        return default
    if not res.success or not np.all(np.isfinite(res.x)):
        return default
    return {
        "method": "log_pool",
        "w_dc": float(res.x[0]),
        "w_ml": float(res.x[1]),
        "b": [float(v) for v in res.x[2:5]],
    }


def apply_log_pool(p_dc: np.ndarray, p_ml: np.ndarray,
                   calibrator: dict) -> np.ndarray:
    """Apply fitted log-pool calibrator to base DC and ML probabilities."""
    was_1d = np.asarray(p_dc).ndim == 1
    dc_p = _normalize_probs(np.atleast_2d(p_dc))
    ml_p = _normalize_probs(np.atleast_2d(p_ml))
    b = np.asarray(calibrator.get("b", [0.0, 0.0, 0.0]), dtype=float)
    z = (float(calibrator["w_dc"]) * np.log(dc_p)
         + float(calibrator["w_ml"]) * np.log(ml_p)
         + b[None, :])
    out = _normalize_probs(softmax(z, axis=1))
    return out[0] if was_1d else out


def blend_ensemble(p_dc: np.ndarray, p_ml: np.ndarray,
                   calibrator: dict | None = None) -> np.ndarray:
    """Blend DC and ML probabilities via log-pool calibrator or legacy linear pool."""
    if calibrator is not None and "w_dc" in calibrator and "w_ml" in calibrator:
        return apply_log_pool(p_dc, p_ml, calibrator)
    return ENSEMBLE_W_ML * p_ml + ENSEMBLE_W_DC * p_dc


def _extract_has_red(df: pd.DataFrame) -> np.ndarray | None:
    if "has_red" in df.columns:
        return df["has_red"].fillna(0).to_numpy(dtype=float)
    if "hr" in df.columns and "ar" in df.columns:
        return ((df["hr"].fillna(0) > 0) | (df["ar"].fillna(0) > 0)).to_numpy(dtype=float)
    return None


class DixonColesModel:
    """Per-league Dixon-Coles: strengths + home_adv + rho + xi."""

    def __init__(self) -> None:
        self.params: dict | None = None

    def fit(self, df: pd.DataFrame, xi: float = 0.0018,
            l2: float = DC_L2) -> bool:
        """Fit on a slice with home/away/home_goals/away_goals/date cols.
        Returns True when the optimizer converged."""
        self.params = fit_dixon_coles(
            df["home"].tolist(), df["away"].tolist(),
            df["home_goals"].to_numpy(), df["away_goals"].to_numpy(),
            df["date"], xi, l2=l2, has_red=_extract_has_red(df))
        return self.params is not None

    def lambdas(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        assert p is not None, "DixonColesModel not fitted"
        att = p["attack"]
        dfn = p["defense"]
        base = float(p.get("base", 0.0))
        prior_att = float(p.get("prior_attack", 0.0))
        prior_dfn = float(p.get("prior_defense", 0.0))
        homes = df["home"].tolist()
        aways = df["away"].tolist()
        lh = np.exp(base + p["home_adv"]
                    + np.array([att.get(t, prior_att) for t in homes])
                    - np.array([dfn.get(t, prior_dfn) for t in aways]))
        la = np.exp(base
                    + np.array([att.get(t, prior_att) for t in aways])
                    - np.array([dfn.get(t, prior_dfn) for t in homes]))
        return np.clip(lh, EPS, None), np.clip(la, EPS, None)

    def grids(self, df: pd.DataFrame) -> list[np.ndarray]:
        rho = self.params["rho"]
        return [dc_scoreline_grid(h, a, rho)
                for h, a in zip(*self.lambdas(df))]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        lh, la = self.lambdas(df)
        return _dc_probs_batch(lh, la, float(self.params["rho"]))

    def predict_proba_df(self, df: pd.DataFrame,
                         feature_cols: list[str] | None = None) -> np.ndarray:
        return self.predict_proba(df)

    def expected_goals(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.lambdas(df)

    def expected_goals_df(self, df: pd.DataFrame,
                          feature_cols: list[str] | None = None
                          ) -> tuple[np.ndarray, np.ndarray]:
        return self.lambdas(df)

    def to_dict(self) -> dict:
        return dict(self.params)

    @classmethod
    def from_dict(cls, d: dict) -> "DixonColesModel":
        m = cls()
        m.params = d
        return m


class PoissonModel:
    """Poisson goal regressions -> 1X2. Fallback when DC fails to converge."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.reg_h = PoissonRegressor(alpha=0.1, max_iter=1000)
        self.reg_a = PoissonRegressor(alpha=0.1, max_iter=1000)

    def fit(self, X: pd.DataFrame, yh: np.ndarray, ya: np.ndarray,
            sample_weight: np.ndarray | None = None) -> "PoissonModel":
        Xs = self.scaler.fit_transform(X)
        self.reg_h.fit(Xs, yh, sample_weight=sample_weight)
        self.reg_a.fit(Xs, ya, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xs = self.scaler.transform(X)
        lh = np.clip(self.reg_h.predict(Xs), EPS, 10.0)
        la = np.clip(self.reg_a.predict(Xs), EPS, 10.0)
        out = np.zeros((len(X), 3))
        for i, (h, a) in enumerate(zip(lh, la)):
            out[i] = scoreline_to_1x2(h, a)
        return out

    def predict_proba_df(self, df: pd.DataFrame,
                         feature_cols: list[str]) -> np.ndarray:
        return self.predict_proba(df[feature_cols])

    def expected_goals(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xs = self.scaler.transform(X)
        # Clip: PoissonRegressor can overflow to inf on tiny/degenerate folds
        # (exp link); expected goals live in [0, 10] for real football.
        lh = np.clip(self.reg_h.predict(Xs), 0.0, 10.0)
        la = np.clip(self.reg_a.predict(Xs), 0.0, 10.0)
        return lh, la

    def expected_goals_df(self, df: pd.DataFrame,
                          feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return self.expected_goals(df[feature_cols])


class WeightedPipeline(Pipeline):
    """sklearn Pipeline forwarding sample_weight to the final estimator."""

    def fit(self, X, y=None, sample_weight=None, **params):
        if sample_weight is not None:
            params[f"{self.steps[-1][0]}__sample_weight"] = sample_weight
        return super().fit(X, y, **params)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class OrdinalLogit:
    """Proportional-odds cumulative link logit for ordered 0=Away < 1=Draw < 2=Home."""

    def __init__(self, C: float = 0.015) -> None:
        self.C = float(C)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.thresholds_ = np.array([-0.4, 0.7], dtype=float)
        self.coef_ = np.zeros(1, dtype=float)
        self.classes_ = np.array(LABELS, dtype=int)

    def fit(self, X: pd.DataFrame, y: np.ndarray,
            sample_weight: np.ndarray | None = None) -> "OrdinalLogit":
        Xt = self.imputer.fit_transform(X)
        Xs = np.nan_to_num(
            np.clip(self.scaler.fit_transform(Xt), -8.0, 8.0),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        y_arr = np.asarray(y, dtype=int)
        n, p = Xs.shape
        if sample_weight is None:
            w = np.ones(n, dtype=float)
        else:
            w = np.asarray(sample_weight, dtype=float)
        w_sum = max(float(w.sum()), 1.0)
        w_norm = w / (w_sum / n)
        reg = 1.0 / max(self.C * w_sum, 1.0)
        idx_rows = np.arange(n)
        m0, m1, m2 = (y_arr == 0), (y_arr == 1), (y_arr == 2)

        self.coef_ = np.zeros(p, dtype=float)
        if n < 10 or p == 0:
            return self

        def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            a0, log_gap, beta = theta[0], theta[1], theta[2:]
            gap = float(np.exp(np.clip(log_gap, -12.0, 8.0)))
            a1 = a0 + gap
            eta = Xs @ beta
            q0 = _sigmoid(a0 - eta)
            q1 = _sigmoid(a1 - eta)
            p0 = np.clip(q0, EPS, 1.0)
            p1 = np.clip(q1 - q0, EPS, 1.0)
            p2 = np.clip(1.0 - q1, EPS, 1.0)
            probs = np.stack([p0, p1, p2], axis=1)
            loss = -float(np.mean(w_norm * np.log(probs[idx_rows, y_arr])))
            obj = loss + 0.5 * reg * float(np.sum(beta ** 2))

            dl_dq0 = np.zeros(n, dtype=float)
            dl_dq1 = np.zeros(n, dtype=float)
            dl_dq0[m0] = np.where(q0[m0] > EPS, -w_norm[m0] / p0[m0], 0.0)
            active1 = m1 & ((q1 - q0) > EPS)
            dl_dq0[active1] = w_norm[active1] / p1[active1]
            dl_dq1[active1] = -w_norm[active1] / p1[active1]
            dl_dq1[m2] = np.where((1.0 - q1[m2]) > EPS, w_norm[m2] / p2[m2], 0.0)

            g0 = (dl_dq0 * q0 * (1.0 - q0)) / n
            g1 = (dl_dq1 * q1 * (1.0 - q1)) / n
            grad = np.empty_like(theta)
            grad[0] = float(np.sum(g0 + g1))
            grad[1] = float(np.sum(g1)) * gap
            grad[2:] = -(Xs.T @ (g0 + g1)) + reg * beta
            return obj, grad

        x0 = np.zeros(2 + p, dtype=float)
        x0[0], x0[1] = -0.4, 0.1
        bounds = [(-6.0, 6.0), (-8.0, 4.0)] + [(-10.0, 10.0)] * p
        try:
            res = minimize(nll_and_grad, x0, jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": 300})
            if np.all(np.isfinite(res.x)):
                a0 = float(res.x[0])
                a1 = float(a0 + np.exp(np.clip(res.x[1], -12.0, 8.0)))
                self.thresholds_ = np.array([a0, a1], dtype=float)
                self.coef_ = np.asarray(res.x[2:], dtype=float)
        except Exception:
            pass
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.imputer.transform(X)
        Xs = np.nan_to_num(
            np.clip(self.scaler.transform(Xt), -8.0, 8.0),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        eta = Xs @ self.coef_
        q0 = _sigmoid(self.thresholds_[0] - eta)
        q1 = _sigmoid(self.thresholds_[1] - eta)
        return _normalize_probs(np.stack([q0, np.clip(q1 - q0, EPS, 1.0), 1.0 - q1], axis=1))

    def to_dict(self) -> dict:
        return {
            "_kind": "ordinal_logit",
            "C": self.C,
            "imputer": self.imputer,
            "scaler": self.scaler,
            "thresholds": self.thresholds_,
            "coef": self.coef_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OrdinalLogit":
        m = cls(C=float(d.get("C", 0.015)))
        m.imputer = d["imputer"]
        m.scaler = d["scaler"]
        m.thresholds_ = np.asarray(d["thresholds"], dtype=float)
        m.coef_ = np.asarray(d["coef"], dtype=float)
        return m


class XGBPoissonModel:
    """Bivariate Poisson XGBoost goal-rate regressors -> DC 1X2 probabilities."""

    def __init__(self, rho: float = -0.05) -> None:
        from xgboost import XGBRegressor
        kw = dict(
            objective="count:poisson", n_estimators=120, max_depth=2,
            learning_rate=0.05, min_child_weight=20, subsample=0.8,
            colsample_bytree=0.7, reg_lambda=5.0, random_state=42, n_jobs=_ml_n_jobs(),
        )
        self.reg_h = XGBRegressor(**kw)
        self.reg_a = XGBRegressor(**kw)
        self.rho_ = float(rho)
        self.classes_ = np.array(LABELS, dtype=int)

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None,
            sample_weight: np.ndarray | None = None,
            yh: np.ndarray | None = None, ya: np.ndarray | None = None) -> "XGBPoissonModel":
        if yh is None or ya is None:
            y_arr = np.asarray(y, dtype=int)
            yh_fit = np.where(y_arr == 2, 1.8, np.where(y_arr == 1, 1.0, 0.6))
            ya_fit = np.where(y_arr == 0, 1.8, np.where(y_arr == 1, 1.0, 0.6))
        else:
            yh_fit = np.clip(np.asarray(yh, dtype=float), 0.0, 12.0)
            ya_fit = np.clip(np.asarray(ya, dtype=float), 0.0, 12.0)
        self.reg_h.fit(X, yh_fit, sample_weight=sample_weight)
        self.reg_a.fit(X, ya_fit, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        lh = np.clip(self.reg_h.predict(X), EPS, 8.0)
        la = np.clip(self.reg_a.predict(X), EPS, 8.0)
        return _dc_probs_batch(lh, la, self.rho_)

    def to_dict(self) -> dict:
        return {
            "_kind": "xgb_poisson",
            "reg_h": self.reg_h,
            "reg_a": self.reg_a,
            "rho": self.rho_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "XGBPoissonModel":
        m = cls(rho=float(d.get("rho", -0.05)))
        m.reg_h = d["reg_h"]
        m.reg_a = d["reg_a"]
        return m


class ShotExpectationModel:
    """Matchup-adjusted RidgeCV model for expected total shots and shots on target."""

    SHOT_ALPHAS = (50.0, 200.0, 500.0, 1000.0)

    def __init__(self) -> None:
        self.shots_pipe: Pipeline | None = None
        self.sot_pipe: Pipeline | None = None

    @staticmethod
    def _col(df: pd.DataFrame, name: str, sign: float = 1.0) -> np.ndarray:
        if name not in df.columns:
            return np.full(len(df), np.nan, dtype=float)
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float) * sign

    @classmethod
    def _build_team_matrix(cls, df: pd.DataFrame) -> np.ndarray:
        """Stack home and away attacking perspectives with opponent defense & venue."""
        n = len(df)
        h_mat = np.column_stack([
            cls._col(df, "h_shots_ewma"), cls._col(df, "h_shots_eb"),
            cls._col(df, "h_sot_ewma"), cls._col(df, "h_sot_eb"),
            cls._col(df, "h_shot_diff_ewma"), cls._col(df, "h_xg_proxy_ewma"),
            cls._col(df, "h_corners_ewma"),
            cls._col(df, "a_shots_conc_eb"), cls._col(df, "a_corners_conc_eb"),
            cls._col(df, "a_shot_diff_ewma"),
            cls._col(df, "a_opp_def_sot"), cls._col(df, "h_opp_att_sot"),
            cls._col(df, "a_opp_def_xg"), cls._col(df, "h_opp_att_xg"),
            cls._col(df, "elo_diff", 1.0), cls._col(df, "pi_diff", 1.0),
            np.ones(n, dtype=float),
        ])
        a_mat = np.column_stack([
            cls._col(df, "a_shots_ewma"), cls._col(df, "a_shots_eb"),
            cls._col(df, "a_sot_ewma"), cls._col(df, "a_sot_eb"),
            cls._col(df, "a_shot_diff_ewma"), cls._col(df, "a_xg_proxy_ewma"),
            cls._col(df, "a_corners_ewma"),
            cls._col(df, "h_shots_conc_eb"), cls._col(df, "h_corners_conc_eb"),
            cls._col(df, "h_shot_diff_ewma"),
            cls._col(df, "h_opp_def_sot"), cls._col(df, "a_opp_att_sot"),
            cls._col(df, "h_opp_def_xg"), cls._col(df, "a_opp_att_xg"),
            cls._col(df, "elo_diff", -1.0), cls._col(df, "pi_diff", -1.0),
            np.zeros(n, dtype=float),
        ])
        return np.ascontiguousarray(np.vstack([h_mat, a_mat]))

    def fit(self, df: pd.DataFrame) -> "ShotExpectationModel":
        req = {"hs", "as_", "hst", "ast"}
        if not req.issubset(df.columns):
            raise ValueError("ShotExpectationModel.fit requires hs, as_, hst, ast")
        sub_s = df.dropna(subset=["hs", "as_"])
        if len(sub_s) >= 20:
            Xs = self._build_team_matrix(sub_s)
            ys = np.concatenate([
                pd.to_numeric(sub_s["hs"], errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(sub_s["as_"], errors="coerce").to_numpy(dtype=float),
            ])
            self.shots_pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", RidgeCV(alphas=self.SHOT_ALPHAS)),
            ]).fit(Xs, ys)
        sub_t = df.dropna(subset=["hst", "ast"])
        if len(sub_t) >= 20:
            Xt = self._build_team_matrix(sub_t)
            yt = np.concatenate([
                pd.to_numeric(sub_t["hst"], errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(sub_t["ast"], errors="coerce").to_numpy(dtype=float),
            ])
            self.sot_pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", RidgeCV(alphas=self.SHOT_ALPHAS)),
            ]).fit(Xt, yt)
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(df)
        if n == 0 or self.shots_pipe is None or self.sot_pipe is None:
            z = np.zeros(n, dtype=float)
            return z, z, z, z
        X = self._build_team_matrix(df)
        s_all = np.clip(self.shots_pipe.predict(X), 0.5, 40.0)
        t_all = np.clip(self.sot_pipe.predict(X), 0.0, 25.0)
        sh, sa = s_all[:n], s_all[n:]
        sth = np.minimum(t_all[:n], sh)
        sta = np.minimum(t_all[n:], sa)
        return sh, sa, sth, sta

    def to_dict(self) -> dict:
        return {
            "_kind": "shot_expectation",
            "shots_pipe": self.shots_pipe,
            "sot_pipe": self.sot_pipe,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ShotExpectationModel":
        m = cls()
        m.shots_pipe = d.get("shots_pipe")
        m.sot_pipe = d.get("sot_pipe")
        return m


def make_ml(kind: str, C: float = 0.015):
    """Named ML configs. Small-data regime: strong regularization wins
    (chosen per league by walk-forward log-loss)."""
    if kind == "xgb_tiny":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.1,
                             min_child_weight=20, random_state=42, n_jobs=_ml_n_jobs(),
                             eval_metric="mlogloss")
    if kind == "xgb_reg":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                             min_child_weight=10, subsample=0.7,
                             colsample_bytree=0.7, reg_lambda=5.0,
                             random_state=42, n_jobs=_ml_n_jobs(), eval_metric="mlogloss")
    if kind == "xgb_base":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=1.0, random_state=42, n_jobs=_ml_n_jobs(),
                             eval_metric="mlogloss")
    if kind == "lgbm_a":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100, num_leaves=15,
                              learning_rate=0.05, min_child_samples=50,
                              random_state=42, n_jobs=_ml_n_jobs(), verbose=-1)
    if kind == "lgbm_b":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=200, num_leaves=31,
                              learning_rate=0.03, min_child_samples=30,
                              random_state=42, n_jobs=_ml_n_jobs(), verbose=-1)
    if kind == "multinomial_ridge":
        return WeightedPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=1000)),
        ])
    if kind == "ordinal_logit":
        return OrdinalLogit(C=C)
    if kind == "xgb_poisson":
        return XGBPoissonModel()
    raise ValueError(f"unknown ML config: {kind!r}")


ML_CONFIGS = (
    "xgb_tiny", "xgb_reg", "xgb_base", "lgbm_a", "lgbm_b",
    "multinomial_ridge", "ordinal_logit", "xgb_poisson",
)


def check_feature_version(league: str) -> None:
    meta_path = settings.data_dir / f"features_{league}.meta.json"
    meta = json.loads(meta_path.read_text())
    current = feature_logic_version()
    if meta["feature_logic_version"] != current:
        raise RuntimeError(
            f"features_{league}.csv was built by feature logic "
            f"{meta['feature_logic_version']}, current is {current}. "
            f"Re-run etl.features first.")


METRICS = ("logloss", "brier", "rps", "accuracy")


def _score(probs: np.ndarray, yte: np.ndarray) -> dict[str, float]:
    p = _normalize_probs(probs)
    return {
        "logloss": float(log_loss(yte, p, labels=LABELS)),
        "brier": brier_score_3(yte, p),
        "rps": ranked_probability_score(yte, p),
        "accuracy": float(accuracy_score(yte, p.argmax(axis=1))),
    }


def _predict_proba_3class(clf, X: pd.DataFrame) -> np.ndarray:
    """Predict normalized (n, 3) probabilities even if a tiny slice omits a class."""
    raw = np.asarray(clf.predict_proba(X), dtype=float)
    classes = getattr(clf, "classes_", None)
    if classes is not None and (len(classes) != 3 or list(classes) != LABELS):
        full = np.full((len(X), 3), EPS, dtype=float)
        for j, cls in enumerate(classes):
            if int(cls) in (0, 1, 2):
                full[:, int(cls)] = raw[:, j]
        raw = full
    return _normalize_probs(raw)


def _fit_ml(kind: str, X: pd.DataFrame, y: np.ndarray,
            sample_weight: np.ndarray | None = None,
            yh: np.ndarray | None = None,
            ya: np.ndarray | None = None,
            tune_c: bool = True):
    """Fit named ML estimator; tunes linear C causally inside CV when enabled."""
    if kind == "xgb_poisson":
        return make_ml(kind).fit(X, y, sample_weight=sample_weight, yh=yh, ya=ya)
    if tune_c and kind in ("multinomial_ridge", "ordinal_logit") and len(X) >= 90:
        inner = TimeSeriesSplit(n_splits=min(3, max(2, len(X) // 80)))
        scores: dict[float, list[float]] = {c: [] for c in RIDGE_C_CANDIDATES}
        w_full_mean = float(np.mean(sample_weight)) if sample_weight is not None else 1.0
        for itr, ite in inner.split(X):
            if len(np.unique(y[itr])) < 2:
                continue
            if sample_weight is not None:
                wi_raw = sample_weight[itr]
                wi_mean = float(np.mean(wi_raw))
                wi = wi_raw * (w_full_mean / wi_mean) if wi_mean > 0 else wi_raw
            else:
                wi = None
            for c_val in RIDGE_C_CANDIDATES:
                clf_c = make_ml(kind, C=c_val).fit(X.iloc[itr], y[itr], sample_weight=wi)
                p_c = _predict_proba_3class(clf_c, X.iloc[ite])
                scores[c_val].append(float(log_loss(y[ite], p_c, labels=LABELS)))
        means = {c: float(np.mean(v)) for c, v in scores.items() if v}
        best_c = min(means, key=means.get) if means else 0.015
        return make_ml(kind, C=best_c).fit(X, y, sample_weight=sample_weight)
    return make_ml(kind).fit(X, y, sample_weight=sample_weight)


def _fit_predict_dc_or_glm(league: str, df_tr: pd.DataFrame, df_te: pd.DataFrame,
                           X_tr: pd.DataFrame, X_te: pd.DataFrame,
                           yh_tr: np.ndarray, ya_tr: np.ndarray,
                           w_tr: np.ndarray, xi: float) -> np.ndarray:
    dc = DixonColesModel()
    if dc.fit(df_tr, xi=xi):
        return _normalize_probs(dc.predict_proba(df_te))
    log.warning("dc_fit_failed_fallback_glm", league=league)
    pm = PoissonModel().fit(X_tr, yh_tr, ya_tr, sample_weight=w_tr)
    return _normalize_probs(pm.predict_proba(X_te))


def _eval_ml_fold(Xtr: pd.DataFrame, Xte: pd.DataFrame,
                  ytr: np.ndarray, yte: np.ndarray, wtr: np.ndarray,
                  agg: dict[str, dict[str, list[float]]],
                  preds_store: dict[str, list[np.ndarray]],
                  yh_tr: np.ndarray | None = None,
                  ya_tr: np.ndarray | None = None) -> None:
    for kind in ML_CONFIGS:
        clf = _fit_ml(kind, Xtr, ytr, sample_weight=wtr, yh=yh_tr, ya=ya_tr)
        p = _predict_proba_3class(clf, Xte)
        preds_store[kind].append(p)
        for m, v in _score(p, yte).items():
            agg[kind][m].append(v)


def _summarize_agg(agg: dict[str, dict[str, list[float]]]) -> dict[str, dict[str, float | None]]:
    return {
        k: ({m: float(np.mean(v)) for m, v in d.items() if v}
            or {m: None for m in METRICS})
        for k, d in agg.items()
    }


def _odds_benchmark_slice(te_df: pd.DataFrame) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read bench_odds_* (or legacy odds_*) purely for external benchmark scoring."""
    for avail_col, p_cols in (
        ("bench_odds_available", ["bench_odds_p_away", "bench_odds_p_draw", "bench_odds_p_home"]),
        ("odds_available", ["odds_p_away", "odds_p_draw", "odds_p_home"]),
    ):
        if avail_col in te_df.columns and all(c in te_df.columns for c in p_cols):
            mask = te_df[avail_col].to_numpy() == 1
            if mask.any():
                return te_df.loc[mask, p_cols].to_numpy(dtype=float), mask
            return None, None
    return None, None


def _fit_inner_log_pool(league: str, df_tr: pd.DataFrame,
                        active_cols: list[str], ml_best: str,
                        fold_xi: float) -> dict:
    """Fit log-pool calibrator strictly on expanding inner OOF folds of df_tr."""
    if len(df_tr) < 90:
        return fit_log_pool(np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=int))
    n_inner = min(3, max(2, len(df_tr) // 60))
    inner_cv = TimeSeriesSplit(n_splits=n_inner)
    X_tr = df_tr[active_cols]
    y_tr = df_tr["result"].to_numpy()
    yh_tr = df_tr["home_goals"].to_numpy()
    ya_tr = df_tr["away_goals"].to_numpy()
    p_dc_in, p_ml_in, y_in = [], [], []
    for itr, ite in inner_cv.split(X_tr):
        if len(np.unique(y_tr[itr])) < 2:
            continue
        iw = recency_weights(df_tr["date"].iloc[itr])
        p_dc_in.append(_fit_predict_dc_or_glm(
            league, df_tr.iloc[itr], df_tr.iloc[ite],
            X_tr.iloc[itr], X_tr.iloc[ite], yh_tr[itr], ya_tr[itr], iw, fold_xi))
        clf = _fit_ml(ml_best, X_tr.iloc[itr], y_tr[itr], sample_weight=iw,
                      yh=yh_tr[itr], ya=ya_tr[itr], tune_c=False)
        p_ml_in.append(_predict_proba_3class(clf, X_tr.iloc[ite]))
        y_in.append(y_tr[ite])
    if not y_in:
        return fit_log_pool(np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=int))
    return fit_log_pool(np.vstack(p_dc_in), np.vstack(p_ml_in), np.concatenate(y_in))


def walkforward(league: str, df: pd.DataFrame,
                feature_cols: list[str], xi: float | None = None,
                pam_cols: list[str] | None = None
                ) -> tuple[dict, dict]:
    """Expanding-window walk-forward. Returns (summary, calibration-data).

    Inside each fold, DC time-decay xi (when xi is None) and the log-pool
    ensemble calibrator are fit strictly on that fold's training history so
    there is zero lookahead into test folds. All ML_CONFIGS are evaluated on
    the full feature set and (when pam_cols is a strict subset) on PAM
    features; summary[k] and summary["ml"] report the active feature set."""
    X = df[feature_cols]
    y = df["result"].to_numpy()
    yh, ya = df["home_goals"].to_numpy(), df["away_goals"].to_numpy()
    tscv = TimeSeriesSplit(n_splits=settings.walkforward_splits)
    names = ["poisson", *ML_CONFIGS, "ml", "ensemble", "baseline", "odds"]
    agg: dict[str, dict[str, list[float]]] = {
        k: {m: [] for m in METRICS} for k in names}
    full_agg: dict[str, dict[str, list[float]]] = {
        k: {m: [] for m in METRICS} for k in ML_CONFIGS}
    pam_agg: dict[str, dict[str, list[float]]] = {
        k: {m: [] for m in METRICS} for k in ML_CONFIGS}
    use_pam_compare = bool(pam_cols) and set(pam_cols) < set(feature_cols)
    odds_rows = 0
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    fold_xis: list[float] = []
    p_dc_folds: list[np.ndarray] = []
    p_ml_full_folds: dict[str, list[np.ndarray]] = {k: [] for k in ML_CONFIGS}
    p_ml_pam_folds: dict[str, list[np.ndarray]] = {k: [] for k in ML_CONFIGS}

    for fold_i, (tr, te) in enumerate(tscv.split(X)):
        log.info("walkforward_fold", league=league, fold=fold_i + 1,
                 n_folds=settings.walkforward_splits)
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        yte = y[te]
        w = recency_weights(df["date"].iloc[tr])
        folds.append((tr, te, w))
        fold_xi = select_dc_xi(df.iloc[tr]) if xi is None else float(xi)
        fold_xis.append(fold_xi)

        p_poisson = _fit_predict_dc_or_glm(
            league, df.iloc[tr], df.iloc[te], Xtr, Xte,
            yh[tr], ya[tr], w, fold_xi)
        p_dc_folds.append(p_poisson)

        _eval_ml_fold(Xtr, Xte, y[tr], yte, w, full_agg, p_ml_full_folds,
                      yh_tr=yh[tr], ya_tr=ya[tr])
        if use_pam_compare:
            _eval_ml_fold(Xtr[pam_cols], Xte[pam_cols], y[tr], yte, w,
                          pam_agg, p_ml_pam_folds, yh_tr=yh[tr], ya_tr=ya[tr])

        rates = np.bincount(y[tr], minlength=3) / len(tr)
        p_base = np.tile(rates, (len(te), 1))
        for name, probs in (("poisson", p_poisson), ("baseline", p_base)):
            for m, v in _score(probs, yte).items():
                agg[name][m].append(v)

        p_odds, mask = _odds_benchmark_slice(df.iloc[te])
        if p_odds is not None and mask is not None:
            for m, v in _score(p_odds, yte[mask]).items():
                agg["odds"][m].append(v)
            odds_rows += int(mask.sum())

    full_summary = _summarize_agg(full_agg)
    full_best = min(ML_CONFIGS, key=lambda k: full_summary[k]["logloss"])
    full_ll = float(full_summary[full_best]["logloss"])

    pam_wins = False
    pam_summary: dict = {}
    pam_best = full_best
    if use_pam_compare:
        pam_summary = _summarize_agg(pam_agg)
        pam_best = min(ML_CONFIGS, key=lambda k: pam_summary[k]["logloss"])
        pam_ll = float(pam_summary[pam_best]["logloss"])
        pam_wins = pam_ll < full_ll
        log.info("pam_compare", league=league,
                 pam_logloss=round(pam_ll, 4), full_logloss=round(full_ll, 4),
                 pam_best_ml=pam_best, full_best_ml=full_best,
                 pam_wins=pam_wins)

    ml_best = pam_best if pam_wins else full_best
    active_cols = pam_cols if pam_wins else feature_cols
    active_summary = pam_summary if pam_wins else full_summary
    active_ml_folds = p_ml_pam_folds[ml_best] if pam_wins else p_ml_full_folds[ml_best]

    cal_y: list[np.ndarray] = []
    cal_p: list[np.ndarray] = []
    for (tr, te, _), fold_xi, p_poisson, p_act in zip(
            folds, fold_xis, p_dc_folds, active_ml_folds):
        yte = y[te]
        fold_cal = _fit_inner_log_pool(
            league, df.iloc[tr], active_cols, ml_best, fold_xi)
        p_ens = apply_log_pool(p_poisson, p_act, fold_cal)
        cal_y.append(yte)
        cal_p.append(p_ens)
        for m, v in _score(p_ens, yte).items():
            agg["ensemble"][m].append(v)

    summary = _summarize_agg(agg)
    for k in ML_CONFIGS:
        summary[k] = active_summary[k]
    summary["ml"] = active_summary[ml_best]
    summary["chosen_ml"] = ml_best
    summary["active_feature_source"] = "pam" if pam_wins else "full"
    summary["odds_rows"] = odds_rows
    summary["always_home_accuracy"] = float(np.mean(y == 2))
    if use_pam_compare:
        summary["pam_compare"] = {
            "pam_logloss": float(pam_summary[pam_best]["logloss"]),
            "full_logloss": full_ll,
            "pam_best_ml": pam_best,
            "full_best_ml": full_best,
            "pam_wins": pam_wins,
            "n_pam_features": len(pam_cols),
            "n_full_features": len(feature_cols),
        }

    y_oof = np.concatenate(cal_y)
    deployed_log_pool = fit_log_pool(
        np.vstack(p_dc_folds), np.vstack(active_ml_folds), y_oof)
    log.info("walkforward", league=league, **{k: round(v["logloss"], 4)
               for k, v in summary.items() if isinstance(v, dict)
               and v.get("logloss") is not None})
    calib = {
        "y_true": y_oof.tolist(),
        "p_ensemble": np.concatenate(cal_p).tolist(),
        "log_pool": deployed_log_pool,
    }
    return summary, calib


def build_calibration_table(y_true: list[int], p_pred: list[list[float]],
                            n_bins: int = 10) -> list[dict]:
    """Per-outcome calibration: each (match, outcome) pair lands in the
    decile bucket of its predicted probability; observed_rate is the
    fraction of those pairs that actually happened."""
    y_true = np.asarray(y_true)
    p_pred = np.asarray(p_pred)
    oh = np.zeros_like(p_pred)
    oh[np.arange(len(y_true)), y_true] = 1.0
    flat_p, flat_o = p_pred.reshape(-1), oh.reshape(-1)
    buckets = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (flat_p >= lo) & (flat_p < hi if b < n_bins - 1 else flat_p <= hi)
        n = int(m.sum())
        buckets.append({
            "lo": round(lo, 2), "hi": round(hi, 2), "n": n,
            "mean_pred": float(flat_p[m].mean()) if n else None,
            "observed_rate": float(flat_o[m].mean()) if n else None,
        })
    return buckets


def _git_sha() -> str | None:
    """Current commit SHA, or None outside a git repo."""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"],
                           cwd=settings.repo_root,
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _log_walkforward_evals(league: str, df: pd.DataFrame, wf: dict,
                           run_id: str, model_version: str) -> None:
    """Write every walk-forward metric for every model to evaluations.

    metric_name is "model:metric" (e.g. "ensemble:logloss") since the
    table's protocol column already fixes the evaluation design."""
    if not wf:
        return
    dates = pd.to_datetime(df["date"])
    wstart = dates.min().date().isoformat()
    wend = dates.max().date().isoformat()
    for model, metrics in wf.items():
        if not isinstance(metrics, dict):
            continue
        for m in METRICS:
            v = metrics.get(m)
            if v is None:
                continue
            storage.log_evaluation(run_id, model_version, league,
                                   "walkforward-expanding-5fold",
                                   wstart, wend, f"{model}:{m}", float(v))
    log.info("evaluations_logged", league=league, run_id=run_id,
             protocol="walkforward-expanding-5fold")
def fit_league(league: str, skip_walkforward: bool = False) -> dict:
    check_feature_version(league)
    feats_path = settings.data_dir / f"features_{league}.csv"
    df = pd.read_csv(feats_path, parse_dates=["date"])
    feature_cols = feature_columns(df)
    meta = json.loads((settings.data_dir / f"features_{league}.meta.json").read_text())
    feature_set_version = meta["feature_logic_version"][:8]

    storage.init_ops_db()  # apply pending migrations (idempotent)
    run_id = storage.start_run(
        league=league,
        params={
            "seed": settings.simulation_seed,
            "skip_walkforward": skip_walkforward,
            "ensemble_method": "log_pool",
            "dc_l2": DC_L2,
            "ml_configs": list(ML_CONFIGS),
            "walkforward_splits": settings.walkforward_splits,
            "recency_half_life_days": settings.recency_half_life_days,
            "dc_xi_candidates": list(DC_XI_CANDIDATES),
            "n_feature_cols": len(feature_cols),
        },
        seed=settings.simulation_seed,
        data_hash=meta["data_hash"],
        feature_set_version=feature_set_version,
        git_sha=_git_sha(),
    )
    try:
        params = _fit_league_body(league, df, feature_cols, meta,
                                  feature_set_version, run_id,
                                  skip_walkforward)
    except Exception:
        storage.finish_run(run_id, "failed")
        raise
    storage.finish_run(run_id, "finished")
    return params


def _fit_league_body(league: str, df: pd.DataFrame, feature_cols: list[str],
                     meta: dict, feature_set_version: str, run_id: str,
                     skip_walkforward: bool) -> dict:
    # PAM feature selection: run `python -m etl.pam_select` first; if the
    # selection file is missing or empty, the full set is used (warning).
    from .pam_select import load_pam_selection
    pam = load_pam_selection(league, feature_cols)
    pam_cols = pam["selected_features"] if pam else None

    params_path = settings.data_dir / f"params_{league}.json"
    existing_params = json.loads(params_path.read_text()) if params_path.exists() else {}

    if skip_walkforward:
        xi = float((existing_params.get("dc") or {}).get("xi", 0.0018))
        wf = existing_params.get("walkforward", {})
        log_pool = existing_params.get("log_pool")
        calib = None
    else:
        wf, calib = walkforward(league, df, feature_cols, xi=None,
                                pam_cols=pam_cols)
        xi = select_dc_xi(df)
        log_pool = calib.get("log_pool") if calib else None
    chosen_ml = wf.get("chosen_ml", existing_params.get("chosen_ml", "xgb_tiny"))

    # Honest call: PAM features train the final model only if they beat the
    # full set walk-forward across ML_CONFIGS. Otherwise the full set stays.
    pam_compare = wf.get("pam_compare") if wf else existing_params.get("feature_mask", {}).get("pam_compare")
    use_pam = bool(pam_compare and pam_compare.get("pam_wins"))
    if pam_cols and not use_pam:
        log.warning("pam_not_better_fallback_full", league=league,
                    **({k: round(v, 4) for k, v in pam_compare.items()
                        if isinstance(v, float)} if pam_compare else {}))
    final_feature_cols = pam_cols if (use_pam and pam_cols) else feature_cols
    X = df[final_feature_cols]
    y = df["result"].to_numpy()

    w = recency_weights(df["date"])
    dc = DixonColesModel()
    if dc.fit(df, xi=xi):
        poisson_model = dc
        dc_params = dc.to_dict()
        poisson_fallback = False
    else:
        log.warning("dc_fit_failed_fallback_glm", league=league)
        poisson_model = PoissonModel().fit(
            X, df["home_goals"].to_numpy(), df["away_goals"].to_numpy(),
            sample_weight=w)
        dc_params = None
        poisson_fallback = True
    ml_model = _fit_ml(
        chosen_ml, X, y, sample_weight=w,
        yh=df["home_goals"].to_numpy(), ya=df["away_goals"].to_numpy(),
    )

    models_dir = settings.data_dir / "models"
    models_dir.mkdir(exist_ok=True)
    if poisson_fallback:
        # Save GLM components, not the wrapper: pickling a custom class
        # defined in a `python -m` entrypoint breaks on load (module is
        # __main__ at save time).
        joblib.dump({"scaler": poisson_model.scaler,
                     "reg_h": poisson_model.reg_h,
                     "reg_a": poisson_model.reg_a},
                    models_dir / f"{league}_poisson.joblib")
    if isinstance(ml_model, (OrdinalLogit, XGBPoissonModel)):
        ml_to_save = ml_model.to_dict()
    elif isinstance(ml_model, WeightedPipeline):
        ml_to_save = Pipeline(ml_model.steps)
    else:
        ml_to_save = ml_model
    joblib.dump(ml_to_save, models_dir / f"{league}_{chosen_ml}.joblib")
    joblib.dump(final_feature_cols, models_dir / f"{league}_features.joblib")

    fix_path = settings.data_dir / f"fixtures_{league}.csv"
    if fix_path.exists():
        fx_stats = pd.read_csv(fix_path, usecols=lambda c: c in {"fixture_id", "hs", "as_", "hst", "ast"})
        if {"fixture_id", "hs", "as_", "hst", "ast"}.issubset(fx_stats.columns):
            df_shots = df.merge(fx_stats, on="fixture_id", how="inner")
            if len(df_shots.dropna(subset=["hs", "as_", "hst", "ast"])) >= 60:
                sm = ShotExpectationModel().fit(df_shots)
                joblib.dump(sm.to_dict(), models_dir / f"{league}_shots.joblib")

    ensemble_weights = (
        {
            "method": "log_pool",
            "w_dc": log_pool["w_dc"],
            "w_ml": log_pool["w_ml"],
            "b": log_pool["b"],
            "dc": log_pool["w_dc"],
            "ml": log_pool["w_ml"],
        }
        if log_pool
        else {"ml": ENSEMBLE_W_ML, "dc": ENSEMBLE_W_DC}
    )

    model_version = f"v{date.today().isoformat()}"
    params = {
        "league": league,
        "model_version": model_version,
        "fit_date": datetime.now(timezone.utc).isoformat(),
        "data_hash": meta["data_hash"],
        "feature_logic_version": meta["feature_logic_version"],
        "feature_set_version": feature_set_version,
        "n_train_rows": len(df),
        "feature_cols": final_feature_cols,
        "chosen_ml": chosen_ml,
        "feature_mask": {
            "source": "pam" if (use_pam and pam_cols) else "full",
            "n_full_features": len(feature_cols),
            "pam_selected_groups": pam["selected_groups"] if pam else existing_params.get("feature_mask", {}).get("pam_selected_groups"),
            "pam_jaccard_stability": pam.get("jaccard_stability") if pam else existing_params.get("feature_mask", {}).get("pam_jaccard_stability"),
            "pam_compare": pam_compare,
        },
        "dc": dc_params,
        "poisson_fallback": poisson_fallback,
        "log_pool": log_pool,
        "ensemble_weights": ensemble_weights,
        "walkforward": wf,
    }
    (settings.data_dir / f"params_{league}.json").write_text(json.dumps(params, indent=1))

    if calib is not None:
        calibration = {
            "league": league,
            "model": "ensemble",
            "model_version": model_version,
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "n_predictions": len(calib["y_true"]),
            "buckets": build_calibration_table(calib["y_true"], calib["p_ensemble"]),
        }
        (settings.data_dir / f"calibration_{league}.json").write_text(
            json.dumps(calibration, indent=1))

    # Experiment tracking: walk-forward metrics per model, then the
    # registry row (staging by default; promotion is manual).
    _log_walkforward_evals(league, df, wf, run_id, model_version)
    storage.upsert_model_registry(
        model_version, league, _git_sha(), feature_set_version,
        meta["data_hash"], stage="staging")
    if wf and isinstance(wf.get("ensemble"), dict):
        log.info("walkforward_compare", league=league,
                 ensemble_logloss=round(wf["ensemble"]["logloss"] or 0, 4),
                 baseline_logloss=round(wf["baseline"]["logloss"] or 0, 4),
                 odds_logloss=(round(wf["odds"]["logloss"], 4)
                               if wf.get("odds", {}).get("logloss") else None),
                 note="staging only; promote with storage.promote_model"
                      " after comparing")

    log.info("fit_done", league=league, chosen_ml=chosen_ml, rows=len(df),
             dc_converged=not poisson_fallback, version=model_version,
             run_id=run_id)
    return params


def load_models(league: str):
    models_dir = settings.data_dir / "models"
    params = json.loads((settings.data_dir / f"params_{league}.json").read_text())
    if params.get("dc"):
        poisson_model = DixonColesModel.from_dict(params["dc"])
    else:
        # Legacy artifact: PoissonRegressor GLM components.
        parts = joblib.load(models_dir / f"{league}_poisson.joblib")
        poisson_model = PoissonModel()
        poisson_model.scaler, poisson_model.reg_h, poisson_model.reg_a = (
            parts["scaler"], parts["reg_h"], parts["reg_a"])
    ml_raw = joblib.load(models_dir / f"{league}_{params['chosen_ml']}.joblib")
    if isinstance(ml_raw, dict):
        if ml_raw.get("_kind") == "ordinal_logit":
            ml_model = OrdinalLogit.from_dict(ml_raw)
        elif ml_raw.get("_kind") == "xgb_poisson":
            ml_model = XGBPoissonModel.from_dict(ml_raw)
        else:
            ml_model = ml_raw
    else:
        ml_model = ml_raw
    feature_cols = joblib.load(models_dir / f"{league}_features.joblib")
    return poisson_model, ml_model, feature_cols, params


def load_shots_model(league: str) -> ShotExpectationModel | None:
    """Load matchup shot/SoT expectation model when present on disk."""
    path = settings.data_dir / "models" / f"{league}_shots.joblib"
    if not path.exists():
        return None
    raw = joblib.load(path)
    return ShotExpectationModel.from_dict(raw) if isinstance(raw, dict) else raw


def predict_upcoming(league: str, pred_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """1X2 probabilities (+ expected goals) for every scheduled fixture."""
    from .features import build_features  # deferred: needs fitted artifacts only
    poisson_model, ml_model, feature_cols, params = load_models(league)
    if pred_df is None:
        pred_df, _ = build_features(league, mode="predict")
    if pred_df.empty:
        return pred_df
    X = pred_df[feature_cols]
    p_ml = _predict_proba_3class(ml_model, X)
    xg_h, xg_a = poisson_model.expected_goals_df(pred_df, feature_cols)

    # Scale expected goals by pre-match player availability / injury drag.
    # Reads ctx_inj_* (horizon-gated by features.py) with fallback to legacy
    # h_injury_drag_* / a_injury_drag_* columns in mocks.
    def _safe_drag(primary: str, legacy: str) -> np.ndarray:
        for col in (primary, legacy):
            if col in pred_df.columns:
                s = pred_df[col]
                if isinstance(s, pd.Series):
                    return np.clip(
                        pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(dtype=float),
                        0.0, 0.20,
                    )
        return np.zeros(len(pred_df), dtype=float)

    h_drag_att = _safe_drag("ctx_inj_att_home", "h_injury_drag_att")
    h_drag_def = _safe_drag("ctx_inj_def_home", "h_injury_drag_def")
    a_drag_att = _safe_drag("ctx_inj_att_away", "a_injury_drag_att")
    a_drag_def = _safe_drag("ctx_inj_def_away", "a_injury_drag_def")

    xg_h_adj = np.clip(xg_h * (1.0 - h_drag_att) * (1.0 + a_drag_def), 0.0, None)
    xg_a_adj = np.clip(xg_a * (1.0 - a_drag_att) * (1.0 + h_drag_def), 0.0, None)

    # Recompute Poisson 1X2 probabilities with adjusted and unadjusted xG (keeping DC rho).
    is_dc = isinstance(poisson_model, DixonColesModel)
    rho = float(poisson_model.params["rho"]) if is_dc else 0.0
    if is_dc:
        p_poisson = _dc_probs_batch(xg_h_adj, xg_a_adj, rho)
        p_poisson_no_inj = _dc_probs_batch(xg_h, xg_a, rho)
    else:
        p_poisson = _normalize_probs(
            np.array([scoreline_to_1x2(lh, la) for lh, la in zip(xg_h_adj, xg_a_adj)])
        )
        p_poisson_no_inj = _normalize_probs(
            np.array([scoreline_to_1x2(lh, la) for lh, la in zip(xg_h, xg_a)])
        )

    cal = params.get("log_pool")
    p_ens = _normalize_probs(blend_ensemble(p_poisson, p_ml, calibrator=cal))
    p_ens_no_inj = _normalize_probs(blend_ensemble(p_poisson_no_inj, p_ml, calibrator=cal))
    xg_h_ens, xg_a_ens = ensemble_expected_goals(xg_h_adj, xg_a_adj, rho, p_ens)

    out = pred_df[["fixture_id", "date", "home", "away"]].copy()
    out["p_away_poisson"], out["p_draw_poisson"], out["p_home_poisson"] = p_poisson.T
    out["p_away_ml"], out["p_draw_ml"], out["p_home_ml"] = p_ml.T
    out["p_away_ens"], out["p_draw_ens"], out["p_home_ens"] = p_ens.T
    out["p_away_ens_no_inj"], out["p_draw_ens_no_inj"], out["p_home_ens_no_inj"] = p_ens_no_inj.T
    out["xg_home"], out["xg_away"] = xg_h_adj, xg_a_adj
    out["xg_home_ens"], out["xg_away_ens"] = xg_h_ens, xg_a_ens
    shots_model = load_shots_model(league)
    if shots_model is not None:
        sh, sa, sth, sta = shots_model.predict(pred_df)
        sh = np.clip(sh * (1.0 - 0.5 * h_drag_att) * (1.0 + 0.5 * a_drag_def), 0.5, 40.0)
        sa = np.clip(sa * (1.0 - 0.5 * a_drag_att) * (1.0 + 0.5 * h_drag_def), 0.5, 40.0)
        sth = np.clip(sth * (1.0 - 0.5 * h_drag_att) * (1.0 + 0.5 * a_drag_def), 0.0, sh)
        sta = np.clip(sta * (1.0 - 0.5 * a_drag_att) * (1.0 + 0.5 * h_drag_def), 0.0, sa)
        out["xs_home"], out["xs_away"] = sh, sa
        out["xsot_home"], out["xsot_away"] = sth, sta
    out["model_version"] = params["model_version"]
    return out


def _fit_league_worker(task: tuple[str, bool]) -> None:
    league, skip_wf = task
    fit_league(league, skip_walkforward=skip_wf)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit per-league Poisson + ML models.")
    parser.add_argument("--leagues", nargs="*", default=settings.league_order,
                        choices=settings.league_order)
    parser.add_argument("--skip-walkforward", action="store_true")
    args = parser.parse_args(argv)
    if len(args.leagues) > 1:
        import concurrent.futures
        # One thread per league worker; see _ml_n_jobs.
        os.environ.setdefault("GOALDIFF_ML_N_JOBS", "1")
        workers = min(len(args.leagues), 4)
        tasks = [(lg, args.skip_walkforward) for lg in args.leagues]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            list(executor.map(_fit_league_worker, tasks))
    else:
        for league in args.leagues:
            fit_league(league, skip_walkforward=args.skip_walkforward)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
