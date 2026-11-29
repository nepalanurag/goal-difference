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
import subprocess
from datetime import date, datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, softmax
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import storage
from .config import settings
from .features import feature_columns, feature_logic_version
from .logging_setup import get_logger

log = get_logger(__name__)

LABELS = [0, 1, 2]  # away, draw, home
EPS = 1e-6

# Legacy linear-pool weights (kept for 2-arg blend_ensemble backward compat).
ENSEMBLE_W_ML = 0.6
ENSEMBLE_W_DC = 0.4

DC_L2 = 0.08
LOG_POOL_REG_W = 0.3
LOG_POOL_REG_B = 2.5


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
                    l2: float = DC_L2) -> dict | None:
    """Weighted MLE of per-league DC params with time-decay xi and L2 shrinkage.

    Time-decay weights are normalized to mean 1.0 before optimizing mean NLL
    plus a light Gaussian L2 penalty on team attack/defense parameters, and a
    promoted-team empirical prior (lower quartile) is stored for unseen clubs.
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
    days_ago = (dts.max() - dts).dt.total_seconds().to_numpy() / 86400.0
    n = len(teams)
    w = np.exp(-xi * days_ago)
    w_mean = float(w.mean())
    if w_mean > 0:
        w = w / w_mean

    m00 = (hg == 0) & (ag == 0)
    m10 = (hg == 1) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m11 = (hg == 1) & (ag == 1)
    pois_h = gammaln(hg + 1)
    pois_a = gammaln(ag + 1)

    def _weighted_ll(theta: np.ndarray) -> np.ndarray:
        ha, rho = theta[0], theta[1]
        att, dfn = theta[2:2 + n], theta[2 + n:2 + 2 * n]
        lh = np.exp(ha + att[hi] - dfn[ai])
        la = np.exp(att[ai] - dfn[hi])
        tau = np.ones_like(hg)
        tau[m00] = 1.0 - lh[m00] * la[m00] * rho
        tau[m10] = 1.0 + la[m10] * rho
        tau[m01] = 1.0 + lh[m01] * rho
        tau[m11] = 1.0 - rho
        tau = np.clip(tau, 1e-9, None)
        return (hg * np.log(np.clip(lh, EPS, None)) - lh - pois_h
                + ag * np.log(np.clip(la, EPS, None)) - la - pois_a
                + np.log(tau))

    def nll(theta: np.ndarray) -> float:
        att, dfn = theta[2:2 + n], theta[2 + n:2 + 2 * n]
        pen = 0.5 * l2 * float(np.mean(att ** 2) + np.mean(dfn ** 2))
        return float(-np.mean(w * _weighted_ll(theta))) + pen

    x0 = np.zeros(2 + 2 * n)
    x0[0], x0[1] = 0.2, -0.05
    bounds = [(-1.0, 1.0), (-0.15, 0.15)] + [(-2.5, 2.5)] * (2 * n)
    try:
        res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 500})
    except Exception:
        return None
    if not res.success or not np.isfinite(res.fun):
        return None
    # Mean-zero identifiability: demean strengths, fold the shift into
    # home_adv so every lambda is unchanged.
    raw_att, raw_dfn = res.x[2:2 + n], res.x[2 + n:2 + 2 * n]
    ma, md = float(raw_att.mean()), float(raw_dfn.mean())
    att_dict = {t: float(v) for t, v in zip(teams, raw_att - ma)}
    dfn_dict = {t: float(v) for t, v in zip(teams, raw_dfn - md)}
    prior_att = float(np.quantile(list(att_dict.values()), 0.25))
    prior_dfn = float(np.quantile(list(dfn_dict.values()), 0.25))
    return {
        "teams": teams,
        "attack": att_dict,
        "defense": dfn_dict,
        "home_adv": float(res.x[0] + ma - md),
        "rho": float(res.x[1]),
        "xi": float(xi),
        "l2": float(l2),
        "prior_attack": prior_att,
        "prior_defense": prior_dfn,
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


def fit_log_pool(p_dc: np.ndarray, p_ml: np.ndarray, y: np.ndarray,
                 sample_weight: np.ndarray | None = None,
                 reg_w: float = LOG_POOL_REG_W,
                 reg_b: float = LOG_POOL_REG_B) -> dict:
    """Fit regularized logarithmic opinion pool + temperature/bias calibrator:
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
        wd, wm = theta[0], theta[1]
        b = theta[2:5]
        z = wd * ldc + wm * lml + b[None, :]
        nll = -float(np.mean(w * (z[idx, y_arr] - logsumexp(z, axis=1))))
        pen = (0.5 * reg_w * float((wd - 0.5) ** 2 + (wm - 0.5) ** 2)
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
    """Blend DC and ML 1X2 probabilities via log-pool calibrator if given,
    else legacy linear pool (kept backward compatible for raw-array callers)."""
    if calibrator is not None and "w_dc" in calibrator and "w_ml" in calibrator:
        return apply_log_pool(p_dc, p_ml, calibrator)
    return ENSEMBLE_W_ML * p_ml + ENSEMBLE_W_DC * p_dc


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
            df["date"], xi, l2=l2)
        return self.params is not None

    def lambdas(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        assert p is not None, "DixonColesModel not fitted"
        att = p["attack"]
        dfn = p["defense"]
        prior_att = float(p.get("prior_attack", 0.0))
        prior_dfn = float(p.get("prior_defense", 0.0))
        homes = df["home"].tolist()
        aways = df["away"].tolist()
        lh = np.exp(p["home_adv"]
                    + np.array([att.get(t, prior_att) for t in homes])
                    - np.array([dfn.get(t, prior_dfn) for t in aways]))
        la = np.exp(np.array([att.get(t, prior_att) for t in aways])
                    - np.array([dfn.get(t, prior_dfn) for t in homes]))
        return np.clip(lh, EPS, None), np.clip(la, EPS, None)

    def grids(self, df: pd.DataFrame) -> list[np.ndarray]:
        rho = self.params["rho"]
        return [dc_scoreline_grid(h, a, rho)
                for h, a in zip(*self.lambdas(df))]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([grid_to_1x2(g) for g in self.grids(df)])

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


def make_ml(kind: str):
    """Named ML configs. Small-data regime: strong regularization wins
    (chosen per league by walk-forward log-loss)."""
    if kind == "xgb_tiny":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.1,
                             min_child_weight=20, random_state=42, n_jobs=4,
                             eval_metric="mlogloss")
    if kind == "xgb_reg":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                             min_child_weight=10, subsample=0.7,
                             colsample_bytree=0.7, reg_lambda=5.0,
                             random_state=42, n_jobs=4, eval_metric="mlogloss")
    if kind == "xgb_base":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=1.0, random_state=42, n_jobs=4,
                             eval_metric="mlogloss")
    if kind == "lgbm_a":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100, num_leaves=15,
                              learning_rate=0.05, min_child_samples=50,
                              random_state=42, n_jobs=4, verbose=-1)
    if kind == "lgbm_b":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=200, num_leaves=31,
                              learning_rate=0.03, min_child_samples=30,
                              random_state=42, n_jobs=4, verbose=-1)
    if kind == "multinomial_ridge":
        return WeightedPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.015, max_iter=1000)),
        ])
    raise ValueError(f"unknown ML config: {kind!r}")


ML_CONFIGS = (
    "xgb_tiny", "xgb_reg", "xgb_base", "lgbm_a", "lgbm_b", "multinomial_ridge",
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
                  preds_store: dict[str, list[np.ndarray]]) -> None:
    for kind in ML_CONFIGS:
        clf = make_ml(kind).fit(Xtr, ytr, sample_weight=wtr)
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
        clf = make_ml(ml_best).fit(X_tr.iloc[itr], y_tr[itr], sample_weight=iw)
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

    for tr, te in tscv.split(X):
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

        _eval_ml_fold(Xtr, Xte, y[tr], yte, w, full_agg, p_ml_full_folds)
        if use_pam_compare:
            _eval_ml_fold(Xtr[pam_cols], Xte[pam_cols], y[tr], yte, w,
                          pam_agg, p_ml_pam_folds)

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
    ml_model = make_ml(chosen_ml).fit(X, y, sample_weight=w)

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
    ml_to_save = (Pipeline(ml_model.steps)
                  if isinstance(ml_model, WeightedPipeline) else ml_model)
    joblib.dump(ml_to_save, models_dir / f"{league}_{chosen_ml}.joblib")
    joblib.dump(final_feature_cols, models_dir / f"{league}_features.joblib")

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
    ml_model = joblib.load(models_dir / f"{league}_{params['chosen_ml']}.joblib")
    feature_cols = joblib.load(models_dir / f"{league}_features.joblib")
    return poisson_model, ml_model, feature_cols, params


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
                        0.0, 0.40,
                    )
        return np.zeros(len(pred_df), dtype=float)

    h_drag_att = _safe_drag("ctx_inj_att_home", "h_injury_drag_att")
    h_drag_def = _safe_drag("ctx_inj_def_home", "h_injury_drag_def")
    a_drag_att = _safe_drag("ctx_inj_att_away", "a_injury_drag_att")
    a_drag_def = _safe_drag("ctx_inj_def_away", "a_injury_drag_def")

    xg_h_adj = np.clip(xg_h * (1.0 - h_drag_att) * (1.0 + a_drag_def), 0.0, None)
    xg_a_adj = np.clip(xg_a * (1.0 - a_drag_att) * (1.0 + h_drag_def), 0.0, None)

    # Recompute Poisson 1X2 probabilities with adjusted xG (keeping DC rho).
    is_dc = isinstance(poisson_model, DixonColesModel)
    rho = float(poisson_model.params["rho"]) if is_dc else 0.0
    p_pois_list = []
    for lh, la in zip(xg_h_adj, xg_a_adj):
        if is_dc:
            pa, pd_, ph = grid_to_1x2(dc_scoreline_grid(lh, la, rho))
        else:
            pa, pd_, ph = scoreline_to_1x2(lh, la)
        p_pois_list.append([pa, pd_, ph])
    p_poisson = _normalize_probs(np.array(p_pois_list))

    p_ens = _normalize_probs(
        blend_ensemble(p_poisson, p_ml, calibrator=params.get("log_pool"))
    )

    out = pred_df[["fixture_id", "date", "home", "away"]].copy()
    out["p_away_poisson"], out["p_draw_poisson"], out["p_home_poisson"] = p_poisson.T
    out["p_away_ml"], out["p_draw_ml"], out["p_home_ml"] = p_ml.T
    out["p_away_ens"], out["p_draw_ens"], out["p_home_ens"] = p_ens.T
    out["xg_home"], out["xg_away"] = xg_h_adj, xg_a_adj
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
