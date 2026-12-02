"""Per-league prediction ledgers at data/predictions_ledger_{league}.csv.

Lifecycle:
  init    create the empty ledger (header only)
  append  add one row per fixture with the three models' 1X2 probabilities
  score   join actual results, append result + log-loss per model +
          a calibration band (decile of the ensemble's predicted-outcome
          probability, e.g. "0.5-0.6")

result encoding: 0 = away win, 1 = draw, 2 = home win.
Probabilities are clipped to [1e-6, 1 - 1e-6] before log-loss.

Usage:
    python -m etl.ledger --init [--leagues pl laliga]
    python -m etl.ledger --score --results data/results_pl.csv [--leagues pl]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import settings
from .logging_setup import get_logger

log = get_logger(__name__)

LEDGER_COLS = [
    "fixture_date", "forecast_date", "lead_days", "home", "away",
    "p_home_poisson", "p_draw_poisson", "p_away_poisson",
    "p_home_ml", "p_draw_ml", "p_away_ml",
    "p_home_ens", "p_draw_ens", "p_away_ens",
    "p_home_ens_no_inj", "p_draw_ens_no_inj", "p_away_ens_no_inj",
    "model_version",
]
SCORE_COLS = [
    "result", "logloss_poisson", "logloss_ml", "logloss_ens",
    "rps_ens", "brier_ens", "market_logloss", "calibration_band",
]
KEY_COLS = ["fixture_date", "home", "away"]

EPS = 1e-6
RESULT_TO_PROB = {0: "away", 1: "draw", 2: "home"}


def _ledger_path(league: str, path: Path | None = None) -> Path:
    if path is not None:
        return path
    if league not in settings.leagues:
        raise ValueError(f"unknown league: {league}")
    return settings.data_dir / f"predictions_ledger_{league}.csv"


def init_ledger(league: str, path: Path | None = None) -> Path:
    """Create the empty ledger file. Leaves an existing ledger untouched."""
    ledger_path = _ledger_path(league, path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if ledger_path.exists():
        log.warning("ledger_exists", league=league, path=str(ledger_path))
        return ledger_path
    pd.DataFrame(columns=LEDGER_COLS).to_csv(ledger_path, index=False)
    log.info("ledger_initialized", league=league, path=str(ledger_path))
    return ledger_path


def _align_schema(df: pd.DataFrame, include_score: bool = False) -> pd.DataFrame:
    cols = list(LEDGER_COLS)
    if include_score or any(c in df.columns for c in SCORE_COLS):
        cols.extend(SCORE_COLS)
    out = df.reindex(columns=cols)
    if "calibration_band" in out.columns:
        out["calibration_band"] = out["calibration_band"].fillna("unknown")
    return out


def _read_ledger(ledger_path: Path) -> pd.DataFrame:
    if not ledger_path.exists():
        raise FileNotFoundError(f"ledger not found: {ledger_path} (run --init)")
    return pd.read_csv(ledger_path, dtype={c: str for c in KEY_COLS})


def _prepare_rows_df(rows: list[dict]) -> pd.DataFrame:
    for i, row in enumerate(rows):
        missing = [c for c in KEY_COLS if c not in row]
        if missing:
            raise ValueError(f"row {i} missing keys: {missing}")
    new = pd.DataFrame(rows)
    for side in ("home", "draw", "away"):
        ni_col = f"p_{side}_ens_no_inj"
        if ni_col not in new.columns and f"p_{side}_ens" in new.columns:
            new[ni_col] = new[f"p_{side}_ens"]
    if "forecast_date" not in new.columns:
        new["forecast_date"] = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    if "lead_days" not in new.columns:
        fdt = pd.to_datetime(new["fixture_date"], errors="coerce")
        rcdt = pd.to_datetime(new["forecast_date"], errors="coerce")
        new["lead_days"] = (fdt - rcdt).dt.days
    return new.reindex(columns=LEDGER_COLS)


def append_predictions(league: str, rows: list[dict],
                       path: Path | None = None) -> int:
    """Append prediction rows idempotently. Each row must carry fixture_date/home/away."""
    new = _prepare_rows_df(rows)
    ledger_path = init_ledger(league, path)
    key = KEY_COLS + ["model_version"]
    new = new.drop_duplicates(subset=key, keep="last")
    existing = _read_ledger(ledger_path)
    has_score = any(c in existing.columns for c in SCORE_COLS)
    target_cols = _align_schema(existing, include_score=has_score).columns.tolist()
    needs_rewrite = list(existing.columns) != target_cols
    if not existing.empty:
        seen = set(map(tuple, existing[key].astype(str).to_numpy()))
        new = new[~new[key].astype(str).apply(tuple, axis=1).isin(seen)]
    if needs_rewrite or (has_score and not new.empty):
        parts = [_align_schema(existing, include_score=has_score)]
        if not new.empty:
            parts.append(_align_schema(new, include_score=has_score))
        pd.concat(parts, ignore_index=True).to_csv(ledger_path, index=False)
    elif not new.empty:
        new.to_csv(ledger_path, mode="a", header=False, index=False)
    log.info("predictions_appended", league=league, n=len(new),
             path=str(ledger_path))
    return len(new)


def upsert_predictions(league: str, rows: list[dict],
                       path: Path | None = None) -> int:
    """Update unscored predictions in-place up to kickoff; preserve scored rows."""
    if not rows:
        return 0
    new = _prepare_rows_df(rows).drop_duplicates(subset=KEY_COLS, keep="last")
    ledger_path = init_ledger(league, path)
    existing = _read_ledger(ledger_path)
    if existing.empty:
        new.to_csv(ledger_path, index=False)
        return len(new)

    has_score = any(c in existing.columns for c in SCORE_COLS)
    aligned = _align_schema(existing, include_score=has_score)
    res_num = pd.to_numeric(aligned.get("result"), errors="coerce") if "result" in aligned.columns else pd.Series(np.nan, index=aligned.index)
    scored_part = aligned[res_num.notna()].copy()
    unscored_part = aligned[res_num.isna()].copy()

    scored_keys = set(map(tuple, scored_part[KEY_COLS].astype(str).to_numpy())) if not scored_part.empty else set()
    new = new[~new[KEY_COLS].astype(str).apply(tuple, axis=1).isin(scored_keys)]
    if new.empty:
        return 0

    upd_keys = set(map(tuple, new[KEY_COLS].astype(str).to_numpy()))
    keep_unscored = unscored_part[
        ~unscored_part[KEY_COLS].astype(str).apply(tuple, axis=1).isin(upd_keys)
    ] if not unscored_part.empty else unscored_part
    combined = pd.concat(
        [scored_part, keep_unscored, _align_schema(new, include_score=has_score)],
        ignore_index=True,
    )
    combined.to_csv(ledger_path, index=False)
    log.info("predictions_upserted", league=league, n=len(new), path=str(ledger_path))
    return len(new)


def _logloss(probs: pd.DataFrame, results: pd.Series, suffix: str) -> pd.Series:
    """Natural-log loss of one model's 1X2 probabilities vs the result."""
    outcome = results.astype(int).map(RESULT_TO_PROB)  # 0/1/2 -> away/draw/home
    picked = pd.Series(np.nan, index=probs.index)
    for code, side in RESULT_TO_PROB.items():
        col = f"p_{side}_{suffix}"
        picked = picked.where(outcome != side,
                              probs[col].astype(float).clip(EPS, 1 - EPS))
    return -np.log(picked)


def _rps_ens_rowwise(probs: pd.DataFrame, results: pd.Series) -> pd.Series:
    p = probs[["p_away_ens", "p_draw_ens", "p_home_ens"]].astype(float).to_numpy()
    y = results.astype(int).to_numpy()
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    cdf_p = np.cumsum(p, axis=1)[:, :2]
    cdf_o = np.cumsum(oh, axis=1)[:, :2]
    return pd.Series(0.5 * np.sum((cdf_p - cdf_o) ** 2, axis=1), index=probs.index)


def _brier_ens_rowwise(probs: pd.DataFrame, results: pd.Series) -> pd.Series:
    p = probs[["p_away_ens", "p_draw_ens", "p_home_ens"]].astype(float).to_numpy()
    y = results.astype(int).to_numpy()
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return pd.Series(np.sum((p - oh) ** 2, axis=1), index=probs.index)


def _market_logloss_rowwise(probs: pd.DataFrame, results: pd.Series) -> pd.Series:
    mcols = ["market_p_away", "market_p_draw", "market_p_home"]
    if not all(c in probs.columns for c in mcols):
        return pd.Series(np.nan, index=probs.index)
    mp = probs[mcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = results.astype(int).to_numpy()
    picked = mp[np.arange(len(y)), y]
    valid = np.isfinite(picked) & (picked > 0.0)
    out = np.full(len(y), np.nan, dtype=float)
    out[valid] = -np.log(np.clip(picked[valid], EPS, 1.0 - EPS))
    return pd.Series(out, index=probs.index)


def _calibration_band(ens: pd.DataFrame) -> pd.Series:
    top = ens[[f"p_{s}_ens" for s in ("home", "draw", "away")]].astype(float).max(axis=1)
    lo = np.floor(top.fillna(-1) * 10).clip(0, 9).astype("int64") / 10
    band = lo.map(lambda x: f"{x:.1f}-{x + 0.1:.1f}")
    return band.where(top.notna(), "unknown")


def score_league(league: str, results: pd.DataFrame,
                 path: Path | None = None) -> pd.DataFrame:
    """Join results onto the ledger and write back the scored columns."""
    ledger_path = _ledger_path(league, path)
    ledger = _align_schema(_read_ledger(ledger_path), include_score=True)

    needed = KEY_COLS + ["result"]
    missing = [c for c in needed if c not in results.columns]
    if missing:
        raise ValueError(f"results missing columns: {missing}")

    res_cols = list(needed)
    for mc in ("market_p_home", "market_p_draw", "market_p_away"):
        if mc in results.columns:
            res_cols.append(mc)
    res = results[res_cols].copy()
    res[KEY_COLS] = res[KEY_COLS].astype(str)
    res = res.drop_duplicates(subset=KEY_COLS, keep="last")
    # Preserve existing result values cleanly while letting results be source of truth.
    ledger_nores = ledger.drop(columns=["result"], errors="ignore")
    merged = ledger_nores.merge(res, on=KEY_COLS, how="left", indicator=True)

    unmatched = res.merge(ledger[KEY_COLS], on=KEY_COLS, how="left",
                          indicator=True)
    n_unmatched = int((unmatched["_merge"] == "left_only").sum())
    if n_unmatched:
        log.warning("results_without_predictions", league=league,
                    n=n_unmatched)

    scored = merged.drop(columns=["_merge"]).copy()
    has_result = scored["result"].notna()
    for suffix in ("poisson", "ml", "ens"):
        scored.loc[has_result, f"logloss_{suffix}"] = _logloss(
            scored.loc[has_result], scored.loc[has_result, "result"], suffix)
    if has_result.any():
        scored.loc[has_result, "rps_ens"] = _rps_ens_rowwise(
            scored.loc[has_result], scored.loc[has_result, "result"])
        scored.loc[has_result, "brier_ens"] = _brier_ens_rowwise(
            scored.loc[has_result], scored.loc[has_result, "result"])
        mll = _market_logloss_rowwise(scored.loc[has_result], scored.loc[has_result, "result"])
        if "market_logloss" in scored.columns:
            prev_mll = pd.to_numeric(scored.loc[has_result, "market_logloss"], errors="coerce")
            scored.loc[has_result, "market_logloss"] = mll.where(mll.notna(), prev_mll)
        else:
            scored.loc[has_result, "market_logloss"] = mll
    scored.loc[has_result, "calibration_band"] = _calibration_band(
        scored.loc[has_result])

    scored_out = scored.drop(columns=["market_p_home", "market_p_draw", "market_p_away"], errors="ignore")
    scored_out = _align_schema(scored_out, include_score=True)
    scored_out.to_csv(ledger_path, index=False)
    n = int(has_result.sum())
    log.info("ledger_scored", league=league, scored=n, total=len(scored_out))
    return scored_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--init", action="store_true", help="create empty ledgers")
    group.add_argument("--score", action="store_true",
                       help="score ledgers against a results CSV")
    parser.add_argument("--results", type=Path, default=None,
                        help="results CSV (required with --score)")
    parser.add_argument("--leagues", nargs="*", default=settings.league_order,
                        help="league slugs (default: all)")
    args = parser.parse_args(argv)

    if args.score and args.results is None:
        parser.error("--score requires --results")

    for league in args.leagues:
        try:
            if args.init:
                init_ledger(league)
            else:
                results = pd.read_csv(args.results,
                                      dtype={c: str for c in KEY_COLS})
                results["result"] = results["result"].astype(int)
                score_league(league, results)
        except (FileNotFoundError, ValueError) as exc:
            log.error("ledger_error", league=league, error=str(exc))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
