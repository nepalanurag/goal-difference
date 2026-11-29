"""Refresh: the daily matchday updater (also the GitHub Action entrypoint).

Steps:
  1. Pull latest finished fixtures (FPL for PL, current-season CSVs for all).
  2. Accumulate European fixtures via api-football date queries.
  3. Refresh team news (FPL for PL; lineup-based absence detection for others).
  4. Hash the finished-fixture set across all 5 leagues; compare with
     data/last_refresh.json. Unchanged -> exit 0 quietly.
  5. Changed -> full rebuild: validate -> players -> team_news -> h2h ->
     features -> pam_select (when stale/missing for feature_set_version) ->
     fit -> simulate -> ledgers -> site, then the caller commits docs/ + data/.

Only keyless sources are used except the api-football European accumulation
(~9 requests/day via the API_FOOTBALL_KEY repo secret in CI).

Usage: python -m etl.refresh [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date, datetime, timezone

import pandas as pd

from .config import settings
from .logging_setup import get_logger
from .manifest import write_manifest
from .storage import finish_ingest_run, init_ops_db, start_ingest_run

log = get_logger(__name__)

WALKFORWARD_REFRESH_DAYS = 7

PIPELINE = [
    (["extract"], "extract"),
    (["validate"], "validate"),
    (["players", "--parts", "a", "c", "d", "e"], "players"),
    (["team_news"], "team_news"),
    (["h2h"], "h2h"),
    (["features"], "features"),
    (["pam_select"], "pam_select"),
    (["fit"], "fit"),
    (["simulate"], "simulate"),
    (["ai_forecaster"], "ai_forecaster"),  # appends to ledgers + scores + memo
    (["build_site"], "build_site"),
]


def _calibration_is_fresh(max_age_days: int = WALKFORWARD_REFRESH_DAYS) -> bool:
    """True when every league's calibration file exists and is < max_age_days old."""
    now = datetime.now(timezone.utc)
    for league in settings.league_order:
        p = settings.data_dir / f"calibration_{league}.json"
        if not p.exists():
            return False
        try:
            computed = datetime.fromisoformat(json.loads(p.read_text())["computed_at"])
            if computed.tzinfo is None:
                computed = computed.replace(tzinfo=timezone.utc)
            if (now - computed).total_seconds() >= max_age_days * 86400:
                return False
        except Exception:
            return False
    return True


def _current_feature_version(league: str) -> tuple[str | None, str | None]:
    """Return (feature_logic_version, feature_set_version) from features meta."""
    meta_p = settings.data_dir / f"features_{league}.meta.json"
    if not meta_p.exists():
        return None, None
    try:
        flv = json.loads(meta_p.read_text()).get("feature_logic_version")
    except Exception:
        return None, None
    if not flv:
        return None, None
    return str(flv), str(flv)[:8]


def _feature_versions_match() -> bool:
    """True when every league's params match the current features meta version."""
    for league in settings.league_order:
        flv, fsv = _current_feature_version(league)
        params_p = settings.data_dir / f"params_{league}.json"
        if not flv or not params_p.exists():
            return False
        try:
            params = json.loads(params_p.read_text())
        except Exception:
            return False
        if params.get("feature_logic_version"):
            if params["feature_logic_version"] != flv:
                return False
        elif params.get("feature_set_version") != fsv:
            return False
    return True


def _pam_stale_leagues(max_age_days: int = WALKFORWARD_REFRESH_DAYS) -> list[str]:
    """Leagues whose pam_selection_{league}.json is missing, aged, or stale for
    the current feature_set_version / feature column set."""
    from .features import feature_columns

    now = datetime.now(timezone.utc)
    stale: list[str] = []
    for league in settings.league_order:
        pam_p = settings.data_dir / f"pam_selection_{league}.json"
        feats_p = settings.data_dir / f"features_{league}.csv"
        flv, fsv = _current_feature_version(league)
        if not pam_p.exists() or not feats_p.exists() or not fsv:
            stale.append(league)
            continue
        try:
            pam = json.loads(pam_p.read_text())
            computed = datetime.fromisoformat(pam["computed_at"])
            if computed.tzinfo is None:
                computed = computed.replace(tzinfo=timezone.utc)
            if (now - computed).total_seconds() >= max_age_days * 86400:
                stale.append(league)
                continue
        except Exception:
            stale.append(league)
            continue

        # Version match: prefer version recorded in PAM JSON when available;
        # fall back to checking params_{league}.json against current features meta.
        pam_fsv = pam.get("feature_set_version")
        pam_flv = pam.get("feature_logic_version")
        if pam_flv is not None and pam_flv != flv:
            stale.append(league)
            continue
        if pam_fsv is not None and pam_fsv != fsv:
            stale.append(league)
            continue
        if pam_flv is None and pam_fsv is None:
            params_p = settings.data_dir / f"params_{league}.json"
            if not params_p.exists():
                stale.append(league)
                continue
            try:
                params = json.loads(params_p.read_text())
            except Exception:
                stale.append(league)
                continue
            if params.get("feature_set_version") != fsv:
                stale.append(league)
                continue

        # Column-set match: catches feature schema edits even if versions match.
        try:
            hdr = pd.read_csv(feats_p, nrows=0)
            expected_cols = set(feature_columns(hdr))
            pam_cols = {
                c for cols in (pam.get("groups") or {}).values() for c in cols
            }
            if pam_cols != expected_cols:
                stale.append(league)
                continue
        except Exception:
            stale.append(league)
            continue
    return stale


def finished_hash() -> str:
    """Hash of the fixture set across all leagues (finished results + scheduled calendar)."""
    h = hashlib.sha1()
    for league in settings.league_order:
        path = settings.data_dir / f"fixtures_{league}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        fin = df[df["status"] == "finished"][
            ["fixture_id", "home_goals", "away_goals"]].sort_values("fixture_id")
        h.update(fin.to_csv(index=False).encode())
        sched = df[df["status"] != "finished"][
            ["fixture_id", "date"]].sort_values("fixture_id")
        h.update(sched.to_csv(index=False).encode())
    return h.hexdigest()[:16]


def run_module(args: list[str]) -> None:
    cmd = [sys.executable, "-m", f"etl.{args[0]}", *args[1:]]
    log.info("pipeline_step", module=args[0])
    proc = subprocess.run(cmd, cwd=settings.repo_root)
    if proc.returncode != 0:
        raise RuntimeError(f"etl.{args[0]} failed (exit {proc.returncode})")


def _fixture_row_total() -> int:
    total = 0
    for league in settings.league_order:
        path = settings.data_dir / f"fixtures_{league}.csv"
        if path.exists():
            total += sum(1 for _ in path.open()) - 1  # minus header
    return total


def _refresh(args: argparse.Namespace) -> tuple[int, str]:
    """Run the pipeline body. Returns (exit_code, notes)."""
    # Pull latest fixtures.
    run_module(["extract"])

    new_hash = finished_hash()
    state_path = settings.data_dir / "last_refresh.json"
    old = json.loads(state_path.read_text()) if state_path.exists() else {}
    if not args.force and old.get("finished_hash") == new_hash:
        log.info("refresh_noop", finished_hash=new_hash)
        return 0, "noop: finished-fixture hash unchanged"

    log.info("refresh_changed", old_hash=old.get("finished_hash"),
             new_hash=new_hash)
    write_manifest()
    # Full rebuild in dependency order:
    # validate -> players -> team_news -> h2h -> features -> pam_select ->
    # fit -> simulate -> ai_forecaster -> build_site
    ran_pam = False
    for step in PIPELINE[1:]:
        cmd = list(step[0])
        if cmd[0] == "pam_select":
            stale_leagues = _pam_stale_leagues()
            if not stale_leagues:
                log.info("pam_select_skipped_fresh")
                continue
            cmd.extend(["--leagues", *stale_leagues])
            ran_pam = True
        elif cmd[0] == "fit":
            skip_wf = (
                (not ran_pam)
                and _calibration_is_fresh()
                and _feature_versions_match()
            )
            if skip_wf:
                cmd.append("--skip-walkforward")
        run_module(cmd)

    state_path.write_text(json.dumps({
        "finished_hash": new_hash,
        "refreshed_at": datetime.now(timezone.utc).isoformat(),
        "date": date.today().isoformat(),
    }, indent=1))
    log.info("refresh_done", finished_hash=new_hash)
    return 0, f"rebuilt: finished_hash={new_hash}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hash-gated daily refresh.")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if the fixture hash is unchanged.")
    args = parser.parse_args(argv)

    init_ops_db()
    run_id = start_ingest_run(notes=f"refresh argv={argv or []}")
    rows_in = _fixture_row_total()
    try:
        code, notes = _refresh(args)
    except Exception as exc:  # noqa: BLE001 - record then re-raise
        finish_ingest_run(run_id, "failed", rows_in=rows_in,
                          notes=f"{type(exc).__name__}: {exc}"[:500])
        raise
    finish_ingest_run(run_id, "finished", rows_in=rows_in,
                      rows_out=_fixture_row_total(), notes=notes)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
