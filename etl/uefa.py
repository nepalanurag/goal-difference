"""UEFA competition and league fixtures via ESPN's hidden scoreboard API.

Free, no key. Replaces the api-football European accumulator (the free tier
blocks the current season). Uses batch monthly ?dates=YYYYMM queries.

Team names are ESPN display names ("Atlético Madrid", "Internazionale");
they are canonicalized via team_names.canonicalize_espn so European
history joins cleanly against league fixtures. Non-top-5 clubs keep their
ESPN name (they simply never match a league team in load_european).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import urllib.request
from datetime import date, timedelta

from .logging_setup import get_logger
from .team_names import TOP5_TEAMS, canonicalize_espn

log = get_logger(__name__)

ESPN_SLUGS = {
    "UCL": "uefa.champions",
    "UEL": "uefa.europa",
}

# Secondary UEFA + major Top-5 domestic cups used strictly internally for
# physical rest_days and 14-day congestion counts (never shown on europe.html).
CONGESTION_CUP_SLUGS = {
    "UECL": "uefa.europa.conf",
    "FA_CUP": "eng.fa",
    "EFL_CUP": "eng.league_cup",
    "COPA_REY": "esp.copa_del_rey",
    "DFB_POKAL": "ger.dfb_pokal",
    "COPPA_ITALIA": "ita.coppa_italia",
    "COUPE_FRANCE": "fra.coupe_de_france",
}

# Domestic league slugs for real fixture data (replaces schedule reconstruction).
LEAGUE_SLUGS = {
    "pl": "eng.1",
    "laliga": "esp.1",
    "bundesliga": "ger.1",
    "seriea": "ita.1",
    "ligue1": "fra.1",
}

_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
_FINISHED_EXACT = {"STATUS_FULL_TIME"}


def _is_finished(status_name: str) -> bool:
    name = (status_name or "").upper()
    return name in _FINISHED_EXACT or name.startswith("STATUS_FINAL")


def _get_json(url: str, timeout: int = 30) -> dict | None:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept-Encoding": "gzip",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            return json.loads(raw)
    except Exception as exc:
        log.warning("espn_request_failed", url=url, error=str(exc)[:160])
        return None


def _to_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_event(event: dict, competition: str) -> dict | None:
    try:
        comps = event["competitions"][0]
        competitors = comps["competitors"]
        home = next(c for c in competitors if c.get("homeAway") == "home")
        away = next(c for c in competitors if c.get("homeAway") == "away")
    except (KeyError, IndexError, StopIteration):
        log.warning("espn_event_parse_failed", event_id=event.get("id"))
        return None
    status_name = comps.get("status", {}).get("type", {}).get("name", "")
    finished = _is_finished(status_name)
    return {
        "fixture_id": f"espn-{event.get('id')}",
        "date": (event.get("date") or "")[:10],
        "competition": competition,
        "home": canonicalize_espn(home["team"]["displayName"]),
        "away": canonicalize_espn(away["team"]["displayName"]),
        "home_goals": _to_int(home.get("score")) if finished else None,
        "away_goals": _to_int(away.get("score")) if finished else None,
        "status": "finished" if finished else "scheduled",
    }


def _months_between(start_date: str, end_date: str) -> list[str]:
    """Return sorted distinct 'YYYYMM' strings spanning [start_date, end_date]."""
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    cur = start.replace(day=1)
    months = []
    while cur <= end:
        months.append(cur.strftime("%Y%m"))
        cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    return months


def _fetch_espn_competitions(
    slugs: dict[str, str],
    start_date: str,
    end_date: str,
    top5_only: bool = True,
    log_event: str = "espn_uefa_fetched",
) -> list[dict]:
    """Fetch fixtures across an ESPN slug map for [start_date, end_date]."""
    rows: list[dict] = []
    seen: set[str] = set()
    months = _months_between(start_date, end_date)
    queries = [(ym, comp, slug) for ym in months for comp, slug in slugs.items()]

    def _fetch_one(q: tuple[str, str, str]) -> tuple[str, dict | None]:
        ym, comp, slug = q
        return comp, _get_json(f"{_BASE}/{slug}/scoreboard?dates={ym}&limit=100")

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_fetch_one, queries))

    for comp, data in results:
        if not data:
            continue
        for event in data.get("events", []):
            row = _parse_event(event, comp)
            if not (row and row["date"] and start_date <= row["date"] <= end_date):
                continue
            if top5_only and row["home"] not in TOP5_TEAMS and row["away"] not in TOP5_TEAMS:
                continue
            if row["fixture_id"] not in seen:
                seen.add(row["fixture_id"])
                rows.append(row)
    rows.sort(key=lambda r: r["date"])
    log.info(log_event, start=start_date, end=end_date, top5_only=top5_only, n=len(rows))
    return rows


def fetch_espn_uefa(start_date: str, end_date: str, top5_only: bool = True) -> list[dict]:
    """Fetch UCL and UEL fixtures for [start_date, end_date] via batch monthly queries.

    When top5_only is True (default), keeps only matches involving at least one
    team from Europe's top-5 domestic leagues.
    """
    return _fetch_espn_competitions(
        ESPN_SLUGS, start_date, end_date, top5_only=top5_only, log_event="espn_uefa_fetched",
    )


def fetch_espn_cups(start_date: str, end_date: str, top5_only: bool = True) -> list[dict]:
    """Fetch UECL and major Top-5 domestic cup fixtures for internal rest-day tracking."""
    return _fetch_espn_competitions(
        CONGESTION_CUP_SLUGS, start_date, end_date, top5_only=top5_only, log_event="espn_cups_fetched",
    )


def fetch_espn_league(league: str, start_date: str, end_date: str) -> list[dict]:
    """Fetch real fixtures for a domestic league via batch monthly ESPN scoreboard queries.

    Dates are YYYY-MM-DD strings. Returns one dict per fixture with keys:
    fixture_id ("espn-<event id>"), date, competition (league slug),
    home, away (canonical team names), home_goals, away_goals (int or None),
    status ("finished"/"scheduled"). Only fixtures where BOTH teams are in
    the league's canonical team set are returned (filters out playoff/
    cross-competition noise).
    """
    from .team_names import CANONICAL
    slug = LEAGUE_SLUGS.get(league)
    if not slug:
        raise ValueError(f"no ESPN slug for league {league}")
    known = CANONICAL.get(league, set())
    rows: list[dict] = []
    seen: set[str] = set()
    months = _months_between(start_date, end_date)
    for ym in months:
        data = _get_json(f"{_BASE}/{slug}/scoreboard?dates={ym}&limit=100")
        if data:
            for event in data.get("events", []):
                row = _parse_event(event, slug)
                if (row and row["date"] and start_date <= row["date"] <= end_date
                        and row["home"] in known and row["away"] in known
                        and row["fixture_id"] not in seen):
                    seen.add(row["fixture_id"])
                    rows.append(row)
    rows.sort(key=lambda r: r["date"])
    log.info("espn_league_fetched", league=league, start=start_date,
             end=end_date, n=len(rows))
    return rows
