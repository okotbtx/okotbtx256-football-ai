"""Optional PitchAPI enrichment for Okot Football AI.

This job never changes fixtures.csv, results.csv, predictions.json, or training data.
It adds verified match statistics and lineup information to the dashboard's
existing data/sportmonks_statistics.json compatibility feed.
"""
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BASE = "https://api.pitchapi.dev/v1"
API_KEY = os.environ.get("PITCHAPI_API_KEY", "").strip()
DATA = Path("data")
FIXTURES = DATA / "fixtures.csv"
OUTPUT = DATA / "sportmonks_statistics.json"
LOOKAHEAD_DAYS = int(os.environ.get("PITCHAPI_LOOKAHEAD_DAYS", "14"))
MAX_MATCHES = int(os.environ.get("PITCHAPI_MAX_MATCHES", "180"))


def team_key(value):
    value = str(value or "").casefold()
    value = re.sub(r"[^a-z0-9]+", " ", value).strip()
    value = re.sub(r"^(?:(?:\d+\s+)?(?:fc|sv|sc|afc|ac|as|rc|rsc|tsg|vfl|vfb|bsc|fsv)\s+)+", "", value)
    value = re.sub(r"\s+(?:fc|afc|cf|sc|sv|ac)$", "", value)
    aliases = {"bayern munchen": "bayern munich", "atletico de madrid": "atletico madrid"}
    return aliases.get(value, value)


def api_get(path, params=None):
    query = urllib.parse.urlencode(params or {})
    url = BASE + path + ("?" + query if query else "")
    request = urllib.request.Request(url, headers={
        "X-API-KEY": API_KEY,
        "Accept": "application/json",
        "User-Agent": "OkotFootballAI/1.0",
    })
    try:
        with urllib.request.urlopen(request, timeout=35) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"PitchAPI HTTP {exc.code}: {detail[:500]}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        raise RuntimeError(f"PitchAPI response error: {error.get('code', 'unexpected_response')}: {error.get('message', 'missing data envelope')}")
    return payload["data"]


def load_target_fixtures(today):
    if not FIXTURES.exists():
        return []
    with FIXTURES.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    end = today + timedelta(days=LOOKAHEAD_DAYS)
    return [r for r in rows if r.get("date") and today.isoformat() <= r["date"] <= end.isoformat()
            and r.get("home_team") and r.get("away_team")]


def match_index(matches, target_date):
    index = {}
    for item in matches:
        home = (item.get("home_team") or {}).get("name")
        away = (item.get("away_team") or {}).get("name")
        match_id = item.get("id")
        if home and away and match_id:
            index[(target_date, team_key(home), team_key(away))] = item
    return index


def normalize_statistics(payload):
    rows = []
    for period in payload.get("periods", []) if isinstance(payload, dict) else []:
        period_name = str(period.get("period") or "")
        for group in period.get("groups", []):
            group_name = str(group.get("group_name") or "Match statistics")
            for item in group.get("items", []):
                if not isinstance(item, dict):
                    continue
                title = item.get("title") or item.get("key")
                if title is None:
                    continue
                rows.append({
                    "type": f"{group_name} · {title} ({period_name})",
                    "home": item.get("home"),
                    "away": item.get("away"),
                })
    return rows


def lineup_names(side):
    if not isinstance(side, dict):
        return None
    starters = side.get("starters") or []
    names = [p.get("name") for p in starters if isinstance(p, dict) and p.get("name")]
    if not names:
        return None
    return {
        "formation": side.get("formation"),
        "confirmed": bool(side.get("confirmed")),
        "lineup_type": side.get("lineup_type"),
        "starters": names,
    }


def enrich_one(fixture, match):
    match_id = match["id"]
    record = {
        "date": fixture["date"],
        "competition": fixture.get("competition", ""),
        "home_team": fixture["home_team"],
        "away_team": fixture["away_team"],
        "fixture_id": match_id,
        "status": match.get("status"),
        "kickoff": match.get("time_utc"),
        "venue": None,
        "referee": None,
        "statistics": [],
        "missing_players": {"home": [], "away": []},
        "lineups": [],
        "home_lineup": None,
        "away_lineup": None,
        "statistics_source": "PitchAPI",
        "statistics_as_of": datetime.now(timezone.utc).isoformat(),
        "provider_data": {},
    }
    # Each optional endpoint is isolated: one unavailable feed cannot block others.
    try:
        summary = api_get(f"/matches/{match_id}")
        record["venue"] = summary.get("stadium")
        record["referee"] = summary.get("referee")
        record["status"] = summary.get("status") or record["status"]
        record["provider_data"]["match"] = summary
    except Exception as exc:
        print(f"PitchAPI summary unavailable for {match_id}: {exc}")
    try:
        stats = api_get(f"/matches/{match_id}/stats")
        record["statistics"] = normalize_statistics(stats)
        record["provider_data"]["stats"] = stats
    except Exception as exc:
        print(f"PitchAPI stats unavailable for {match_id}: {exc}")
    try:
        lineups = api_get(f"/matches/{match_id}/lineups")
        record["home_lineup"] = lineup_names(lineups.get("home"))
        record["away_lineup"] = lineup_names(lineups.get("away"))
        record["provider_data"]["lineups"] = lineups
    except Exception as exc:
        print(f"PitchAPI lineups unavailable for {match_id}: {exc}")
    return record


def merge_and_save(records):
    existing = {}
    if OUTPUT.exists():
        try:
            current = json.loads(OUTPUT.read_text(encoding="utf-8"))
            existing = current.get("matches", {}) if isinstance(current, dict) else {}
        except (OSError, json.JSONDecodeError):
            existing = {}
    # Keep any older provider records not touched in this run; overwrite only
    # exact fixture keys enriched successfully by PitchAPI.
    for record in records:
        key = "|".join((record["date"], team_key(record["home_team"]), team_key(record["away_team"])))
        existing[key] = record
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "PitchAPI (supplementary; fixtures/results remain football-data.org)",
        "coverage_note": (
            "PitchAPI supplies match summaries, team match statistics and lineups where available. "
            "It does not provide injury or suspension reports through the endpoints used here; "
            "missing-player fields are intentionally left empty rather than guessed."
        ),
        "matches": existing,
    }
    DATA.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return len(existing)


def self_test():
    sample = {"periods": [{"period": "FullTime", "groups": [{"group_name": "Attack", "items": [
        {"title": "Shots", "key": "shots", "home": "12", "away": "8", "format_type": "integer"}
    ]}]}]}
    rows = normalize_statistics(sample)
    assert len(rows) == 1 and rows[0]["home"] == "12"
    assert team_key("AFC Bournemouth") == team_key("Bournemouth")
    assert team_key("FC Barcelona") == team_key("Barcelona")
    side = lineup_names({"formation": "4-3-3", "confirmed": False, "starters": [{"name": "Player A"}]})
    assert side and side["starters"] == ["Player A"] and side["confirmed"] is False
    print("SELF-TEST PASS: PitchAPI stats, team matching and lineup normalization.")


def main():
    if not API_KEY:
        print("PITCHAPI_API_KEY not configured; skipping optional enrichment.")
        return
    today = datetime.now(timezone.utc).date()
    fixtures = load_target_fixtures(today)
    if not fixtures:
        print("No upcoming fixtures in the PitchAPI enrichment window; existing provider data preserved.")
        return
    by_date = {}
    for fixture in fixtures:
        by_date.setdefault(fixture["date"], []).append(fixture)
    matched = []
    for fixture_date, day_fixtures in sorted(by_date.items()):
        try:
            data = api_get(f"/date/{fixture_date}", {"status": "all"})
            index = match_index(data.get("matches", []), fixture_date)
            for fixture in day_fixtures:
                match = index.get((fixture_date, team_key(fixture["home_team"]), team_key(fixture["away_team"])))
                if match:
                    matched.append((fixture, match))
        except Exception as exc:
            print(f"PitchAPI fixture lookup unavailable for {fixture_date}: {exc}")
    matched = matched[:MAX_MATCHES]
    records = []
    for number, (fixture, match) in enumerate(matched, 1):
        records.append(enrich_one(fixture, match))
        if number < len(matched):
            time.sleep(0.12)
    total = merge_and_save(records)
    print(f"PitchAPI enrichment complete: {len(records)} matched fixtures enriched; {total} provider records retained.")
    print("Injury/suspension reports are not supplied by these PitchAPI endpoints and remain unavailable.")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
