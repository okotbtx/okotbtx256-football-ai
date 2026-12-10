"""Import fixtures and completed scores from football-data.org API v4.

Coverage is limited to competitions available to the account's football-data.org plan.
The provider does not supply the Sportmonks-style match statistics / sidelined feed.
"""
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = "https://api.football-data.org/v4"
TOKEN = os.environ.get("FOOTBALL_DATA_TOKEN", "").strip()
DATA = Path("data")
DATA.mkdir(exist_ok=True)
PAST_DAYS = 14
FUTURE_DAYS = 99
CHUNK_DAYS = 10
REQUEST_DELAY_SECONDS = 6


def football_data_get(path, params=None):
    query = urllib.parse.urlencode(params or {})
    url = BASE + path + ("?" + query if query else "")
    request = urllib.request.Request(url, headers={
        "X-Auth-Token": TOKEN,
        "Accept": "application/json",
        "User-Agent": "OkotFootballAI/1.0",
    })
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"football-data.org API HTTP {exc.code}: {details}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("matches"), list):
        raise RuntimeError("football-data.org returned an unexpected matches response.")
    count = (payload.get("resultSet") or {}).get("count")
    if isinstance(count, int) and count > len(payload["matches"]):
        raise RuntimeError(
            f"football-data.org returned {len(payload['matches'])} of {count} matches; "
            "refusing to save an incomplete date window."
        )
    return payload


def date_chunks(start, end, chunk_days=CHUNK_DAYS):
    cursor = start
    while cursor < end:
        next_date = min(cursor + timedelta(days=chunk_days), end)
        yield cursor, next_date
        cursor = next_date


def match_parts(item):
    home = (item.get("homeTeam") or {}).get("name")
    away = (item.get("awayTeam") or {}).get("name")
    competition = item.get("competition") or {}
    kickoff = item.get("utcDate") or ""
    match_date = kickoff[:10]
    comp_name = competition.get("name") or competition.get("code") or ""
    if not (home and away and comp_name and match_date):
        return None
    return {
        "date": match_date,
        "competition": comp_name,
        "home_team": home,
        "away_team": away,
    }


def final_score(item):
    score = item.get("score") or {}
    full_time = score.get("fullTime") or {}
    home, away = full_time.get("home"), full_time.get("away")
    if isinstance(home, int) and isinstance(away, int):
        return home, away
    return None


def normalize_matches(items, today):
    results, fixtures, statistics = [], [], {}
    for item in items:
        parts = match_parts(item)
        if not parts:
            continue
        status = str(item.get("status") or "")
        score = final_score(item)
        if status in {"FINISHED", "AWARDED"} and score is not None:
            results.append({
                **parts, "home_goals": score[0], "away_goals": score[1],
            })
        elif parts["date"] >= today.isoformat() and status not in {"CANCELLED"}:
            fixtures.append(parts)

        match_id = item.get("id")
        if match_id is not None:
            statistics[str(match_id)] = {
                **parts,
                "fixture_id": match_id,
                "status": status,
                "kickoff": item.get("utcDate"),
                "venue": item.get("venue"),
                "referee": None,
                "score": list(score) if score is not None else None,
                "statistics": [],
                "missing_players": {"home": [], "away": []},
                "lineups": [],
            }
    return results, fixtures, statistics


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    start = datetime(2026, 1, 1).date()
    chunks = list(date_chunks(start, start + timedelta(days=30), 10))
    assert chunks == [
        (start, start + timedelta(days=10)),
        (start + timedelta(days=10), start + timedelta(days=20)),
        (start + timedelta(days=20), start + timedelta(days=30)),
    ]
    sample = [{
        "id": 7, "utcDate": "2026-01-02T15:00:00Z", "status": "FINISHED",
        "competition": {"name": "Premier League", "code": "PL"},
        "homeTeam": {"name": "Arsenal"}, "awayTeam": {"name": "Chelsea"},
        "score": {"fullTime": {"home": 2, "away": 1}},
    }]
    results, fixtures, stats = normalize_matches(sample, start)
    assert len(results) == 1 and results[0]["home_goals"] == 2
    assert fixtures == []
    assert stats["7"]["score"] == [2, 1]
    sample[0]["status"] = "SCHEDULED"
    results, fixtures, _ = normalize_matches(sample, start)
    assert results == [] and len(fixtures) == 1
    print("SELF-TEST PASS: date chunking, finished-score import and scheduled fixtures.")


def main():
    if not TOKEN:
        raise RuntimeError("FOOTBALL_DATA_TOKEN secret is missing.")

    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=PAST_DAYS)
    end = today + timedelta(days=FUTURE_DAYS + 1)  # dateTo is exclusive.
    all_matches = {}
    chunks = list(date_chunks(start, end))
    for index, (chunk_start, chunk_end) in enumerate(chunks):
        payload = football_data_get("/matches", {
            "dateFrom": chunk_start.isoformat(),
            "dateTo": chunk_end.isoformat(),
            "limit": 500,
        })
        for match in payload["matches"]:
            if match.get("id") is not None:
                all_matches[match["id"]] = match
        if index < len(chunks) - 1:
            time.sleep(REQUEST_DELAY_SECONDS)

    if not all_matches:
        raise RuntimeError(
            "football-data.org returned no matches in the requested date range; "
            "existing data files were left unchanged."
        )

    results, fixtures, statistics = normalize_matches(
        all_matches.values(), today
    )
    if results:
        unique_results = {
            (r["date"], r["competition"], r["home_team"], r["away_team"]): r
            for r in results
        }
        save_csv(
            DATA / "results.csv",
            ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"],
            list(unique_results.values()),
        )

    local_path = DATA / "local_fixtures.csv"
    if local_path.exists():
        with local_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if (row.get("date") and row.get("competition") and row.get("home_team")
                        and row.get("away_team") and row["date"] >= today.isoformat()):
                    fixtures.append({key: row[key] for key in
                                     ("date", "competition", "home_team", "away_team")})
    unique_fixtures = {
        (r["date"], r["competition"], r["home_team"], r["away_team"]): r
        for r in fixtures
    }
    fixtures = sorted(unique_fixtures.values(),
                      key=lambda r: (r["date"], r["competition"], r["home_team"], r["away_team"]))
    save_csv(DATA / "fixtures.csv",
             ["date", "competition", "home_team", "away_team"], fixtures)

    (DATA / "sportmonks_statistics.json").write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "football-data.org API v4",
        "coverage_note": (
            "football-data.org supplies fixtures, scores and selected match metadata. "
            "Detailed match statistics, lineups and injury/sidelined player reports are "
            "not supplied by this importer and remain unavailable unless another verified "
            "source provides them."
        ),
        "matches": statistics,
    }, indent=2), encoding="utf-8")

    print("Data source: football-data.org API v4")
    print(f"Date windows fetched: {len(chunks)}")
    print(f"Unique matches received: {len(all_matches)}")
    print(f"Completed results imported: {len(results)}")
    print(f"Upcoming fixtures saved: {len(fixtures)}")
    print("Detailed match statistics and absentees are not provided by this source.")
    print("Historical training data was not modified.")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
