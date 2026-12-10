"""Import football fixtures, results and available statistics from Sportmonks API v3.

The token is read only from SPORTMONKS_API_TOKEN. Historical training data is
kept separately and is never overwritten by this importer.
"""
import argparse
import csv
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = "https://api.sportmonks.com/v3/football"
TOKEN = os.environ.get("SPORTMONKS_API_TOKEN", "").strip()
DATA = Path("data")
DATA.mkdir(exist_ok=True)
PAST_DAYS = 0
FUTURE_DAYS = 99  # Maximize upcoming coverage within Sportmonks' 100-day window.
MAX_FIXTURE_PAGES = 50
PAGE_SIZE = 50
INCLUDES = "participants;league;state;scores;statistics;lineups;sidelined;venue;referees"


def sportmonks_get(path, params=None):
    query = {"api_token": TOKEN, "include": INCLUDES, "per_page": PAGE_SIZE}
    if params:
        query.update(params)
    url = BASE + path + "?" + urllib.parse.urlencode(query, safe=";,:")
    request = urllib.request.Request(url, headers={
        "Accept": "application/json",
        "User-Agent": "OkotFootballAI/1.0",
    })
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Sportmonks API HTTP {exc.code}: {details}") from exc
    if not isinstance(payload, dict) or "data" not in payload:
        message = payload.get("message", payload.get("error", "Unexpected Sportmonks response")) if isinstance(payload, dict) else "Invalid API response"
        raise RuntimeError(str(message))
    return payload


def fetch_all_pages(fetch_page, max_pages=MAX_FIXTURE_PAGES):
    """Collect every page and fail rather than silently accepting truncated data."""
    rows = []
    for page in range(1, max_pages + 1):
        payload = fetch_page(page)
        page_rows = payload.get("data")
        if not isinstance(page_rows, list):
            raise RuntimeError(f"Sportmonks page {page} did not contain a fixtures list.")
        rows.extend(page_rows)
        pagination = payload.get("pagination")
        if not isinstance(pagination, dict) or "has_more" not in pagination:
            if len(page_rows) >= PAGE_SIZE:
                raise RuntimeError(
                    f"Sportmonks page {page} was full but pagination metadata was missing; "
                    "refusing to silently truncate fixtures."
                )
            return rows, page
        if not pagination["has_more"]:
            return rows, page
    raise RuntimeError(
        f"Sportmonks still reports more fixtures after {max_pages} pages. "
        "No partial fixture dataset will be saved; increase MAX_FIXTURE_PAGES if appropriate."
    )


def relation_name(value, fallback=""):
    if isinstance(value, dict):
        return str(value.get("name") or fallback)
    return str(fallback or "")


def nested_data(value):
    if isinstance(value, dict):
        return value.get("data", []) if isinstance(value.get("data", []), list) else []
    return value if isinstance(value, list) else []


def fixture_parts(item):
    participants = nested_data(item.get("participants"))
    home = away = None
    for participant in participants:
        meta = participant.get("meta") or {}
        location = str(meta.get("location") or "").casefold()
        if location == "home":
            home = participant
        elif location == "away":
            away = participant
    if not home or not away:
        return None
    start = str(item.get("starting_at") or "")[:10]
    league = relation_name(item.get("league"), str(item.get("league_id") or ""))
    home_name = str(home.get("name") or "").strip()
    away_name = str(away.get("name") or "").strip()
    if not (start and league and home_name and away_name):
        return None
    return {
        "date": start, "competition": league,
        "home_team": home_name, "away_team": away_name,
        "home_id": home.get("id"), "away_id": away.get("id"),
    }


def full_time_score(item, home_id, away_id):
    scores = nested_data(item.get("scores"))
    goals = {}
    for entry in scores:
        description = str(entry.get("description") or "").casefold()
        score = entry.get("score") or {}
        if description in ("ft", "fulltime", "full-time", "current"):
            try:
                goals[int(score.get("participant_id"))] = int(score.get("goals"))
            except (TypeError, ValueError):
                continue
    if home_id in goals and away_id in goals:
        return goals[home_id], goals[away_id]
    return None


def stat_rows(item, home_id, away_id):
    rows = []
    for stat in nested_data(item.get("statistics")):
        stat_type = stat.get("type") or {}
        name = stat_type.get("name") if isinstance(stat_type, dict) else None
        if not name:
            name = stat.get("name") or stat.get("type_id") or "Statistic"
        participant = stat.get("participant_id")
        rows.append({
            "type": str(name),
            "home": stat.get("data", {}).get("value") if isinstance(stat.get("data"), dict) and participant == home_id else (stat.get("value") if participant == home_id else None),
            "away": stat.get("data", {}).get("value") if isinstance(stat.get("data"), dict) and participant == away_id else (stat.get("value") if participant == away_id else None),
        })
    return rows


def player_names(entries):
    names = []
    for entry in nested_data(entries):
        player = entry.get("player") or {}
        if isinstance(player, dict):
            name = player.get("display_name") or player.get("name")
            if name:
                names.append(name)
    return names


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    pages = {
        1: {"data": [{"id": 1}, {"id": 2}], "pagination": {"has_more": True}},
        2: {"data": [{"id": 3}], "pagination": {"has_more": False}},
    }
    rows, count = fetch_all_pages(lambda page: pages[page], max_pages=2)
    assert [row["id"] for row in rows] == [1, 2, 3]
    assert count == 2
    try:
        fetch_all_pages(
            lambda page: {"data": [{"id": page}], "pagination": {"has_more": True}},
            max_pages=2,
        )
    except RuntimeError as exc:
        assert "still reports more fixtures" in str(exc)
    else:
        raise AssertionError("Expected pagination cap to reject truncated fixture data.")
    print("SELF-TEST PASS: all pages collected; incomplete pagination is rejected.")


def main():
    if not TOKEN:
        raise RuntimeError("SPORTMONKS_API_TOKEN secret is missing.")

    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=PAST_DAYS)
    end = today + timedelta(days=FUTURE_DAYS)
    fixtures_data, fixture_pages = fetch_all_pages(
        lambda page: sportmonks_get(
            f"/fixtures/between/{start.isoformat()}/{end.isoformat()}",
            {"page": page},
        )
    )
    if not fixtures_data:
        raise RuntimeError("Sportmonks returned no fixtures in the requested date range; existing files were left unchanged.")

    results, fixtures, statistics = [], [], {}
    for item in fixtures_data:
        parts = fixture_parts(item)
        if not parts:
            continue
        home_id, away_id = parts.pop("home_id"), parts.pop("away_id")
        state = relation_name(item.get("state"), "")
        state_lower = state.casefold()
        score = full_time_score(item, home_id, away_id)
        if state_lower in {"finished", "ft", "after extra time", "after penalties"} and score:
            results.append({
                **parts, "home_goals": score[0], "away_goals": score[1],
            })
        elif parts["date"] >= today.isoformat() and state_lower not in {"cancelled", "abandoned"}:
            fixtures.append(parts)

        sidelined = nested_data(item.get("sidelined"))
        missing_home, missing_away = [], []
        for absence in sidelined:
            player = absence.get("player") or {}
            participant_id = absence.get("participant_id")
            name = player.get("display_name") or player.get("name") if isinstance(player, dict) else None
            if name:
                if participant_id == home_id:
                    missing_home.append(name)
                elif participant_id == away_id:
                    missing_away.append(name)

        venue = item.get("venue") or {}
        referees = nested_data(item.get("referees"))
        lineups = nested_data(item.get("lineups"))
        statistics[str(item.get("id"))] = {
            **parts,
            "fixture_id": item.get("id"),
            "status": state,
            "kickoff": item.get("starting_at"),
            "venue": venue.get("name") if isinstance(venue, dict) else None,
            "referee": (referees[0].get("name") if referees else None),
            "score": score,
            "statistics": stat_rows(item, home_id, away_id),
            "missing_players": {"home": missing_home, "away": missing_away},
            "lineups": lineups,
        }

    # Preserve existing results if the subscription returns no completed games
    # in this window; never replace a usable results file with an empty dataset.
    if results:
        unique_results = {
            (r["date"], r["competition"], r["home_team"], r["away_team"]): r
            for r in results
        }
        save_csv(DATA / "results.csv",
                 ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"],
                 list(unique_results.values()))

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
        "source": "Sportmonks Football API v3",
        "coverage_note": "Statistics, lineups and sidelined players appear only where supplied by the Sportmonks subscription and available for the fixture.",
        "matches": statistics,
    }, indent=2), encoding="utf-8")

    print("Data source: Sportmonks Football API v3")
    print(f"Fixture pages fetched: {fixture_pages}")
    print(f"Fixtures received across all pages: {len(fixtures_data)}")
    print(f"Completed results imported: {len(results)}")
    print(f"Upcoming fixtures saved: {len(fixtures)}")
    print(f"Match statistics records saved: {len(statistics)}")
    print("Historical training data was not modified.")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
