"""Append verified Uganda Premier League results from Sportmonks to historical_results.csv."""
import csv
import json
import os
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

BASE = "https://api.sportmonks.com/v3/football"
TOKEN = os.environ.get("SPORTMONKS_API_TOKEN", "").strip()
OUTPUT = Path("data/historical_results.csv")
COLUMNS = ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"]
PAGE_SIZE = 50


def get(path, params=None):
    query = {"api_token": TOKEN, "per_page": PAGE_SIZE}
    if params:
        query.update(params)
    url = BASE + path + "?" + urllib.parse.urlencode(query, safe=";,:")
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "OkotFootballAI/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise RuntimeError(f"Unexpected Sportmonks response for {path}")
    return payload


def items(value):
    if isinstance(value, dict):
        value = value.get("data", [])
    return value if isinstance(value, list) else []


def pages(path, params=None):
    page = 1
    while True:
        query = dict(params or {})
        query["page"] = page
        payload = get(path, query)
        yield from payload["data"]
        pagination = (payload.get("pagination") or
                      (payload.get("meta") or {}).get("pagination") or {})
        if not pagination.get("has_more"):
            break
        page += 1


def as_date(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def participants(fixture):
    home = away = None
    for team in items(fixture.get("participants")):
        side = str((team.get("meta") or {}).get("location") or "").casefold()
        if side == "home":
            home = team
        elif side == "away":
            away = team
    return home, away


def final_score(fixture, home_id, away_id):
    scores = {}
    for row in items(fixture.get("scores")):
        description = str(row.get("description") or "").casefold()
        if description not in {"ft", "fulltime", "full-time"}:
            continue
        score = row.get("score") or {}
        try:
            scores[int(score.get("participant_id"))] = int(score.get("goals"))
        except (TypeError, ValueError):
            pass
    if home_id in scores and away_id in scores:
        return scores[home_id], scores[away_id]
    return None


def main():
    if not TOKEN:
        raise RuntimeError("SPORTMONKS_API_TOKEN secret is missing.")

    leagues = list(pages("/leagues/search/Uganda", {"include": "country", "per_page": PAGE_SIZE}))
    target_leagues = []
    for league in leagues:
        country = league.get("country") or {}
        country_name = str(country.get("name") or "").casefold()
        league_name = str(league.get("name") or "").casefold()
        if country_name == "uganda" and "premier" in league_name:
            target_leagues.append(league)

    if not target_leagues:
        raise RuntimeError("No Uganda Premier League was returned by Sportmonks for this API subscription. Check league coverage and selected leagues.")

    existing = {}
    if OUTPUT.exists():
        with OUTPUT.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                key = (row.get("date"), row.get("competition"), row.get("home_team"), row.get("away_team"))
                if all(key):
                    existing[key] = {column: row.get(column, "") for column in COLUMNS}

    imported = 0
    checked_seasons = 0
    for league in target_leagues:
        league_id = league["id"]
        league_name = str(league.get("name") or "Uganda Premier League")
        seasons = list(pages("/seasons", {"filters": f"seasonLeagues:{league_id}"}))
        for season in seasons:
            start, end = as_date(season.get("starting_at")), as_date(season.get("ending_at"))
            if not start or not end or end < start:
                continue
            checked_seasons += 1
            cursor = start
            while cursor <= end:
                window_end = min(end, cursor + timedelta(days=98))
                params = {
                    "filters": f"fixtureLeagues:{league_id}",
                    "include": "participants;state;scores",
                    "per_page": PAGE_SIZE,
                }
                path = f"/fixtures/between/{cursor.isoformat()}/{window_end.isoformat()}"
                for fixture in pages(path, params):
                    state = str(((fixture.get("state") or {}).get("name")) or "").casefold()
                    if state not in {"finished", "ft", "after extra time", "after penalties"}:
                        continue
                    home, away = participants(fixture)
                    if not home or not away:
                        continue
                    score = final_score(fixture, home.get("id"), away.get("id"))
                    match_date = as_date(fixture.get("starting_at"))
                    if not score or not match_date:
                        continue
                    row = {
                        "date": match_date.isoformat(),
                        "competition": f"UG-UPL",
                        "home_team": str(home.get("name") or "").strip(),
                        "away_team": str(away.get("name") or "").strip(),
                        "home_goals": score[0],
                        "away_goals": score[1],
                    }
                    if not row["home_team"] or not row["away_team"]:
                        continue
                    key = (row["date"], row["competition"], row["home_team"], row["away_team"])
                    if key not in existing:
                        existing[key] = row
                        imported += 1
                cursor = window_end + timedelta(days=1)

    rows = sorted(existing.values(), key=lambda row: (row["date"], row["competition"], row["home_team"], row["away_team"]))
    if not rows:
        raise RuntimeError("No historical results were available; existing dataset was not changed.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Uganda Premier League seasons checked: {checked_seasons}")
    print(f"New verified Uganda results added: {imported}")
    print(f"Total preserved historical matches: {len(rows)}")


if __name__ == "__main__":
    main()
