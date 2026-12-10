"""Download football results and fixtures while preserving competition identity."""
import csv
import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

BASE = "https://api.football-data.org/v4"
TOKEN = os.environ.get("FOOTBALL_DATA_TOKEN")
DATA = Path("data")
DATA.mkdir(exist_ok=True)

PREFERRED = ["PL", "PD", "BL1", "SA", "FL1", "CL"]
EXTRA_FIXTURE_DAYS = 14


def get_api(path):
    request = urllib.request.Request(
        BASE + path,
        headers={"X-Auth-Token": TOKEN}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def add_scheduled_fixtures(matches, fixtures):
    """Append valid scheduled fixtures from a football-data.org match payload."""
    added = 0
    for match in matches:
        home = (match.get("homeTeam") or {}).get("name")
        away = (match.get("awayTeam") or {}).get("name")
        status = match.get("status")
        match_date = (match.get("utcDate") or "")[:10]
        competition = match.get("competition") or {}
        competition_code = (competition.get("code") or "").strip()
        if not competition_code:
            competition_code = (competition.get("name") or "").strip()

        if (status not in ("SCHEDULED", "TIMED") or not home or not away
                or not match_date or not competition_code):
            continue

        fixtures.append({
            "date": match_date,
            "competition": competition_code,
            "home_team": home,
            "away_team": away,
        })
        added += 1
    return added


def fetch_broader_fixtures(today):
    """Fetch near-term fixtures from every competition visible to this API token.

    The competition-specific endpoints below remain the source for historical
    results and full-season fixtures. This additional date-bounded request
    catches other competitions exposed by the account without making one API
    request per additional league.
    """
    date_to = today + timedelta(days=EXTRA_FIXTURE_DAYS)
    query = urlencode({
        "dateFrom": today.isoformat(),
        "dateTo": date_to.isoformat(),
    })
    payload = get_api(f"/matches?{query}")
    return payload.get("matches", [])


def main():
    if not TOKEN:
        raise RuntimeError("FOOTBALL_DATA_TOKEN secret is missing.")

    available = get_api("/competitions/").get("competitions", [])
    available_codes = {c.get("code") for c in available}
    selected = [code for code in PREFERRED if code in available_codes]

    if not selected:
        raise RuntimeError("No preferred competitions are available.")

    results = []
    fixtures = []

    for code in selected:
        try:
            data = get_api(f"/competitions/{code}/matches")
            for match in data.get("matches", []):
                home = match.get("homeTeam", {}).get("name")
                away = match.get("awayTeam", {}).get("name")
                status = match.get("status")
                match_date = match.get("utcDate", "")[:10]

                if not home or not away or not match_date:
                    continue

                if status == "FINISHED":
                    score = match.get("score", {}).get("fullTime", {})
                    hg, ag = score.get("home"), score.get("away")
                    if hg is not None and ag is not None:
                        results.append({
                            "date": match_date,
                            "competition": code,
                            "home_team": home,
                            "away_team": away,
                            "home_goals": hg,
                            "away_goals": ag,
                        })
                elif status in ("SCHEDULED", "TIMED"):
                    fixtures.append({
                        "date": match_date,
                        "competition": code,
                        "home_team": home,
                        "away_team": away,
                    })
        except Exception as error:
            print(f"{code}: could not download matches: {error}")

    today = datetime.now(timezone.utc).date()
    broad_fixture_count = 0
    try:
        broader_matches = fetch_broader_fixtures(today)
        broad_fixture_count = add_scheduled_fixtures(broader_matches, fixtures)
    except Exception as error:
        # Keep the existing competition-specific fixture feed working if the
        # account cannot access the global match-list endpoint.
        print(f"Broader fixture feed unavailable; using preferred competitions only: {error}")

    # Add the curated local-league schedule published by FUFA and the Uganda
    # Premier League. This remains separate from the international API feed.
    local_path = DATA / "local_fixtures.csv"
    if local_path.exists():
        with local_path.open(newline="", encoding="utf-8-sig") as handle:
            local_rows = list(csv.DictReader(handle))
        for row in local_rows:
            if (row.get("date") and row.get("competition")
                    and row.get("home_team") and row.get("away_team")):
                if row["date"] >= today.isoformat():
                    fixtures.append({key: row[key] for key in
                                     ("date", "competition", "home_team", "away_team")})
        print(f"Local Ugandan league fixtures loaded: {sum(1 for row in local_rows if row.get('date') and row['date'] >= today.isoformat())}")

    # Keep the last good dataset if the API returns no completed matches.
    if not results:
        raise RuntimeError(
            "No completed matches were returned; existing data files were left unchanged."
        )

    # Keep competition in the key so the same teams/date in different
    # competitions are not accidentally collapsed into one record.
    results = list({
        (r["date"], r["competition"], r["home_team"], r["away_team"]): r
        for r in results
    }.values())
    fixtures = list({
        (r["date"], r["competition"], r["home_team"], r["away_team"]): r
        for r in fixtures
    }.values())
    fixtures.sort(key=lambda row: (
        row["date"], row["competition"], row["home_team"], row["away_team"]
    ))

    save_csv(
        DATA / "results.csv",
        ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"],
        results,
    )
    save_csv(
        DATA / "fixtures.csv",
        ["date", "competition", "home_team", "away_team"],
        fixtures,
    )

    print("Competitions checked for results/full-season fixtures:", ", ".join(selected))
    print(f"Additional date-bounded fixture records received: {broad_fixture_count}")
    print("Completed matches:", len(results))
    print("Unique upcoming fixtures:", len(fixtures))


if __name__ == "__main__":
    main()
