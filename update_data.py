"""Download football results and fixtures while preserving competition identity."""
import csv
import json
import os
import urllib.request
from pathlib import Path

BASE = "https://api.football-data.org/v4"
TOKEN = os.environ.get("FOOTBALL_DATA_TOKEN")
DATA = Path("data")
DATA.mkdir(exist_ok=True)

PREFERRED = ["PL", "PD", "BL1", "SA", "FL1", "CL"]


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

    # Keep the last good dataset if the API returns no completed matches.
    if not results:
        raise RuntimeError(
            "No completed matches were returned; existing data files were left unchanged."
        )

    # Include competition in the key so the same teams/date in different
    # competitions are not accidentally collapsed into one record.
    results = list({
        (r["date"], r["competition"], r["home_team"], r["away_team"]): r
        for r in results
    }.values())
    fixtures = list({
        (r["date"], r["competition"], r["home_team"], r["away_team"]): r
        for r in fixtures
    }.values())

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

    print("Competitions checked:", ", ".join(selected))
    print("Completed matches:", len(results))
    print("Upcoming matches:", len(fixtures))


if __name__ == "__main__":
    main()
