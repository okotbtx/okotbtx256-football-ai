"""Download older football-data.org seasons into an isolated CSV."""
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://api.football-data.org/v4"
TOKEN = os.environ.get("FOOTBALL_DATA_TOKEN")
COMPETITIONS = ["PL", "PD", "BL1", "SA", "FL1", "CL"]
SEASONS = range(2018, 2026)  # season start years: 2018/19 through 2025/26
COLUMNS = ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"]


def get_api(path):
    url = BASE + path
    for attempt in range(4):
        request = urllib.request.Request(url, headers={"X-Auth-Token": TOKEN})
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 429 and attempt < 3:
                wait = int(error.headers.get("Retry-After", "60"))
                print(f"Rate limited; waiting {wait} seconds.")
                time.sleep(max(1, min(wait, 180)))
                continue
            raise


def main():
    if not TOKEN:
        raise RuntimeError("FOOTBALL_DATA_TOKEN secret is missing.")

    output = Path("data/historical_results.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows_by_key = {}
    checked = 0
    unavailable = []

    for season in SEASONS:
        for code in COMPETITIONS:
            query = urllib.parse.urlencode({"season": season})
            path = f"/competitions/{code}/matches?{query}"
            try:
                payload = get_api(path)
                checked += 1
                for match in payload.get("matches", []):
                    if match.get("status") != "FINISHED":
                        continue
                    home = (match.get("homeTeam") or {}).get("name")
                    away = (match.get("awayTeam") or {}).get("name")
                    match_date = (match.get("utcDate") or "")[:10]
                    score = (match.get("score") or {}).get("fullTime") or {}
                    hg, ag = score.get("home"), score.get("away")
                    if not home or not away or not match_date or hg is None or ag is None:
                        continue
                    row = {
                        "date": match_date, "competition": code,
                        "home_team": home, "away_team": away,
                        "home_goals": hg, "away_goals": ag,
                    }
                    key = (row["date"], code, home, away)
                    rows_by_key[key] = row
            except Exception as error:
                unavailable.append({"competition": code, "season": season, "error": str(error)})
                print(f"{code} {season}/{season + 1}: unavailable: {error}")
            # Stay below the common football-data.org request rate limit.
            time.sleep(6.2)

    rows = sorted(rows_by_key.values(), key=lambda r: (r["date"], r["competition"], r["home_team"], r["away_team"]))
    if not rows:
        details = "; ".join(f'{x["competition"]} {x["season"]}: {x["error"]}' for x in unavailable[:8])
        raise RuntimeError("No historical matches were downloaded. " + details)

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Historical API requests successful: {checked}")
    print(f"Unique historical matches downloaded: {len(rows)}")
    print(f"Unavailable competition-season requests: {len(unavailable)}")
    print(f"Date range: {rows[0]['date']} to {rows[-1]['date']}")
    if unavailable:
        print("Some seasons were inaccessible; see the log above. The dataset may be partial.")


if __name__ == "__main__":
    main()
