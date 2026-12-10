"""Backfill Scottish Premiership results from football-data.co.uk.

Source: https://www.football-data.co.uk/scotlandm.php
The source publishes season CSVs for research use; retain source attribution.
This importer writes a separate file and never overwrites existing datasets.
"""
import csv
import io
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

OUT = Path("data/scottish_premiership_results.csv")
BASE = "https://www.football-data.co.uk/mmz4281/{season}/SC0.csv"
FIRST_SEASON = 2000
LAST_SEASON = 2025  # 2025/26; do not include the in-progress 2026/27 season.
COLUMNS = ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"]


def season_code(start_year):
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def parse_rows(content):
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig", errors="replace")))
    rows = []
    for row in reader:
        try:
            raw_date = (row.get("Date") or "").strip()
            match_date = None
            for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
                try:
                    match_date = datetime.strptime(raw_date, fmt).date().isoformat()
                    break
                except ValueError:
                    pass
            home = (row.get("HomeTeam") or "").strip()
            away = (row.get("AwayTeam") or "").strip()
            hg, ag = int(float(row["FTHG"])), int(float(row["FTAG"]))
            if not match_date or not home or not away or hg < 0 or ag < 0:
                continue
            rows.append({
                "date": match_date, "competition": "SC0",
                "home_team": home, "away_team": away,
                "home_goals": hg, "away_goals": ag,
            })
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def main():
    all_rows = {}
    missing = []
    for year in range(FIRST_SEASON, LAST_SEASON + 1):
        season = season_code(year)
        url = BASE.format(season=season)
        request = urllib.request.Request(url, headers={"User-Agent": "OkotFootballAI/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                rows = parse_rows(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                missing.append(season)
                continue
            raise
        if not rows:
            missing.append(season)
        for row in rows:
            key = (row["date"], row["home_team"].casefold(), row["away_team"].casefold())
            all_rows[key] = row
        time.sleep(0.35)

    if len(all_rows) < 3000:
        raise RuntimeError(
            f"Only {len(all_rows)} Scottish Premiership results were retrieved; "
            "refusing to replace the existing backfill with an incomplete dataset."
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(all_rows.values(), key=lambda r: (
            r["date"], r["home_team"], r["away_team"]
        )))
    print(f"Scottish Premiership results saved: {len(all_rows)}")
    print(f"Seasons attempted: {LAST_SEASON - FIRST_SEASON + 1}; unavailable/empty: {missing}")
    print("Source: football-data.co.uk; competition code SC0.")


def self_test():
    sample = b"Date,HomeTeam,AwayTeam,FTHG,FTAG\n12/08/23,Celtic,Ross County,4,2\n"
    parsed = parse_rows(sample)
    assert len(parsed) == 1
    assert parsed[0]["date"] == "2023-08-12"
    assert parsed[0]["competition"] == "SC0"
    assert parsed[0]["home_goals"] == 4 and parsed[0]["away_goals"] == 2
    assert season_code(2000) == "0001"
    assert season_code(2025) == "2526"
    print("SELF-TEST PASS: Scottish results parser and season mapping.")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
