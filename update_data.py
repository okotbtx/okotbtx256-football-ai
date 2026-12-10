"""Fetch verified football results, fixtures and match statistics from AllSportsAPI.

The API key is read only from the ALLSPORTS_API_KEY environment variable.
Historical training data is maintained separately in historical_results.csv.
"""
import csv
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = "https://apiv2.allsportsapi.com/football/"
API_KEY = os.environ.get("ALLSPORTS_API_KEY", "").strip()
DATA = Path("data")
DATA.mkdir(exist_ok=True)
PAST_DAYS = 180
FUTURE_DAYS = 14
TIMEZONE = "Africa/Kampala"


def allsports_request(method, **params):
    query = {"met": method, "APIkey": API_KEY, **params}
    url = BASE + "?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(url, headers={"User-Agent": "OkotFootballAI/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("success") != 1:
        detail = payload.get("error", payload.get("message", "API returned an unsuccessful response")) if isinstance(payload, dict) else "Invalid API response"
        raise RuntimeError(str(detail))
    result = payload.get("result")
    if not isinstance(result, list):
        raise RuntimeError("AllSportsAPI Fixtures response did not contain a result list.")
    return result


def parse_score(value):
    if not isinstance(value, str):
        return None
    match = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", value)
    return (int(match.group(1)), int(match.group(2))) if match else None


def normalize_event(event):
    home = (event.get("event_home_team") or "").strip()
    away = (event.get("event_away_team") or "").strip()
    event_date = (event.get("event_date") or "").strip()[:10]
    league = (event.get("league_name") or "").strip()
    if not (home and away and event_date and league):
        return None
    return {
        "date": event_date,
        "competition": league,
        "home_team": home,
        "away_team": away,
    }


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not API_KEY:
        raise RuntimeError("ALLSPORTS_API_KEY secret is missing.")

    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=PAST_DAYS)
    end = today + timedelta(days=FUTURE_DAYS)
    events = allsports_request(
        "Fixtures",
        **{"from": start.isoformat(), "to": end.isoformat(),
           "timezone": TIMEZONE, "withPlayerStats": "1"}
    )
    if not events:
        raise RuntimeError(
            "AllSportsAPI returned no fixtures for the requested date range; "
            "existing data files were left unchanged."
        )

    results, fixtures, statistics = [], [], {}
    for event in events:
        match = normalize_event(event)
        if not match:
            continue
        status = (event.get("event_status") or "").strip().casefold()
        score = parse_score(event.get("event_ft_result")) or parse_score(event.get("event_final_result"))
        if status in {"finished", "after et", "after pen.", "after penalties"} and score:
            results.append({
                **match, "home_goals": score[0], "away_goals": score[1],
            })
        elif match["date"] >= today.isoformat() and status not in {"cancelled", "abandoned"}:
            fixtures.append(match)

        # Retain only factual provider fields useful to the match statistics tile.
        lineups = event.get("lineups") if isinstance(event.get("lineups"), dict) else {}
        home_lineup = lineups.get("home_team") if isinstance(lineups.get("home_team"), dict) else {}
        away_lineup = lineups.get("away_team") if isinstance(lineups.get("away_team"), dict) else {}
        stats = event.get("statistics") if isinstance(event.get("statistics"), list) else []
        statistics[str(event.get("event_key") or f'{match["date"]}:{match["home_team"]}:{match["away_team"]}')] = {
            **match,
            "event_key": event.get("event_key"),
            "status": event.get("event_status"),
            "kickoff": event.get("event_time"),
            "home_team_id": event.get("home_team_key"),
            "away_team_id": event.get("away_team_key"),
            "home_team_logo": event.get("home_team_logo"),
            "away_team_logo": event.get("away_team_logo"),
            "venue": event.get("event_stadium"),
            "referee": event.get("event_referee"),
            "home_formation": event.get("event_home_formation"),
            "away_formation": event.get("event_away_formation"),
            "score": event.get("event_ft_result") or event.get("event_final_result"),
            "statistics": stats,
            "missing_players": {
                "home": home_lineup.get("missing_players", []),
                "away": away_lineup.get("missing_players", []),
            },
            "lineups": lineups,
            "goalscorers": event.get("goalscorers", []),
            "cards": event.get("cards", []),
        }

    if not results:
        raise RuntimeError(
            "AllSportsAPI returned no completed matches with valid scores; "
            "existing results and fixtures were left unchanged."
        )

    results = list({
        (r["date"], r["competition"], r["home_team"], r["away_team"]): r
        for r in results
    }.values())
    fixtures = list({
        (r["date"], r["competition"], r["home_team"], r["away_team"]): r
        for r in fixtures
    }.values())

    # Preserve curated Ugandan fixtures while avoiding duplicate entries.
    local_path = DATA / "local_fixtures.csv"
    if local_path.exists():
        with local_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if (row.get("date") and row.get("competition") and row.get("home_team")
                        and row.get("away_team") and row["date"] >= today.isoformat()):
                    fixtures.append({key: row[key] for key in
                                     ("date", "competition", "home_team", "away_team")})
    fixtures = list({
        (r["date"], r["competition"], r["home_team"], r["away_team"]): r
        for r in fixtures
    }.values())
    fixtures.sort(key=lambda r: (r["date"], r["competition"], r["home_team"], r["away_team"]))

    save_csv(DATA / "results.csv",
             ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"],
             results)
    save_csv(DATA / "fixtures.csv",
             ["date", "competition", "home_team", "away_team"], fixtures)
    (DATA / "all_sports_statistics.json").write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "AllSportsAPI",
        "coverage_note": "Statistics, lineups and missing-player information are included only when supplied by the subscription and provider for a match.",
        "matches": statistics,
    }, indent=2), encoding="utf-8")

    print("Data source: AllSportsAPI")
    print(f"Provider events received: {len(events)}")
    print(f"Completed results saved: {len(results)}")
    print(f"Upcoming fixtures saved: {len(fixtures)}")
    print(f"Match statistics records saved: {len(statistics)}")
    print("Historical training file data/historical_results.csv was not modified.")


if __name__ == "__main__":
    main()
