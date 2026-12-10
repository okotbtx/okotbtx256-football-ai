""""Record first-seen predictions and attach final scores when results arrive."""
import csv
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PREDICTIONS = DATA / "predictions.json"
HISTORY = DATA / "prediction_history.csv"
FIELDS = [
    "prediction_recorded_at", "date", "competition", "home_team", "away_team",
    "home_win", "draw", "away_win", "over_2_5", "btts_yes",
    "actual_home_goals", "actual_away_goals", "result_recorded_at",
]


def key(row):
    return tuple((row.get(k) or "").strip().casefold()
                 for k in ("date", "competition", "home_team", "away_team"))


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    import json

    payload = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    existing = read_rows(HISTORY)
    by_key = {key(row): row for row in existing}
    now = datetime.now(timezone.utc)
    recorded_at = now.isoformat()

    # Merge both result sources; current results take precedence.
    result_by_key = {}
    for filename in ("historical_results.csv", "results.csv"):
        for result in read_rows(DATA / filename):
            if result.get("home_goals") not in (None, "") and result.get("away_goals") not in (None, ""):
                result_by_key[key(result)] = result

    # Attach scores only to previously recorded predictions.
    for record in existing:
        result = result_by_key.get(key(record))
        if result and not record.get("actual_home_goals"):
            record["actual_home_goals"] = result["home_goals"]
            record["actual_away_goals"] = result["away_goals"]
            record["result_recorded_at"] = recorded_at

    added = 0
    for prediction in payload.get("predictions", []):
        if prediction.get("status") == "fixture_only":
            continue
        # Fixtures have dates but no kickoff times. Only archive fixtures on a
        # later UTC calendar day, so the first recorded estimate is pre-match.
        try:
            fixture_date = datetime.strptime(prediction.get("date", ""), "%Y-%m-%d").date()
        except (TypeError, ValueError):
            continue
        if fixture_date <= now.date():
            continue
        match_key = key(prediction)
        if match_key in by_key:
            continue
        record = {
            "prediction_recorded_at": recorded_at,
            "date": prediction.get("date", ""),
            "competition": prediction.get("competition", ""),
            "home_team": prediction.get("home_team", ""),
            "away_team": prediction.get("away_team", ""),
            "home_win": prediction.get("home_win", ""),
            "draw": prediction.get("draw", ""),
            "away_win": prediction.get("away_win", ""),
            "over_2_5": prediction.get("over_2_5", ""),
            "btts_yes": prediction.get("btts_yes", ""),
            "actual_home_goals": "",
            "actual_away_goals": "",
            "result_recorded_at": "",
        }
        existing.append(record)
        by_key[match_key] = record
        added += 1

    DATA.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(existing)
    completed = sum(1 for row in existing if row.get("actual_home_goals") != "")
    print(f"Prediction history: {added} new pre-match records; {completed} completed matches.")
    return added


if __name__ == "__main__":
    main()
