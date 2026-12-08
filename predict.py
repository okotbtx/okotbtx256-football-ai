
import csv
import json
import math
from pathlib import Path
from datetime import datetime, timezone

DATA = Path("data")
RESULTS = DATA / "results.csv"
FIXTURES = DATA / "fixtures.csv"
OUTPUT = DATA / "predictions.json"

def read_csv(path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

def poisson(mean, goals):
    return math.exp(-mean) * mean ** goals / math.factorial(goals)

def predict():
    results = read_csv(RESULTS)
    fixtures = read_csv(FIXTURES)

    if len(results) < 20:
        print("Not enough historical results. Need at least 20.")
        return

    total_home = sum(int(r["home_goals"]) for r in results)
    total_away = sum(int(r["away_goals"]) for r in results)
    count = len(results)

    avg_home = total_home / count
    avg_away = total_away / count

    teams = {}
    for r in results:
        home, away = r["home_team"], r["away_team"]
        hg, ag = int(r["home_goals"]), int(r["away_goals"])

        for team in (home, away):
            teams.setdefault(team, {
                "scored": 0, "conceded": 0, "played": 0
            })

        teams[home]["scored"] += hg
        teams[home]["conceded"] += ag
        teams[home]["played"] += 1

        teams[away]["scored"] += ag
        teams[away]["conceded"] += hg
        teams[away]["played"] += 1

    predictions = []

    for match in fixtures:
        home = match["home_team"]
        away = match["away_team"]

        if home not in teams or away not in teams:
            continue
        if teams[home]["played"] < 5 or teams[away]["played"] < 5:
            continue

        home_attack = (
            teams[home]["scored"] / teams[home]["played"]
        ) / avg_home

        away_defence = (
            teams[away]["conceded"] / teams[away]["played"]
        ) / avg_home

        away_attack = (
            teams[away]["scored"] / teams[away]["played"]
        ) / avg_away

        home_defence = (
            teams[home]["conceded"] / teams[home]["played"]
        ) / avg_away

        home_mean = avg_home * home_attack * away_defence
        away_mean = avg_away * away_attack * home_defence

        home_win = draw = away_win = over = btts = 0

        for h in range(9):
            for a in range(9):
                probability = (
                    poisson(home_mean, h) *
                    poisson(away_mean, a)
                )

                if h > a:
                    home_win += probability
                elif h == a:
                    draw += probability
                else:
                    away_win += probability

                if h + a > 2:
                    over += probability
                if h > 0 and a > 0:
                    btts += probability

        predictions.append({
            "date": match.get("date", ""),
            "home_team": home,
            "away_team": away,
            "home_win": round(home_win * 100, 1),
            "draw": round(draw * 100, 1),
            "away_win": round(away_win * 100, 1),
            "over_2_5": round(over * 100, 1),
            "under_2_5": round((1 - over) * 100, 1),
            "btts_yes": round(btts * 100, 1),
            "btts_no": round((1 - btts) * 100, 1)
        })

    DATA.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "Basic Poisson statistical model",
        "predictions": predictions
    }, indent=2), encoding="utf-8")

    print(f"Created {len(predictions)} predictions.")

if __name__ == "__main__":
    predict()
