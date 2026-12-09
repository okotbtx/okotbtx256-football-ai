"""Generate football probabilities using a recency-weighted, venue-aware Poisson model.

Input: data/results.csv and data/fixtures.csv
Output: data/predictions.json
No third-party dependencies are required.
"""
import csv
import json
import math
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = DATA / "results.csv"
FIXTURES = DATA / "fixtures.csv"
OUTPUT = DATA / "predictions.json"
HALF_LIFE_DAYS = 120.0
PRIOR_MATCHES = 5.0
MIN_TEAM_MATCHES = 3
MAX_GOALS = 10


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def parse_date(value):
    try:
        return date.fromisoformat((value or "")[:10])
    except (TypeError, ValueError):
        return None


def poisson_probability(mean, goals):
    if mean <= 0:
        return 1.0 if goals == 0 else 0.0
    return math.exp(-mean + goals * math.log(mean) - math.lgamma(goals + 1))


def weighted_rate(total, weight, prior_rate, prior_weight=PRIOR_MATCHES):
    """Bayesian-style shrinkage prevents extreme rates from tiny samples."""
    return (total + prior_rate * prior_weight) / (weight + prior_weight)


def build_team_stats(results, today):
    # Venue-specific weighted totals. Each match contributes only to the
    # corresponding home/away split, with exponential recency weighting.
    league = {"home_goals": 0.0, "away_goals": 0.0, "weight": 0.0}
    teams = defaultdict(lambda: {
        "home_scored": 0.0, "home_conceded": 0.0, "home_weight": 0.0,
        "away_scored": 0.0, "away_conceded": 0.0, "away_weight": 0.0,
        "played": 0,
    })

    valid = []
    for row in results:
        match_date = parse_date(row.get("date"))
        try:
            hg, ag = int(row["home_goals"]), int(row["away_goals"])
        except (KeyError, TypeError, ValueError):
            continue
        home, away = (row.get("home_team") or "").strip(), (row.get("away_team") or "").strip()
        if not match_date or not home or not away or hg < 0 or ag < 0:
            continue
        if match_date > today:
            continue
        age = max(0, (today - match_date).days)
        weight = 0.5 ** (age / HALF_LIFE_DAYS)
        valid.append((home, away, hg, ag, weight))
        league["home_goals"] += hg * weight
        league["away_goals"] += ag * weight
        league["weight"] += weight

    if not valid or league["weight"] <= 0:
        return {}, 0, 0.0, 0.0

    avg_home = league["home_goals"] / league["weight"]
    avg_away = league["away_goals"] / league["weight"]
    for home, away, hg, ag, weight in valid:
        h, a = teams[home], teams[away]
        h["home_scored"] += hg * weight
        h["home_conceded"] += ag * weight
        h["home_weight"] += weight
        h["played"] += 1
        a["away_scored"] += ag * weight
        a["away_conceded"] += hg * weight
        a["away_weight"] += weight
        a["played"] += 1

    # Shrink venue rates toward league scoring rates to reduce overfitting.
    stats = {}
    for name, s in teams.items():
        hw, aw = s["home_weight"], s["away_weight"]
        stats[name] = {
            "played": s["played"],
            "home_attack": weighted_rate(s["home_scored"], hw, avg_home) / avg_home,
            "home_defence": weighted_rate(s["home_conceded"], hw, avg_away) / avg_away,
            "away_attack": weighted_rate(s["away_scored"], aw, avg_away) / avg_away,
            "away_defence": weighted_rate(s["away_conceded"], aw, avg_home) / avg_home,
        }
    return stats, len(valid), avg_home, avg_away


def make_prediction(match, stats, avg_home, avg_away):
    home, away = match["home_team"], match["away_team"]
    hs, aws = stats[home], stats[away]
    home_xg = avg_home * hs["home_attack"] * aws["away_defence"]
    away_xg = avg_away * aws["away_attack"] * hs["home_defence"]
    # Keep pathological estimates bounded while preserving meaningful differences.
    home_xg = min(4.5, max(0.15, home_xg))
    away_xg = min(4.5, max(0.15, away_xg))

    hp = [poisson_probability(home_xg, g) for g in range(MAX_GOALS + 1)]
    ap = [poisson_probability(away_xg, g) for g in range(MAX_GOALS + 1)]
    matrix = [[x * y for y in ap] for x in hp]
    # Normalize the finite score grid so every market sums to 100%.
    mass = sum(map(sum, matrix))
    matrix = [[v / mass for v in row] for row in matrix]

    home_win = draw = away_win = over = btts = 0.0
    scorelines = []
    for h, row in enumerate(matrix):
        for a, p in enumerate(row):
            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p
            if h + a >= 3:
                over += p
            if h > 0 and a > 0:
                btts += p
            scorelines.append((p, h, a))
    scorelines.sort(reverse=True)

    return {
        "date": match.get("date", ""), "home_team": home, "away_team": away,
        "home_win": round(home_win * 100, 2), "draw": round(draw * 100, 2),
        "away_win": round(away_win * 100, 2),
        "over_2_5": round(over * 100, 2), "under_2_5": round((1 - over) * 100, 2),
        "btts_yes": round(btts * 100, 2), "btts_no": round((1 - btts) * 100, 2),
        "home_xg": round(home_xg, 2), "away_xg": round(away_xg, 2),
        "most_likely_score": f"{scorelines[0][1]}-{scorelines[0][2]}",
        "model": "Recency-weighted venue Poisson",
    }


def predict():
    results, fixtures = read_csv(RESULTS), read_csv(FIXTURES)
    today = datetime.now(timezone.utc).date()
    stats, used_results, avg_home, avg_away = build_team_stats(results, today)
    predictions, skipped = [], 0
    for match in fixtures:
        home, away = (match.get("home_team") or "").strip(), (match.get("away_team") or "").strip()
        fixture_date = parse_date(match.get("date"))
        if not home or not away or not fixture_date or fixture_date < today:
            skipped += 1
            continue
        if home not in stats or away not in stats:
            skipped += 1
            continue
        if stats[home]["played"] < MIN_TEAM_MATCHES or stats[away]["played"] < MIN_TEAM_MATCHES:
            skipped += 1
            continue
        predictions.append(make_prediction(match, stats, avg_home, avg_away))

    DATA.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "Recency-weighted venue-specific Poisson with Bayesian shrinkage",
        "training_matches": used_results,
        "fixtures_considered": len(fixtures),
        "fixtures_skipped": skipped,
        "settings": {"half_life_days": HALF_LIFE_DAYS, "prior_matches": PRIOR_MATCHES},
        "predictions": predictions,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Generated {len(predictions)} predictions; skipped {skipped}; trained on {used_results} results.")
    return payload


if __name__ == "__main__":
    predict()
