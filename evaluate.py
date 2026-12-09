"""Chronological holdout evaluation (no same-day or future results in training)."""
import json
from datetime import timedelta
from pathlib import Path
from predict import DATA, RESULTS, read_csv, parse_date, build_team_stats, make_prediction


def brier_binary(probability, outcome):
    return (probability - outcome) ** 2


def main():
    rows = []
    for r in read_csv(RESULTS):
        d = parse_date(r.get("date"))
        try:
            hg, ag = int(r["home_goals"]), int(r["away_goals"])
        except (KeyError, TypeError, ValueError):
            continue
        if d and hg >= 0 and ag >= 0 and r.get("home_team") and r.get("away_team"):
            rows.append((d, r, hg, ag))
    rows.sort(key=lambda x: x[0])
    if len(rows) < 50:
        raise SystemExit("Need at least 50 valid historical matches for a meaningful holdout test.")
    start = int(len(rows) * 0.8)
    test = rows[start:]
    one_x_brier, over_brier, btts_brier = [], [], []
    correct, evaluated = 0, 0
    for match_date, row, hg, ag in test:
        history = [x[1] for x in rows[:start] if x[0] < match_date]
        # Include earlier holdout matches as the simulation progresses, never same-day matches.
        history += [x[1] for x in rows[start:] if x[0] < match_date]
        if len(history) < 20:
            continue
        stats, _, avg_home, avg_away = build_team_stats(history, match_date - timedelta(days=1))
        home, away = row["home_team"], row["away_team"]
        if home not in stats or away not in stats or min(stats[home]["played"], stats[away]["played"]) < 3:
            continue
        pred = make_prediction(row, stats, avg_home, avg_away)
        probs = [pred["home_win"] / 100, pred["draw"] / 100, pred["away_win"] / 100]
        actual = [1, 0, 0] if hg > ag else ([0, 1, 0] if hg == ag else [0, 0, 1])
        one_x_brier.append(sum((p - a) ** 2 for p, a in zip(probs, actual)))
        over_brier.append(brier_binary(pred["over_2_5"] / 100, float(hg + ag >= 3)))
        btts_brier.append(brier_binary(pred["btts_yes"] / 100, float(hg > 0 and ag > 0)))
        correct += int(probs.index(max(probs)) == actual.index(1))
        evaluated += 1
    if not evaluated:
        raise SystemExit("No holdout matches had enough prior team history to evaluate.")
    report = {
        "method": "Chronological 80/20 holdout; only matches before each test date used",
        "holdout_matches_available": len(test), "matches_evaluated": evaluated,
        "one_x2_accuracy_pct": round(100 * correct / evaluated, 2),
        "one_x2_brier_score": round(sum(one_x_brier) / evaluated, 4),
        "over_2_5_brier_score": round(sum(over_brier) / evaluated, 4),
        "btts_yes_brier_score": round(sum(btts_brier) / evaluated, 4),
        "interpretation": "Lower Brier scores are better; accuracy alone does not measure probability quality.",
    }
    out = DATA / "evaluation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
