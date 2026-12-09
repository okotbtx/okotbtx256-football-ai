"""Chronological holdout evaluation with competition-aware training statistics."""
import json
from datetime import timedelta
from predict import DATA, RESULTS, read_csv, parse_date, build_team_stats, make_prediction

MIN_TEAM_MATCHES = 3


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
    correct, evaluated, competition_specific, global_fallbacks = 0, 0, 0, 0

    for match_date, row, hg, ag in test:
        # Strictly earlier dates only; same-day matches are excluded.
        history = [x[1] for x in rows if x[0] < match_date]
        if len(history) < 20:
            continue

        cutoff = match_date - timedelta(days=1)
        global_stats, _, global_home, global_away = build_team_stats(history, cutoff)
        competition = (row.get("competition") or "").strip()
        if competition:
            comp_stats, _, comp_home, comp_away = build_team_stats(
                history, cutoff, competition=competition
            )
        else:
            comp_stats, comp_home, comp_away = {}, 0.0, 0.0

        home, away = row["home_team"], row["away_team"]
        if (home in comp_stats and away in comp_stats
                and min(comp_stats[home]["played"], comp_stats[away]["played"]) >= MIN_TEAM_MATCHES):
            stats, avg_home, avg_away = comp_stats, comp_home, comp_away
            competition_specific += 1
        else:
            stats, avg_home, avg_away = global_stats, global_home, global_away
            global_fallbacks += 1

        if (home not in stats or away not in stats
                or min(stats[home]["played"], stats[away]["played"]) < MIN_TEAM_MATCHES):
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
        "holdout_matches_available": len(test),
        "matches_evaluated": evaluated,
        "competition_specific_predictions": competition_specific,
        "global_fallback_predictions": global_fallbacks,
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
