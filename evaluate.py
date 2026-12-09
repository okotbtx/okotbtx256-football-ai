"""Compare competition-aware predictions with a pooled-league baseline.

Uses an expanding chronological holdout. For every test match, training data
contains only matches played on strictly earlier dates. The two models are
scored on the exact same matches.
"""
import json
import math
from datetime import timedelta

from predict import DATA, RESULTS, read_csv, parse_date, build_team_stats, make_prediction

MIN_TEAM_MATCHES = 3
EPSILON = 1e-12


def brier_binary(probability, outcome):
    return (probability - outcome) ** 2


def score_predictions(records):
    if not records:
        return None
    count = len(records)
    accuracy = 0
    multiclass_brier = 0.0
    over_brier = 0.0
    btts_brier = 0.0
    multiclass_log_loss = 0.0

    for pred, hg, ag in records:
        probs = [
            pred["home_win"] / 100,
            pred["draw"] / 100,
            pred["away_win"] / 100,
        ]
        actual_index = 0 if hg > ag else (1 if hg == ag else 2)
        actual = [1.0 if i == actual_index else 0.0 for i in range(3)]
        accuracy += int(max(range(3), key=lambda i: probs[i]) == actual_index)
        multiclass_brier += sum((p - a) ** 2 for p, a in zip(probs, actual))
        multiclass_log_loss -= math.log(max(EPSILON, probs[actual_index]))
        over_brier += brier_binary(pred["over_2_5"] / 100, float(hg + ag >= 3))
        btts_brier += brier_binary(
            pred["btts_yes"] / 100, float(hg > 0 and ag > 0)
        )

    return {
        "matches": count,
        "accuracy_pct": round(100 * accuracy / count, 2),
        "1x2_brier": round(multiclass_brier / count, 4),
        "1x2_log_loss": round(multiclass_log_loss / count, 4),
        "over_2_5_brier": round(over_brier / count, 4),
        "btts_yes_brier": round(btts_brier / count, 4),
    }


def main():
    rows = []
    for row in read_csv(RESULTS):
        match_date = parse_date(row.get("date"))
        try:
            home_goals = int(row["home_goals"])
            away_goals = int(row["away_goals"])
        except (KeyError, TypeError, ValueError):
            continue
        if (match_date and home_goals >= 0 and away_goals >= 0
                and row.get("home_team") and row.get("away_team")):
            rows.append((match_date, row, home_goals, away_goals))

    rows.sort(key=lambda item: item[0])
    if len(rows) < 50:
        raise SystemExit("Need at least 50 valid historical matches for a meaningful holdout test.")

    holdout = rows[int(len(rows) * 0.8):]
    baseline_records = []
    competition_records = []
    comp_specific = 0
    global_fallbacks = 0
    skipped = 0

    for match_date, row, hg, ag in holdout:
        # Exclude same-day matches to prevent leakage between simultaneous fixtures.
        history = [item[1] for item in rows if item[0] < match_date]
        if len(history) < 20:
            skipped += 1
            continue

        cutoff = match_date - timedelta(days=1)
        baseline_stats, _, baseline_home, baseline_away = build_team_stats(
            history, cutoff
        )
        home = row["home_team"]
        away = row["away_team"]

        # Baseline eligibility defines the shared sample for both models.
        if (home not in baseline_stats or away not in baseline_stats
                or min(baseline_stats[home]["played"],
                       baseline_stats[away]["played"]) < MIN_TEAM_MATCHES):
            skipped += 1
            continue

        baseline_pred = make_prediction(
            row, baseline_stats, baseline_home, baseline_away
        )
        baseline_records.append((baseline_pred, hg, ag))

        competition = (row.get("competition") or "").strip()
        comp_stats, comp_home, comp_away = {}, 0.0, 0.0
        if competition:
            comp_stats, _, comp_home, comp_away = build_team_stats(
                history, cutoff, competition=competition
            )

        if (home in comp_stats and away in comp_stats
                and min(comp_stats[home]["played"],
                        comp_stats[away]["played"]) >= MIN_TEAM_MATCHES):
            selected_stats, selected_home, selected_away = (
                comp_stats, comp_home, comp_away
            )
            comp_specific += 1
        else:
            selected_stats, selected_home, selected_away = (
                baseline_stats, baseline_home, baseline_away
            )
            global_fallbacks += 1

        competition_pred = make_prediction(
            row, selected_stats, selected_home, selected_away
        )
        competition_records.append((competition_pred, hg, ag))

    baseline_metrics = score_predictions(baseline_records)
    competition_metrics = score_predictions(competition_records)
    if not baseline_metrics or not competition_metrics:
        raise SystemExit("No holdout matches had enough prior team history to evaluate.")

    report = {
        "method": (
            "Expanding chronological holdout (last 20% of matches); "
            "strictly earlier dates only; both models scored on identical matches"
        ),
        "historical_matches": len(rows),
        "holdout_matches_available": len(holdout),
        "matches_skipped_for_insufficient_history": skipped,
        "competition_specific_predictions": comp_specific,
        "global_fallback_predictions": global_fallbacks,
        "baseline": {
            "name": "Pooled all-competition recency-weighted venue Poisson",
            **baseline_metrics,
        },
        "competition_aware": {
            "name": "Competition-aware recency-weighted venue Poisson with pooled fallback",
            **competition_metrics,
        },
        "change_vs_baseline": {
            "accuracy_percentage_points": round(
                competition_metrics["accuracy_pct"] - baseline_metrics["accuracy_pct"], 2
            ),
            "1x2_brier": round(
                competition_metrics["1x2_brier"] - baseline_metrics["1x2_brier"], 4
            ),
            "1x2_log_loss": round(
                competition_metrics["1x2_log_loss"] - baseline_metrics["1x2_log_loss"], 4
            ),
            "over_2_5_brier": round(
                competition_metrics["over_2_5_brier"] - baseline_metrics["over_2_5_brier"], 4
            ),
            "btts_yes_brier": round(
                competition_metrics["btts_yes_brier"] - baseline_metrics["btts_yes_brier"], 4
            ),
        },
        "interpretation": (
            "Positive accuracy change is better. Negative Brier/log-loss changes are better. "
            "A zero change means the competition-aware model made no difference on this sample. "
            "This is a single holdout comparison, not proof of future performance."
        ),
    }

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
