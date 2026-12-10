"""Walk-forward validation for Okot Football AI's Uganda Premier League model.

Every target match is predicted using strictly earlier calendar dates only.
All matches on the target date are excluded because source timestamps are unavailable.
"""
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path

import predict

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = DATA / "uganda_validation.json"
COMPETITION = "UG-UPL"


def outcome(home_goals, away_goals):
    if home_goals > away_goals:
        return "home"
    if home_goals == away_goals:
        return "draw"
    return "away"


def main():
    all_results = predict.load_results()
    matches = [
        row for row in all_results
        if (row.get("competition") or "").strip() == COMPETITION
    ]
    if not matches:
        raise SystemExit("No Uganda Premier League completed results available.")

    evaluation_path = DATA / "evaluation.json"
    try:
        settings = json.loads(evaluation_path.read_text(encoding="utf-8")).get(
            "selected_settings", {}
        )
    except (OSError, json.JSONDecodeError):
        settings = {}

    half_life = float(settings.get("half_life_days", predict.HALF_LIFE_DAYS))
    prior_matches = float(settings.get("prior_matches", predict.PRIOR_MATCHES))
    form_matches = int(settings.get("recent_form_matches", 5))
    form_strength = float(settings.get("recent_form_strength", 0.1))
    home_advantage = float(settings.get("home_advantage_strength", 0.0))
    elo_strength = float(settings.get("elo_strength", 0.25))

    correct = 0
    skipped = 0
    brier_total = 0.0
    log_loss_total = 0.0
    baseline_brier_total = 0.0
    baseline_log_loss_total = 0.0
    baseline_correct = 0
    evaluated = 0
    actual_counts = Counter()
    predicted_counts = Counter()
    probability_rows = []
    evaluated_dates = []

    target_dates = sorted({
        predict.parse_date(row.get("date")) for row in matches
        if predict.parse_date(row.get("date")) is not None
    })
    elo_snapshots = predict.build_elo_snapshots(all_results, target_dates)

    for match in matches:
        match_date = predict.parse_date(match.get("date"))
        if not match_date:
            skipped += 1
            continue

        try:
            comp_stats, _, comp_home, comp_away = predict.build_team_stats(
                all_results, match_date, competition=COMPETITION,
                half_life_days=half_life, prior_matches=prior_matches,
            )
        except ZeroDivisionError:
            skipped += 1
            continue
        home, away = match["home_team"], match["away_team"]

        if (home in comp_stats and away in comp_stats and
                min(comp_stats[home]["played"], comp_stats[away]["played"]) >= predict.MIN_TEAM_MATCHES):
            stats, avg_home, avg_away = comp_stats, comp_home, comp_away
            recent_form = predict.build_recent_form(
                all_results, match_date, competition=COMPETITION,
                last_n=form_matches,
            )
        else:
            try:
                stats, _, avg_home, avg_away = predict.build_team_stats(
                    all_results, match_date,
                    half_life_days=half_life, prior_matches=prior_matches,
                )
            except ZeroDivisionError:
                skipped += 1
                continue
            recent_form = predict.build_recent_form(
                all_results, match_date, last_n=form_matches,
            )

        if (home not in stats or away not in stats or
                min(stats[home]["played"], stats[away]["played"]) < predict.MIN_TEAM_MATCHES):
            skipped += 1
            continue

        prediction = predict.make_prediction(
            match, stats, avg_home, avg_away,
            recent_form=recent_form,
            form_strength=form_strength,
            home_advantage_strength=home_advantage,
            elo_ratings=elo_snapshots.get(match_date, {}),
            elo_strength=elo_strength,
        )
        probabilities = {
            "home": prediction["home_win"] / 100.0,
            "draw": prediction["draw"] / 100.0,
            "away": prediction["away_win"] / 100.0,
        }
        actual = outcome(int(match["home_goals"]), int(match["away_goals"]))
        probability_rows.append((probabilities, actual))
        predicted = max(probabilities, key=probabilities.get)
        correct += int(predicted == actual)
        actual_counts[actual] += 1
        predicted_counts[predicted] += 1
        brier_total += sum(
            (probabilities[label] - (1.0 if label == actual else 0.0)) ** 2
            for label in ("home", "draw", "away")
        ) / 3.0
        log_loss_total += -math.log(max(1e-15, probabilities[actual]))

        # Leakage-safe baseline: smoothed historical 1X2 frequencies from
        # Uganda results dated strictly before this target match date.
        prior_outcomes = [
            outcome(int(row["home_goals"]), int(row["away_goals"]))
            for row in matches
            if predict.parse_date(row.get("date")) < match_date
        ]
        prior_counts = Counter(prior_outcomes)
        baseline_probs = {
            label: (prior_counts[label] + 1.0) / (len(prior_outcomes) + 3.0)
            for label in ("home", "draw", "away")
        }
        baseline_predicted = max(baseline_probs, key=baseline_probs.get)
        baseline_correct += int(baseline_predicted == actual)
        baseline_brier_total += sum(
            (baseline_probs[label] - (1.0 if label == actual else 0.0)) ** 2
            for label in ("home", "draw", "away")
        ) / 3.0
        baseline_log_loss_total += -math.log(max(1e-15, baseline_probs[actual]))

        evaluated += 1
        evaluated_dates.append(match_date.isoformat())

    if evaluated == 0:
        raise SystemExit("No UPL matches met the minimum prior-history requirement.")

    # Diagnostic only: compare flattening the 1X2 probabilities. This sweep
    # does not select or apply a production temperature; the same walk-forward
    # sample is used only to show whether draw probabilities are suppressed.
    temperature_sweep = []
    for temperature in (0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0):
        temp_brier = temp_log_loss = 0.0
        temp_correct = 0
        temp_predicted = Counter()
        for raw_probs, actual in probability_rows:
            powered = {
                label: max(1e-15, value) ** (1.0 / temperature)
                for label, value in raw_probs.items()
            }
            total = sum(powered.values())
            calibrated = {label: value / total for label, value in powered.items()}
            predicted = max(calibrated, key=calibrated.get)
            temp_predicted[predicted] += 1
            temp_correct += int(predicted == actual)
            temp_brier += sum(
                (calibrated[label] - (1.0 if label == actual else 0.0)) ** 2
                for label in ("home", "draw", "away")
            ) / 3.0
            temp_log_loss += -math.log(max(1e-15, calibrated[actual]))
        temperature_sweep.append({
            "temperature": temperature,
            "accuracy_pct": round(100.0 * temp_correct / evaluated, 2),
            "multiclass_brier_score": round(temp_brier / evaluated, 5),
            "log_loss": round(temp_log_loss / evaluated, 5),
            "predicted_outcomes": dict(temp_predicted),
        })

    result = {
        "competition": COMPETITION,
        "method": "Walk-forward by match date; all same-day and future results excluded",
        "source_matches": len(matches),
        "evaluated_matches": evaluated,
        "skipped_for_insufficient_prior_history": skipped,
        "accuracy_pct": round(100.0 * correct / evaluated, 2),
        "multiclass_brier_score": round(brier_total / evaluated, 5),
        "log_loss": round(log_loss_total / evaluated, 5),
        "historical_frequency_baseline": {
            "accuracy_pct": round(100.0 * baseline_correct / evaluated, 2),
            "multiclass_brier_score": round(baseline_brier_total / evaluated, 5),
            "log_loss": round(baseline_log_loss_total / evaluated, 5),
            "brier_difference_model_minus_baseline": round(
                (brier_total - baseline_brier_total) / evaluated, 5
            ),
        },
        "diagnostic_temperature_sweep": temperature_sweep,\n        "actual_outcomes": dict(actual_counts),
        "predicted_outcomes": dict(predicted_counts),
        "first_evaluated_match_date": min(evaluated_dates),
        "last_evaluated_match_date": max(evaluated_dates),
        "minimum_team_matches": predict.MIN_TEAM_MATCHES,
        "selected_settings": {
            "half_life_days": half_life,
            "prior_matches": prior_matches,
            "recent_form_matches": form_matches,
            "recent_form_strength": form_strength,
            "home_advantage_strength": home_advantage,
            "elo_strength": elo_strength,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
