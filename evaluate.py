# Home-advantage experiment: isolate the added competition-relative adjustment.
"""Tune recency and Bayesian shrinkage without testing on the tuning sample.

Matches are sorted chronologically. The latest 20% are reserved as an outer
holdout, split chronologically into validation and final test halves. Settings
are selected only on validation; final-test metrics are reported once.
Every configuration is scored on the same eligible matches, and each match's
training history contains strictly earlier dates only.
"""
import json
import math
from datetime import timedelta

from predict import (
    DATA, RESULTS, HALF_LIFE_DAYS, PRIOR_MATCHES, MIN_TEAM_MATCHES,
    read_csv, load_results, parse_date, build_team_stats, build_recent_form, build_elo_snapshots, make_prediction,
)

EPSILON = 1e-12
HALF_LIFE_GRID = (60.0, 120.0, 240.0)
PRIOR_GRID = (2.0, 5.0, 10.0)
FORM_STRENGTH_GRID = (0.1, 0.2, 0.3)
HOME_ADVANTAGE_STRENGTH_GRID = (0.0, 0.25, 0.5, 1.0)
ELO_STRENGTH_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def score_predictions(records):
    if not records:
        return None
    count = len(records)
    correct = 0
    brier = log_loss = over_brier = btts_brier = 0.0
    for pred, hg, ag in records:
        probs = [pred["home_win"] / 100, pred["draw"] / 100, pred["away_win"] / 100]
        actual = 0 if hg > ag else (1 if hg == ag else 2)
        correct += int(max(range(3), key=lambda i: probs[i]) == actual)
        brier += sum((p - (1.0 if i == actual else 0.0)) ** 2 for i, p in enumerate(probs))
        log_loss -= math.log(max(EPSILON, probs[actual]))
        over_brier += (pred["over_2_5"] / 100 - float(hg + ag >= 3)) ** 2
        btts_brier += (pred["btts_yes"] / 100 - float(hg > 0 and ag > 0)) ** 2
    return {
        "matches": count,
        "accuracy_pct": round(100 * correct / count, 2),
        "1x2_brier": round(brier / count, 4),
        "1x2_log_loss": round(log_loss / count, 4),
        "over_2_5_brier": round(over_brier / count, 4),
        "btts_yes_brier": round(btts_brier / count, 4),
    }


def evaluate_configuration(rows, target_rows, half_life, prior, form_strength=0.0, home_advantage_strength=0.0, elo_strength=0.0, elo_snapshots=None):
    records = []
    baseline_records = []
    no_form_records = []
    same_form_no_home_edge_records = []
    home_edge_records = []
    skipped = 0
    for match_date, row, hg, ag in target_rows:
        history = [item[1] for item in rows if item[0] < match_date]
        if len(history) < 20:
            skipped += 1
            continue
        cutoff = match_date - timedelta(days=1)
        pooled, _, pooled_home, pooled_away = build_team_stats(history, cutoff)
        home, away = row["home_team"], row["away_team"]
        if (home not in pooled or away not in pooled
                or min(pooled[home]["played"], pooled[away]["played"]) < MIN_TEAM_MATCHES):
            skipped += 1
            continue
        competition = (row.get("competition") or "").strip()
        comp, _, comp_home, comp_away = ({}, 0, 0.0, 0.0)
        if competition:
            comp, _, comp_home, comp_away = build_team_stats(
                history, cutoff, competition=competition,
                half_life_days=half_life, prior_matches=prior
            )
        if (home in comp and away in comp
                and min(comp[home]["played"], comp[away]["played"]) >= MIN_TEAM_MATCHES):
            stats, avg_home, avg_away = comp, comp_home, comp_away
            recent_form = build_recent_form(history, match_date, competition=competition)
            home_edge_ratio = (comp_home / max(0.1, comp_away)) / (pooled_home / max(0.1, pooled_away))
        else:
            # Apply the same candidate settings and global form fallback.
            stats, _, avg_home, avg_away = build_team_stats(
                history, cutoff, half_life_days=half_life, prior_matches=prior
            )
            recent_form = build_recent_form(history, match_date)
            home_edge_ratio = 1.0
        if (home not in stats or away not in stats
                or min(stats[home]["played"], stats[away]["played"]) < MIN_TEAM_MATCHES):
            skipped += 1
            continue
        # Append both models only after candidate eligibility is confirmed, so
        # the baseline and candidate are scored on exactly the same matches.
        baseline_records.append((make_prediction(row, pooled, pooled_home, pooled_away), hg, ag))
        pre_match_elo = (elo_snapshots or {}).get(match_date, {})
        no_form_records.append((make_prediction(row, stats, avg_home, avg_away), hg, ag))
        same_form_no_home_edge_records.append((make_prediction(
            row, stats, avg_home, avg_away,
            recent_form=recent_form, form_strength=form_strength,
            elo_ratings=pre_match_elo, elo_strength=elo_strength
        ), hg, ag))
        home_edge_records.append((make_prediction(
            row, stats, avg_home, avg_away,
            recent_form=recent_form, form_strength=form_strength,
            home_advantage_ratio=home_edge_ratio,
            home_advantage_strength=home_advantage_strength,
            elo_ratings=pre_match_elo, elo_strength=elo_strength
        ), hg, ag))
        records.append((make_prediction(
            row, stats, avg_home, avg_away,
            recent_form=recent_form, form_strength=form_strength,
            elo_ratings=pre_match_elo, elo_strength=elo_strength
        ), hg, ag))
    return (score_predictions(records), score_predictions(baseline_records),
            score_predictions(no_form_records), score_predictions(same_form_no_home_edge_records),
            score_predictions(home_edge_records), skipped, same_form_no_home_edge_records)


def main():
    rows = []
    for row in load_results():
        match_date = parse_date(row.get("date"))
        try:
            hg, ag = int(row["home_goals"]), int(row["away_goals"])
        except (KeyError, TypeError, ValueError):
            continue
        if match_date and hg >= 0 and ag >= 0 and row.get("home_team") and row.get("away_team"):
            rows.append((match_date, row, hg, ag))
    rows.sort(key=lambda item: item[0])
    elo_snapshots = build_elo_snapshots([item[1] for item in rows], [item[0] for item in rows])
    if len(rows) < 80:
        raise SystemExit("Need at least 80 valid historical matches for tuning and a final test.")

    outer = rows[int(len(rows) * 0.8):]
    split = max(1, len(outer) // 2)
    validation_rows, test_rows = outer[:split], outer[split:]
    if not validation_rows or not test_rows:
        raise SystemExit("Not enough outer holdout matches to create validation and final test sets.")

    validation_results = []
    for half_life in HALF_LIFE_GRID:
        for prior in PRIOR_GRID:
            for form_strength in FORM_STRENGTH_GRID:
                for home_edge_strength in HOME_ADVANTAGE_STRENGTH_GRID:
                    for elo_strength in ELO_STRENGTH_GRID:
                        metrics, _, _, _, _, skipped, _ = evaluate_configuration(
                            rows, validation_rows, half_life, prior, form_strength, home_edge_strength,
                            elo_strength, elo_snapshots
                        )
                        if metrics:
                            validation_results.append({
                                "half_life_days": half_life,
                                "prior_matches": prior,
                                "recent_form_strength": form_strength,
                                "home_advantage_strength": home_edge_strength,
                                "elo_strength": elo_strength,
                                "validation": metrics,
                                "skipped": skipped,
                            })
    if not validation_results:
        raise SystemExit("No validation matches had enough prior team history.")

    # Select on validation only: lowest 1X2 Brier, then lowest log loss.
    best = min(validation_results, key=lambda x: (x["validation"]["1x2_brier"],
                                                  x["validation"]["1x2_log_loss"]))
    selected_half_life = best["half_life_days"]
    selected_prior = best["prior_matches"]
    selected_form_strength = best["recent_form_strength"]
    selected_home_edge_strength = best["home_advantage_strength"]
    selected_elo_strength = best["elo_strength"]

    tuned_test, baseline_test, no_form_test, same_form_no_edge_test, home_edge_test, test_skipped, test_records = evaluate_configuration(
        rows, test_rows, selected_half_life, selected_prior, selected_form_strength,
        selected_home_edge_strength, selected_elo_strength, elo_snapshots
    )
    val_result = evaluate_configuration(
        rows, validation_rows, selected_half_life, selected_prior, selected_form_strength,
        selected_home_edge_strength, selected_elo_strength, elo_snapshots
    )
    validation_records = val_result[6]

    # Fit each calibration temperature on validation only; never inspect final-test outcomes.
    def softmax_temperature(probs, temperature):
        logits = [math.log(max(EPSILON, p)) / temperature for p in probs]
        peak = max(logits)
        exps = [math.exp(x - peak) for x in logits]
        total = sum(exps)
        return [x / total for x in exps]

    def binary_temperature(prob, temperature):
        p = min(1.0 - EPSILON, max(EPSILON, prob))
        logit = math.log(p / (1.0 - p)) / temperature
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))

    temperatures = [round(0.5 + 0.05 * i, 2) for i in range(41)]
    def fit_temperature(records, kind):
        best_temp, best_loss = 1.0, float("inf")
        for temp in temperatures:
            loss = 0.0
            for pred, hg, ag in records:
                if kind == "1x2":
                    probs = softmax_temperature([pred["home_win"]/100, pred["draw"]/100, pred["away_win"]/100], temp)
                    actual = 0 if hg > ag else (1 if hg == ag else 2)
                    loss += sum((p - (1.0 if i == actual else 0.0))**2 for i, p in enumerate(probs))
                else:
                    key = "over_2_5" if kind == "over" else "btts_yes"
                    actual = float(hg + ag >= 3) if kind == "over" else float(hg > 0 and ag > 0)
                    p = binary_temperature(pred[key]/100, temp)
                    loss += (p - actual)**2
            loss /= max(1, len(records))
            if loss < best_loss:
                best_temp, best_loss = temp, loss
        return best_temp

    fitted = {kind: fit_temperature(validation_records, kind) for kind in ("1x2", "over", "btts")}
    def calibrated_records(records):
        output = []
        for pred, hg, ag in records:
            p = dict(pred)
            probs = softmax_temperature([p["home_win"]/100, p["draw"]/100, p["away_win"]/100], fitted["1x2"])
            p["home_win"], p["draw"], p["away_win"] = [round(x*100, 8) for x in probs]
            over = binary_temperature(p["over_2_5"]/100, fitted["over"])
            btts = binary_temperature(p["btts_yes"]/100, fitted["btts"])
            p["over_2_5"], p["under_2_5"] = round(over*100, 8), round((1-over)*100, 8)
            p["btts_yes"], p["btts_no"] = round(btts*100, 8), round((1-btts)*100, 8)
            output.append((p, hg, ag))
        return output
    calibrated_test = score_predictions(calibrated_records(test_records))
    if not tuned_test or not baseline_test:
        raise SystemExit("No final-test matches had enough prior team history.")

    report = {
        "method": (
            "Chronological nested-style holdout: latest 20% reserved; first half used "
            "for parameter selection; second half is untouched final test. Strictly "
            "earlier dates only; pooled baseline and tuned model share eligible matches."
        ),
        "historical_matches": len(rows),
        "outer_holdout_matches": len(outer),
        "validation_matches_available": len(validation_rows),
        "final_test_matches_available": len(test_rows),
        "parameter_grid": {
            "half_life_days": list(HALF_LIFE_GRID),
            "prior_matches": list(PRIOR_GRID),
            "minimum_team_matches": MIN_TEAM_MATCHES,
            "home_advantage_strength": list(HOME_ADVANTAGE_STRENGTH_GRID),
            "elo_strength": list(ELO_STRENGTH_GRID),
        },
        "validation_results": validation_results,
        "selected_settings": {
            "half_life_days": selected_half_life,
            "prior_matches": selected_prior,
            "recent_form_matches": 5,
            "recent_form_strength": selected_form_strength,
            "home_advantage_strength": selected_home_edge_strength,
            "elo_strength": selected_elo_strength,
            "elo_method": "Elo ratings start at 1500, K=20; only matches on earlier calendar dates are used.",
            "selection_rule": "Lowest validation 1X2 Brier; log loss breaks ties across all tested settings.",
        },
        "calibration": {
            "method": "Temperature scaling for 1X2 (softmax) and binary Over 2.5/BTTS probabilities; temperatures selected by validation Brier score only.",
            "temperature_grid": temperatures,
            "selected_temperatures": fitted,
            "validation_matches_used": len(validation_records),
        },
        "final_test": {
            "matches_skipped_for_insufficient_history": test_skipped,
            "pooled_baseline": baseline_test,
            "no_form_model_same_settings": no_form_test,
            "recent_form_model_without_extra_home_advantage": same_form_no_edge_test,
            "same_model_without_extra_home_advantage": same_form_no_edge_test,
            "model_with_extra_home_advantage": home_edge_test,
            "uncalibrated_selected_model": same_form_no_edge_test,
            "calibrated_selected_model": calibrated_test,
            "calibration_change_vs_uncalibrated": {
                "accuracy_percentage_points": round(calibrated_test["accuracy_pct"] - same_form_no_edge_test["accuracy_pct"], 2),
                "1x2_brier": round(calibrated_test["1x2_brier"] - same_form_no_edge_test["1x2_brier"], 4),
                "1x2_log_loss": round(calibrated_test["1x2_log_loss"] - same_form_no_edge_test["1x2_log_loss"], 4),
                "over_2_5_brier": round(calibrated_test["over_2_5_brier"] - same_form_no_edge_test["over_2_5_brier"], 4),
                "btts_yes_brier": round(calibrated_test["btts_yes_brier"] - same_form_no_edge_test["btts_yes_brier"], 4),
            },
            "change_vs_baseline": {
                "accuracy_percentage_points": round(home_edge_test["accuracy_pct"] - baseline_test["accuracy_pct"], 2),
                "1x2_brier": round(home_edge_test["1x2_brier"] - baseline_test["1x2_brier"], 4),
                "1x2_log_loss": round(home_edge_test["1x2_log_loss"] - baseline_test["1x2_log_loss"], 4),
                "over_2_5_brier": round(home_edge_test["over_2_5_brier"] - baseline_test["over_2_5_brier"], 4),
                "btts_yes_brier": round(home_edge_test["btts_yes_brier"] - baseline_test["btts_yes_brier"], 4),
            },
            "home_advantage_change_vs_same_model_without_it": {
                "accuracy_percentage_points": round(home_edge_test["accuracy_pct"] - same_form_no_edge_test["accuracy_pct"], 2),
                "1x2_brier": round(home_edge_test["1x2_brier"] - same_form_no_edge_test["1x2_brier"], 4),
                "1x2_log_loss": round(home_edge_test["1x2_log_loss"] - same_form_no_edge_test["1x2_log_loss"], 4),
                "over_2_5_brier": round(home_edge_test["over_2_5_brier"] - same_form_no_edge_test["over_2_5_brier"], 4),
                "btts_yes_brier": round(home_edge_test["btts_yes_brier"] - same_form_no_edge_test["btts_yes_brier"], 4),
            },
        },
        "interpretation": (
            "Changes compare recent form with the same selected model settings without form; positive accuracy and negative Brier/log-loss changes are better. "
            "The final test was not used to choose settings. Results are still limited by "
            "the size and coverage of the historical dataset and do not guarantee future accuracy."
        ),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
