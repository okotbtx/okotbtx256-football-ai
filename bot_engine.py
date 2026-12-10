"""Autonomous, evidence-gated decision layer for Okot Football AI.

Consumes the existing verified prediction and bookmaker feeds. It never invents
fixtures, odds, injuries or probabilities. A high probability is not a guarantee.
"""
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PREDICTIONS = DATA / "predictions.json"
MARKETS = DATA / "market_intelligence.json"
HISTORY = DATA / "prediction_history.csv"
OUTPUT = DATA / "bot_insights.json"

MIN_PICK_PROBABILITY = 65.0
MIN_HISTORY_MATCHES = 8
MIN_BOOKMAKERS = 2
MIN_VALUE_EDGE = 0.02
TARGET_ACCURACY = 80.0


def read_json(path):
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def read_history():
    if not HISTORY.exists():
        return []
    with HISTORY.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def safe_probability(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0 or number > 100:
        return None
    return number


def match_key(row):
    return (
        str(row.get("date", ""))[:10],
        " ".join(str(row.get("home_team", "")).casefold().split()),
        " ".join(str(row.get("away_team", "")).casefold().split()),
    )


def grade_history(rows):
    graded = []
    for row in rows:
        try:
            hg, ag = int(row["actual_home_goals"]), int(row["actual_away_goals"])
            probs = [float(row["home_win"]), float(row["draw"]), float(row["away_win"])]
        except (KeyError, TypeError, ValueError):
            continue
        if min(probs) < 0 or max(probs) > 100 or abs(sum(probs) - 100) > 1.5:
            continue
        actual = 0 if hg > ag else (1 if hg == ag else 2)
        predicted = max(range(3), key=lambda i: probs[i])
        brier = sum((probs[i] / 100 - (1.0 if i == actual else 0.0)) ** 2 for i in range(3))
        graded.append({
            "date": row.get("date", ""),
            "correct": predicted == actual,
            "brier": brier,
            "confidence": max(probs),
            "actual": actual,
        })
    if not graded:
        return {
            "graded_matches": 0, "accuracy_pct": None, "multiclass_brier": None,
            "target_accuracy_pct": TARGET_ACCURACY,
            "status": "waiting_for_completed_predictions",
        }
    accuracy = sum(x["correct"] for x in graded) / len(graded) * 100
    bins = []
    for low, high in ((65, 75), (75, 85), (85, 101)):
        sample = [x for x in graded if low <= x["confidence"] < high]
        bins.append({
            "range": f"{low}-{high-1}%",
            "sample_size": len(sample),
            "accuracy_pct": round(sum(x["correct"] for x in sample) / len(sample) * 100, 2) if sample else None,
        })
    return {
        "graded_matches": len(graded),
        "accuracy_pct": round(accuracy, 2),
        "multiclass_brier": round(sum(x["brier"] for x in graded) / len(graded), 4),
        "target_accuracy_pct": TARGET_ACCURACY,
        "status": "target_met_on_sample" if accuracy >= TARGET_ACCURACY else "below_target" if len(graded) >= 20 else "insufficient_sample",
        "confidence_buckets": bins,
        "note": "Historical hit rate is descriptive, not a guarantee. Brier score measures probability quality; lower is better.",
    }


def build_market_index(market_payload):
    index = {}
    for row in market_payload.get("events", []):
        index[match_key(row)] = row
    return index


def analyse_fixture(row, market):
    home = safe_probability(row.get("home_win"))
    draw = safe_probability(row.get("draw"))
    away = safe_probability(row.get("away_win"))
    if None in (home, draw, away):
        return None
    if abs(home + draw + away - 100) > 1.5:
        return None

    home_history = int(row.get("home_verified_history_matches") or 0)
    away_history = int(row.get("away_verified_history_matches") or 0)
    history_n = min(home_history, away_history)
    history_ok = history_n >= MIN_HISTORY_MATCHES
    quality_ok = row.get("history_quality") != "limited"
    markets = [
        ("Home win", home, "home"),
        ("Draw", draw, "draw"),
        ("Away win", away, "away"),
        ("Home or draw (1X)", home + draw, None),
        ("Away or draw (X2)", away + draw, None),
        ("Either team wins (12)", home + away, None),
    ]
    over = safe_probability(row.get("over_2_5"))
    under = safe_probability(row.get("under_2_5"))
    btts = safe_probability(row.get("btts_yes"))
    btts_no = safe_probability(row.get("btts_no"))
    if over is not None:
        markets.extend([("Over 2.5 goals", over, None), ("Under 2.5 goals", under, None)])
    if btts is not None:
        markets.extend([("Both teams to score — yes", btts, None), ("Both teams to score — no", btts_no, None)])

    candidates = []
    for label, probability, odds_key in markets:
        if probability is None or probability < MIN_PICK_PROBABILITY:
            continue
        candidate = {
            "market": label,
            "probability_pct": round(probability, 2),
            "history_matches_per_team": history_n,
            "evidence_status": "qualified" if history_ok and quality_ok else "watchlist_only",
            "reason": "Verified history threshold met." if history_ok and quality_ok else f"Needs at least {MIN_HISTORY_MATCHES} verified prior matches per team; no confident pick published.",
            "odds": None,
            "bookmaker": None,
            "expected_value_pct": None,
            "value_status": "not_assessed",
        }
        # Only compare like-for-like 1X2 markets. Never pretend a 1X2 price
        # is the price for a double-chance, goals or BTTS selection.
        if market and odds_key and market.get("bookmakers_count", 0) >= MIN_BOOKMAKERS:
            best = (market.get("best_odds") or {}).get(odds_key) or {}
            try:
                odds = float(best.get("odds"))
            except (TypeError, ValueError):
                odds = None
            if odds and odds > 1:
                ev = probability / 100 * odds - 1
                candidate.update({
                    "odds": round(odds, 3),
                    "bookmaker": best.get("bookmaker"),
                    "expected_value_pct": round(ev * 100, 2),
                    "value_status": "positive_value_signal" if ev >= MIN_VALUE_EDGE else "no_value_edge",
                })
        candidates.append(candidate)

    candidates.sort(key=lambda x: (
        x["evidence_status"] == "qualified",
        x["value_status"] == "positive_value_signal",
        x["probability_pct"],
    ), reverse=True)
    return {
        "date": row.get("date"),
        "competition": row.get("competition"),
        "home_team": row.get("home_team"),
        "away_team": row.get("away_team"),
        "status": row.get("status", "forecast"),
        "history_matches_per_team": history_n,
        "history_quality": row.get("history_quality", "unknown"),
        "model": row.get("model", "Okot statistical model"),
        "markets": candidates,
        "market_data": {
            "bookmakers_count": market.get("bookmakers_count", 0) if market else 0,
            "odds_updated_at": market.get("odds_updated_at") if market else None,
            "arbitrage": market.get("arbitrage") if market else None,
            "market_consensus_pct": market.get("market_consensus_pct") if market else None,
        } if market else None,
    }


def build_report():
    prediction_payload = read_json(PREDICTIONS)
    market_payload = read_json(MARKETS)
    prediction_rows = prediction_payload.get("predictions", [])
    market_index = build_market_index(market_payload)
    fixtures = []
    for row in prediction_rows:
        if row.get("status") == "fixture_only":
            continue
        market = market_index.get(match_key(row))
        item = analyse_fixture(row, market)
        if item:
            fixtures.append(item)
    fixtures.sort(key=lambda x: (x["date"] or "", x["competition"] or "", x["home_team"] or ""))

    qualified = []
    watchlist = []
    for fixture in fixtures:
        for candidate in fixture["markets"]:
            item = {**candidate, "date": fixture["date"], "competition": fixture["competition"],
                    "home_team": fixture["home_team"], "away_team": fixture["away_team"]}
            if candidate["evidence_status"] == "qualified":
                qualified.append(item)
            else:
                watchlist.append(item)
    qualified.sort(key=lambda x: (
        x["value_status"] == "positive_value_signal",
        x["probability_pct"],
    ), reverse=True)
    watchlist.sort(key=lambda x: x["probability_pct"], reverse=True)

    arbitrage = market_payload.get("arbitrage_opportunities", [])
    valid_arb = []
    for event in arbitrage:
        arb = event.get("arbitrage") or {}
        try:
            roi = float(arb.get("estimated_roi_pct"))
            books = int(event.get("bookmakers_count", 0))
        except (TypeError, ValueError):
            continue
        if roi > 0 and books >= MIN_BOOKMAKERS:
            valid_arb.append({
                "date": event.get("date"), "home_team": event.get("home_team"),
                "away_team": event.get("away_team"), "estimated_roi_pct": roi,
                "bookmakers_count": books, "best_prices": arb.get("best_prices"),
                "stakes_pct": arb.get("stakes_pct"),
                "odds_updated_at": event.get("odds_updated_at"),
                "warning": "Indicative only: recheck all prices, market rules, limits, settlement and fees at every bookmaker before acting.",
            })
    valid_arb.sort(key=lambda x: x["estimated_roi_pct"], reverse=True)

    graded = grade_history(read_history())
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "engine": "Okot Autonomous Football Decision Engine",
        "status": "updated" if prediction_rows else "waiting_for_predictions",
        "target_accuracy_pct": TARGET_ACCURACY,
        "measured_performance": graded,
        "coverage": {
            "fixtures_in_prediction_feed": len(prediction_rows),
            "fixtures_analysed": len(fixtures),
            "qualified_market_picks": len(qualified),
            "watchlist_only": len(watchlist),
            "arbitrage_candidates": len(valid_arb),
            "odds_feed_status": market_payload.get("status", "not_available"),
            "data_sources": ["football-data.org", "PitchAPI where available", "The Odds API where available", "verified local historical datasets"],
        },
        "decision_rules": {
            "minimum_probability_pct": MIN_PICK_PROBABILITY,
            "minimum_verified_matches_per_team": MIN_HISTORY_MATCHES,
            "minimum_bookmakers_for_value_comparison": MIN_BOOKMAKERS,
            "minimum_expected_value_pct": MIN_VALUE_EDGE * 100,
            "probability_method": "Existing competition-aware Poisson/Bayesian-shrinkage/Elo forecast; no LLM-generated probabilities.",
            "abstention": "Withhold qualified picks when history is sparse, probabilities are missing, or feeds do not match.",
        },
        "top_picks": qualified[:2],
        "qualified_picks": qualified,
        "watchlist": watchlist[:50],
        "arbitrage_candidates": valid_arb[:30],
        "disclaimer": "No prediction is certain. The 80% figure is a measured-performance target, not a promised hit rate. Apparent arbitrage can disappear or fail after limits, fees, currency and settlement rules.",
    }


def self_test():
    assert safe_probability(80) == 80.0
    assert safe_probability("nan") is None
    assert safe_probability(101) is None
    row = {
        "date": "2026-12-11", "home_team": "A", "away_team": "B",
        "home_win": 50, "draw": 25, "away_win": 25,
        "over_2_5": 70, "under_2_5": 30, "btts_yes": 60, "btts_no": 40,
        "home_verified_history_matches": 12, "away_verified_history_matches": 9,
        "history_quality": "standard",
    }
    result = analyse_fixture(row, None)
    assert result and any(x["market"] == "Over 2.5 goals" for x in result["markets"])
    assert not any(x["market"] == "Home or draw (1X)" for x in result["markets"])
    row["home_verified_history_matches"] = 2
    result = analyse_fixture(row, None)
    assert all(x["evidence_status"] == "watchlist_only" for x in result["markets"])
    # Never map a 1X2 price onto a double-chance market.
    market = {"bookmakers_count": 3, "best_odds": {"home": {"odds": 2.2, "bookmaker": "Book A"}}}
    row.update({"home_verified_history_matches": 12, "history_quality": "standard"})
    result = analyse_fixture(row, market)
    dc = next(x for x in result["markets"] if x["market"] == "Home or draw (1X)")
    assert dc["odds"] is None and dc["value_status"] == "not_assessed"
    print("SELF-TEST PASS: probability validation, evidence gating, market matching and no fabricated double-chance odds.")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        self_test()
    else:
        report = build_report()
        DATA.mkdir(exist_ok=True)
        OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Bot report generated:", OUTPUT)
        print("Qualified picks:", len(report["qualified_picks"]))
        print("Watchlist:", len(report["watchlist"]))
        print("Arbitrage candidates:", len(report["arbitrage_candidates"]))
        print("Measured accuracy:", report["measured_performance"]["accuracy_pct"])
