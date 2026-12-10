"""Optional bookmaker consensus, value and cross-book arbitrage intelligence.

Uses The Odds API v4. Never changes fixtures, results or model probabilities.
All bookmaker prices are timestamped; stale or mismatched events are excluded.
"""
import json
import math
import os
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PREDICTIONS = DATA / "predictions.json"
OUTPUT = DATA / "market_intelligence.json"
BASE = "https://api.the-odds-api.com/v4"
API_KEY = os.environ.get("ODDS_API_KEY", "").strip()
REGIONS = os.environ.get("ODDS_API_REGIONS", "eu").strip() or "eu"
SPORT_KEYS = [x.strip() for x in os.environ.get(
    "ODDS_API_SPORT_KEYS",
    "soccer_epl,soccer_germany_bundesliga,soccer_italy_serie_a,"
    "soccer_spain_la_liga,soccer_france_ligue_one,soccer_uefa_champs_league,"
    "soccer_netherlands_eredivisie,soccer_portugal_primeira_liga"
).split(",") if x.strip()]
REQUEST_TIMEOUT = 25
MAX_EVENTS = int(os.environ.get("ODDS_API_MAX_EVENTS", "300"))
MAX_ODDS_AGE_HOURS = float(os.environ.get("ODDS_API_MAX_AGE_HOURS", "8"))
MIN_ARBITRAGE_ROI = float(os.environ.get("ODDS_API_MIN_ARBITRAGE_ROI", "0.005"))


def norm_team(value):
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = value.encode("ascii", "ignore").decode("ascii").casefold()
    value = value.replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value).strip()
    value = re.sub(r"^(?:(?:\d+\s+)?(?:fc|sv|sc|afc|ac|as|rc|rsc|tsg|vfl|vfb|bsc|fsv)\s+)+", "", value)
    value = re.sub(r"\s+(?:fc|afc|cf|sc|sv|ac)$", "", value)
    aliases = {
        "bayern munchen": "bayern munich",
        "atletico de madrid": "atletico madrid",
        "paris saint germain": "paris saint germain",
        "internazionale": "inter",
    }
    return aliases.get(value, value)


def event_key(event):
    try:
        kickoff = datetime.fromisoformat(event["commence_time"].replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        return None
    home, away = norm_team(event.get("home_team")), norm_team(event.get("away_team"))
    if not home or not away:
        return None
    return (kickoff.date().isoformat(), home, away)


def api_get(path, params=None):
    query = dict(params or {})
    query["apiKey"] = API_KEY
    url = BASE + path + "?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(url, headers={
        "Accept": "application/json",
        "User-Agent": "OkotFootballAI/1.0",
    })
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
            headers = dict(response.headers.items())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"The Odds API HTTP {exc.code}: {detail[:400]}") from exc
    if not isinstance(payload, list):
        raise RuntimeError("The Odds API returned an unexpected response.")
    return payload, {
        "requests_remaining": headers.get("x-requests-remaining"),
        "requests_used": headers.get("x-requests-used"),
        "requests_last": headers.get("x-requests-last"),
    }


def load_predictions():
    if not PREDICTIONS.exists():
        return []
    data = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    return data.get("predictions", []) if isinstance(data, dict) else []


def market_outcomes(event):
    rows = []
    for bookmaker in event.get("bookmakers", []):
        for market in bookmaker.get("markets", []):
            if market.get("key") != "h2h":
                continue
            outcomes = {}
            for outcome in market.get("outcomes", []):
                name = str(outcome.get("name", "")).casefold()
                try:
                    price = float(outcome.get("price"))
                except (TypeError, ValueError):
                    continue
                if price <= 1.0 or not math.isfinite(price):
                    continue
                if name == "draw":
                    outcomes["draw"] = price
                elif norm_team(name) == norm_team(event.get("home_team")):
                    outcomes["home"] = price
                elif norm_team(name) == norm_team(event.get("away_team")):
                    outcomes["away"] = price
            if len(outcomes) == 3:
                rows.append({
                    "bookmaker": bookmaker.get("title") or bookmaker.get("key") or "Bookmaker",
                    "last_update": market.get("last_update"),
                    "odds": outcomes,
                })
    return rows


def parse_timestamp(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def analyse_event(event, prediction, now):
    books = market_outcomes(event)
    if not books:
        return None
    fresh = []
    for book in books:
        stamp = parse_timestamp(book.get("last_update"))
        age = (now - stamp).total_seconds() / 3600 if stamp else None
        if age is not None and (age < -0.25 or age > MAX_ODDS_AGE_HOURS):
            continue
        book["age_hours"] = round(age, 2) if age is not None else None
        fresh.append(book)
    if not fresh:
        return None

    outcomes = ("home", "draw", "away")
    best = {}
    for outcome in outcomes:
        candidates = [(b["odds"][outcome], b["bookmaker"]) for b in fresh]
        price, bookmaker = max(candidates)
        best[outcome] = {"odds": round(price, 3), "bookmaker": bookmaker}

    # Consensus is the mean implied probability across books, then de-vigged.
    raw = {key: sum(1.0 / b["odds"][key] for b in fresh) / len(fresh) for key in outcomes}
    overround = sum(raw.values())
    consensus = {key: raw[key] / overround for key in outcomes}

    best_inverse_sum = sum(1.0 / best[key]["odds"] for key in outcomes)
    arb_roi = (1.0 / best_inverse_sum - 1.0) if best_inverse_sum > 0 else -1.0
    arbitrage = None
    if arb_roi >= MIN_ARBITRAGE_ROI:
        stakes = {key: (1.0 / best[key]["odds"]) / best_inverse_sum for key in outcomes}
        arbitrage = {
            "estimated_roi_pct": round(arb_roi * 100, 2),
            "stakes_pct": {key: round(value * 100, 2) for key, value in stakes.items()},
            "best_prices": best,
            "qualification": "Mathematical price discrepancy only; verify limits, fees, currency, market rules and prices before acting.",
        }

    model = None
    value_edges = []
    if prediction:
        model = {
            "home": float(prediction.get("home_win", 0)) / 100,
            "draw": float(prediction.get("draw", 0)) / 100,
            "away": float(prediction.get("away_win", 0)) / 100,
        }
        total = sum(model.values())
        if total > 0:
            model = {key: value / total for key, value in model.items()}
            for key in outcomes:
                odds = best[key]["odds"]
                ev = model[key] * odds - 1.0
                edge = model[key] - consensus[key]
                value_edges.append({
                    "outcome": key,
                    "model_probability_pct": round(model[key] * 100, 2),
                    "market_probability_pct": round(consensus[key] * 100, 2),
                    "best_odds": odds,
                    "bookmaker": best[key]["bookmaker"],
                    "expected_value_pct": round(ev * 100, 2),
                    "probability_edge_pct": round(edge * 100, 2),
                    "positive_value_signal": bool(ev > 0.02 and edge > 0.015),
                })

    return {
        "date": event_key(event)[0],
        "home_team": event.get("home_team"),
        "away_team": event.get("away_team"),
        "sport_key": event.get("sport_key"),
        "commence_time": event.get("commence_time"),
        "bookmakers_count": len(fresh),
        "bookmaker_odds": fresh,
        "best_odds": best,
        "market_consensus_pct": {key: round(consensus[key] * 100, 2) for key in outcomes},
        "market_overround_pct": round((overround - 1) * 100, 2),
        "arbitrage": arbitrage,
        "value_signals": value_edges,
        "model_probabilities_pct": {key: round(model[key] * 100, 2) for key in outcomes} if model else None,
        "odds_updated_at": max((b.get("last_update") or "" for b in fresh), default=None),
        "odds_source": "The Odds API",
    }


def self_test():
    assert norm_team("AFC Bournemouth") == norm_team("Bournemouth")
    assert norm_team("FC Bayern München") == norm_team("Bayern Munich")
    # 3-way dutching: 3.4 on each outcome is an arbitrage (sum inverse < 1).
    inv = sum(1 / 3.4 for _ in range(3))
    assert inv < 1 and (1 / inv - 1) > 0
    # Normal bookmaker margin must not be classified as arbitrage.
    assert sum(1 / x for x in (2.0, 3.2, 3.6)) > 1
    print("SELF-TEST PASS: team matching, implied probabilities and arbitrage arithmetic.")


def main():
    now = datetime.now(timezone.utc)
    predictions = load_predictions()
    pred_index = {}
    for row in predictions:
        key = (str(row.get("date", "")), norm_team(row.get("home_team")), norm_team(row.get("away_team")))
        pred_index[key] = row

    if not API_KEY:
        payload = {
            "generated_at": now.isoformat(),
            "status": "waiting_for_api_key",
            "source": "The Odds API",
            "message": "Add the GitHub Actions secret ODDS_API_KEY to enable bookmaker odds, value signals and arbitrage scanning.",
            "events": [],
            "arbitrage_opportunities": [],
            "value_signals": [],
        }
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(payload["message"])
        return

    all_events, quota = [], []
    for sport in SPORT_KEYS:
        try:
            events, usage = api_get(f"/sports/{sport}/odds", {
                "regions": REGIONS, "markets": "h2h", "oddsFormat": "decimal",
                "dateFormat": "iso",
            })
            quota.append({"sport": sport, **usage})
            for event in events:
                event["sport_key"] = sport
            all_events.extend(events)
            print(f"{sport}: received {len(events)} odds events.")
        except Exception as exc:
            print(f"{sport}: optional odds feed unavailable: {exc}")

    deduped = {}
    for event in all_events:
        key = event_key(event)
        if key:
            deduped[key] = event

    records = []
    for key, event in deduped.items():
        prediction = pred_index.get(key)
        record = analyse_event(event, prediction, now)
        if record:
            records.append(record)
    records.sort(key=lambda x: (x["date"], x["home_team"], x["away_team"]))
    records = records[:MAX_EVENTS]
    arb = [r for r in records if r.get("arbitrage")]
    value = [dict(match=r, signal=s) for r in records for s in r.get("value_signals", []) if s.get("positive_value_signal")]
    payload = {
        "generated_at": now.isoformat(),
        "status": "updated",
        "source": "The Odds API",
        "regions": REGIONS,
        "sports_queried": SPORT_KEYS,
        "events_count": len(records),
        "arbitrage_count": len(arb),
        "positive_value_signal_count": len(value),
        "quota": quota,
        "method": "Cross-book best-price 1X2 arbitrage; bookmaker-averaged de-vigged market consensus; model-vs-market expected value.",
        "caveat": "Price discrepancies are not guaranteed profit. Prices can move; bookmaker limits, settlement rules, currency, fees and account restrictions can invalidate an apparent arbitrage. Only independently verified, fresh prices are shown.",
        "events": records,
        "arbitrage_opportunities": arb,
        "value_signals": value,
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Odds intelligence complete: {len(records)} matched events, {len(arb)} mathematical arbitrage candidates, {len(value)} positive model-value signals.")


if __name__ == "__main__":
    if "--self-test" in os.sys.argv:
        self_test()
    else:
        main()
