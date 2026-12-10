"""Fetch BetPawa Uganda pre-match football odds from OddsRelay."""
import gzip
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = "https://api.oddsrelay.io/v2/odds/raw"
KEY = os.environ.get("ODDSRELAY_KEY")
OUTPUT = Path("data/odds.json")
BOOKMAKER = "betpawa_ug"
REGION = "ug"


def request_json(params):
    url = BASE + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {KEY}",
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "User-Agent": "OkotFootballAI/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        body = response.read()
        if response.headers.get("Content-Encoding", "").lower() == "gzip":
            body = gzip.decompress(body)
        return json.loads(body.decode("utf-8"))


def norm(value):
    return "".join(ch.lower() for ch in str(value or "") if ch.isalnum())


def event_date(event):
    value = event.get("commence_time") or event.get("start_time") or event.get("commenceTime") or ""
    return str(value)[:10]


def extract_prices(event):
    prices = {}
    bookmakers = event.get("bookmakers") or event.get("books") or []
    for bookmaker in bookmakers:
        key = bookmaker.get("key") or bookmaker.get("id")
        if key != BOOKMAKER:
            continue
        for market in bookmaker.get("markets") or []:
            market_key = market.get("key") or market.get("name")
            if market_key not in ("h2h", "h2h_3way"):
                continue
            for outcome in market.get("outcomes") or []:
                side = str(outcome.get("side") or "").lower()
                name = str(outcome.get("name") or "").lower()
                price = outcome.get("price", outcome.get("odds"))
                try:
                    price = float(price)
                except (TypeError, ValueError):
                    continue
                if price <= 1:
                    continue
                if side in ("home", "draw", "away"):
                    prices[{"home": "home_win", "draw": "draw", "away": "away_win"}[side]] = price
                elif name == str(event.get("home_team", "")).lower():
                    prices["home_win"] = price
                elif name == str(event.get("away_team", "")).lower():
                    prices["away_win"] = price
                elif name in ("draw", "the draw"):
                    prices["draw"] = price
    return prices


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    payload = {
        "bookmaker": "BetPawa Uganda",
        "bookmaker_key": BOOKMAKER,
        "region": REGION,
        "updated_at": now.isoformat(),
        "matches": [],
        "status": "ok",
    }
    if not KEY:
        payload["status"] = "key_missing"
        payload["message"] = "Add ODDSRELAY_KEY in GitHub Actions secrets to enable automatic BetPawa odds."
        OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(payload["message"])
        return

    from_time = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    to_time = (now + timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {
        "region": REGION,
        "sports": "soccer",
        "bookmakers": BOOKMAKER,
        "markets": "h2h",
        "commenceTimeFrom": from_time,
        "commenceTimeTo": to_time,
        "quote": "true",
    }
    quote = request_json(params)
    meta = quote.get("meta") or {}
    quoted_cost = int(meta.get("cost", quote.get("cost", 0)) or 0)
    remaining = meta.get("remaining", quote.get("remaining"))
    if remaining is not None and quoted_cost > int(remaining):
        raise RuntimeError(f"OddsRelay token balance too low: quote {quoted_cost}, remaining {remaining}.")
    params.pop("quote")
    collected = {}
    cursor = None
    while True:
        page_params = dict(params)
        if cursor:
            page_params["cursor"] = cursor
        page = request_json(page_params)
        for event in page.get("data") or []:
            home = event.get("home_team") or event.get("home")
            away = event.get("away_team") or event.get("away")
            date = event_date(event)
            prices = extract_prices(event)
            if not home or not away or not date or not prices:
                continue
            key = (date, norm(home), norm(away))
            collected[key] = {
                "date": date,
                "home_team": home,
                "away_team": away,
                "competition": event.get("competition") or event.get("sport_title") or "",
                "commence_time": event.get("commence_time") or event.get("start_time"),
                "odds": prices,
                "event_id": event.get("id"),
            }
        cursor = (page.get("meta") or {}).get("next_cursor")
        if not cursor:
            break

    payload["matches"] = list(collected.values())
    payload["event_count"] = len(payload["matches"])
    payload["quoted_tokens"] = quoted_cost
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(payload['matches'])} BetPawa Uganda football events; quoted token cost: {quoted_cost}.")


if __name__ == "__main__":
    try:
        main()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, RuntimeError) as error:
        print(f"BetPawa odds update failed: {error}")
        raise
