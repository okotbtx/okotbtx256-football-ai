"""Fetch BetPawa Uganda pre-match 1X2 odds from OddsRelay raw feed."""
import gzip
import json
import os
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


def extract_prices(event):
    """Read only BetPawa's h2h outcomes; never substitute another bookmaker."""
    home = str(event.get("home_team") or "")
    away = str(event.get("away_team") or "")
    prices = {}
    bookmaker_update = None
    for bookmaker in event.get("bookmakers") or []:
        if bookmaker.get("key") != BOOKMAKER:
            continue
        bookmaker_update = bookmaker.get("last_update")
        for market in bookmaker.get("markets") or []:
            if market.get("key") != "h2h":
                continue
            for outcome in market.get("outcomes") or []:
                name = norm(outcome.get("name"))
                price = outcome.get("price")
                try:
                    price = float(price)
                except (TypeError, ValueError):
                    continue
                if price <= 1:
                    continue
                if name == norm(home):
                    prices["home_win"] = price
                elif name == norm(away):
                    prices["away_win"] = price
                elif name in ("draw", "thedraw"):
                    prices["draw"] = price
    return prices, bookmaker_update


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

    params = {
        "region": REGION,
        "sports": "soccer",
        "bookmakers": BOOKMAKER,
        "markets": "h2h",
        "commenceTimeFrom": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commenceTimeTo": (now + timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quote": "true",
    }
    quote = request_json(params)
    quoted_cost = int(quote.get("cost", 0) or 0)
    remaining = quote.get("remaining")
    if remaining is not None and quoted_cost > int(remaining):
        raise RuntimeError(f"OddsRelay token balance too low: quote {quoted_cost}, remaining {remaining}.")

    params.pop("quote")
    collected = {}
    cursor = None
    processed_at = None
    while True:
        page_params = dict(params)
        if cursor:
            page_params["cursor"] = cursor
        page = request_json(page_params)
        meta = page.get("meta") or {}
        processed_at = meta.get("processed_at") or processed_at
        for event in page.get("data") or []:
            home = event.get("home_team")
            away = event.get("away_team")
            commence = event.get("commence_time") or ""
            if not home or not away or not commence:
                continue
            prices, bookie_updated = extract_prices(event)
            if not prices:
                continue
            item = {
                "date": str(commence)[:10],
                "home_team": home,
                "away_team": away,
                "competition": event.get("sport_title") or event.get("competition_key") or "",
                "commence_time": commence,
                "odds": prices,
                "updated_at": bookie_updated or processed_at or now.isoformat(),
                "event_id": event.get("id"),
            }
            collected[(item["date"], norm(home), norm(away))] = item
        cursor = meta.get("next_cursor")
        if not cursor:
            break

    payload["updated_at"] = processed_at or now.isoformat()
    payload["matches"] = list(collected.values())
    payload["event_count"] = len(payload["matches"])
    payload["quoted_tokens"] = quoted_cost
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(payload['matches'])} BetPawa Uganda football events; quoted token cost: {quoted_cost}.")


if __name__ == "__main__":
    main()
