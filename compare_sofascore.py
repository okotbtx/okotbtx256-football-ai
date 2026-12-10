"""Compare Okot 1X2 probabilities with pre-match SofaScore market-implied probabilities."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
HISTORY = DATA / "prediction_history.csv"
SOFASCORE = DATA / "sofascore_predictions.csv"
REPORT = DATA / "sofascore_comparison.json"


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple((row.get(k) or "").strip().casefold()
                 for k in ("date", "competition", "home_team", "away_team"))


def probs(row, fields):
    try:
        values = [float(row.get(field, "")) for field in fields]
    except (TypeError, ValueError):
        return None
    if any(v < 0 or v > 100 for v in values) or sum(values) <= 0:
        return None
    if abs(sum(values) - 100) > 2:
        return None
    total = sum(values)
    return [v / total for v in values]


def main():
    history = {key(r): r for r in rows(HISTORY)}
    sofascore = {key(r): r for r in rows(SOFASCORE)}
    common = []
    for match_key, other in sofascore.items():
        okot = history.get(match_key)
        if not okot or not okot.get("actual_home_goals") or not okot.get("actual_away_goals"):
            continue
        op = probs(okot, ("home_win", "draw", "away_win"))
        sp = probs(other, ("home_win", "draw", "away_win"))
        if op is None or sp is None:
            continue
        hg, ag = int(okot["actual_home_goals"]), int(okot["actual_away_goals"])
        actual = 0 if hg > ag else 1 if hg == ag else 2
        common.append({"key": match_key, "actual": actual, "okot": op, "sofascore": sp})

    def metrics(name):
        if not common:
            return {"accuracy": None, "brier": None}
        correct = sum(max(range(3), key=lambda i: m[name][i]) == m["actual"] for m in common)
        brier = sum(sum((m[name][i] - (1 if i == m["actual"] else 0)) ** 2
                        for i in range(3)) for m in common) / len(common)
        return {"accuracy": round(100 * correct / len(common), 2),
                "brier": round(brier, 5)}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "SofaScore market-implied 1X2 probabilities; values are normalized to sum to 100%.",
        "matched_completed_matches": len(common),
        "okot": metrics("okot"),
        "sofascore": metrics("sofascore"),
        "method": "Same completed fixtures; 1X2 accuracy and multiclass Brier score. No match is scored until the Okot tracker records its final result."
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
