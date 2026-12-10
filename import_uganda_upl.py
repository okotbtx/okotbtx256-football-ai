"""Import completed Uganda Premier League results from the official UPL results archive.

This importer writes only data/uganda_premier_league_results.csv. It never edits
or replaces data/historical_results.csv.
"""
import argparse
import csv
import re
import sys
import urllib.error
import urllib.request
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path

SOURCE_URL = "https://upl.co.ug/results/"
OUTPUT = Path("data/uganda_premier_league_results.csv")
COMPETITION = "UG-UPL"
COLUMNS = ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"]
DATE_RE = re.compile(r"^\s*(\d{2}/\d{2}/\d{4})\s*$")
SCORE_RE = re.compile(r"^\s*(\d{1,2})\s*[-–]\s*(\d{1,2})\s*$")
TEAMS_RE = re.compile(r"^\s*(.+?)\s+vs\s+(.+?)\s*$", re.IGNORECASE)


class ResultLinkParser(HTMLParser):
    """Collect text grouped by anchor so date, score and teams stay together."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            self.current = []

    def handle_data(self, data):
        if self.current is not None:
            self.current.append(data)

    def handle_entityref(self, name):
        # convert_charrefs handles normal HTML entities.
        pass

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self.current is not None:
            value = " ".join(" ".join(self.current).split())
            if value:
                self.links.append(value)
            self.current = None


def clean_team(value):
    value = re.sub(r"\s+View all matches\s*$", "", value, flags=re.IGNORECASE)
    return value.strip(" -–:")


def parse_archive(html, today=None):
    today = today or date.today()
    parser = ResultLinkParser()
    parser.feed(html)
    found = {}
    rejected = {"postponed_or_unplayed": 0, "invalid_or_future": 0, "not_result_link": 0}

    links = parser.links
    index = 0
    while index < len(links):
        date_match = DATE_RE.fullmatch(links[index])
        if not date_match:
            rejected["not_result_link"] += 1
            index += 1
            continue

        # Results cards have a date, exact score, and team-pair anchor.
        # Fixture cards have kickoff times (e.g. 4:00 pm), not score anchors.
        parts = [links[index]]
        look = index + 1
        while look < len(links) and len(parts) < 4 and not DATE_RE.fullmatch(links[look]):
            parts.append(links[look])
            look += 1
        index = max(index + 1, look)

        score_match = next((m for part in parts if (m := SCORE_RE.fullmatch(part))), None)
        teams_match = next((m for part in parts if (m := TEAMS_RE.fullmatch(part))), None)
        if not score_match or not teams_match:
            rejected["postponed_or_unplayed"] += 1
            continue
        try:
            match_date = datetime.strptime(date_match.group(1), "%d/%m/%Y").date()
            home_goals, away_goals = int(score_match.group(1)), int(score_match.group(2))
        except (ValueError, TypeError):
            rejected["invalid_or_future"] += 1
            continue
        home = clean_team(teams_match.group(1))
        away = clean_team(teams_match.group(2))
        if (match_date > today or not home or not away or
                home.casefold() == away.casefold() or
                home_goals > 20 or away_goals > 20 or
                not re.search(r"[A-Za-z]", home) or not re.search(r"[A-Za-z]", away)):
            rejected["invalid_or_future"] += 1
            continue
        row = {
            "date": match_date.isoformat(),
            "competition": COMPETITION,
            "home_team": home,
            "away_team": away,
            "home_goals": home_goals,
            "away_goals": away_goals,
        }
        key = (row["date"], home.casefold(), away.casefold())
        found[key] = row

    return sorted(found.values(), key=lambda r: (r["date"], r["home_team"], r["away_team"])), rejected


def fetch_archive():
    request = urllib.request.Request(
        SOURCE_URL,
        headers={"User-Agent": "OkotFootballAI/1.0 (+official results importer)", "Accept": "text/html"},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        if response.status != 200:
            raise RuntimeError(f"Official UPL archive returned HTTP {response.status}")
        content_type = response.headers.get("Content-Type", "")
        if "html" not in content_type.casefold():
            raise RuntimeError(f"Unexpected official archive content type: {content_type}")
        return response.read().decode("utf-8", errors="replace")


def load_existing():
    rows = {}
    if OUTPUT.exists():
        with OUTPUT.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if all((row.get(c) or "").strip() for c in COLUMNS):
                    row["home_team"] = clean_team(row["home_team"])
                    row["away_team"] = clean_team(row["away_team"])
                    # Discard old fixture-time rows from earlier parser versions.
                    if (re.match(r"^(?:am|pm)\s+", row["home_team"], re.IGNORECASE) or
                            re.match(r"^(?:am|pm)\s+", row["away_team"], re.IGNORECASE)):
                        continue
                    key = (row["date"], row["home_team"].casefold(), row["away_team"].casefold())
                    rows[key] = {c: row[c] for c in COLUMNS}
    return rows


def write_rows(rows):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    sample = """
    <a>09/12/2026</a><a>0 - 0</a><a>URA FC vs BUL FC</a>
    <a>08/12/2026</a><a>1 - 0</a><a>SC Villa vs NEC FC</a>
    <a>08/12/2026</a><a>2 - 1</a><a>Team A vs Team B</a><a>View all matches</a>
    <a>07/12/2026</a><a>Postponed</a><a>Kitara FC vs Blacks Power FC</a>
    <a>10/12/2026</a><a>4:00 pm</a><a>Blacks Power FC vs Kataka FC</a>
    <a>10/12/2026</a><a>8:00 pm</a><a>Vipers SC vs KCCA FC</a>
    <a>11/12/2026</a><a>2 - 1</a><a>Team A vs Team B</a>
    """
    rows, rejected = parse_archive(sample, today=date(2026, 12, 10))
    assert len(rows) == 3, rows
    assert rows[0]["home_team"] == "SC Villa"
    assert rows[0]["away_goals"] == 0
    assert any(row["away_team"] == "Team B" for row in rows)
    assert rejected["postponed_or_unplayed"] >= 1
    assert rejected["invalid_or_future"] >= 1
    print("SELF-TEST PASS: completed scores accepted; postponed, N/A and future fixtures rejected.")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true")
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    if args.self_test:
        self_test()
        return

    html = fetch_archive()
    parsed, rejected = parse_archive(html)
    if not parsed:
        raise RuntimeError("No valid completed UPL results found; existing Uganda CSV was left unchanged.")

    merged = load_existing()
    before = len(merged)
    for row in parsed:
        key = (row["date"], row["home_team"].casefold(), row["away_team"].casefold())
        merged[key] = row
    rows = sorted(merged.values(), key=lambda r: (r["date"], r["home_team"], r["away_team"]))
    print(f"Source: {SOURCE_URL}")
    print(f"Valid completed results in source: {len(parsed)}")
    print(f"New unique results: {len(merged) - before}")
    print(f"Total Uganda results after merge: {len(rows)}")
    print(f"Rejected postponed/unplayed: {rejected['postponed_or_unplayed']}")
    print(f"Rejected invalid/future: {rejected['invalid_or_future']}")
    print(f"Other links ignored: {rejected['not_result_link']}")
    print(f"Date range: {rows[0]['date']} to {rows[-1]['date']}")
    if args.dry_run:
        print("DRY RUN: no file written.")
        return
    write_rows(rows)
    print(f"Saved separate Uganda dataset: {OUTPUT}")


if __name__ == "__main__":
    main()
