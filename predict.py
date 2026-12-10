"""Generate football probabilities using competition-aware Poisson statistics."""
import csv
import json
import math
import re
import unicodedata
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = DATA / "results.csv"
FIXTURES = DATA / "fixtures.csv"
OUTPUT = DATA / "predictions.json"
HALF_LIFE_DAYS = 240.0
PRIOR_MATCHES = 10.0
MIN_TEAM_MATCHES = 2
MAX_GOALS = 10


def team_key(value):
    """Normalize provider-specific club-name variants to a shared matching key."""
    name = unicodedata.normalize("NFKD", str(value or ""))
    name = name.encode("ascii", "ignore").decode("ascii").casefold()
    name = name.replace("&", " and ")
    name = re.sub(r"[^a-z0-9]+", " ", name).strip()
    # Common club prefixes/suffixes differ between data providers.
    name = re.sub(
        r"^(?:(?:\d+\s+)?(?:fc|sv|sc|afc|ac|as|rc|rsc|tsg|vfl|vfb|bsc|fsv)\s+)+",
        "", name,
    )
    name = re.sub(r"^(?:18|19|20)\d{2}\s+", "", name)
    name = re.sub(r"\s+(?:fc|afc|cf|sc|sv|ac)$", "", name)
    aliases = {
        "bayern munchen": "bayern munich",
        "club atletico de madrid": "atletico madrid",
        "real betis balompie": "real betis",
        "real sociedad de futbol": "real sociedad",
    }
    return aliases.get(name, name)


def competition_key(value):
    """Map provider display names to the competition codes used by history."""
    name = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
    aliases = {
        "pl": "PL",
        "bl1": "BL1",
        "sc0": "SC0",
        "premiership": "SC0",
        "scottish premiership": "SC0",
        "pd": "PD",
        "sa": "SA",
        "fl1": "FL1",
        "cl": "CL",
        "premier league": "PL",
        "english premier league": "PL",
        "bundesliga": "BL1",
        "la liga": "PD",
        "laliga": "PD",
        "primera division": "PD",
        "serie a": "SA",
        "ligue 1": "FL1",
        "ligue one": "FL1",
        "champions league": "CL",
        "uefa champions league": "CL",
    }
    return aliases.get(name, name)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_results():
    """Combine expanded historical and current results without duplicate fixtures.

    Current results take precedence when the same match appears in both files.
    The exact match key includes date, competition, and both team names.
    """
    historical_path = DATA / "historical_results.csv"
    uganda_path = DATA / "uganda_premier_league_results.csv"
    scottish_path = DATA / "scottish_premiership_results.csv"
    combined = {}
    for path in (historical_path, uganda_path, scottish_path, RESULTS):
        for row in read_csv(path):
            match_date = parse_date(row.get("date"))
            home = (row.get("home_team") or "").strip()
            away = (row.get("away_team") or "").strip()
            competition = (row.get("competition") or "").strip()
            try:
                hg, ag = int(row["home_goals"]), int(row["away_goals"])
            except (KeyError, TypeError, ValueError):
                continue
            if not match_date or not home or not away or hg < 0 or ag < 0:
                continue
            key = (match_date.isoformat(), competition.casefold(),
                   home.casefold(), away.casefold())
            cleaned = dict(row)
            cleaned.update({
                "date": match_date.isoformat(), "competition": competition,
                "home_team": home, "away_team": away,
                "home_goals": str(hg), "away_goals": str(ag),
            })
            combined[key] = cleaned
    return sorted(combined.values(), key=lambda row: (
        row["date"], row["competition"], row["home_team"], row["away_team"]
    ))


def parse_date(value):
    try:
        return date.fromisoformat((value or "")[:10])
    except (TypeError, ValueError):
        return None


def poisson_probability(mean, goals):
    if mean <= 0:
        return 1.0 if goals == 0 else 0.0
    return math.exp(-mean + goals * math.log(mean) - math.lgamma(goals + 1))


def weighted_rate(total, weight, prior_rate, prior_weight=PRIOR_MATCHES):
    """Shrink small samples toward the competition scoring baseline."""
    return (total + prior_rate * prior_weight) / (weight + prior_weight)


def build_team_stats(results, today, competition=None, half_life_days=HALF_LIFE_DAYS, prior_matches=PRIOR_MATCHES):
    """Build venue-specific team rates and scoring baselines.

    If competition is supplied, only that competition contributes. Legacy
    datasets without competition labels remain supported by the global call.
    """
    league = {"home_goals": 0.0, "away_goals": 0.0, "weight": 0.0}
    teams = defaultdict(lambda: {
        "home_scored": 0.0, "home_conceded": 0.0, "home_weight": 0.0,
        "away_scored": 0.0, "away_conceded": 0.0, "away_weight": 0.0,
        "played": 0,
    })

    valid = []
    for row in results:
        if competition and competition_key(row.get("competition")) != competition_key(competition):
            continue
        match_date = parse_date(row.get("date"))
        try:
            hg, ag = int(row["home_goals"]), int(row["away_goals"])
        except (KeyError, TypeError, ValueError):
            continue
        home = (row.get("home_team") or "").strip()
        away = (row.get("away_team") or "").strip()
        if not match_date or not home or not away or hg < 0 or ag < 0:
            continue
        # Exclude every match played on the fixture date: the source stores
        # dates but not kickoff times, so same-day scores could leak post-match data.
        if match_date >= today:
            continue
        age = max(0, (today - match_date).days)
        weight = 0.5 ** (age / half_life_days)
        home_key, away_key = team_key(home), team_key(away)
        if not home_key or not away_key:
            continue
        valid.append((home_key, away_key, hg, ag, weight))
        league["home_goals"] += hg * weight
        league["away_goals"] += ag * weight
        league["weight"] += weight

    if not valid or league["weight"] <= 0:
        return {}, 0, 0.0, 0.0

    avg_home = league["home_goals"] / league["weight"]
    avg_away = league["away_goals"] / league["weight"]
    for home, away, hg, ag, weight in valid:
        h, a = teams[home], teams[away]
        h["home_scored"] += hg * weight
        h["home_conceded"] += ag * weight
        h["home_weight"] += weight
        h["played"] += 1
        a["away_scored"] += ag * weight
        a["away_conceded"] += hg * weight
        a["away_weight"] += weight
        a["played"] += 1

    stats = {}
    for name, s in teams.items():
        hw, aw = s["home_weight"], s["away_weight"]
        stats[name] = {
            "played": s["played"],
            "home_attack": weighted_rate(s["home_scored"], hw, avg_home, prior_matches) / avg_home,
            "home_defence": weighted_rate(s["home_conceded"], hw, avg_away, prior_matches) / avg_away,
            "away_attack": weighted_rate(s["away_scored"], aw, avg_away, prior_matches) / avg_away,
            "away_defence": weighted_rate(s["away_conceded"], aw, avg_home, prior_matches) / avg_home,
        }
    return stats, len(valid), avg_home, avg_away



def build_recent_form(results, today, competition=None, last_n=5, prior_matches=3.0):
    """Return smoothed recent scoring/conceding multipliers from prior matches only."""
    matches = []
    for row in results:
        if competition and competition_key(row.get("competition")) != competition_key(competition):
            continue
        match_date = parse_date(row.get("date"))
        try:
            hg, ag = int(row["home_goals"]), int(row["away_goals"])
        except (KeyError, TypeError, ValueError):
            continue
        home, away = (row.get("home_team") or "").strip(), (row.get("away_team") or "").strip()
        if match_date and match_date < today and home and away and hg >= 0 and ag >= 0:
            matches.append((match_date, home, away, hg, ag))
    if not matches:
        return {}
    total_goals = sum(hg + ag for _, _, _, hg, ag in matches)
    league_rate = total_goals / (2 * len(matches))
    team_matches = defaultdict(list)
    for match_date, home, away, hg, ag in matches:
        team_matches[team_key(home)].append((match_date, hg, ag))
        team_matches[team_key(away)].append((match_date, ag, hg))
    form = {}
    for name, games in team_matches.items():
        recent = sorted(games, key=lambda x: x[0], reverse=True)[:last_n]
        n = len(recent)
        scored = sum(x[1] for x in recent)
        conceded = sum(x[2] for x in recent)
        avg_scored = (scored + league_rate * prior_matches) / (n + prior_matches)
        avg_conceded = (conceded + league_rate * prior_matches) / (n + prior_matches)
        form[name] = {
            "attack": avg_scored / max(0.1, league_rate),
            "defence": avg_conceded / max(0.1, league_rate),
        }
    return form




def build_recent_match_stats(results, target_date, team, competition=None, last_n=5):
    """Summarize a team's latest verified completed matches before a fixture."""
    games = []
    for row in results:
        if competition and competition_key(row.get("competition")) != competition_key(competition):
            continue
        match_date = parse_date(row.get("date"))
        home = (row.get("home_team") or "").strip()
        away = (row.get("away_team") or "").strip()
        try:
            hg, ag = int(row["home_goals"]), int(row["away_goals"])
        except (KeyError, TypeError, ValueError):
            continue
        if not match_date or match_date >= target_date or hg < 0 or ag < 0:
            continue
        wanted = team_key(team)
        if wanted == team_key(home):
            gf, ga = hg, ag
        elif wanted == team_key(away):
            gf, ga = ag, hg
        else:
            continue
        outcome = "W" if gf > ga else ("D" if gf == ga else "L")
        games.append((match_date, gf, ga, outcome))
    games.sort(key=lambda item: item[0], reverse=True)
    recent = games[:last_n]
    if not recent:
        return {
            "matches": 0, "form": "", "goals_scored_avg": None,
            "goals_conceded_avg": None, "source": "verified results dataset",
        }
    count = len(recent)
    return {
        "matches": count,
        "form": "-".join(item[3] for item in recent),
        "goals_scored_avg": round(sum(item[1] for item in recent) / count, 2),
        "goals_conceded_avg": round(sum(item[2] for item in recent) / count, 2),
        "source": "verified results dataset",
    }


def build_elo_snapshots(rows, target_dates, initial_rating=1500.0, k_factor=20.0):
    """Return pre-match Elo ratings for target dates, using strictly earlier dates."""
    grouped = defaultdict(list)
    for row in rows:
        match_date = parse_date(row.get("date"))
        try:
            hg, ag = int(row["home_goals"]), int(row["away_goals"])
        except (KeyError, TypeError, ValueError):
            continue
        home = (row.get("home_team") or "").strip()
        away = (row.get("away_team") or "").strip()
        if match_date and home and away and hg >= 0 and ag >= 0:
            grouped[match_date].append((team_key(home), team_key(away), hg, ag))
    ratings = defaultdict(lambda: initial_rating)
    snapshots = {}
    wanted = set(target_dates)
    for match_date in sorted(grouped):
        if match_date in wanted:
            snapshots[match_date] = dict(ratings)
        # All matches on a date are processed only after that date's snapshot.
        for home, away, hg, ag in sorted(grouped[match_date]):
            home_rating, away_rating = ratings[home], ratings[away]
            expected_home = 1.0 / (1.0 + 10.0 ** ((away_rating - home_rating) / 400.0))
            actual_home = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            change = k_factor * (actual_home - expected_home)
            ratings[home] += change
            ratings[away] -= change
    for match_date in wanted:
        snapshots.setdefault(match_date, dict(ratings) if not grouped else {})
    return snapshots



def make_prediction(match, stats, avg_home, avg_away, recent_form=None, form_strength=0.0, home_advantage_ratio=1.0, home_advantage_strength=0.0, elo_ratings=None, elo_strength=0.0):
    home, away = match["home_team"], match["away_team"]
    hs, aws = stats[team_key(home)], stats[team_key(away)]
    home_xg = avg_home * hs["home_attack"] * aws["away_defence"]
    away_xg = avg_away * aws["away_attack"] * hs["home_defence"]
    # Apply only the competition-specific home-edge difference versus the pooled baseline.
    # The base model already includes home advantage in its home/away scoring averages.
    if home_advantage_strength > 0 and home_advantage_ratio > 0:
        edge = min(1.5, max(0.67, home_advantage_ratio))
        home_xg *= edge ** (0.5 * home_advantage_strength)
        away_xg *= edge ** (-0.5 * home_advantage_strength)
    if recent_form and form_strength > 0:
        hf = recent_form.get(team_key(home), {"attack": 1.0, "defence": 1.0})
        af = recent_form.get(team_key(away), {"attack": 1.0, "defence": 1.0})
        home_factor = min(1.3, max(0.7, hf["attack"] * af["defence"]))
        away_factor = min(1.3, max(0.7, af["attack"] * hf["defence"]))
        home_xg *= 1.0 + form_strength * (home_factor - 1.0)
        away_xg *= 1.0 + form_strength * (away_factor - 1.0)
    if elo_ratings is not None and elo_strength > 0:
        rating_gap = elo_ratings.get(team_key(home), 1500.0) - elo_ratings.get(team_key(away), 1500.0)
        elo_factor = math.exp(max(-0.35, min(0.35, rating_gap / 400.0 * elo_strength)))
        home_xg *= elo_factor
        away_xg /= elo_factor
    home_xg = min(4.5, max(0.15, home_xg))
    away_xg = min(4.5, max(0.15, away_xg))

    hp = [poisson_probability(home_xg, g) for g in range(MAX_GOALS + 1)]
    ap = [poisson_probability(away_xg, g) for g in range(MAX_GOALS + 1)]
    matrix = [[x * y for y in ap] for x in hp]
    mass = sum(map(sum, matrix))
    matrix = [[v / mass for v in row] for row in matrix]

    home_win = draw = away_win = over = btts = 0.0
    scorelines = []
    for h, row in enumerate(matrix):
        for a, p in enumerate(row):
            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p
            if h + a >= 3:
                over += p
            if h > 0 and a > 0:
                btts += p
            scorelines.append((p, h, a))
    scorelines.sort(reverse=True)

    return {
        "date": match.get("date", ""),
        "competition": match.get("competition", ""),
        "home_team": home, "away_team": away,
        "home_win": round(home_win * 100, 2),
        "draw": round(draw * 100, 2),
        "away_win": round(away_win * 100, 2),
        "over_2_5": round(over * 100, 2),
        "under_2_5": round((1 - over) * 100, 2),
        "btts_yes": round(btts * 100, 2),
        "btts_no": round((1 - btts) * 100, 2),
        "home_xg": round(home_xg, 2), "away_xg": round(away_xg, 2),
        "most_likely_score": f"{scorelines[0][1]}-{scorelines[0][2]}",
        "model": "Competition-aware recency-weighted venue Poisson with Elo adjustment",
    }


def predict():
    results, fixtures = load_results(), read_csv(FIXTURES)
    today = datetime.now(timezone.utc).date()
    global_stats, used_results, global_home, global_away = build_team_stats(results, today)
    competition_cache = {}
    predictions, skipped, global_fallbacks = [], 0, 0

    # Keep live predictions aligned with the settings selected by evaluation.
    evaluation_path = DATA / "evaluation.json"
    selected_settings = {}
    if evaluation_path.exists():
        try:
            selected_settings = json.loads(evaluation_path.read_text(encoding="utf-8")).get(
                "selected_settings", {}
            )
        except (OSError, json.JSONDecodeError):
            selected_settings = {}
    elo_strength = float(selected_settings.get("elo_strength", 0.25))
    fixture_dates = [
        parsed for row in fixtures
        if (parsed := parse_date(row.get("date"))) is not None and parsed >= today
    ]
    elo_snapshots = build_elo_snapshots(results, fixture_dates)

    for match in fixtures:
        home = (match.get("home_team") or "").strip()
        away = (match.get("away_team") or "").strip()
        fixture_date = parse_date(match.get("date"))
        if not home or not away or not fixture_date or fixture_date < today:
            skipped += 1
            continue

        competition = (match.get("competition") or "").strip()
        # Use a verified global fallback for any competition when both clubs
        # have sufficient historical results. If not, retain the fixture with
        # an explicit no-forecast status rather than fabricating probabilities.
        if competition:
            if competition not in competition_cache:
                competition_cache[competition] = build_team_stats(
                    results, today, competition=competition
                )
            comp_stats, _, comp_home, comp_away = competition_cache[competition]
        else:
            comp_stats, comp_home, comp_away = {}, 0.0, 0.0

        # Prefer competition-specific rates only when both clubs have enough
        # history there. Otherwise use the global fallback rather than mixing
        # incompatible competition baselines within one prediction.
        home_key, away_key = team_key(home), team_key(away)
        if (home_key in comp_stats and away_key in comp_stats
                and min(comp_stats[home_key]["played"], comp_stats[away_key]["played"]) >= MIN_TEAM_MATCHES):
            stats, avg_home, avg_away = comp_stats, comp_home, comp_away
            recent_form = build_recent_form(results, today, competition=competition)
        else:
            stats, avg_home, avg_away = global_stats, global_home, global_away
            recent_form = build_recent_form(results, today)

        if (home_key not in stats or away_key not in stats
                or min(stats[home_key]["played"], stats[away_key]["played"]) < MIN_TEAM_MATCHES):
            missing_teams = [
                team for team, key in ((home, home_key), (away, away_key))
                if key not in stats or stats[key]["played"] < MIN_TEAM_MATCHES
            ]
            predictions.append({
                "date": fixture_date.isoformat(),
                "competition": competition,
                "home_team": home,
                "away_team": away,
                "home_win": None, "draw": None, "away_win": None,
                "over_2_5": None, "under_2_5": None,
                "btts_yes": None, "btts_no": None,
                "home_xg": None, "away_xg": None,
                "most_likely_score": None,
                "status": "fixture_only",
                "statistics_source": "No verified team-level historical results",
                "forecast_reason": (
                    "Insufficient verified history (minimum "
                    f"{MIN_TEAM_MATCHES} matches per team) for: "
                    + ", ".join(missing_teams)
                ),
                "model": "Fixture listing; forecast withheld until both teams have sufficient verified history",
            })
            skipped += 1
            continue

        if stats is global_stats:
            global_fallbacks += 1
        elo_ratings = elo_snapshots.get(fixture_date, {})
        home_recent_stats = build_recent_match_stats(
            results, fixture_date, home,
            competition=competition if stats is comp_stats and comp_stats else None,
        )
        away_recent_stats = build_recent_match_stats(
            results, fixture_date, away,
            competition=competition if stats is comp_stats and comp_stats else None,
        )
        prediction = make_prediction(
            match, stats, avg_home, avg_away,
            recent_form=recent_form,
            form_strength=float(selected_settings.get("recent_form_strength", 0.1)),
            home_advantage_strength=float(selected_settings.get("home_advantage_strength", 0.0)),
            elo_ratings=elo_ratings,
            elo_strength=elo_strength,
        )
        prediction["home_recent_stats"] = home_recent_stats
        prediction["away_recent_stats"] = away_recent_stats
        prediction["home_verified_history_matches"] = int(stats[home_key]["played"])
        prediction["away_verified_history_matches"] = int(stats[away_key]["played"])
        prediction["history_quality"] = (
            "limited" if min(stats[home_key]["played"], stats[away_key]["played"]) < 3
            else "standard"
        )
        prediction["statistics_source"] = "Verified historical match results"
        prediction["statistics_as_of"] = fixture_date.isoformat()
        predictions.append(prediction)

    DATA.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "Competition-aware recency-weighted venue Poisson with Bayesian shrinkage and Elo",
        "training_matches": used_results,
        "fixtures_considered": len(fixtures),
        "fixtures_skipped": skipped,
        "global_fallback_predictions": global_fallbacks,
        "settings": {
            "half_life_days": HALF_LIFE_DAYS,
            "prior_matches": PRIOR_MATCHES,
            "minimum_team_matches": MIN_TEAM_MATCHES,
            "recent_form_matches": 5,
            "recent_form_strength": float(selected_settings.get("recent_form_strength", 0.1)),
            "home_advantage_strength": float(selected_settings.get("home_advantage_strength", 0.0)),
            "elo_strength": elo_strength,
            "elo_method": "Elo ratings start at 1500, K=20; only matches on earlier calendar dates are used.",
        },
        "predictions": predictions,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Generated {len(predictions)} predictions; skipped {skipped}; "
        f"trained on {used_results} results; global fallbacks {global_fallbacks}."
    )
    return payload


if __name__ == "__main__":
    predict()
