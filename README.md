# Okot Football AI

Daily football match probabilities using a competition-aware, recency-weighted, venue-specific Poisson model.

## What it does
- Downloads finished matches, upcoming fixtures and available match statistics from Sportmonks Football API v3.
- Preserves competition codes in results and fixtures.
- Uses competition-specific scoring baselines when both teams have enough history in that competition, with a global fallback for sparse samples.
- Estimates home/away attacking and defensive strength separately.
- Weights recent matches more heavily (120-day half-life) and shrinks small samples toward scoring averages.
- Publishes 1X2, over/under 2.5, BTTS, expected goals, and most likely score probabilities.
- Stores provider match statistics, lineups and reported missing players in `data/sportmonks_statistics.json` when supplied by the subscription.\n- Displays `data/predictions.json` in the static website dashboard.
- Runs a chronological holdout evaluation and writes `data/evaluation.json`.

## Setup
1. Create a football-data.org API token.
2. Add it to GitHub repository **Settings → Secrets and variables → Actions** as `FOOTBALL_DATA_TOKEN`.
3. Run **Actions → Okot Football AI Daily Updates → Run workflow** once. It also runs daily at 03:17 UTC.
4. Enable GitHub Pages from the repository root (or publish the root directory using your preferred static host).

## Run locally
```bash
export SPORTMONKS_API_TOKEN="your-key"
python update_data.py
python evaluate.py
python predict.py
```

The prediction and evaluation scripts use only the Python standard library. Evaluation is chronological and excludes same-day/future matches from each training sample. The evaluation report is a historical diagnostic, not a guarantee of future performance. Compare Brier scores and accuracy over time before relying on the probabilities.

## Automatic BetPawa Uganda odds

1. Create a free OddsRelay account at https://app.oddsrelay.io/ (the free feed includes BetPawa Uganda football prices).
2. Copy the server API key shown once after creation. Keep it private.
3. In this repository, open **Settings → Secrets and variables → Actions → New repository secret**.
4. Name the secret exactly `ODDSRELAY_KEY` and paste the API key as its value.
5. Open **Actions → Okot BetPawa Uganda Odds → Run workflow** to fetch the first odds snapshot. The workflow also refreshes automatically every three hours.
6. The dashboard reads `data/odds.json` and uses the BetPawa Uganda 1X2 prices in the value checker. If a match or price is not supplied by the feed, it says odds are unavailable and does not invent a price.

The API key stays in GitHub Actions and is not sent to the public website. The free OddsRelay allowance is 50,000 tokens for 14 days; request costs depend on coverage and filters. The fetch script checks the quoted request cost before downloading.
