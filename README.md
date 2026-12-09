# Okot Football AI

Daily football match probabilities using a dependency-free, recency-weighted, venue-specific Poisson model.

## What it does
- Downloads finished matches and upcoming fixtures from football-data.org.
- Estimates home/away attacking and defensive strength separately.
- Weights recent matches more heavily (120-day half-life) and shrinks small samples toward league scoring averages.
- Publishes 1X2, over/under 2.5, BTTS, expected goals, and most likely score probabilities.
- Displays `data/predictions.json` in the static website dashboard.
- Runs a chronological holdout evaluation and writes `data/evaluation.json` (accuracy and Brier scores).

## Setup
1. Create a football-data.org API token.
2. Add it to GitHub repository **Settings → Secrets and variables → Actions** as `FOOTBALL_DATA_TOKEN`.
3. Run **Actions → Okot Football AI Daily Update → Run workflow** once. It also runs daily at 03:17 UTC.
4. Enable GitHub Pages from the repository root (or publish the root directory using your preferred static host).

## Run locally
```bash
export FOOTBALL_DATA_TOKEN="your-token"
python update_data.py
python predict.py
python evaluate.py
```

The prediction script uses only the Python standard library. The model is a statistical baseline, not a guarantee of match outcomes. Measure it on strictly future/held-out matches before relying on its probabilities.
