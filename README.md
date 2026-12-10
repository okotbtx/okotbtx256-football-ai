# Okot Football AI

Daily football match probabilities using a competition-aware, recency-weighted, venue-specific Poisson model.

## What it does
- Downloads scheduled fixtures and completed scores from football-data.org API v4.
- Provider coverage is limited to competitions available under the account's football-data.org plan; it is not a complete worldwide fixture feed.
- Preserves competition names in results and fixtures.
- Uses competition-specific scoring baselines when both teams have enough history in that competition, with a global fallback for sparse samples.
- Allows forecasts with at least two verified prior matches per team; two-match samples are clearly labeled as limited history and strongly Bayesian-shrunk toward the scoring baseline.
- Estimates home/away attacking and defensive strength separately.
- Weights recent matches more heavily and shrinks small samples toward scoring averages.
- Publishes 1X2, over/under 2.5, BTTS, expected goals, and most likely score probabilities.
- Keeps historical training datasets separate from the live provider import.
- Displays data/predictions.json in the static website dashboard.
- Runs a chronological holdout evaluation and writes data/evaluation.json.

## Setup
1. Create an API token at https://www.football-data.org/client/register.
2. In GitHub repository **Settings → Secrets and variables → Actions**, add the token as a repository secret named exactly `Football_Data_Token`.
3. Run **Actions → Okot Football AI Daily Updates → Run workflow** once. It also runs daily at 03:17 UTC.
4. Enable GitHub Pages from the repository root (or publish the root directory using your preferred static host).

## Provider limitations
football-data.org provides fixtures, scores and selected match metadata for competitions included in the account plan. This importer does not receive Sportmonks detailed match statistics, injury/sidelined player reports, or the same worldwide competition coverage. Those fields will be unavailable unless a separate verified source is added.

## Run locally
```bash
export FOOTBALL_DATA_TOKEN="your-key"
python update_data.py --self-test
python update_data.py
python evaluate.py
python predict.py
```

The prediction and evaluation scripts use only the Python standard library. Evaluation is chronological and excludes same-day/future matches from each training sample. The evaluation report is a historical diagnostic, not a guarantee of future performance. Compare Brier scores and accuracy over time before relying on the probabilities.
