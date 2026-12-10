# Okot Football AI — Autonomous Bot Engine

The existing project is retained. This branch adds a decision layer and a separate, mobile-friendly bot page.

## Data pipeline
- football-data.org: fixtures and completed scores, within the connected plan's competition coverage.
- PitchAPI: optional match statistics and lineup enrichment where its endpoints return data. Missing injuries/absentees are not guessed.
- The Odds API: timestamped bookmaker 1X2 odds, de-vigged market consensus, value signals and cross-book arbitrage candidates.
- Local verified historical datasets: model training and chronological evaluation.

## Prediction discipline
The existing Poisson/Bayesian-shrinkage/Elo model remains the source of probabilities. The bot layer does not ask an LLM to make up probabilities. It checks source data, history depth, market matching and expected value before surfacing a pick.

- 80% is a measured-performance target, never a guaranteed success rate.
- Qualified picks require at least 65% model probability and at least 8 verified prior matches per team.
- 1X2 odds are never presented as double-chance, totals or BTTS odds.
- Value comparisons require at least two bookmakers and are limited to the matching 1X2 outcome.
- The arbitrage scanner requires a positive cross-book dutching margin; apparent arbitrage still needs live manual verification of prices, limits, fees, currencies and settlement rules.
- If evidence is weak or data is missing, the bot abstains.

## Run
\`\`\`bash
python bot_engine.py --self-test
python bot_engine.py
\`\`\`

Output: \`data/bot_insights.json\`. User interface: \`bot.html\`.

## Secrets
Existing GitHub Actions secrets remain:
- \`Football_Data_Token\`
- \`PITCHAPI_API_KEY\`
- \`ODDS_API_KEY\`

No new secret is required for this deterministic bot engine. ChatGPT was used to develop and review the code; a ChatGPT/OpenAI API key is not silently assumed or embedded in the browser.
