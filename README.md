# Undervisited Radar

Ranks eligible Roblox games (visits < 25000) most likely to pass 100,000 visits within 30 days.

Method: a drift gate (median log-slope of daily visits over ineligible games; empty list when drift < -0.016), plus an ensemble of a logistic regression for breakout probability and a ridge regression for log 30-day gain, both fitted in pure Python stdlib on the 12 practice snapshots. Features cover visit levels, growth slopes, curvature, up-day share, spike ratio, favorites ratio, session length, and age. Scores are rank-normalized and averaged; pick count is 4 / 7 / 10 by drift band (quiet / normal / viral).

Run: `main.py` reads `*.in` files from `MAKEFUN_INPUT_DIR` (default `/input`) and writes `<id>.out` files with `{"ranked": [...]}` to `MAKEFUN_OUTPUT_DIR` (default `/output`).
