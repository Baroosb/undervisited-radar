# Undervisited Radar: Rank the Next Roblox Breakout

Reads one snapshot of game records and returns a ranked list of at
most 10 eligible games (total visits under 25,000) predicted to pass
100,000 visits within the 30 days after the snapshot.

## Approach

The kit's twelve practice snapshots ship with their outcomes, so
both models below are fitted on them (2,325 eligible games, 68
breakouts) and cross-validated leave-one-week-out.

1. **Read the week first.** The median daily-visits trend of the
   established games (25,000+ visits) is the platform drift. In the
   practice data a drift under −0.016 occurs only in weeks where
   nothing breaks out, so those weeks get an empty list — any pick
   there scores zero. Quieter weeks get fewer picks than viral
   ones, because every wrong pick dilutes the score.
2. **Two models per game.** A logistic regression on the breakout
   label and a ridge regression on the log of the 30-day gain,
   over features for level (recent daily visits), trend (log-linear
   slopes over 14 and 7 days, curvature), consistency (share of
   up-days, one-day spike ratio), staying power (favorites share,
   session length), youth (days since release, launch pattern) and
   distance to the 100,000 line, plus the week's drift and its
   interaction with the game's own trend.
3. **Ensemble.** Each model's scores are rank-normalised across
   the snapshot's eligible games and averaged; the top of the
   averaged ranking is the answer (4 picks in a quiet week, 7 in a
   normal week, 10 in a viral week).

## Validation

Leave-one-week-out cross-validation on the practice snapshots:
total score 6.12 / 12 against the official scoring formula,
including 3 / 3 on the no-breakout weeks (empty lists) and at
least 0.20 on 8 of the 9 breakout weeks.

Pure Python 3.13 standard library; a 340-game snapshot is scored
in milliseconds of the 2-second cap. Deterministic.
