# Undervisited Radar — Breakout Forecaster

Entry for the make.fun **Undervisited Radar: Rank the Next Roblox
Breakout** bounty: an offline program that reads a snapshot of Roblox
game records and ranks the games under 25,000 visits most likely to
pass 100,000 visits within the next 30 days.

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Agusstyo/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Agusstyo/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## How it works

- For every eligible game (under 25,000 total visits) the program
  estimates a breakout probability from its 14-day daily-visit
  trajectory: recency-weighted growth, 30-day projections under
  decaying and sustained growth, consistency (anti-spike) measures,
  and staying-power signals (favorites share, session length).
- A logistic model fitted on the public practice snapshots turns
  those features into calibrated probabilities.
- The week's regime is read from the established games' drift: in a
  week where nothing is breaking out the program abstains with an
  empty list; otherwise probabilities are rescaled to the estimated
  number of breakouts and the shortlist length is chosen to maximize
  expected score under the competition's rank-weighted formula.
- The program is deterministic, reads `/input/<id>.in`, and writes
  `/output/<id>.out` as `{"ranked": [...]}` with at most 10 ids.
