# Data issue: `Outs` stuck at 2 in the top of the 1st
#
# In TruMedia2026.feather (SEC + ACC conference games), 246 of 553 games
# have `Outs` recorded as 2 for every pitch of the top of the 1st, starting
# from the first pitch. Every other inning looks normal.
#
# - What it affects: anything that uses outs, including `outs_before` in the
#   PA table, the runner model and the run expectancy table built on it.
# - Possible fix: rebuild outs from the running total of `OutsOnPlay` within
#   each half-inning. On unaffected half-innings this matches `Outs` on
#   99.9% of pitches.
# - Status: not fixed in the PA table yet.
#
# Run from the repo root:
#
#     .venv/bin/python examples/check_stuck_outs.py

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from source.dataloaders import load_trumedia, HALF_INNING_KEY
from source.outcomes import LEAGUE_CONFERENCES as conf

df = load_trumedia('TruMedia2026.feather')
df = df[df['HomeConference'].isin(conf) & df['AwayConference'].isin(conf)].copy()

# Half-innings whose first pitch doesn't have 0 outs.
first = df.groupby(HALF_INNING_KEY).head(1)
bad = first[first['Outs'] != 0]
print(f"{len(bad):,} of {len(first):,} half-innings don't start with 0 outs "
      f"({bad['TruMediaGameID'].nunique():,} of {df['TruMediaGameID'].nunique():,} games)")
if len(bad):
    print(bad.groupby(['Inning', 'Top.Bottom', 'Outs']).size().rename('half_innings').to_string())

# How well the possible fix (running total of OutsOnPlay) matches on the good half-innings.
outs_on_play = df['OutsOnPlay'].fillna(0)
rebuilt = df.assign(o=outs_on_play).groupby(HALF_INNING_KEY)['o'].cumsum() - outs_on_play
good = df.groupby(HALF_INNING_KEY)['Outs'].transform('first') == 0
match = (rebuilt[good] == df.loc[good, 'Outs']).mean()
print(f"\nRebuilt outs match 'Outs' on {match:.2%} of pitches in the good half-innings")
