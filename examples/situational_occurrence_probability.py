# Goes through and looks for the frequency of certain in game situations to better understand when is best to challenge
# The idea is that it is not necessarily best to hold a challenge until a very high leverage situtation like bases loaded with no outs as that situtation is very unlikely
#
# Run from the repo root:
#
#     .venv/bin/python examples/situational_occurrence_probability.py
#
# A "situation" is a unique (base state, outs, count). For each one this finds
#
#     per_half_inning = times the situation appears / half-innings played
#
# i.e. how many times you should expect to see it in an average half-inning
# (one team's turn at bat). A value of 0.25 means about once every 4
# half-innings.
#
# With BY_INNING = True the same is done separately for each inning:
# appearances in inning i / half-innings played in inning i. The samples get
# much smaller this way, so the script warns about the least likely
# situation and the inning with the fewest half-innings.

import os
import sys

# Let `import source...` work when this file is run directly.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

from source.dataloaders import load_trumedia, HALF_INNING_KEY
from source.counts import COUNTS
from source.baserunning import bases_to_str
from source.outcomes import LEAGUE_CONFERENCES

# ---------------------------------------------------------------------------
# Settings: change these by hand
# ---------------------------------------------------------------------------
BY_INNING = False          # True: split the results by inning
CALLED_ONLY = False        # True: count only called balls / strikes (the challengeable pitches)
EXTRA_INNINGS_FROM = 10    # innings >= this are pooled into one '10+' group
MIN_OBS = 30               # warn about situations seen fewer times than this

conf = LEAGUE_CONFERENCES
CALLED_PITCHES = ('BallCalled', 'StrikeCalled')

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)

# ---------------------------------------------------------------------------
# 1. Load the pitches
# ---------------------------------------------------------------------------
df = load_trumedia(path='TruMedia2026.feather')

# Conference sorter
df = df[df['HomeConference'].isin(conf) & df['AwayConference'].isin(conf)].copy()

last = EXTRA_INNINGS_FROM
inning_label = f'{last}+'
df['inning'] = np.where(df['Inning'] >= last, inning_label,
                        df['Inning'].astype(int).astype(str))
INNINGS = [str(i) for i in range(1, last)] + [inning_label]

# Count the half-innings from every pitch, *before* dropping or filtering
# any, so a half-inning with no called pitches still counts.
half_innings = df.drop_duplicates(HALF_INNING_KEY)
n_half_innings = len(half_innings)
half_innings_by_inning = half_innings['inning'].value_counts().reindex(INNINGS, fill_value=0)

# Data fix: in many games (246 of 553 here) 'Outs' is stuck at 2 for the
# whole top of the 1st. For any half-inning whose first pitch doesn't have
# 0 outs, rebuild the outs from the running total of 'OutsOnPlay'. (On the
# good half-innings this rebuild matches 'Outs' on 99.9% of pitches.)
outs_on_play = df['OutsOnPlay'].fillna(0)
rebuilt_outs = df.assign(o=outs_on_play).groupby(HALF_INNING_KEY)['o'].cumsum() - outs_on_play
broken = df.groupby(HALF_INNING_KEY)['Outs'].transform('first') != 0
if broken.any():
    n_broken = df.loc[broken].drop_duplicates(HALF_INNING_KEY).shape[0]
    print(f"Rebuilding outs for {n_broken:,} half-innings that don't start with 0 outs")
df['outs'] = np.where(broken, rebuilt_outs, df['Outs']).astype(int)

df['count'] = df['Balls'].astype(int).astype(str) + '-' + df['Strikes'].astype(int).astype(str)

# Drop the few rows with an impossible count (e.g. 3 strikes) or outs.
valid = df['count'].isin(COUNTS) & df['outs'].between(0, 2)
if (~valid).any():
    print(f"Dropping {(~valid).sum():,} pitches with an impossible count or outs")
df = df[valid]

if CALLED_ONLY:
    df = df[df['PitchCall'].isin(CALLED_PITCHES)]

what = 'called pitches' if CALLED_ONLY else 'pitches'
print(f"{len(df):,} {what} in {n_half_innings:,} half-innings "
      f"({df['TruMediaGameID'].nunique():,} games)")

# ---------------------------------------------------------------------------
# 2. Count each situation
# ---------------------------------------------------------------------------
# Every possible situation, so ones that never happened show up with 0.
# 8 base states x 3 outs x 12 counts = 288.
SITUATION = ['bases', 'outs', 'count']
all_situations = pd.MultiIndex.from_product([range(8), range(3), COUNTS], names=SITUATION)


def label_bases(table):
    """Add a readable base-state column, e.g. 3 -> 'R1-R2'."""
    table.insert(1, 'runners', table['bases'].map(bases_to_str))
    return table


if not BY_INNING:
    seen = df.groupby(SITUATION).size().reindex(all_situations, fill_value=0)
    situations = seen.rename('times_seen').to_frame()
    situations['per_half_inning'] = situations['times_seen'] / n_half_innings
    situations = label_bases(situations.reset_index())

    print("\nExpected appearances per half-inning, by base state and outs (rows) and count (columns):")
    grid = situations.pivot_table(index=['outs', 'runners'], columns='count',
                                  values='per_half_inning', sort=False)[list(COUNTS)]
    print(grid.round(3).to_string())

    ranked = situations.sort_values('per_half_inning', ascending=False)
    print("\nMost common situations:")
    print(ranked.head(10).to_string(index=False))
    print("\nLeast common situations:")
    print(ranked.tail(10).to_string(index=False))

    total = situations['per_half_inning'].sum()
    print(f"\nTotal: {total:.2f} {what} per half-inning")

else:
    seen = (df.groupby(SITUATION + ['inning']).size()
              .unstack('inning')
              .reindex(index=all_situations, columns=INNINGS)
              .fillna(0).astype(int))
    per_half_inning = seen / half_innings_by_inning

    print("\nHalf-innings played in each inning:")
    print(half_innings_by_inning.to_frame('half_innings').T.to_string())

    # Wide table: one row per situation, one column per inning.
    situations = label_bases(per_half_inning.reset_index())
    print("\nExpected appearances per half-inning, by inning (most common situations overall first):")
    order = seen.sum(axis=1).sort_values(ascending=False).index
    print(label_bases(per_half_inning.loc[order].reset_index()).round(3).to_string(index=False))

    # -----------------------------------------------------------------------
    # 3. Warnings: the samples get thin when split by inning
    # -----------------------------------------------------------------------
    def describe(row):
        return f"{row['runners']}, {row['outs']} out, {row['count']}"

    # Least likely situation over all innings combined.
    overall = label_bases(seen.sum(axis=1).rename('times_seen').reset_index())
    rarest = overall.sort_values('times_seen').iloc[0]

    # Least likely situation within one inning (many tie at 0, so also
    # show the rarest one that was seen at least once).
    cells = pd.DataFrame({'times_seen': seen.stack(), 'per_half_inning': per_half_inning.stack()})
    cells = label_bases(cells.reset_index())
    n_zero = (cells['times_seen'] == 0).sum()
    n_thin = (cells['times_seen'] < MIN_OBS).sum()
    rarest_seen = cells[cells['times_seen'] > 0].sort_values('per_half_inning').iloc[0]

    thin_inning = half_innings_by_inning.idxmin()

    print("\nWARNING: splitting by inning leaves many situations with very little data.")
    print(f"  Least likely situation: {describe(rarest)}, seen {rarest['times_seen']} times "
          f"in all innings combined ({rarest['times_seen'] / n_half_innings:.4f} per half-inning)")
    print(f"  Least likely inning: {thin_inning}, with only "
          f"{half_innings_by_inning[thin_inning]:,} half-innings played "
          f"(vs {half_innings_by_inning.max():,} in the most-played inning)")
    print(f"  Rarest situation seen in a single inning: {describe(rarest_seen)} in inning "
          f"{rarest_seen['inning']}, seen {rarest_seen['times_seen']} time(s)")
    print(f"  {n_zero:,} of {len(cells):,} situation/inning cells were never seen and "
          f"{n_thin:,} were seen fewer than {MIN_OBS} times. Treat those rates as rough.")
