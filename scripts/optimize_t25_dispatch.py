"""Refine a complete switch schedule under correlated historical demand errors."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def calibrate(history, output):
    # Retain joint errors only where every feeder at the station was observed.
    frame = pd.read_parquet(history)
    frame = frame[frame.date < pd.Timestamp('2026-05-01')].copy()
    frame['factor'] = frame.clean_load / frame.prediction.clip(lower=.1)
    rng = np.random.default_rng(25)
    factors = {}
    for station, group in frame.groupby('grid_station'):
        panel = group.pivot(index=['date', 'hour'], columns='feeder_id', values='factor').dropna()
        hours = panel.index.get_level_values('hour').to_numpy()
        station_hours = []
        for hour in range(24):
            nearby = np.minimum((hours-hour) % 24, (hour-hours) % 24) <= 2
            pool = panel.to_numpy()[nearby]
            if len(pool) < 32:
                pool = panel.to_numpy()
            sample = pool[rng.choice(len(pool), 48, replace=len(pool)<48)]
            # Include the original nominal and reserve assumptions as anchors.
            station_hours.append(np.vstack([sample, np.ones((8, sample.shape[1])),
                                            np.full((8, sample.shape[1]), 1.03)]))
        factors[station] = np.asarray(station_hours)
        factors[station+'_feeders'] = np.asarray(panel.columns, dtype=str)
    np.savez_compressed(output, **factors)


def refine(demand, supply, weights, critical, initial, factors):
    eligible = np.flatnonzero(~critical.astype(bool))
    switches = np.zeros((2**len(eligible), len(weights)), dtype=np.int8)
    switches[:, eligible] = (np.arange(len(switches))[:, None] >> np.arange(len(eligible))) & 1
    draw = factors * demand.T[:, None, :]
    weighted = draw * weights
    total = weighted.sum(axis=2)
    plan = initial.T.copy()
    for sweep in range(6):
        changes = 0
        for hour in (range(24) if sweep % 2 == 0 else reversed(range(24))):
            counts = plan.sum(axis=0) - plan[hour]
            score = 15. * (switches * (counts >= 6)).sum(axis=1)
            anchor_cost = np.repeat(score[:, None], 2, axis=1)
            streak = np.zeros(len(weights), dtype=np.int8)
            for t in range(max(0, hour-3), hour):
                streak = (streak+1)*plan[t]
            for t in range(hour, min(hour+4, 24)):
                off = switches if t == hour else plan[t][None, :]
                over = ((1-off)*(1+.12*np.minimum(streak,3))) @ draw[t].T > supply[t]+1e-9
                losses = np.where(over, total[t], off @ weighted[t].T)
                run_penalty = 15*(off*(streak>=2)).sum(axis=-1)
                score += losses.mean(axis=1) + run_penalty
                anchor_cost += losses[:, [-9, -1]] + run_penalty[:, None]
                streak = (streak+1)*off
            incumbent = int(plan[hour,eligible] @ (1 << np.arange(len(eligible))))
            score[(anchor_cost > anchor_cost[incumbent]+1e-8).any(axis=1)] = np.inf
            best = score.argmin()
            if score[best] < score[incumbent]-1e-8:
                plan[hour] = switches[best]
                changes += 1
        if not changes:
            break
    return plan.T


def optimize(data, baseline, forecasts, calibration, output):
    rows = pd.read_csv(data/'test/task_b_rows.csv')
    frame = rows.merge(pd.read_csv(forecasts), validate='one_to_one').merge(
        pd.read_csv(baseline), validate='one_to_one').merge(pd.read_csv(data/'feeders.csv'), validate='many_to_one')
    supply = pd.read_csv(data/'test/station_supply.csv').set_index(['date','grid_station','hour'])
    result = pd.Series(index=rows.row_id, dtype=float)
    with np.load(calibration) as errors:
        for (date,station), group in frame.groupby(['date','grid_station']):
            feeders = errors[station+'_feeders']
            meta = group.drop_duplicates('feeder_id').set_index('feeder_id').loc[feeders]
            def matrix(column):
                return group.pivot(index='feeder_id',columns='hour',values=column).loc[feeders,range(24)].to_numpy()
            schedule = refine(matrix('demand_mw'), supply.loc[(date,station)].sort_index().available_mw.to_numpy(),
                              meta.priority_weight.to_numpy(), meta.critical.to_numpy(), matrix('shed'), errors[station])
            result.loc[matrix('row_id').ravel()] = schedule.ravel()
    result.astype(int).rename('shed').to_csv(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history',type=Path, help='Optional out-of-fold history for recalibration')
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--forecasts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    if args.history:
        calibrate(args.history,args.calibration)
    optimize(args.data,args.baseline,args.forecasts,args.calibration,args.output)
