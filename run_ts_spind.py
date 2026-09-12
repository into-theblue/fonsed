#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TS-SPIND fair benchmark over the 253-config suite (audit item C)
================================================================
Runs the TS-SPIND wrapper (baseline ts_spind_baseline) on exactly the same
253 representative configurations, same data, same dx, same operator library,
same seed as the six SINDy-family baselines.  Outputs one row per config with
the discovered equation (so family-level rescoring can be applied by
rescore_baselines.py), plus r2/n_terms.

Workers:
    python run_ts_spind.py --workers 6                # full 253-config run
    python run_ts_spind.py --smoke                    # 2 configs/model
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
DATA_DIR = os.environ.get('OPD_DATA_DIR', 'D:/Opinion Polarization/timeseries')
SEED = 42


def run_one(payload):
    model, cid = payload
    from run_fonsed import load_adjacency_matrices
    from baselines.ts_spind_baseline import TSSpindBaseline
    adj_map = load_adjacency_matrices(model, DATA_DIR)
    df_all = pd.read_csv(os.path.join(DATA_DIR, f'{model}_timeseries.csv'))
    df_c = df_all[df_all['config_id'] == cid]
    if len(df_c) == 0:
        return dict(model=model, config_id=cid, method='TS-SPIND',
                    equation='', r2=float('nan'), n_terms=0,
                    epsilon=float('nan'), f_negative=float('nan'),
                    topology='', runtime_s=0.0)
    eps = float(df_c['epsilon'].iloc[0])
    fneg = float(df_c['f_negative'].iloc[0])
    topo = str(df_c['topology'].iloc[0])
    a = adj_map[cid]
    bl = TSSpindBaseline(max_epoch=60, beta=0.05, random_state=SEED)
    t0 = time.time()
    try:
        res = bl.discover(df_c, a[0], model, sign_matrix=a[1],
                          real_epsilon=eps if eps > 0 else None)
    except Exception as e:
        res = None
        print(f'  [{model} cfg{cid}] ERROR {type(e).__name__}: {e}', flush=True)
    dt = time.time() - t0
    if res is None:
        return dict(model=model, config_id=cid, method='TS-SPIND',
                    equation='', r2=float('nan'), n_terms=0,
                    epsilon=eps, f_negative=fneg, topology=topo,
                    runtime_s=dt)
    return dict(model=model, config_id=cid, method='TS-SPIND',
                equation=res['equation'], r2=res['r2'], n_terms=res['n_terms'],
                epsilon=eps, f_negative=fneg, topology=topo, runtime_s=dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    rep = pd.read_csv(os.path.join(BASE, 'results/representative_configs.csv'))
    payloads = []
    for model, g in rep.groupby('model'):
        ids = sorted(g['config_id'].unique())
        if args.smoke:
            ids = ids[:2]
        payloads += [(model, int(c)) for c in ids]
    print(f'will run {len(payloads)} configs across '
          f'{rep.model.nunique()} models', flush=True)

    rows = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(run_one, payloads)):
            rows.append(res)
            done = sum(1 for r in rows if r['r2'] is not np.nan)
            if (i + 1) % 10 == 0 or (i + 1) == len(payloads):
                el = time.time() - started
                print(f'  {i+1}/{len(payloads)} done '
                      f'({el/60:.1f} min, {el/(i+1):.1f} s/cfg)', flush=True)

    out = pd.DataFrame(rows)
    p = os.path.join(BASE, 'results/baseline_ts_spind_v1.csv')
    out.to_csv(p, index=False)
    print(f'\nwrote {len(out)} rows -> {p}', flush=True)
    print(out.groupby('model')['r2'].mean().round(3).to_string())


if __name__ == '__main__':
    main()