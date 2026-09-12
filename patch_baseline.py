#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build baseline_comparison_v4.csv — FONSED rows = final-pipeline + family-level
==============================================================================

Why
---
The stored ``results/baseline_comparison_v3.csv`` has two problems for the
paper:

1. **Metric semantics.** Its structure columns were computed by the index-based
   vector evaluator, which under-credits correct discoveries whose operator
   spelling is an equivalent alias (hk ``L_eps_0.100`` vs ``L_eps_s_0.100`` on
   all-positive graphs). ``rescore_fonsed_full.rescore_row`` re-scores from
   the stored equation at the operator-FAMILY level and fixes this.

2. **Not the final-pipeline instance on every config.** Comparing the FONSED
   rows to the definitive full-coverage run (``results/nased_v3_full``, the
   same ``run_fonsed_pipeline`` under ``FONSED_RANDOM_SEED=42``) shows 36/253
   rows disagree in r2 (e.g. friedkin_johnsen cfg210: 0.92 vs 1.00). The v3
   baseline's FONSED wrapper ran with slightly different hyperparameters on
   those configs. The paper's headline FONSED is the final pipeline, so the
   baseline table must show IT.

What the patch does
-------------------
* FONSED rows: fully replaced by the full-coverage row of the same
  (model, config_id) — equation, r2, r2_cv-equivalent none, n_terms,
  forward_nrmse — with the six structure columns re-scored at family level
  from that equation (sc, weighted_sc, coefficient_correlation=NaN per the
  single-family rule, term_overlap, coefficient_error, sign_agreement,
  success_rate, n_true_terms, plus the coefficient sMAPE), and
  passed / passed_relaxed recomputed (deterministic functions of
  sc/sa/r2, see run_baseline_comparison.py:650-653).
* The other six methods (SINDy/E-SINDy/TP-SINDy x net/poly) are untouched:
  their libraries never emit the aliased operators for which the vector metric
  diverges from the family metric, so index-level == family-level for them.
* Output goes to a NEW file ``baseline_comparison_v4.csv``; v3 is left intact.

Usage:
    D:/anaconda/envs/Neural-Symbolic/python.exe patch_baseline.py
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_fonsed_full import rescore_row

BASE = 'results'
V3 = os.path.join(BASE, 'baseline_comparison_v3.csv')
V4 = os.path.join(BASE, 'baseline_comparison_v4.csv')
FULL_GLOB = os.path.join(BASE, 'nased_v3_full', '*_nased_v3.csv')


def main():
    bl = pd.read_csv(V3)
    bl.columns = [c.strip() for c in bl.columns]

    full = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(FULL_GLOB))],
                     ignore_index=True)
    full.columns = [c.strip() for c in full.columns]
    full['key'] = full['model'] + '_' + full['config_id'].astype(str)

    bl['key'] = bl['model'] + '_' + bl['config_id'].astype(str)
    # stored v3 CSV predates the rename, so its method column still says
    # 'NASED'; written v4 rows are relabeled 'FONSED' below
    nas = bl['method'] == 'NASED'

    replaced = 0
    missing = 0
    for idx in bl.index[nas]:
        r = bl.loc[idx]
        row = full[full['key'] == r['key']]
        if len(row) == 0:
            missing += 1
            continue
        f = row.iloc[0]
        res = rescore_row(str(f['equation']), f['model'],
                          float(f['epsilon']), float(f['f_negative']))

        bl.loc[idx, 'n_terms'] = int(f['n_terms'])
        bl.loc[idx, 'structural_consistency'] = res['sc']
        bl.loc[idx, 'weighted_structural_consistency'] = res['wsc']
        bl.loc[idx, 'coefficient_correlation'] = float('nan')
        bl.loc[idx, 'term_overlap'] = res['to']
        bl.loc[idx, 'coefficient_error'] = res['ce']
        bl.loc[idx, 'sign_agreement'] = res['sa']
        bl.loc[idx, 'success_rate'] = res['sr']
        bl.loc[idx, 'n_true_terms'] = int(res['n_t'])
        bl.loc[idx, 'smape'] = res['smape']
        bl.loc[idx, 'r2'] = f['r2_full']
        bl.loc[idx, 'forward_nrmse'] = f['forward_nrmse']
        # passed/passed_relaxed are deterministic in (sc, sa, r2) — recompute
        bl.loc[idx, 'passed'] = bool(res['sc'] >= 0.5 and res['sa'] >= 0.5)
        bl.loc[idx, 'passed_relaxed'] = bool(res['sa'] > 0.7 or f['r2_full'] > 0.5)
        bl.loc[idx, 'method'] = 'FONSED'   # relabel to the current method name
        replaced += 1

    bl = bl.drop(columns='key')
    bl.to_csv(V4, index=False)
    print(f'wrote {len(bl)} rows -> {V4}  (FONSED patched: {replaced}, missing: {missing})')

    # ── before/after summary per method ─────────────────────────────────────
    old = pd.read_csv(V3)
    old.columns = [c.strip() for c in old.columns]
    print(f'\n{"method":14s} {"r2_old":>8s} {"r2_new":>8s} {"wsc_old":>8s} '
          f'{"wsc_new":>8s} {"sc_old":>7s} {"sc_new":>7s} {"pass_new":>8s}')
    for m, g in bl.groupby('method'):
        # in v3 (old) the method label was still 'NASED'
        og = old[old['method'] == (m if m != 'FONSED' else 'NASED')]
        r2o = og['r2'].mean(); r2n = g['r2'].mean()
        wsco = og['weighted_structural_consistency'].mean()
        wscn = g['weighted_structural_consistency'].mean()
        sco = og['structural_consistency'].mean()
        scn = g['structural_consistency'].mean()
        pn = g['passed'].mean()
        print(f'{m:14s} {r2o:8.4f} {r2n:8.4f} {wsco:8.4f} {wscn:8.4f} '
              f'{sco:7.3f} {scn:7.3f} {pn:8.1%}')

    # ── per-model FONSED before/after ────────────────────────────────────────
    print('\nFONSED 按模型(r2 / weighted_sc / sc):老 → 新')
    for model, g in bl[bl.method == 'FONSED'].groupby('model'):
        og = old[(old.method == 'NASED') & (old.model == model)]
        print(f'  {model:22s} r2 {og.r2.mean():.4f}→{g.r2.mean():.4f}  '
              f'wsc {og.weighted_structural_consistency.mean():.3f}→'
              f'{g.weighted_structural_consistency.mean():.3f}  '
              f'sc {og.structural_consistency.mean():.3f}→{g.structural_consistency.mean():.3f}')


if __name__ == '__main__':
    main()