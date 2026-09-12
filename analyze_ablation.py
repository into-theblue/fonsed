#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Multi-Dimensional Ablation Analysis
===================================
Reads ablation_v2 CSVs and produces a multi-dimensional evaluation matrix so
that each FONSED component can be judged on the dimension it actually targets:

  - R²                  : fit quality (in-sample)
  - SMAPE               : prediction error, robust to near-zero dx/dt dominate
  - Forward-NRMSE       : forward-simulation stability (lower better)
  - n_terms             : parsimony / interpretability
  - Structural consis.  : whether the key operator of the true equation is
                          recovered (the core goal of equation discovery)
  - Generalization gap  : r2_full - r2_cv (lower better)
  - Efficiency (R2/term): accuracy per unit complexity

Usage:
    python analyze_ablation.py [--input results/ablation_v2/ablation_v2_all.csv]
"""

import argparse
import os
import re
import sys
import numpy as np
import pandas as pd

# Key operator that a correctly-discovered equation MUST contain, per model.
# Used to measure structural consistency (binary: recovered or not).
KEY_OPERATOR = {
    'altafini': r'L_s',
    'friedkin_johnsen': r'L_s',
    'degroot_friedkin': r'censor|1-(\|2x-1\||\|.*2.*x.*)',
    'hk': r'L_eps',  # bounded-confidence operator, discovered as L_eps_<eps>
    'continuous_deffuant': r'L_w_deff',
    'relative_agreement': r'L_w_ra',
    'bc_repulsion': r'L_repel|\|L\|',
}

# Component map: full stage vs each single-ablation-off stage.
COMPONENTS = [
    ('L1-normalization', 'A2_no_l1_norm'),
    ('Stability selection', 'A3_no_stability'),
    ('NN feature library', 'A4_no_nn'),
    ('Forward simulation', 'A5_no_forward'),
]

STAGES = ['A1_baseline', 'A2_no_l1_norm', 'A3_no_stability',
          'A4_no_nn', 'A5_no_forward', 'A6_full', 'A7_skip_const',
          'A8_no_decompose']
STAGE_LABEL = {
    'A1_baseline': 'Baseline (all off)',
    'A2_no_l1_norm': 'w/o L1-norm',
    'A3_no_stability': 'w/o stability',
    'A4_no_nn': 'w/o NN features',
    'A5_no_forward': 'w/o forward sim',
    'A6_full': 'Full FONSED (A6)',
    'A7_skip_const': 'A7 skip-const L1',
    'A8_no_decompose': 'A8 w/o decompose',
}


def structural_match(equation: str, model: str) -> float:
    """Return 1.0 if the equation recovers the model's key operator, else 0.0."""
    if model not in KEY_OPERATOR:
        return float('nan')
    return 1.0 if re.search(KEY_OPERATOR[model], equation) else 0.0


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['smape'] = pd.to_numeric(df.get('smape'), errors='coerce')
    df['struct'] = [structural_match(e, m) for e, m in zip(df['equation'], df['model'])]
    df['fwd_ok'] = ~np.isinf(df.get('forward_nrmse', np.inf))
    df['gen_gap'] = df['r2_full'] - df['r2_cv']
    df['eff'] = df['r2_full'] / df['n_terms'].clip(lower=1)
    return df


def stage_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for st in STAGES:
        s = df[df.stage == st]
        fwd = s.loc[s.fwd_ok, 'forward_nrmse']
        rows[st] = {
            'R2': s.r2_full.mean(),
            'SMAPE': s.smape.mean() if s.smape.notna().any() else np.nan,
            'Fwd-NRMSE': fwd.mean() if len(fwd) else np.nan,
            'n_terms': s.n_terms.mean(),
            'Struct%': s.struct.mean() * 100,
            'Gen-gap': s.gen_gap.mean(),
            'R2/term': s.eff.mean(),
        }
    return pd.DataFrame(rows).T.round(4)


def component_contributions(df: pd.DataFrame) -> pd.DataFrame:
    """A6 vs each ablation-off stage, per metric. Positive delta = removing
    the component HURTS that metric (i.e. the component helps). For metrics
    where lower is better (SMAPE, Fwd-NRMSE, Gen-gap, n_terms) the sign is
    flipped so positive always means "component helps"."""
    lower_better = {'SMAPE', 'Fwd-NRMSE', 'Gen-gap', 'n_terms'}
    # display label -> actual column name
    metric_col = {
        'R2': 'r2_full',
        'SMAPE': 'smape',
        'Fwd-NRMSE': 'forward_nrmse',
        'n_terms': 'n_terms',
        'Struct%': 'struct',
        'Gen-gap': 'gen_gap',
    }
    a6 = df[df.stage == 'A6_full'].set_index(['config_id', 'model'])
    out = {}
    for name, off_stage in COMPONENTS:
        off = df[df.stage == off_stage].set_index(['config_id', 'model'])
        common = a6.index.intersection(off.index)
        row = {}
        for metric in metric_col:
            col = metric_col[metric]
            d = (a6.loc[common, col] - off.loc[common, col]).mean()
            if metric in lower_better and metric != 'Struct%':
                d = -d  # flip: positive now means component helps
            if np.isfinite(d):
                row[metric] = d
        out[name] = row
    return pd.DataFrame(out).T.round(4)


def per_model_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for m in sorted(df.model.unique()):
        a1 = df[(df.model == m) & (df.stage == 'A1_baseline')]
        a6 = df[(df.model == m) & (df.stage == 'A6_full')]
        fwd = a6.loc[a6.fwd_ok, 'forward_nrmse']
        rows[m] = {
            'A1 R2': a1.r2_full.mean(),
            'A6 R2': a6.r2_full.mean(),
            'delta R2': a6.r2_full.mean() - a1.r2_full.mean(),
            'A1 Struct%': a1.struct.mean() * 100,
            'A6 Struct%': a6.struct.mean() * 100,
            'delta Struct%': a6.struct.mean() * 100 - a1.struct.mean() * 100,
            'A6 n_terms': a6.n_terms.mean(),
            'A6 SMAPE': a6.smape.mean() if a6.smape.notna().any() else np.nan,
            'A6 Fwd-NRMSE': fwd.mean() if len(fwd) else np.nan,
        }
    return pd.DataFrame(rows).T.round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='results/ablation_v3_blockcv/ablation_v2_all.csv')
    args = ap.parse_args()

    df = load_data(args.input)
    print(f"Data: {len(df)} rows, {df.config_id.nunique()} configs, "
          f"{df.model.nunique()} models\n")

    print('=' * 72)
    print('1) Stage summary (all models)')
    print('=' * 72)
    print(stage_summary(df).to_string())

    print()
    print('=' * 72)
    print('2) Component contribution (delta A6 - off; positive = component helps)')
    print('=' * 72)
    print(component_contributions(df).to_string())
    print('  * SMAPE/Fwd-NRMSE/Gen-gap/n_terms: lower is better, so sign flipped')

    print()
    print('=' * 72)
    print('3) Per-model: A6 vs baseline')
    print('=' * 72)
    print(per_model_table(df).to_string())


if __name__ == '__main__':
    main()