#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Family-level rescoring of the full-coverage FONSED v3 discovery CSVs
====================================================================

Why this exists
---------------
``run_all_configs.py`` stores the ground-truth columns computed by
``run_baseline_comparison.evaluate_against_ground_truth``, which aligns the
DISCOVERED feature indices against the ENTIRE candidate library and credits a
family only when its *exact spelling* appears among the library names.  Two
consequences make those columns under-report genuinely correct discoveries:

  * **Sign-suffix equivalence.**  On graphs with no negative edges
    (``f_negative == 0``) the operators ``L`` ≅ ``L_s`` and ``L_eps_0.100`` ≅
    ``L_eps_s_0.100`` are ALGEBRAICALLY IDENTICAL (the sign matrix is all +1),
    but the vector evaluator treats the unsigned spelling as a wrong term and
    dilutes the Jaccard SC (e.g. hk ``+1.0000*L_eps_0.100``  →  SC = 0.0).
  * **Library-composition decoys.**  degroot's censor family is spelled both
    ``L_s * 1-|2x-1|`` and ``L * 1-|2x-1|``, and whether the NN library also
    happens to contain a standalone ``1-|2x-1|`` feature changes ``n_true``
    from 1 to 2 — so identical discoveries score either 1.0 or 0.5 depending
    on the per-config library, not on discovery quality.

This script re-scores each row from the STORED EQUATION STRING at the level of
operator families, independent of the candidate library:

  * parse ``+1.0000*L_eps_0.100 +0.0500*L_bc_0.100 ...`` into (name, coeff);
  * fold spellings into families (censor factor anywhere; ``x - x0`` compound;
    whitespace-insensitive);
  * when ``f_negative == 0`` AND the pair is provably equivalent (does not
    change the dynamics), allow ``L``↔``L_s``, ``L_eps``↔``L_eps_s`` and (for
    continuous_deffuant only) ``L_w_deff_pos``↔``L_w_deff``;
  * on ``f_negative > 0`` rows matching stays STRICT (a wrong unsigned term is
    genuinely wrong — its poor R2 then shows up honestly);
  * coefficients are SUMMED across all discovered terms folded to the same
    family before comparison to the true coefficient (0.5·L + 0.5·L_s ≡ 1.0·L_s
    then has coefficient error 0, not 0.5).

Per-row outputs (new columns, joined to the original CSV):
    sc_family, coeff_err_family, term_overlap_family, sign_agreement_family,
    success_rate_family, n_true_family, wsc_family

The new metrics are root-cause-anchored on the equation the method actually
claims, so they are comparable across configs whose NN libraries differ.

Usage:
    D:/anaconda/envs/Neural-Symbolic/python.exe rescore_fonsed_full.py \
        [results/nased_v3_full] [results/nased_v3_full/rescored_all.csv]
"""

import csv
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Equation parsing
# ─────────────────────────────────────────────────────────────────────────────

_COEFF_RE = re.compile(r'[+-]?\d+\.?\d*\*')


def parse_equation(eq: str):
    """Parse ``+0.5000*L +0.5000*L_s -0.3000*x - x0`` into [(name, coeff)].

    Deals with the composite ``x - x0`` (spaces inside the name) and products
    spelled ``L_s * 1-|2x-1|`` (spaces around ``*``) — the coefficient regex
    only fires on ``<sign><float>*`` so inner minus signs are never split.
    """
    if not isinstance(eq, str) or eq.strip() in ('', '0'):
        return []
    terms = []
    pos = 0
    for m in _COEFF_RE.finditer(eq):
        coeff = float(m.group(0)[:-1])
        start = m.end()
        # next coefficient boundary = next match start; the name is in between
        nxt = _COEFF_RE.search(eq, start)
        end = nxt.start() if nxt else len(eq)
        name = eq[start:end].strip(' +')
        name = re.sub(r'\s*\*\s*', '*', name).strip()
        if not name:
            continue
        terms.append((name, coeff))
        pos = end
    return terms


# ─────────────────────────────────────────────────────────────────────────────
# Family folding
# ─────────────────────────────────────────────────────────────────────────────

def fold_name(name: str, allow_pair: bool) -> str:
    """Map a discovered feature name to a CANONICAL (unsigned) family key.

    Both the signed and the unsigned spelling of an operator fold to the same
    canonical key, because the sign-suffix is pure notation on all-positive
    graphs AND the *signed* operator is the correct one on signed graphs.  The
    caller decides creditation (see below): an UNSIGNED discovery is only
    credited when ``allow_pair`` (the row is f_negative == 0), never on signed
    graphs where the unsigned operator genuinely is the wrong family.

    ``censor`` factor anywhere -> 'censor'  (degroot's true operator IS a
    product, spelled 'censor' or '1-|2x-1|').
    ``x - x0`` -> 'x - x0' (whitespace-normalized exact, so cross products like
    ``L * x - x0`` are NOT credited as the FJ compound).
    """
    n = name.strip()
    if 'censor' in n or '1-|2x-1|' in n:
        return 'censor'
    normalized = re.sub(r'\s*\*\s*', '*', re.sub(r'\s+', ' ', n)).strip()
    return re.sub(r'_s(?=_|$)', '', normalized)


_SIGNED_CAPABLE_MODELS = {'altafini', 'friedkin_johnsen', 'degroot_friedkin', 'hk'}
# models whose operator vocab has a signed/unsigned pair (L vs L_s,
# L_eps vs L_eps_s); for all other models the unsigned spelling is the
# only canonical spelling and needs no sign guard.


def term_creditable(name: str, allow_pair: bool, model: str) -> bool:
    """May this term map to its canonical family?

    The signed spelling (``_s``) is always the correct operator.  The UNSIGNED
    spelling is only acceptable where it is algebraically identical to the
    signed one — i.e. on all-positive graphs (allow_pair) — for models whose
    vocabulary actually has a signed pair.  Models without a signed spelling
    (bc_repulsion / continuous_deffuant / relative_agreement) always credit.
    censor / compound terms are sign-neutral and always credit.
    """
    if 'censor' in name or '1-|2x-1|' in name:
        return True
    if 'x - x0' in name:
        return True
    if allow_pair:
        return True
    if model not in _SIGNED_CAPABLE_MODELS:
        return True
    return '_s' in re.sub(r'\s', '', name)


def decompose_compound(terms):
    """Return [] or a (family, coeff) for the split spelling of FJ's compound.

    If the composite ``x - x0`` is absent but both ``x`` and ``x0`` appear,
    credit the operator once with the effective coefficient on ``x``
    (mirrors build_ground_truth_vector's split-credit path).
    """
    coeff_x = sum(c for n, c in terms if n.strip() == 'x')
    coeff_x0 = sum(c for n, c in terms if n.strip() == 'x0')
    if abs(coeff_x + coeff_x0) < 1e-10 and abs(coeff_x) > 1e-10:
        return ('x - x0', coeff_x)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Per-row rescoring
# ─────────────────────────────────────────────────────────────────────────────

_TRUE_EPS = {
    'alt': ('L_s', 1.0),
    'fj':  ('L_s', 0.7),
    'censor': ('censor', 1.0),
    'hk':  ('eps', 1.0),
    'deff': ('eps2', None),
    'ra':  ('eps', 0.5),
    'bc':  ('eps', 0.5),
}


def true_families(model: str, eps: float):
    """Return {family_key: true_coeff} for the model at its eps."""
    if model == 'alt' or model == 'altafini':
        return {'L': 1.0}
    if model == 'friedkin_johnsen':
        return {'L': 0.7, 'x - x0': -0.3}
    if model == 'degroot_friedkin':
        return {'censor': 1.0}
    if model == 'hk':
        return {f'L_eps_{eps:.3f}': 1.0}
    if model == 'continuous_deffuant':
        return {f'L_w_deff_{eps:.3f}': 0.5, f'L_w_deff_neg_{eps:.3f}': -1.0}
    if model == 'relative_agreement':
        return {f'L_w_ra_{eps:.3f}': 0.5}
    if model == 'bc_repulsion':
        return {f'L_repel_{eps:.3f}': 0.5}
    return {}


def rescore_row(eq: str, model: str, eps: float, f_negative: float):
    """Family-level SC / coeff-error / overlap / sign / recall for one row."""
    terms = parse_equation(eq)
    if not terms:
        return dict(sc=float('nan'), ce=float('nan'), to=float('nan'),
                    sa=float('nan'), sr=float('nan'), n_t=0, wsc=float('nan'),
                    smape=float('nan'))

    allow_pair = (f_negative == 0)
    disc = {}            # family_key -> summed coefficient
    for name, c in terms:
        if not term_creditable(name, allow_pair, model):
            continue     # unsigned operator on a signed graph: wrong family
        fam = fold_name(name, allow_pair)
        disc[fam] = disc.get(fam, 0.0) + c

    comp = None
    if model == 'friedkin_johnsen' and 'x - x0' not in disc:
        comp = decompose_compound(terms)
        if comp:
            disc[comp[0]] = disc.get(comp[0], 0.0) + comp[1]

    true = true_families(model, float(eps))

    matched = set(disc) & set(true)
    if len(matched) == 0:
        # every true family missed -> relative error 1.0 on each, not inf
        return dict(sc=0.0, ce=1.0, to=0.0, sa=0.0,
                    sr=0.0, n_t=len(true), wsc=0.0, smape=1.0)

    union = set(disc) | set(true)
    sc = len(matched) / len(union) if union else 0.0
    n_missing = len(true) - len(matched)
    # coefficient error: relative MAE over TRUE families (missing -> the
    # discovered coefficient is 0, i.e. error 1.0 relative to the true one)
    errs = []
    for fam, tc in true.items():
        dc = disc.get(fam, 0.0)
        if abs(tc) > 1e-10:
            errs.append(abs(dc - tc) / abs(tc))
    ce = float(np.mean(errs)) if errs else 0.0

    rec = len(matched) / len(true)
    prec = len(matched) / len(disc) if disc else 0.0
    to = 2 * prec * rec / (prec + rec) if prec + rec > 1e-10 else 0.0

    sa = float(np.mean([np.sign(disc[f]) == np.sign(true[f])
                        for f in matched])) if matched else 0.0

    # weighted structural consistency, same rule as the vector evaluator:
    # <2 common families => coefficient correlation undefined => 0.6sc+0.4sa
    wsc = 0.6 * sc + 0.4 * sa

    # coefficient sMAPE over matched families (same form as the vector
    # evaluator's smape, applied at family level)
    sm = []
    for f in matched:
        d, r = disc[f], true[f]
        if abs(d) + abs(r) > 1e-10:
            sm.append(abs(d - r) / (abs(d) + abs(r)))
    smape = float(np.mean(sm)) if sm else 0.0

    return dict(sc=sc, ce=ce, to=to, sa=sa, sr=rec, n_t=len(true),
                wsc=wsc, smape=smape)


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────

def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'results/nased_v3_full'
    out_path = sys.argv[2] if len(sys.argv) > 2 else 'results/nased_v3_full/rescored_all.csv'

    rows = []
    for f in sorted(glob.glob(os.path.join(data_dir, '*_nased_v3.csv'))):
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        model = df['model'].iloc[0]
        for _, r in df.iterrows():
            res = rescore_row(str(r['equation']), model,
                              float(r['epsilon']) if pd.notna(r['epsilon']) else -1.0,
                              float(r['f_negative']) if pd.notna(r['f_negative']) else 0.0)
            rows.append({
                'config_id': r['config_id'], 'model': model,
                'sc_family': res['sc'], 'coeff_err_family': res['ce'],
                'term_overlap_family': res['to'], 'sign_agreement_family': res['sa'],
                'success_rate_family': res['sr'], 'n_true_family': res['n_t'],
                'wsc_family': res['wsc'],
                'r2_full': r['r2_full'],
            })

    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    print(f'wrote {len(out)} rows -> {out_path}')

    # per-model aggregate comparison vs stored columns
    src = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(
        os.path.join(data_dir, '*_nased_v3.csv')))], ignore_index=True)
    src.columns = [c.strip() for c in src.columns]
    m = src.merge(out, on=['config_id', 'model'], how='left',
                  suffixes=('_src', '_new'))
    print(f'\n{"model":22s} {"n":>4s} {"SC_stored":>9s} {"SC_family":>9s} '
          f'{"coeff_stored":>12s} {"coeff_fam":>9s} {"R2":>9s}')
    for model, g in m.groupby('model'):
        ok = g[g['equation'].notna()]
        print(f'{model:22s} {len(ok):4d} '
              f'{ok["structural_consistency"].mean():9.3f} {ok["sc_family"].mean():9.3f} '
              f'{ok["coefficient_error"].median():12.4g} {ok["coeff_err_family"].median():9.4g} '
              f'{ok["r2_full_src"].mean():9.4f}')


if __name__ == '__main__':
    main()