"""Reference-19 coefficient sMAPE from saved equations, without refitting.

Coefficients are compared in a deterministic algebraically expanded basis.
This is a coefficient metric, not the previously reported increment sMAPE.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'results/baseline_metrics_20261024_v2'
OUTPUT = ROOT / 'results/coefficient_metrics_20261025'
# Fixed before calculation: the existing structural scorer's absolute cutoff.
ZERO_TOLERANCE = 1e-10
SENSITIVITY_TOLERANCES = (0.0, 1e-12, 1e-10, 1e-8, 1e-6)
Polynomial = dict[tuple[str, ...], float]


def add(*polynomials: Polynomial) -> Polynomial:
    out = defaultdict(float)
    for polynomial in polynomials:
        for term, value in polynomial.items():
            out[term] += float(value)
    return dict(out)


def scale(polynomial: Polynomial, value: float) -> Polynomial:
    return {term: value * coefficient for term, coefficient in polynomial.items()}


def multiply(left: Polynomial, right: Polynomial) -> Polynomial:
    out = defaultdict(float)
    for a, ca in left.items():
        for b, cb in right.items():
            out[tuple(sorted(a + b))] += ca * cb
    return dict(out)


def atom(name: str) -> Polynomial:
    return {(name,): 1.0}


def weighted_atoms(width: str, negative_edges: bool) -> tuple[Polynomial, Polynomial]:
    width = format(Decimal(width).normalize(), 'f')
    return atom('triangle_pos@' + width), atom('triangle_neg@' + width) if negative_edges else {}


def expand_term(name: str, negative_edges: bool, median: float | None = None) -> Polynomial:
    """Exact symbolic transformations; never infer an identity from a trajectory."""
    name = name.replace(' ', '')
    if '*' in name:
        product: Polynomial = {(): 1.0}
        for factor in name.split('*'):
            product = multiply(product, expand_term(factor, negative_edges, median))
        return product
    if name == '1':
        return {(): 1.0}
    if name in ('censor', '1-|2x-1|'):
        return {(): 1.0, ('abs_centered_x',): -2.0}
    if name == '|x-0.5|':
        return atom('abs_centered_x')
    if name == 'x-x0':
        return {('x',): 1.0, ('x0',): -1.0}
    if name in ('I(x<=med)', 'I(x>med)'):
        if median is None:
            raise ValueError('Indicator requires the saved training median')
        gate = atom('gate_le@' + repr(float(median)))
        return gate if name == 'I(x<=med)' else add({(): 1.0}, scale(gate, -1.0))
    power = re.fullmatch(r'(x|L|L_s)\^([234])', name)
    if power:
        product = {(): 1.0}
        for _ in range(int(power[2])):
            product = multiply(product, expand_term(power[1], negative_edges, median))
        return product
    weighted = re.fullmatch(r'L_w_(deff|ra)(?:_(pos|neg))?_([\d.]+)', name)
    if weighted:
        family, part, epsilon = weighted.groups()
        width = str(Decimal(epsilon) * (2 if family == 'ra' else 1))
        pos, neg = weighted_atoms(width, negative_edges)
        if part == 'pos':
            return pos
        if part == 'neg':
            return neg
        return add(pos, scale(neg, -1 if family == 'ra' else 1))
    if not negative_edges:
        if name == 'L_s':
            name = 'L'
        name = name.replace('L_eps_s_', 'L_eps_')
    if name in ('x', 'x0', 'L', 'L_s', 'tanh(L)', 'sig(L)', '|L|'):
        return atom(name)
    if re.fullmatch(r'L_(?:eps(?:_s)?|repel)_[\d.]+', name):
        return atom(name)
    raise ValueError('Unsupported retained term: ' + name)


def expand_equation(names, coefficients, active_indices, negative_edges, median=None) -> Polynomial:
    # Include every saved active coefficient before algebraic consolidation.
    return add(*(scale(expand_term(names[i], negative_edges, median), float(coefficients[i]))
                 for i in active_indices if float(coefficients[i]) != 0.0))


def generating_equation(model: str, epsilon: float, negative_edges: bool) -> Polynomial:
    suffix = f'{epsilon:.3f}'
    raw = {
        'altafini': {'L_s': 1.0},
        'degroot_friedkin': {'L_s*censor': 1.0},
        'friedkin_johnsen': {'L_s': 0.7, 'x': -0.3, 'x0': 0.3},
        'hk': {f'L_eps_s_{suffix}': 1.0},
        'continuous_deffuant': {f'L_w_deff_pos_{suffix}': 0.5, f'L_w_deff_neg_{suffix}': -0.5},
        'relative_agreement': {f'L_w_ra_{suffix}': 0.5},
        'bc_repulsion': {f'L_repel_{suffix}': 0.5},
    }[model]
    return add(*(scale(expand_term(term, negative_edges), value) for term, value in raw.items()))


def coefficient_smape(true: Polynomial, inferred: Polynomial, tolerance=ZERO_TOLERANCE):
    true = {k: v for k, v in true.items() if abs(v) > tolerance}
    inferred = {k: v for k, v in inferred.items() if abs(v) > tolerance}
    union = sorted(true.keys() | inferred.keys())
    if not union:
        return 0.0, []
    details = []
    for term in union:
        a, b = true.get(term, 0.0), inferred.get(term, 0.0)
        error = abs(a - b) / (abs(a) + abs(b))
        details.append({'term': '*'.join(term) or '1', 'true': a, 'inferred': b, 'error': error})
    result = float(np.mean([x['error'] for x in details]))
    assert 0 <= result <= 1
    return result, details


def evaluate_polynomial(poly: Polynomial, x, ops, adjacency, signs, x0):
    """Numerical evaluation for identity audits, independent of term-name parsing."""
    x = np.asarray(x, dtype=float)
    cache = {'x': x, 'x0': np.asarray(x0), 'L': ops['L'], 'L_s': ops.get('L_s', ops['L']),
             'abs_centered_x': abs(x - .5), 'tanh(L)': np.tanh(ops['L']),
             'sig(L)': 1 / (1 + np.exp(-20 * ops['L'])), '|L|': abs(ops['L'])}
    def value(name):
        if name in cache:
            return cache[name]
        if name.startswith('gate_le@'):
            return (x <= float(name.split('@')[1])).astype(float)
        if name.startswith('triangle_'):
            side, width = name.split('@')
            diff = x[None, :] - x[:, None]
            weight = np.maximum(0., 1 - abs(diff) / float(width))
            mask = signs > 0 if side == 'triangle_pos' else signs < 0
            cache[name] = (adjacency * mask * weight * diff).sum(axis=1)
            return cache[name]
        if name in ops:
            return ops[name]
        raise ValueError('Unsupported canonical atom: ' + name)
    result = np.zeros(len(x))
    for term, coefficient in poly.items():
        contribution = np.full(len(x), coefficient)
        for name in term:
            contribution *= value(name)
        result += contribution
    return result


def run(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    source_csv = SOURCE / 'table_v1/configuration_metrics_full_precision.csv'
    frame = pd.read_csv(source_csv)
    source_hash = hashlib.sha256(source_csv.read_bytes()).hexdigest()
    rows, detailed, sensitivity = [], [], []
    record_hash = hashlib.sha256()
    for row in frame.itertuples():
        path = SOURCE / 'records' / f'{row.model}_{row.config_id}_{row.method}.json'
        payload = path.read_bytes(); record_hash.update(path.name.encode()); record_hash.update(payload)
        record = json.loads(payload)
        assert np.isclose(row.sc, record['structure']['sc'], atol=1e-12, rtol=0)
        state = record['model_state']; signed = float(row.f_negative) > 0
        true = generating_equation(row.model, float(row.epsilon), signed)
        inferred = expand_equation(state['term_names'], state['coeffs'], state['active_indices'],
                                   signed, record.get('training_x_median'))
        score, detail = coefficient_smape(true, inferred)
        true_support = {k for k,v in true.items() if abs(v)>ZERO_TOLERANCE}
        inferred_support = {k for k,v in inferred.items() if abs(v)>ZERO_TOLERANCE}
        union = true_support | inferred_support
        canonical_sc = len(true_support & inferred_support)/len(union) if union else 1.0
        metadata = dict(model=row.model, config_id=int(row.config_id), topology=row.topology, method=row.method)
        rows.append(dict(**metadata, sc=canonical_sc, legacy_sc=row.sc, coefficient_smape=score, increment_r2=row.r2,
                         increment_smape=row.smape_active/100, coefficient_union_size=len(detail)))
        detailed.append(dict(**metadata, coefficient_smape=score, coefficients=detail))
        for tolerance in SENSITIVITY_TOLERANCES:
            value, _ = coefficient_smape(true, inferred, tolerance)
            sensitivity.append(dict(**metadata, zero_tolerance=tolerance, coefficient_smape=value))
    results = pd.DataFrame(rows)
    assert len(results) == len(frame) and not results.duplicated(['model','config_id','method']).any()
    columns = ['sc','legacy_sc','coefficient_smape','increment_r2','increment_smape']
    results.to_csv(output/'configuration_metrics.csv',index=False)
    results.groupby(['model','topology','method'])[columns].mean().to_csv(output/'table_model_topology.csv')
    results.groupby(['model','method'])[columns].mean().to_csv(output/'summary_by_model.csv')
    results.groupby('method')[columns].mean().to_csv(output/'summary_overall.csv')
    pd.DataFrame(sensitivity).to_csv(output/'zero_threshold_sensitivity.csv',index=False)
    (output/'coefficient_pairs.json').write_text(json.dumps(detailed,indent=2),encoding='utf-8')
    protocol = dict(source=str(source_csv),source_sha256=source_hash,record_digest=record_hash.hexdigest(),
                    definition='mean(|true-inferred|/(|true|+|inferred|)) over the nonzero-support union',
                    multiplier=1,range=[0,1],zero_tolerance=ZERO_TOLERANCE,
                    zero_tolerance_origin='Existing structural scorer cutoff; fixed before calculation.',
                    no_refitting=True,legacy_sc_preserved=True,sc_recomputed_in_coefficient_basis=True,increment_metrics_preserved=True,
                    basis='Algebraically expanded common basis: primitive x/x0; censor=1-2*abs(x-.5); weighted positive/negative sums by kernel width; complementary indicator folding; unsigned equivalence only on unsigned graphs.',
                    parameter_source='generate_timeseries_data.py MODEL_DEFAULTS and src/models/signed_models.py',
                    ground_truth_defaults={'Altafini':1,'DeGroot-Friedkin':1,'FJ':[.7,-.3,.3],'HK':1,'Deffuant':.5,'RA':.5,'bc_repulsion':{'mu':.5,'gamma_inside_operator':.1}},
                    records=len(results),source_unchanged=source_hash==hashlib.sha256(source_csv.read_bytes()).hexdigest())
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(results.groupby('method')[columns].mean().to_string(),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUTPUT)
    run(parser.parse_args().output)
