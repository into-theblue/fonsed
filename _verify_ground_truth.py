# Verify ground-truth operator formulas against STORED synthetic timeseries.
# For each model, reconstruct dx_t from x_t via the operator library and compare
# to the stored dx_dt (all nodes, all t). R2 ~ 1 means the formula IS the
# stored data's true dynamics and can be used to generate real-network data.
import numpy as np
import pandas as pd
from patch_fonsed_forward import rebuild_setup
from run_curriculum_discovery import load_adjacency_matrices, interaction_mask

DATA = 'D:/Opinion Polarization/timeseries'
MODELS = {
    'altafini': dict(eps=-1.0),
    'degroot_friedkin': dict(eps=-1.0),
    'friedkin_johnsen': dict(eps=-1.0),
    'hk': dict(eps=0.1),
    'continuous_deffuant': dict(eps=0.3),
    'relative_agreement': dict(eps=0.3),
    'bc_repulsion': dict(eps=0.3),
}
# choose a stored config with matching epsilon
EPS_COLS = ['hk', 'continuous_deffuant', 'relative_agreement', 'bc_repulsion']


def formula_dx(model, L_s, x, x0, net_ops, adj, sign, eps, latest=True):
    """Return per-node dx according to the model's verified operator formula."""
    if model == 'altafini':
        return L_s
    if model == 'degroot_friedkin':
        return L_s * (1.0 - np.abs(2.0 * x - 1.0))
    if model == 'friedkin_johnsen':
        return 0.7 * L_s + 0.3 * (x0 - x)
    if model == 'hk':
        from run_fonsed import _hard_threshold_laplacian_signed
        return _hard_threshold_laplacian_signed(adj, x, eps, sign)
    if model == 'continuous_deffuant':
        from run_fonsed import _weighted_deffuant_laplacian, _decompose_weighted_laplacian
        def deff_weight(diff, abs_diff):
            return np.maximum(0, 1 - abs_diff / eps)
        L_w = _weighted_deffuant_laplacian(adj, x, eps)
        _, L_neg = _decompose_weighted_laplacian(adj, sign, x, eps, deff_weight)
        return 0.5 * L_w - 1.0 * L_neg
    if model == 'relative_agreement':
        from run_fonsed import _weighted_relative_agreement_laplacian
        return 0.5 * _weighted_relative_agreement_laplacian(adj, sign, x, eps)
    if model == 'bc_repulsion':
        from run_fonsed import _bc_repulsion_decomposition
        return 0.5 * _bc_repulsion_decomposition(adj, sign, x, eps, gamma=0.1)
    raise ValueError(model)


def r2(a, b):
    ssr = np.sum((a - b) ** 2)
    sst = np.sum((a - a.mean()) ** 2)
    return 1.0 - ssr / sst


def main():
    from run_fonsed import NetworkOperators, compute_operators_with_real_epsilon
    for model, cfg in MODELS.items():
        df = pd.read_csv(f'{DATA}/{model}_timeseries.csv')
        am = load_adjacency_matrices(model, DATA)
        # pick config with right eps, f_neg>0
        cand = None
        for cid in sorted(df.config_id.unique()):
            g = df[df.config_id == cid]
            r0 = g.iloc[0]
            ok_eps = abs(float(r0.epsilon) - cfg['eps']) < 1e-9 if cfg['eps'] > 0 else True
            if ok_eps and float(r0.f_negative) > 0:
                cand = int(cid)
                break
        if cand is None:
            cand = int(df.config_id.min())
        pp = am[cand]
        adj, sign = pp[0], pp[1]
        dfc = df[df.config_id == cand].copy()
        N = dfc.node_id.nunique()
        x_all = dfc.sort_values(['t', 'node_id'])['x'].values.reshape(-1, N)
        dx_all = dfc.sort_values(['t', 'node_id'])['dx_dt'].values.reshape(-1, N)
        x0 = x_all[0]
        net_ops = NetworkOperators(adj, sign)
        pred = np.empty_like(dx_all)
        for t in range(len(x_all)):
            net_ops.precache(x_all[t]) if hasattr(net_ops, 'precache') else None
            L_s = net_ops.signed_laplacian(x_all[t])
            pred[t] = formula_dx(model, L_s, x_all[t], x0, net_ops, adj, sign, cfg['eps'])
        r2_all = r2(pred.ravel(), dx_all.ravel())
        # active-only for comparison with FONSED's working regime
        mask = interaction_mask(dfc, model)
        mx = mask.reshape(-1, N)
        r2_active = r2(pred[mx], dx_all[mx]) if mx.any() else float('nan')
        print(f'{model:22s} cfg={cand} eps={cfg["eps"]:5.1f} | R2(all)={r2_all:.6f} '
              f'R2(active)={r2_active:.6f}  n_t={len(x_all)}')


if __name__ == '__main__':
    main()