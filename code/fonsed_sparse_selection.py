"""Opt-in final sparse selection for FONSED.

No model name, true equation, true coefficients, or test observations enter this
module. Candidate generation uses the native candidate bank and supplied network
operators. Coefficients are fitted on training data alone. A fixed, time-grouped
development-risk penalty compares support paths using training and validation.
"""
from __future__ import annotations
import numpy as np


def _time_losses(residual, times):
    _, inverse=np.unique(times,return_inverse=True)
    return np.bincount(inverse,weights=residual**2)/np.bincount(inverse)


def select_sparse(result, train, validation, reconstruct, seed=0, backward_deletion=True):
    """Return a new best model and audit; the original result is not mutated.

    Criterion: G*log(mean(per-time squared residual))+K*log(G), where G is
    the number of training+validation timestamps and K is the number of terms.
    This is a grouped penalized predictive-risk heuristic, not an assertion of
    an iid likelihood or an estimate of exact effective sample size.
    """
    x,y,ops,times=train['x'],train['y'],dict(train['ops']),train['times']
    vx,vy,vops,vtimes=validation['x'],validation['y'],dict(validation['ops']),validation['times']
    if len(y)<30 or len(vy)<20:raise ValueError('Insufficient train/validation observations for sparse selection')
    median=float(np.median(x))
    if train.get('x0') is not None:ops['x0']=train['x0']
    if validation.get('x0') is not None:vops['x0']=validation['x0']
    bank=result.get('candidate_bank',[])
    native=result['best']
    all_names=set()
    seeds=[]
    for candidate in [*bank,native]:
        support=tuple(sorted({candidate['term_names'][i].replace(' ','') for i in candidate['active_indices']}))
        seeds.append(support);all_names.update(support)
    # Reconsider already available direct operators even when their training R2
    # was slightly lower than a complex candidate. Do not read a generating model.
    operators={name.replace(' ','') for name in ops if name.startswith('L')}
    all_names.update(operators)
    if train.get('x0') is not None:
        all_names.add('x-x0')
        seeds.extend(tuple(sorted([name,'x-x0'])) for name in operators)
    for name in sorted(operators):
        if '_pos_' in name:
            neg=name.replace('_pos_','_neg_')
            if neg in operators:seeds.append(tuple(sorted([name,neg])))
    if 'L' in operators and 'L_s' in operators:seeds.append(('L','L_s'))
    # Constants are allowed if the native discovery proposed one; a null model
    # is always eligible and has no fitted parameters.
    names=[];columns=[];vcolumns=[];unsupported=[]
    for name in sorted(all_names):
        try:
            a=reconstruct(x,ops,[name],x_median=median)
            b=reconstruct(vx,vops,[name],x_median=median)
        except Exception:
            a=b=None
        if a is None or b is None:
            unsupported.append(name);continue
        a=np.asarray(a[:,0]);b=np.asarray(b[:,0])
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite candidate '+name)
        if np.linalg.norm(a)<=1e-12:continue
        names.append(name);columns.append(a);vcolumns.append(b)
    theta=np.column_stack(columns) if columns else np.empty((len(y),0))
    vtheta=np.column_stack(vcolumns) if vcolumns else np.empty((len(vy),0))
    index={name:i for i,name in enumerate(names)}
    if any(native['term_names'][i].replace(' ','') in unsupported for i in native['active_indices']):
        raise ValueError('Cannot reconstruct an original selected term: '+str(unsupported))
    cache={};g=len(np.unique(times))+len(np.unique(vtimes))
    floor=np.finfo(float).tiny

    def fit(support):
        support=tuple(sorted(set(support)))
        if support in cache:return cache[support]
        if support:
            matrix=theta[:,support];scale=np.linalg.norm(matrix,axis=0)
            scaled=matrix/scale
            coefs,_,rank,_=np.linalg.lstsq(scaled,y,rcond=1e-10)
            if rank<len(support):
                cache[support]=None;return None
            coefs=coefs/scale
            pred=matrix@coefs;vp=vtheta[:,support]@coefs
        else:coefs=np.zeros(0);pred=np.zeros(len(y));vp=np.zeros(len(vy))
        time_losses=np.r_[_time_losses(y-pred,times),_time_losses(vy-vp,vtimes)]
        risk=float(time_losses.mean())
        objective=float(g*np.log(max(risk,floor))+len(support)*np.log(max(g,2)))
        row=dict(indices=support,coefficients=coefs,objective=objective,risk=risk,
            train_mse=float(np.mean((y-pred)**2)),validation_mse=float(np.mean((vy-vp)**2)))
        cache[support]=row;return row

    fit(())
    for i in range(len(names)):fit((i,))
    for support in sorted(set(seeds)):
        current=tuple(index[name] for name in support if name in index)
        if len(current)!=len(support):continue
        fit(current)
        # Generate an entire deletion path rather than stopping at a small
        # in-sample improvement. Every support is refitted on training only.
        while current and backward_deletion:
            neighbors=[fit(tuple(j for j in current if j!=i)) for i in current]
            valid=[r for r in neighbors if r is not None]
            if not valid:break
            row=min(valid,key=lambda r:(r['objective'],len(r['indices']),r['indices']))
            current=row['indices']
    valid=[r for r in cache.values() if r is not None]
    chosen=min(valid,key=lambda r:(r['objective'],len(r['indices']),r['indices']))
    ids=list(chosen['indices']);coefs=np.zeros(len(names));coefs[ids]=chosen['coefficients']
    prediction=theta@coefs;sst=float(np.sum((y-y.mean())**2))
    r2=1-float(np.sum((y-prediction)**2))/sst if sst>0 else float('nan')
    # Block bootstrap is an estimation-stability diagnostic, not a hidden
    # support filter. No threshold is tuned using the coefficient ground truth.
    rng=np.random.default_rng(seed);unique=np.unique(times);draws=[]
    if ids:
        for _ in range(20):
            picked=rng.choice(unique,size=max(2,int(.7*len(unique))),replace=False)
            keep=np.isin(times,picked);matrix=theta[keep][:,ids]
            scales=np.linalg.norm(matrix,axis=0)
            if (scales<=1e-12).any():continue
            coef,_,rank,_=np.linalg.lstsq(matrix/scales,y[keep],rcond=1e-10)
            if rank==len(ids):draws.append(coef/scales)
    stability=[]
    if draws:
        draws=np.asarray(draws)
        for j,i in enumerate(ids):
            stability.append(dict(term=names[i],coefficient=float(coefs[i]),
                bootstrap_std=float(draws[:,j].std(ddof=1)),
                sign_consistency=float(np.mean(np.sign(draws[:,j])==np.sign(coefs[i])))))
    audit=dict(backward_deletion=backward_deletion,rule='G*log(mean(per-time train+validation squared residual))+K*log(G)',
        criterion_caveat='Grouped penalized risk heuristic; not an iid likelihood claim',
        n_training=len(y),n_validation=len(vy),time_groups=g,training_median=median,
        eligible_terms=names,unsupported_terms=unsupported,n_supports_evaluated=len(valid),
        original_terms=[native['term_names'][i] for i in native['active_indices']],
        selected_terms=[names[i] for i in ids],objective=chosen['objective'],
        train_mse=chosen['train_mse'],validation_mse=chosen['validation_mse'],
        coefficient_stability=stability,
        candidates=[dict(terms=[names[i] for i in r['indices']],objective=r['objective'],
            train_mse=r['train_mse'],validation_mse=r['validation_mse']) for r in sorted(valid,key=lambda r:r['objective'])])
    best=dict(native,coeffs=coefs,active_indices=ids,term_names=names,Theta=theta,
        r2_full=r2,r2_cv=float('nan'),bic=float('nan'),threshold=None,
        col_scale=np.sum(abs(theta),axis=0),forward_stability=float('nan'),
        forward_nrmse=float('nan'),forward_status='not_recomputed_after_sparse_selection',
        equation=' '.join(f'{coefs[i]:+.6g}*{names[i]}' for i in ids) or '0',
        sparse_selection=audit)
    return best,audit
