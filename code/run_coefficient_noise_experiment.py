"""Paired end-to-end coefficient recovery experiment; no outcome-driven selection.

Separate output, immutable protocol, resumable per-setting results. The four native
libraries/optimizers are NOT claimed to be identical. Formal runs require pilot QA.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import random
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import run_baseline_metrics as B
import coefficient_metrics as C
import coefficient_noise_basis as E

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/coefficient_noise_20261026_v2'
MANIFEST = ROOT / 'output/baseline_table2_plan_20261024/configuration_manifest.csv'
SEEDS = [91001, 91002, 91003, 91004, 91005]
LEVELS = ['40', 'clean', '60', '50', '30', '20']
CODE = [Path(__file__).name, 'coefficient_metrics.py', 'coefficient_noise_basis.py',
        'audit_coefficient_noise_experiment.py', *B.CODE]


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST).sort_values(['model', 'topology', 'config_id'])
    protocol = dict(version=2, manifest_hash=B.digest(MANIFEST),
        code_hashes={p:B.digest(ROOT/p) for p in CODE}, seeds=SEEDS, snr_levels=LEVELS,
        comparison='native end-to-end discovery engines; different candidate construction and internal optimizers',
        training='identical observed rows; uniform weights; first 60 percent of times',
        validation='next 20 percent; diagnostics only; native defaults frozen, no outer tuning or refit',
        test='last 20 percent; one increment omitted at each split boundary',
        noise='unclipped Gaussian state noise; RMS scale from training-state block only',
        boundary='both observed endpoints inside [3 sigma, 1-3 sigma]; clean uses 1e-9 margin',
        anchors='known clean initial FJ condition, identical for all methods',
        support='algebraic common basis; raw complete precision; union sMAPE without 2 or 100',
        tolerances=list(C.SENSITIVITY_TOLERANCES), primary_tolerance=C.ZERO_TOLERANCE,
        pilot='minimum config_id in every model/topology, SNR40, seed91001; all outcomes retained',
        clean_truth='post-fit coefficient scoring and clipping diagnostic only; never observation-row selection',
        extra_stress='limited observations and library redundancy deferred until the base protocol passes')
    p=out/'protocol.json'
    if p.exists() and json.loads(p.read_text(encoding='utf-8')) != protocol:
        raise RuntimeError('Frozen code/protocol changed: use a NEW output directory')
    B.atomic_json(p,protocol)
    for folder in ('cache','records','arrays','logs','code'):(out/folder).mkdir(exist_ok=True)
    for file in CODE:
        dest=out/'code'/file;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes((ROOT/file).read_bytes())
    manifest.to_csv(out/'manifest.csv',index=False)
    pilot=manifest.groupby(['model','topology'],sort=True).head(1)
    pilot.to_csv(out/'pilot_manifest.csv',index=False)
    return manifest,pilot


def prepare(out, manifest):
    """Read only required columns and save compact complete per-configuration arrays."""
    columns=['config_id','t','node_id','x','dx_dt','is_stubborn','k_total','k_pos','k_neg']
    for model,group in manifest.groupby('model'):
        ids=set(group.config_id.astype(int)); missing={i for i in ids if not (out/'cache'/f'{model}_{i}.npz').exists()}
        if not missing:continue
        source=B.DATA/f'{model}_timeseries.csv'
        buffers={};seen=set(); started=time.time()
        print('CACHE',model,'requested',len(missing),flush=True)
        def save(cid):
            df=pd.concat(buffers.pop(cid)).sort_values(['t','node_id'])
            n=int(df.node_id.nunique());t=int(df.t.nunique())
            if len(df)!=n*t or df.duplicated(['t','node_id']).any():raise ValueError('Incomplete grid')
            if not np.array_equal(np.sort(df.node_id.unique()),np.arange(n)):raise ValueError('Node order')
            states=df.x.to_numpy().reshape(t,n);dy=df.dx_dt.to_numpy().reshape(t,n)
            np.testing.assert_allclose(states[1:],states[:-1]+dy[:-1],atol=2e-12,rtol=1e-9)
            full=np.vstack([states,states[-1]+dy[-1]])
            stubborn=df.is_stubborn.astype(str).str.lower().isin(['true','1']).to_numpy().reshape(t,n)
            if not np.all(stubborn==stubborn[0]):raise ValueError('Changing frozen-node identities')
            dest=out/'cache'/f'{model}_{cid}.npz'
            np.savez_compressed(dest,states=full,stubborn=stubborn[0],
                degree=df.k_total.to_numpy().reshape(t,n)[0],
                k_pos=df.k_pos.to_numpy().reshape(t,n)[0],k_neg=df.k_neg.to_numpy().reshape(t,n)[0])
            seen.add(cid)
        previous=-1
        for chunk in pd.read_csv(source,usecols=columns,chunksize=150000):
            values=chunk.config_id.to_numpy()
            if values[0]<previous or (np.diff(values)<0).any():raise ValueError('Unsorted source')
            previous=int(values[-1])
            for cid,part in chunk[chunk.config_id.isin(missing)].groupby('config_id'):
                buffers.setdefault(int(cid),[]).append(part)
            for cid in list(buffers):
                if cid<previous:save(cid)
            if previous>max(missing):break
        for cid in list(buffers):save(cid)
        if seen!=missing:raise ValueError(f'Missing configurations: {missing-seen}')
        B.atomic_json(out/'cache'/f'{model}.source.json',dict(path=str(source),size=source.stat().st_size,
            mtime_ns=source.stat().st_mtime_ns,graph_sha256=B.digest(B.DATA/f'{model}_adjacencies.npz')))
        print('CACHED',model,round(time.time()-started,1),flush=True)


def make_observations(clean, frozen, degree, level, seed):
    t,n=clean.shape;t-=1
    b1=int(.6*t);b2=int(.8*t)
    if b1<5 or b2-b1<3 or t-b2<3:raise ValueError('Too few timesteps')
    # Training states alone determine the noise scale, never held-out states.
    power=float(np.mean(clean[:b1]**2))
    sigma=0. if level=='clean' else np.sqrt(power/10**(float(level)/10))
    z=np.random.default_rng(seed).normal(size=clean.shape)
    obs=clean+sigma*z;dy=np.diff(obs,axis=0)
    margin=max(1e-9,3*sigma)
    keep=(~frozen[None,:])&(degree[None,:]>0)&(obs[:-1]>margin)&(obs[:-1]<1-margin)&(obs[1:]>margin)&(obs[1:]<1-margin)
    split=np.full(t,'gap',dtype='<U5')
    split[:b1-1]='train';split[b1:b2-1]='val';split[b2:]='test'
    realized=None if sigma==0 else float(10*np.log10(power/np.mean((obs[:b1]-clean[:b1])**2)))
    return obs,dy,keep,split,dict(sigma=float(sigma),power_train=power,actual_training_snr=realized,b1=b1,b2=b2)


def prediction(best, x, ops, anchor, median):
    import run_fonsed as R
    ids=best['active_indices'];names=[best['term_names'][i] for i in ids]
    if not ids:return np.zeros(len(x))
    names=['1' if s=='constant' else s for s in names]
    theta=R._build_theta_from_names(x,dict(ops,x0=anchor),names,x_median=median)
    if theta is None:raise ValueError('Cannot reconstruct selected library: '+str(names))
    return theta@np.asarray(best['coeffs'])[ids]


def safe_metrics(y,p):
    if len(y)==0:return dict(n_eval=0,r2=None,rmse=None,sse=None,sst=None)
    return B.metrics(y,p)


def expand_saved(names, coefficients, indices, signed, median):
    """Preserve the non-FJ baseline's actual x-0.5 fallback, not a false x0."""
    return E.expand_equation(names,coefficients,indices,signed,median)


def execute(payload):
    out_s,config,level,seed=payload;out=Path(out_s)
    model=config['model'];cid=int(config['config_id']);tag=f'{model}_{cid}_snr{level}_seed{seed}'
    if all((out/'records'/f'{tag}_{m}.json').exists() for m in B.METHODS):return tag
    import torch
    torch.set_num_threads(1)
    import run_fonsed as R
    from baselines.sindy import SINDyBaseline
    from baselines.esindy import ESINDyBaseline
    from baselines.tpsindy_baseline import TPSindyBaseline
    B.setup_libraries()
    source=out/'cache'/f'{model}_{cid}.npz'
    with np.load(source) as f:
        clean=f['states'];frozen=f['stubborn'];degree=f['degree'];kp=f['k_pos'];kn=f['k_neg']
    # Independent setting seeds, same realization across methods/SNR at a setting.
    noise_seed=int.from_bytes(hashlib.sha256(f'{model}:{cid}:{seed}'.encode()).digest()[:4],'little')
    obs,dy,keep,split,noise_info=make_observations(clean,frozen,degree,level,noise_seed)
    t,n=dy.shape;anchor=clean[0];anchor_all=np.tile(anchor,t)
    with np.load(B.DATA/f'{model}_adjacencies.npz',allow_pickle=True) as f:adj,sign=f[str(cid)]
    eps=float(config['epsilon']);epsilon=eps if eps>0 else None
    net=R.NetworkOperators(adj,sign)
    all_ops=[R.compute_operators_with_real_epsilon(net,x,epsilon,adj,sign) for x in obs[:-1]]
    ops={k:np.concatenate([v[k] for v in all_ops]) for k in all_ops[0]}
    x=obs[:-1].ravel();y=dy.ravel();mask=keep.ravel()
    masks={s:mask&np.repeat(split==s,n) for s in ['train','val','test']}
    train=masks['train'];tx=x[train];ty=y[train];tops={k:v[train] for k,v in ops.items()}
    median=float(np.median(tx)) if len(tx) else None
    paired_hash=array_hash(obs,keep,split)
    np.savez_compressed(out/'arrays'/f'{tag}_observations.npz',observed_states=obs,increments=dy,
        keep=keep,split=split,anchor=anchor,noise_seed=noise_seed)
    matrix,names=SINDyBaseline(library_type='network')._build_network_library(x,ops,epsilon,anchor_all if model=='friedkin_johnsen' else None)
    for method in B.METHODS:
        dest=out/'records'/f'{tag}_{method}.json'
        if dest.exists():continue
        start=time.time();rec=dict(**config,method=method,snr=level,seed=seed,noise_seed=noise_seed,
            observation_hash=paired_hash,input_hash=B.digest(source),noise=noise_info,
            n_train=int(train.sum()),n_validation=int(masks['val'].sum()),n_test=int(masks['test'].sum()),
            n_candidate_rows=int((~frozen&(degree>0)).sum()*t),n_retained=int(mask.sum()),status='running')
        try:
            if len(ty)<30:raise ValueError('Fewer than 30 observed eligible training rows')
            os.environ['FONSED_RANDOM_SEED']=str(seed)
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            with (out/'logs'/f'{tag}_{method}.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                if method in ('SINDy_net','E-SINDy_net'):
                    engine=ESINDyBaseline(library_type='network',random_state=seed) if method=='E-SINDy_net' else SINDyBaseline(library_type='network')
                    best=engine.discover(tx,ty,tops,adj,sign,epsilon,None,
                        x0=anchor_all[train] if model=='friedkin_johnsen' else None)
                    if best['term_names']!=names:raise ValueError('Library column mismatch')
                    pred=matrix@best['coeffs']
                elif method=='TP-SINDy_net':
                    nt=int((split=='train').sum())
                    df=pd.DataFrame(dict(t=np.repeat(np.arange(nt),n),node_id=np.tile(np.arange(n),nt),
                        x=x[:nt*n],dx_dt=y[:nt*n],_benchmark_keep=mask[:nt*n]))
                    nm=matrix[:nt*n].reshape(nt,n,-1).transpose(1,0,2).reshape(nt*n,-1)
                    engine=TPSindyBaseline(library_type='network',sample_times=20,batchsize=min(10,n),random_state=seed)
                    engine.build_network_library=lambda *a,**kw:(pd.DataFrame(nm,columns=names),names)
                    best=engine.discover(df,adj,model,sign_matrix=sign,real_epsilon=epsilon,x0=anchor)
                    pred=np.column_stack([matrix,np.ones(len(x))])@best['coeffs']
                else:
                    engine=R.FONSED()
                    engine.stability_selector.rng=np.random.RandomState(seed)
                    engine._forward_anchor=(anchor if model=='friedkin_johnsen' else obs[0]).copy()
                    engine._forward_frozen_mask=frozen.copy()
                    engine._threshold_space='raw'
                    best=engine.discover(tx,ty,tops,model_name=model,verbose=True,
                        adj_matrix=adj,sign_matrix=sign,real_epsilon=epsilon,
                        x_all_timesteps=list(obs[:min(noise_info['b1'],25)]),
                        k_pos=np.tile(kp,t)[train],k_neg=np.tile(kn,t)[train],
                        x0=anchor_all[train] if model=='friedkin_johnsen' else None,
                        cv_seed=seed)['best']
                    pred=prediction(best,x,ops,anchor_all,median)
                    np.testing.assert_allclose(pred[train],best['Theta'][:,best['active_indices']]@np.asarray(best['coeffs'])[best['active_indices']],rtol=1e-6,atol=1e-8)
                if not np.isfinite(pred).all():raise ValueError('Nonfinite predictions')
                coeff=np.asarray(best['coeffs']);ids=best['active_indices']
                term_names=['1' if s=='constant' else s for s in best['term_names']]
                if method!='FONSED' and model!='friedkin_johnsen':
                    term_names=['x-0.5' if s.replace(' ','')=='x-x0' else s for s in term_names]
                rec['model_state']=dict(coeffs=coeff.tolist(),active_indices=list(ids),term_names=term_names)
                rec['training_x_median']=median
                np.savez_compressed(out/'arrays'/f'{tag}_{method}.npz',prediction=pred,coefficients=coeff,active_indices=ids,term_names=np.asarray(term_names))
                inferred=expand_saved(term_names,coeff,ids,float(config['f_negative'])>0,median)
                true=C.generating_equation(model,eps,float(config['f_negative'])>0)
                smape,details=C.coefficient_smape(true,inferred)
                ts={k for k,v in true.items() if abs(v)>C.ZERO_TOLERANCE};ps={k for k,v in inferred.items() if abs(v)>C.ZERO_TOLERANCE}
                rec.update(status='ok',coefficient_smape=smape,canonical_sc=len(ts&ps)/len(ts|ps) if ts|ps else 1.,
                    legacy_sc=B.structure(best,model,eps,float(config['f_negative']))['sc'],
                    n_terms=len(ids),training_x_median=median,coefficient_pairs=details,
                    tolerance_scores={str(tol):C.coefficient_smape(true,inferred,tol)[0] for tol in C.SENSITIVITY_TOLERANCES},
                    model_state=dict(coeffs=coeff.tolist(),active_indices=list(ids),term_names=term_names),
                    metrics={s:safe_metrics(y[m],pred[m]) for s,m in masks.items()})
                # Truth is consulted ONLY after fitting, to audit boundary contamination.
                saturated=(clean[:-1]<=1e-9)|(clean[:-1]>=1-1e-9)|(clean[1:]<=1e-9)|(clean[1:]>=1-1e-9)
                rec['retained_clean_boundary_fraction']=float(saturated.ravel()[mask].mean()) if mask.any() else None
        except Exception as exc:
            rec.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        rec['seconds']=time.time()-start
        B.atomic_json(dest,B.clean_json(rec))
        print(tag,method,rec['status'],round(rec['seconds'],1),rec.get('error',''),flush=True)
    return tag


def summarize(out):
    records=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'records').glob('*.json'))]
    if not records:return []
    rows=[]
    for r in records:
        row={k:v for k,v in r.items() if not isinstance(v,(dict,list))}
        for split,score in r.get('metrics',{}).items():
            for key in ('r2','rmse','n_eval'):row[f'{split}_{key}']=score.get(key)
        rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(out/'per_run.csv',index=False)
    for col in ('coefficient_smape','canonical_sc','test_r2'):
        if col not in df:df[col]=np.nan
    df.groupby(['model','topology','config_id','snr','method']).agg(
        smape_mean=('coefficient_smape','mean'),smape_std=('coefficient_smape','std'),
        sc_mean=('canonical_sc','mean'),test_r2_mean=('test_r2','mean'),
        total=('status','size'),successful=('status',lambda s:int((s=='ok').sum()))).to_csv(out/'per_setting.csv')
    grouped=df.groupby(['model','topology','config_id','snr','method']).coefficient_smape.mean().reset_index()
    cells=grouped.groupby(['model','topology','snr','method']).coefficient_smape.mean().reset_index()
    cells.to_csv(out/'model_topology.csv',index=False)
    cells.groupby(['snr','method']).coefficient_smape.mean().to_csv(out/'macro_summary.csv')
    # Pair by setting AND seed; never treat nodes/time rows as repetitions.
    paired=[]
    for tol in C.SENSITIVITY_TOLERANCES:
        score_rows=[dict(model=r['model'],config_id=r['config_id'],snr=r['snr'],seed=r['seed'],method=r['method'],
            value=r['tolerance_scores'][str(tol)]) for r in records if r['status']=='ok']
        if not score_rows:continue
        wide=pd.DataFrame(score_rows).pivot(index=['model','config_id','snr','seed'],columns='method',values='value')
        if 'FONSED' not in wide:continue
        for method in B.METHODS[:-1]:
            if method not in wide:continue
            for level,g in wide.groupby(level='snr'):
                d=(g['FONSED']-g[method]).dropna()
                paired.append(dict(tolerance=tol,snr=level,baseline=method,n_pairs=len(d),
                    mean_difference=d.mean(),median_difference=d.median(),
                    win_rate=(d < -1e-12).mean(),tie_rate=(abs(d)<=1e-12).mean()))
    pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv',index=False)
    return records


def checks():
    a={('a',):1.}
    assert C.coefficient_smape(a,a)[0]==0
    assert C.coefficient_smape(a,{})[0]==1
    assert C.coefficient_smape(a,{('a',):-1})[0]==1
    assert np.isclose(C.coefficient_smape(a,{('a',):.8})[0],1/9)
    assert C.coefficient_smape(a,{('a',):1.,('b',):.001})[0]==.5
    assert expand_saved(['x-0.5'],[2.],[0],True,None)=={('x',):2.,():-1.}
    clean=np.tile(np.linspace(.2,.8,31)[:,None],(1,4))
    args=(clean,np.array([False,False,True,False]),np.ones(4),'40',91)
    x,y,k,s,info=make_observations(*args)
    np.testing.assert_array_equal(x,make_observations(*args)[0])
    np.testing.assert_allclose(y,np.diff(x,axis=0))
    assert not k[:,2].any()
    for left,right in [('train','val'),('val','test')]:
        l=np.flatnonzero(s==left);r=np.flatnonzero(s==right)
        assert set(l)|set(l+1) != set(r)|set(r+1)
        assert not (set(l)|set(l+1)) & (set(r)|set(r+1))
    # Held-out perturbations must not affect training noise scale or training observations.
    changed=clean.copy();changed[info['b1']:]+=10
    other=make_observations(changed,args[1],args[2],'40',91)[0]
    np.testing.assert_array_equal(x[:info['b1']],other[:info['b1']])
    print('metric/noise/split/leakage checks passed',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--phase',choices=['check','prepare','pilot','full','summarize'],default='check')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--prepare-pilot-only',action='store_true')
    args=p.parse_args()
    if args.phase=='check':checks();return
    out=args.out.resolve()
    if args.phase=='summarize':summarize(out);return
    manifest,pilot=freeze(out)
    if args.phase=='prepare':prepare(out,pilot if args.prepare_pilot_only else manifest);return
    if args.phase=='full':
        gate=out/'pilot_gate.json'
        if not gate.exists() or not json.loads(gate.read_text()).get('passed'):raise RuntimeError('Pilot QA gate required')
    selected=pilot if args.phase=='pilot' else manifest
    prepare(out,selected)
    levels=['40'] if args.phase=='pilot' else LEVELS
    seeds=SEEDS[:1] if args.phase=='pilot' else SEEDS
    payloads=[(str(out),r,l,s) for l in levels for r in selected.to_dict('records') for s in seeds]
    failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(execute,v):v for v in payloads}
        for f in as_completed(futures):
            try:f.result()
            except Exception as e:failures.append(dict(payload=futures[f],error=str(e)));print('SETTING FAILURE',e,flush=True)
            B.atomic_json(out/'progress.json',dict(phase=args.phase,settings_total=len(payloads),settings_done=sum(v.done() for v in futures),setting_failures=failures))
    records=summarize(out)
    from audit_coefficient_noise_experiment import audit
    algebra=audit(out)
    expected={(r['model'],int(r['config_id']),l,s,m) for _,r,l,s in payloads for m in B.METHODS}
    selected_records=[r for r in records if (r['model'],r['config_id'],r['snr'],r['seed'],r['method']) in expected]
    pairs={}
    for r in selected_records:pairs.setdefault((r['model'],r['config_id'],r['snr'],r['seed']),[]).append(r)
    issues=[]
    for key,group in pairs.items():
        if len({r['observation_hash'] for r in group})!=1:issues.append([key,'different observations'])
        if any(r['status']!='ok' for r in group):issues.append([key,'failed method'])
        if any(r.get('n_test',0)<20 for r in group):issues.append([key,'insufficient test coverage'])
        if any((r.get('retained_clean_boundary_fraction') or 0)>.01 for r in group):issues.append([key,'boundary contamination exceeds 1 percent'])
    passed=len(selected_records)==len(expected) and not failures and not issues and algebra['passed']
    B.atomic_json(out/f'{args.phase}_gate.json',dict(passed=passed,expected=len(expected),observed=len(selected_records),issues=issues,setting_failures=failures,algebra_passed=algebra['passed']))
    print('GATE',args.phase,passed,flush=True)


if __name__=='__main__':main()
