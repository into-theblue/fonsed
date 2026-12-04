"""One fresh-process paired comparison, with native baseline hyperparameter tuning."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
from pathlib import Path
import random
import time
import traceback
import contextlib
import numpy as np
import pandas as pd
import run_coefficient_noise_experiment as E
from fonsed_sparse_selection import _time_losses
from fonsed_core_guard import select_with_core_guard

THRESHOLDS=[.001,.005,.01,.02,.05,.08,.1]
TP_KEEP=[4,8,12]
METHODS=['SINDy_net','E-SINDy_net','TP-SINDy_net','FONSED']


def development_score(y,pred,times,vy,vpred,vtimes,k):
    losses=np.r_[_time_losses(y-pred,times),_time_losses(vy-vpred,vtimes)]
    g=len(losses);risk=float(losses.mean())
    return float(g*np.log(max(risk,np.finfo(float).tiny))+k*np.log(max(g,2)))


def brief_metrics(y,pred):
    score=E.safe_metrics(y,pred)
    return {k:score.get(k) for k in ('n_eval','r2','rmse','sse','sst')}


def tune_native(candidates,y,times,vy,vtimes):
    """Compare native hyperparameter proposals; never add terms or prune a support."""
    evaluated=[];best=None
    for params,model,pred,vpred in candidates:
        if not np.isfinite(pred).all() or not np.isfinite(vpred).all():raise ValueError('Nonfinite native proposal')
        k=len(model['active_indices'])
        objective=development_score(y,pred,times,vy,vpred,vtimes,k)
        entry=dict(parameters=params,n_terms=k,objective=objective,
            train_mse=float(np.mean((y-pred)**2)),validation_mse=float(np.mean((vy-vpred)**2)),
            model_state=dict(term_names=model['term_names'],coeffs=np.asarray(model['coeffs']).tolist(),active_indices=list(model['active_indices'])))
        evaluated.append(entry)
        key=(objective,k,json.dumps(params,sort_keys=True))
        if best is None or key<best[0]:best=(key,model,params)
    if best is None:raise ValueError('No native proposals')
    return best[1],dict(rule='same grouped train+validation penalized risk as FONSED',
        selected_parameters=best[2],candidates=evaluated,
        added_candidates_or_support_pruning=False)


def load_context(out,config,seed,level='40'):
    import run_fonsed as R
    from baselines.sindy import SINDyBaseline
    model=config['model'];cid=int(config['config_id'])
    source=out/'cache'/f'{model}_{cid}.npz'
    with np.load(source) as f:
        clean=f['states'];frozen=f['stubborn'];degree=f['degree'];kp=f['k_pos'];kn=f['k_neg']
    noise_seed=int.from_bytes(hashlib.sha256(f'{model}:{cid}:{seed}'.encode()).digest()[:4],'little')
    obs,dy,keep,split,noise=E.make_observations(clean,frozen,degree,level,noise_seed)
    t,n=dy.shape
    if n!=int(config['N']):raise ValueError('Node count differs from manifest')
    anchor=clean[0];anchor_all=np.tile(anchor,t)
    graph=out/'graphs'/f'{model}_adjacencies.npz'
    if not graph.exists():raise ValueError('Immutable graph snapshot missing')
    with np.load(graph,allow_pickle=True) as f:adj,sign=f[str(cid)]
    epsilon=float(config['epsilon']) if config['epsilon']>0 else None
    net=R.NetworkOperators(adj,sign)
    chunks=[R.compute_operators_with_real_epsilon(net,x,epsilon,adj,sign) for x in obs[:-1]]
    ops={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    x=obs[:-1].ravel();y=dy.ravel();row_times=np.repeat(np.arange(t),n)
    masks={s:keep.ravel()&np.repeat(split==s,n) for s in ('train','val','test')}
    contexts={s:dict(x=x[m],y=y[m],times=row_times[m],ops={k:v[m] for k,v in ops.items()},
        x0=anchor_all[m] if model=='friedkin_johnsen' else None) for s,m in masks.items() if s!='test'}
    matrix,names=SINDyBaseline(library_type='network')._build_network_library(x,ops,epsilon,anchor_all if model=='friedkin_johnsen' else None)
    return dict(source=source,obs=obs,dy=dy,keep=keep,split=split,noise=noise,noise_seed=noise_seed,
        clean=clean,frozen=frozen,degree=degree,kp=kp,kn=kn,anchor=anchor,anchor_all=anchor_all,t=t,n=n,
        adj=adj,sign=sign,epsilon=epsilon,ops=ops,x=x,y=y,masks=masks,contexts=contexts,matrix=matrix,names=names)


def fit_native(method,ctx,model,seed):
    from baselines.sindy import SINDyBaseline
    from baselines.esindy import ESINDyBaseline
    from baselines.tpsindy_baseline import TPSindyBaseline
    tr=ctx['contexts']['train'];va=ctx['contexts']['val'];tm=ctx['masks']['train'];vm=ctx['masks']['val']
    matrix,names=ctx['matrix'],ctx['names'];adj,sign,eps=ctx['adj'],ctx['sign'],ctx['epsilon']
    def proposals():
        if method in ('SINDy_net','E-SINDy_net'):
            for threshold in THRESHOLDS:
                random.seed(seed);np.random.seed(seed)
                engine=(ESINDyBaseline(library_type='network',thresholds=[threshold],n_ensemble=50,random_state=seed)
                        if method=='E-SINDy_net' else SINDyBaseline(library_type='network',thresholds=[threshold]))
                result=engine.discover(tr['x'],tr['y'],tr['ops'],adj,sign,eps,None,x0=tr['x0'])
                if result['term_names']!=names:raise ValueError('Native baseline library mismatch')
                if method=='E-SINDy_net' and result['ensemble_successes']!=50:raise ValueError('Incomplete ensemble proposal')
                yield dict(threshold=threshold),result,matrix[tm]@result['coeffs'],matrix[vm]@result['coeffs']
        else:
            nt=int((ctx['split']=='train').sum());n=ctx['n']
            df=pd.DataFrame(dict(t=np.repeat(np.arange(nt),n),node_id=np.tile(np.arange(n),nt),
                x=ctx['x'][:nt*n],dx_dt=ctx['y'][:nt*n],_benchmark_keep=ctx['keep'].ravel()[:nt*n]))
            node_matrix=matrix[:nt*n].reshape(nt,n,-1).transpose(1,0,2).reshape(nt*n,-1)
            cap=((len(names)+1)//2)*2
            for keep in sorted({min(value,cap) for value in TP_KEEP}):
                random.seed(seed);np.random.seed(seed)
                engine=TPSindyBaseline(library_type='network',sample_times=20,batchsize=min(10,n),keep=keep,random_state=seed)
                engine.build_network_library=lambda *a,**kw:(pd.DataFrame(node_matrix,columns=names),names)
                result=engine.discover(df,adj,model,sign_matrix=sign,real_epsilon=eps,x0=ctx['anchor'])
                if result['term_names']!=names+['constant']:raise ValueError('TP baseline library mismatch')
                pred=matrix@result['coeffs'][:-1]+result['coeffs'][-1]
                yield dict(keep=keep),result,pred[tm],pred[vm]
    best,audit=tune_native(proposals(),tr['y'],tr['times'],va['y'],va['times'])
    coef=np.asarray(best['coeffs'])
    pred=matrix@coef if method!='TP-SINDy_net' else matrix@coef[:-1]+coef[-1]
    return best,pred,audit


def fit_fonsed(ctx,model,seed,variant='FONSED'):
    import run_fonsed as R
    tr=ctx['contexts']['train'];va=ctx['contexts']['val'];tm=ctx['masks']['train']
    engine=R.FONSED(use_nn_library=variant not in ('FONSED_no_nn','FONSED_no_nn_core'));engine.stability_selector.rng=np.random.RandomState(seed)
    engine._forward_anchor=(ctx['anchor'] if model=='friedkin_johnsen' else ctx['obs'][0]).copy()
    engine._forward_frozen_mask=ctx['frozen'].copy();engine._threshold_space='raw'
    native=engine.discover(tr['x'],tr['y'],tr['ops'],model_name=model,verbose=True,
        adj_matrix=ctx['adj'],sign_matrix=ctx['sign'],real_epsilon=ctx['epsilon'],
        x_all_timesteps=list(ctx['obs'][:min(ctx['noise']['b1'],25)]),
        k_pos=np.tile(ctx['kp'],ctx['t'])[tm],k_neg=np.tile(ctx['kn'],ctx['t'])[tm],x0=tr['x0'],cv_seed=seed)
    if variant in ('FONSED_no_core','FONSED_no_nn_core'):
        from fonsed_sparse_selection import select_sparse
        best,audit=select_sparse(native,tr,va,R._build_theta_from_names,seed)
    else:
        best,audit=select_with_core_guard(native,tr,va,R._build_theta_from_names,seed,backward_deletion=variant!='FONSED_no_deletion')
    med=float(np.median(tr['x']))
    pred=E.prediction(best,ctx['x'],ctx['ops'],ctx['anchor_all'],med)
    np.testing.assert_allclose(pred[tm],best['Theta'][:,best['active_indices']]@np.asarray(best['coeffs'])[best['active_indices']],atol=1e-8,rtol=1e-6)
    audit['native_model_state']=dict(term_names=native['best']['term_names'],
        coeffs=np.asarray(native['best']['coeffs']).tolist(),active_indices=list(native['best']['active_indices']))
    return best,pred,audit


def run_case(out,config,seed):
    import torch
    torch.set_num_threads(1);E.B.setup_libraries()
    out=Path(out);model=config['model'];cid=int(config['config_id']);tag=f'{model}_{cid}_snr40_seed{seed}'
    files=[out/'records'/f'{tag}_{m}.json' for m in METHODS]
    if all(p.exists() and json.loads(p.read_text(encoding='utf-8'))['status']=='ok' for p in files):return 0
    ctx=load_context(out,config,seed)
    observation_hash=E.array_hash(ctx['obs'],ctx['keep'],ctx['split'])
    np.savez_compressed(out/'arrays'/f'{tag}_observations.npz',observed_states=ctx['obs'],increments=ctx['dy'],
        keep=ctx['keep'],split=ctx['split'],anchor=ctx['anchor'],noise_seed=ctx['noise_seed'])
    counts={s:int(m.sum()) for s,m in ctx['masks'].items()}
    execution_failure=False
    for method,path in zip(METHODS,files):
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))['status']=='ok':continue
        started=time.time();record=dict(**config,method=method,snr='40',seed=seed,noise_seed=ctx['noise_seed'],
            noise=ctx['noise'],observation_hash=observation_hash,input_hash=E.B.digest(ctx['source']),
            n_train=counts['train'],n_validation=counts['val'],n_test=counts['test'],
            n_retained=int(ctx['keep'].sum()),n_candidate_rows=int((~ctx['frozen']&(ctx['degree']>0)).sum()*ctx['t']),status='running')
        try:
            if counts['train']<30 or counts['val']<20:
                record.update(status='insufficient_data',error='Fewer than 30 training or 20 validation rows under the frozen common mask')
                continue
            os.environ['FONSED_RANDOM_SEED']=str(seed)
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            with (out/'logs'/f'{tag}_{method}.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                best,pred,audit=fit_fonsed(ctx,model,seed) if method=='FONSED' else fit_native(method,ctx,model,seed)
            if not np.isfinite(pred).all():raise ValueError('Nonfinite final prediction')
            names=['1' if name=='constant' else name for name in best['term_names']]
            if method!='FONSED' and model!='friedkin_johnsen':names=['x-0.5' if name.replace(' ','')=='x-x0' else name for name in names]
            coef=np.asarray(best['coeffs']);ids=list(best['active_indices']);median=float(np.median(ctx['contexts']['train']['x']))
            # Selection is complete. Truth enters only the following score computation.
            true=E.C.generating_equation(model,float(config['epsilon']),float(config['f_negative'])>0)
            inferred=E.expand_saved(names,coef,ids,float(config['f_negative'])>0,median)
            smape,details=E.C.coefficient_smape(true,inferred)
            a={k for k,v in true.items() if abs(v)>E.C.ZERO_TOLERANCE};b={k for k,v in inferred.items() if abs(v)>E.C.ZERO_TOLERANCE}
            record.update(status='ok',coefficient_smape=smape,canonical_sc=len(a&b)/len(a|b) if a|b else 1.,
                legacy_sc=E.B.structure(best,model,float(config['epsilon']),float(config['f_negative']))['sc'],n_terms=len(ids),
                training_x_median=median,model_state=dict(term_names=names,coeffs=coef.tolist(),active_indices=ids),
                coefficient_pairs=details,selection_audit=audit,
                tolerance_scores={str(tol):E.C.coefficient_smape(true,inferred,tol)[0] for tol in E.C.SENSITIVITY_TOLERANCES},
                metrics={s:brief_metrics(ctx['y'][m],pred[m]) for s,m in ctx['masks'].items()})
            boundary=(ctx['clean'][:-1]<=1e-9)|(ctx['clean'][:-1]>=1-1e-9)|(ctx['clean'][1:]<=1e-9)|(ctx['clean'][1:]>=1-1e-9)
            record['retained_clean_boundary_fraction']=float(boundary[ctx['keep']].mean()) if ctx['keep'].any() else None
            np.savez_compressed(out/'arrays'/f'{tag}_{method}.npz',prediction=pred,coefficients=coef,active_indices=ids,term_names=np.asarray(names))
        except Exception as exc:
            resource=isinstance(exc,MemoryError) or any(s in str(exc).lower() for s in ('not enough memory','unable to allocate','paging file'))
            execution_failure|=resource
            record.update(status='failed',failure_kind='resource' if resource else 'method_or_data',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        finally:
            record['seconds']=time.time()-started
            E.B.atomic_json(path,E.B.clean_json(record))
            print(tag,method,record['status'],round(record['seconds'],1),flush=True)
    return 3 if execution_failure else 0
