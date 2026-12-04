"""Paired baseline metric repair. Read existing trajectories; never simulate data.

Run --prepare, then --phase smoke. --phase full requires a successful smoke gate.
Each method/configuration has durable coefficients, predictions and row keys.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['FONSED_RANDOM_SEED'] = '42'
import argparse
import contextlib
import hashlib
import json
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'data' / 'timeseries'
DEFAULT_OUT = ROOT/'results/baseline_metrics_20261024'
CACHE = DEFAULT_OUT/'cache'
DESIGN = ROOT/'output/baseline_table2_plan_20261024'
METHODS = ['SINDy_net', 'E-SINDy_net', 'TP-SINDy_net', 'FONSED']
CODE = ['run_baseline_metrics.py', 'run_fonsed.py', 'run_curriculum_discovery.py',
        'baselines/sindy.py', 'baselines/esindy.py', 'baselines/tpsindy_baseline.py']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def clean_json(obj):
    if isinstance(obj, dict): return {k:clean_json(v) for k,v in obj.items()}
    if isinstance(obj, (tuple,list)): return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray): return clean_json(obj.tolist())
    if isinstance(obj, np.generic): return clean_json(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj


def metrics(y, pred):
    y, pred = np.asarray(y,dtype=float), np.asarray(pred,dtype=float)
    if y.shape != pred.shape or y.ndim != 1 or len(y)==0:
        raise ValueError('Metric shape/empty observation error')
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError('Nonfinite target/prediction')
    sse = float(np.sum((y-pred)**2)); sst = float(np.sum((y-y.mean())**2))
    denom = (np.abs(y)+np.abs(pred))/2
    good = denom>1e-10
    positive = np.abs(y)[np.abs(y)>1e-10]
    tau = float(np.median(positive)) if len(positive) else None
    active = (np.abs(y)>=tau) if tau is not None else np.zeros(len(y),dtype=bool)
    valid_active = active & good
    return dict(r2=1-sse/sst if sst>0 else None,
        smape_active=float(100*np.mean(np.abs(y[valid_active]-pred[valid_active])/denom[valid_active])) if valid_active.any() else None,
        smape_all=float(100*np.mean(np.abs(y[good]-pred[good])/denom[good])) if good.any() else 0.,
        rmse=float(np.sqrt(sse/len(y))), sse=sse, sst=sst, n_eval=len(y),
        n_active=int(active.sum()), n_active_valid=int(valid_active.sum()), active_threshold=tau)


def unique_library(matrix, names):
    indices=[]; seen={}
    for i,name in enumerate(names):
        if name in seen:
            if not np.array_equal(matrix[:,i],matrix[:,seen[name]]):
                raise ValueError('Duplicate name with different values: '+name)
        else:
            seen[name]=i; indices.append(i)
    return matrix[:,indices], [names[i] for i in indices]


def structure(best, model, eps, fneg):
    """Exact signed term-family support, with explicit algebraic alias folding.

    Unlike the legacy scorer, a bare censor or arbitrary censor product does
    not count as L_s*censor. Coefficients are used only for algebraic cancellation.
    """
    import re
    terms={}
    for i in best['active_indices']:
        n=best['term_names'][i].replace(' ','')
        c=float(best['coeffs'][i])
        if abs(c)>1e-10: terms[n]=terms.get(n,0.)+c
    # Fold a genuine split x-x0 only when its coefficients cancel exactly.
    if 'x' in terms and 'x0' in terms and abs(terms['x']+terms['x0'])<1e-10:
        terms['x-x0']=terms.get('x-x0',0.)+terms.pop('x')
        terms.pop('x0')
    folded={}
    for name,c in terms.items():
        n=name.replace('1-|2x-1|','censor')
        factors=n.split('*')
        if len(factors)==2 and set(factors)=={'L_s','censor'}: n='censored_signed_L'
        if fneg==0:
            if len(factors)==2 and set(factors)=={'L','censor'}: n='censored_signed_L'
            n=re.sub(r'_s(?=_|$)','',n)
        # Equivalent decomposition: L_w_pos = L_w_full - L_w_neg.
        if n.startswith('L_w_deff_pos_'):
            base=n.replace('_pos_','_'); neg=n.replace('_pos_','_neg_')
            folded[base]=folded.get(base,0.)+c
            folded[neg]=folded.get(neg,0.)-c
        elif fneg==0 and n.startswith('L_w_ra_pos_'):
            n=n.replace('_pos_','_');folded[n]=folded.get(n,0.)+c
        else: folded[n]=folded.get(n,0.)+c
    if fneg==0:
        folded={n:c for n,c in folded.items() if '_neg_' not in n and n!='L_neg'}
    found={n for n,c in folded.items() if abs(c)>1e-10}
    signed='L' if fneg==0 else 'L_s'
    true={'altafini':{signed}, 'friedkin_johnsen':{signed,'x-x0'},
          'degroot_friedkin':{'censored_signed_L'},
          'hk':{f'L_eps_{eps:.3f}' if fneg==0 else f'L_eps_s_{eps:.3f}'},
          'continuous_deffuant':{f'L_w_deff_{eps:.3f}'},
          'relative_agreement':{f'L_w_ra_{eps:.3f}'},
          'bc_repulsion':{f'L_repel_{eps:.3f}'}}[model]
    if model=='continuous_deffuant' and fneg>0: true.add(f'L_w_deff_neg_{eps:.3f}')
    union=found|true
    return dict(sc=len(found&true)/len(union) if union else 1.,
        true_support=sorted(true), discovered_support=sorted(found),
        intersection=sorted(found&true), union=sorted(union))


def prepare(out):
    """One bounded-memory scan per model; selected configurations only."""
    manifest=pd.read_csv(DESIGN/'configuration_manifest.csv')
    cache=CACHE;cache.mkdir(parents=True,exist_ok=True)
    for model,g in manifest.groupby('model'):
        source=DATA/f'{model}_timeseries.csv'; marker=cache/f'{model}.complete.json'
        sig=dict(path=str(source),size=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns,
                 ids=sorted(g.config_id.astype(int).tolist()))
        if marker.exists() and json.loads(marker.read_text())==sig:
            print('cache ready',model,flush=True);continue
        ids=set(sig['ids']);seen=set();previous=-1;t0=time.time()
        for chunk in pd.read_csv(source,chunksize=100000):
            cid=chunk.config_id.to_numpy()
            if cid[0]<previous or np.any(np.diff(cid)<0): raise ValueError('Unsorted configuration blocks')
            previous=cid[-1]
            for key,frame in chunk[chunk.config_id.isin(ids)].groupby('config_id'):
                dest=cache/f'{model}_{int(key)}.csv'
                frame.to_csv(dest,mode='a' if key in seen else 'w',header=key not in seen,index=False)
                seen.add(key)
            if previous>max(ids):break
        if seen!=ids:raise ValueError('Missing configurations '+str(ids-seen))
        atomic_json(marker,sig)
        print('cached',model,len(seen),'seconds',round(time.time()-t0,1),flush=True)


def setup_libraries():
    from baselines.sindy import SINDyBaseline
    if not getattr(SINDyBaseline,'_benchmark_dedup',False):
        original=SINDyBaseline._build_network_library
        def build(self,*args,**kwargs):return unique_library(*original(self,*args,**kwargs))
        SINDyBaseline._build_network_library=build
        SINDyBaseline._benchmark_dedup=True


def execute_config(payload):
    out_s, config = payload;out=Path(out_s)
    model=config['model'];cid=int(config['config_id']);tag=f'{model}_{cid}'
    result_dir=out/'records';result_dir.mkdir(exist_ok=True)
    if all((result_dir/f'{tag}_{m}.json').exists() for m in METHODS):return tag
    import torch
    torch.set_num_threads(1)
    import run_fonsed as R
    from baselines.sindy import SINDyBaseline
    from baselines.esindy import ESINDyBaseline
    from baselines.tpsindy_baseline import TPSindyBaseline
    setup_libraries()
    df=pd.read_csv(CACHE/f'{tag}.csv').sort_values(['t','node_id']).reset_index(drop=True)
    N=int(df.node_id.nunique());T=int(df.t.nunique())
    if len(df)!=N*T or df.duplicated(['t','node_id']).any():raise ValueError('Incomplete/duplicate grid')
    if not np.array_equal(np.sort(df.node_id.unique()),np.arange(N)):raise ValueError('Unknown graph node order')
    if df.is_stubborn.dtype!=bool:
        df['is_stubborn']=df.is_stubborn.astype(str).str.lower().isin(['true','1'])
    states=df.x.to_numpy().reshape(T,N);target=df.dx_dt.to_numpy().reshape(T,N)
    # Every saved row has a valid increment, including the final saved state:
    # generator stores history[0:T-1] and its difference to history[1:T].
    if not np.allclose(states[:-1]+target[:-1],states[1:],rtol=1e-9,atol=2e-12):
        raise ValueError('Increment does not reproduce next state')
    nxt=df.x.to_numpy()+df.dx_dt.to_numpy()
    df['_benchmark_boundary_valid']=(df.x.to_numpy()>=1e-9)&(df.x.to_numpy()<=1-1e-9)&(nxt>=1e-9)&(nxt<=1-1e-9)
    keep=R.interaction_mask(df,model)
    df['_benchmark_keep']=keep
    if keep.sum()<10:raise ValueError('Insufficient common observations')
    with np.load(DATA/f'{model}_adjacencies.npz',allow_pickle=True) as archive:
        adj,sign=archive[str(cid)]
    if adj.shape!=(N,N):raise ValueError('Graph dimension mismatch')
    eps=float(config['epsilon']);epsilon=eps if eps>0 else None;anchor=states[0].copy()
    net=R.NetworkOperators(adj,sign)
    allops=[R.compute_operators_with_real_epsilon(net,x,epsilon,adj,sign) for x in states]
    ops_full={k:np.concatenate([v[k] for v in allops]) for k in allops[0]}
    x=df.x.to_numpy();y=df.dx_dt.to_numpy()[keep]
    ops={k:v[keep] for k,v in ops_full.items()}
    x0=np.tile(anchor,T)
    anchored=x0 if model=='friedkin_johnsen' else None
    matrix_full,names=SINDyBaseline(library_type='network')._build_network_library(x,ops_full,epsilon,anchored)
    matrix=matrix_full[keep]
    data=R.preprocess_data(df,model)
    if not np.array_equal(data['dx_dt'],y):raise ValueError('Preprocessing mask mismatch')
    np.savez_compressed(out/'arrays'/f'{tag}_observations.npz',t=df.t.to_numpy()[keep],
        node_id=df.node_id.to_numpy()[keep],y=y,keep=keep,anchor=anchor)
    common_hash=hashlib.sha256(np.column_stack([df.t.to_numpy()[keep],df.node_id.to_numpy()[keep],y]).tobytes()).hexdigest()
    for method in METHODS:
        destination=result_dir/f'{tag}_{method}.json'
        if destination.exists():continue
        t0=time.perf_counter();record=dict(**config,method=method,status='running',seed=42,
            cv_seed=cid,observation_hash=common_hash,n_total=len(df),n_eval=len(y),
            code_hashes={f:digest(ROOT/f) for f in CODE},
            input_hash=digest(CACHE/f'{tag}.csv'),graph_file_hash=digest(DATA/f'{model}_adjacencies.npz'))
        try:
            random.seed(42);np.random.seed(42);torch.manual_seed(42)
            with (out/'logs'/f'{tag}_{method}.log').open('w',encoding='utf-8') as log, contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                if method in ('SINDy_net','E-SINDy_net'):
                    engine=ESINDyBaseline(library_type='network',n_ensemble=50,random_state=42) if method=='E-SINDy_net' else SINDyBaseline(library_type='network')
                    record['parameters']=clean_json(vars(engine))
                    best=engine.discover(x[keep],y,ops,adj,sign,epsilon,data['sample_weight'],
                        x0=x0[keep] if anchored is not None else None)
                    if list(best['term_names'])!=names:raise ValueError('Fixed library column mismatch')
                    if method=='E-SINDy_net' and best['ensemble_successes']!=50:raise ValueError('Incomplete ensemble')
                    pred=matrix@best['coeffs'];train_pred=pred;train_y=y
                    record['n_train']=len(y)
                    train_keys=np.flatnonzero(keep)
                elif method=='TP-SINDy_net':
                    engine=TPSindyBaseline(library_type='network',sample_times=20,batchsize=10,random_state=42)
                    record['parameters']=clean_json(vars(engine))
                    # Share the exact deduplicated fixed library; transpose to node-major.
                    node_matrix=matrix_full.reshape(T,N,-1).transpose(1,0,2).reshape(N*T,-1)
                    engine.build_network_library=lambda *args,**kwargs:(pd.DataFrame(node_matrix,columns=names),names)
                    best=engine.discover(df,adj,model,sign_matrix=sign,real_epsilon=epsilon,x0=anchor)
                    if list(best['term_names'])!=names+['constant']:raise ValueError('TP column mapping mismatch')
                    pred=np.column_stack([matrix,np.ones(len(y))])@best['coeffs']
                    train_pred=pred;train_y=y;train_keys=np.flatnonzero(keep)
                    record['n_train']=len(y)
                    if abs(best['r2']-metrics(y,pred)['r2'])>1e-8:raise ValueError('TP prediction/row mapping mismatch')
                else:
                    captured={};original=R.FONSED.discover
                    def capture(engine,tx,ty,tops,*args,**kwargs):
                        result=original(engine,tx,ty,tops,*args,**kwargs)
                        captured.update(x=tx.copy(),y=ty.copy(),ops={k:v.copy() for k,v in tops.items()},
                            x0=kwargs.get('x0'),best=result['best'])
                        return result
                    R.FONSED.discover=capture
                    try:
                        result=R.run_fonsed_pipeline(cid,df,model_name=model,adj_matrices={cid:(adj,sign)},verbose=False,cv_seed=cid)
                    finally:R.FONSED.discover=original
                    best=result['discovery']['best'];active=list(best['active_indices'])
                    active_names=[best['term_names'][i] for i in active];coef=np.asarray(best['coeffs'])[active]
                    tops=captured['ops']
                    if captured['x0'] is not None:tops['x0']=captured['x0']
                    rebuilt=R._build_theta_from_names(captured['x'],tops,active_names) if active else np.zeros((len(captured['y']),0))
                    if rebuilt is None:raise ValueError('Unsupported FONSED expression')
                    theta=best.get('Theta',np.zeros((len(captured['y']),0)))[:,active]
                    if not np.allclose(rebuilt,theta,rtol=1e-7,atol=1e-10):raise ValueError('FONSED reconstructed columns differ from training columns')
                    train_pred=theta@coef;train_y=captured['y']
                    evalops=dict(ops);evalops['x0']=x0[keep]
                    med=float(np.median(captured['x']))
                    reconstructed=R._build_theta_from_names(x[keep],evalops,active_names,x_median=med) if active else np.zeros((len(y),0))
                    if reconstructed is None:raise ValueError('Unsupported evaluation expression')
                    # Freeze empirical threshold at its training value.
                    pred=reconstructed@coef
                    record['n_train']=len(train_y);record['training_x_median']=med
                    # Training inputs are saved explicitly, including any method aggregation.
                    train_keys=np.array([],dtype=int)
                    np.savez_compressed(out/'arrays'/f'{tag}_{method}_training.npz',x=captured['x'],y=train_y,
                        theta_active=theta,**{f'op_{k}':v for k,v in tops.items()})
                    record['parameters']=dict(use_nn=True,cv_seed=cid,random_seed=42,threshold_space='raw',skip_constant=False,
                        collinearity_threshold=.80,internal_time_selection=True)
                coef=np.asarray(best['coeffs']);active=list(best['active_indices'])
                if not np.isfinite(coef).all():raise ValueError('Nonfinite coefficients')
                score=metrics(y,pred);record.update(score)
                if score['r2'] is None or score['smape_active'] is None:raise ValueError('Undefined primary metric')
                if not 0<=score['smape_active']<=200+1e-8:raise ValueError('sMAPE out of range')
                record['native_r2']=float(best.get('r2_full',best.get('r2',np.nan)))
                record['train_r2_unweighted']=metrics(train_y,train_pred)['r2']
                record['structure']=structure(best,model,eps,float(config['f_negative']))
                record['n_terms']=len(active)
                record['model_state']=dict(coeffs=coef.tolist(),active_indices=[int(i) for i in active],term_names=list(best['term_names']))
                np.savez_compressed(out/'arrays'/f'{tag}_{method}.npz',prediction=pred,
                    coefficients=coef,active_indices=active,term_names=np.asarray(best['term_names']),
                    train_prediction=train_pred,train_target=train_y,train_row_indices=train_keys)
                record['status']='ok'
        except Exception as exc:
            record.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        record['seconds']=time.perf_counter()-t0
        atomic_json(destination,clean_json(record))
        print(tag,method,record['status'],round(record['seconds'],1),record.get('error',''),flush=True)
    return tag


def summarize(out):
    records=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'records').glob('*.json'))]
    flat=[]
    for r in records:
        f={k:v for k,v in r.items() if not isinstance(v,(dict,list))};f['sc']=r.get('structure',{}).get('sc')
        flat.append(f)
    frame=pd.DataFrame(flat)
    frame.to_csv(out/'configuration_metrics.csv',index=False)
    if len(frame):
        frame.groupby(['model','topology','method']).agg(r2=('r2','mean'),smape_active=('smape_active','mean'),sc=('sc','mean'),
            n_total=('status','size'),n_ok=('status',lambda x:int((x=='ok').sum()))).to_csv(out/'table2_model_topology.csv')
    return records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--phase',choices=['smoke','full'],default='smoke')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.prepare:prepare(out);return
    for name in ['records','arrays','logs']:(out/name).mkdir(exist_ok=True)
    protocol=dict(code_hashes={f:digest(ROOT/f) for f in CODE},seed=42,
        manifest_hash=digest(DESIGN/'configuration_manifest.csv'),pilot_hash=digest(DESIGN/'pilot_manifest.csv'),
        evaluation='full saved grid; nonstubborn degree>0 current and x+dx interior; unweighted R2; active increment sMAPE percent',
        parameter_selection='existing defaults; no outcome tuning',
        structural_scoring='strict signed family support with algebraic deff_pos and FJ split folding')
    protocol_path=out/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise RuntimeError('Protocol/code changed: use a new output directory, sharing verified cache if needed')
    atomic_json(protocol_path,protocol)
    import platform
    import importlib.metadata
    atomic_json(out/'environment.json',dict(python=sys.executable,version=sys.version,platform=platform.platform(),
        packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','torch','scipy','scikit-learn']}))
    snapshot=out/'code';snapshot.mkdir(exist_ok=True)
    for source in CODE:
        dest=snapshot/source;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes((ROOT/source).read_bytes())
    if args.phase=='full':
        gate=out/'smoke_gate.json'
        if not gate.exists() or not json.loads(gate.read_text()).get('passed'):
            raise RuntimeError('Full experiment requires successful smoke gate')
    name='pilot_manifest.csv' if args.phase=='smoke' else 'configuration_manifest.csv'
    manifest=pd.read_csv(DESIGN/name)
    payloads=[(str(out),r) for r in manifest.to_dict('records')]
    failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(execute_config,p):p[1] for p in payloads}
        for future in as_completed(futures):
            try:print('finished configuration',future.result(),flush=True)
            except Exception as exc:
                failures.append(dict(config=futures[future],error=str(exc)));print('CONFIG ERROR',failures[-1],flush=True)
    records=summarize(out)
    expected={(r['model'],int(r['config_id']),m) for r in manifest.to_dict('records') for m in METHODS}
    selected=[r for r in records if (r['model'],int(r['config_id']),r['method']) in expected]
    observed={(r['model'],int(r['config_id']),r['method']) for r in selected}
    passed=observed==expected and all(r['status']=='ok' for r in selected) and not failures
    for conf in manifest.to_dict('records'):
        group=[r for r in selected if r['model']==conf['model'] and r['config_id']==conf['config_id']]
        if len({r.get('observation_hash') for r in group})!=1:passed=False
        if len({r.get('active_threshold') for r in group})!=1:passed=False
    gate=dict(passed=passed,expected=len(expected),observed=len(observed),failed=[{k:r.get(k) for k in ['model','config_id','method','error']} for r in selected if r['status']!='ok'],configuration_failures=failures)
    atomic_json(out/f'{args.phase}_gate.json',gate)
    print(json.dumps(gate,ensure_ascii=False),flush=True)
    if not passed:sys.exit(2)


if __name__=='__main__':main()
