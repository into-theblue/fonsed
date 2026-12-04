"""Read-only independent algebra and prediction audit for completed noisy runs."""
import argparse
import json
from pathlib import Path
import numpy as np
import coefficient_noise_basis as E
import run_baseline_metrics as B


def audit(out):
    import run_fonsed as R
    basis=E.audit();checked=0;maximum=0.;errors=[]
    for file in sorted((out/'records').glob('*.json')):
        r=json.loads(file.read_text(encoding='utf-8'))
        if r['status']!='ok':continue
        try:
            tag=file.stem[:-len('_'+r['method'])]
            with np.load(out/'arrays'/f'{tag}_observations.npz') as data:
                states=data['observed_states'];anchor=data['anchor']
            with np.load(out/'arrays'/f'{file.stem}.npz') as data:pred=data['prediction'].reshape(len(states)-1,-1)
            with np.load(B.DATA/f"{r['model']}_adjacencies.npz",allow_pickle=True) as data:adj,sign=data[str(r['config_id'])]
            state=r['model_state']
            poly=E.expand_equation(state['term_names'],state['coeffs'],state['active_indices'],r['f_negative']>0,r['training_x_median'])
            net=R.NetworkOperators(adj,sign)
            for t in sorted({0,(len(states)-2)//2,len(states)-2}):
                x=states[t];ops=R.compute_operators_with_real_epsilon(net,x,r['epsilon'] if r['epsilon']>0 else None,adj,sign)
                recovered=E.evaluate(poly,x,ops,adj,sign,anchor)
                maximum=max(maximum,float(np.max(abs(recovered-pred[t]))))
                np.testing.assert_allclose(recovered,pred[t],atol=1e-8,rtol=1e-7)
            checked+=1
        except Exception as exc:errors.append(dict(file=str(file),error=str(exc)))
    result=dict(passed=basis['passed'] and checked>0 and not errors,basis=basis,
        successful_records_audited=checked,max_absolute_prediction_error=maximum,errors=errors)
    B.atomic_json(out/'algebra_audit.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    print(json.dumps(audit(p.parse_args().out),indent=2))
