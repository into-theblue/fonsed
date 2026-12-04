"""Additional native candidate terms exercised by noisy recovery experiments.

Keep smooth confidence operators distinct from hard HK operators: their kernels
and normalizing denominators differ. Preserve all previously audited identities.
"""
import re
import numpy as np
import coefficient_metrics as C


def expand_term(name, signed, median=None):
    name=name.replace(' ','')
    if '*' in name:
        result={():1.}
        for factor in name.split('*'):result=C.multiply(result,expand_term(factor,signed,median))
        return result
    if name=='x-0.5':return {('x',):1.,():-.5}
    if name=='L_neg' and not signed:return {}
    if name=='L_pos' and not signed:return C.atom('L')
    if name in ('L_pos','L_neg','exp(L)','sig(x)','tanh(x)'):
        return C.atom(name)
    if re.fullmatch(r'L_bc_[\d.]+',name) or re.fullmatch(r'soft_boundary_[-\d.]+',name):
        return C.atom(name)
    gate=re.fullmatch(r'I\(\|L\|(<|>=)([-\d.]+)\)',name)
    if gate:
        term=C.atom('gate_abs_L_lt@'+repr(float(gate[2])))
        return term if gate[1]=='<' else C.add({():1.},C.scale(term,-1.))
    return C.expand_term(name,signed,median)


def expand_equation(names,coefficients,indices,signed,median=None):
    return C.add(*(C.scale(expand_term(names[i],signed,median),float(coefficients[i]))
                   for i in indices if float(coefficients[i])!=0))


def evaluate(poly,x,ops,adj,sign,anchor):
    """Evaluate canonical atoms independently of the stored coefficient vector."""
    import run_fonsed as R
    extra=dict(ops)
    for term in poly:
        for name in term:
            if name.startswith('gate_abs_L_lt@'):
                extra[name]=(abs(ops['L'])<float(name.split('@')[1])).astype(float)
            elif name in ('L_pos','L_neg','exp(L)','sig(x)','tanh(x)') or name.startswith(('L_bc_','soft_boundary_')):
                theta=R._build_theta_from_names(x,ops,[name])
                if theta is None:raise ValueError(name)
                extra[name]=theta[:,0]
    return C.evaluate_polynomial(poly,x,extra,adj,sign,anchor)


def audit():
    import run_fonsed as R
    from baselines.sindy import SINDyBaseline
    from run_baseline_metrics import unique_library
    rng=np.random.default_rng(2031);largest=0.;count=0
    for signed in (False,True):
        n=17;adj=(rng.random((n,n))<.35).astype(float);adj=np.triu(adj,1);adj+=adj.T
        sign=np.ones((n,n));sign[rng.random((n,n))<.3]=-1
        if not signed:sign[:]=1
        net=R.NetworkOperators(adj,sign)
        for _ in range(3):
            x=rng.uniform(-.03,1.03,n);anchor=rng.random(n);median=float(np.median(x))
            ops=R.compute_operators_with_real_epsilon(net,x,.2,adj,sign)
            matrix,names=unique_library(*SINDyBaseline(library_type='network')._build_network_library(x,ops,.2,anchor))
            learner=R.NNFeatureLearner(epochs=1)
            extras=learner._build_extended_features(x,learner._build_base_features(x,ops),anchor)
            extra_names=list(extras)+['L*soft_boundary_0.2','L*I(|L|<0.2)','L*I(|L|>=0.2)','L*I(x>med)','L*I(x<=med)']
            for name in extra_names:
                theta=R._build_theta_from_names(x,dict(ops,x0=anchor),[name],x_median=median)
                if theta is None:raise ValueError('Native reconstruction unsupported: '+name)
                names.append(name);matrix=np.column_stack([matrix,theta])
            for i,name in enumerate(names):
                poly=expand_term(name,signed,median)
                computed=evaluate(poly,x,ops,adj,sign,anchor)
                error=float(np.max(abs(computed-matrix[:,i])));largest=max(largest,error)
                np.testing.assert_allclose(computed,matrix[:,i],atol=2e-12,rtol=2e-12,err_msg=name)
                count+=1
    return dict(passed=True,terms_checked=count,max_absolute_error=largest)


if __name__=='__main__':
    print(audit())
