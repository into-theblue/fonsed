"""Preserve a model-independent core alongside neural FONSED proposals.

This fixes candidate coverage, not a promised outcome ranking. The same physical
core is supplied for every dynamical model and no true equation is inspected.
"""
from fonsed_sparse_selection import select_sparse

CORE_TERMS=(
    '1','x','x^2','x^3','L','L_s','x*L','x*L_s','L^2','L_s^2','L^3',
    'L*L_s','|L|','|x-0.5|','tanh(L)','censor','L*censor','L_s*censor',
)
ANCHOR_TERMS=('x0','x-x0','L*x0','L_s*x0')


def select_with_core_guard(result,train,validation,reconstruct,seed=0,backward_deletion=True):
    requested=list(CORE_TERMS)
    if train.get('x0') is not None:requested.extend(ANCHOR_TERMS)
    # These are support templates, not fabricated fitted equations. Coefficients
    # will be estimated exclusively from training observations by select_sparse.
    bank=list(result.get('candidate_bank',[]))
    bank.extend(dict(label='protected_core_template',term_names=[name],active_indices=[0]) for name in requested)
    chosen,audit=select_sparse(dict(result,candidate_bank=bank),train,validation,reconstruct,seed,backward_deletion=backward_deletion)
    audit['core_guard']=dict(model_independent=True,requested=requested,
        present=[name for name in requested if name in audit['eligible_terms']],
        scope='Nonzero reconstructable core columns remain eligible alongside neural proposals; no performance guarantee')
    chosen['sparse_selection']=audit
    return chosen,audit
