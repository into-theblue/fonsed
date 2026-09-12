"""
Baselines for FONSED comparison
===============================
Provides standardized baseline methods for fair comparison with FONSED.

Available baselines:
- SINDy: Standard SINDy (Brunton et al. 2016)
- E-SINDy: Ensembled SINDy with bootstrap (Fasel et al. 2022)
- TP-SINDy: Two-Phase Sparse Identification (Gao & Yan 2022)

Each baseline supports two feature libraries:
- 'polynomial': Standard polynomial library [1, x, x², x³, L, L², L³, xL, ...]
- 'network': Network-aware library [L, L_s, L_eps, L_w_deff, L_w_ra, ...]

Usage:
    from baselines.sindy import SINDyBaseline
    from baselines.esindy import ESINDyBaseline
    from baselines.tpsindy_baseline import TPSindyBaseline

    # Use polynomial library (fair comparison)
    sindy = SINDyBaseline(library_type='polynomial')
    result = sindy.discover(x, dx_dt, ops)

    # Use network library (same features as FONSED)
    sindy = SINDyBaseline(library_type='network')
    result = sindy.discover(x, dx_dt, ops, adj_matrix, sign_matrix, real_epsilon)
"""

from baselines.sindy import SINDyBaseline
from baselines.esindy import ESINDyBaseline
from baselines.tpsindy_baseline import TPSindyBaseline

__all__ = ['SINDyBaseline', 'ESINDyBaseline', 'TPSindyBaseline']