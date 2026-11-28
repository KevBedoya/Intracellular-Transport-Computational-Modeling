"""The spectral MFPT must reproduce the time-stepper's MFPT drivers.

computational_tools.mfpt_spectral evaluates the time-stepper's sum
dT^2 sum_k k J_k from powers of the solver's own one-step operator (power form)
or from its eigenmodes (eigen form), so both differ from the time-stepper only
by round-off. These tests run them against mfpt_comp_functions on small grids --
by time and by mass retained, centred and off-centre seeds, unequal switch
rates, asymmetric tubes and a nonzero d_tube -- and require the MFPT to agree to
1e-9 relative and the stopping step of the mass basis to agree exactly.

Run directly (``python tests/test_mfpt_spectral.py``) or under pytest.
"""
import os
import sys
import warnings

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SRC = os.path.join(_ROOT, "src")
_PKG = os.path.join(_SRC, "intracellular_transport")
for _p in (_PKG, _SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from computational_tools import mfpt_comp_functions as mc     # noqa: E402
from computational_tools import mfpt_spectral as ms           # noqa: E402
from computational_tools import supplements as sup            # noqa: E402

TOL = 1e-9
THRESHOLD = 0.01


def _stepper(G, a, b, v, N_LIST, T=None, d_tube=0.0, center_init_cond=True, m_init=0, n_init=0):
    D_LAYER, A_LAYER = sup.initialize_layers(G, G)
    NL = np.array(sorted(N_LIST), dtype=np.int64)
    if T is None:
        return mc.comp_mfpt_by_mass_loss(G, G, a, b, v, NL, D_LAYER, A_LAYER, 10 ** 15, 1.0, 1.0,
                                         THRESHOLD, d_tube, center_init_cond, m_init, n_init)
    return mc.comp_mfpt_by_time(G, G, a, b, v, NL, D_LAYER, A_LAYER, T, 10 ** 15, 1.0, 1.0,
                                d_tube, center_init_cond, m_init, n_init)


def _check(G, a, b, v, N_LIST, T=0.2, eigen=True, **kw):
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # Accelerate matmul warnings
    e = ms.MFPTEngine(G, G, a, b, v, N_LIST, **kw)
    assert e.invariance_residual < 1e-12

    mfpt, sim_time = _stepper(G, a, b, v, N_LIST, **kw)
    pm = e.mfpt_by_mass(THRESHOLD)
    assert abs(pm["mfpt"] / mfpt - 1) < TOL, (pm["mfpt"], mfpt)
    assert pm["sim_time"] == sim_time
    assert pm["mass_at_k_star"] <= THRESHOLD < pm["mass_at_k_star_minus_1"]

    mfpt_T = _stepper(G, a, b, v, N_LIST, T=T, **kw)
    pt = e.mfpt_by_time(T)
    assert abs(pt["mfpt"] / mfpt_T - 1) < TOL, (pt["mfpt"], mfpt_T)

    if eigen:
        em, et = e.modal_mfpt_by_mass(THRESHOLD), e.modal_mfpt_by_time(T)
        assert em["k_star"] == pm["k_star"]
        assert abs(em["mfpt"] / mfpt - 1) < TOL, (em["mfpt"], mfpt)
        assert abs(et["mfpt"] / mfpt_T - 1) < TOL, (et["mfpt"], mfpt_T)
    return e


def test_centred_symmetric_tubes():
    e = _check(16, 1.0, 1.0, 1.0, [0, 4, 8, 12])
    assert e.n_reduced < e.n_state // 4


def test_unequal_switch_rates():
    _check(16, 10.0, 0.1, 2.0, [0, 4, 8, 12])
    _check(16, 0.1, 100.0, 1.0, [0, 2, 4, 6, 8, 10, 12, 14])


def test_fast_advection_power_form():
    # v = 1000: the eigenvectors are nearly dependent, so only the power form is held to TOL
    _check(16, 100.0, 0.1, 1000.0, [0, 2, 4, 6, 8, 10, 12, 14], eigen=False)


def test_asymmetric_tubes():
    _check(12, 1.0, 10.0, 1.0, [0, 5])


def test_off_centre_seed():
    _check(16, 1.0, 1.0, 1.0, [0, 4, 8, 12], center_init_cond=False, m_init=3, n_init=2)


def test_extraction_region():
    _check(16, 1.0, 1.0, 1.0, [0, 8], d_tube=0.05)


def test_mfpt_steps_is_the_sum():
    """mfpt_steps against the sum dT^2 sum k c . P^k x0 taken one step at a time."""
    e = ms.MFPTEngine(12, 12, 1.0, 10.0, 5.0, [0, 3, 6, 9])
    K = 1237
    x, acc, out = e.x0.copy(), 0.0, 0.0
    for k in range(K):
        acc += k * (e.c @ x)
        out += e.c @ x
        x = e.P @ x
    mfpt, mass_out = e.mfpt_steps(K)
    assert abs(mfpt / (acc * e.dT ** 2) - 1) < 1e-12
    assert abs(mass_out / (out * e.dT) - 1) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
