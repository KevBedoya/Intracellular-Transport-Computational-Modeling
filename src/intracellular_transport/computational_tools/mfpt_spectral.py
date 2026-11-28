"""MFPT from the solver's one-step operator, without time-stepping.

The time-stepper (mfpt_comp_functions) accumulates, at every step k,

    MFPT += J_k * k * dT^2,

with J_k the net current out of the last ring of patches, computed from the
state x_k before it is advanced. The scheme is linear and time-invariant,
x_{k+1} = P x_k, and J_k is a linear functional of x_k, J_k = c . x_k, so

    MFPT(K) = dT^2 sum_{k=0}^{K-1} k c . P^k x_0 = dT^2 c . H_K x_0,
    H_K = sum_{k<K} k P^k.

``comp_mfpt_by_time`` sums K = floor(T / dT) terms. ``comp_mfpt_by_mass_loss``
stops after the first step k* whose mass M(x_{k*}) is at or below the threshold,
so it sums K = k* + 1 terms and reports the simulated time (k* + 1) dT.

Two evaluations of that sum are given, both on the symmetry-reduced operator of
mass_analysis_modal (same P_s, same orbit basis, same initial state):

  * ``MFPTEngine`` (power form): exact powers of P_s. With m = 2^i and row
    vectors g_m = c G_m, h_m = c H_m (G_m = sum_{k<m} P^k),

        g_{2m} = g_m + g_m P^m,
        h_{2m} = h_m + (h_m + m g_m) P^m,

    and a block of m steps starting at step K0 adds (K0 g_m + h_m) . P^{K0} x_0.
    P_s, x_0 and c are entrywise nonnegative (checked), so every sum is of
    nonnegative terms: nothing cancels, whatever cond(V) is. This is the
    time-stepper's own arithmetic regrouped, as in the power engine of the
    2026-11-08 study, and it costs about 2 log2 K matrix products.
    The mass threshold step k* comes from a binary search on M(k) = w . P^k x_0,
    which is nonincreasing when w P_s <= w entrywise (checked).

  * ``modal_*`` (eigen form): the modal expansion of mass_analysis_modal applied
    to J instead of M. With P_s = V diag(beta) V^-1, J_k = sum_n c_n beta_n^k and

        sum_{k<K} k beta^k = beta [(1 - beta^K) - K beta^(K-1) delta] / delta^2,

    delta = 1 - beta = -dT mu, taken from the eigenvalue mu of L_s so slow modes
    keep their relative precision. Its round-off grows as eps * cond(V), so it is
    only usable where the modal mass analysis is (not at 96x96, v = 1000).
"""
import time

import numpy as np
import scipy.linalg as la

from . import numerical_tools as num
from . import mass_analysis_modal as mam

MASS_MONOTONE_TOL = 1e-12       # allowed max of (w P_s - w) / w, relative


def _flux_weights(op, labels):
    """c_s: the net current out J(x) = c . x on the orbit basis, from the solver's stepper."""
    L = op.L
    r = int(labels.max()) + 1
    size = np.bincount(labels, minlength=r).astype(np.float64)
    scale = 1.0 / np.sqrt(size)
    members = np.argsort(labels, kind="stable")
    starts = np.concatenate([[0], np.cumsum(size.astype(np.int64))])
    c = np.empty(r)
    q = np.zeros(L.n)
    for o in range(r):
        idx = members[starts[o]:starts[o + 1]]
        q[idx] = scale[o]
        central_patch, D_LAYER, A_LAYER = L.unpack(q)
        c[o] = num.comp_DL_AL_kp1_2step(L.ry, L.rg, op.d_map, D_LAYER, central_patch, A_LAYER,
                                        L.N_LIST, op.dRad, op.dThe, op.dT, op.a, op.b,
                                        op.v, op.d_tube)
        q[idx] = 0.0
    return c


class MFPTEngine:
    """MFPT of one parameter point, by time or by mass retained, from powers of P_s.

    Arguments as for the time-stepper's MFPT drivers; ``v_param`` is the physical
    velocity (not negated), ``switch_param_a``/``switch_param_b`` are a and b.
    """

    def __init__(self, rg_param, ry_param, switch_param_a, switch_param_b, v_param, N_LIST,
                 d_tube=0.0, domain_radius=1.0, D=1.0, center_init_cond=True, m_init=0, n_init=0,
                 use_symmetry=True):
        t0 = time.perf_counter()
        self.rg, self.ry, self.domain_radius, self.D = rg_param, ry_param, domain_radius, D
        layout = mam._Layout(rg_param, ry_param, np.sort(np.asarray(N_LIST, dtype=np.int64)))
        op = mam._Operator(layout, switch_param_a, switch_param_b, v_param, d_tube,
                           domain_radius, D)
        x0 = mam.initial_state(layout, center_init_cond, m_init, n_init, domain_radius)
        labels = (mam.symmetry_orbits(layout, op.d_map, center_init_cond, n_init) if use_symmetry
                  else np.arange(layout.n))
        P, wD, wA, xs, resid = mam.build_reduced_operator(op, x0, labels)
        if resid > mam.INVARIANCE_TOL:
            labels = np.arange(layout.n)
            P, wD, wA, xs, resid = mam.build_reduced_operator(op, x0, labels)
        c = _flux_weights(op, labels)
        for name, arr in (("P_s", P), ("x_0", xs), ("c", c), ("w", wD + wA)):
            if arr.min() < 0:
                raise RuntimeError(f"{name} has negative entries; the power form would cancel")
        self.P, self.w, self.c, self.x0 = P, wD + wA, c, xs
        self.dT = op.dT
        self.n_state, self.n_reduced = layout.n, P.shape[0]
        self.invariance_residual = resid
        # M(P x) <= M(x) for every x >= 0 iff w P <= w entrywise
        self.mass_growth = float(np.max((self.w @ P - self.w) / np.where(self.w > 0, self.w, 1.0)))
        self._pow = [P]                       # P^(2^i)
        self._modal = None
        self.wall_build = time.perf_counter() - t0

    # ---- power form ----------------------------------------------------------------

    def _power(self, i):
        while len(self._pow) <= i:
            self._pow.append(self._pow[-1] @ self._pow[-1])
        return self._pow[i]

    def mass_at_step(self, k):
        """M(x_k) by binary powers of P_s."""
        y, i = self.x0, 0
        k = int(k)
        while k:
            if k & 1:
                y = self._power(i) @ y
            k >>= 1
            i += 1
        return float(self.w @ y)

    def mfpt_steps(self, K):
        """(dT^2 sum_{k<K} k J_k, dT sum_{k<K} J_k): the MFPT and the mass carried out by J."""
        K = int(K)
        g, h = self.c.copy(), np.zeros_like(self.c)
        y, K0, m, i = self.x0, 0, 1, 0
        acc1 = acc0 = 0.0
        rem = K
        while rem:
            if rem & 1:
                acc1 += (K0 * g + h) @ y
                acc0 += g @ y
                y = self._power(i) @ y
                K0 += m
            rem >>= 1
            if rem:
                Pm = self._power(i)
                h = h + (h + m * g) @ Pm
                g = g + g @ Pm
                m *= 2
                i += 1
        return acc1 * self.dT ** 2, acc0 * self.dT

    def first_step_at_or_below(self, threshold):
        """k*: the first step with M(x_k) <= threshold (M nonincreasing in k)."""
        if self.w @ self.x0 <= threshold:
            return 0
        if self.mass_growth > MASS_MONOTONE_TOL:
            raise RuntimeError(f"w P_s exceeds w by {self.mass_growth:.1e}; M(k) may not be monotone")
        # doubling: lo = 2^i with M(lo) > threshold >= M(2 lo)
        y = self.P @ self.x0
        if self.w @ y <= threshold:
            return 1
        lo, i = 1, 0
        while True:
            yc = self._power(i) @ y                  # x at step 2 lo
            if self.w @ yc <= threshold:
                break
            y, lo, i = yc, 2 * lo, i + 1
            if i > 62:
                raise RuntimeError("mass never reaches the threshold")
        # the largest k in [lo, 2 lo) with M(k) > threshold, adding bits i-1 .. 0
        k = lo
        for j in range(i - 1, -1, -1):
            yc = self._power(j) @ y
            if self.w @ yc > threshold:
                y, k = yc, k + (1 << j)
        return k + 1

    def mfpt_by_time(self, T_param):
        """comp_mfpt_by_time: the sum over k < K = floor(T / dT)."""
        K = num.compute_K(self.rg, self.ry, T_param, self.domain_radius, self.D)
        mfpt, out = self.mfpt_steps(K)
        return dict(mfpt=mfpt, K=K, mass_out_by_flux=out, mass_at_K=self.mass_at_step(K))

    def mfpt_by_mass(self, mass_retention_threshold=0.01):
        """comp_mfpt_by_mass_loss: the sum over k <= k*, and sim_time = (k* + 1) dT."""
        ks = self.first_step_at_or_below(mass_retention_threshold)
        mfpt, out = self.mfpt_steps(ks + 1)
        return dict(mfpt=mfpt, sim_time=(ks + 1) * self.dT, k_star=ks,
                    mass_at_k_star=self.mass_at_step(ks),
                    mass_at_k_star_minus_1=self.mass_at_step(ks - 1) if ks else float("nan"),
                    mass_out_by_flux=out)

    # ---- eigen form ----------------------------------------------------------------

    def modal(self):
        """Eigenmodes of L_s = (P_s - I) / dT and the amplitudes of J and M (cached)."""
        if self._modal is None:
            t0 = time.perf_counter()
            n, dT = self.n_reduced, self.dT
            mu, V = la.eig((self.P - np.eye(n)) / dT)
            coef = la.solve(V, self.x0.astype(complex))
            keep = 1 + dT * mu != 0
            mu = mu[keep].astype(complex)
            self._modal = dict(
                log_beta=np.log1p(dT * mu), delta=-dT * mu,
                amp_J=((self.c @ V) * coef)[keep], amp_M=((self.w @ V) * coef)[keep],
                cond_V=float(np.linalg.cond(V)), wall_eig=time.perf_counter() - t0)
        return self._modal

    def modal_mass_at_step(self, k):
        md = self.modal()
        return float(np.sum(md["amp_M"] * np.exp(k * md["log_beta"])).real)

    def modal_mfpt_steps(self, K):
        """dT^2 sum_n c_n sum_{k<K} k beta_n^k, in closed form."""
        md = self.modal()
        lb, d = md["log_beta"], md["delta"]
        S = np.exp(lb) * (-np.expm1(K * lb) - K * np.exp((K - 1) * lb) * d) / d ** 2
        return float(np.sum(md["amp_J"] * S).real) * self.dT ** 2

    def modal_first_step_at_or_below(self, threshold):
        """k* from the modal M(k), by doubling then bisection on the integers."""
        if self.modal_mass_at_step(0) <= threshold:
            return 0
        lo, hi = 0, 1
        while self.modal_mass_at_step(hi) > threshold:
            lo, hi = hi, 2 * hi
            if hi > 1 << 62:
                raise RuntimeError("modal mass never reaches the threshold")
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.modal_mass_at_step(mid) > threshold:
                lo = mid
            else:
                hi = mid
        return hi

    def modal_mfpt_by_time(self, T_param):
        K = num.compute_K(self.rg, self.ry, T_param, self.domain_radius, self.D)
        return dict(mfpt=self.modal_mfpt_steps(K), K=K)

    def modal_mfpt_by_mass(self, mass_retention_threshold=0.01):
        ks = self.modal_first_step_at_or_below(mass_retention_threshold)
        return dict(mfpt=self.modal_mfpt_steps(ks + 1), sim_time=(ks + 1) * self.dT, k_star=ks)
