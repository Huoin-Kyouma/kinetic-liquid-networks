"""Closures for the anisotropy chi in uniaxial conformal flow (JAX).

Every model evolves the energy with the *exact* conservation law

    d ln eps / dt = -(4/3) theta - 2 sigma chi

and differs only in how chi (the non-equilibrium stress) is evolved. tau_R is
computed from the model's own eps (T = eps^1/4), so closure errors feed back
into the temperature, as in a real hydro code.

Models (in increasing physics content):
    GRU       discrete recurrent baseline
    NODE      generic neural ODE, raw inputs (sigma, theta, 1/tau_R)
    LTC       Hasani et al. liquid time-constant cell, raw inputs, learned tau (off-the-shelf LNN)
    NODE-K    neural ODE in kinetic units: dh/dt = MLP(h, tau_R sigma, tau_R theta)/tau_R
    LTC-K     LTC cell whose time constants are kappa_i * tau_R (physical clock)
    KLTC      kinetic liquid network (this work):
                  dh/dt = -h/(kappa tau_R) + sigma [c + W h + 2 h_0 h + N(h)]
              = the structure of the RTA moment hierarchy; synapses gated linearly by sigma
    KLTC-lin  same without the MLP N (a learned truncated moment hierarchy)
Hydro baselines (no training): NS, MIS, DNMR.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

ETA_S = 0.2
DS = 0.04
import os as _os
RS_TABLE = np.load(_os.path.join(_os.path.dirname(__file__), "rs_table.npy"))   # cols: g_2/10..g_12/10 vs chi
ETA_FUNCS = {
    "const": lambda T: ETA_S,
    "T": lambda T: 0.12 + 0.15 * jnp.log(T) ** 2,   # matches kinetic.eta_s_T
}


# ---------------------------------------------------------------- helpers
def mlp_init(key, sizes, zero_last=False, scale=1.0):
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        W = jax.random.normal(k, (a, b)) * scale / np.sqrt(a)
        if zero_last and i == len(sizes) - 2:
            W = jnp.zeros((a, b))
        params.append((W, jnp.zeros(b)))
    return params


def mlp_apply(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = params[-1]
    return x @ W + b


def enc_init(key, n):
    return mlp_init(key, [1, 16, n - 1]) if n > 1 else []


def enc_apply(p, chi0, n):
    c = chi0[:, None]
    if n == 1:
        return c
    return jnp.concatenate([c, mlp_apply(p, 4 * c)], 1)


@dataclass
class Model:
    name: str
    n: int
    init: Callable            # key -> params
    init_state: Callable      # (params, chi0) -> h
    dh: Callable = None       # (params, h, sig, th, tauR) -> dh/dt
    step: Callable = None     # discrete: (params, h, x) -> h
    readout: Callable = staticmethod(lambda p, h: h[:, 0])
    kind: str = "ode"         # ode | discrete | algebraic | fixed
    reg: Callable = staticmethod(lambda p: 0.0)
    use_g0: bool = False      # initial state from the known initial moments g_2..g_12 (if the batch has them)
    use_mw: bool = False      # initial state from multi-weight moments mw0 (B, 4, 4) (if the batch has them)


# ---------------------------------------------------------------- hydro
def hydro(kind):
    """MIS, DNMR and third-order (TOH) hydrodynamics for a uniaxial flow, written in chi and sigma.
    TOH: Jaiswal's third-order RTA equation, d pi/d tau = -pi/tau_pi + (4/3) beta_pi/tau - lambda pi/tau
    - chi_J pi^2/(beta_pi tau), lambda = 38/21, chi_J = 72/245, beta_pi = 4P/5, with 1/tau -> 3 sigma/2;
    relative to DNMR this adds (108/49) sigma chi^2."""
    lam = {"MIS": 0.0, "DNMR": 5.0 / 7.0, "TOH": 5.0 / 7.0}[kind]
    quad = 2.0 + (108.0 / 49.0 if kind == "TOH" else 0.0)

    def dh(p, h, sig, th, tauR):
        chi = h[:, :1]
        return -chi / tauR[:, None] + sig[:, None] * (-0.4 - lam * chi + quad * chi**2)

    return Model(kind, 1, lambda k: {}, lambda p, c: c[:, None], dh=dh, kind="fixed")


def navier_stokes():
    m = Model("NS", 0, lambda k: {}, lambda p, c: c[:, None], kind="algebraic")
    m.chi = lambda sig, tauR: -0.4 * tauR * sig
    return m


def ahydro():
    """Anisotropic-hydro-type closure: the exact l=2 moment equation of the hierarchy,
    closed by evaluating the next moment g_4 on the Romatschke-Strickland family that
    has the same chi (the RS ansatz underlying anisotropic hydrodynamics)."""
    from .kinetic import Hierarchy
    M = Hierarchy(4).M
    chi_t = jnp.asarray(RS_TABLE[:, 0])
    h4_t = jnp.asarray(RS_TABLE[:, 1])

    def dh(p, h, sig, th, tauR):
        chi = h[:, :1]
        h4 = jnp.interp(chi, chi_t, h4_t)
        drive = M[1, 0] / 10 + M[1, 1] * chi + M[1, 2] * h4 + 2 * chi**2
        return -chi / tauR[:, None] + sig[:, None] * drive

    return Model("aHydro", 1, lambda k: {}, lambda p, c: c[:, None], dh=dh, kind="fixed")


# ---------------------------------------------------------------- learned
def kltc(n=3, nonlinear=True, width=32):
    def init(key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        p = dict(enc=enc_init(k1, n), log_kappa=jnp.zeros(n),
                 c=0.1 * jax.random.normal(k2, (n,)), W=0.1 * jax.random.normal(k3, (n, n)))
        if nonlinear:
            p["N"] = mlp_init(k4, [n, width, width, n], zero_last=True)
        return p

    def dh(p, h, sig, th, tauR):
        drive = p["c"] + h @ p["W"].T + 2 * h[:, :1] * h
        if nonlinear:
            drive = drive + mlp_apply(p["N"], 4 * h)
        leak = h / (jnp.exp(p["log_kappa"]) * tauR[:, None])
        return -leak + sig[:, None] * drive

    return Model("KLTC" if nonlinear else "KLTC-lin", n, init,
                 lambda p, c: enc_apply(p["enc"], c, n), dh=dh)


def kltc_phys(n=3, width=32, l2=1e-3, mlp=True, fix=""):
    """KLTC with physics initialisation: (c, W) start at the exact truncated moment
    hierarchy (geometry only - no collision-kernel information), kappa = 1, N = 0,
    and the first dropped moment is closed on the Romatschke-Strickland family, so at
    initialisation n=1 *is* aHydro and n>1 is a higher-order RS-closed hierarchy;
    hidden initial state from the RS family (+ learned zero-initialised correction);
    L2 penalty keeps the learned nonlinearity N small off the training manifold."""
    from .kinetic import Hierarchy
    Mfull = Hierarchy(n + 2).M
    M = Mfull[: n + 1, : n + 1]
    m_close = float(Mfull[n, n + 1])          # coupling of the last neuron to the first dropped moment
    rs = jnp.asarray(RS_TABLE)
    c_ex, W_ex = jnp.asarray(M[1:, 0] / 10), jnp.asarray(M[1:, 1:])

    def init(key):
        k1, k2 = jax.random.split(key)
        p = dict(log_kappa=jnp.zeros(n))
        if "c" not in fix:
            p["c"] = c_ex
        if "W" not in fix:
            p["W"] = W_ex
        if mlp:
            if n > 1:
                p["enc"] = mlp_init(k1, [1, 16, n - 1], zero_last=True)
            p["N"] = mlp_init(k2, [n, width, width, n], zero_last=True)
        return p

    def init_state(p, x):
        if x.ndim == 2:                       # known initial moments (g_2.., /10)
            return x[:, :n]
        c = x[:, None]
        if n == 1:
            return c
        base = jnp.stack([jnp.interp(x, rs[:, 0], rs[:, k]) for k in range(1, n)], 1)
        if mlp and "enc" in p:
            base = base + mlp_apply(p["enc"], 4 * c)
        return jnp.concatenate([c, base], 1)

    def dh(p, h, sig, th, tauR):
        closure = m_close * jnp.interp(h[:, 0], rs[:, 0], rs[:, n])      # RS (aHydro) closure
        c = p.get("c", c_ex)
        W = p.get("W", W_ex)
        drive = c + h @ W.T + 2 * h[:, :1] * h
        if mlp:
            drive = drive + mlp_apply(p["N"], 4 * h)
        drive = drive.at[:, n - 1].add(closure)
        return -h / (jnp.exp(p["log_kappa"]) * tauR[:, None]) + sig[:, None] * drive

    def reg(p):
        return l2 * sum(jnp.sum(W**2) for W, _ in p["N"]) if mlp else 0.0

    tag = ("KLTC-phys" if mlp else "KLTC-phys-lin") + (f"-fix{fix}" if fix else "")
    m = Model(tag, n, init, init_state, dh=dh, reg=reg, use_g0=True)
    m.source = lambda p: p.get("c", c_ex)
    return m


def kltc_coll(n=3, width=32, l2=1e-4, nonlinear=True, sym=False, fix=""):
    """KLTC with a learned *collision network* (for kernels that are not harmonic-diagonal).

    Boltzmann = free streaming (sigma-gated, known kinematics) + collisions (sigma-independent):
        dh/dt = sigma [c + W h + 2 h_0 h + RS closure]  -  (1/tau_R) [ K h + N_c(h) - N_c(0) ]
    K (full matrix, init = identity) learns mode coupling; N_c learns nonlinear collisions
    (a state-dependent conductance - the LTC 'f(x)'), constrained to vanish at equilibrium h=0.
    Physics initialisation: at init this is exactly the RS-closed hierarchy (RSH).

    sym=True (KLTC-C-sym): K = L L^T with L lower triangular, i.e. a symmetric positive semidefinite
    collision matrix (Onsager reciprocity + H-theorem for the linearised operator). Because the shear
    impulse excites only the readout neuron, the static shear kernel G(t) = -0.4 e_0^T exp(-K t/tau_R) e_0
    is then completely monotone, as it is for the exact linearised Boltzmann operator."""
    from .kinetic import Hierarchy
    Mfull = Hierarchy(n + 2).M
    M = Mfull[: n + 1, : n + 1]
    m_close = float(Mfull[n, n + 1])
    rs = jnp.asarray(RS_TABLE)
    tril = jnp.tril(jnp.ones((n, n)))

    def kmat(p):
        if sym:
            Lm = p["L"] * tril
            return Lm @ Lm.T
        return p["K"]

    c_ex, W_ex = jnp.asarray(M[1:, 0] / 10), jnp.asarray(M[1:, 1:])

    def init(key):
        p = {}
        if "c" not in fix:
            p["c"] = c_ex
        if "W" not in fix:
            p["W"] = W_ex
        if sym:
            p["L"] = jnp.eye(n)
        else:
            p["K"] = jnp.eye(n)
        if nonlinear:
            p["Nc"] = mlp_init(key, [n, width, width, n], zero_last=True)
        return p

    def init_state(p, x):
        if x.ndim == 2:
            if x.shape[1] >= n:
                return x[:, :n]
            extra = jnp.stack([jnp.interp(x[:, 0], rs[:, 0], rs[:, k]) for k in range(x.shape[1], n)], 1)
            return jnp.concatenate([x, extra], 1)       # pad unknown higher moments from the RS family
        if n == 1:
            return x[:, None]
        base = jnp.stack([jnp.interp(x, rs[:, 0], rs[:, k]) for k in range(1, n)], 1)
        return jnp.concatenate([x[:, None], base], 1)

    def dh(p, h, sig, th, tauR):
        closure = m_close * jnp.interp(h[:, 0], rs[:, 0], rs[:, n])
        c = p.get("c", c_ex)
        W = p.get("W", W_ex)
        drive = (c + h @ W.T + 2 * h[:, :1] * h).at[:, n - 1].add(closure)
        coll = h @ kmat(p).T
        if nonlinear:
            coll = coll + mlp_apply(p["Nc"], 4 * h) - mlp_apply(p["Nc"], jnp.zeros_like(h))
        return sig[:, None] * drive - coll / tauR[:, None]

    def reg(p):
        return l2 * sum(jnp.sum(W**2) for W, _ in p["Nc"]) if nonlinear else 0.0

    m = Model(("KLTC-C" if nonlinear else "KLTC-C-lin") + ("-sym" if sym else "") + (f"-fix{fix}" if fix else ""),
              n, init, init_state, dh=dh, reg=reg, use_g0=True)
    m.kmat = kmat
    m.source = lambda p: p.get("c", c_ex)
    return m


MW_STORED = (2, 3, 4, 5)       # weights stored in mw0, rows of [r_k, g2/10, g4/10, g6/10]


def kltc_mw(weights=(3, 4, 5), n_ang=3, learn_drive=True, nonlinear=False, width=32, l2=1e-4,
            rot=False, learn_kin=True, psd=False, gram=False, chem_gate="none", fix_c=False):
    """Multi-weight kinetic liquid network.

    Neurons: energy block h_3 = (g^(3)_2, .., g^(3)_{2n})/10 (h_0 = chi), then for every other weight k
    a 'chemistry' neuron r_k = ln(F_k0/F_k0^BE(T)) and angular neurons g^(k)_l/10.
    Free streaming (sigma-gated) is block-diagonal in k with the exact kinematic matrices M^(k)
    (optionally learnable, initialised exactly) and an RS closure of each block's last angular neuron;
    the r_k drive is exact kinematics.

    When gram=True (implies rot=True, psd=True): each harmonic block l >= 2 is parameterised in the
    exact Bose-Einstein equilibrium Gram metric G as K_l = G^{1/2} (L_l L_l^T) G^{-1/2} with L_l
    lower triangular (and K_0 in the energy-conserving Schur-complement metric G_0). This guarantees
    SO(3) rotational invariance, Onsager reciprocity, H-theorem dissipation, and exact complete
    monotonicity of the multi-weight shear linear-response kernel. Optional SO(3)-invariant chemistry
    gating (chem_gate='scalar' or 'mode') multiplicatively modulates K_l(r) by the l=0 scalar neurons
    r_k while preserving exact isotropic fixed points (g_l = 0 => dg_l/dt = 0) and exact equilibrium
    Gram-PSD linear response at r = 0."""
    from .multiweight import be_gram, be_gram_chem, kin_matrix, rs_table
    assert 3 in weights and n_ang <= 3
    if gram:
        rot = True
        psd = True
    others = [k for k in weights if k != 3]
    blocks = [(3, 0, False)]                 # (k, start index, has r)
    idx = n_ang
    for k in others:
        blocks.append((k, idx, True))
        idx += 1 + n_ang
    N = idx
    Ms = {k: kin_matrix(k, n_ang + 2) for k in weights}
    tabs = {k: jnp.asarray(rs_table(k)) for k in weights}

    # neuron index of (weight k, harmonic l) ; l = 0 is the r_k neuron
    pos = {}
    for k, st, hr in blocks:
        a = st + (1 if hr else 0)
        if hr:
            pos[(k, 0)] = st
        for j in range(n_ang):
            pos[(k, 2 * (j + 1))] = a + j
    harmonics = sorted({l for (_, l) in pos})
    groups = {l: [pos[(k, l)] for k in weights if (k, l) in pos] for l in harmonics}
    r_ids = jnp.asarray(groups.get(0, []), dtype=jnp.int32)
    n_r = len(groups.get(0, []))
    kin_fixed = {k: (jnp.asarray(Ms[k][1:n_ang + 1, 0] / 10), jnp.asarray(Ms[k][1:n_ang + 1, 1:n_ang + 1]))
                 for k in weights}

    # Gram metric factors for each harmonic group (when gram=True)
    trils = {l: jnp.tril(jnp.ones((len(ids), len(ids)))) for l, ids in groups.items()}
    gram_mats = {}
    if gram:
        _, Gh, Gih, _ = be_gram(weights)
        _, G0h, G0ih = be_gram_chem(weights) if n_r > 0 else (None, None, None)
        for l, ids in groups.items():
            if l == 0:
                gram_mats[l] = (jnp.asarray(G0h), jnp.asarray(G0ih))
            else:
                gram_mats[l] = (jnp.asarray(Gh), jnp.asarray(Gih))

    def init(key):
        p = {}
        if learn_kin:
            for k, st, hr in blocks:
                ck, Wk = kin_fixed[k]
                if not fix_c:
                    p[f"c{k}"] = ck
                p[f"W{k}"] = Wk
        if gram:
            for l, ids in groups.items():
                p[f"L{l}"] = jnp.eye(len(ids))
                if l > 0 and n_r > 0:
                    if chem_gate == "scalar":
                        p[f"vg{l}"] = jnp.zeros((n_r,))
                    elif chem_gate == "mode":
                        p[f"Vg{l}"] = jnp.zeros((len(ids), n_r))
        elif rot:
            # rotation invariance: collisions couple weights only within the same harmonic l
            for l, ids in groups.items():
                if psd:   # K_l = A A^T (dissipative, H-theorem); A initialised so that K_l = I (l>0), 0.1^2 I (l=0)
                    p[f"A{l}"] = jnp.eye(len(ids)) * (0.1 if l == 0 else 1.0)
                else:
                    p[f"K{l}"] = jnp.eye(len(ids)) * (0.0 if l == 0 else 1.0)
        else:
            Kd = np.zeros(N)
            for k, st, hr in blocks:
                a = st + (1 if hr else 0)
                Kd[a:a + n_ang] = 1.0
            p["K"] = jnp.asarray(np.diag(Kd))
        if nonlinear:
            p["Nc"] = mlp_init(key, [N, width, width, N], zero_last=True)
        return p

    def kmat(p):
        """Equilibrium (r = 0) linearised collision matrix K."""
        if not rot:
            return p["K"]
        K = jnp.zeros((N, N))
        for l, ids in groups.items():
            ix = jnp.asarray(ids)
            if gram:
                Lm = p[f"L{l}"] * trils[l]
                Gh, Gih = gram_mats[l]
                Kl = Gh @ (Lm @ Lm.T) @ Gih
            else:
                Kl = p[f"A{l}"] @ p[f"A{l}"].T if psd else p[f"K{l}"]
            K = K.at[ix[:, None], ix[None, :]].set(Kl)
        return K

    def apply_coll(p, h):
        if gram and chem_gate != "none" and n_r > 0:
            r = h[:, r_ids]                           # (B, n_r) SO(3)-invariant chemistry scalars
            out = jnp.zeros_like(h)
            for l, ids in groups.items():
                ix = jnp.asarray(ids)
                x = h[:, ix]
                Lm = p[f"L{l}"] * trils[l]
                Gh, Gih = gram_mats[l]
                u = (x @ Gih.T) @ Lm                  # (B, m) = L_l^T G^{-1/2} x
                if l > 0:
                    if chem_gate == "scalar":
                        sc = jnp.exp(3.0 * jnp.tanh((r @ p[f"vg{l}"]) / 3.0))[:, None]
                    else:
                        sc = jnp.exp(3.0 * jnp.tanh((r @ p[f"Vg{l}"].T) / 3.0))
                    u = u * sc
                y = (u @ Lm.T) @ Gh.T                 # (B, m) = G^{1/2} L_l D(r) L_l^T G^{-1/2} x
                out = out.at[:, ix].set(y)
            return out
        return h @ kmat(p).T

    def init_state(p, x):
        if x.ndim == 3:                       # mw0
            parts = [x[:, MW_STORED.index(3), 1:1 + n_ang]]
            for k in others:
                row = x[:, MW_STORED.index(k)]
                parts.append(row[:, : 1 + n_ang])
            return jnp.concatenate(parts, 1)
        raise ValueError("KLTC-MW needs multi-weight initial moments (mw0) in the batch")

    def dh(p, h, sig, th, tauR):
        chi = h[:, 0]
        outs = []
        for k, st, hr in blocks:
            M = Ms[k]
            a = st + (1 if hr else 0)
            g = h[:, a:a + n_ang]
            close = M[n_ang, n_ang + 1] * jnp.interp(g[:, 0], tabs[k][:, 0], tabs[k][:, n_ang])
            ck = p[f"c{k}"] if (learn_kin and not fix_c) else kin_fixed[k][0]
            Wk = p[f"W{k}"] if learn_kin else kin_fixed[k][1]
            drive = ck + g @ Wk.T - 10 * M[0, 1] * g[:, :1] * g
            drive = drive.at[:, n_ang - 1].add(close)
            if hr:
                outs.append((10 * M[0, 1] * g[:, 0] + 0.5 * (k + 1) * chi)[:, None])
            outs.append(drive)
        fs = sig[:, None] * jnp.concatenate(outs, 1)
        coll = apply_coll(p, h)
        if nonlinear:
            coll = coll + mlp_apply(p["Nc"], 4 * h) - mlp_apply(p["Nc"], jnp.zeros_like(h))
        return fs - coll / tauR[:, None]

    def source(p):
        """Exact linearised free-streaming shear source dh/dsigma at equilibrium h = 0."""
        outs = []
        for k, st, hr in blocks:
            ck = p[f"c{k}"] if (learn_kin and not fix_c) else kin_fixed[k][0]
            if hr:
                outs.append(jnp.zeros((1,)))
            outs.append(ck)
        return jnp.concatenate(outs, 0)

    def reg(p):
        return l2 * sum(jnp.sum(W**2) for W, _ in p["Nc"]) if nonlinear else 0.0

    tag = "KLTC-MW" + ("-nl" if nonlinear else "")
    m = Model(tag, N, init, init_state, dh=dh, reg=reg, use_mw=True)
    m.kmat = kmat
    m.source = source
    tmap = []                                   # (neuron index, mw row, slot) for auxiliary supervision
    for k, st, hr in blocks:
        a = st + (1 if hr else 0)
        if hr:
            tmap.append((st, MW_STORED.index(k), 0))
        for j in range(n_ang):
            tmap.append((a + j, MW_STORED.index(k), 1 + j))
    m.tmap = tmap
    m.weights, m.n_ang = weights, n_ang
    return m


def ml_closure(n=3, width=32):
    """Learned-closure baseline in the spirit of machine-learning moment closures for kinetic
    equations (Han et al. 2019 and follow-ups): the truncated hierarchy keeps the exact kinematics
    and the *known* relaxation-time collision term (r_l = 1); only the closure of the first
    discarded moment is learned, g_{2n+2} = g^RS_{2n+2}(h_0) + MLP(h) (MLP initialised at zero,
    so the untrained model is the RS-closed hierarchy). Collision physics is not learned."""
    from .kinetic import Hierarchy
    Mfull = Hierarchy(n + 2).M
    M = Mfull[: n + 1, : n + 1]
    m_close = float(Mfull[n, n + 1])
    rs = jnp.asarray(RS_TABLE)
    c0, W0 = jnp.asarray(M[1:, 0] / 10), jnp.asarray(M[1:, 1:])

    def init(key):
        return dict(clo=mlp_init(key, [n, width, width, 1], zero_last=True))

    def init_state(p, x):
        if x.ndim == 2:
            return x[:, :n]
        if n == 1:
            return x[:, None]
        base = jnp.stack([jnp.interp(x, rs[:, 0], rs[:, k]) for k in range(1, n)], 1)
        return jnp.concatenate([x[:, None], base], 1)

    def dh(p, h, sig, th, tauR):
        closure = jnp.interp(h[:, 0], rs[:, 0], rs[:, n]) + mlp_apply(p["clo"], 4 * h)[:, 0]
        drive = (c0 + h @ W0.T + 2 * h[:, :1] * h).at[:, n - 1].add(m_close * closure)
        return sig[:, None] * drive - h / tauR[:, None]

    return Model("MLC", n, init, init_state, dh=dh, use_g0=True)


def ltc(n=8, kinetic=False):
    nin = n + (2 if kinetic else 3)

    def init(key):
        k1, k2, k3 = jax.random.split(key, 3)
        return dict(enc=enc_init(k1, n), log_tau=jnp.zeros(n),
                    Wf=mlp_init(k2, [nin, n]), A=0.1 * jax.random.normal(k3, (n,)),
                    scale=jnp.ones(n))

    def dh(p, h, sig, th, tauR):
        if kinetic:
            I = jnp.stack([tauR * sig, tauR * th], 1)
        else:
            I = jnp.stack([sig, th, 1.0 / tauR], 1)
        f = jax.nn.sigmoid(mlp_apply(p["Wf"], jnp.concatenate([4 * h, I], 1))) * jax.nn.softplus(p["scale"])
        out = -(1.0 / jnp.exp(p["log_tau"]) + f) * h + f * p["A"]
        return out / tauR[:, None] if kinetic else out

    return Model("LTC-K" if kinetic else "LTC", n, init, lambda p, c: enc_apply(p["enc"], c, n), dh=dh)


def node(n=8, kinetic=False, width=32, g0=False):
    nin = n + (2 if kinetic else 3)

    def init(key):
        k1, k2 = jax.random.split(key)
        enc = mlp_init(k1, [3, 16, n - 1]) if g0 else enc_init(k1, n)
        return dict(enc=enc, f=mlp_init(k2, [nin, width, width, n], zero_last=True))

    def init_state(p, x):
        if x.ndim == 2:
            return jnp.concatenate([x[:, :1], mlp_apply(p["enc"], 4 * x[:, :3])], 1)
        return enc_apply(p["enc"], x, n)

    def dh(p, h, sig, th, tauR):
        if kinetic:
            I = jnp.stack([tauR * sig, tauR * th], 1)
            return mlp_apply(p["f"], jnp.concatenate([4 * h, I], 1)) / tauR[:, None]
        I = jnp.stack([sig, th, 1.0 / tauR], 1)
        return mlp_apply(p["f"], jnp.concatenate([4 * h, I], 1))

    name = ("NODE-K" if kinetic else "NODE") + ("-g0" if g0 else "")
    return Model(name, n, init, init_state, dh=dh, use_g0=g0)


def node_affine(n=3, width=32):
    """Generic control-affine Neural ODE (ablation baseline):
        dh/dt = sigma * f_theta(h) - (1/tau_R) * [g_phi(h) - g_phi(0)]
    Isolates the effect of control-affinity in sigma + physical clock tau_R without any kinetic
    moment structure, conductance 2 h_0 h, RS closure, or physics initialisation."""
    def init(key):
        k1, k2, k3 = jax.random.split(key, 3)
        return dict(enc=enc_init(k1, n),
                    f=mlp_init(k2, [n, width, width, n], zero_last=True),
                    g=mlp_init(k3, [n, width, width, n], zero_last=True))

    def dh(p, h, sig, th, tauR):
        fs = mlp_apply(p["f"], 4 * h)
        coll = mlp_apply(p["g"], 4 * h) - mlp_apply(p["g"], jnp.zeros_like(h))
        return sig[:, None] * fs - coll / tauR[:, None]

    return Model("NODE-affine", n, init, lambda p, c: enc_apply(p["enc"], c, n), dh=dh)


def gru(n=32, g0=False, inp_mode="asg"):
    """Discrete GRU baseline.
    inp_mode='asg'  : legacy [ds*a*sigma, ds*a*theta, ds*a/tau_R] (note: first two are constant on Bjorken).
    inp_mode='rate' : time-varying raw rates [ds*sigma, ds*theta, ds/tau_R].
    inp_mode='kin'  : time-varying dimensionless kinetic inputs [tau_R*sigma, tau_R*theta, ds*a/tau_R]."""
    def init(key):
        ks = jax.random.split(key, 4)
        return dict(enc=mlp_init(ks[0], [3 if g0 else 1, n]),
                    Wx=jax.random.normal(ks[1], (3, 3 * n)) / np.sqrt(3),
                    Wh=jax.random.normal(ks[2], (n, 3 * n)) / np.sqrt(n),
                    b=jnp.zeros(3 * n), out=mlp_init(ks[3], [n, 1]))

    def step(p, h, x):
        gx = x @ p["Wx"] + p["b"]
        gh = h @ p["Wh"]
        r = jax.nn.sigmoid(gx[:, :n] + gh[:, :n])
        z = jax.nn.sigmoid(gx[:, n:2 * n] + gh[:, n:2 * n])
        c = jnp.tanh(gx[:, 2 * n:] + r * gh[:, 2 * n:])
        return (1 - z) * c + z * h

    def init_state(p, x):
        x = x[:, :3] if x.ndim == 2 else x[:, None]
        return jnp.tanh(mlp_apply(p["enc"], 4 * x))

    base = {"asg": "GRU", "rate": "GRU-rate", "kin": "GRU-K"}[inp_mode]
    m = Model(base + ("-g0" if g0 else ""), n, init, init_state,
              step=step, readout=lambda p, h: 0.25 * mlp_apply(p["out"], h)[:, 0], kind="discrete", use_g0=g0)
    m.inp_mode = inp_mode
    return m


def build(name, n=None):
    if name == "NS":
        return navier_stokes()
    if name == "TOH":
        return hydro("TOH")
    if name in ("MIS", "DNMR"):
        return hydro(name)
    if name == "aHydro":
        return ahydro()
    if name == "KLTC-phys":
        return kltc_phys(n or 3)
    if name.startswith("KLTC-MW"):
        # KLTC-MW[R|RK|GPK|GPCK|GPMK|GPM][-nl]:w345:a3  (weights 3,4,5; 3 angular moments per weight)
        #   R    : rotation-invariant collision matrix (couples weights only within the same harmonic)
        #   RK   : R + exact (fixed) free-streaming kinematics -> only the collision operator is learned
        #   GPK  : Gram-metric Onsager PSD + SO(3) + exact kinematics (no chemistry gating)
        #   GPCK : GPK + SO(3)-invariant scalar chemistry modulation K_l(r)
        #   GPMK : GPK + SO(3)-invariant per-mode chemistry modulation K_l(r)
        #   GPM  : Gram-metric PSD + fixed c_k + learned W_k + per-mode chemistry modulation
        parts = name.split(":")
        head = parts[0]
        w = tuple(int(c) for c in parts[1][1:]) if len(parts) > 1 else (3, 4, 5)
        a = int(parts[2][1:]) if len(parts) > 2 else 3
        sub = head.split("-")[1][2:]                  # suffix after 'MW'
        gram = sub.startswith("GP")
        if gram:
            rot, psd = True, True
            lk = not sub.endswith("K")
            fix_c = True                              # always preserve exact c_k for complete monotonicity
            chem_gate = "mode" if "M" in sub else ("scalar" if "C" in sub else "none")
        else:
            rot = head.startswith("KLTC-MWR")
            lk = not head.startswith("KLTC-MWRK")
            psd = "P" in head.split("-")[1][3:]       # KLTC-MWRP / KLTC-MWRKP: dissipative (PSD) blocks
            fix_c, chem_gate = False, "none"
        m = kltc_mw(w, a, nonlinear=head.endswith("-nl"), rot=rot, learn_kin=lk, psd=psd,
                    gram=gram, chem_gate=chem_gate, fix_c=fix_c)
        m.name = name
        return m
    if name == "MLC":
        return ml_closure(n or 3)
    if name == "KLTC-C":
        return kltc_coll(n or 3)
    if name == "KLTC-C-lin":
        return kltc_coll(n or 3, nonlinear=False)
    if name == "KLTC-C-lin-fixcW":
        return kltc_coll(n or 3, nonlinear=False, fix="cW")
    if name == "KLTC-C-sym":
        return kltc_coll(n or 3, nonlinear=False, sym=True)
    if name == "KLTC-C-sym-fixc":
        return kltc_coll(n or 3, nonlinear=False, sym=True, fix="c")
    if name == "KLTC-C-sym-fixcW":
        return kltc_coll(n or 3, nonlinear=False, sym=True, fix="cW")
    if name == "KLTC-phys-wr":          # weak regularisation of the MLP
        m = kltc_phys(n or 3, l2=1e-6)
        m.name = "KLTC-phys-wr"
        return m
    if name == "KLTC-phys-lin":
        return kltc_phys(n or 3, mlp=False)
    if name == "KLTC-phys-lin-fixcW":
        return kltc_phys(n or 3, mlp=False, fix="cW")
    if name == "GRU-g0":
        return gru(n or 32, g0=True)
    if name == "GRU-rate":
        return gru(n or 32, inp_mode="rate")
    if name == "GRU-K":
        return gru(n or 32, inp_mode="kin")
    if name == "NODE-affine":
        return node_affine(n or 3)
    if name == "NODE-K-g0":
        return node(n or 8, kinetic=True, g0=True)
    if name == "KLTC":
        return kltc(n or 3, True)
    if name == "KLTC-lin":
        return kltc(n or 3, False)
    if name == "LTC":
        return ltc(n or 8, False)
    if name == "LTC-K":
        return ltc(n or 8, True)
    if name == "NODE":
        return node(n or 8, False)
    if name == "NODE-K":
        return node(n or 8, True)
    if name == "GRU":
        return gru(n or 32)
    raise ValueError(name)


def n_params(params) -> int:
    """Number of independent trainable parameters. Lower-triangular Cholesky factors ('L' or 'L0','L2',...)
    are stored as square arrays whose upper triangles are masked out, so those m(m-1)/2 entries are not counted."""
    total = int(sum(np.size(x) for x in jax.tree_util.tree_leaves(params)))
    if isinstance(params, dict):
        for k, v in params.items():
            if k == "L" or (k.startswith("L") and k[1:].isdigit()):
                m = np.shape(v)[0]
                total -= m * (m - 1) // 2
    return total


# ---------------------------------------------------------------- integrator
def simulate(model: Model, params, batch, eta_s="const", ds=DS, return_h=False):
    """RK4 (or discrete) integration of (ln eps, h) on the batch's s-grid.

    batch: chi (B,N), lneps (B,N), a/ath/asg (B,2N-1) on the half grid.
    Returns chi_pred (B,N), lneps_pred (B,N)."""
    a, ath, asg = batch["a"], batch["ath"], batch["asg"]
    chi0, le0 = batch["chi"][:, 0], batch["lneps"][:, 0]
    x0 = batch["g0"] if (model.use_g0 and "g0" in batch) else chi0
    if model.use_mw and "mw0" in batch:
        x0 = batch["mw0"]
    N = batch["chi"].shape[1]
    if isinstance(eta_s, str) and eta_s not in ETA_FUNCS:
        eta_s = float(eta_s)                       # numeric value passed on the command line
    eta = ETA_FUNCS[eta_s] if isinstance(eta_s, str) else (lambda T, v=eta_s: v)

    def tauR_of(le):
        T = jnp.exp(0.25 * le)
        return 5.0 * eta(T) / T
    # per-step rates at the three RK4 nodes, shape (N-1, 3, B, 3)
    R = jnp.stack([a, ath, asg], -1)                    # (B, 2N-1, 3)
    nodes = jnp.stack([R[:, 0:-1:2], R[:, 1::2], R[:, 2::2]], 0)   # (3, B, N-1, 3)
    xs = jnp.transpose(nodes, (2, 0, 1, 3))            # (N-1, 3, B, 3)

    if model.kind == "algebraic":
        def f(le, r):
            chi = model.chi(r[:, 2] / r[:, 0], tauR_of(le))
            return -(4.0 / 3.0) * r[:, 1] - 2 * r[:, 2] * chi

        def body(le, x):
            k1 = f(le, x[0]); k2 = f(le + 0.5 * ds * k1, x[1])
            k3 = f(le + 0.5 * ds * k2, x[1]); k4 = f(le + ds * k3, x[2])
            le = le + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return le, (model.chi(x[2][:, 2] / x[2][:, 0], tauR_of(le)), le)

        _, (chis, les) = jax.lax.scan(body, le0, xs)
    elif model.kind == "discrete":
        h0 = model.init_state(params, x0)
        mode = getattr(model, "inp_mode", "asg")

        def body(carry, x):
            le, h = carry
            r = x[1]
            tR = tauR_of(le)
            if mode == "rate":
                inp = jnp.stack([ds * r[:, 2] / r[:, 0], ds * r[:, 1] / r[:, 0], ds / tR], 1)
            elif mode == "kin":
                inp = jnp.stack([tR * r[:, 2] / r[:, 0], tR * r[:, 1] / r[:, 0], ds * r[:, 0] / tR], 1)
            else:
                inp = jnp.stack([ds * r[:, 2], ds * r[:, 1], ds * r[:, 0] / tR], 1)
            chi_old = model.readout(params, h)
            h = model.step(params, h, inp)
            chi_new = model.readout(params, h)
            le = le + ds * (-(4.0 / 3.0) * r[:, 1] - 2 * r[:, 2] * 0.5 * (chi_old + chi_new))
            return (le, h), (chi_new, le)

        _, (chis, les) = jax.lax.scan(body, (le0, h0), xs)
    else:
        h0 = model.init_state(params, x0)

        def F(le, h, r):
            chi = model.readout(params, h)
            dle = -(4.0 / 3.0) * r[:, 1] - 2 * r[:, 2] * chi
            dh = r[:, :1] * model.dh(params, h, r[:, 2] / r[:, 0], r[:, 1] / r[:, 0], tauR_of(le))
            return dle, dh

        def body(carry, x):
            le, h = carry
            l1, h1 = F(le, h, x[0])
            l2, h2 = F(le + 0.5 * ds * l1, h + 0.5 * ds * h1, x[1])
            l3, h3 = F(le + 0.5 * ds * l2, h + 0.5 * ds * h2, x[1])
            l4, h4 = F(le + ds * l3, h + ds * h3, x[2])
            le = le + ds / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
            h = h + ds / 6 * (h1 + 2 * h2 + 2 * h3 + h4)
            return (le, h), (model.readout(params, h), le, h)

        _, (chis, les, hs) = jax.lax.scan(body, (le0, h0), xs)
        if return_h:
            hs = jnp.concatenate([h0[None], hs], 0).transpose(1, 0, 2)
            chis = jnp.concatenate([chi0[None], chis], 0).T
            les = jnp.concatenate([le0[None], les], 0).T
            return chis, les, hs
    chis = jnp.concatenate([chi0[None], chis], 0).T
    les = jnp.concatenate([le0[None], les], 0).T
    return chis, les
