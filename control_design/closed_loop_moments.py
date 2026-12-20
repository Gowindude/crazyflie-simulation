"""Step M addendum 3 (DM20, M8.1 to M8.3): the exact expectation of the noise-corrected basis Gram under
closed-loop noisy feedback, and a batched simulator of the same loop for the Monte Carlo checks.

The loop is the M7.4 one: linear 8-state lab plant at the true tau, 100 Hz, u = -K x_hat + probe on the measured
state x_hat = [Vicon position, VelocityKF velocity, Vicon roll and pitch]; the KF predicts with the measured
attitude and the previous command's thrust. The recorded input is U = u + K x_hat (the probe, when the feedback
is on). Vicon noise is white Gaussian.

The whole loop is linear in the noise once the KF's attitude-to-acceleration map is linearized along the
noise-free path (the KF gains do not depend on the data). The neglected terms are second order in the attitude
noise (0.1 deg: about 3e-6 relative). So every window vector Z of the regression is Gaussian with mean = the
noise-free path and a covariance propagated through the closed loop, and E[G_b] follows from Gaussian moments:
E[b_i] = m'M_i m + tr(M_i S),
E[b_i b_j] = E[b_i] E[b_j] + 2 tr(M_i S M_j S) + 4 m'M_i S M_j m.
"""
from math import cos, sin

import numpy as np

import algorithm1 as a1
import hardware
import lab_learning as ll
import lab_lqr

P = hardware.PROFILES["cf21_vicon"]
LAB = P["lab"]
M, G = P["mass"], 9.81
POS_STD, ATT_STD = LAB["vicon_pos_std"], np.radians(LAB["vicon_att_std"])
NS = 17                                        # deviation state: plant x (8), KF [p, v] per axis (6), u_prev (3)


def setup(tau, T, warm=2.0, probe_seed=0):
    ctrl = lab_lqr.design(P, 0.108)
    dt = ctrl["dt"]
    Ac, Bc = lab_lqr.continuous_model(M, tau)
    Ad, Bd = lab_lqr.zoh(Ac, Bc, dt)
    nw, nt = int(round(warm / dt)), int(round(T / dt))
    probe = a1.Probe(seed=probe_seed, amp=ll.AMP, input_tol=ll.tolerances(M)[1])
    ub = np.zeros((nw + nt, 3))
    for k in range(nw, nw + nt):
        ub[k] = probe((k - nw) * dt)
    return {"ctrl": ctrl, "K": ctrl["K"], "dt": dt, "Ad": Ad, "Bd": Bd, "nw": nw, "nt": nt, "ub": ub}


def kf_gains(n, dt, sigma_a=0.1, sigma_p=0.0003, p0_var=1e-4, v0_var=1e-2):
    """The VelocityKF's correction gains for frames 1..n-1 (frame 0 initializes), with the frame interval
    computed the way the filter does (t_k - t_{k-1} from t_k = k dt). Row k is the gain used at frame k."""
    Pk = np.diag([p0_var, v0_var])
    L = np.zeros((n, 2))
    F_list = [None] * n
    for k in range(1, n):
        h = k * dt - (k - 1) * dt
        F = np.array([[1.0, h], [0.0, 1.0]])
        Gv = np.array([h * h / 2, h])
        Pk = F @ Pk @ F.T + np.outer(Gv, Gv) * sigma_a ** 2
        S = Pk[0, 0] + sigma_p ** 2
        L[k] = Pk[:, 0] / S
        Pk = Pk - np.outer(L[k], Pk[0, :])
        F_list[k] = (F, Gv)
    return L, F_list


def accel_vec(att, thrust):
    """VelocityKF.accel for a batch: att (B, 3), thrust (B,)."""
    ph, th, ps = att[:, 0], att[:, 1], att[:, 2]
    zb = np.stack([np.cos(ph) * np.sin(th) * np.cos(ps) + np.sin(ph) * np.sin(ps),
                   np.cos(ph) * np.sin(th) * np.sin(ps) - np.sin(ph) * np.cos(ps),
                   np.cos(ph) * np.cos(th)], axis=1)
    return zb * (thrust / M)[:, None] - np.array([0.0, 0.0, G])


def accel_jac(att, thrust):
    """d a / d att (3 x 3) and d a / d thrust (3,) of VelocityKF.accel at one point."""
    ph, th, ps = att
    cf, sf, ct, st, cp, sp = cos(ph), sin(ph), cos(th), sin(th), cos(ps), sin(ps)
    d_ph = [-sf * st * cp + cf * sp, -sf * st * sp - cf * cp, -sf * ct]
    d_th = [cf * ct * cp, cf * ct * sp, -cf * st]
    d_ps = [-cf * st * sp + sf * cp, cf * st * cp + sf * sp, 0.0]
    zb = np.array([cf * st * cp + sf * sp, cf * st * sp - sf * cp, cf * ct])
    return np.column_stack([d_ph, d_th, d_ps]) * thrust / M, zb / M


def simulate(su, ep, ea, feedback=True):
    """Batched loop. ep, ea (B, n, 3): Vicon position and attitude noise per frame (zeros for the noise-free
    path). Returns x_hat (B, n, 8), recorded U (B, n, 3), true x (B, n, 8), and per frame the measured attitude
    (B, n, 3) and the KF's predict thrust (B, n) for the linearization."""
    K, Ad, Bd, ub, dt = su["K"], su["Ad"], su["Bd"], su["ub"], su["dt"]
    B, n, _ = ep.shape
    L, Fl = kf_gains(n, dt)
    x = np.zeros((B, 8))
    u_prev = np.zeros((B, 3))
    kfx = np.zeros((B, 3, 2))
    XH, UR, XT = np.zeros((B, n, 8)), np.zeros((B, n, 3)), np.zeros((B, n, 8))
    ATT, THR = np.zeros((B, n, 3)), np.zeros((B, n))
    for k in range(n):
        pos_m = x[:, :3] + ep[:, k]
        att_m = np.column_stack([x[:, 6] + ea[:, k, 0], x[:, 7] + ea[:, k, 1], ea[:, k, 2]])
        thrust = M * G + u_prev[:, 2]
        if k == 0:
            kfx[:, :, 0], kfx[:, :, 1] = pos_m, 0.0
        else:
            F, Gv = Fl[k]
            a = accel_vec(att_m, thrust)
            kfx = kfx @ F.T + a[:, :, None] * Gv[None, None, :]
            innov = pos_m - kfx[:, :, 0]
            kfx = kfx + innov[:, :, None] * L[k][None, None, :]
        v = kfx[:, :, 1].copy()
        xh = np.column_stack([pos_m, v, att_m[:, :2]])
        u = (-(xh if feedback else x) @ K.T) + ub[k]
        XH[:, k], UR[:, k], XT[:, k], ATT[:, k], THR[:, k] = xh, u + xh @ K.T, x, att_m, thrust
        x = x @ Ad.T + u @ Bd.T
        u_prev = u
    return XH, UR, XT, ATT, THR


def ltv(su, att_nom, thr_nom, feedback=True):
    """Per frame k: s_{k+1} = A_k s_k + B_k w_k, y_k = H_k s_k + D_k w_k, with w = [e_pos, e_att] and
    y = [x_hat (8), U (3)], linearized along the noise-free path (att_nom (n, 3), thr_nom (n,))."""
    K, Ad, Bd, dt = su["K"], su["Ad"], su["Bd"], su["dt"]
    n = len(att_nom)
    L, Fl = kf_gains(n, dt)

    def step(s, w, k):
        x, kf, up = s[:8], s[8:14].reshape(3, 2, -1), s[14:17]
        ep, ea = w[:3], w[3:6]
        pos_m = x[:3] + ep
        att_m = np.vstack([x[6] + ea[0], x[7] + ea[1], ea[2]])
        if k == 0:
            kf = np.stack([pos_m, 0 * pos_m], axis=1)
        else:
            F, Gv = Fl[k]
            Ja, jT = accel_jac(att_nom[k], thr_nom[k])
            a = Ja @ att_m + np.outer(jT, up[2])
            kf = np.einsum("ij,ajc->aic", F, kf) + Gv[None, :, None] * a[:, None, :]
            innov = pos_m - kf[:, 0, :]
            kf = kf + L[k][None, :, None] * innov[:, None, :]
        v = kf[:, 1, :]
        xh = np.vstack([pos_m, v, att_m[:2]])
        u = -K @ (xh if feedback else x)
        y = np.vstack([xh, u + K @ xh])
        s_next = np.vstack([Ad @ x + Bd @ u, kf.reshape(6, -1), u])
        return s_next, y

    Z17, Z6 = np.zeros((NS, 6)), np.zeros((6, NS))
    out = []
    for k in range(n):
        A, H = step(np.eye(NS), Z6, k)
        Bw, Dw = step(Z17, np.eye(6), k)
        out.append((A, Bw, H, Dw))
    return out


def chain_select(chain, s_tol, u_tol):
    """Rows of y = [x_hat, U] that form the chain's z = [x_chain, U_inp], scaled as the learner scales them."""
    idx, inp = ll.CHAINS[chain]
    rows = list(idx) + [8 + inp]
    scale = np.r_[s_tol[idx], u_tol[inp]]
    return rows, scale


def window_moments(su, mats, chain, W, s_tol, u_tol):
    """Mean m (nw, d) and covariance S (nw, d, d) of every regression window vector Z (scaled), over the
    recorded frames nw0..end, windows starting every W samples (algorithm1.basis_gram's layout)."""
    rows, scale = chain_select(chain, s_tol, u_tol)
    nz = len(rows)
    Dn = np.diag(np.r_[[POS_STD ** 2] * 3, [ATT_STD ** 2] * 3])
    nw0, nt = su["nw"], su["nt"]
    starts = np.arange(0, nt - W, W)
    want = set(nw0 + s for s in starts)
    d = (W + 1) * nz
    S_out = np.zeros((len(starts), d, d))
    Sig = np.zeros((NS, NS))
    sc = np.diag(1 / scale)
    wi = 0
    for k in range(nw0 + nt):
        if k in want:
            # covariance of y at frames k..k+W from Sig_k, chain rows, scaled
            Hs = [sc @ mats[k + j][2][rows] for j in range(W + 1)]
            Ds = [sc @ mats[k + j][3][rows] for j in range(W + 1)]
            Sk = Sig
            Sw = np.zeros((d, d))
            for j2 in range(W + 1):
                kk = k + j2
                A, Bw, H, Dw = mats[kk]
                Hc, Dc = Hs[j2], Ds[j2]
                Sw[j2 * nz:(j2 + 1) * nz, j2 * nz:(j2 + 1) * nz] = Hc @ Sk @ Hc.T + Dc @ Dn @ Dc.T
                Mv = A @ Sk @ Hc.T + Bw @ Dn @ Dc.T          # Cov(s_{kk+1}, y_kk)
                for j1 in range(j2 + 1, W + 1):
                    blk = Hs[j1] @ Mv
                    Sw[j1 * nz:(j1 + 1) * nz, j2 * nz:(j2 + 1) * nz] = blk
                    Sw[j2 * nz:(j2 + 1) * nz, j1 * nz:(j1 + 1) * nz] = blk.T
                    Mv = mats[k + j1][0] @ Mv
                Sk = A @ Sk @ A.T + Bw @ Dn @ Bw.T
            S_out[wi] = Sw
            wi += 1
        A, Bw = mats[k][0], mats[k][1]
        Sig = A @ Sig @ A.T + Bw @ Dn @ Bw.T
    return starts, S_out


def expected_gram(m, S, Mf, Gam):
    """E[corrected G_b] summed over windows (algorithm1.basis_gram with C, Ku), for Gaussian window vectors with
    means m (nw, d) and covariances S (nw, d, d). Gam None: the uncorrected Gram B'B."""
    nb = len(Mf)
    out = np.zeros((nb, nb))
    if Gam is not None:
        c = np.einsum("kde,ed->k", Mf, Gam)
        MG = Mf @ Gam
        quart = np.einsum("ide,jed->ij", MG, MG)
    for mw, Sw in zip(m, S):
        Mm = Mf @ mw                                             # (nb, d)
        MS = Mf @ Sw                                             # (nb, d, d)
        q = Mm @ mw + np.einsum("kdd->k", MS)
        Ebb = (np.outer(q, q) + 2 * np.einsum("ide,jed->ij", MS, MS)
               + 4 * np.einsum("id,de,je->ij", Mm, Sw, Mm))
        if Gam is None:
            out += Ebb
            continue
        SZ = Sw + np.outer(mw, mw)
        cross = np.einsum("ide,jed->ij", MG, Mf @ SZ)
        out += Ebb - np.outer(c, q) - np.outer(q, c) + np.outer(c, c) - 4 * cross + 2 * quart
    return (out + out.T) / 2


def predict(su, chain, feedback=True, corrected=True):
    """(E[G_b] under the noisy closed loop, the noise-free G_b, the per-window S) for one chain."""
    W, dt = ll.WINDOW, su["dt"]
    s_tol, u_tol = ll.tolerances(M)
    n = su["nw"] + su["nt"]
    z = np.zeros((1, n, 3))
    XH, UR, _, ATT, THR = simulate(su, z, z, feedback)
    mats = ltv(su, ATT[0], THR[0], feedback)
    idx, inp = ll.CHAINS[chain]
    nw0 = su["nw"]
    X = XH[0, nw0:][:, idx] / s_tol[idx]
    U = UR[0, nw0:][:, [inp]] / u_tol[inp]
    G0, _ = a1.basis_gram(X, U, W, dt)
    starts, S = window_moments(su, mats, chain, W, s_tol, u_tol)
    Zall = np.hstack([X, U])
    m = np.stack([Zall[s:s + W + 1].reshape(-1) for s in starts])
    Mf = a1.window_forms(len(idx), 1, W, dt)
    Gam = None
    if corrected:
        C, Ku = ll.noise_model(P, su["K"], s_tol, u_tol)[chain]
        Gam = a1.window_noise_cov(C, Ku, W)
    return expected_gram(m, S, Mf, Gam), G0, S, mats


def chain_gram(XH, UR, su, chain, corrected=True):
    """The learner's G_b for each run of a batch (B, nb, nb), from the recorded frames."""
    W, dt = ll.WINDOW, su["dt"]
    s_tol, u_tol = ll.tolerances(M)
    idx, inp = ll.CHAINS[chain]
    nw0 = su["nw"]
    C = Ku = None
    if corrected:
        C, Ku = ll.noise_model(P, su["K"], s_tol, u_tol)[chain]
    return np.array([a1.basis_gram(XH[b, nw0:][:, idx] / s_tol[idx], UR[b, nw0:][:, [inp]] / u_tol[inp],
                                   W, dt, C, Ku)[0] for b in range(len(XH))])


def noise(B, n, rng):
    return POS_STD * rng.standard_normal((B, n, 3)), ATT_STD * rng.standard_normal((B, n, 3))
