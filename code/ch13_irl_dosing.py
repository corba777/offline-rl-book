"""Offline IRL on a synthetic dosing process (no plant data; all numbers are invented).

State = (deviation bin, dose level). Action = change the dose by -1, 0, +1.
The operator is soft-optimal (maximum entropy) for a hidden reward.
Target lines are drawn once from a fixed distribution (TARGET_SEED), before any method is run;
every line is reported. Recovered rewards are used by an ordinary planner (discounted return, no entropy bonus).
Score = (J - J_random) / (J_optimal - J_random), J = discounted true reward over an infinite horizon, uniform start state.

Run: python ch13_irl_dosing.py     (writes results_irl_dosing.json next to this file)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

ND, NU, NA, G, ALPHA = 11, 5, 3, 0.95, 0.5
NS, MID, LIMIT = ND * NU, ND // 2, 3            # |deviation| >= LIMIT is out of spec
TARGET_SEED, N_TARGETS, N_SEEDS = 2026, 20, 10
sid = lambda d, u: d * NU + u
DEV = np.arange(ND) - MID
IN_SPEC = np.repeat(np.abs(DEV) < LIMIT, NU)


def dynamics(push, revert, noise, stick, plc=False, bounded=False):
    """push: effect of dose on deviation; stick: P(dose change does not take effect).
    bounded: disturbance of at most about one bin. plc: an interlock stops the deviation at the last in-spec bin."""
    P = np.zeros((NS, NA, NS))
    for d in range(ND):
        for u in range(NU):
            mean = (1 - revert) * DEV[d] + push * (u - 1)
            if bounded: mean = np.clip(mean, DEV[0], DEV[-1])
            p = np.exp(-0.5 * ((DEV - mean) / noise) ** 2)
            if bounded: p = p * (np.abs(DEV - mean) <= 1.0)
            p /= p.sum()
            if plc:
                lo, hi = MID - LIMIT + 1, MID + LIMIT - 1
                p[lo] += p[:lo].sum(); p[hi] += p[hi + 1:].sum(); p[:lo] = 0; p[hi + 1:] = 0
            for a in range(NA):
                u2 = int(np.clip(u + a - 1, 0, NU - 1))
                P[sid(d, u), a, np.arange(ND) * NU + u2] += (1 - stick) * p
                P[sid(d, u), a, np.arange(ND) * NU + u] += stick * p
    return P


PHI = np.zeros((NS, NA, 3))                      # dose level, out of spec, moving the actuator
for d in range(ND):
    for u in range(NU):
        for a in range(NA):
            PHI[sid(d, u), a] = [u / (NU - 1), float(abs(DEV[d]) >= LIMIT), float(a != 1)]
THETA = np.array([1.0, -3.0, -0.3])
R = PHI @ THETA


def soft_opt(r, P, tol=1e-10):
    """Soft policy iteration. Returns log pi and V."""
    lp = np.full((NS, NA), -np.log(NA)); V_old = np.full(NS, np.inf)
    for _ in range(100):
        pi = np.exp(lp)
        V = np.linalg.solve(np.eye(NS) - G * np.einsum('sa,sat->st', pi, P), (pi * (r - ALPHA * lp)).sum(1))
        Q = r + G * P @ V
        lp = (Q - ALPHA * logsumexp(Q / ALPHA, axis=1, keepdims=True)) / ALPHA
        if np.abs(V - V_old).max() < tol: break
        V_old = V
    return lp, V


def greedy(r, P):
    a = np.zeros(NS, int)
    for _ in range(200):
        V = np.linalg.solve(np.eye(NS) - G * P[np.arange(NS), a], r[np.arange(NS), a])
        Q = r + G * P @ V; best = Q.argmax(1)
        better = Q[np.arange(NS), best] > Q[np.arange(NS), a] + 1e-10
        if not better.any(): break
        a = np.where(better, best, a)
    return np.eye(NA)[a]


def true_return(pi, P, r=R):
    return np.linalg.solve(np.eye(NS) - G * np.einsum('sa,sat->st', pi, P), (pi * r).sum(1)).mean()


def fit(C, P, phi=PHI, fixed=None, upper=None):
    """Maximum-likelihood reward weights (maximum-entropy IRL). fixed: {index: value}; upper: {index: upper bound}. Returns weights, mean log-lik."""
    fixed, upper = fixed or {}, upper or {}
    free = [j for j in range(phi.shape[2]) if j not in fixed and np.abs(phi[..., j]).max() > 0]
    full = np.zeros(phi.shape[2])
    for j, v in fixed.items(): full[j] = v
    def nll(x):
        t = full.copy(); t[free] = x
        lp, _ = soft_opt(phi @ t, P, 1e-8); pi = np.exp(lp)
        f = phi[..., free]
        dV = np.linalg.solve(np.eye(NS) - G * np.einsum('sa,sat->st', pi, P), np.einsum('sa,sak->sk', pi, f))
        dQ = f + G * np.einsum('sat,tk->sak', P, dV)
        g = np.einsum('sa,sak->k', C, dQ - dV[:, None]) / ALPHA
        return -(C * lp).sum() / C.sum(), -g / C.sum()
    o = minimize(nll, np.zeros(len(free)), jac=True, method='L-BFGS-B', bounds=[(-5000, upper.get(j, 5000)) for j in free],
                 options=dict(maxiter=300, ftol=1e-13, gtol=1e-8))
    full[free] = o.x
    return full, -o.fun


def two_plants(lpA, PA, lpB, PB, ridge=0.0, WA=None, WB=None):
    """alpha log piA + V1 - G PA V1 = alpha log piB + V2 - G PB V2, linear in (V1, V2).
    Optional weights and a ridge penalty on (V1, V2) for finite logs."""
    I = np.repeat(np.eye(NS)[:, None, :], NA, 1)
    M = np.concatenate([I - G * PA, -(I - G * PB)], 2).reshape(NS * NA, 2 * NS)
    b = (ALPHA * (lpB - lpA)).reshape(-1)
    null = 2 * NS - np.linalg.matrix_rank(M, tol=1e-8)
    if ridge:
        w = np.sqrt(1 / (1 / (WA + .5) + 1 / (WB + .5))).reshape(-1); w = w / w.max()
        x = np.linalg.lstsq(np.vstack([M * w[:, None], np.sqrt(ridge) * np.eye(2 * NS)]), np.r_[b * w, np.zeros(2 * NS)], rcond=None)[0]
    else:
        x = np.linalg.lstsq(M, b, rcond=1e-9)[0]
    V = x[:NS]
    return ALPHA * lpA + V[:, None] - G * PA @ V, int(null)


def sample(lp, P, n_ep, T, rng, starts=None):
    cp, cP = np.exp(lp).cumsum(1), P.cumsum(2)
    S = rng.choice(np.arange(NS) if starts is None else starts, size=n_ep)
    C, N = np.zeros((NS, NA)), np.zeros((NS, NA, NS))
    for _ in range(T):
        a = (rng.random((n_ep, 1)) > cp[S]).sum(1).clip(0, NA - 1)
        S2 = (rng.random((n_ep, 1)) > cP[S, a]).sum(1).clip(0, NS - 1)
        np.add.at(C, (S, a), 1); np.add.at(N, (S, a, S2), 1); S = S2
    return C, N


est_lp = lambda C: np.log((C + .5) / (C + .5).sum(1, keepdims=True))
est_P = lambda N, eps=1e-2: (N + eps) / (N + eps).sum(2, keepdims=True)      # eps: pseudo-count per next state
EPS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
RIDGE = tuple(10.0 ** k for k in range(-7, 2))

PA = dynamics(0.6, 0.3, 1.0, 0.0)                # plant the logs come from
PB = dynamics(0.2, 0.3, 1.0, 0.0)                # second plant: only the material differs
PC = dynamics(0.2, 0.3, 1.0, 0.4)                # second plant: material and actuator differ


def make_targets():
    g = np.random.default_rng(TARGET_SEED)
    par = [dict(push=round(g.uniform(-1, 1), 2), revert=round(g.uniform(.1, .5), 2),
                noise=round(g.uniform(.6, 1.2), 2), stick=round(g.uniform(0, .4), 2)) for _ in range(N_TARGETS)]
    return par, [dynamics(**p) for p in par]


PAR, TARGETS = make_targets()
REF = [(true_return(greedy(R, P), P), true_return(np.full((NS, NA), 1 / NA), P)) for P in TARGETS]
norm = lambda pi, i: (true_return(pi, TARGETS[i]) - REF[i][1]) / (REF[i][0] - REF[i][1])
scores = lambda r: [norm(greedy(r, P), i) for i, P in enumerate(TARGETS)]


def summary(v):
    v = np.asarray(v).reshape(-1)
    return dict(median=float(np.median(v)), p10=float(np.quantile(v, .1)), min=float(v.min()), above_09=float((v > .9).mean()))


def one_seed(job):
    n_ep, s = job
    g = np.random.default_rng(100 + s)
    lpA, lpC = soft_opt(R, PA)[0], soft_opt(R, PC)[0]
    CA, NAc = sample(lpA, PA, n_ep, 50, g); CC, NCc = sample(lpC, PC, n_ep, 50, g)
    mA, mC = est_P(NAc), est_P(NCc)
    out, th = {}, {}
    out['copy operator (BC)'] = [norm(np.exp(est_lp(CA)), i) for i in range(N_TARGETS)]
    out['log pi (V=0)'] = scores(ALPHA * est_lp(CA))
    out['two plants, least squares'] = scores(two_plants(est_lp(CA), mA, est_lp(CC), mC)[0])
    HC = sample(lpC, PC, max(n_ep // 5, 4), 50, np.random.default_rng(9500 + s))[0]      # held-out logs of plant C
    best = -np.inf
    for lam in RIDGE:                            # the target lines play no part in the choice of the penalty
        r = two_plants(est_lp(CA), mA, est_lp(CC), mC, lam, CA, CC)[0]
        out[f'two plants, weighted ridge {lam:g}'] = scores(r)
        ll = float((HC * soft_opt(r, mC)[0]).sum())
        if lam == RIDGE[0]: ll_grid_edge = ll
        if ll > best:
            best = ll; th['ridge chosen on held-out logs'] = [lam]
            out['two plants, ridge chosen on held-out logs'] = out[f'two plants, weighted ridge {lam:g}']
    # Separate check, not part of the choice: a penalty weaker than the grid, paired with the edge of the grid.
    r = two_plants(est_lp(CA), mA, est_lp(CC), mC, 1e-9, CA, CC)[0]
    sc = out['two plants, weighted ridge 1e-09 (weaker than the grid)'] = scores(r)
    th['ridge 1e-7 to 1e-9: change of held-out loglik, change of mean score'] = [
        float((HC * soft_opt(r, mC)[0]).sum()) - ll_grid_edge, float(np.mean(sc) - np.mean(out[f'two plants, weighted ridge {RIDGE[0]:g}']))]
    for eps in EPS:
        th[f'estimated dynamics, pseudo-count {eps:g}'] = fit(CA, est_P(NAc, eps))[0]
    th['estimated dynamics'] = fit(CA, mA)[0]; out['three features'] = scores(PHI @ th['estimated dynamics'])
    th['true dynamics'] = fit(CA, PA)[0]; out['three features, true dynamics'] = scores(PHI @ th['true dynamics'])
    for k in (1, 10):                            # replace the model by the truth only where the logs are thin
        thin = CA < k
        th[f'true dynamics where count < {k}'] = fit(CA, np.where(thin[..., None], PA, mA))[0]
        th[f'share of pairs with count < {k}'] = [float(thin.mean())]
    H = sample(lpA, PA, 200, 50, np.random.default_rng(9000 + s))[0]      # held-out logs of plant A, 10,000 steps
    held = lambda phi, t: float((H * soft_opt(phi @ t, mA)[0]).sum())
    base = held(PHI, th['estimated dynamics'])
    for j, nm in enumerate(('dose', 'out of spec', 'moves')):
        f = PHI * (np.arange(3) != j); t = fit(CA, mA, f)[0]
        out[f'{nm} feature missing'] = scores(f @ t)
        th[f'held-out loglik, {nm} missing minus full'] = [held(f, t) - base]
    return n_ep * 50, s, out, {k: list(map(float, v)) for k, v in th.items()}


LAMS = [0, 1, 2, 3, 5, 10, 20, 40, 80, 160, 320, 640, 1000]
TRUE_LAM = {'violations in logs': 3, 'limit is absolute for the operator': 1000, 'interlock (PLC)': 3}


def limit_seed(job):
    """Profile log-likelihood of the out-of-spec penalty: is it identified by the logs?"""
    case, s = job
    kw = dict(push=0.6, revert=0.3, noise=1.0, stick=0.0)
    P = {'violations in logs': dynamics(**kw), 'limit is absolute for the operator': dynamics(**{**kw, 'push': .4, 'noise': .5}, bounded=True),
         'interlock (PLC)': dynamics(**kw, plc=True)}[case]
    g = np.random.default_rng(500 + s)
    r_true = PHI @ np.array([1.0, -TRUE_LAM[case], -0.3])
    def sc(r):                                   # scored against this operator's own reward
        v = []
        for T in TARGETS:
            hi, lo = true_return(greedy(r_true, T), T, r_true), true_return(np.full((NS, NA), 1 / NA), T, r_true)
            v.append((true_return(greedy(r, T), T, r_true) - lo) / (hi - lo))
        return v
    C, _ = sample(soft_opt(r_true, P)[0], P, 200, 50, g, starts=np.array([sid(MID, 1)]))
    viol = float(C[~IN_SPEC].sum())
    prof = [fit(C, P, fixed={1: -l}) for l in LAMS]
    ll = np.array([p[1] for p in prof]) * C.sum()
    return case, s, viol, (ll - ll.max()).tolist(), [sc(PHI @ p[0]) for p in prof], [p[0].tolist() for p in prof]


def forgotten_seed(s):
    """The logs come from the interlock plant, but the model used in the fit does not contain the interlock."""
    kw = dict(push=0.6, revert=0.3, noise=1.0, stick=0.0)
    P, wrong = dynamics(**kw, plc=True), dynamics(**kw)
    C, N = sample(soft_opt(R, P)[0], P, 200, 50, np.random.default_rng(500 + s), starts=np.array([sid(MID, 1)]))
    right_ll, (t, ll), ll3 = fit(C, P)[1], fit(C, wrong), fit(C, wrong, fixed={1: -3.0})[1]
    n = C.sum()
    nonpos = fit(C, wrong, upper={1: 0.0})[0]    # the same fit when the violation coefficient may not be positive
    return dict(theta_coefficient_not_positive=nonpos.tolist(), theta=t.tolist(), loglik_minus_correct_model=[(ll - right_ll) * n], loglik_at_true_lambda=[(ll3 - right_ll) * n],
                median_score=[float(np.median(scores(PHI @ t)))],
                share_out_of_spec_predicted=[float(np.einsum('sa,sat->t', C, wrong)[~IN_SPEC].sum() / n)],
                share_out_of_spec_logged=[float(N.sum((0, 1))[~IN_SPEC].sum() / n)],
                **{f'theta, dynamics estimated from the logs, pseudo-count {e:g}': fit(C, est_P(N, e))[0].tolist() for e in EPS[:4]})


def memoryless_seed(s):
    """Plant A without the interlock and without memory of the deviation: actions ignore it, the penalty is still identified."""
    P = dynamics(0.6, 1.0, 1.0, 0.0)
    C, _ = sample(soft_opt(R, P)[0], P, 200, 50, np.random.default_rng(500 + s), starts=np.array([sid(MID, 1)]))
    return fit(C, P)[0].tolist()


if __name__ == '__main__':
    res = dict(targets=PAR, exact={}, logs={}, theta={}, limit={})
    lpA, lpB, lpC = [soft_opt(R, P)[0] for P in (PA, PB, PC)]
    def exact(name, r=None, pi=None, **kw):
        sc = scores(r) if pi is None else [norm(pi, i) for i in range(N_TARGETS)]
        err = None if r is None else float(np.abs(np.exp(soft_opt(r, PA)[0]) - np.exp(lpA)).max())
        res['exact'][name] = dict(fit_error=err, **summary(sc), **kw)
    exact('true reward', R); exact('V=0', ALPHA * lpA); exact('copy operator', pi=np.exp(lpA))
    exact('operator, most likely action', pi=np.eye(NA)[lpA.argmax(1)])
    # With the operator's own temperature, soft planning with alpha log pi returns the operator on every line.
    res['soft_planning_V0_max_policy_diff'] = max(float(np.abs(np.exp(soft_opt(ALPHA * lpA, P)[0]) - np.exp(lpA)).max()) for P in TARGETS)
    g = np.random.default_rng(0)
    for k in range(3):
        V = g.normal(0, 3, NS); exact(f'random V #{k + 1}', ALPHA * lpA + V[:, None] - G * PA @ V)
    for nm, lp2, P2 in (('two plants, material', lpB, PB), ('two plants, material + actuator', lpC, PC)):
        r, nul = two_plants(lpA, PA, lp2, P2); exact(nm, r, null_dim=nul)
    # Paired comparisons on the same 20 lines: how much of the gain of V = 0 is only the removal of randomness?
    mode, copy = np.eye(NA)[lpA.argmax(1)], np.exp(lpA); plans = [greedy(ALPHA * lpA, P) for P in TARGETS]
    sc_copy, sc_mode, sc_plan = [np.array([norm(pi, i) for i, pi in enumerate(pis)]) for pis in ([copy] * N_TARGETS, [mode] * N_TARGETS, plans)]
    flips = [int((pl.argmax(1) != mode.argmax(1)).sum()) for pl in plans]
    res['paired'] = dict(mode_minus_copy_mean=float((sc_mode - sc_copy).mean()), mode_wins=int((sc_mode > sc_copy).sum()),
                         plan_minus_mode_mean=float((sc_plan - sc_mode).mean()), plan_wins=int((sc_plan > sc_mode).sum()),
                         states_where_plan_differs_from_mode=[min(flips), max(flips)])
    # Proposition 13.2: penalty behind an interlock = no penalty in the same plant without it.
    kw = dict(push=0.6, revert=0.3, noise=1.0, stick=0.0)
    res['interlock_identity_max_policy_diff'] = float(np.abs(np.exp(soft_opt(R, dynamics(**kw, plc=True))[0])
                                                             - np.exp(soft_opt(PHI @ np.array([1.0, 0.0, -0.3]), dynamics(**kw))[0])).max())
    lp_plc = soft_opt(R, dynamics(**kw, plc=True))[0].reshape(ND, NU, NA)
    res['interlock_max_effect_of_deviation_on_actions'] = float(np.ptp(np.exp(lp_plc), axis=0).max())
    res['no_interlock_max_effect_of_deviation_on_actions'] = float(np.ptp(np.exp(lpA).reshape(ND, NU, NA), axis=0).max())
    # What the ten logs of plant A without the interlock show at dose 2 (the same logs as in the limit table).
    logs = [sample(lpA, PA, 200, 50, np.random.default_rng(500 + s), starts=np.array([sid(MID, 1)]))[0] for s in range(N_SEEDS)]
    res['actions_at_dose_2_without_interlock'] = {
        int(DEV[d]): dict(p_lower=float(np.exp(lpA[sid(d, 2), 0])), p_lower_with_interlock=float(np.exp(lp_plc[d, 2, 0])) if IN_SPEC[sid(d, 2)] else None,
                          lowered=int(sum(C[sid(d, 2), 0] for C in logs)), visits=int(sum(C[sid(d, 2)].sum() for C in logs)))
        for d in range(ND)}
    # Plants A and B leave any potential of the dose level free: 20 random directions, both signs, several sizes.
    W = np.random.default_rng(1).normal(size=(20, NU)); W -= W.mean(1, keepdims=True); W /= W.std(1, keepdims=True)
    res['free_directions'] = {}
    for size in (0.5, 1, 2, 4, 8):
        sc, err = [], 0.0
        for w in np.concatenate([W, -W]):
            V = np.tile(size * w, ND); r = R + V[:, None] - G * PA @ V; sc.append(scores(r))
            err = max(err, *(float(np.abs(np.exp(soft_opt(r, P)[0]) - np.exp(lp)).max()) for P, lp in ((PA, lpA), (PB, lpB))))
        res['free_directions'][size] = dict(fit_error_both_plants=err, **summary(sc))
    cases = ['violations in logs', 'limit is absolute for the operator', 'interlock (PLC)']
    with ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) - 2))) as ex:
        A = list(ex.map(one_seed, [(n, s) for n in (20, 200, 2000) for s in range(N_SEEDS)]))
        B = list(ex.map(limit_seed, [(c, s) for c in cases for s in range(N_SEEDS)]))
        F = list(ex.map(forgotten_seed, range(N_SEEDS)))
        M = np.array(list(ex.map(memoryless_seed, range(N_SEEDS))))
    pol = {l: np.exp(soft_opt(PHI @ np.array([1.0, -l, -0.3]), dynamics(0.6, 1.0, 1.0, 0.0))[0]).reshape(ND, NU, NA) for l in (0.0, 3.0)}
    res['memoryless_plant'] = dict(max_effect_of_deviation_on_actions=float(np.ptp(pol[3.0], axis=0).max()),
                                   p_raise_at_dose_2={l: float(v[MID, 2, 2]) for l, v in pol.items()},
                                   theta=dict(median=np.median(M, 0).tolist(), min=M.min(0).tolist(), max=M.max(0).tolist()))
    res['forgotten_interlock'] = {k: dict(median=np.median([f[k] for f in F], 0).round(3).tolist(), min=np.min([f[k] for f in F], 0).round(3).tolist(),
                                          max=np.max([f[k] for f in F], 0).round(3).tolist()) for k in F[0]}
    for n in sorted({a[0] for a in A}):
        rows = [a for a in A if a[0] == n]
        res['logs'][n] = {k: summary([a[2][k] for a in rows]) for k in rows[0][2]}
        res['theta'][n] = {k: (np.median([a[3][k] for a in rows], 0) if 'ridge' in k else np.median([a[3][k] for a in rows], 0).round(3)).tolist() for k in rows[0][3]}
    pairs = {n: np.array([a[3]['ridge 1e-7 to 1e-9: change of held-out loglik, change of mean score'] for a in A if a[0] == n]) for n in sorted({a[0] for a in A})}
    res['ridge_weaker_than_grid'] = {n: dict(runs_with_better_heldout_loglik=int((v[:, 0] > 0).sum()), runs_with_lower_mean_score=int((v[:, 1] < 0).sum()),
                                             mean_score_change=dict(min=float(v[:, 1].min()), median=float(np.median(v[:, 1])), max=float(v[:, 1].max()))) for n, v in pairs.items()}
    for c in cases:
        rows = [b for b in B if b[0] == c]
        res['limit'][c] = dict(true_lambda=TRUE_LAM[c], violations=[b[2] for b in rows], lam=LAMS,
                               loglik_drop=np.median([b[3] for b in rows], 0).round(2).tolist(),
                               score={l: summary([b[4][i] for b in rows]) for i, l in enumerate(LAMS)},
                               theta=np.median([b[5] for b in rows], 0).round(2).tolist())
    Path(__file__).with_name('results_irl_dosing.json').write_text(json.dumps(res, indent=1))
    show = lambda d: ' '.join(f'{k} {v:.2f}' for k, v in d.items() if isinstance(v, float) and k != 'fit_error')
    for k, v in res['exact'].items(): print(f'{k:34s} fit {v["fit_error"]} null {v.get("null_dim")} | {show(v)}')
    print('soft planning with V=0, max policy difference from the operator', res['soft_planning_V0_max_policy_diff'])
    print('paired', res['paired'], '| interlock identity', res['interlock_identity_max_policy_diff'])
    for k, v in res['free_directions'].items(): print(f'free direction of size {k}: fit {v["fit_error_both_plants"]:.1e} | {show(v)}')
    for n in res['logs']:
        print(n, 'transitions per plant')
        for k, v in res['theta'][n].items(): print('    theta', k, v)
        for k, v in res['logs'][n].items(): print(f'  {k:34s} {show(v)}')
    for c, v in res['limit'].items():
        print(c, 'violating steps', v['violations'])
        for i, l in enumerate(LAMS): print(f'   lambda {l:>4}  loglik drop {v["loglik_drop"][i]:>9}  theta {v["theta"][i]}  {show(v["score"][l])}')
    for n, v in res['ridge_weaker_than_grid'].items(): print(n, 'transitions, ridge 1e-7 -> 1e-9:', v)
    print('plant A without the interlock, dose 2:', res['actions_at_dose_2_without_interlock'])
    print('plant without memory of the deviation', res['memoryless_plant'])
    print('interlock missing from the model')
    for k, v in res['forgotten_interlock'].items(): print(f'  {k}: median {v["median"]} min {v["min"]} max {v["max"]}')
