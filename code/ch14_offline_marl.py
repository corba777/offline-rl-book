"""
Chapter 14: offline multi-agent RL on a small synthetic line with two stations.

Station 1 sets the filler dose, station 2 the line speed, both in {0, 1, 2}, at the same moment
and without seeing each other's choice. Both see the thickness deviation d. Dose and speed must
balance: the day shift runs a high dose on a slow line, the night shift a low dose on a fast one.
Either convention is good. Half of one and half of the other is not.

Everything is tabular and policies are evaluated exactly, so the only randomness is in the logs.
Results go to results_offline_marl.json next to this script.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ND, NU, G = 9, 3, 0.95                           # deviations -4..4, settings per station, discount
DEV = np.arange(ND) - ND // 2
LIMIT = 3                                        # |d| >= LIMIT is out of spec
N_SEEDS, T = 50, 50
START = np.eye(ND)[ND // 2]                      # every episode starts at d = 0
EPS = 0.05                                       # each operator picks a random setting this often
SHARE = 0.5                                      # share of day shifts

# Reward of a pair of settings: value of the product; the two conventions are the best balanced pairs.
OUT = np.array([[0.2, 0.5, 1.0],
                [0.5, 0.6, 0.8],
                [1.0, 0.8, 0.9]])                # rows: dose, columns: speed
R = OUT[None] - 3.0 * (np.abs(DEV) >= LIMIT)[:, None, None]


def dynamics():
    P = np.zeros((ND, NU, NU, ND))
    for i, d in enumerate(DEV):
        for a in range(NU):
            for b in range(NU):
                p = np.exp(-0.5 * ((DEV - (0.7 * d + 0.9 * (a + b - 2))) / 0.6) ** 2)
                P[i, a, b] = p / p.sum()
    return P


P = dynamics()


def shift_policy(day):
    """One policy per station; the shift corrects a deviation of two bins or more with one station."""
    p1, p2 = np.full((ND, NU), EPS / NU), np.full((ND, NU), EPS / NU)
    for i, d in enumerate(DEV):
        a, b = (2, 0) if day else (0, 2)
        if d >= 2: a, b = (1, 0) if day else (0, 1)
        if d <= -2: a, b = (2, 1) if day else (1, 2)
        p1[i, a] += 1 - EPS; p2[i, b] += 1 - EPS
    return p1, p2


DAY, NIGHT = shift_policy(True), shift_policy(False)
joint = lambda p1, p2: p1[:, :, None] * p2[:, None, :]


def evaluate(pi, r=R, P=P):
    """Discounted return of a joint policy pi(a, b | d) from the start state, and its share of steps out of spec."""
    M = np.einsum('sab,sabt->st', pi, P)
    J = float(START @ np.linalg.solve(np.eye(ND) - G * M, (pi * r).sum((1, 2))))
    occ = (1 - G) * np.linalg.solve(np.eye(ND) - G * M.T, START)
    return J, float(occ[np.abs(DEV) >= LIMIT].sum()), occ


def plan(r, P, mask=None, iters=600):
    """Value iteration over joint actions; mask: allowed pairs."""
    V = np.zeros(ND)
    for _ in range(iters):
        Q = r + G * P @ V
        if mask is not None: Q = np.where(mask, Q, -np.inf)
        V = Q.max((1, 2))
    return Q, V


def greedy(Q):
    """Both stations compute the same table and the same tie-break, so the pair needs no messages."""
    k = Q.reshape(ND, -1).argmax(1)
    pi = np.zeros((ND, NU * NU)); pi[np.arange(ND), k] = 1
    return pi.reshape(ND, NU, NU)


MID = ND // 2


def occupancy(pi):
    """Average state distribution over a logged episode of T steps."""
    M, p, tot = np.einsum('sab,sabt->st', pi, P), START.copy(), np.zeros(ND)
    for _ in range(T): tot += p; p = p @ M
    return tot / T


J_OPT = evaluate(greedy(plan(R, P)[0]))[0]
J_RAND = evaluate(np.full((ND, NU, NU), 1 / NU ** 2))[0]
score = lambda J: (J - J_RAND) / (J_OPT - J_RAND)


def sample(n_ep, rng, agree=True, record=None):
    """Counts N[shift, d, a, b, d']; a shift runs a whole episode. record: a list that receives (d, a, b) of every step.
    With agree=False station 2 picks its habit by its own coin, so the stations have nothing in common."""
    day = rng.random(n_ep) < SHARE
    N = np.zeros((2, ND, NU, NU, ND))
    c1 = np.stack([NIGHT[0], DAY[0]]).cumsum(2); c2 = np.stack([NIGHT[1], DAY[1]]).cumsum(2); cP = P.cumsum(3)
    k, s = day.astype(int), np.full(n_ep, ND // 2)
    k2 = k if agree else (rng.random(n_ep) < SHARE).astype(int)
    draw = lambda c: (rng.random((n_ep, 1)) > c).sum(1).clip(0, c.shape[1] - 1)
    for _ in range(T):
        a, b = draw(c1[k, s]), draw(c2[k2, s])
        t = draw(cP[s, a, b])
        np.add.at(N, (k, s, a, b, t), 1)
        if record is not None: record.append((s, a, b))
        s = t
    return N


def norm(c, axis=-1, eps=0.0):
    c = c + eps; z = c.sum(axis, keepdims=True)
    return np.where(z > 0, c / np.where(z > 0, z, 1), 1 / c.shape[axis])


def information(C):
    """Plug-in estimate of I(a; b | d) in nats, averaged over the logged deviations."""
    n, tot = C.sum(), 0.0
    for c in C:
        m = c.sum()
        if m == 0: continue
        e = np.outer(c.sum(1), c.sum(0)) / m
        tot += (c[c > 0] * np.log(c[c > 0] / e[c > 0])).sum()
    return tot / n


def tables(d, a, b):
    C = np.zeros((ND, NU, NU)); np.add.at(C, (d.ravel(), a.ravel(), b.ravel()), 1)
    return C


def shuffle_steps(d, a, b, rng):
    """Station 2's settings permuted among all steps with the same deviation. Ignores that habits last an episode."""
    b = b.copy()
    for i in range(ND):
        m = d == i; b[m] = rng.permutation(b[m])
    return information(tables(d, a, b))


def shuffle_episodes(d, a, b, rng):
    """Station 1's record of one episode against station 2's habits in another: for every deviation the counts of station 1
    are combined with the frequencies of station 2 in the other episode, because the two visit a deviation at different times."""
    n, e = len(d), np.arange(len(d))[:, None]
    A, B, C = np.zeros((n, ND, NU)), np.zeros((n, ND, NU)), np.zeros((ND, NU, NU))
    np.add.at(A, (e, d, a), 1); np.add.at(B, (e, d, b), 1)
    for i in range(ND):
        k = np.flatnonzero(A[:, i].sum(1) > 0)
        q = B[rng.permutation(k), i]
        if len(k): C[i] = A[k, i].T @ (q / q.sum(1, keepdims=True))
    return information(C)


def test_seed(job):
    """Three permutation tests of 'the stations have nothing in common' on one log, at the 5% level."""
    n_ep, agree, s = job
    rng = np.random.default_rng(50_000 + s)
    rec = []; sample(n_ep, rng, agree=agree, record=rec)
    d, a, b = (np.array(x).T for x in zip(*rec))                       # episode x step
    first = lambda b0: information(tables(d[:, 0], a[:, 0], b0))       # first decision of each episode
    I, I0, out = information(tables(d, a, b)), first(b[:, 0]), {}
    for name, stat, null in (('steps', I, lambda: shuffle_steps(d, a, b, rng)), ('episodes', I, lambda: shuffle_episodes(d, a, b, rng)),
                             ('first decision', I0, lambda: first(rng.permutation(b[:, 0])))):
        z = np.array([null() for _ in range(99)])
        p = (1 + (z >= stat - 1e-12).sum()) / 100                      # Monte Carlo permutation p-value, +1 for the observed log
        out[name] = dict(information=stat, threshold=float(np.quantile(z, .95)), alarm=float(p <= 0.05))
    return n_ep, agree, out


def independent_q(C, Nt):
    """Independent Q-learning in the limit of its data: the other station is part of the environment.
    Settings seen fewer than 10 times in a state are not allowed; if none reaches 10, the most frequent ones are."""
    acts, vals = [], []
    for ax in (2, 1):
        n1 = C.sum(ax); T1 = norm(Nt.sum(ax)); ok = n1 >= 10
        ok |= ~ok.any(1, keepdims=True) & (n1 == n1.max(1, keepdims=True))
        r1 = np.where(n1 > 0, (C * R).sum(ax) / np.maximum(n1, 1), 0)
        V = np.zeros(ND)
        for _ in range(600):
            Q = np.where(ok, r1 + G * T1 @ V, -np.inf); V = Q.max(1)
        acts.append(np.eye(NU)[Q.argmax(1)]); vals.append(START @ V)
    return joint(*acts), float(np.mean(vals))


def one_seed(job):
    n_ep, s = job
    rng = np.random.default_rng(1000 + s)
    N = sample(n_ep, rng)
    C = N.sum((0, 4)); Nt = N.sum(0)                                 # counts of (d, a, b) and (d, a, b, d')
    out = {}

    def add(name, pi, predicted=None):
        J, spec, occ = evaluate(pi)
        unseen = float((occ[:, None, None] * pi * (C == 0)).sum())
        off = float((occ[:, None, None] * pi)[:, [0, 2], [0, 2]].sum())        # low-low or high-high
        out[name] = dict(score=score(J), out_of_spec=spec, unseen=unseen, clash=off,
                         predicted=None if predicted is None else score(predicted))

    m1, m2 = norm(C.sum(2)), norm(C.sum(1))
    add('independent cloning', joint(m1, m2))
    add('independent cloning, most likely setting', joint(np.eye(NU)[m1.argmax(1)], np.eye(NU)[m2.argmax(1)]))
    # The shift is written in the log and announced to both stations at the start of an episode.
    per = [joint(norm(c.sum(2)), norm(c.sum(1))) for c in N.sum(4)]
    Js = [evaluate(p) for p in per]
    out['independent cloning, shift known'] = dict(
        score=float(np.mean([score(j[0]) for j in Js])), out_of_spec=float(np.mean([j[1] for j in Js])),
        unseen=float(np.mean([(j[2][:, None, None] * p * (C == 0)).sum() for j, p in zip(Js, per)])),
        clash=float(np.mean([(j[2][:, None, None] * p)[:, [0, 2], [0, 2]].sum() for j, p in zip(Js, per)])), predicted=None)
    add('joint cloning, most likely pair', greedy(np.where(C.sum((1, 2), keepdims=True) > 0, C, 1.0)))

    pi, value = independent_q(C, Nt)
    add('independent Q, own support', pi, predicted=value)

    # Value decomposition: Q(d, a, b) = f(d, a) + g(d, b), fitted to the logged pairs in proportion to their counts.
    X = np.array([np.r_[np.eye(NU)[a], np.eye(NU)[b]] for a in range(NU) for b in range(NU)])
    pinv = [np.linalg.pinv(X * np.sqrt(C[i].reshape(-1, 1)), rcond=1e-8) for i in range(ND)]
    allowed = [np.where(C.sum(ax) >= 10, 0.0, -np.inf) for ax in (2, 1)]
    for m in allowed: m[np.isinf(m).all(1)] = 0.0
    V = np.zeros(ND)
    for _ in range(600):
        y = R + G * norm(Nt) @ V
        w = np.stack([pinv[i] @ (np.sqrt(C[i]) * y[i]).reshape(-1) for i in range(ND)])
        V = (w[:, :NU] + allowed[0]).max(1) + (w[:, NU:] + allowed[1]).max(1)
    add('additive value, own support', joint(np.eye(NU)[(w[:, :NU] + allowed[0]).argmax(1)], np.eye(NU)[(w[:, NU:] + allowed[1]).argmax(1)]),
        predicted=float(START @ V))

    # Values of pairs. Unseen pairs keep a flat guess about the next state, or are not allowed.
    Ph = norm(Nt, eps=1e-2)
    Q, V = plan(R, Ph)
    add('joint Q, no constraint', greedy(Q), predicted=float(START @ V))
    ok = C >= 10
    flat = ok.any((1, 2), keepdims=True)
    ok |= ~flat & (C == C.max((1, 2), keepdims=True))
    Q, V = plan(R, Ph, ok)
    add('joint Q, support of pairs', greedy(Q), predicted=float(START @ V))

    # One station at a time: start from the clones, then each station answers the other's current policy,
    # keeping to pairs the log contains. No table of joint policies is ever optimized.
    p1, p2 = m1.copy(), m2.copy()
    for _ in range(10):
        for who in (0, 1):
            other = p2 if who == 0 else p1
            ax = 2 if who == 0 else 1
            w = other[:, None, :] if who == 0 else other[:, :, None]
            r1 = (w * np.where(ok, R, -20.0)).sum(ax)                # a pair outside the support is heavily penalized
            T1 = (w[..., None] * Ph).sum(ax)
            V = np.zeros(ND)
            for _ in range(600):
                Q1 = r1 + G * T1 @ V; V = Q1.max(1)
            new = np.eye(NU)[Q1.argmax(1)]
            if who == 0: p1 = new
            else: p2 = new
    add('one station at a time, support of pairs', joint(p1, p2))
    mi = information(C)
    return n_ep, s, out, dict(information=mi, thin_states=int((C.sum(2).max(1) < 10).sum()), unseen_states=int((C.sum((1, 2)) == 0).sum()),
                              per_shift=float(np.mean([information(c) for c in N.sum(4)])),
                              pairs_seen=int((C > 0).sum()), pairs_10=int((C >= 10).sum()))


def coverage_seed(job):
    """How the constraint on pairs behaves when the operators explore less or more."""
    eps, s = job
    global DAY, NIGHT, EPS
    old = EPS, DAY, NIGHT                                            # worker processes are reused
    EPS = eps; DAY, NIGHT = shift_policy(True), shift_policy(False)
    n, s, out, _ = one_seed((200, s))
    EPS, DAY, NIGHT = old
    return eps, {k: v['score'] for k, v in out.items()}


def share_seed(job):
    """Four of the methods when the day shift works more often than the night shift, on logs of their own."""
    share, n_ep, s = job
    global SHARE
    old, SHARE = SHARE, share
    N = sample(n_ep, np.random.default_rng([14, n_ep, s]))
    SHARE = old
    C, Nt = N.sum((0, 4)), N.sum(0)
    out = {'independent Q, own support': score(evaluate(independent_q(C, Nt)[0])[0])}
    if n_ep == 200:
        m1, m2 = norm(C.sum(2)), norm(C.sum(1))
        ok = C >= 10; ok |= ~ok.any((1, 2), keepdims=True) & (C == C.max((1, 2), keepdims=True))
        for k, pi in (('independent cloning', joint(m1, m2)),
                      ('independent cloning, most likely setting', joint(np.eye(NU)[m1.argmax(1)], np.eye(NU)[m2.argmax(1)])),
                      ('joint Q, support of pairs', greedy(plan(R, norm(Nt, eps=1e-2), ok)[0]))):
            out[k] = score(evaluate(pi)[0])
    return share, n_ep, out


def exact_share(share):
    """Independent Q-learning from exact frequencies: its choices, the values one bin too thick, and the score after
    station 1 changes its dose there."""
    M = [joint(*p) for p in (DAY, NIGHT)]
    B = sum(w * occupancy(p)[:, None, None] * p for w, p in zip((share, 1 - share), M))
    acts, vals = [], []
    for ax in (2, 1):
        w = B.sum(ax); r1 = (B * R).sum(ax) / w; T1 = (B[..., None] * P).sum(ax) / w[..., None]; V = np.zeros(ND)
        for _ in range(600): Q = r1 + G * T1 @ V; V = Q.max(1)
        acts.append(Q.argmax(1)); vals.append(Q[MID + 1].tolist())
    a = acts[0].copy(); a[MID + 1] = 2
    J = [score(evaluate(joint(np.eye(NU)[x], np.eye(NU)[acts[1]]))[0]) for x in (acts[0], a)]
    return dict(dose=acts[0].tolist(), speed=acts[1].tolist(), Q_dose_at_1=vals[0], score=J[0], score_high_dose_at_1=J[1])


def importance_sampling(pi, den, steps):
    """Exact expectation of per-decision importance sampling on logs without the shift, and of the full weight.
    den(d, a, b): the propensity the analyst divides by. The logs come from one shift per episode."""
    J, W = [], []
    for b in (joint(*DAY), joint(*NIGHT)):
        w = np.where(den > 0, pi * b / np.where(den > 0, den, 1), 0)
        V, U = np.zeros(ND), np.ones(ND)
        for _ in range(steps):
            V, U = (w * (R + G * P @ V)).sum((1, 2)), (w * (P @ U)).sum((1, 2))
        J.append(V[MID]); W.append(U[MID])
    return float(np.mean(J)), float(np.mean(W))


def finite_return(pi, steps):
    V = np.zeros(ND)
    for _ in range(steps): V = (pi * (R + G * P @ V)).sum((1, 2))
    return float(V[MID])


def summary(rows, key):
    v = np.array([r[key] for r in rows], float)
    return dict(median=float(np.median(v)), p10=float(np.quantile(v, .1)), p90=float(np.quantile(v, .9)), mean=float(v.mean()),
                min=float(v.min()), max=float(v.max()))


if __name__ == '__main__':
    res = dict(J_optimal=J_OPT, J_random=J_RAND)
    # Exact policies: the two shifts, their mixture cloned station by station, and the best pair table.
    occ = [evaluate(joint(*p))[2] for p in (DAY, NIGHT)]
    res['exact'] = {}
    for name, pi in (('day shift', joint(*DAY)), ('night shift', joint(*NIGHT)), ('optimal', greedy(plan(R, P)[0]))):
        J, spec, _ = evaluate(pi); res['exact'][name] = dict(score=score(J), out_of_spec=spec)
    res['optimal_pairs'] = {int(d): [int(x) for x in np.argwhere(greedy(plan(R, P)[0])[i])[0]] for i, d in enumerate(DEV)}
    # What an independent learner sees with unlimited logs: the value of a setting averages over the partner's logged choices.
    M = [joint(*p) for p in (DAY, NIGHT)]; rho = [occupancy(m) for m in M]
    B = sum(o[:, None, None] * m for o, m in zip(rho, M)) / 2                  # joint frequency of (d, a, b), 50-step episodes
    res['unlimited'] = {'pairs_at_0': (B[MID] / B[MID].sum()).tolist()}
    for who, ax in (('dose', 2), ('speed', 1)):
        w = B.sum(ax); r1 = (B * R).sum(ax) / w; T1 = np.einsum('sabt,sab->s' + 'ab'[2 - ax] + 't', P, B) / w[..., None]
        V = np.zeros(ND)
        for _ in range(600): Q = r1 + G * T1 @ V; V = Q.max(1)
        res['unlimited'][who] = dict(reward_at_0=r1[MID].tolist(), Q_at_0=Q[MID].tolist(), choice=Q.argmax(1).tolist(), predicted=score(float(V[MID])))
    pi = np.eye(NU * NU)[[a * NU + b for a, b in zip(res['unlimited']['dose']['choice'], res['unlimited']['speed']['choice'])]].reshape(ND, NU, NU)
    J, spec, occ = evaluate(pi)
    res['unlimited']['pair'] = dict(score=score(J), out_of_spec=spec, product_value=float((occ[:, None, None] * pi * OUT).sum()))
    res['exact_pairs_at_0'] = {f'{a}{b}': float((R + G * P @ plan(R, P)[1])[MID, a, b]) for a in range(NU) for b in range(NU)}
    b0 = B[MID] / B[MID].sum(); prod = np.outer(b0.sum(1), b0.sum(0)); kl = lambda p, q: float((p[p > 0] * np.log(p[p > 0] / q[p > 0])).sum())
    res['at_0'] = dict(information=kl(b0, prod), reverse_kl_clones=kl(prod, b0), reverse_kl_day=float(-np.log(b0[2, 0])),
                       joint_propensity_day=float(b0[2, 0]), product_of_propensities_day=float(prod[2, 0]))
    # Evaluating the day shift from logs that do not name the shift. Propensities given d are exact, not estimated.
    q = B / B.sum((1, 2), keepdims=True); q1q2 = q.sum(2)[:, :, None] * q.sum(1)[:, None, :]
    res['ope_day_shift'] = {h: dict(true=finite_return(M[0], h), product=importance_sampling(M[0], q1q2, h)[0],
                                    joint_given_d=importance_sampling(M[0], q, h)[0], mean_weight_joint=importance_sampling(M[0], q, h)[1])
                            for h in (1, 2, 5, 10)}
    # N stations, two conventions, equal shares: chance that independently cloned stations all pick the same one.
    res['all_agree'] = {n: 2 * 0.5 ** n for n in (2, 3, 5, 10)}
    with ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) - 2))) as ex:
        A = list(ex.map(one_seed, [(n, s) for n in (20, 200, 2000) for s in range(N_SEEDS)]))
        B = list(ex.map(coverage_seed, [(e, s) for e in (0.0, 0.01, 0.05, 0.2, 0.5) for s in range(N_SEEDS)]))
        S = list(ex.map(share_seed, [(p, 200, s) for p in (0.5, 0.55, 0.6, 0.75, 0.9) for s in range(1000)]
                        + [(0.75, 2000, s) for s in range(1000)] + [(0.75, 20000, s) for s in range(200)], chunksize=10))
        Z = list(ex.map(test_seed, [(n, g, s) for n in (200, 20) for g in (True, False) for s in range(400)], chunksize=5))
    res['logs'], res['diagnostics'] = {}, {}
    for n in sorted({a[0] for a in A}):
        rows = [a for a in A if a[0] == n]
        res['logs'][n * T] = {k: {m: summary([a[2][k] for a in rows], m) for m in rows[0][2][k] if rows[0][2][k][m] is not None}
                              for k in rows[0][2]}
        res['diagnostics'][n * T] = {k: summary([a[3] for a in rows], k) for k in rows[0][3]}
    res['coverage'] = {e: {k: summary([b[1] for b in B if b[0] == e], k) for k in B[0][1]} for e in sorted({b[0] for b in B})}
    good = lambda rows, k: dict(summary(rows, k), logs=len(rows), above_09=float(np.mean([x[k] > 0.9 for x in rows])))
    res['share_of_day'] = {p: {k: good([b[2] for b in S if b[:2] == (p, 200)], k) for k in S[0][2]} for p in sorted({b[0] for b in S})}
    q = 'independent Q, own support'
    res['share_75_by_log_size'] = {n * T: good([b[2] for b in S if b[:2] == (0.75, n)], q) for n in (200, 2000, 20000)}
    res['share_75_exact'] = exact_share(0.75)
    # A dose controller that copies the day shift without its random settings, next to either operator.
    clean = np.eye(NU)[DAY[0].argmax(1)]
    res['day_dose_with'] = {k: dict(zip(('score', 'out_of_spec'), (score((e := evaluate(joint(clean, p[1])))[0]), e[1]))) for k, p in (('day', DAY), ('night', NIGHT))}
    res['tests'] = {n * T: {('same shift' if g else 'independent habits'): {
        k: dict(information=float(np.median([z[2][k]['information'] for z in Z if z[:2] == (n, g)])),
                threshold=float(np.median([z[2][k]['threshold'] for z in Z if z[:2] == (n, g)])),
                alarms=float(np.mean([z[2][k]['alarm'] for z in Z if z[:2] == (n, g)]))) for k in Z[0][2]} for g in (True, False)} for n in (20, 200)}
    # The additive fit can diverge: bootstrapping from a projection that extrapolates to pairs the log does not contain.
    res['additive_diverged'] = {n * T: int(sum(a[2]['additive value, own support']['predicted'] > 100 for a in A if a[0] == n)) for n in (20, 200, 2000)}
    Path(__file__).with_name('results_offline_marl.json').write_text(json.dumps(res, indent=1))

    print('optimal', J_OPT, 'random', J_RAND, res['exact'], res['optimal_pairs'], sep='\n')
    print(json.dumps(res['unlimited']), res['exact_pairs_at_0'], res['all_agree'], res['at_0'], sep='\n')
    for n, v in res['logs'].items():
        print(n, 'logged steps', {k: round(d['median'], 3) for k, d in res['diagnostics'][n].items()})
        for k, d in v.items():
            print(f"  {k:42s} score {d['score']['median']:6.2f} [{d['score']['p10']:6.2f}, {d['score']['p90']:5.2f}]  mean {d['score']['mean']:6.2f}"
                  f"  out of spec {d['out_of_spec']['median']:.1%}  clash {d['clash']['median']:.1%}  unseen {d['unseen']['median']:.2%}"
                  + (f"  predicted {d['predicted']['median']:.2f}" if 'predicted' in d else ''))
    for e, v in res['coverage'].items():
        print('exploration', e, {k: (round(d['median'], 2), round(d['p10'], 2)) for k, d in v.items()})
    print('OPE of the day shift', json.dumps(res['ope_day_shift']))
    for p, v in res['share_of_day'].items():
        print('share of day shifts', p, {k: (round(d['median'], 2), round(d['above_09'], 3)) for k, d in v.items()})
    print('75% by log size', {n: (round(d['median'], 3), round(d['above_09'], 3)) for n, d in res['share_75_by_log_size'].items()})
    print('75% exact', res['share_75_exact'], res['day_dose_with'], sep='\n')
    print('additive forecasts above 100, of', N_SEEDS, res['additive_diverged'])
    for n, v in res['tests'].items():
        for g, w in v.items():
            print('test', n, g, {k: {m: round(x, 3) for m, x in d.items()} for k, d in w.items()})
