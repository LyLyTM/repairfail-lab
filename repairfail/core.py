"""Exact partial identification of watermark failure risk.

Model (the lab's own formalisation, inspired by arXiv:2612.41014):
a coding agent runs for T steps emitting a binary action each step.
The baseline policy P and the watermarked policy Q give rational
transition probabilities P(next=1 | prefix).  A finished path x passes
the test suite with rational probability s(x).  Only the two marginal
path laws and the joint outcome table (fixed at its shared-random-draw
value, as in the paper) are observable; *which* successful baseline
histories would have failed under the watermark depends on the
coupling between the two runs, which is not identified.  Sharp bounds
on per-history failure risk are computed exactly with Fraction
arithmetic: Frechet bounds per history, a global outcome-table
constraint across histories, and full coupling LPs with or without
bicausal (step-by-step pairing) constraints.
"""

from fractions import Fraction
from itertools import product

ZERO = Fraction(0)
ONE = Fraction(1)


# ---------------------------------------------------------------- LP --
def lp_max(c, A, b):
    """Exact max of c.x subject to A x = b, x >= 0 (Fractions).

    Two-phase simplex with smallest-index (Bland) pivoting.
    Returns (value, x) or None if infeasible; raises on unbounded.
    """
    n = len(c)
    rows = [row[:] for row in A]
    rhs = b[:]
    # Make rhs nonnegative.
    for i in range(len(rows)):
        if rhs[i] < 0:
            rhs[i] = -rhs[i]
            rows[i] = [-v for v in rows[i]]
    m = len(rows)
    # Tableau with artificial variables appended: columns n..n+m-1.
    width = n + m
    tab = []
    basis = []
    for i in range(m):
        row = rows[i][:] + [ZERO] * m + [rhs[i]]
        row[n + i] = ONE
        tab.append(row)
        basis.append(n + i)

    def pivot(tab, basis, obj):
        """Run simplex for maximisation; obj is reduced-cost row.

        obj[j] > 0 means increasing x_j improves the objective.
        Returns final objective value, or None if unbounded.
        """
        while True:
            enter = None
            for j in range(width):
                if j not in basis and obj[j] > 0:
                    enter = j
                    break
            if enter is None:
                return -obj[width]
            leave = None
            best = None
            for i in range(m):
                a = tab[i][enter]
                if a > 0:
                    ratio = tab[i][width] / a
                    if best is None or ratio < best or (
                        ratio == best and basis[i] < basis[leave]
                    ):
                        best = ratio
                        leave = i
            if leave is None:
                return None
            piv = tab[leave][enter]
            tab[leave] = [v / piv for v in tab[leave]]
            for i in range(m):
                if i != leave and tab[i][enter] != 0:
                    f = tab[i][enter]
                    tab[i] = [v - f * w for v, w in zip(tab[i], tab[leave])]
            if obj[enter] != 0:
                f = obj[enter]
                for j in range(width + 1):
                    obj[j] -= f * tab[leave][j]
            basis[leave] = enter

    # Phase 1: maximise -(sum of artificials).
    obj = [ZERO] * (width + 1)
    for i in range(m):
        obj[n + i] = -ONE
    for i in range(m):
        f = obj[basis[i]]
        if f != 0:
            for j in range(width + 1):
                obj[j] -= f * tab[i][j]
    val = pivot(tab, basis, obj)
    if val is None or val < 0:
        return None
    # Drive any remaining artificials out of the basis.
    for i in range(m):
        if basis[i] >= n:
            for j in range(n):
                if j not in basis and tab[i][j] != 0:
                    piv = tab[i][j]
                    tab[i] = [v / piv for v in tab[i]]
                    for k in range(m):
                        if k != i and tab[k][j] != 0:
                            f = tab[k][j]
                            tab[k] = [
                                v - f * w for v, w in zip(tab[k], tab[i])
                            ]
                    basis[i] = j
                    break
    # Phase 2: original objective; artificials banned from entering by
    # giving them a very negative reduced cost that never turns
    # positive because we simply never select columns >= n.
    obj = [ZERO] * (width + 1)
    for j in range(n):
        obj[j] = c[j]
    for i in range(m):
        if basis[i] < n:
            f = obj[basis[i]]
            if f != 0:
                for j in range(width + 1):
                    obj[j] -= f * tab[i][j]

    def pivot2():
        while True:
            enter = None
            for j in range(n):
                if j not in basis and obj[j] > 0:
                    enter = j
                    break
            if enter is None:
                return -obj[width]
            leave = None
            best = None
            for i in range(m):
                a = tab[i][enter]
                if a > 0:
                    ratio = tab[i][width] / a
                    if best is None or ratio < best or (
                        ratio == best and basis[i] < basis[leave]
                    ):
                        best = ratio
                        leave = i
            if leave is None:
                return None
            piv = tab[leave][enter]
            tab[leave] = [v / piv for v in tab[leave]]
            for i in range(m):
                if i != leave and tab[i][enter] != 0:
                    f = tab[i][enter]
                    tab[i] = [v - f * w for v, w in zip(tab[i], tab[leave])]
            if obj[enter] != 0:
                f = obj[enter]
                for j in range(width + 1):
                    obj[j] -= f * tab[leave][j]
            basis[leave] = enter

    val = pivot2()
    if val is None:
        raise ValueError("unbounded LP")
    x = [ZERO] * n
    for i in range(m):
        if basis[i] < n:
            x[basis[i]] = tab[i][width]
    return val, x


def lp_min(c, A, b):
    res = lp_max([-v for v in c], A, b)
    if res is None:
        return None
    val, x = res
    return -val, x


# ------------------------------------------------------------ policies --
def make_policy(T, base, drift, momentum):
    """Transition table: P(next=1|prefix) rational in [0,1].

    base + drift * depth + momentum * (fraction of ones so far - 1/2),
    clamped to [1/20, 19/20].
    """
    table = {}
    for t in range(T):
        for prefix in product((0, 1), repeat=t):
            frac = Fraction(sum(prefix), t) if t else Fraction(1, 2)
            p = base + drift * t + momentum * (frac - Fraction(1, 2))
            p = max(Fraction(1, 20), min(Fraction(19, 20), p))
            table[prefix] = p
    return table


def watermark_policy(policy, delta):
    """Watermark shifts every transition probability down by delta."""
    return {
        prefix: max(Fraction(1, 20), min(Fraction(19, 20), p - delta))
        for prefix, p in policy.items()
    }


def path_probs(policy, T):
    """Exact distribution over length-T paths."""
    dist = {(): ONE}
    for _ in range(T):
        nxt = {}
        for prefix, w in dist.items():
            p = policy[prefix]
            nxt[prefix + (1,)] = nxt.get(prefix + (1,), ZERO) + w * p
            nxt[prefix + (0,)] = nxt.get(prefix + (0,), ZERO) + w * (1 - p)
        dist = nxt
    return dist


def prefix_probs(policy, T):
    """Exact distribution over prefixes of every depth <= T."""
    out = {(): ONE}
    dist = {(): ONE}
    for _ in range(T):
        nxt = {}
        for prefix, w in dist.items():
            p = policy[prefix]
            nxt[prefix + (1,)] = nxt.get(prefix + (1,), ZERO) + w * p
            nxt[prefix + (0,)] = nxt.get(prefix + (0,), ZERO) + w * (1 - p)
        dist = nxt
        out.update(dist)
    return out


def success_prob(path, s0, s1):
    """Test-pass probability: linear in the fraction of ones."""
    T = len(path)
    return s0 + (s1 - s0) * Fraction(sum(path), T)


def outcome_rates(policy, T, s0, s1):
    """Overall success probability under one policy."""
    return sum(
        w * success_prob(x, s0, s1) for x, w in path_probs(policy, T).items()
    )


def history_rates(policy_p, policy_q, T, s0, s1, depth):
    """Per-history (weight, a_h, b_h) at the given prefix depth.

    a_h = P(success | baseline prefix h), b_h = Q(success | prefix h)
    for the same prefix string h, weight = P(prefix h).
    """
    paths_p = path_probs(policy_p, T)
    paths_q = path_probs(policy_q, T)
    pref_p = prefix_probs(policy_p, T)
    pref_q = prefix_probs(policy_q, T)
    out = {}
    for h in product((0, 1), repeat=depth):
        w = pref_p[h]
        if w == 0:
            continue
        a = sum(
            pw * success_prob(x, s0, s1)
            for x, pw in paths_p.items()
            if x[:depth] == h
        ) / w
        wq = pref_q[h]
        b = (
            sum(
                qw * success_prob(y, s0, s1)
                for y, qw in paths_q.items()
                if y[:depth] == h
            )
            / wq
            if wq
            else ZERO
        )
        out[h] = (w, a, b)
    return out


# ------------------------------------------------------- shared draws --
def shared_draw_coupling(policy_p, policy_q, T):
    """Coupling from shared per-step uniforms; exact path-pair law."""
    dist = {((), ()): ONE}
    for _ in range(T):
        nxt = {}
        for (u, v), w in dist.items():
            p, q = policy_p[u], policy_q[v]
            lo, hi = min(p, q), max(p, q)
            moves = [((1, 1), lo), ((0, 0), 1 - hi)]
            if p > q:
                moves.append(((1, 0), hi - lo))
            elif q > p:
                moves.append(((0, 1), hi - lo))
            for (i, j), prob in moves:
                if prob:
                    key = (u + (i,), v + (j,))
                    nxt[key] = nxt.get(key, ZERO) + w * prob
        dist = nxt
    return dist


def joint_success(coupling, s0, s1):
    """P(both succeed) when the success draw is also shared."""
    return sum(
        w * min(success_prob(x, s0, s1), success_prob(y, s0, s1))
        for (x, y), w in coupling.items()
    )


def failure_risk_from_coupling(coupling, s0, s1, depth):
    """Per-history failure risk r_h under a given coupling.

    r_h = P(baseline succeeds, watermark fails | baseline prefix h)
          / P(baseline succeeds | baseline prefix h),
    with a shared success draw given the path pair.
    """
    num = {}
    den = {}
    for (x, y), w in coupling.items():
        h = x[:depth]
        sx, sy = success_prob(x, s0, s1), success_prob(y, s0, s1)
        num[h] = num.get(h, ZERO) + w * (sx - min(sx, sy))
        den[h] = den.get(h, ZERO) + w * sx
    return {h: (num[h] / den[h] if den[h] else ZERO) for h in den}


def independent_coupling(policy_p, policy_q, T):
    pp = path_probs(policy_p, T)
    qq = path_probs(policy_q, T)
    return {(x, y): wx * wy for x, wx in pp.items() for y, wy in qq.items()}


# --------------------------------------------------------- Frechet -----
def frechet_p11(a, b):
    """Sharp bounds on P(Y0=1, Y1=1) given marginals a, b."""
    return max(ZERO, a + b - 1), min(a, b)


def frechet_risk_bounds(a, b):
    """Sharp bounds on failure risk (a - P11)/a given marginals."""
    if a == 0:
        return ZERO, ZERO
    lo11, hi11 = frechet_p11(a, b)
    return (a - hi11) / a, (a - lo11) / a


def global_j_risk_bounds(histories, J):
    """Per-history risk bounds with the joint outcome table fixed.

    histories: dict h -> (weight, a_h, b_h).  Variables P11_h with
    Frechet bounds per history and sum_h w_h P11_h = J.  The sharp
    bound for one history is a continuous knapsack, solved greedily.
    Returns dict h -> (lo, hi) risk bounds.
    """
    hs = list(histories)
    lo11 = {}
    hi11 = {}
    for h in hs:
        _, a, b = histories[h]
        lo11[h], hi11[h] = frechet_p11(a, b)
    out = {}
    for h in hs:
        w, a, _ = histories[h]
        # Range of sum_{h' != h} w P11 achievable.
        rest_lo = sum(histories[g][0] * lo11[g] for g in hs if g != h)
        rest_hi = sum(histories[g][0] * hi11[g] for g in hs if g != h)
        # w * P11_h = J - rest, so P11_h in [(J-rest_hi)/w, (J-rest_lo)/w]
        p_lo = max(lo11[h], (J - rest_hi) / w)
        p_hi = min(hi11[h], (J - rest_lo) / w)
        out[h] = ((a - p_hi) / a if a else ZERO, (a - p_lo) / a if a else ZERO)
    return out


def two_sided_share(bounds, histories, mean_risk, margin=ZERO):
    """Share of baseline success mass whose risk can lie on either
    side of mean_risk (with margin on both sides)."""
    total = sum(w * a for w, a, _ in histories.values())
    mass = ZERO
    for h, (lo, hi) in bounds.items():
        if lo <= mean_risk - margin and hi >= mean_risk + margin:
            if margin == 0 and not (lo < mean_risk < hi):
                continue
            w, a, _ = histories[h]
            mass += w * a
    return mass / total if total else ZERO


# ------------------------------------------------------ coupling LP ----
def coupling_risk_bounds(policy_p, policy_q, T, s0, s1, depth, J,
                         bicausal=True, fix_j=True):
    """Sharp per-history failure-risk bounds over couplings.

    Variables pi(x, y) over path pairs.  Constraints: both marginal
    path laws; optionally the joint outcome table sum pi*min(sx, sy)
    = J; optionally bicausal step-by-step pairing constraints.
    Objective per history: failure mass / baseline success mass.
    Returns dict h -> (lo, hi).
    """
    paths = list(product((0, 1), repeat=T))
    pp = path_probs(policy_p, T)
    qq = path_probs(policy_q, T)
    idx = {(x, y): k for k, (x, y) in enumerate(product(paths, paths))}
    n = len(idx)
    A = []
    b = []

    def add_row(coeffs, rhs):
        row = [ZERO] * n
        for key, v in coeffs.items():
            row[idx[key]] += v
        A.append(row)
        b.append(rhs)

    for x in paths:
        add_row({(x, y): ONE for y in paths}, pp[x])
    for y in paths:
        add_row({(x, y): ONE for x in paths}, qq[y])
    if fix_j:
        add_row(
            {
                (x, y): min(success_prob(x, s0, s1), success_prob(y, s0, s1))
                for x in paths
                for y in paths
            },
            J,
        )
    if bicausal:
        pref_p = prefix_probs(policy_p, T)
        pref_q = prefix_probs(policy_q, T)
        for t in range(T):
            for u in product((0, 1), repeat=t):
                for v in product((0, 1), repeat=t):
                    for i in (1,):
                        # P(next=i | u) constraint on the pair (u, v).
                        pi_u = policy_p[u] if i == 1 else 1 - policy_p[u]
                        coeffs = {}
                        for x in paths:
                            if x[:t] != u:
                                continue
                            for y in paths:
                                if y[:t] != v:
                                    continue
                                coeffs[(x, y)] = (
                                    (ONE if x[t] == i else ZERO) - pi_u
                                )
                        add_row(coeffs, ZERO)
                        qi_v = policy_q[v] if i == 1 else 1 - policy_q[v]
                        coeffs = {}
                        for x in paths:
                            if x[:t] != u:
                                continue
                            for y in paths:
                                if y[:t] != v:
                                    continue
                                coeffs[(x, y)] = (
                                    (ONE if y[t] == i else ZERO) - qi_v
                                )
                        add_row(coeffs, ZERO)
    histories = history_rates(policy_p, policy_q, T, s0, s1, depth)
    out = {}
    for h, (w, a, _) in histories.items():
        c = [ZERO] * n
        for x in paths:
            if x[:depth] != h:
                continue
            sx = success_prob(x, s0, s1)
            for y in paths:
                sy = success_prob(y, s0, s1)
                c[idx[(x, y)]] = sx - min(sx, sy)
        lo = lp_min(c, A, b)
        hi = lp_max(c, A, b)
        den = w * a
        out[h] = (lo[0] / den if den else ZERO, hi[0] / den if den else ZERO)
    return out


# ------------------------------------------------ Bayes vs minimax -----
def bayes_risk_by_length(prior_high, p_bit_high, p_bit_low,
                         p_succ_high, p_succ_low, max_t):
    """Squared-loss Bayes risk predicting success from t history bits.

    Latent type (high/low) generates bits and success; the predictor
    sees only the bits.  Exact enumeration of all bit strings.
    """
    risks = []
    for t in range(max_t + 1):
        risk = ZERO
        for bits in product((0, 1), repeat=t):
            k = sum(bits)
            wh = prior_high * p_bit_high**k * (1 - p_bit_high) ** (t - k)
            wl = (1 - prior_high) * p_bit_low**k * (1 - p_bit_low) ** (t - k)
            tot = wh + wl
            if tot == 0:
                continue
            mu = (wh * p_succ_high + wl * p_succ_low) / tot
            # E[Var(Y|bits)] contribution: tot * mu * (1-mu) is wrong
            # when Y|type is Bernoulli with different means; use
            # E[Y^2|bits] - mu^2 with Y Bernoulli: = mu - mu^2.
            risk += tot * (mu - mu * mu)
        risks.append(risk)
    return risks


# ------------------------------------------- bicausal DP (fast) ------
def _bicausal_dp(policy_p, policy_q, T, payoff):
    """Max E[payoff(x, y)] over bicausal couplings, exact DP.

    At each prefix pair (u, v) the joint next-bit law has one degree
    of freedom theta = P(1,1|u,v) in its Frechet interval; the value
    is linear in theta, so an endpoint is optimal.  Returns
    (value, theta_table).
    """
    # value[t][(u, v)] for prefixes of length t; payoff needs full
    # paths, so carry suffix payoff tables keyed by (u, v) at depth T.
    val = {}
    for x in product((0, 1), repeat=T):
        for y in product((0, 1), repeat=T):
            val[(x, y)] = payoff(x, y)
    theta = {}
    for t in range(T - 1, -1, -1):
        nxt = {}
        for u in product((0, 1), repeat=t):
            for v in product((0, 1), repeat=t):
                p, q = policy_p[u], policy_q[v]
                lo, hi = frechet_p11(p, q)
                # E = const + theta * D where cells:
                # (1,1):theta (1,0):p-theta (0,1):q-theta
                # (0,0):1-p-q+theta
                v11 = val[(u + (1,), v + (1,))]
                v10 = val[(u + (1,), v + (0,))]
                v01 = val[(u + (0,), v + (1,))]
                v00 = val[(u + (0,), v + (0,))]
                d = v11 - v10 - v01 + v00
                th = hi if d > 0 else lo
                theta[(u, v)] = th
                nxt[(u, v)] = (
                    th * v11 + (p - th) * v10 + (q - th) * v01
                    + (1 - p - q + th) * v00
                )
        val = nxt
    return val[((), ())], theta


def _coupling_from_theta(policy_p, policy_q, T, theta):
    dist = {((), ()): ONE}
    for _ in range(T):
        nxt = {}
        for (u, v), w in dist.items():
            p, q = policy_p[u], policy_q[v]
            th = theta[(u, v)]
            cells = {
                (1, 1): th,
                (1, 0): p - th,
                (0, 1): q - th,
                (0, 0): 1 - p - q + th,
            }
            for (i, j), prob in cells.items():
                if prob:
                    key = (u + (i,), v + (j,))
                    nxt[key] = nxt.get(key, ZERO) + w * prob
        dist = nxt
    return dist


def bicausal_risk_bounds(policy_p, policy_q, T, s0, s1, depth, J,
                         fix_j=True):
    """Sharp per-history failure-risk bounds over bicausal couplings.

    Endpoint DP over prefix pairs (see _bicausal_dp); with the
    outcome-table constraint sum pi*min(sx, sy) = J, the Lagrangian
    dual min_lambda DPmax(f - lambda*g) + lambda*J is piecewise
    linear convex in lambda and is solved by exact bisection on the
    subgradient plus the crossing of the two supporting lines.
    Strong duality for the underlying LP makes the dual value the
    sharp primal bound (verified against lp_max/lp_min in tests).
    """
    histories = history_rates(policy_p, policy_q, T, s0, s1, depth)
    paths = list(product((0, 1), repeat=T))
    succ = [success_prob(x, s0, s1) for x in paths]
    gmat = [[min(succ[i], succ[j]) for j in range(len(paths))]
            for i in range(len(paths))]
    # Transition tables indexed [depth][prefix_int].
    trans_p = []
    trans_q = []
    for t in range(T):
        row_p, row_q = [], []
        for u in range(2 ** t):
            prefix = tuple((u >> (t - 1 - k)) & 1 for k in range(t))
            row_p.append(policy_p[prefix])
            row_q.append(policy_q[prefix])
        trans_p.append(row_p)
        trans_q.append(row_q)

    def dp_max(pay):
        """Max E[pay] over bicausal couplings; also E[g] there."""
        val = [row[:] for row in pay]
        gval = [row[:] for row in gmat]
        size = len(paths)
        for t in range(T - 1, -1, -1):
            half = size // 2
            nval = [[ZERO] * half for _ in range(half)]
            ng = [[ZERO] * half for _ in range(half)]
            for u in range(half):
                p = trans_p[t][u]
                for v in range(half):
                    q = trans_q[t][v]
                    lo = p + q - 1
                    if lo < 0:
                        lo = ZERO
                    hi = p if p < q else q
                    v11 = val[2 * u + 1][2 * v + 1]
                    v10 = val[2 * u + 1][2 * v]
                    v01 = val[2 * u][2 * v + 1]
                    v00 = val[2 * u][2 * v]
                    d = v11 - v10 - v01 + v00
                    th = hi if d > 0 else lo
                    nval[u][v] = (th * v11 + (p - th) * v10
                                  + (q - th) * v01
                                  + (1 - p - q + th) * v00)
                    ng[u][v] = (th * gval[2 * u + 1][2 * v + 1]
                                + (p - th) * gval[2 * u + 1][2 * v]
                                + (q - th) * gval[2 * u][2 * v + 1]
                                + (1 - p - q + th) * gval[2 * u][2 * v])
            val, gval, size = nval, ng, half
        return val[0][0], gval[0][0]

    out = {}
    for h, (w, a, _) in histories.items():
        fmat = [[(succ[i] - gmat[i][j]) if paths[i][:depth] == h else ZERO
                 for j in range(len(paths))] for i in range(len(paths))]
        bounds = []
        for sign in (1, -1):
            if not fix_j:
                pay = [[sign * fmat[i][j] for j in range(len(paths))]
                       for i in range(len(paths))]
                val, _ = dp_max(pay)
                bounds.append(sign * val)
                continue

            def dual(lam, sign=sign):
                pay = [[sign * fmat[i][j] - lam * gmat[i][j]
                        for j in range(len(paths))]
                       for i in range(len(paths))]
                val, g_exp = dp_max(pay)
                return val + lam * J, g_exp

            lo_l, hi_l = Fraction(-64), Fraction(64)
            d_lo, g_lo = dual(lo_l)
            d_hi, g_hi = dual(hi_l)
            if g_lo <= J:
                best = d_lo
            elif g_hi >= J:
                best = d_hi
            else:
                for _ in range(40):
                    mid = (lo_l + hi_l) / 2
                    d_mid, g_mid = dual(mid)
                    if g_mid > J:
                        lo_l, d_lo, g_lo = mid, d_mid, g_mid
                    elif g_mid < J:
                        hi_l, d_hi, g_hi = mid, d_mid, g_mid
                    else:
                        lo_l = hi_l = mid
                        d_lo = d_hi = d_mid
                        g_lo = g_hi = g_mid
                        break
                s_lo = J - g_lo
                s_hi = J - g_hi
                if s_lo == s_hi:
                    best = min(d_lo, d_hi)
                else:
                    lam_star = (d_hi - d_lo + s_lo * lo_l
                                - s_hi * hi_l) / (s_lo - s_hi)
                    best = d_lo + s_lo * (lam_star - lo_l)
            bounds.append(sign * best)
        den = w * a
        out[h] = (bounds[1] / den if den else ZERO,
                  bounds[0] / den if den else ZERO)
    return out


# --------------------------------- count-state bicausal DP -----------
def count_transitions(policy, T):
    """Extract trans[t][ones] if the policy depends only on the
    number of ones so far; raise ValueError otherwise."""
    trans = []
    for t in range(T):
        row = [None] * (t + 1)
        for prefix in product((0, 1), repeat=t):
            i = sum(prefix)
            if row[i] is None:
                row[i] = policy[prefix]
            elif row[i] != policy[prefix]:
                raise ValueError("policy is not count-based")
        trans.append(row)
    return trans


def bicausal_risk_bounds_counts(policy_p, policy_q, T, s0, s1, depth, J,
                                fix_j=True):
    """Bicausal risk bounds for count-based policies, compressed DP.

    State (t, ones_u, ones_v, hstate) with hstate 0 = baseline
    prefix already differs from the history, 1 = matches so far,
    2 = extends the history.  Same endpoint/Lagrangian argument as
    bicausal_risk_bounds; verified against it and the LP in tests.
    """
    trans_p = count_transitions(policy_p, T)
    trans_q = count_transitions(policy_q, T)
    histories = history_rates(policy_p, policy_q, T, s0, s1, depth)
    succ = [s0 + (s1 - s0) * Fraction(i, T) for i in range(T + 1)]

    # Precompute per-(t, i, j) transition data and hstate moves.
    trans = []
    for t in range(T):
        layer = []
        for i in range(t + 1):
            p = trans_p[t][i]
            row = []
            for j in range(t + 1):
                q = trans_q[t][j]
                row.append((p, q, max(ZERO, p + q - 1), min(p, q)))
            layer.append(row)
        trans.append(layer)

    def dp_max(fcoef, lam, hist):
        """Max E[fcoef * f - lam * g]; also returns E[g] there."""
        val = [[[ZERO] * 3 for _ in range(T + 1)] for _ in range(T + 1)]
        gval = [[[ZERO] * 3 for _ in range(T + 1)] for _ in range(T + 1)]
        for i in range(T + 1):
            for j in range(T + 1):
                g = min(succ[i], succ[j])
                base = -lam * g
                val[i][j][0] = base
                val[i][j][1] = base
                val[i][j][2] = fcoef * (succ[i] - g) + base
                gval[i][j][0] = gval[i][j][1] = gval[i][j][2] = g
        for t in range(T - 1, -1, -1):
            # hstate moves for baseline bit 0/1 at this depth.
            if t < depth:
                move = []
                for hs in range(3):
                    row = []
                    for bit in (0, 1):
                        if hs == 0:
                            row.append(0)
                        elif hs == 2:
                            row.append(2)
                        elif bit == hist[t]:
                            row.append(2 if t + 1 == depth else 1)
                        else:
                            row.append(0)
                    move.append(row)
            else:
                move = [[0, 0], [2, 2], [2, 2]]
            nval = [[[ZERO] * 3 for _ in range(t + 1)]
                    for _ in range(t + 1)]
            ng = [[[ZERO] * 3 for _ in range(t + 1)]
                  for _ in range(t + 1)]
            for i in range(t + 1):
                for j in range(t + 1):
                    p, q, lo, hi = trans[t][i][j]
                    for hs in range(3):
                        h0, h1 = move[hs]
                        v11 = val[i + 1][j + 1][h1]
                        v10 = val[i + 1][j][h1]
                        v01 = val[i][j + 1][h0]
                        v00 = val[i][j][h0]
                        d = v11 - v10 - v01 + v00
                        th = hi if d > 0 else lo
                        w10 = p - th
                        w01 = q - th
                        w00 = 1 - p - q + th
                        nval[i][j][hs] = (th * v11 + w10 * v10
                                          + w01 * v01 + w00 * v00)
                        ng[i][j][hs] = (
                            th * gval[i + 1][j + 1][h1]
                            + w10 * gval[i + 1][j][h1]
                            + w01 * gval[i][j + 1][h0]
                            + w00 * gval[i][j][h0])
            val, gval = nval, ng
        start_hs = 2 if depth == 0 else 1
        return val[0][0][start_hs], gval[0][0][start_hs]

    out = {}
    for hist, (w, a, _) in histories.items():
        bounds = []
        for sign in (1, -1):
            if not fix_j:
                val, _ = dp_max(sign, ZERO, hist)
                bounds.append(sign * val)
                continue

            def dual(lam, sign=sign):
                val, g_exp = dp_max(sign, lam, hist)
                return val + lam * J, g_exp

            lo_l, hi_l = Fraction(-64), Fraction(64)
            d_lo, g_lo = dual(lo_l)
            d_hi, g_hi = dual(hi_l)
            if g_lo <= J:
                best = d_lo
            elif g_hi >= J:
                best = d_hi
            else:
                for _ in range(26):
                    mid = (lo_l + hi_l) / 2
                    d_mid, g_mid = dual(mid)
                    if g_mid > J:
                        lo_l, d_lo, g_lo = mid, d_mid, g_mid
                    elif g_mid < J:
                        hi_l, d_hi, g_hi = mid, d_mid, g_mid
                    else:
                        lo_l = hi_l = mid
                        d_lo = d_hi = d_mid
                        g_lo = g_hi = g_mid
                        break
                s_lo, s_hi = J - g_lo, J - g_hi
                if s_lo == s_hi:
                    best = min(d_lo, d_hi)
                else:
                    lam_star = (d_hi - d_lo + s_lo * lo_l
                                - s_hi * hi_l) / (s_lo - s_hi)
                    best = d_lo + s_lo * (lam_star - lo_l)
            bounds.append(sign * best)
        den = w * a
        out[hist] = (bounds[1] / den if den else ZERO,
                     bounds[0] / den if den else ZERO)
    return out
