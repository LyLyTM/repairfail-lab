"""Ten exact tables on partial identification of watermark failure
risk.  Run: python3 -m benchmarks.bench

All bounds are exact Fractions (Frechet closed forms, a continuous
knapsack for the fixed outcome table, an exact simplex LP for
arbitrary couplings, and an endpoint/Lagrangian DP for bicausal
couplings, cross-checked against the LP in the tests).  Floats appear
only when printing and for standard errors in table 9.
"""

import random
import time
from fractions import Fraction as F
from itertools import product
from math import sqrt

from repairfail.core import (
    bayes_risk_by_length,
    bicausal_risk_bounds_counts,
    coupling_risk_bounds,
    failure_risk_from_coupling,
    frechet_risk_bounds,
    global_j_risk_bounds,
    history_rates,
    independent_coupling,
    joint_success,
    make_policy,
    outcome_rates,
    shared_draw_coupling,
    two_sided_share,
    watermark_policy,
)

S0, S1 = F(1, 5), F(9, 10)


def clamp(p):
    return max(F(1, 20), min(F(19, 20), p))


def signed_pair(T, delta=F(1, 10)):
    P = make_policy(T, F(3, 5), F(0), F(1, 5))
    Q = {
        pre: clamp(p + (delta if sum(pre) * 2 <= len(pre) else -delta))
        for pre, p in P.items()
    }
    return P, Q


def random_count_pair(rng, T):
    tp = [[F(rng.randint(2, 18), 20) for _ in range(t + 1)]
          for t in range(T)]
    tq = [[clamp(tp[t][i] + F(rng.randint(-4, 4), 20))
           for i in range(t + 1)] for t in range(T)]
    P = {pre: tp[len(pre)][sum(pre)]
         for t in range(T) for pre in product((0, 1), repeat=t)}
    Q = {pre: tq[len(pre)][sum(pre)]
         for t in range(T) for pre in product((0, 1), repeat=t)}
    return P, Q


def summarise(bounds, hist, A, mean):
    width = sum(hist[h][0] * hist[h][1] * (bounds[h][1] - bounds[h][0])
                for h in hist) / A
    point = sum(hist[h][0] * hist[h][1] for h in hist
                if bounds[h][0] == bounds[h][1]) / A
    return {
        "width": width,
        "point": point,
        "two": two_sided_share(bounds, hist, mean),
        "m1": two_sided_share(bounds, hist, mean, F(1, 100)),
        "m5": two_sided_share(bounds, hist, mean, F(1, 20)),
        "maxhalf": max((bounds[h][1] - bounds[h][0]) / 2 for h in hist),
    }


def pct(x):
    return f"{100 * float(x):.2f}%"


def main():
    t_start = time.time()

    print("== 1. Frechet bounds per history: width of failure risk ==")
    print("rows a=P(base ok), cols b=P(watermark ok); width=(hi-lo)")
    grid = [F(k, 10) for k in range(1, 10)]
    print("      " + "".join(f"b={float(b):.1f}  " for b in grid))
    for a in grid:
        cells = []
        for b in grid:
            lo, hi = frechet_risk_bounds(a, b)
            cells.append(f"{float(hi - lo):.3f} ")
        print(f"a={float(a):.1f}  " + " ".join(cells))
    pinned = sum(1 for a in grid for b in grid
                 if frechet_risk_bounds(a, b)[0]
                 == frechet_risk_bounds(a, b)[1])
    print(f"point-identified cells on 9x9 grid: {pinned}/81 "
          "(only when a or b is extreme)")

    print("\n== 2. Complementary attribution, exact two-history case ==")
    hist = {(0,): (F(1, 2), F(3, 4), F(3, 4)),
            (1,): (F(1, 2), F(3, 4), F(3, 4))}
    J = F(5, 8)
    bounds = global_j_risk_bounds(hist, J)
    print("both histories a=b=3/4, joint table fixed at J=5/8, "
          "mean risk 1/6")
    for h in sorted(bounds):
        print(f"  history {h}: risk in [{bounds[h][0]}, {bounds[h][1]}]")
    print("coupling A puts all loss on history 1 (risks 0, 1/3); "
          "coupling B swaps them; marginals and J identical")
    print(f"two-sided share {pct(two_sided_share(bounds, hist, F(1, 6)))}, "
          f"margin 5pp {pct(two_sided_share(bounds, hist, F(1, 6), F(1, 20)))}")

    print("\n== 3. Tightening ladder, T=3 signed watermark, depth 3 ==")
    T = 3
    P, Q = signed_pair(T)
    A = outcome_rates(P, T, S0, S1)
    B = outcome_rates(Q, T, S0, S1)
    J = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
    mean = (A - J) / A
    hist = history_rates(P, Q, T, S0, S1, T)
    print(f"A={float(A):.4f} B={float(B):.4f} J={float(J):.4f} "
          f"mean risk={float(mean):.4f}")
    ladders = [
        ("Frechet per history",
         {h: frechet_risk_bounds(a, b) for h, (w, a, b) in hist.items()}),
        ("+ fixed outcome table J", global_j_risk_bounds(hist, J)),
        ("arbitrary coupling LP",
         coupling_risk_bounds(P, Q, T, S0, S1, T, J, bicausal=False)),
        ("bicausal coupling DP",
         bicausal_risk_bounds_counts(P, Q, T, S0, S1, T, J)),
        ("bicausal, J not fixed",
         bicausal_risk_bounds_counts(P, Q, T, S0, S1, T, J, fix_j=False)),
    ]
    for name, bd in ladders:
        s = summarise(bd, hist, A, mean)
        print(f"  {name:26s} width {float(s['width']):.4f} "
              f"point-id {pct(s['point'])} two-sided {pct(s['two'])} "
              f"margin5 {pct(s['m5'])}")

    print("\n== 4. Census: random count-policy pairs, T=6, depth 6 ==")
    rng = random.Random(11)
    pairs = [random_count_pair(rng, 6) for _ in range(12)]
    agg = {"width": F(0), "point": F(0), "two": F(0), "m1": F(0),
           "m5": F(0), "mean": F(0)}
    for P, Q in pairs:
        A = outcome_rates(P, 6, S0, S1)
        J = joint_success(shared_draw_coupling(P, Q, 6), S0, S1)
        mean = (A - J) / A
        hist = history_rates(P, Q, 6, S0, S1, 6)
        bd = bicausal_risk_bounds_counts(P, Q, 6, S0, S1, 6, J)
        s = summarise(bd, hist, A, mean)
        for k in ("width", "point", "two", "m1", "m5"):
            agg[k] += s[k] / len(pairs)
        agg["mean"] += mean / len(pairs)
    print(f"12 pairs, mean failure risk {float(agg['mean']):.4f}, "
          f"avg bound width {float(agg['width']):.4f}, "
          f"point-identified mass {pct(agg['point'])}")
    print(f"two-sided share {pct(agg['two'])}, margin 1pp {pct(agg['m1'])}, "
          f"margin 5pp {pct(agg['m5'])}")
    print("(paper, real policies: 22.45% two-sided, 1.48% at 5pp margin; "
          "toy census only, not a replication)")

    print("\n== 5. Depth ladder, T=6, 6 random pairs ==")
    rng = random.Random(23)
    pairs6 = [random_count_pair(rng, 6) for _ in range(6)]
    for depth in range(1, 7):
        agg = {"width": F(0), "two": F(0), "m5": F(0), "maxhalf": F(0)}
        for P, Q in pairs6:
            A = outcome_rates(P, 6, S0, S1)
            J = joint_success(shared_draw_coupling(P, Q, 6), S0, S1)
            mean = (A - J) / A
            hist = history_rates(P, Q, 6, S0, S1, depth)
            bd = bicausal_risk_bounds_counts(P, Q, 6, S0, S1, depth, J)
            s = summarise(bd, hist, A, mean)
            for k in agg:
                agg[k] += s[k] / len(pairs6)
        print(f"  depth {depth}: width {float(agg['width']):.4f} "
              f"max half-width {float(agg['maxhalf']):.4f} "
              f"two-sided {pct(agg['two'])} margin5 {pct(agg['m5'])}")

    print("\n== 6. Bayes prediction risk vs attribution regret ==")
    risks = bayes_risk_by_length(F(1, 2), F(4, 5), F(1, 5),
                                 F(9, 10), F(1, 10), 8)
    print("squared-loss Bayes risk predicting success from t bits: "
          + " ".join(f"{float(r):.4f}" for r in risks))
    print("nonincreasing in t, limit = within-type variance 0.09; "
          "table 5 shows attribution half-width growing with depth "
          "instead (more histories, each less identified)")

    print("\n== 7. Watermark strength, signed shift, T=6 depth 6 ==")
    for delta in [F(0), F(1, 40), F(1, 20), F(1, 10), F(1, 5), F(3, 10)]:
        P, Q = signed_pair(6, delta)
        A = outcome_rates(P, 6, S0, S1)
        B = outcome_rates(Q, 6, S0, S1)
        J = joint_success(shared_draw_coupling(P, Q, 6), S0, S1)
        mean = (A - J) / A if A else F(0)
        hist = history_rates(P, Q, 6, S0, S1, 6)
        bd = bicausal_risk_bounds_counts(P, Q, 6, S0, S1, 6, J)
        s = summarise(bd, hist, A, mean)
        print(f"  delta {float(delta):.3f}: A {float(A):.4f} "
              f"B {float(B):.4f} mean risk {float(mean):.4f} "
              f"width {float(s['width']):.4f} two-sided {pct(s['two'])} "
              f"margin5 {pct(s['m5'])}")

    print("\n== 8. Uniform downward watermark: J = B exactly ==")
    T = 6
    P = make_policy(T, F(3, 5), F(0), F(1, 5))
    for delta in [F(1, 20), F(1, 10), F(1, 5)]:
        Q = watermark_policy(P, delta)
        A = outcome_rates(P, T, S0, S1)
        B = outcome_rates(Q, T, S0, S1)
        J = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
        mean = (A - J) / A
        hist = history_rates(P, Q, T, S0, S1, T)
        bd = bicausal_risk_bounds_counts(P, Q, T, S0, S1, T, J)
        s = summarise(bd, hist, A, mean)
        print(f"  delta {float(delta):.2f}: J-B = {J - B}, "
              f"mean risk {float(mean):.4f}, width {float(s['width']):.4f}, "
              f"two-sided {pct(s['two'])}")

    print("\n== 9. Estimation error vs identification width ==")
    # Signed pair T=6: sampling n paired runs estimates A, J with
    # standard errors ~ sqrt(p(1-p)/n); compare with bound width.
    P, Q = signed_pair(6, F(1, 10))
    A = outcome_rates(P, 6, S0, S1)
    J = joint_success(shared_draw_coupling(P, Q, 6), S0, S1)
    mean = (A - J) / A
    hist = history_rates(P, Q, 6, S0, S1, 6)
    bd = bicausal_risk_bounds_counts(P, Q, 6, S0, S1, 6, J)
    s = summarise(bd, hist, A, mean)
    print(f"identification width (avg) {float(s['width']):.4f}, "
          f"max half-width {float(s['maxhalf']):.4f}, "
          f"mean risk {float(mean):.4f}")
    for n in [34, 100, 612, 1000, 10000]:
        se = sqrt(float(J) * (1 - float(J)) / n) / float(A)
        print(f"  n={n:6d} paired runs: SE of mean risk ~ {se:.4f} "
              f"({se / float(s['width']):.2f}x avg identification width)")

    print("\n== 10. Shared-draw point estimate vs bounds; scaling ==")
    rng = random.Random(31)
    flip_mass = F(0)
    total_mass = F(0)
    indep_outside = F(0)
    for _ in range(6):
        P, Q = random_count_pair(rng, 6)
        A = outcome_rates(P, 6, S0, S1)
        coup = shared_draw_coupling(P, Q, 6)
        J = joint_success(coup, S0, S1)
        mean = (A - J) / A
        hist = history_rates(P, Q, 6, S0, S1, 6)
        bd = bicausal_risk_bounds_counts(P, Q, 6, S0, S1, 6, J)
        risks = failure_risk_from_coupling(coup, S0, S1, 6)
        indep = failure_risk_from_coupling(
            independent_coupling(P, Q, 6), S0, S1, 6)
        for h, (w, a, b) in hist.items():
            mass = w * a
            total_mass += mass
            lo, hi = bd[h]
            if (risks[h] - mean) * (lo - mean) < 0 or \
               (risks[h] - mean) * (hi - mean) < 0:
                if lo < mean < hi:
                    flip_mass += mass
            if indep[h] < lo or indep[h] > hi:
                indep_outside += mass
    print(f"shared-draw risk on opposite side of mean from some "
          f"admissible coupling: {pct(flip_mass / total_mass)} of "
          f"baseline success mass")
    print(f"independent-coupling risk outside bicausal+J bounds: "
          f"{pct(indep_outside / total_mass)} (it moves J, so the "
          f"fixed table excludes it)")
    for T in [2, 3, 4, 6, 8]:
        P, Q = signed_pair(T)
        J = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
        t0 = time.time()
        bicausal_risk_bounds_counts(P, Q, T, S0, S1, T, J)
        print(f"  T={T}: {2 ** T} histories, count-DP bounds in "
              f"{time.time() - t0:.2f}s (LP would need "
              f"{4 ** T} variables)")

    print(f"\ntotal {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
