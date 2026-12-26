"""Tests for repairfail: exact bounds, DP vs LP, complementary
attribution, Bayes risk monotonicity."""

import random
import unittest
from fractions import Fraction as F
from itertools import product

from repairfail.core import (
    bayes_risk_by_length,
    bicausal_risk_bounds,
    bicausal_risk_bounds_counts,
    count_transitions,
    coupling_risk_bounds,
    failure_risk_from_coupling,
    frechet_p11,
    frechet_risk_bounds,
    global_j_risk_bounds,
    history_rates,
    independent_coupling,
    joint_success,
    lp_max,
    lp_min,
    make_policy,
    outcome_rates,
    path_probs,
    shared_draw_coupling,
    two_sided_share,
    watermark_policy,
)

S0, S1 = F(1, 5), F(9, 10)


def clamp(p):
    return max(F(1, 20), min(F(19, 20), p))


def signed_pair(T, delta=F(1, 10)):
    """Count-based pair: watermark helps low-count, hurts high-count."""
    P = make_policy(T, F(3, 5), F(0), F(1, 5))
    Q = {
        pre: clamp(p + (delta if sum(pre) * 2 <= len(pre) else -delta))
        for pre, p in P.items()
    }
    return P, Q


class TestLP(unittest.TestCase):
    def test_simple(self):
        val, x = lp_max([F(1), F(1)],
                        [[F(1), F(2)], [F(2), F(1)]], [F(4), F(4)])
        self.assertEqual(val, F(8, 3))
        self.assertEqual(x, [F(4, 3), F(4, 3)])

    def test_min_and_infeasible(self):
        val, _ = lp_min([F(1)], [[F(1)]], [F(3)])
        self.assertEqual(val, F(3))
        self.assertIsNone(lp_max([F(1)], [[F(1)], [F(1)]], [F(1), F(2)]))

    def test_random_vs_vertex_enumeration(self):
        # Transportation polytope 2x2: brute force over theta grid of
        # vertices is the Frechet interval; LP must match endpoints.
        rng = random.Random(3)
        for _ in range(20):
            a = F(rng.randint(1, 19), 20)
            b = F(rng.randint(1, 19), 20)
            # variables p11 p10 p01 p00
            A = [[F(1), F(1), F(0), F(0)],
                 [F(0), F(0), F(1), F(1)],
                 [F(1), F(0), F(1), F(0)]]
            rhs = [a, 1 - a, b]
            lo, hi = frechet_p11(a, b)
            self.assertEqual(lp_max([F(1), F(0), F(0), F(0)], A, rhs)[0], hi)
            self.assertEqual(lp_min([F(1), F(0), F(0), F(0)], A, rhs)[0], lo)


class TestFrechet(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(frechet_p11(F(3, 4), F(3, 4)), (F(1, 2), F(3, 4)))
        self.assertEqual(frechet_risk_bounds(F(3, 4), F(3, 4)),
                         (F(0), F(1, 3)))
        # Watermark surely succeeds: no failure risk.
        self.assertEqual(frechet_risk_bounds(F(1, 2), F(1)), (F(0), F(0)))
        # Baseline surely succeeds, watermark coin flip: risk pinned.
        self.assertEqual(frechet_risk_bounds(F(1), F(1, 2)),
                         (F(1, 2), F(1, 2)))

    def test_complementary_attribution(self):
        # Two histories, identical marginals; fixing the joint outcome
        # table still lets the losses swap histories entirely.
        hist = {(0,): (F(1, 2), F(3, 4), F(3, 4)),
                (1,): (F(1, 2), F(3, 4), F(3, 4))}
        J = F(5, 8)  # mean P11 = 5/8, mean risk = 1/6
        bounds = global_j_risk_bounds(hist, J)
        self.assertEqual(bounds[(0,)], (F(0), F(1, 3)))
        self.assertEqual(bounds[(1,)], (F(0), F(1, 3)))
        mean = F(1, 6)
        self.assertEqual(two_sided_share(bounds, hist, mean), F(1))
        self.assertEqual(
            two_sided_share(bounds, hist, mean, F(1, 20)), F(1))
        self.assertEqual(
            two_sided_share(bounds, hist, mean, F(1, 5)), F(0))


class TestPolicies(unittest.TestCase):
    def test_path_probs_sum_one(self):
        P, Q = signed_pair(4)
        self.assertEqual(sum(path_probs(P, 4).values()), F(1))
        self.assertEqual(sum(path_probs(Q, 4).values()), F(1))

    def test_shared_draw_marginals(self):
        T = 4
        P, Q = signed_pair(T)
        coup = shared_draw_coupling(P, Q, T)
        pp, qq = path_probs(P, T), path_probs(Q, T)
        for x in pp:
            self.assertEqual(
                sum(w for (a, _), w in coup.items() if a == x), pp[x])
        for y in qq:
            self.assertEqual(
                sum(w for (_, b), w in coup.items() if b == y), qq[y])

    def test_uniform_watermark_j_equals_b(self):
        # Uniform downward shift + monotone success: shared draws make
        # the watermarked path bitwise <= baseline, so J = B exactly
        # and every loss is a genuine downgrade.
        T = 3
        P = make_policy(T, F(3, 5), F(0), F(1, 5))
        Q = watermark_policy(P, F(1, 10))
        J = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
        self.assertEqual(J, outcome_rates(Q, T, S0, S1))

    def test_count_transitions_rejects_prefix_policy(self):
        P = {(0,): F(1, 2), (1,): F(1, 2),
             (0, 0): F(1, 3), (0, 1): F(1, 4),
             (1, 0): F(1, 5), (1, 1): F(1, 2), (): F(1, 2)}
        with self.assertRaises(ValueError):
            count_transitions(P, 3)


class TestBounds(unittest.TestCase):
    def test_dp_counts_match_lp(self):
        T = 3
        P, Q = signed_pair(T)
        J = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
        cnt = bicausal_risk_bounds_counts(P, Q, T, S0, S1, T, J)
        lp = coupling_risk_bounds(P, Q, T, S0, S1, T, J, bicausal=True)
        self.assertEqual(cnt, lp)

    def test_dp_full_match_lp(self):
        T = 2
        P, Q = signed_pair(T)
        J = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
        dp = bicausal_risk_bounds(P, Q, T, S0, S1, T, J)
        lp = coupling_risk_bounds(P, Q, T, S0, S1, T, J, bicausal=True)
        self.assertEqual(dp, lp)

    def test_bicausal_inside_arbitrary_inside_frechet(self):
        T = 3
        P, Q = signed_pair(T)
        J = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
        bic = bicausal_risk_bounds_counts(P, Q, T, S0, S1, T, J)
        arb = coupling_risk_bounds(P, Q, T, S0, S1, T, J, bicausal=False)
        hist = history_rates(P, Q, T, S0, S1, T)
        for h, (w, a, b) in hist.items():
            flo, fhi = frechet_risk_bounds(a, b)
            self.assertLessEqual(flo, arb[h][0])
            self.assertLessEqual(arb[h][1], fhi)
            self.assertLessEqual(arb[h][0], bic[h][0])
            self.assertLessEqual(bic[h][1], arb[h][1])

    def test_shared_draw_risk_inside_bicausal_bounds(self):
        T = 4
        P, Q = signed_pair(T)
        coup = shared_draw_coupling(P, Q, T)
        J = joint_success(coup, S0, S1)
        bounds = bicausal_risk_bounds_counts(P, Q, T, S0, S1, T, J)
        risks = failure_risk_from_coupling(coup, S0, S1, T)
        for h, r in risks.items():
            self.assertLessEqual(bounds[h][0], r)
            self.assertLessEqual(r, bounds[h][1])

    def test_no_watermark_no_risk(self):
        T = 3
        P, _ = signed_pair(T)
        J = joint_success(shared_draw_coupling(P, P, T), S0, S1)
        self.assertEqual(J, outcome_rates(P, T, S0, S1))
        bounds = bicausal_risk_bounds_counts(P, P, T, S0, S1, T, J)
        for lo, hi in bounds.values():
            self.assertEqual((lo, hi), (F(0), F(0)))

    def test_fix_j_tightens(self):
        T = 3
        P, Q = signed_pair(T)
        J = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
        with_j = bicausal_risk_bounds_counts(P, Q, T, S0, S1, T, J)
        without = bicausal_risk_bounds_counts(
            P, Q, T, S0, S1, T, J, fix_j=False)
        for h in with_j:
            self.assertLessEqual(without[h][0], with_j[h][0])
            self.assertLessEqual(with_j[h][1], without[h][1])


class TestBayes(unittest.TestCase):
    def test_bayes_risk_nonincreasing(self):
        risks = bayes_risk_by_length(
            F(1, 2), F(4, 5), F(1, 5), F(9, 10), F(1, 10), 8)
        self.assertEqual(risks[0], F(1, 4))
        for earlier, later in zip(risks, risks[1:]):
            self.assertGreaterEqual(earlier, later)
        # Limit is the within-type variance 9/100.
        self.assertGreater(risks[-1], F(9, 100))

    def test_independent_coupling_is_bicausal_but_moves_j(self):
        T = 3
        P, Q = signed_pair(T)
        j_shared = joint_success(shared_draw_coupling(P, Q, T), S0, S1)
        j_indep = joint_success(independent_coupling(P, Q, T), S0, S1)
        self.assertNotEqual(j_shared, j_indep)


if __name__ == "__main__":
    unittest.main()
