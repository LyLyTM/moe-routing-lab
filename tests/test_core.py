import unittest

from moe_routing_lab.core import (
    LinkCost, TopicModel, batch_dilution, calibrate_rho,
    decode_time_per_token, fit_two_scale, horizon_recalls,
    implied_horizon, predictability, predictability_two_scale,
    predictor_recovery, recall, top_m, window_union_size,
)

BASE = 8 / 128


class TestClosedForm(unittest.TestCase):
    def test_predictability_at_zero(self):
        self.assertAlmostEqual(predictability(0, BASE, 0.9), 1.0)

    def test_predictability_decays_to_base(self):
        self.assertAlmostEqual(predictability(10000, BASE, 0.9), BASE,
                               places=6)

    def test_calibrate_rho_inverts(self):
        rho = calibrate_rho(0.90, BASE)
        self.assertAlmostEqual(predictability(1, BASE, rho), 0.90)

    def test_single_exponential_undershoots_far_horizon(self):
        # Khớp P(1)=0,90 bằng một mũ thì P(64) << 0,17 của bài báo.
        rho = calibrate_rho(0.90, BASE)
        self.assertLess(predictability(64, BASE, rho), 0.10)

    def test_implied_horizon(self):
        rho = calibrate_rho(0.90, BASE)
        h = implied_horizon(0.17, BASE, rho)
        self.assertAlmostEqual(predictability(round(h), BASE, rho),
                               0.17, delta=0.02)
        self.assertLess(h, 32)  # chạm 0,17 sớm hơn 64 nhiều

    def test_two_scale_fits_both_anchors(self):
        w, rf, rs = fit_two_scale(0.90, 0.17, 64, BASE)
        self.assertAlmostEqual(
            predictability_two_scale(1, BASE, w, rf, rs), 0.90, places=6)
        self.assertAlmostEqual(
            predictability_two_scale(64, BASE, w, rf, rs), 0.17, delta=0.01)
        self.assertLess(rf, rs)  # thành phần chậm bền hơn

    def test_predictor_recovery_half(self):
        p = predictor_recovery(0.90, BASE, 0.5)
        self.assertAlmostEqual(p, BASE + 0.5 * (0.90 - BASE))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            predictability(-1, BASE, 0.9)
        with self.assertRaises(ValueError):
            calibrate_rho(0.01, BASE)
        with self.assertRaises(ValueError):
            predictor_recovery(0.9, BASE, 1.5)


class TestTopicModel(unittest.TestCase):
    def setUp(self):
        self.model = TopicModel()

    def test_expert_probs_sum_to_one(self):
        for t in range(self.model.n_topics):
            self.assertAlmostEqual(sum(self.model.expert_probs(t)), 1.0)

    def test_marginal_sums_to_one(self):
        self.assertAlmostEqual(sum(self.model.marginal_probs()), 1.0)

    def test_simulate_top_k_and_deterministic(self):
        topics1, routed1 = self.model.simulate(200)
        topics2, routed2 = self.model.simulate(200)
        self.assertEqual(routed1, routed2)
        self.assertTrue(all(len(s) == self.model.top_k for s in routed1))

    def test_posterior_normalized_and_concentrates(self):
        _, routed = self.model.simulate(64)
        belief = self.model.posterior(routed)
        self.assertAlmostEqual(sum(belief), 1.0)
        self.assertGreater(max(belief), 1.0 / self.model.n_topics)

    def test_propagate_mixes_to_uniform(self):
        belief = [1.0] + [0.0] * (self.model.n_topics - 1)
        far = self.model.propagate(belief, 10000)
        for b in far:
            self.assertAlmostEqual(b, 1.0 / self.model.n_topics, places=6)

    def test_top_m_and_recall(self):
        self.assertEqual(top_m([0.1, 0.5, 0.4], 2), frozenset({1, 2}))
        self.assertEqual(recall(frozenset({1, 2}), frozenset({2, 3})), 0.5)

    def test_horizon_recalls_ordering(self):
        r = horizon_recalls(self.model, [1, 64], budget=32, n_tokens=2500)
        # Predictor/oracle thắng marginal rõ ở horizon ngắn, lợi thế
        # co lại ở horizon 64.
        self.assertGreater(r[1]["predictor"], r[1]["marginal"] + 0.2)
        self.assertLess(r[64]["predictor"], r[1]["predictor"])
        self.assertGreaterEqual(r[1]["oracle"] + 0.02, r[1]["predictor"])

    def test_window_union_grows_sublinearly(self):
        u1 = window_union_size(self.model, 1, trials=50)
        u16 = window_union_size(self.model, 16, trials=50)
        self.assertEqual(u1, float(self.model.top_k))
        self.assertGreater(u16, u1)
        self.assertLess(u16, 16 * u1)  # tái dùng expert trong cửa sổ


class TestCostModel(unittest.TestCase):
    def setUp(self):
        self.model = TopicModel()

    def test_fetch_time(self):
        cost = LinkCost(expert_mb=64.0, bandwidth_mb_s=2000.0)
        self.assertAlmostEqual(cost.fetch_s(10), 0.32)

    def test_selective_prefetch_not_worse_than_reactive_much(self):
        d = decode_time_per_token(self.model, LinkCost(), window=16,
                                  predictor_quality=0.5, n_tokens=3000)
        self.assertGreater(d["reactive_s"], 0.02)  # có stall thật
        self.assertGreater(d["saving_frac"], -0.05)

    def test_indiscriminate_prefetch_churns(self):
        # Ngưỡng kỳ vọng dùng quá thấp -> nạp cả cache mỗi cửa sổ,
        # saving âm sâu: churn fetch/evict phá mọi lợi ích overlap.
        d = decode_time_per_token(self.model, LinkCost(), window=16,
                                  predictor_quality=0.5, n_tokens=3000,
                                  min_expected_uses=0.5)
        self.assertLess(d["saving_frac"], -0.2)
        self.assertGreater(d["prefetch_per_token"], 1.0)

    def test_faster_link_shrinks_reactive_stall(self):
        slow = decode_time_per_token(
            self.model, LinkCost(bandwidth_mb_s=500.0), 16, 0.5,
            n_tokens=3000)
        fast = decode_time_per_token(
            self.model, LinkCost(bandwidth_mb_s=32000.0), 16, 0.5,
            n_tokens=3000)
        self.assertLess(fast["reactive_s"], slow["reactive_s"])

    def test_batch_dilution(self):
        self.assertAlmostEqual(batch_dilution(0.14, 1), 0.14)
        self.assertLess(batch_dilution(0.14, 8), 0.14)
        self.assertAlmostEqual(batch_dilution(0.14, 8, overlap=1.0), 0.14)


if __name__ == "__main__":
    unittest.main()
