"""Small, isolated checks for the two neural controls."""
import json
import unittest

import numpy as np

from cbtc_fsp.config import canonical_config
from cbtc_fsp.fair_common import defender_histories
from cbtc_fsp.fast_sim import FastCBTCEnv, pack_params
from cbtc_fsp.neuralfair import (
    _Alphabet, _other_histories, _ppo_grad, _remember, _rollout, _softmax, train_neural,
)


class NeuralFairTests(unittest.TestCase):
    def test_replay_matches_environment_and_local_observations(self):
        cfg = canonical_config()
        env = FastCBTCEnv(cfg)
        params = pack_params(cfg)
        d = _Alphabet(defender_histories(), 5)
        a = _Alphabet(_other_histories(cfg, params[2]), 9)
        rng = np.random.default_rng(1917)
        seeds = rng.integers(2**40, 2**62, size=96, dtype=np.int64)
        draws = rng.random((len(seeds), 10))
        scripts = np.arange(len(seeds), dtype=np.int64) % 6

        def uniform(alphabet):
            p = alphabet.legal / alphabet.legal.sum(1, keepdims=True)
            return np.stack([p, p]).astype(np.float32)

        for selfplay in [False, True]:
            states, actions, scores = _rollout(
                *params, seeds, draws, scripts, selfplay,
                d.edge, d.masks, uniform(d), a.edge, a.masks, uniform(a))
            for i, seed in enumerate(seeds):
                od, oa, md, ma = env.reset(seed)
                hd, ha = (od,), (oa,)
                for t in range(4):
                    self.assertEqual(d.keys[states[0, i, t]], hd)
                    if selfplay:
                        self.assertEqual(a.keys[states[1, i, t]], ha)
                    ad, aa = (int(v) for v in actions[:, i, t])
                    self.assertTrue(md & (1 << ad))
                    self.assertTrue(ma & (1 << aa))
                    od, oa, md, ma, done, _ = env.step(ad, aa)
                    self.assertFalse(done)
                    hd += (ad, od)
                    ha += (aa, oa)
                *_, done, loss = env.step(0, 0)
                self.assertTrue(done)
                self.assertAlmostEqual(scores[i], 8. * (.875 - loss), places=6)

    def test_full_histories_and_exact_budget(self):
        cfg = canonical_config()
        for method in ("NFSP", "PPO"):
            with self.subTest(method=method):
                d, a, stats = train_neural(cfg, method, 1031, 703)
                self.assertEqual(json.loads(json.dumps(stats))["used"], 1031)
                self.check_policy(d, defender_histories(), 5)
                if method == "NFSP":
                    self.check_policy(a, _other_histories(cfg, pack_params(cfg)[2]), 9)
                    for side in ("defender", "opponent"):
                        counters = stats[side]
                        self.assertGreater(counters["br_labels"], 0)
                        self.assertLess(counters["br_labels"], counters["decisions"])
                        self.assertGreater(counters["dqn_updates"], 0)
                        self.assertGreater(counters["sl_updates"], 0)
                else:
                    self.assertIsNone(a)
                    self.assertEqual(sum(stats["scenario_counts"]), 1031)
                    self.assertTrue(all(stats["scenario_counts"]))
                    self.assertGreater(stats["actor_updates"], 0)
                    self.assertEqual(stats["actor_updates"], stats["critic_updates"])
                d2, a2, stats2 = train_neural(cfg, method, 1031, 703)
                self.assertEqual(stats, stats2)
                self.assertEqual(d.table.keys(), d2.table.keys())
                np.testing.assert_array_equal(list(d.table.values()), list(d2.table.values()))
                if a:
                    np.testing.assert_array_equal(list(a.table.values()), list(a2.table.values()))

    def check_policy(self, policy, masks, actions):
        self.assertEqual(policy.table.keys(), masks.keys())
        p = np.array([policy.table[h] for h in masks])
        legal = (np.array(list(masks.values()))[:, None] & (1 << np.arange(actions))) != 0
        self.assertTrue((p >= 0).all())
        self.assertFalse(p[~legal].any())
        np.testing.assert_allclose(p.sum(1), 1., atol=1.e-10)
        x = _Alphabet(masks, actions).x
        self.assertEqual(len(np.unique(x, axis=0)), len(masks))

    def test_clipping_entropy_and_mask(self):
        # For both signs of the advantage a clipped beneficial change is flat.
        p = np.array([[.8, .2, 0.], [.3, .7, 0.]])
        action = np.zeros(2, dtype=int)
        old = np.full(2, .5)
        adv = np.array([1., -1.])
        np.testing.assert_array_equal(_ppo_grad(p, action, old, adv, 0.), 0.)
        g = _ppo_grad(p, action, old, -adv, .01)
        self.assertGreater(g[0, 0], 0)
        self.assertLess(g[1, 0], 0)
        np.testing.assert_array_equal(g[:, 2], 0.)
        np.testing.assert_allclose(g.sum(1), 0., atol=1.e-12)
        logits = np.array([[1., 2., 1.e8]])
        policy = _softmax(logits, np.array([[True, True, False]]))
        self.assertEqual(policy[0, 2], 0.)
        self.assertAlmostEqual(policy.sum(), 1.)

    def test_replay_skips_forced_steps_and_reservoir_is_br_only(self):
        nodes = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
        acts = np.array([[0, 1, 0, 2], [0, 2, 0, 1]], dtype=np.int32)
        masks = np.array([1, 7, 1, 7])
        transitions = np.zeros((4, 3), dtype=np.int32)
        rewards = np.zeros(4)
        reservoir = np.zeros((2, 2), dtype=np.int32)
        counts = _remember(nodes, acts, np.array([.8, .6]), masks,
                           np.array([.04, .6]), np.ones_like(nodes, dtype=float) * .5,
                           transitions, rewards, reservoir, 0, 0)
        self.assertEqual(counts, (4, 2))
        np.testing.assert_array_equal(transitions, [[3, 2, -1], [1, 1, 3], [3, 1, -1], [1, 2, 3]])
        np.testing.assert_allclose(rewards, [.8, 0., .6, 0.])
        np.testing.assert_array_equal(reservoir, [[3, 2], [1, 1]])


if __name__ == "__main__":
    unittest.main()
