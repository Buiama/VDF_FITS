"""Шаг 6b: расширение «окно с таймаутом» (модель в симуляторе).  python -m unittest r3v.tests.test_timeout -v"""
import dataclasses
import unittest

from r3v.adversary import crash_policy, dos_policy, first_stall_round
from r3v.eligibility import advance
from r3v.light import LightParams
from r3v.sim import SimConfig, build_light, summarise, theory
from r3v.timeout import TimeoutLightProtocol, TimeoutNode, build_light_timeout

THETA = 10.0


def protocol(n_w=3, theta=THETA, max_windows=None, difficulty=20):
    return TimeoutLightProtocol(LightParams(n_w=n_w, difficulty=difficulty, salt=1), theta, max_windows)


class TestRules(unittest.TestCase):
    def setUp(self):
        self.p = protocol()
        self.g = self.p.genesis_state(12)          # окна: [0 1 2] [3 4 5] [6 7 8] [9 10 11]

    def block(self, creator, timestamp, state=None):
        return self.p.produce_block(creator, state or self.g, timestamp=timestamp)

    def test_window_and_epoch(self):
        self.assertEqual([self.p.window_index(self.g, i) for i in (0, 2, 3, 8, 11)], [0, 0, 1, 2, 3])
        self.assertEqual([self.p.epoch(self.g, ts) for ts in (0.5, 9.9, 10.0, 25.0, 31.0)], [0, 0, 1, 2, 3])

    def test_first_window_is_eligible_at_any_time(self):
        for ts in (0.5, 9.0, 50.0):
            self.assertIsNone(self.p.validate(self.g, self.block(1, ts)))

    def test_later_windows_become_eligible_only_after_their_timeout(self):
        self.assertEqual(self.p.validate(self.g, self.block(4, 9.9)), "creator not eligible")
        self.assertIsNone(self.p.validate(self.g, self.block(4, 10.5)))
        self.assertEqual(self.p.validate(self.g, self.block(7, 15.0)), "creator not eligible")   # окно 2: с 20
        self.assertIsNone(self.p.validate(self.g, self.block(7, 20.5)))

    def test_other_validity_rules(self):
        good = self.block(1, 5.0)
        self.assertEqual(self.p.validate(self.g, dataclasses.replace(good, height=2)), "wrong height")
        self.assertEqual(self.p.validate(self.g, dataclasses.replace(good, prev_hash=b"x" * 32)), "wrong parent")
        self.assertEqual(self.p.validate(self.g, self.block(1, 0.0)), "timestamp not after parent")
        self.assertEqual(self.p.check_integrity(dataclasses.replace(good, timestamp=6.0)), "block hash mismatch")

    def test_timestamp_is_part_of_the_hash(self):
        self.assertNotEqual(self.block(1, 5.0).hash, self.block(1, 5.5).hash)

    def test_queue_rotates_by_the_widened_window(self):
        for creator, ts, shift in [(1, 5.0, 3), (1, 12.0, 6), (4, 12.0, 6), (7, 25.0, 9)]:
            state = self.p.apply(self.g, self.block(creator, ts))
            self.assertEqual(state.queue, advance(self.g.queue, shift), (creator, ts))
            self.assertEqual((state.height, state.timestamp), (1, ts))

    def test_window_wider_than_the_queue_rotates_a_full_circle(self):
        p = protocol(n_w=3)
        g = p.genesis_state(5)
        state = p.apply(g, p.produce_block(3, g, timestamp=30.0))      # epoch 3: 12 мест > 5 => полный круг
        self.assertEqual(state.queue, g.queue)

    def test_max_windows_truncates_the_widening(self):
        p = protocol(max_windows=1)
        g = p.genesis_state(12)
        self.assertEqual(p.validate(g, p.produce_block(4, g, timestamp=10.5)), None)
        self.assertEqual(p.validate(g, p.produce_block(7, g, timestamp=99.0)), "creator not eligible")

    def test_theta_must_be_positive(self):
        with self.assertRaises(ValueError):
            protocol(theta=0)


class TestLivenessRestored(unittest.TestCase):
    def cfg(self, **kw):
        base = dict(nodes=30, n_w=3, difficulty=20, delay=1.0, blocks=200, seed=3)
        base.update(kw)
        return SimConfig(**base)

    def test_first_window_crashed_stalls_the_original_but_not_the_extension(self):
        crashed = {0, 1, 2}
        original = build_light(self.cfg())
        original.disabled = crash_policy(crashed)
        original.run()
        self.assertTrue(original.stalled)
        self.assertEqual(original.max_height_created, 0)

        extended = build_light_timeout(self.cfg(), theta=40.0)
        extended.disabled = crash_policy(crashed)
        extended.run()
        self.assertFalse(extended.stalled)
        self.assertGreaterEqual(summarise(extended).height, 200)
        first = extended.nodes[5].ledger.main_chain()[0]
        self.assertGreaterEqual(first.timestamp, 40.0)                       # первый блок ждал таймаута
        self.assertGreaterEqual(first.creator, 3)

    def test_every_random_crash_pattern_that_stalled_now_survives(self):
        import random
        rng = random.Random(5)
        stalled_before = 0
        for _ in range(12):
            crashed = set(rng.sample(range(30), 20))                         # 2/3 узлов
            if first_stall_round(30, 3, crashed) is not None:
                stalled_before += 1
            sim = build_light_timeout(self.cfg(blocks=120), theta=30.0)
            sim.disabled = crash_policy(crashed)
            sim.run()
            self.assertFalse(sim.stalled, crashed)
        self.assertGreater(stalled_before, 0)                                # в выборке были наборы, убивающие оригинал

    def test_targeted_dos_of_the_whole_window_is_survivable(self):
        sim = build_light_timeout(self.cfg(blocks=150), theta=30.0)
        sim.disabled = dos_policy(3)
        sim.run()
        self.assertFalse(sim.stalled)

    def test_dead_windows_cost_about_theta_each(self):
        crashed = {0, 1, 2}
        cfg = self.cfg(blocks=300, delay=1.0)
        sim = build_light_timeout(cfg, theta=40.0)
        sim.disabled = crash_policy(crashed)
        sim.run()
        chain = sim.nodes[5].ledger.main_chain()
        protocol = sim.nodes[5].protocol
        normal, widened = [], []
        for previous, block in zip(chain, chain[1:]):
            gap = block.timestamp - previous.timestamp
            (widened if protocol.epoch(sim.nodes[5].ledger.state(block.prev_hash), block.timestamp) >= 1 else normal).append(gap)
        self.assertGreater(len(widened), 10)                                 # окно 0 мертво раз в 10 раундов
        expected, _ = theory(cfg)                                            # delay + среднее время первого из n_w кандидатов
        self.assertAlmostEqual(sum(normal) / len(normal), expected, delta=0.15 * expected)
        # раунд с мёртвым окном: ждём theta, затем те же n_w кандидатов следующего окна
        self.assertAlmostEqual(sum(widened) / len(widened), 40.0 + expected, delta=0.15 * (40.0 + expected))


class TestNoFailures(unittest.TestCase):
    def test_a_generous_timeout_changes_nothing(self):
        cfg = SimConfig(nodes=30, n_w=3, difficulty=40, delay=2.0, blocks=1500, seed=2)
        sim = build_light_timeout(cfg, theta=400.0)
        sim.run()
        s = summarise(sim)
        interval, bph = theory(cfg)
        self.assertAlmostEqual(s.blocks_per_height, bph, delta=0.04)
        self.assertAlmostEqual(s.mean_interval, interval, delta=0.05 * interval)

    def test_nodes_agree_on_the_chain(self):
        sim = build_light_timeout(SimConfig(nodes=12, n_w=3, difficulty=20, delay=1.0, blocks=200, seed=4), theta=15.0)
        sim.disabled = crash_policy({0, 1, 2, 6})
        sim.run()
        chains = [[b.hash for b in n.ledger.main_chain()[:-3]] for n in sim.nodes]
        self.assertTrue(all(c == chains[0] for c in chains))

    def test_same_seed_same_run(self):
        runs = []
        for _ in range(2):
            sim = build_light_timeout(SimConfig(nodes=12, n_w=3, difficulty=20, delay=1.0, blocks=100, seed=4), theta=15.0)
            sim.run()
            runs.append(sim.created)
        self.assertEqual(runs[0], runs[1])


if __name__ == "__main__":
    unittest.main()
