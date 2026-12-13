"""Шаг 5a: отказы, целевой DoS и equivocation.  python -m unittest r3v.tests.test_adversary -v"""
import random
import unittest

from r3v.adversary import (EquivocatingNode, crash_policy, dos_policy, first_stall_round, stall_probability,
                           stall_probability_exact)
from r3v.ledger import AddStatus, Ledger
from r3v.sim import SimConfig, build_light, build_real, summarise, theory
from r3v.testing import make_test_group


class TestStallAnalysis(unittest.TestCase):
    def test_known_cases(self):
        self.assertEqual(first_stall_round(6, 2, {0, 1}), 1)
        self.assertEqual(first_stall_round(6, 2, {2, 3}), 2)
        self.assertIsNone(first_stall_round(6, 2, {1, 2}))                    # окна [0,1] [2,3] [4,5]: ни одно не целиком
        self.assertEqual(first_stall_round(7, 3, {6, 0, 1}), 3)               # окна «плывут», если n_w не делит N
        self.assertIsNone(first_stall_round(7, 3, {0, 1}))
        self.assertEqual(first_stall_round(3, 5, {0, 1, 2}), 1)               # окно шире очереди
        self.assertIsNone(first_stall_round(3, 5, {0, 1}))

    def test_n_w_faulty_identities_suffice_in_the_worst_case(self):
        for n, n_w in [(12, 3), (30, 4), (101, 5)]:
            self.assertEqual(first_stall_round(n, n_w, set(range(n_w))), 1)
            self.assertIsNone(first_stall_round(n, n_w, set(range(n_w - 1))))

    def test_exact_formula_against_monte_carlo(self):
        rng = random.Random(1)
        for c in (3, 4, 6, 8):
            exact = stall_probability_exact(12, 3, c)
            mc = stall_probability(12, 3, c, 3000, rng)
            self.assertAlmostEqual(mc, exact, delta=0.03, msg=f"c={c}")
        self.assertEqual(stall_probability_exact(12, 3, 2), 0.0)               # меньше n_w отказавших - остановки нет
        self.assertEqual(stall_probability_exact(12, 3, 12), 1.0)
        with self.assertRaises(ValueError):
            stall_probability_exact(7, 3, 3)

    def test_bigger_window_is_more_robust(self):
        values = [stall_probability_exact(60, n_w, 12) for n_w in (1, 2, 3, 4, 5)]
        self.assertEqual(values, sorted(values, reverse=True))


class TestLivenessInSimulation(unittest.TestCase):
    def run_with(self, crashed, n=12, n_w=3, blocks=120, seed=2, **kw):
        sim = build_light(SimConfig(nodes=n, n_w=n_w, difficulty=20, delay=1.0, blocks=blocks, seed=seed, **kw))
        sim.disabled = crash_policy(crashed)
        sim.run()
        return sim

    def test_chain_halts_exactly_where_the_analysis_predicts(self):
        for crashed, expected in [({3, 4, 5}, 2), ({9, 10, 11}, 4), ({0, 1, 2}, 1)]:
            with self.subTest(crashed=crashed):
                sim = self.run_with(crashed)
                self.assertTrue(sim.stalled)
                self.assertEqual(sim.max_height_created, expected - 1)

    def test_no_full_window_crashed_means_no_stall(self):
        crashed = {0, 1, 3, 4, 6, 7, 9, 10}                                     # по два из трёх в каждом окне: 8 из 12 отказали
        self.assertIsNone(first_stall_round(12, 3, crashed))
        sim = self.run_with(crashed)
        self.assertFalse(sim.stalled)
        self.assertGreaterEqual(summarise(sim).height, 120)

    def test_throughput_degrades_with_crashes_but_chain_lives(self):
        healthy = self.run_with(set())
        # по одному отказавшему в каждом окне: у раунда остаётся n_w - 1 = 2 кандидата
        degraded = self.run_with({0, 3, 6, 9})
        self.assertFalse(degraded.stalled)
        self.assertGreater(summarise(degraded).mean_interval, summarise(healthy).mean_interval)

    def test_real_crypto_stalls_at_the_same_place(self):
        cfg = SimConfig(nodes=6, n_w=2, difficulty=8, delta=4, delay=1.0, blocks=30, seed=3)
        sim = build_real(cfg, make_test_group(), key_bits=512)
        sim.disabled = crash_policy({2, 3})
        sim.run()
        self.assertTrue(sim.stalled)
        self.assertEqual(sim.max_height_created, 1)


class TestTargetedDoS(unittest.TestCase):
    def test_throughput_matches_theory_with_fewer_candidates(self):
        for d in (0, 1, 2):
            with self.subTest(d=d):
                cfg = SimConfig(nodes=30, n_w=3, difficulty=40, delay=2.0, blocks=1500, seed=1)
                sim = build_light(cfg)
                sim.disabled = dos_policy(d)
                sim.run()
                self.assertFalse(sim.stalled)
                expected, _ = theory(SimConfig(nodes=30, n_w=3 - d, difficulty=40, delay=2.0))
                self.assertAlmostEqual(summarise(sim).mean_interval, expected, delta=0.06 * expected)

    def test_knocking_out_all_candidates_halts_the_chain_immediately(self):
        sim = build_light(SimConfig(nodes=30, n_w=3, difficulty=40, delay=2.0, blocks=100, seed=1))
        sim.disabled = dos_policy(3)
        sim.run()
        self.assertTrue(sim.stalled)
        self.assertEqual(sim.max_height_created, 0)


class TestEquivocation(unittest.TestCase):
    def test_twin_is_valid_and_distinct(self):
        from r3v.tests.world import make_world, race
        w = make_world()
        block = race(w, w.genesis)
        twin = w.protocol.produce_block(w.sk_of(block.creator), w.genesis, payload=(b"equivocation",))
        self.assertNotEqual(block.hash, twin.hash)
        self.assertEqual((block.vrf_output, block.t, block.s), (twin.vrf_output, twin.t, twin.s))   # то же решение puzzle
        self.assertIsNone(w.protocol.validate(w.genesis, twin))
        ledger = Ledger(w.protocol, w.genesis)
        self.assertEqual(ledger.add_block(block).status, AddStatus.ACCEPTED)
        self.assertEqual(ledger.add_block(twin).status, AddStatus.ACCEPTED)
        self.assertFalse(ledger.add_block(twin).new_tip)

    def make(self, fraction, seed=1, nodes=20, blocks=1500, delay=2.0):
        rng = random.Random(100 + seed)
        byz = set(rng.sample(range(1, nodes), round(fraction * nodes)))          # узел 0 - честный наблюдатель
        cfg = SimConfig(nodes=nodes, n_w=3, difficulty=60, delay=delay, blocks=blocks, seed=seed)
        sim = build_light(cfg, node_classes={i: EquivocatingNode for i in byz})
        sim.run()
        return sim, summarise(sim)

    def test_equivocation_inflates_forks(self):
        _, honest = self.make(0.0)
        _, attacked = self.make(0.4)
        self.assertGreater(attacked.blocks_per_height, honest.blocks_per_height + 0.05)
        self.assertGreater(attacked.fork_heights, honest.fork_heights)

    def test_nodes_still_converge(self):
        sim, s = self.make(0.4, blocks=600)
        self.assertGreaterEqual(s.height, 600)
        chains = [[b.hash for b in n.ledger.main_chain()[:-3]] for n in sim.nodes]
        self.assertTrue(all(c == chains[0] for c in chains))

    def test_zero_fraction_equals_the_honest_baseline(self):
        sim, s = self.make(0.0)
        cfg = SimConfig(nodes=20, n_w=3, difficulty=60, delay=2.0, blocks=1500, seed=1)
        base = build_light(cfg)
        base.run()
        self.assertEqual(sim.created, base.created)


if __name__ == "__main__":
    unittest.main()
