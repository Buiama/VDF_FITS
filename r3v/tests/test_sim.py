"""Шаг 4: лёгкий протокол и симулятор.  python -m unittest r3v.tests.test_sim -v"""
import math
import unittest
from statistics import mean

from r3v.eligibility import advance
from r3v.ledger import AddStatus, Ledger
from r3v.light import LightParams, LightProtocol
from r3v.sim import CachedProtocol, SimConfig, build_light, build_real, summarise, theory
from r3v.testing import make_test_group


class TestLightProtocol(unittest.TestCase):
    def setUp(self):
        self.protocol = LightProtocol(LightParams(n_w=2, difficulty=20, salt=1))
        self.genesis = self.protocol.genesis_state(6)

    def test_steps_are_deterministic_and_geometric(self):
        self.assertEqual(self.protocol.steps(b"a", 3), self.protocol.steps(b"a", 3))
        ts = [self.protocol.steps(f"parent-{i}".encode(), i % 7) for i in range(4000)]
        self.assertGreaterEqual(min(ts), 1)
        m = mean(ts)
        self.assertTrue(20 - 2.0 <= m <= 20 + 2.0, f"mean = {m:.2f}")          # SE ~ 0.3, граница ~ 6 SE
        self.assertAlmostEqual(sum(1 for t in ts if t == 1) / len(ts), 1 / 20, delta=0.015)

    def test_difficulty_one_is_always_one_step(self):
        protocol = LightProtocol(LightParams(n_w=2, difficulty=1))
        self.assertEqual(protocol.steps(b"x", 0), 1)

    def test_queue_matches_the_real_rotation(self):
        state = self.genesis
        queue = state.queue
        for _ in range(7):
            block = self.protocol.produce_block(self.protocol.candidates(state)[0], state)
            state = self.protocol.apply(state, block)
            queue = advance(queue, 2)
            self.assertEqual(state.queue, queue)

    def test_validation_rules(self):
        state = self.genesis
        block = self.protocol.produce_block(0, state)
        self.assertIsNone(self.protocol.validate(state, block))
        self.assertEqual(self.protocol.validate(state, self.protocol.produce_block(5, state)), "creator not eligible")
        import dataclasses
        self.assertEqual(self.protocol.check_integrity(dataclasses.replace(block, t=block.t + 1)), "block hash mismatch")

    def test_the_real_ledger_works_with_light_blocks(self):
        ledger = Ledger(self.protocol, self.genesis)
        a = self.protocol.produce_block(0, self.genesis)
        b = self.protocol.produce_block(1, self.genesis)
        self.assertTrue(ledger.add_block(a).new_tip)
        self.assertFalse(ledger.add_block(b).new_tip)                    # равная высота: остаётся первый
        child = self.protocol.produce_block(2, ledger.state(b.hash))
        result = ledger.add_block(child)
        self.assertEqual((result.new_tip, result.reorg_depth), (True, 1))
        self.assertEqual(ledger.add_block(a).status, AddStatus.DUPLICATE)


class TestSimulationLight(unittest.TestCase):
    def test_same_seed_same_run(self):
        cfg = SimConfig(nodes=12, n_w=3, difficulty=30, delay=2.0, blocks=150, seed=4)
        runs = []
        for _ in range(2):
            sim = build_light(cfg)
            sim.run()
            runs.append(sim.created)
        self.assertEqual(runs[0], runs[1])
        other = build_light(SimConfig(nodes=12, n_w=3, difficulty=30, delay=2.0, blocks=150, seed=5))
        other.run()
        self.assertNotEqual(runs[0], other.created)

    def test_all_nodes_end_on_the_same_chain(self):
        sim = build_light(SimConfig(nodes=10, n_w=2, difficulty=20, delay=1.5, blocks=200, seed=2))
        sim.run()
        chains = [[b.hash for b in n.ledger.main_chain()[:-2]] for n in sim.nodes]   # последние высоты могут отличаться на tie
        self.assertTrue(all(c == chains[0] for c in chains))
        self.assertGreaterEqual(summarise(sim).height, 200)

    def test_matches_theory_for_several_settings(self):
        for n_w, D, delay in [(3, 60, 0.0), (3, 60, 2.0), (2, 30, 3.0), (5, 20, 1.0)]:
            with self.subTest(n_w=n_w, D=D, delay=delay):
                cfg = SimConfig(nodes=30, n_w=n_w, difficulty=D, step_time=1.0, delay=delay, blocks=3000, seed=1)
                sim = build_light(cfg)
                sim.run()
                s = summarise(sim)
                interval, bph = theory(cfg)
                self.assertAlmostEqual(s.blocks_per_height, bph, delta=0.03)
                self.assertAlmostEqual(s.mean_interval, interval, delta=0.04 * interval)

    def test_theory_degenerate_case(self):
        interval, bph = theory(SimConfig(n_w=3, difficulty=1, delay=0.0))
        self.assertEqual((interval, bph), (1.0, 3.0))

    def test_messages_per_block_is_linear_in_nodes(self):
        sim = build_light(SimConfig(nodes=15, n_w=3, difficulty=30, delay=1.0, blocks=100, seed=1))
        sim.run()
        self.assertEqual(summarise(sim).messages_per_block, 14)

    def test_slots_are_balanced_and_wins_follow_chance(self):
        sim = build_light(SimConfig(nodes=12, n_w=3, difficulty=30, delay=1.0, blocks=1200, seed=3))
        sim.run()
        s = summarise(sim)
        self.assertLessEqual(max(s.slots.values()) - min(s.slots.values()), 1)
        self.assertLess(s.cv_observed, 2.0 * s.cv_expected)        # доли блоков разбросаны как у честной лотереи
        self.assertGreater(s.cv_observed, 0.3 * s.cv_expected)

    def test_a_faster_node_wins_more_often(self):
        cfg = SimConfig(nodes=12, n_w=3, difficulty=30, delay=1.0, blocks=1500, seed=3, speeds={0: 4.0})
        sim = build_light(cfg)
        sim.run()
        s = summarise(sim)
        others = mean(v for k, v in s.wins.items() if k != 0)
        self.assertGreater(s.wins[0], 1.8 * others)
        self.assertLessEqual(max(s.slots.values()) - min(s.slots.values()), 1)   # слоты при этом по-прежнему поровну


class TestSimulationReal(unittest.TestCase):
    def test_real_crypto_run_agrees_across_nodes(self):
        cfg = SimConfig(nodes=8, n_w=2, difficulty=8, delta=4, step_time=1.0, delay=2.0, blocks=30, seed=7)
        sim = build_real(cfg, make_test_group(), key_bits=512)
        sim.run()
        s = summarise(sim)
        self.assertGreaterEqual(s.height, 30)
        chains = [[b.hash for b in n.ledger.main_chain()[:-2]] for n in sim.nodes]
        self.assertTrue(all(c == chains[0] for c in chains))
        for block in sim.nodes[0].ledger.main_chain():              # каждый блок прошёл полную проверку Protocol
            parent = sim.nodes[0].ledger.state(block.prev_hash)
            self.assertIsNone(sim.nodes[0].protocol.validate(parent, block))

    def test_cached_protocol_is_transparent(self):
        cfg = SimConfig(nodes=4, n_w=2, difficulty=8, delta=4, blocks=5, seed=1)
        sim = build_real(cfg, make_test_group(), key_bits=512)
        self.assertIsInstance(sim.nodes[0].protocol, CachedProtocol)
        sim.run()
        node = sim.nodes[0]
        chain = node.ledger.main_chain()
        parent = node.ledger.state(chain[0].prev_hash)
        self.assertIsNone(node.protocol.validate(parent, chain[0]))
        self.assertIs(node.protocol.apply(parent, chain[0]), node.protocol.apply(parent, chain[0]))


if __name__ == "__main__":
    unittest.main()
