"""Шаг 5b: атака приватной цепочкой - модель гонки и структурные проверки на настоящем протоколе.
python -m unittest r3v.tests.test_private_attack -v
"""
import random
import unittest

from r3v.eligibility import advance, candidates
from r3v.ledger import AddStatus, Ledger
from r3v.private_attack import (dense_placement, nakamoto_success, race_succeeds, random_placement,
                                start_policies, success_probability, window)
from r3v.tests.world import forge, make_world


class TestSchedule(unittest.TestCase):
    def test_window_formula_matches_the_queue_rotation(self):
        for n, n_w in [(6, 2), (7, 3), (12, 3), (5, 5), (4, 6), (10, 4)]:
            queue = tuple(range(n))
            for h in range(1, 2 * n + 2):
                self.assertEqual(tuple(window(h, n, n_w)), candidates(queue, n_w), (n, n_w, h))
                queue = advance(queue, n_w)


class TestModel(unittest.TestCase):
    def prob(self, adversary, k, start=1, n=12, n_w=3, trials=1500, seed=1, **kw):
        return success_probability(n, n_w, adversary, kw.get("difficulty", 30), kw.get("delay", 2.0), k, start,
                                   trials, random.Random(seed))

    def test_no_adversary_never_wins(self):
        self.assertEqual(self.prob(set(), 1), 0.0)
        self.assertEqual(self.prob(set(), 0), 0.0)

    def test_private_branch_is_stuck_without_an_adversarial_candidate(self):
        # n=12, n_w=3: окна [0 1 2] [3 4 5] ...; адверсарию принадлежит только узел 0 => приватная ветка длиной не более 1
        self.assertEqual(self.prob({0}, 1), 0.0)
        self.assertEqual(self.prob({0}, 3), 0.0)

    def test_everyone_adversarial_means_nothing_to_revert(self):
        everyone = set(range(12))
        self.assertEqual(self.prob(everyone, 1), 0.0)        # публичная цепь стоит на месте: откатывать нечего
        self.assertEqual(self.prob(everyone, 0), 1.0)        # но сама по себе приватная ветка сразу впереди

    def test_dense_region_makes_deep_reverts_likely(self):
        adv = dense_placement(3, 8)
        self.assertGreater(self.prob(adv, 2, n=60, trials=800), 0.8)
        self.assertGreater(self.prob(adv, 6, n=60, trials=800), 0.5)
        shorter = dense_placement(3, 3)                       # область короче k + 1 окон: глубоко не откатить
        self.assertLess(self.prob(shorter, 6, n=60, trials=800), 0.02)

    def test_monotone_in_depth_and_in_adversary_size(self):
        rng = random.Random(3)
        adv = random_placement(60, 18, rng)
        values = [success_probability(60, 3, adv, 60, 2.0, k, 1, 1500, random.Random(4)) for k in (1, 2, 3, 4)]
        self.assertEqual(values, sorted(values, reverse=True))
        small = [success_probability(60, 3, random_placement(60, c, random.Random(c)), 60, 2.0, 1, 1, 1500,
                                     random.Random(5)) for c in (3, 12, 30)]
        self.assertEqual(small, sorted(small))

    def test_best_start_is_at_least_random_start(self):
        adv = random_placement(60, 18, random.Random(2))
        random_p, best_p = start_policies(60, 3, adv, 60, 2.0, 2, random.Random(6), select_trials=40, eval_trials=300)
        self.assertGreater(best_p, random_p)

    def test_same_seed_same_result(self):
        adv = {0, 1, 3, 4}
        a = success_probability(12, 3, adv, 20, 2.0, 1, 1, 300, random.Random(9))
        b = success_probability(12, 3, adv, 20, 2.0, 1, 1, 300, random.Random(9))
        self.assertEqual(a, b)


class TestNakamotoReference(unittest.TestCase):
    def test_values_from_the_bitcoin_paper(self):
        self.assertAlmostEqual(nakamoto_success(0.1, 0), 1.0, places=7)
        self.assertAlmostEqual(nakamoto_success(0.1, 1), 0.2045873, places=6)
        self.assertAlmostEqual(nakamoto_success(0.1, 5), 0.0009137, places=6)
        self.assertAlmostEqual(nakamoto_success(0.3, 5), 0.1773523, places=6)
        self.assertAlmostEqual(nakamoto_success(0.3, 10), 0.0416605, places=6)
        self.assertEqual(nakamoto_success(0.5, 3), 1.0)


class TestStructureOnTheRealProtocol(unittest.TestCase):
    """n = 6 identities, n_w = 2: windows [0 1] [2 3] [4 5] [0 1] ...  The adversary owns 0, 2, 4."""

    def setUp(self):
        self.w = make_world(genesis_size=6, n_w=2, difficulty=8, delta=4)
        self.adv = {0, 2, 4}
        self.protocol = self.w.protocol

    def branch(self, indices, length, payload=()):
        """A branch from genesis built by identities `indices` (a list of key indices, one per height)."""
        state, blocks = self.w.genesis, []
        for height in range(1, length + 1):
            key = self.w.keys[indices[height - 1]]
            block = self.protocol.produce_block(key, state, payload=payload)
            self.assertIsNone(self.protocol.validate(state, block), f"height {height}")
            blocks.append(block)
            state = self.protocol.apply(state, block)
        return blocks

    def test_private_branch_is_valid_and_reverts_the_public_chain(self):
        public = self.branch([1, 3, 5], 3)                      # честные кандидаты окон
        private = self.branch([0, 2, 4, 0], 4, payload=(b"private",))   # у адверсария свой кандидат в каждом окне
        ledger = Ledger(self.protocol, self.w.genesis)
        for block in public:
            self.assertTrue(ledger.add_block(block).new_tip)
        results = [ledger.add_block(b) for b in private]
        self.assertEqual([r.new_tip for r in results], [False, False, False, True])
        self.assertEqual(results[-1].reorg_depth, 3)             # откатили все 3 публичных блока
        self.assertEqual([b.hash for b in ledger.main_chain()], [b.hash for b in private])

    def test_honest_blocks_do_not_fit_on_the_private_branch(self):
        public = self.branch([1, 3, 5], 3)
        private = self.branch([0, 2, 4], 3, payload=(b"private",))
        private_state_1 = self.protocol.apply(self.w.genesis, private[0])
        honest_block_2 = public[1]
        self.assertEqual(self.protocol.validate(private_state_1, honest_block_2), "wrong parent")
        relinked = forge(self.w, honest_block_2, self.w.sk_of(honest_block_2.creator), prev_hash=private[0].hash)
        self.assertEqual(self.protocol.validate(private_state_1, relinked), "invalid VRF proof")   # другой s_{r-1}

    def test_branch_cannot_be_extended_where_no_adversarial_candidate_exists(self):
        state = self.w.genesis
        for key_index in (0, 2):                                 # высоты 1 и 2 - есть адверсарные кандидаты 0 и 2
            state = self.protocol.apply(state, self.protocol.produce_block(self.w.keys[key_index], state))
        # высота 3: окно [4 5]; адверсарий без идентичности 4 (владеет только 0 и 2) не может продолжить
        for key_index in (0, 2):
            block = self.protocol.produce_block(self.w.keys[key_index], state)
            self.assertEqual(self.protocol.validate(state, block), "creator not eligible")


if __name__ == "__main__":
    unittest.main()
