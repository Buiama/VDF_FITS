"""Шаг 3a: очередь по возрасту (Eligible).  python -m unittest r3v.tests.test_eligibility -v"""
import random
import unittest
from collections import Counter

from r3v.eligibility import advance, candidates, initial_queue
from r3v.identity import Identity
from r3v.rsa_fdh import PublicKey

# для очереди нужны только различимые ключи, а не настоящие RSA-пары
PKS = [PublicKey(n=(1 << 300) + 2 * i + 1) for i in range(8)]


class TestQueue(unittest.TestCase):
    def test_initial_queue_keeps_enrolment_order(self):
        members = [Identity(pk, b"x", 0) for pk in PKS[:5]]
        self.assertEqual(initial_queue(members), tuple(PKS[:5]))

    def test_candidates_are_the_oldest(self):
        queue = tuple(PKS[:5])
        self.assertEqual(candidates(queue, 2), (PKS[0], PKS[1]))
        self.assertEqual(candidates(queue, 9), queue)   # окно больше очереди

    def test_advance_moves_candidates_to_the_end(self):
        queue = tuple(PKS[:5])
        self.assertEqual(advance(queue, 2), (PKS[2], PKS[3], PKS[4], PKS[0], PKS[1]))
        self.assertEqual(advance(queue, 9), queue)      # все были кандидатами: порядок сохраняется

    def test_new_members_join_after_the_rotated_candidates(self):
        queue = tuple(PKS[:4])
        self.assertEqual(advance(queue, 2, [PKS[6], PKS[7]]),
                         (PKS[2], PKS[3], PKS[0], PKS[1], PKS[6], PKS[7]))

    def test_every_identity_gets_equal_slots(self):
        n, n_w, rounds = 6, 2, 30
        queue, slots = tuple(PKS[:n]), Counter()
        for _ in range(rounds):
            slots.update(candidates(queue, n_w))
            queue = advance(queue, n_w)
        self.assertEqual(set(slots.values()), {rounds * n_w // n})

    def test_slots_stay_balanced_when_window_does_not_divide_queue(self):
        n, n_w, rounds = 7, 3, 70
        queue, slots = tuple(PKS[:n]), Counter()
        for _ in range(rounds):
            slots.update(candidates(queue, n_w))
            queue = advance(queue, n_w)
        self.assertEqual(sum(slots.values()), rounds * n_w)
        self.assertLessEqual(max(slots.values()) - min(slots.values()), 1)

    def test_queue_is_a_permutation_and_deterministic(self):
        rng = random.Random(1)
        queue = tuple(PKS)
        for _ in range(50):
            joined = [PKS[rng.randrange(len(PKS))]] if False else []
            nxt = advance(queue, 3, joined)
            self.assertEqual(sorted(nxt, key=lambda p: int(p.n)), sorted(queue, key=lambda p: int(p.n)))
            self.assertEqual(nxt, advance(queue, 3, joined))
            queue = nxt


if __name__ == "__main__":
    unittest.main()
