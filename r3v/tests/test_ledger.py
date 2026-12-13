"""Шаг 3c: дерево блоков, longest chain, сироты, реорганизации.  python -m unittest r3v.tests.test_ledger -v"""
import dataclasses
import unittest
from collections import Counter

from r3v.ledger import AddStatus, Ledger
from r3v.tests.world import forge, make_world, race


def extend(world, ledger, rounds):
    for _ in range(rounds):
        result = ledger.add_block(race(world, ledger.tip_state))
        assert result.status is AddStatus.ACCEPTED, result
    return ledger


class TestHonestChain(unittest.TestCase):
    def test_chain_grows_linearly_and_slots_are_fair(self):
        w = make_world()                                   # 6 идентичностей, окно 2
        ledger = Ledger(w.protocol, w.genesis)
        slots, creators = Counter(), Counter()
        for _ in range(30):
            slots.update(w.protocol.candidates(ledger.tip_state))
            block = race(w, ledger.tip_state)
            result = ledger.add_block(block)
            self.assertEqual(result.status, AddStatus.ACCEPTED)
            self.assertTrue(result.new_tip)
            self.assertEqual(result.reorg_depth, 0)
            creators[block.creator] += 1
        self.assertEqual(ledger.height, 30)
        chain = ledger.main_chain()
        self.assertEqual([b.height for b in chain], list(range(1, 31)))
        self.assertEqual(chain[0].prev_hash, ledger.genesis_hash)
        for earlier, later in zip(chain, chain[1:]):
            self.assertEqual(later.prev_hash, earlier.hash)
        self.assertEqual(set(slots.values()), {10})            # каждый был кандидатом ровно 10 раз из 30
        self.assertEqual(sum(creators.values()), 30)
        self.assertTrue(set(creators) <= {k.public for k in w.keys[:6]})

    def test_duplicate_block(self):
        w = make_world()
        ledger = Ledger(w.protocol, w.genesis)
        block = race(w, w.genesis)
        self.assertEqual(ledger.add_block(block).status, AddStatus.ACCEPTED)
        self.assertEqual(ledger.add_block(block).status, AddStatus.DUPLICATE)
        self.assertEqual(ledger.num_blocks(), 1)

    def test_invalid_block_is_rejected_and_not_stored(self):
        w = make_world()
        ledger = Ledger(w.protocol, w.genesis)
        block = race(w, w.genesis)
        bad = forge(w, block, w.sk_of(block.creator), t=block.t + 1)
        result = ledger.add_block(bad)
        self.assertEqual((result.status, result.reason), (AddStatus.INVALID, "invalid puzzle solution"))
        self.assertEqual(ledger.num_blocks(), 0)
        self.assertEqual(ledger.height, 0)
        self.assertNotIn(bad.hash, ledger)


class TestOrphans(unittest.TestCase):
    def setUp(self):
        self.w = make_world()
        self.ledger = Ledger(self.w.protocol, self.w.genesis)
        self.a = race(self.w, self.w.genesis)
        self.state_a = self.w.protocol.apply(self.w.genesis, self.a)
        self.b = race(self.w, self.state_a)
        self.state_b = self.w.protocol.apply(self.state_a, self.b)
        self.c = race(self.w, self.state_b)

    def test_child_before_parent_is_released_later(self):
        self.assertEqual(self.ledger.add_block(self.b).status, AddStatus.ORPHAN)
        self.assertEqual(self.ledger.num_orphans(), 1)
        self.assertEqual(self.ledger.height, 0)
        result = self.ledger.add_block(self.a)
        self.assertEqual(result.status, AddStatus.ACCEPTED)
        self.assertEqual(result.accepted, (self.a.hash, self.b.hash))
        self.assertEqual(self.ledger.height, 2)
        self.assertEqual(self.ledger.tip_hash, self.b.hash)
        self.assertEqual(self.ledger.num_orphans(), 0)

    def test_chain_of_orphans(self):
        self.ledger.add_block(self.c)
        self.ledger.add_block(self.b)
        self.assertEqual(self.ledger.num_orphans(), 2)
        result = self.ledger.add_block(self.a)
        self.assertEqual(result.accepted, (self.a.hash, self.b.hash, self.c.hash))
        self.assertEqual(self.ledger.height, 3)

    def test_duplicate_orphan(self):
        self.ledger.add_block(self.b)
        self.assertEqual(self.ledger.add_block(self.b).status, AddStatus.DUPLICATE)
        self.assertEqual(self.ledger.num_orphans(), 1)

    def test_invalid_orphan_is_dropped_when_released(self):
        bad = forge(self.w, self.b, self.w.sk_of(self.b.creator), t=self.b.t + 1)
        self.assertEqual(self.ledger.add_block(bad).status, AddStatus.ORPHAN)    # пока родителя нет, проверить нельзя
        result = self.ledger.add_block(self.a)
        self.assertEqual(result.accepted, (self.a.hash,))
        self.assertEqual(self.ledger.height, 1)
        self.assertNotIn(bad.hash, self.ledger)

    def test_forged_hash_cannot_poison_the_orphan_pool(self):
        """Подложный блок с хэшем будущего честного блока не должен делать честный блок «дубликатом»."""
        fake = dataclasses.replace(self.b, payload=(b"evil",), hash=self.b.hash)
        result = self.ledger.add_block(fake)
        self.assertEqual((result.status, result.reason), (AddStatus.INVALID, "block hash mismatch"))
        self.assertEqual(self.ledger.num_orphans(), 0)
        self.assertEqual(self.ledger.add_block(self.b).status, AddStatus.ORPHAN)
        self.assertEqual(self.ledger.add_block(self.a).accepted, (self.a.hash, self.b.hash))


class TestForks(unittest.TestCase):
    def setUp(self):
        self.w = make_world()
        self.ledger = Ledger(self.w.protocol, self.w.genesis)
        c0, c1 = self.w.keys[0], self.w.keys[1]
        self.block_a = self.w.protocol.produce_block(c0, self.w.genesis)   # два кандидата, оба валидны
        self.block_b = self.w.protocol.produce_block(c1, self.w.genesis)

    def test_first_received_stays_the_tip_on_a_tie(self):
        r1 = self.ledger.add_block(self.block_a)
        r2 = self.ledger.add_block(self.block_b)
        self.assertEqual((r1.status, r1.new_tip), (AddStatus.ACCEPTED, True))
        self.assertEqual((r2.status, r2.new_tip), (AddStatus.ACCEPTED, False))
        self.assertEqual(self.ledger.tip_hash, self.block_a.hash)
        self.assertIn(self.block_b.hash, self.ledger)      # вторая ветка сохранена

    def test_longer_branch_wins_and_reorg_depth_is_reported(self):
        self.ledger.add_block(self.block_a)
        self.ledger.add_block(self.block_b)
        state_b = self.ledger.state(self.block_b.hash)
        c = race(self.w, state_b)
        result = self.ledger.add_block(c)
        self.assertTrue(result.new_tip)
        self.assertEqual(result.reorg_depth, 1)            # блок A выпал из главной цепочки
        self.assertEqual([b.hash for b in self.ledger.main_chain()], [self.block_b.hash, c.hash])

    def test_extending_the_current_tip_is_not_a_reorg(self):
        self.ledger.add_block(self.block_a)
        result = self.ledger.add_block(race(self.w, self.ledger.state(self.block_a.hash)))
        self.assertEqual((result.new_tip, result.reorg_depth), (True, 0))

    def test_deep_reorg_depth(self):
        w = self.w
        main = Ledger(w.protocol, w.genesis)
        extend(w, main, 4)                                  # главная цепочка длины 4
        # приватная ветка от генезиса: 5 блоков подряд, самый длинный выигрывает.
        # puzzle детерминирован, поэтому ветку отличает payload (иначе блоки совпали бы с главной цепочкой)
        state, private = w.genesis, []
        for _ in range(5):
            block = race(w, state, payload=(b"private",))
            private.append(block)
            state = w.protocol.apply(state, block)
        results = [main.add_block(b) for b in private]
        self.assertEqual([r.new_tip for r in results], [False, False, False, False, True])
        self.assertEqual(results[-1].reorg_depth, 4)
        self.assertEqual(main.height, 5)
        self.assertEqual([b.hash for b in main.main_chain()], [b.hash for b in private])

    def test_branches_have_independent_state(self):
        """Очередь не зависит от того, кто выиграл раунд, а VRF-вход (s) - зависит."""
        sa, sb = self.ledger.state(self.block_a.hash), None
        self.ledger.add_block(self.block_a)
        self.ledger.add_block(self.block_b)
        sa, sb = self.ledger.state(self.block_a.hash), self.ledger.state(self.block_b.hash)
        self.assertEqual(sa.queue, sb.queue)
        self.assertNotEqual(sa.s, sb.s)
        self.assertNotEqual(sa.block_hash, sb.block_hash)


class TestEnrolmentAcrossBranches(unittest.TestCase):
    def test_enrolment_exists_only_on_the_branch_that_carries_it(self):
        from r3v.identity import make_enrollment
        w = make_world()
        ledger = Ledger(w.protocol, w.genesis)
        e = make_enrollment(w.ias, b"platform-6", w.keys[6].public, w.keys[0], 1, w.registry.genesis_hash,
                            w.genesis.block_hash)
        with_enrolment = w.protocol.produce_block(w.keys[0], w.genesis, enrollments=(e,))
        without = w.protocol.produce_block(w.keys[1], w.genesis)
        ledger.add_block(without)
        ledger.add_block(with_enrolment)
        self.assertNotIn(w.keys[6].public, ledger.state(without.hash).registry)
        self.assertIn(w.keys[6].public, ledger.state(with_enrolment.hash).registry)
        self.assertEqual(len(w.registry), 6)


if __name__ == "__main__":
    unittest.main()
