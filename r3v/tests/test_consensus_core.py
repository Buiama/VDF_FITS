"""Шаг 3b: блок, состояние цепочки и правила валидации Protocol.
python -m unittest r3v.tests.test_consensus_core -v
"""
import dataclasses
import unittest

from simple.models import VDFProof

from r3v.block import compute_hash, reseal
from r3v.identity import make_enrollment
from r3v.rsa_fdh import generate_keypair
from r3v.tests.world import forge, make_world, race


class TestGenesisAndApply(unittest.TestCase):
    def setUp(self):
        self.w = make_world()

    def test_genesis_state(self):
        g = self.w.genesis
        self.assertEqual(g.height, 0)
        self.assertEqual(g.block_hash, self.w.registry.genesis_hash)
        self.assertEqual(g.queue, tuple(m.pk for m in self.w.registry.members()))
        self.assertEqual(g.hash_at(0), g.block_hash)
        self.assertIsNone(g.hash_at(1))
        self.assertEqual(self.w.protocol.candidates(g), (self.w.keys[0].public, self.w.keys[1].public))

    def test_valid_block_and_resulting_state(self):
        w = self.w
        block = race(w, w.genesis)
        self.assertIsNone(w.protocol.validate(w.genesis, block))
        state = w.protocol.apply(w.genesis, block)
        self.assertEqual((state.height, state.block_hash, state.s), (1, block.hash, block.s))
        self.assertEqual(state.queue, w.genesis.queue[2:] + w.genesis.queue[:2])
        self.assertEqual(state.hash_at(1), block.hash)
        self.assertEqual(state.hash_at(0), w.genesis.block_hash)
        self.assertIs(state.registry, w.genesis.registry)       # без enrolment реестр не копируется

    def test_next_round_uses_new_vrf_input(self):
        w = self.w
        s1 = w.protocol.apply(w.genesis, race(w, w.genesis))
        self.assertNotEqual(w.protocol.vrf_input(w.genesis), w.protocol.vrf_input(s1))

    def test_recent_hashes_are_bounded_by_window(self):
        w = make_world(window=3)
        state = w.genesis
        for _ in range(8):
            state = w.protocol.apply(state, race(w, state))
        self.assertEqual(len(state.recent_hashes), 4)
        self.assertIsNone(state.hash_at(3))
        self.assertIsNotNone(state.hash_at(5))
        self.assertEqual(state.hash_at(8), state.block_hash)

    def test_block_encoding_hash_is_stable(self):
        block = race(self.w, self.w.genesis)
        self.assertEqual(compute_hash(block, self.w.group), block.hash)
        self.assertEqual(reseal(block, self.w.group), block)


class TestValidationRejections(unittest.TestCase):
    """Для каждой причины отказа - свой блок, у которого портится ровно одна вещь."""

    def setUp(self):
        self.w = make_world()
        self.parent = self.w.genesis
        self.block = race(self.w, self.parent)
        self.creator_sk = self.w.sk_of(self.block.creator)
        self.other_sk = next(k for k in self.w.keys[:2] if k.public != self.block.creator)

    def reason(self, block):
        return self.w.protocol.validate(self.parent, block)

    def test_baseline(self):
        self.assertIsNone(self.reason(self.block))

    def test_wrong_height_and_parent(self):
        self.assertEqual(self.reason(forge(self.w, self.block, self.creator_sk, height=2)), "wrong height")
        self.assertEqual(self.reason(forge(self.w, self.block, self.creator_sk, prev_hash=b"\x01" * 32)), "wrong parent")

    def test_tampering_without_resealing(self):
        self.assertEqual(self.reason(dataclasses.replace(self.block, payload=(b"tx",))), "block hash mismatch")
        self.assertEqual(self.reason(dataclasses.replace(self.block, hash=b"\x00" * 32)), "block hash mismatch")

    def test_malformed_blocks(self):
        self.assertEqual(self.reason(dataclasses.replace(self.block, t=0)), "malformed block")
        self.assertEqual(self.reason(dataclasses.replace(self.block, t=1 << 70)), "malformed block")
        huge = dataclasses.replace(self.block, s=self.w.group.N * 4)
        self.assertEqual(self.reason(huge), "malformed block")
        junk = dataclasses.replace(self.block, puzzle_proof=VDFProof(mu_values=["junk"]))   # нельзя закодировать
        self.assertEqual(self.reason(junk), "malformed block")

    def test_creator_not_eligible(self):
        outsider = self.w.keys[3]                                   # член реестра, но не кандидат этого раунда
        block = self.w.protocol.produce_block(outsider, self.parent)
        self.assertEqual(self.reason(block), "creator not eligible")
        stranger = self.w.keys[8]                                   # вообще не в реестре
        block = self.w.protocol.produce_block(stranger, self.parent)
        self.assertEqual(self.reason(block), "creator not eligible")

    def test_invalid_signature(self):
        # подпись чужого кандидата, хэш пересчитан
        self.assertEqual(self.reason(forge(self.w, self.block, self.other_sk, payload=(b"tx",))), "invalid signature")
        # изменили содержимое, подпись оставили старой
        changed = reseal(dataclasses.replace(self.block, payload=(b"tx",)), self.w.group)
        self.assertEqual(self.reason(changed), "invalid signature")

    def test_invalid_vrf(self):
        other = self.w.protocol.produce_block(self.other_sk, self.parent)
        swapped = forge(self.w, self.block, self.creator_sk, vrf_proof=other.vrf_proof)
        self.assertEqual(self.reason(swapped), "invalid VRF proof")
        wrong_output = forge(self.w, self.block, self.creator_sk, vrf_output=other.vrf_output)
        self.assertEqual(self.reason(wrong_output), "invalid VRF proof")

    def test_invalid_puzzle(self):
        self.assertEqual(self.reason(forge(self.w, self.block, self.creator_sk, t=self.block.t + 1)),
                         "invalid puzzle solution")
        bad_s = self.w.group.sqr(self.block.s)
        self.assertEqual(self.reason(forge(self.w, self.block, self.creator_sk, s=bad_s)), "invalid puzzle solution")
        longer = VDFProof(mu_values=list(self.block.puzzle_proof.mu_values) + [self.block.s])
        self.assertEqual(self.reason(forge(self.w, self.block, self.creator_sk, puzzle_proof=longer)),
                         "invalid puzzle solution")

    def test_puzzle_solved_for_the_wrong_input_is_rejected(self):
        """Решение, посчитанное не от VRF-выхода этого кандидата."""
        puzzle = self.w.protocol.puzzle
        foreign = puzzle.solve(b"some other input")
        forged = forge(self.w, self.block, self.creator_sk, t=foreign.t, s=foreign.s, puzzle_proof=foreign.proof)
        self.assertEqual(self.reason(forged), "invalid puzzle solution")

    def test_block_for_another_branch_state_is_rejected(self):
        """VRF-вход зависит от s_{r-1}: блок, сделанный на другой ветке, на этой не проходит."""
        w = self.w
        a = race(w, w.genesis)
        b = w.protocol.produce_block(next(k for k in w.keys[:2] if k.public != a.creator), w.genesis)
        state_a, state_b = w.protocol.apply(w.genesis, a), w.protocol.apply(w.genesis, b)
        child_on_a = race(w, state_a)
        self.assertIsNone(w.protocol.validate(state_a, child_on_a))
        self.assertEqual(w.protocol.validate(state_b, child_on_a), "wrong parent")
        # то же, но с исправленной ссылкой на родителя - ломается уже VRF
        relinked = forge(w, child_on_a, w.sk_of(child_on_a.creator), prev_hash=state_b.block_hash)
        self.assertEqual(w.protocol.validate(state_b, relinked), "invalid VRF proof")


class TestEnrollmentsInBlocks(unittest.TestCase):
    def setUp(self):
        self.w = make_world(window=3)
        self.state = self.w.genesis

    def enrolment(self, key_index, platform, round_no, latest_hash, sponsor=0):
        w = self.w
        return make_enrollment(w.ias, platform, w.keys[key_index].public, w.keys[sponsor], round_no,
                               w.registry.genesis_hash, latest_hash)

    def block_with(self, state, *enrollments):
        w = self.w
        return w.protocol.produce_block(w.sk_of(w.protocol.candidates(state)[0]), state, enrollments=enrollments)

    def advance_rounds(self, count):
        for _ in range(count):
            self.state = self.w.protocol.apply(self.state, race(self.w, self.state))

    def test_valid_enrolment_extends_queue_and_registry(self):
        w = self.w
        e = self.enrolment(6, b"platform-6", 1, w.genesis.block_hash)
        block = self.block_with(w.genesis, e)
        self.assertIsNone(w.protocol.validate(w.genesis, block))
        state = w.protocol.apply(w.genesis, block)
        self.assertEqual(state.queue[-1], w.keys[6].public)
        self.assertEqual(len(state.registry), 7)
        self.assertEqual(state.registry.get(w.keys[6].public).enrolled_round, 1)
        self.assertEqual(len(w.genesis.registry), 6)            # родительское состояние не тронуто

    def test_newcomer_becomes_candidate_and_can_create_blocks(self):
        w = self.w
        e = self.enrolment(6, b"platform-6", 1, w.genesis.block_hash)
        self.state = w.protocol.apply(w.genesis, self.block_with(w.genesis, e))
        newcomer = w.keys[6].public
        rounds_until = 0
        while newcomer not in w.protocol.candidates(self.state):
            self.advance_rounds(1)
            rounds_until += 1
        self.assertEqual(rounds_until, 3)   # очередь 7 человек, окно 2: [2,3] [4,5] [0,1] и затем [6,2]
        block = w.protocol.produce_block(w.keys[6], self.state)
        self.assertIsNone(w.protocol.validate(self.state, block))

    def test_rejections(self):
        w = self.w
        g = w.genesis.block_hash
        self.advance_rounds(6)                                   # высота 6, окно 3
        r = self.state.height + 1
        fresh_hash = self.state.hash_at(r - 1)
        cases = {
            "enrollment outside validity window": self.enrolment(6, b"platform-6", 1, g),             # слишком старая
            "enrollment outside validity window ": self.enrolment(6, b"platform-6", r + 1, fresh_hash),  # из будущего
            "enrollment bound to a different chain": self.enrolment(6, b"platform-6", r, b"\x05" * 32),
            "invalid enrollment: platform already enrolled": self.enrolment(6, b"platform-0", r, fresh_hash),
            "invalid enrollment: unknown sponsor": self.enrolment(6, b"platform-6", r, fresh_hash, sponsor=7),
        }
        for expected, e in cases.items():
            with self.subTest(expected=expected):
                block = self.block_with(self.state, e)
                self.assertEqual(w.protocol.validate(self.state, block), expected.strip())

    def test_two_enrolments_of_one_platform_in_a_block(self):
        w = self.w
        e1 = self.enrolment(6, b"platform-6", 1, w.genesis.block_hash)
        e2 = self.enrolment(7, b"platform-6", 1, w.genesis.block_hash)
        block = self.block_with(w.genesis, e1, e2)
        self.assertEqual(w.protocol.validate(w.genesis, block), "invalid enrollment: platform already enrolled")

    def test_two_distinct_enrolments_in_a_block(self):
        w = self.w
        e1 = self.enrolment(6, b"platform-6", 1, w.genesis.block_hash)
        e2 = self.enrolment(7, b"platform-7", 1, w.genesis.block_hash)
        block = self.block_with(w.genesis, e1, e2)
        self.assertIsNone(w.protocol.validate(w.genesis, block))
        state = w.protocol.apply(w.genesis, block)
        self.assertEqual(state.queue[-2:], (w.keys[6].public, w.keys[7].public))


if __name__ == "__main__":
    unittest.main()
