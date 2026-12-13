"""Шаг 1: проверки VDF-puzzle. Запуск из корня репозитория:
    python -m unittest r3v.tests.test_puzzle -v
"""
import unittest

from gmpy2 import mpz

from simple.models import VDFProof
from simple.vdf import SimpleVDF

from r3v.hashing import PuzzleHash, hash_to_group
from r3v.params import HASH_MAX, PuzzleParams
from r3v.puzzle import MAX_T, VDFPuzzle
from r3v.testing import make_test_group

GROUP = make_test_group()


def make_puzzle(difficulty: int = 16, delta: int = 8) -> VDFPuzzle:
    return VDFPuzzle(PuzzleParams(group=GROUP, difficulty=difficulty, delta=delta))


class TestHashToGroup(unittest.TestCase):
    def test_valid_element_and_deterministic(self):
        for i in range(50):
            data = f"input-{i}".encode()
            a = hash_to_group(GROUP, data)
            self.assertTrue(GROUP.is_element(a))
            self.assertGreater(a, 1)
            self.assertEqual(a, hash_to_group(GROUP, data))

    def test_different_inputs_give_different_elements(self):
        values = {int(hash_to_group(GROUP, f"input-{i}".encode())) for i in range(50)}
        self.assertEqual(len(values), 50)


class TestParams(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            PuzzleParams(group=GROUP, difficulty=0)
        with self.assertRaises(ValueError):
            PuzzleParams(group=GROUP, difficulty=4, delta=0)

    def test_target(self):
        self.assertEqual(PuzzleParams(group=GROUP, difficulty=1).target, HASH_MAX)
        self.assertEqual(PuzzleParams(group=GROUP, difficulty=2).target, HASH_MAX // 2)


class TestCompleteness(unittest.TestCase):
    def test_honest_solutions_verify_for_various_delta(self):
        for delta in (1, 3, 8, 64):
            puzzle = make_puzzle(difficulty=16, delta=delta)
            for i in range(30):
                x = f"completeness-{delta}-{i}".encode()
                sol = puzzle.solve(x)
                with self.subTest(delta=delta, i=i, t=sol.t):
                    self.assertTrue(puzzle.verify(x, sol.t, sol.s, sol.proof))

    def test_difficulty_one_gives_t_equal_one(self):
        puzzle = make_puzzle(difficulty=1, delta=8)
        sol = puzzle.solve(b"trivial")
        self.assertEqual(sol.t, 1)
        self.assertEqual(sol.proof.mu_values, [])
        self.assertTrue(puzzle.verify(b"trivial", sol.t, sol.s, sol.proof))

    def test_solution_is_deterministic(self):
        puzzle = make_puzzle()
        a = puzzle.solve(b"same input")
        b = puzzle.solve(b"same input")
        self.assertEqual((a.t, a.s, a.proof.mu_values), (b.t, b.s, b.proof.mu_values))


class TestConsistencyWithSimpleVDF(unittest.TestCase):
    """Наш цикл search обязан давать ровно то же, что solve/evaluate_squarings из simple/vdf.py."""

    def test_matches_simplevdf_solve_and_checkpoints(self):
        delta = 8
        puzzle = make_puzzle(difficulty=16, delta=delta)
        vdf = SimpleVDF(GROUP)
        for i in range(20):
            x = f"consistency-{i}".encode()
            found = puzzle.search(x)
            base = hash_to_group(GROUP, x)
            ref = vdf.solve(base, found.t, delta)
            with self.subTest(i=i, t=found.t):
                self.assertEqual(ref.y, found.s)
                self.assertEqual(ref.checkpoints, found.checkpoints)

    def test_search_stops_at_first_success(self):
        puzzle = make_puzzle(difficulty=16, delta=8)
        vdf = SimpleVDF(GROUP)
        F = PuzzleHash(GROUP)
        target = puzzle.params.target
        for i in range(20):
            x = f"first-success-{i}".encode()
            found = puzzle.search(x)
            base = hash_to_group(GROUP, x)
            self.assertLessEqual(F(found.s), target)
            for k in range(1, found.t):
                with self.subTest(i=i, k=k):
                    self.assertGreater(F(vdf.evaluate_squarings(base, k)), target)


class TestSoundness(unittest.TestCase):
    def setUp(self):
        self.puzzle = make_puzzle(difficulty=16, delta=8)
        # берём вход, для которого доказательство непустое (t >= 4)
        for i in range(1000):
            x = f"soundness-{i}".encode()
            sol = self.puzzle.solve(x)
            if sol.t >= 4:
                self.x, self.sol = x, sol
                break
        else:
            self.fail("не нашли вход с t >= 4")

    def test_baseline_valid(self):
        s = self.sol
        self.assertTrue(self.puzzle.verify(self.x, s.t, s.s, s.proof))

    def test_wrong_input(self):
        s = self.sol
        self.assertFalse(self.puzzle.verify(b"another input", s.t, s.s, s.proof))

    def test_wrong_t(self):
        s = self.sol
        for bad_t in (s.t - 1, s.t + 1, s.t * 2):
            with self.subTest(bad_t=bad_t):
                self.assertFalse(self.puzzle.verify(self.x, bad_t, s.s, s.proof))

    def test_out_of_range_t(self):
        s = self.sol
        for bad_t in (0, -1, MAX_T + 1):
            with self.subTest(bad_t=bad_t):
                self.assertFalse(self.puzzle.verify(self.x, bad_t, s.s, s.proof))

    def test_wrong_s(self):
        s = self.sol
        self.assertFalse(self.puzzle.verify(self.x, s.t, GROUP.sqr(s.s), s.proof))      # элемент группы, но не тот
        self.assertFalse(self.puzzle.verify(self.x, s.t, GROUP.N - s.s, s.proof))       # не нормализован
        self.assertFalse(self.puzzle.verify(self.x, s.t, mpz(0), s.proof))

    def test_tampered_proof(self):
        s = self.sol
        mus = list(s.proof.mu_values)
        mus[0] = GROUP.sqr(mus[0])
        self.assertFalse(self.puzzle.verify(self.x, s.t, s.s, VDFProof(mu_values=mus)))
        self.assertFalse(self.puzzle.verify(self.x, s.t, s.s, VDFProof(mu_values=mus[:-1])))
        self.assertFalse(self.puzzle.verify(self.x, s.t, s.s, VDFProof(mu_values=list(s.proof.mu_values) + [mus[0]])))

    def test_difficulty_is_enforced(self):
        """Корректное VDF-вычисление, но F(s) выше более жёсткого порога - решение должно быть отвергнуто."""
        s = self.sol
        hard = make_puzzle(difficulty=1 << 200, delta=8)
        self.assertFalse(hard.verify(self.x, s.t, s.s, s.proof))

    def test_delta_is_public_parameter(self):
        """split_T зависит от delta: проверяющий с другим delta отвергает честные решения (хотя бы часть)."""
        prover = make_puzzle(difficulty=64, delta=8)
        verifier = make_puzzle(difficulty=64, delta=1)
        rejected = 0
        for i in range(30):
            x = f"delta-{i}".encode()
            sol = prover.solve(x)
            if not verifier.verify(x, sol.t, sol.s, sol.proof):
                rejected += 1
        self.assertGreater(rejected, 0)


class TestHardness(unittest.TestCase):
    def test_step_count_is_geometric_with_mean_D(self):
        D = 16
        puzzle = make_puzzle(difficulty=D, delta=8)
        ts = [puzzle.search(f"hardness-{i}".encode()).t for i in range(300)]
        mean = sum(ts) / len(ts)
        self.assertGreaterEqual(min(ts), 1)
        self.assertGreater(max(ts), min(ts))
        self.assertTrue(11 <= mean <= 22, f"mean t = {mean:.2f}, ожидалось около {D}")


class TestAbort(unittest.TestCase):
    def test_max_steps_returns_none(self):
        puzzle = make_puzzle(difficulty=1 << 200)
        self.assertIsNone(puzzle.search(b"x", max_steps=5))

    def test_should_abort_returns_none(self):
        puzzle = make_puzzle(difficulty=1 << 200)
        self.assertIsNone(puzzle.search(b"x", should_abort=lambda: True, abort_check_every=1))
        self.assertIsNone(puzzle.solve(b"x", max_steps=3))


if __name__ == "__main__":
    unittest.main()
