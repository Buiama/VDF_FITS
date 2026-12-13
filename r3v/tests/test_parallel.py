"""Шаг 6a: параллельный prove даёт те же доказательства, что последовательный.
python -m unittest r3v.tests.test_parallel -v
"""
import unittest

from r3v.hashing import hash_to_group
from r3v.params import PuzzleParams
from r3v.parallel import parallel_vdf, recommended_delta
from r3v.puzzle import PUZZLE_DOMAIN, VDFPuzzle
from r3v.testing import make_test_group
from simple.vdf import SimpleVDF

GROUP = make_test_group()


def count_submits(executor) -> list:
    """Считает, сколько раз работа реально ушла в пул процессов (а не посчиталась в основном процессе)."""
    calls = []
    original = executor._pool.submit

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    executor._pool.submit = counting
    return calls


class TestParallelProofs(unittest.TestCase):
    def test_parallel_proof_equals_sequential_proof(self):
        x = hash_to_group(GROUP, b"parallel")
        T, delta = 3000, 16                                      # ~94 индексов на первом уровне >> threshold
        sequential = SimpleVDF(GROUP, domain_separator=PUZZLE_DOMAIN)
        solution = sequential.solve(x, T, delta)
        expected = sequential.prove(x, solution.y, T, solution.checkpoints, delta)
        with parallel_vdf(GROUP, workers=2, threshold=4) as vdf:
            submits = count_submits(vdf.executor)
            got = vdf.prove(x, solution.y, T, solution.checkpoints, delta)
            self.assertGreater(len(submits), 0)                  # параллельная ветка действительно сработала
        self.assertEqual(got.mu_values, expected.mu_values)
        self.assertTrue(sequential.verify(x, solution.y, T, got, delta))

    def test_puzzle_solved_with_a_parallel_prover_is_accepted_by_a_sequential_verifier(self):
        params = PuzzleParams(group=GROUP, difficulty=1500, delta=8)
        with parallel_vdf(GROUP, workers=2, threshold=4) as vdf:
            prover = VDFPuzzle(params, vdf=vdf)
            submits = count_submits(vdf.executor)
            for i in range(3):
                x = f"parallel-puzzle-{i}".encode()
                solution = prover.solve(x)
                self.assertTrue(VDFPuzzle(params).verify(x, solution.t, solution.s, solution.proof))
            self.assertGreater(len(submits), 0)                  # хотя бы одно из трёх решений было достаточно длинным

    def test_wrong_modulus_is_rejected(self):
        from gmpy2 import mpz
        from helpers.executors import ProcessParallelExecutor
        other = ProcessParallelExecutor(mpz(GROUP.N + 2), max_workers=1)
        with self.assertRaises(ValueError):
            SimpleVDF(GROUP, executor=other)

    def test_recommended_delta(self):
        self.assertEqual(recommended_delta(1), 3)
        self.assertEqual(recommended_delta(10_000), 300)
        values = [recommended_delta(d) for d in (10, 100, 1000, 10**5, 10**7)]
        self.assertEqual(values, sorted(values))


if __name__ == "__main__":
    unittest.main()
