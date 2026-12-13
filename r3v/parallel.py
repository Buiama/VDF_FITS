"""Parallel proof generation for the R3V puzzle, built on the repository's ProcessParallelExecutor.

Only the proof can be parallelised, never the puzzle itself: the squarings form a sequential chain, which is the
point of a VDF. A Pietrzak proof with checkpoints every `delta` steps costs about t / delta independent modular
exponentiations with 128-bit exponents (the workers share these) plus up to roughly 2 * delta * log2(delta)
squarings that the last levels recompute between checkpoints (sequential). The sum is smallest for delta of
about 3 * sqrt(t); at that point proving costs a fraction of solving that shrinks as 1 / sqrt(t).

Why it matters for R3V: Algorithm 1 builds the proof only after the puzzle is solved and before the block can be
broadcast, so proof time is added to the time the winner needs. A node with more cores publishes earlier.
"""
import math
from contextlib import contextmanager

from helpers.executors import ProcessParallelExecutor
from helpers.qr_group import VDFGroup
from simple.vdf import SimpleVDF

from r3v.puzzle import PUZZLE_DOMAIN


@contextmanager
def parallel_vdf(group: VDFGroup, workers: int | None = None, threshold: int = 12):
    """A SimpleVDF whose proofs use a pool of worker processes; the pool is shut down on exit.

    The proofs are identical to the sequential ones (same Fiat-Shamir domain), so any verifier accepts them.
    Batches of at most `threshold` exponentiations are computed in the calling process.
    Pass the result to VDFPuzzle(params, vdf=...) or Protocol(params, vdf=...)."""
    with ProcessParallelExecutor(group.N, max_workers=workers, threshold=threshold) as executor:
        yield SimpleVDF(group, domain_separator=PUZZLE_DOMAIN, executor=executor)


def recommended_delta(mean_steps: int) -> int:
    """Heuristic checkpoint spacing for puzzles of about `mean_steps` steps (the difficulty D).
    delta is a public protocol parameter: it must be fixed for the whole network."""
    return max(1, round(3 * math.sqrt(mean_steps)))
