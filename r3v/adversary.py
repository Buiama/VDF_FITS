"""Faulty and Byzantine behaviours for the simulator: crashes, targeted DoS, equivocation.

Liveness analysis does not need the simulator: the queue rotation is deterministic, so the first round in
which every leader candidate is faulty can be computed directly (`first_stall_round`). Because R3V has no
timeout, such a round halts the chain for good.
"""
import math
import random
from math import comb

from r3v.eligibility import advance, candidates
from r3v.sim import HonestNode


# ---------------------------------------------------------------- policies for Simulation.disabled

def crash_policy(crashed: set[int]):
    """The nodes with these indices never produce blocks (crash faults or silent Byzantine nodes)."""
    return lambda node, state: node.index in crashed


def dos_policy(d: int):
    """Targeted DoS: the adversary knows the candidates in advance and knocks out the first `d` of them in every round."""
    def policy(node, state) -> bool:
        cands = node.protocol.candidates(state)
        return node.pk in cands and cands.index(node.pk) < d
    return policy


# ---------------------------------------------------------------- liveness analysis

def first_stall_round(n_identities: int, n_w: int, faulty: set[int]) -> int | None:
    """First round whose candidates are all faulty, or None if no such round exists (identities are 0..n-1 in
    queue order). The queue is rotated by n_w every round, so it repeats after n / gcd(n, n_w) rounds."""
    queue = tuple(range(n_identities))
    for round_no in range(1, n_identities // math.gcd(n_identities, n_w) + 1):
        if all(c in faulty for c in candidates(queue, n_w)):
            return round_no
        queue = advance(queue, n_w)
    return None


def stall_probability(n_identities: int, n_w: int, n_faulty: int, trials: int, rng: random.Random) -> float:
    """Monte Carlo: probability that a uniformly random set of faulty identities eventually halts the chain."""
    hits = sum(first_stall_round(n_identities, n_w, set(rng.sample(range(n_identities), n_faulty))) is not None
               for _ in range(trials))
    return hits / trials


def stall_probability_exact(n_identities: int, n_w: int, n_faulty: int) -> float:
    """Exact value when n_w divides n (the windows are then a fixed partition into m = n / n_w groups):
    inclusion-exclusion over the groups that are entirely faulty."""
    if n_identities % n_w:
        raise ValueError("exact formula needs n_w to divide the number of identities")
    m = n_identities // n_w
    no_stall = sum((-1) ** k * comb(m, k) * comb(n_identities - k * n_w, n_faulty - k * n_w)
                   for k in range(0, min(m, n_faulty // n_w) + 1))
    return 1.0 - no_stall / comb(n_identities, n_faulty)


# ---------------------------------------------------------------- Byzantine node

class EquivocatingNode(HonestNode):
    """When it finishes a block it makes a twin (same puzzle solution, different payload), sends one of them
    first to the even-indexed nodes and the other first to the odd-indexed ones, and each side hears about the
    other block one more network delay later (relay). R3V has no penalty for this: the puzzle does not depend
    on the payload, so both blocks are valid."""

    def _on_mined(self, block, epoch: int) -> None:
        if epoch != self._epoch or self.sim.stopped:
            return
        sim = self.sim
        twin = self.protocol.produce_block(self.identity, self.ledger.state(block.prev_hash), payload=(b"equivocation",))
        sim.block_created(self, block)
        sim.block_created(self, twin)
        self.ledger.add_block(twin)                      # равная высота: вершина не меняется
        self._after_add(self.ledger.add_block(block))
        for node in sim.nodes:
            if node is self:
                continue
            first, second = (block, twin) if node.index % 2 == 0 else (twin, block)
            d1 = sim.sample_delay()
            sim.schedule(d1, node.receive, first)
            sim.schedule(d1 + sim.sample_delay(), node.receive, second)
            sim.messages += 2
