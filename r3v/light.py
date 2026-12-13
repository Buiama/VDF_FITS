"""Lightweight stand-in for `Protocol` (same interface, no cryptography) for large simulations.

The puzzle is replaced by its distribution: the number of steps t is geometric with mean D and is a
deterministic function of (parent hash, creator), exactly as the real puzzle is a deterministic function
of the VRF output. Eligibility and queue rotation use the same functions as the real protocol, so candidate
selection, forks and the longest-chain rule behave identically; only signatures, VRF and proofs are skipped.
"""
import hashlib
import math
from dataclasses import dataclass

from r3v.eligibility import advance, candidates


@dataclass(frozen=True, slots=True)
class LightParams:
    n_w: int
    difficulty: int
    salt: int = 0   # меняет «случайность» puzzle между запусками


@dataclass(frozen=True, slots=True)
class LightBlock:
    height: int
    prev_hash: bytes
    creator: int
    t: int
    payload: tuple[bytes, ...]
    hash: bytes


@dataclass(frozen=True, slots=True)
class LightState:
    height: int
    block_hash: bytes
    queue: tuple[int, ...]


def _block_hash(height: int, prev_hash: bytes, creator: int, t: int, payload: tuple[bytes, ...]) -> bytes:
    h = hashlib.sha256(b"light-block|" + height.to_bytes(8, "big") + prev_hash + creator.to_bytes(8, "big")
                       + t.to_bytes(8, "big") + len(payload).to_bytes(4, "big"))
    for tx in payload:
        h.update(len(tx).to_bytes(4, "big") + tx)
    return h.digest()


class LightProtocol:
    def __init__(self, params: LightParams) -> None:
        self.params = params

    def genesis_state(self, identities: int) -> LightState:
        genesis_hash = hashlib.sha256(b"light-genesis|" + self.params.salt.to_bytes(8, "big")).digest()
        return LightState(0, genesis_hash, tuple(range(identities)))

    def candidates(self, state: LightState) -> tuple[int, ...]:
        return candidates(state.queue, self.params.n_w)

    def is_eligible(self, state: LightState, identity: int) -> bool:
        return identity in self.candidates(state)

    def steps(self, prev_hash: bytes, creator: int) -> int:
        """Geometric(1/D) number of steps, deterministic in (salt, parent, creator): inverse-transform sampling."""
        if self.params.difficulty == 1:
            return 1
        digest = hashlib.sha256(b"light-steps|" + self.params.salt.to_bytes(8, "big") + prev_hash
                                + creator.to_bytes(8, "big")).digest()
        u = (int.from_bytes(digest[:8], "big") + 1) / 2.0 ** 64          # u in (0, 1]
        p = 1.0 / self.params.difficulty
        return max(1, math.ceil(math.log(u) / math.log1p(-p)))

    def produce_block(self, identity: int, state: LightState, payload: tuple[bytes, ...] = (),
                      enrollments=(), **_ignored) -> LightBlock:
        t = self.steps(state.block_hash, identity)
        payload = tuple(payload)
        return LightBlock(state.height + 1, state.block_hash, identity, t, payload,
                          _block_hash(state.height + 1, state.block_hash, identity, t, payload))

    def check_integrity(self, block: LightBlock) -> str | None:
        expected = _block_hash(block.height, block.prev_hash, block.creator, block.t, block.payload)
        return None if block.hash == expected else "block hash mismatch"

    def validate(self, parent: LightState, block: LightBlock) -> str | None:
        if block.height != parent.height + 1:
            return "wrong height"
        if block.prev_hash != parent.block_hash:
            return "wrong parent"
        if not self.is_eligible(parent, block.creator):
            return "creator not eligible"
        return None

    def apply(self, parent: LightState, block: LightBlock) -> LightState:
        return LightState(block.height, block.hash, advance(parent.queue, self.params.n_w))
