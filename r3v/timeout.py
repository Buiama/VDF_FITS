"""Liveness extension: timeout-driven widening of the leader window (simulator model, no cryptography).

R3V as published has no timeout: when all N_w candidates of a round are unavailable, the chain halts for good.
Extension: a block carries a timestamp ts; on a parent with timestamp p it is valid for creators of the first
(epoch + 1) windows of the age queue, where epoch = floor((ts - p) / theta). Window w therefore becomes eligible
theta * w after the parent, and an identity starts its puzzle only when it is eligible (no wasted work). A block
of epoch e rotates the queue by (e + 1) * N_w places, i.e. every identity that was eligible moves to the back.

This module is a model for the simulator (identities are queue positions). A real implementation would put the
timestamp into the signed header and reject timestamps beyond a bounded clock skew; the paper already assumes a
partially synchronous network, so loosely synchronised clocks are not a new assumption.
"""
import hashlib
import math
import struct
from dataclasses import dataclass

from r3v.ledger import Ledger
from r3v.light import LightParams, LightProtocol
from r3v.sim import CachedProtocol, HonestNode, SimConfig, Simulation


@dataclass(frozen=True, slots=True)
class TimedBlock:
    height: int
    prev_hash: bytes
    creator: int
    t: int
    timestamp: float
    payload: tuple[bytes, ...]
    hash: bytes


@dataclass(frozen=True, slots=True)
class TimedState:
    height: int
    block_hash: bytes
    timestamp: float
    offset: int     # очередь = offset, offset + 1, ... (mod n): без enrolment она всегда циклический сдвиг
    n: int

    @property
    def queue(self) -> tuple[int, ...]:
        return tuple((self.offset + i) % self.n for i in range(self.n))


def _block_hash(height: int, prev_hash: bytes, creator: int, t: int, timestamp: float,
                payload: tuple[bytes, ...]) -> bytes:
    h = hashlib.sha256(b"timed-block|" + height.to_bytes(8, "big") + prev_hash + creator.to_bytes(8, "big")
                       + t.to_bytes(8, "big") + struct.pack(">d", timestamp) + len(payload).to_bytes(4, "big"))
    for tx in payload:
        h.update(len(tx).to_bytes(4, "big") + tx)
    return h.digest()


class TimeoutLightProtocol(LightProtocol):
    def __init__(self, params: LightParams, theta: float, max_windows: int | None = None) -> None:
        super().__init__(params)
        if theta <= 0:
            raise ValueError("theta must be positive")
        self.theta = theta
        self.max_windows = max_windows        # None: любая идентичность когда-нибудь допускается; иначе окна > max_windows - нет

    def genesis_state(self, identities: int) -> TimedState:
        genesis_hash = hashlib.sha256(b"timed-genesis|" + self.params.salt.to_bytes(8, "big")).digest()
        return TimedState(0, genesis_hash, 0.0, 0, identities)

    def candidates(self, state: TimedState) -> tuple[int, ...]:
        """The first window only (the candidates of epoch 0)."""
        return tuple((state.offset + i) % state.n for i in range(min(self.params.n_w, state.n)))

    def window_index(self, state: TimedState, identity: int) -> int | None:
        w = ((identity - state.offset) % state.n) // self.params.n_w
        return None if self.max_windows is not None and w > self.max_windows else w

    def epoch(self, parent: TimedState, timestamp: float) -> int:
        return max(0, math.floor((timestamp - parent.timestamp) / self.theta + 1e-9))

    def produce_block(self, identity: int, state: TimedState, payload: tuple[bytes, ...] = (), enrollments=(),
                      timestamp: float | None = None, **_ignored) -> TimedBlock:
        if timestamp is None:
            raise ValueError("a timestamp is required")
        t = self.steps(state.block_hash, identity)
        payload = tuple(payload)
        return TimedBlock(state.height + 1, state.block_hash, identity, t, timestamp, payload,
                          _block_hash(state.height + 1, state.block_hash, identity, t, timestamp, payload))

    def check_integrity(self, block: TimedBlock) -> str | None:
        expected = _block_hash(block.height, block.prev_hash, block.creator, block.t, block.timestamp, block.payload)
        return None if block.hash == expected else "block hash mismatch"

    def validate(self, parent: TimedState, block: TimedBlock) -> str | None:
        if block.height != parent.height + 1:
            return "wrong height"
        if block.prev_hash != parent.block_hash:
            return "wrong parent"
        if not block.timestamp > parent.timestamp:
            return "timestamp not after parent"
        window = self.window_index(parent, block.creator)
        if window is None or window > self.epoch(parent, block.timestamp):
            return "creator not eligible"
        return None

    def apply(self, parent: TimedState, block: TimedBlock) -> TimedState:
        shift = min(parent.n, self.params.n_w * (self.epoch(parent, block.timestamp) + 1))
        return TimedState(block.height, block.hash, block.timestamp, (parent.offset + shift) % parent.n, parent.n)


class TimeoutNode(HonestNode):
    """Starts its puzzle at the moment its window becomes eligible: parent timestamp + window * theta."""

    def _on_tip_changed(self) -> None:
        self._epoch += 1
        sim = self.sim
        if sim.stopped:
            return
        state = self.ledger.tip_state
        protocol = self.protocol
        window = protocol.window_index(state, self.pk)
        if window is None or sim.disabled(self, state):
            return
        start = max(sim.time, state.timestamp + window * protocol.theta)
        finish = start + protocol.steps(state.block_hash, self.pk) * sim.step_time / self.speed
        block = protocol.produce_block(self.identity, state, timestamp=finish)
        sim.schedule(finish - sim.time, self._on_mined, block, self._epoch)


def build_light_timeout(cfg: SimConfig, theta: float, max_windows: int | None = None,
                        node_classes: dict | None = None) -> Simulation:
    protocol = CachedProtocol(TimeoutLightProtocol(
        LightParams(n_w=cfg.n_w, difficulty=cfg.difficulty, salt=cfg.seed), theta, max_windows))
    genesis = protocol.genesis_state(cfg.nodes)
    sim = Simulation(step_time=cfg.step_time, delay=cfg.delay, jitter=cfg.jitter, seed=cfg.seed, target_height=cfg.blocks)
    for i in range(cfg.nodes):
        node_class = (node_classes or {}).get(i, TimeoutNode)
        sim.add_node(node_class(sim, i, identity=i, pk=i, ledger=Ledger(protocol, genesis), speed=cfg.speeds.get(i, 1.0)))
    return sim
