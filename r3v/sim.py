"""Discrete-event simulation of R3V with honest nodes.

Every node owns a Ledger (its own view of the block tree). Mining is event-driven: when a node adopts a new tip
and is a leader candidate for the next round, it computes its puzzle solution and schedules the moment the block
is ready at  now + t * step_time / speed.  If it adopts another tip before that moment the work is abandoned
(Algorithm 1, line 10). A finished block is added to the node's own ledger and sent to every other node with a
random network delay. Time is simulated: `step_time` is the duration of one squaring (so only the ratio of the
network delay to D * step_time matters).

Two back ends share this code: the real `Protocol` (RSA, VRF, Pietrzak proofs; wrapped in `CachedProtocol` so
that N nodes validate each block once) and `LightProtocol` (no cryptography, for large runs).
"""
import heapq
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean, pstdev

from r3v.ledger import AddResult, Ledger


class CachedProtocol:
    """Memoises the pure functions of Protocol: all honest nodes would compute identical results anyway."""

    def __init__(self, protocol) -> None:
        self._protocol = protocol
        self._integrity: dict[int, tuple] = {}
        self._validate: dict[tuple, tuple] = {}
        self._apply: dict[tuple, object] = {}

    def __getattr__(self, name):           # genesis_state, candidates, is_eligible, produce_block, params, ...
        return getattr(self._protocol, name)

    def check_integrity(self, block):
        hit = self._integrity.get(id(block))
        if hit is None or hit[0] is not block:
            hit = (block, self._protocol.check_integrity(block))
            self._integrity[id(block)] = hit
        return hit[1]

    def validate(self, parent, block):
        key = (parent.block_hash, id(block))
        hit = self._validate.get(key)
        if hit is None or hit[0] is not block:
            hit = (block, self._protocol.validate(parent, block))
            self._validate[key] = hit
        return hit[1]

    def apply(self, parent, block):
        key = (parent.block_hash, block.hash)
        state = self._apply.get(key)
        if state is None:
            state = self._apply[key] = self._protocol.apply(parent, block)
        return state


class Simulation:
    def __init__(self, *, step_time: float, delay: float, jitter: float, seed: int, target_height: int) -> None:
        self.step_time, self.delay, self.jitter = step_time, delay, jitter
        self.target_height = target_height
        self.rng = random.Random(seed)
        self.time = 0.0
        self.stopped = False
        self.nodes: list["HonestNode"] = []
        self.messages = 0
        self.events_processed = 0
        self.created: list[tuple[float, int, int, bytes]] = []   # (time, node index, height, hash)
        self.created_time: dict[bytes, float] = {}
        self.reorgs: Counter = Counter()                          # глубина -> число событий у узла-наблюдателя 0
        self.disabled = lambda node, state: False                 # хук атак: True = узел в этом раунде не майнит
        self._events: list = []
        self._seq = 0

    def add_node(self, node: "HonestNode") -> None:
        self.nodes.append(node)

    @property
    def stalled(self) -> bool:
        """The event queue ran dry before the target height was reached (nobody could produce the next block)."""
        return not self.stopped

    @property
    def max_height_created(self) -> int:
        return max((h for _, _, h, _ in self.created), default=0)

    def schedule(self, delay: float, fn, *args) -> None:
        self._seq += 1
        heapq.heappush(self._events, (self.time + delay, self._seq, fn, args))

    def sample_delay(self) -> float:
        return max(0.0, self.delay * (1.0 + self.jitter * (2.0 * self.rng.random() - 1.0)))

    def broadcast(self, sender: "HonestNode", block) -> None:
        for node in self.nodes:
            if node is not sender:
                self.schedule(self.sample_delay(), node.receive, block)
                self.messages += 1

    def block_created(self, node: "HonestNode", block) -> None:
        self.created.append((self.time, node.index, block.height, block.hash))
        self.created_time[block.hash] = self.time
        if block.height >= self.target_height:
            self.stopped = True          # новых блоков не создаём, но уже отправленные сообщения доставляем

    def run(self) -> None:
        for node in self.nodes:
            node.start()
        while self._events:
            self.time, _, fn, args = heapq.heappop(self._events)
            self.events_processed += 1
            fn(*args)


class HonestNode:
    def __init__(self, sim: Simulation, index: int, identity, pk, ledger: Ledger, speed: float = 1.0) -> None:
        self.sim, self.index, self.identity, self.pk, self.ledger, self.speed = sim, index, identity, pk, ledger, speed
        self._epoch = 0

    @property
    def protocol(self):
        return self.ledger.protocol

    def start(self) -> None:
        self._on_tip_changed()

    def _on_tip_changed(self) -> None:
        self._epoch += 1                                # любая запланированная работа над старой вершиной устарела
        if self.sim.stopped:
            return
        state = self.ledger.tip_state
        if not self.protocol.is_eligible(state, self.pk):
            return
        if self.sim.disabled(self, state):               # сбой или целевой DoS: кандидат раунда недоступен
            return
        block = self.protocol.produce_block(self.identity, state)
        duration = block.t * self.sim.step_time / self.speed
        self.sim.schedule(duration, self._on_mined, block, self._epoch)

    def _on_mined(self, block, epoch: int) -> None:
        if epoch != self._epoch or self.sim.stopped:
            return                                      # пришёл чужой блок раньше: доказательство не строим
        self.sim.block_created(self, block)
        self._after_add(self.ledger.add_block(block))
        self.sim.broadcast(self, block)

    def receive(self, block) -> None:
        self._after_add(self.ledger.add_block(block))

    def _after_add(self, result: AddResult) -> None:
        if result.reorg_depth and self.index == 0:
            self.sim.reorgs[result.reorg_depth] += 1
        if result.new_tip:
            self._on_tip_changed()


# ---------------------------------------------------------------- builders

@dataclass(frozen=True)
class SimConfig:
    nodes: int = 20
    n_w: int = 3
    difficulty: int = 60
    delta: int = 8
    step_time: float = 1.0
    delay: float = 2.0
    jitter: float = 0.0
    blocks: int = 500
    seed: int = 1
    speeds: dict = field(default_factory=dict)   # индекс узла -> множитель скорости (по умолчанию 1.0)


def build_light(cfg: SimConfig, node_classes: dict | None = None) -> Simulation:
    from r3v.light import LightParams, LightProtocol
    protocol = CachedProtocol(LightProtocol(LightParams(n_w=cfg.n_w, difficulty=cfg.difficulty, salt=cfg.seed)))
    genesis = protocol.genesis_state(cfg.nodes)       # общий кэш: состояния цепочки одни на всех, память ~ O(блоки), а не O(узлы x блоки)
    sim = Simulation(step_time=cfg.step_time, delay=cfg.delay, jitter=cfg.jitter, seed=cfg.seed, target_height=cfg.blocks)
    for i in range(cfg.nodes):
        node_class = (node_classes or {}).get(i, HonestNode)
        sim.add_node(node_class(sim, i, identity=i, pk=i, ledger=Ledger(protocol, genesis), speed=cfg.speeds.get(i, 1.0)))
    return sim


def build_real(cfg: SimConfig, group, key_bits: int = 1024, node_classes: dict | None = None) -> Simulation:
    from r3v.identity import MockAttestationService, create_genesis
    from r3v.params import PuzzleParams
    from r3v.rsa_fdh import generate_keypair
    from r3v.state import Protocol, ProtocolParams
    rng = random.Random(cfg.seed)
    keys = [generate_keypair(key_bits, rng) for _ in range(cfg.nodes)]
    ias = MockAttestationService(generate_keypair(key_bits, rng))
    registry = create_genesis(ias, [(f"platform-{i}".encode(), keys[i].public) for i in range(cfg.nodes)])
    protocol = Protocol(ProtocolParams(puzzle=PuzzleParams(group=group, difficulty=cfg.difficulty, delta=cfg.delta),
                                       n_w=cfg.n_w))
    shared = CachedProtocol(protocol)
    genesis = protocol.genesis_state(registry)
    sim = Simulation(step_time=cfg.step_time, delay=cfg.delay, jitter=cfg.jitter, seed=cfg.seed, target_height=cfg.blocks)
    for i, key in enumerate(keys):
        node_class = (node_classes or {}).get(i, HonestNode)
        sim.add_node(node_class(sim, i, identity=key, pk=key.public, ledger=Ledger(shared, genesis),
                                speed=cfg.speeds.get(i, 1.0)))
    return sim


# ---------------------------------------------------------------- results

def theory(cfg: SimConfig) -> tuple[float, float]:
    """(mean block interval, mean number of blocks created per height); valid for jitter = 0 and N > n_w.

    Let q = 1 - 1/D. The first of the n_w candidates finishes after K steps, E[K] = 1 / (1 - q^n_w), and the next
    round starts `delay` later. Every candidate with t_i <= K + w - 1 creates a block before it hears of the first
    one, where w = floor(delay / step_time) + 1 (a block finished at the very instant another one arrives already
    exists). By symmetry E[#blocks] = n_w * P(t <= M + w - 1), where M is the minimum over the other n_w - 1
    candidates, which evaluates to n_w * (1 - q^w (1 - q^(n_w - 1)) / (1 - q^n_w)).
    """
    q = 1.0 - 1.0 / cfg.difficulty
    n = cfg.n_w
    w = math.floor(cfg.delay / cfg.step_time + 1e-9) + 1
    interval = cfg.delay + cfg.step_time / (1.0 - q ** n)
    blocks_per_height = n * (1.0 - q ** w * (1.0 - q ** (n - 1)) / (1.0 - q ** n))
    return interval, blocks_per_height


@dataclass
class SimSummary:
    height: int
    created: int
    blocks_per_height: float
    stale_rate: float
    fork_heights: int
    mean_interval: float
    max_reorg: int
    reorg_events: int
    messages_per_block: float
    slots: dict
    wins: dict
    cv_observed: float
    cv_expected: float


def summarise(sim: Simulation, reference: int = 0) -> SimSummary:
    node = sim.nodes[reference]
    chain = node.ledger.main_chain()
    height = len(chain)
    by_height = Counter(h for _, _, h, _ in sim.created)
    slots: Counter = Counter()
    wins: Counter = Counter(block.creator for block in chain)
    for block in chain:
        slots.update(node.protocol.candidates(node.ledger.state(block.prev_hash)))
    times = [sim.created_time[block.hash] for block in chain]
    pks = [n.pk for n in sim.nodes]
    counts = [wins[pk] for pk in pks]
    n = len(pks)
    return SimSummary(
        height=height, created=len(sim.created),
        blocks_per_height=len(sim.created) / height,
        stale_rate=1.0 - height / len(sim.created),
        fork_heights=sum(1 for c in by_height.values() if c > 1),
        mean_interval=(times[-1] - times[0]) / (height - 1) if height > 1 else float("nan"),
        max_reorg=max(sim.reorgs, default=0), reorg_events=sum(sim.reorgs.values()),
        messages_per_block=sim.messages / len(sim.created),
        slots={pk: slots[pk] for pk in pks}, wins={pk: wins[pk] for pk in pks},
        cv_observed=pstdev(counts) / mean(counts) if mean(counts) else float("nan"),
        cv_expected=math.sqrt((n - 1) / height),
    )
