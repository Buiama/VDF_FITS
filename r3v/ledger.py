"""Block tree with the longest-chain rule (ties: the first block received stays the tip).

Every accepted block keeps its own ChainState, so any branch can be extended and validated independently.
Blocks whose parent is unknown are kept as orphans and released when the parent arrives.
"""
from dataclasses import dataclass
from enum import Enum

from r3v.block import Block
from r3v.state import ChainState, Protocol


class AddStatus(Enum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    ORPHAN = "orphan"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class AddResult:
    status: AddStatus
    reason: str | None = None
    new_tip: bool = False                 # the main chain tip changed
    reorg_depth: int = 0                  # blocks dropped from the previous main chain (0 = plain extension)
    accepted: tuple[bytes, ...] = ()      # hashes accepted by this call (the block and any released orphans)


class Ledger:
    def __init__(self, protocol: Protocol, genesis_state: ChainState) -> None:
        self.protocol = protocol
        self.genesis_hash = genesis_state.block_hash
        self._states: dict[bytes, ChainState] = {genesis_state.block_hash: genesis_state}
        self._blocks: dict[bytes, Block] = {}
        self._orphans: dict[bytes, list[Block]] = {}   # parent hash -> blocks waiting for it
        self._orphan_hashes: set[bytes] = set()
        self._tip = genesis_state.block_hash

    # ---- queries ----
    @property
    def tip_hash(self) -> bytes:
        return self._tip

    @property
    def tip_state(self) -> ChainState:
        return self._states[self._tip]

    @property
    def height(self) -> int:
        return self.tip_state.height

    def __contains__(self, block_hash: bytes) -> bool:
        return block_hash in self._states

    def block(self, block_hash: bytes) -> Block | None:
        return self._blocks.get(block_hash)

    def state(self, block_hash: bytes) -> ChainState | None:
        return self._states.get(block_hash)

    def num_blocks(self) -> int:
        return len(self._blocks)

    def num_orphans(self) -> int:
        return len(self._orphan_hashes)

    def chain_to(self, tip_hash: bytes) -> list[Block]:
        """Blocks from the first one after genesis up to `tip_hash` (genesis itself is not a Block)."""
        chain = []
        h = tip_hash
        while h != self.genesis_hash:
            block = self._blocks[h]
            chain.append(block)
            h = block.prev_hash
        chain.reverse()
        return chain

    def main_chain(self) -> list[Block]:
        return self.chain_to(self._tip)

    # ---- updates ----
    def add_block(self, block: Block) -> AddResult:
        # хэш пересчитываем сами: иначе подложный блок с «чужим» хэшем отравил бы учёт дубликатов и сирот
        reason = self.protocol.check_integrity(block)
        if reason is not None:
            return AddResult(AddStatus.INVALID, reason)
        if block.hash in self._states or block.hash in self._orphan_hashes:
            return AddResult(AddStatus.DUPLICATE)
        parent_state = self._states.get(block.prev_hash)
        if parent_state is None:
            self._orphans.setdefault(block.prev_hash, []).append(block)
            self._orphan_hashes.add(block.hash)
            return AddResult(AddStatus.ORPHAN)
        reason = self.protocol.validate(parent_state, block)
        if reason is not None:
            return AddResult(AddStatus.INVALID, reason)

        accepted: list[bytes] = []
        new_tip, reorg_depth = False, 0
        pending = [block]
        while pending:
            current = pending.pop()
            if current is not block:  # released orphan: it has not been validated against its parent yet
                if self.protocol.validate(self._states[current.prev_hash], current) is not None:
                    continue
            state = self.protocol.apply(self._states[current.prev_hash], current)
            self._blocks[current.hash] = current
            self._states[current.hash] = state
            accepted.append(current.hash)
            if state.height > self._states[self._tip].height:       # длиннее - переключаемся; равно - остаёмся
                reorg_depth = max(reorg_depth, self._reorg_depth(self._tip, current.hash))
                self._tip = current.hash
                new_tip = True
            for orphan in self._orphans.pop(current.hash, []):
                self._orphan_hashes.discard(orphan.hash)
                pending.append(orphan)
        return AddResult(AddStatus.ACCEPTED, new_tip=new_tip, reorg_depth=reorg_depth, accepted=tuple(accepted))

    def _parent(self, block_hash: bytes) -> bytes:
        return self._blocks[block_hash].prev_hash

    def _reorg_depth(self, old_tip: bytes, new_tip: bytes) -> int:
        """How many blocks of the old main chain are not on the new one."""
        a, b = old_tip, new_tip
        while a != b:
            if self._states[a].height >= self._states[b].height:
                a = self._parent(a)
            else:
                b = self._parent(b)
        return self._states[old_tip].height - self._states[a].height
