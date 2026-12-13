"""Chain state and the validity rules of R3V.

`ChainState` is the ledger state *after* a given block: everything Eligible(L, PK, r, h_{r-1}) needs. In the
paper h_{r-1} selects the branch of the ledger to read; here the parent state plays that role.
`Protocol` bundles the parameters with the checks of Section III-C (Eligible, VRF.Verify, VDF.Verify) plus
the block signature and the enrolments carried by the block.
"""
from dataclasses import dataclass

from simple.vdf import SimpleVDF
from gmpy2 import mpz

from r3v.block import Block, build_block, compute_hash, header_bytes
from r3v.eligibility import Queue, advance, candidates, initial_queue
from r3v.encoding import element_to_bytes
from r3v.hashing import hash_to_group
from r3v.identity import IdentityRegistry
from r3v.params import PuzzleParams
from r3v.puzzle import MAX_T, VDFPuzzle
from r3v.rsa_fdh import PrivateKey, PublicKey, verify_signature, vrf_prove, vrf_verify

GENESIS_SEED_DOMAIN = b"R3V_GENESIS_SEED_v1|"


@dataclass(frozen=True, slots=True)
class ProtocolParams:
    puzzle: PuzzleParams
    n_w: int = 3                  # leader candidates per round (window N_w)
    enrollment_window: int = 64   # an enrolment may be included at most this many rounds after its attestation

    def __post_init__(self) -> None:
        if self.n_w < 1:
            raise ValueError(f"n_w must be >= 1, got {self.n_w}")
        if self.enrollment_window < 1:
            raise ValueError(f"enrollment_window must be >= 1, got {self.enrollment_window}")


@dataclass(frozen=True, slots=True)
class ChainState:
    """State after the block `block_hash`. Never mutate the registry that a state points to."""
    height: int
    block_hash: bytes
    s: mpz                              # s_r of the latest block: the VRF input of the next round
    registry: IdentityRegistry          # shared between states unless a block enrolls someone
    queue: Queue                        # age queue, oldest first
    recent_hashes: tuple[bytes, ...]    # hashes of the last (enrollment_window + 1) blocks, genesis included

    def hash_at(self, height: int) -> bytes | None:
        first = self.height - len(self.recent_hashes) + 1
        i = height - first
        return self.recent_hashes[i] if 0 <= i < len(self.recent_hashes) else None


class Protocol:
    def __init__(self, params: ProtocolParams, vdf: SimpleVDF | None = None) -> None:
        self.params = params
        self.group = params.puzzle.group
        self.puzzle = VDFPuzzle(params.puzzle, vdf)

    # ---- state ----
    def genesis_state(self, registry: IdentityRegistry) -> ChainState:
        s0 = hash_to_group(self.group, GENESIS_SEED_DOMAIN + registry.genesis_hash)
        return ChainState(height=0, block_hash=registry.genesis_hash, s=s0, registry=registry,
                          queue=initial_queue(registry.members()), recent_hashes=(registry.genesis_hash,))

    def candidates(self, state: ChainState) -> tuple[PublicKey, ...]:
        return candidates(state.queue, self.params.n_w)

    def is_eligible(self, state: ChainState, pk: PublicKey) -> bool:
        """Eligible(L, PK_i, r, h_{r-1}) for round r = state.height + 1."""
        return pk in self.candidates(state)

    def vrf_input(self, state: ChainState) -> bytes:
        return element_to_bytes(self.group, state.s)

    def apply(self, parent: ChainState, block: Block) -> ChainState:
        """State after `block`. Call only for blocks that passed `validate`."""
        registry = parent.registry
        new_members = []
        if block.enrollments:
            registry = registry.copy()
            for e in block.enrollments:
                registry.enroll(e, block.height)
                new_members.append(e.pk)
        queue = advance(parent.queue, self.params.n_w, new_members)
        recent = (parent.recent_hashes + (block.hash,))[-(self.params.enrollment_window + 1):]
        return ChainState(height=block.height, block_hash=block.hash, s=block.s, registry=registry,
                          queue=queue, recent_hashes=recent)

    # ---- mining (Algorithm 1 for one candidate) ----
    def produce_block(self, sk: PrivateKey, state: ChainState, payload: tuple[bytes, ...] = (),
                      enrollments=(), **search_kwargs) -> Block | None:
        """Lines 3-15 of Algorithm 1. Does not check eligibility (an attacker may try anyway).
        Returns None if the search was aborted (see VDFPuzzle.search)."""
        vrf = vrf_prove(sk, self.vrf_input(state))
        solution = self.puzzle.solve(vrf.beta, **search_kwargs)
        if solution is None:
            return None
        return build_block(group=self.group, height=state.height + 1, prev_hash=state.block_hash,
                           creator_sk=sk, vrf=vrf, solution=solution, payload=payload, enrollments=enrollments)

    # ---- validation ----
    def check_integrity(self, block: Block) -> str | None:
        """Parent-independent checks: well-formed encoding and a correct hash."""
        if not (1 <= block.t <= MAX_T):
            return "malformed block"
        try:
            expected = compute_hash(block, self.group)
        except (OverflowError, ValueError, TypeError, AttributeError):
            return "malformed block"
        return None if block.hash == expected else "block hash mismatch"

    def validate(self, parent: ChainState, block: Block) -> str | None:
        """None if `block` is a valid child of `parent`, otherwise a short reason. Cheap checks come first."""
        if block.height != parent.height + 1:
            return "wrong height"
        if block.prev_hash != parent.block_hash:
            return "wrong parent"
        reason = self.check_integrity(block)
        if reason is not None:
            return reason
        if not self.is_eligible(parent, block.creator):
            return "creator not eligible"
        if not verify_signature(block.creator, header_bytes(block, self.group), block.signature):
            return "invalid signature"
        if not vrf_verify(block.creator, self.vrf_input(parent), block.vrf_output, block.vrf_proof):
            return "invalid VRF proof"
        try:
            puzzle_ok = self.puzzle.verify(block.vrf_output, block.t, block.s, block.puzzle_proof)
        except Exception:  # граница доверия: любой мусор в доказательстве = отказ, а не падение ноды
            puzzle_ok = False
        if not puzzle_ok:
            return "invalid puzzle solution"
        return self._check_enrollments(parent, block)

    def _check_enrollments(self, parent: ChainState, block: Block) -> str | None:
        if not block.enrollments:
            return None
        scratch = parent.registry.copy()
        r = block.height
        for e in block.enrollments:
            if not (1 <= e.round_no <= r) or r - e.round_no > self.params.enrollment_window:
                return "enrollment outside validity window"
            if e.latest_hash != parent.hash_at(e.round_no - 1):
                return "enrollment bound to a different chain"
            reason = scratch.check_enrollment(e)
            if reason is not None:
                return f"invalid enrollment: {reason}"
            scratch.enroll(e, r)  # следующая заявка в этом же блоке проверяется уже с учётом этой
        return None
