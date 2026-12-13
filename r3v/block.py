"""Block structure, canonical encoding, hashing and signing.

Header of the paper: (PK_i, x_r, pi_x, t_r, s_r, pi_s, sigma_i). We add the height (= the round r), the parent
hash, the transaction payload and the enrolment messages carried by the block. The signature covers everything
except itself and the hash; the block hash covers the signature as well.
"""
import dataclasses
import hashlib
from dataclasses import dataclass

from gmpy2 import mpz

from helpers.qr_group import VDFGroup
from simple.models import VDFProof

from r3v.encoding import element_to_bytes
from r3v.identity import Enrollment
from r3v.puzzle import PuzzleSolution
from r3v.rsa_fdh import PrivateKey, PublicKey, VRFOutput, sign

HEADER_DOMAIN = b"R3V_BLOCK_HEADER_v1|"
HASH_DOMAIN = b"R3V_BLOCK_HASH_v1|"


@dataclass(frozen=True, slots=True)
class Block:
    height: int                      # = round r
    prev_hash: bytes                 # h_{r-1}
    creator: PublicKey               # PK_i
    vrf_output: bytes                # x_r
    vrf_proof: bytes                 # pi_x
    t: int                           # t_r
    s: mpz                           # s_r
    puzzle_proof: VDFProof           # pi_s
    payload: tuple[bytes, ...]       # transactions (opaque here)
    enrollments: tuple[Enrollment, ...]
    signature: bytes                 # sigma_i
    hash: bytes


def _lp(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def _payload_digest(payload: tuple[bytes, ...]) -> bytes:
    h = hashlib.sha256(len(payload).to_bytes(4, "big"))
    for tx in payload:
        h.update(_lp(tx))
    return h.digest()


def _enrollments_digest(enrollments: tuple[Enrollment, ...]) -> bytes:
    h = hashlib.sha256(len(enrollments).to_bytes(4, "big"))
    for e in enrollments:
        h.update(_lp(e.signing_bytes() + _lp(e.sponsor_signature)))
    return h.digest()


def header_bytes(block: Block, group: VDFGroup) -> bytes:
    """Canonical bytes that the creator signs (everything except signature and hash)."""
    mu = block.puzzle_proof.mu_values
    return b"".join([
        HEADER_DOMAIN,
        block.height.to_bytes(8, "big"),
        _lp(block.prev_hash),
        _lp(block.creator.to_bytes()),
        _lp(block.vrf_output),
        _lp(block.vrf_proof),
        block.t.to_bytes(8, "big"),
        element_to_bytes(group, block.s),
        len(mu).to_bytes(4, "big"),
        *[element_to_bytes(group, m) for m in mu],
        _payload_digest(block.payload),
        _enrollments_digest(block.enrollments),
    ])


def compute_hash(block: Block, group: VDFGroup) -> bytes:
    return hashlib.sha256(HASH_DOMAIN + header_bytes(block, group) + _lp(block.signature)).digest()


def reseal(block: Block, group: VDFGroup) -> Block:
    """Recompute the hash (used after changing fields; tests and adversaries use it)."""
    return dataclasses.replace(block, hash=compute_hash(block, group))


def sign_block(block: Block, sk: PrivateKey, group: VDFGroup) -> Block:
    """Re-sign with `sk` and recompute the hash."""
    signature = sign(sk, header_bytes(block, group))
    return reseal(dataclasses.replace(block, signature=signature), group)


def build_block(*, group: VDFGroup, height: int, prev_hash: bytes, creator_sk: PrivateKey, vrf: VRFOutput,
                solution: PuzzleSolution, payload: tuple[bytes, ...] = (),
                enrollments: tuple[Enrollment, ...] = ()) -> Block:
    """Algorithm 1, lines 14-15 (without the broadcast): assemble, sign and seal the block."""
    draft = Block(height=height, prev_hash=prev_hash, creator=creator_sk.public, vrf_output=vrf.beta,
                  vrf_proof=vrf.proof, t=solution.t, s=solution.s, puzzle_proof=solution.proof,
                  payload=tuple(payload), enrollments=tuple(enrollments), signature=b"", hash=b"")
    return sign_block(draft, creator_sk, group)
