"""Identity establishment (Section III-A of the paper), TEE route.

Intel SGX remote attestation is mocked: `MockAttestationService` plays the Intel Attestation Service (IAS)
together with the trusted hardware. It knows which physical platform is asking, so it can derive one
pseudonym per platform; the registry accepts at most one identity per pseudonym (the Sybil resistance
of the TEE route). The other two routes in the paper (mining rewards, zero-knowledge certificates)
are not implemented.

Consensus-level freshness checks of an enrolment (round number and latest block hash) belong to the
ledger and are added in the next step; the registry only performs the intrinsic checks.
"""
import dataclasses
import hashlib
from dataclasses import dataclass
from typing import NamedTuple

from r3v.rsa_fdh import PrivateKey, PublicKey, sign, validate_public_key, verify_signature

QUOTE_DOMAIN = b"R3V_QUOTE_v1|"
PSEUDONYM_DOMAIN = b"R3V_PSEUDONYM_v1|"
GENESIS_UD_DOMAIN = b"R3V_GENESIS_UD_v1|"
ENROLL_UD_DOMAIN = b"R3V_ENROLL_UD_v1|"
ENROLL_DOMAIN = b"R3V_ENROLL_v1|"
GENESIS_HASH_DOMAIN = b"R3V_GENESIS_HASH_v1|"


class EnrollmentError(ValueError):
    pass


class AttestationReport(NamedTuple):
    """Signed QUOTE: user_data binds the report to a key (and, for enrolments, to a round and a block)."""
    user_data: bytes
    pseudonym: bytes
    signature: bytes


def _quote_bytes(user_data: bytes, pseudonym: bytes) -> bytes:
    return QUOTE_DOMAIN + user_data + pseudonym


def genesis_user_data(pk: PublicKey) -> bytes:
    """Genesis members: H(PK_i)."""
    return hashlib.sha256(GENESIS_UD_DOMAIN + pk.to_bytes()).digest()


def enrollment_user_data(pk: PublicKey, round_no: int, genesis_hash: bytes, latest_hash: bytes) -> bytes:
    """New members: H(PK_u || cr || hGB || hCB)."""
    return hashlib.sha256(ENROLL_UD_DOMAIN + pk.to_bytes() + round_no.to_bytes(8, "big")
                          + genesis_hash + latest_hash).digest()


class MockAttestationService:
    def __init__(self, key: PrivateKey) -> None:
        self._key = key

    @property
    def public_key(self) -> PublicKey:
        return self._key.public

    def attest(self, platform_id: bytes, user_data: bytes) -> AttestationReport:
        pseudonym = hashlib.sha256(PSEUDONYM_DOMAIN + platform_id).digest()
        return AttestationReport(user_data, pseudonym, sign(self._key, _quote_bytes(user_data, pseudonym)))


def verify_report(ias_public_key: PublicKey, report: AttestationReport) -> bool:
    return verify_signature(ias_public_key, _quote_bytes(report.user_data, report.pseudonym), report.signature)


@dataclass(frozen=True, slots=True)
class Enrollment:
    """M = (PK_u, cr, hCB) plus the attestation report; relayed and signed by a current ledger member."""
    pk: PublicKey
    round_no: int
    latest_hash: bytes
    report: AttestationReport
    sponsor: PublicKey
    sponsor_signature: bytes

    def signing_bytes(self) -> bytes:
        return (ENROLL_DOMAIN + self.pk.to_bytes() + self.round_no.to_bytes(8, "big")
                + len(self.latest_hash).to_bytes(2, "big") + self.latest_hash
                + self.report.user_data + self.report.pseudonym + self.report.signature)


def make_enrollment(service: MockAttestationService, platform_id: bytes, new_pk: PublicKey,
                    sponsor_sk: PrivateKey, round_no: int, genesis_hash: bytes, latest_hash: bytes) -> Enrollment:
    """Whole flow in one call: the platform attests its key, the sponsor relays and signs the message."""
    user_data = enrollment_user_data(new_pk, round_no, genesis_hash, latest_hash)
    report = service.attest(platform_id, user_data)
    unsigned = Enrollment(new_pk, round_no, latest_hash, report, sponsor_sk.public, b"")
    return dataclasses.replace(unsigned, sponsor_signature=sign(sponsor_sk, unsigned.signing_bytes()))


@dataclass(frozen=True, slots=True)
class Identity:
    pk: PublicKey
    pseudonym: bytes
    enrolled_round: int  # 0 for genesis members; otherwise the round of the block that carried the enrolment


class IdentityRegistry:
    """Identities known to a ledger state. Iteration order is enrolment order (used later for the age queue)."""

    def __init__(self, ias_public_key: PublicKey) -> None:
        self.ias_public_key = ias_public_key
        self.genesis_hash = b""
        self._by_fingerprint: dict[bytes, Identity] = {}
        self._pseudonyms: set[bytes] = set()

    def __len__(self) -> int:
        return len(self._by_fingerprint)

    def __contains__(self, pk: PublicKey) -> bool:
        return pk.fingerprint() in self._by_fingerprint

    def get(self, pk: PublicKey) -> Identity | None:
        return self._by_fingerprint.get(pk.fingerprint())

    def members(self) -> list[Identity]:
        return list(self._by_fingerprint.values())

    def copy(self) -> "IdentityRegistry":
        other = IdentityRegistry(self.ias_public_key)
        other.genesis_hash = self.genesis_hash
        other._by_fingerprint = dict(self._by_fingerprint)
        other._pseudonyms = set(self._pseudonyms)
        return other

    def _check_new_identity(self, pk: PublicKey, report: AttestationReport, expected_user_data: bytes) -> str | None:
        if not validate_public_key(pk):
            return "invalid public key"
        if pk in self:
            return "public key already registered"
        if not verify_report(self.ias_public_key, report):
            return "invalid attestation report"
        if report.user_data != expected_user_data:
            return "attestation does not bind this key"
        if report.pseudonym in self._pseudonyms:
            return "platform already enrolled"
        return None

    def _insert(self, pk: PublicKey, pseudonym: bytes, round_no: int) -> None:
        self._by_fingerprint[pk.fingerprint()] = Identity(pk, pseudonym, round_no)
        self._pseudonyms.add(pseudonym)

    def add_genesis_member(self, pk: PublicKey, report: AttestationReport) -> None:
        reason = self._check_new_identity(pk, report, genesis_user_data(pk))
        if reason is not None:
            raise EnrollmentError(reason)
        self._insert(pk, report.pseudonym, 0)

    def check_enrollment(self, enrollment: Enrollment) -> str | None:
        """None if the enrolment is acceptable, otherwise a short reason."""
        expected = enrollment_user_data(enrollment.pk, enrollment.round_no, self.genesis_hash, enrollment.latest_hash)
        reason = self._check_new_identity(enrollment.pk, enrollment.report, expected)
        if reason is not None:
            return reason
        if enrollment.sponsor not in self:
            return "unknown sponsor"
        if not verify_signature(enrollment.sponsor, enrollment.signing_bytes(), enrollment.sponsor_signature):
            return "invalid sponsor signature"
        return None

    def enroll(self, enrollment: Enrollment, included_round: int) -> None:
        reason = self.check_enrollment(enrollment)
        if reason is not None:
            raise EnrollmentError(reason)
        self._insert(enrollment.pk, enrollment.report.pseudonym, included_round)


def create_genesis(service: MockAttestationService,
                   members: list[tuple[bytes, PublicKey]]) -> IdentityRegistry:
    """Genesis Creator: attests every initial platform and fixes hGB over all members and their reports."""
    registry = IdentityRegistry(service.public_key)
    digest = hashlib.sha256(GENESIS_HASH_DOMAIN)
    for platform_id, pk in members:
        report = service.attest(platform_id, genesis_user_data(pk))
        registry.add_genesis_member(pk, report)
        digest.update(pk.to_bytes() + report.signature)
    registry.genesis_hash = digest.digest()
    return registry
