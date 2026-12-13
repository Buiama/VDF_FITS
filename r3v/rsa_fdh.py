"""RSA-FDH primitives: signatures and a verifiable random function (VRF).

The VRF follows the RSA-FDH-VRF construction (cf. RFC 9381): the proof is pi = H(alpha)^d mod n
and the output is beta = SHA-256(pi). Because gcd(e, phi(n)) = 1, the e-th root of H(alpha) is unique,
so a key holder cannot produce two different outputs for one input (uniqueness).

Signatures and VRF share one key pair but use different hash domains. Key generation is assumed
honest (in the paper's TEE setting it happens inside the enclave); this is why `validate_public_key`
can only perform syntactic checks.
"""
import hashlib
import random
import secrets
from dataclasses import dataclass
from typing import NamedTuple

from gmpy2 import gcd, invert, mpz, next_prime, powmod

PUBLIC_EXPONENT = 65537
MIN_MODULUS_BITS = 256  # у реальных систем >= 2048; для симуляции допускаем меньше

SIG_DOMAIN = b"R3V_SIG_v1|"
VRF_DOMAIN = b"R3V_VRF_v1|"
VRF_OUT_DOMAIN = b"R3V_VRF_OUT_v1|"
PK_DOMAIN = b"R3V_PK_v1|"


@dataclass(frozen=True, slots=True)
class PublicKey:
    n: mpz
    e: int = PUBLIC_EXPONENT

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", mpz(self.n))

    @property
    def size_bytes(self) -> int:
        return (int(self.n).bit_length() + 7) // 8

    def to_bytes(self) -> bytes:
        """Canonical encoding: length || n || e."""
        return (self.size_bytes.to_bytes(4, "big") + int(self.n).to_bytes(self.size_bytes, "big")
                + self.e.to_bytes(8, "big"))

    def fingerprint(self) -> bytes:
        return hashlib.sha256(PK_DOMAIN + self.to_bytes()).digest()


@dataclass(frozen=True, slots=True)
class PrivateKey:
    public: PublicKey
    d: mpz


class VRFOutput(NamedTuple):
    beta: bytes   # 32-byte pseudorandom output (x_r in the paper)
    proof: bytes  # pi_x in the paper


def validate_public_key(pk: PublicKey) -> bool:
    """Syntactic checks only (the factorisation is unknown to verifiers)."""
    return (pk.e == PUBLIC_EXPONENT and pk.n % 2 == 1
            and int(pk.n).bit_length() >= MIN_MODULUS_BITS)


def _random_prime(bits: int, rng: random.Random | None) -> mpz:
    while True:
        r = rng.getrandbits(bits) if rng is not None else secrets.randbits(bits)
        candidate = mpz(r) | 1 | (1 << (bits - 1)) | (1 << (bits - 2))  # два старших бита -> |p*q| = 2*bits
        p = next_prime(candidate)
        if int(p).bit_length() == bits:
            return p


def generate_keypair(bits: int = 1024, rng: random.Random | None = None) -> PrivateKey:
    """RSA key pair with a `bits`-bit modulus. Pass a seeded `rng` for reproducible simulations."""
    if bits < MIN_MODULUS_BITS or bits % 2:
        raise ValueError(f"modulus size must be even and >= {MIN_MODULUS_BITS} bits, got {bits}")
    while True:
        p = _random_prime(bits // 2, rng)
        q = _random_prime(bits // 2, rng)
        if p == q:
            continue
        phi = (p - 1) * (q - 1)
        if gcd(PUBLIC_EXPONENT, phi) != 1:
            continue
        return PrivateKey(public=PublicKey(p * q), d=mpz(invert(PUBLIC_EXPONENT, phi)))


def _fdh(n: mpz, domain: bytes, message: bytes) -> mpz:
    """Full-domain hash into Z_n^* (128 лишних бит делают смещение от mod n пренебрежимым)."""
    nb = (int(n).bit_length() + 7) // 8 + 16
    counter = 0
    while True:
        digest = hashlib.shake_256(domain + counter.to_bytes(4, "big") + message).digest(nb)
        h = mpz(int.from_bytes(digest, "big")) % n
        if h > 1 and gcd(h, n) == 1:
            return h
        counter += 1


def _to_fixed(pk: PublicKey, value: mpz) -> bytes:
    return int(value).to_bytes(pk.size_bytes, "big")


def _from_fixed(pk: PublicKey, data: bytes) -> mpz | None:
    """Строгий разбор: фиксированная длина и 0 < v < n (иначе у одного значения были бы разные кодировки)."""
    if len(data) != pk.size_bytes:
        return None
    value = mpz(int.from_bytes(data, "big"))
    return value if 0 < value < pk.n else None


def sign(sk: PrivateKey, message: bytes) -> bytes:
    pk = sk.public
    h = _fdh(pk.n, SIG_DOMAIN, message)
    return _to_fixed(pk, powmod(h, sk.d, pk.n))


def verify_signature(pk: PublicKey, message: bytes, signature: bytes) -> bool:
    if not validate_public_key(pk):
        return False
    sig = _from_fixed(pk, signature)
    if sig is None:
        return False
    return powmod(sig, pk.e, pk.n) == _fdh(pk.n, SIG_DOMAIN, message)


def _vrf_beta(proof: bytes) -> bytes:
    return hashlib.sha256(VRF_OUT_DOMAIN + proof).digest()


def vrf_prove(sk: PrivateKey, alpha: bytes) -> VRFOutput:
    """(x, pi_x) <- VRF_sk(alpha): Algorithm 1, line 3."""
    pk = sk.public
    h = _fdh(pk.n, VRF_DOMAIN, alpha)
    proof = _to_fixed(pk, powmod(h, sk.d, pk.n))
    return VRFOutput(beta=_vrf_beta(proof), proof=proof)


def vrf_verify(pk: PublicKey, alpha: bytes, beta: bytes, proof: bytes) -> bool:
    """VRF.Verify(PK, alpha, x, pi_x)."""
    if not validate_public_key(pk):
        return False
    pi = _from_fixed(pk, proof)
    if pi is None:
        return False
    if powmod(pi, pk.e, pk.n) != _fdh(pk.n, VRF_DOMAIN, alpha):
        return False
    return beta == _vrf_beta(proof)
