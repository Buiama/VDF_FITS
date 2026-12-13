"""Канонические байтовые кодировки, общие для VRF-входов и (позже) заголовков блоков."""
from gmpy2 import mpz

from helpers.qr_group import VDFGroup


def element_to_bytes(group: VDFGroup, a: mpz) -> bytes:
    """Fixed-length big-endian encoding of a group element."""
    return int(a).to_bytes((int(group.N).bit_length() + 7) // 8, "big")
