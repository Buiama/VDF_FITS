"""Хэш-функции R3V: H (в группу) и F (из группы в целое), оба с доменным разделением."""
import hashlib

from gmpy2 import mpz

from helpers.qr_group import VDFGroup

H2G_DOMAIN = b"R3V_H2G_v1|"
F_DOMAIN = b"R3V_F_v1|"


def _mod_bytes(group: VDFGroup) -> int:
    return (int(group.N).bit_length() + 7) // 8


def hash_to_group(group: VDFGroup, data: bytes) -> mpz:
    """H(x): произвольные байты -> элемент QR_N^+ (в статье H : X -> G, случайный оракул).

    Берём SHAKE-256 с запасом 128 бит (смещение от `mod N` пренебрежимо), приводим mod N
    и возводим в квадрат - так результат гарантированно лежит в подгруппе квадратов.
    """
    nb = _mod_bytes(group) + 16
    counter = 0
    while True:
        digest = hashlib.shake_256(H2G_DOMAIN + counter.to_bytes(4, "big") + data).digest(nb)
        z = mpz(int.from_bytes(digest, "big")) % group.N
        a = group.sqr(z)
        if a > 1 and group.is_element(a):
            return a
        counter += 1  # на практике не выполняется (z=0 или не взаимно прост с N)


class PuzzleHash:
    """F(s): элемент группы -> целое из [0, 2^256). Хэшируем нормализованный элемент фиксированной длины."""

    def __init__(self, group: VDFGroup) -> None:
        self._nb = _mod_bytes(group)

    def __call__(self, s: mpz) -> int:
        data = F_DOMAIN + int(s).to_bytes(self._nb, "big")
        return int.from_bytes(hashlib.sha256(data).digest(), "big")
