"""VDF-puzzle R3V (Definition 2 + цикл из Algorithm 1, строки 4-12).

Решение: тройка S = (t, s, pi_s), где
    s = H(x)^(2^t)  в QR_N^+,     F(s) <= alpha * M,
а pi_s - доказательство Pietrzak (simple/vdf.py), что s получено из H(x) ровно t возведениями в квадрат.
Число шагов t заранее неизвестно (геометрическое со средним D).
"""
from typing import Callable, NamedTuple

from gmpy2 import mpz

from simple.models import VDFProof
from simple.vdf import SimpleVDF

from r3v.hashing import PuzzleHash, hash_to_group
from r3v.params import PuzzleParams

PUZZLE_DOMAIN = b"R3V_VDF_Puzzle"
MAX_T = (1 << 63) - 1  # FiatShamirTranscript кодирует T в 8 байт


class PuzzleSearchResult(NamedTuple):
    t: int
    s: mpz
    checkpoints: dict[int, mpz]  # {0, delta, 2*delta, ..., t} -> значения цепочки (нужны для prove)


class PuzzleSolution(NamedTuple):
    t: int
    s: mpz
    proof: VDFProof


class VDFPuzzle:
    def __init__(self, params: PuzzleParams, vdf: SimpleVDF | None = None) -> None:
        self.params = params
        self.vdf = vdf if vdf is not None else SimpleVDF(params.group, domain_separator=PUZZLE_DOMAIN)
        if self.vdf.group.N != params.group.N:
            raise ValueError("VDF group modulus does not match puzzle params")
        self._F = PuzzleHash(params.group)

    def search(self, x: bytes, *, max_steps: int | None = None,
               should_abort: Callable[[], bool] | None = None, abort_check_every: int = 256
               ) -> PuzzleSearchResult | None:
        """Строки 4-9 Algorithm 1: считаем s_t = H(x)^(2^t), пока F(s_t) > alpha*M.

        Возвращает None, если исчерпан max_steps или should_abort() вернул True
        (в статье: пришёл чужой блок, ReceiveNBlock != 0 - тогда доказательство не строим).
        Значение на каждом шаге нормализуется (group.sqr = abs(raw_sqr)): F считается от
        элемента группы, а не от «сырого» остатка, иначе проверяющий получил бы другой хэш.
        """
        p = self.params
        sqr = p.group.sqr
        F = self._F
        target = p.target
        delta = p.delta

        curr = hash_to_group(p.group, x)
        checkpoints: dict[int, mpz] = {0: curr}
        t = 0
        while True:
            curr = sqr(curr)
            t += 1
            if t % delta == 0:
                checkpoints[t] = curr
            if F(curr) <= target:
                checkpoints[t] = curr  # prove ожидает чекпоинт и в конечной точке T
                return PuzzleSearchResult(t=t, s=curr, checkpoints=checkpoints)
            if max_steps is not None and t >= max_steps:
                return None
            if should_abort is not None and t % abort_check_every == 0 and should_abort():
                return None
            if t >= MAX_T:
                return None

    def prove(self, found: PuzzleSearchResult) -> VDFProof:
        """Строки 10-12 Algorithm 1: доказательство Pietrzak для (H(x), s, t)."""
        return self.vdf.prove(found.checkpoints[0], found.s, found.t, found.checkpoints, self.params.delta)

    def solve(self, x: bytes, **search_kwargs) -> PuzzleSolution | None:
        found = self.search(x, **search_kwargs)
        if found is None:
            return None
        return PuzzleSolution(t=found.t, s=found.s, proof=self.prove(found))

    def verify(self, x: bytes, t: int, s: mpz, proof: VDFProof) -> bool:
        """VDF.Verify + проверка сложности F(s) <= alpha*M (уравнения (1) и (2) из статьи)."""
        if not (1 <= t <= MAX_T):
            return False
        group = self.params.group
        if not group.is_element(s):
            return False
        if self._F(s) > self.params.target:
            return False
        base = hash_to_group(group, x)
        return self.vdf.verify(base, s, t, proof, self.params.delta)
