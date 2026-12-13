from dataclasses import dataclass, field
from typing import Protocol

from gmpy2 import mpz, powmod, invert, jacobi


@dataclass(frozen=True, slots=True)
class QRGroup:
    N: mpz
    half_N: mpz = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, 'N', mpz(self.N))
        object.__setattr__(self, 'half_N', self.N // 2)

    def abs(self, x: mpz) -> mpz:
        x = x % self.N
        if x > self.half_N:
            return self.N - x
        return x

    def mul(self, a: mpz, b: mpz) -> mpz:
        return self.abs(a * b)

    def raw_sqr(self, a: mpz) -> mpz:
        return powmod(a, 2, self.N)

    def sqr(self, a: mpz) -> mpz:
        return self.abs(self.raw_sqr(a))

    def pow(self, base: mpz, exp: mpz) -> mpz:
        return self.abs(powmod(base, exp, self.N))

    def inv(self, a: mpz) -> mpz:
        return self.abs(invert(a, self.N))

    def is_element(self, a: mpz) -> bool:
        return 1 <= a <= self.half_N and jacobi(a, self.N) == 1


class VDFGroup(Protocol):
    N: mpz

    def abs(self, a: mpz) -> mpz: ...
    def sqr(self, a: mpz) -> mpz: ...
    def raw_sqr(self, a: mpz) -> mpz: ...
    def mul(self, a: mpz, b: mpz) -> mpz: ...
    def pow(self, base: mpz, exp: mpz) -> mpz: ...
    def inv(self, a: mpz) -> mpz: ...
    def is_element(self, a: mpz) -> bool: ...
