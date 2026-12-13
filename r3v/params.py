"""Параметры R3V. Пока только параметры VDF-puzzle; параметры консенсуса (N_w, N_v, ...) добавим на шаге 4."""
from dataclasses import dataclass

from helpers.qr_group import VDFGroup

HASH_BITS = 256
HASH_MAX = (1 << HASH_BITS) - 1  # M из статьи: максимальное значение хэш-функции F


@dataclass(frozen=True, slots=True)
class PuzzleParams:
    """Публичные параметры VDF-puzzle (должны быть одинаковы у всех участников).

    group:      группа QR_N^+ (модуль N общий для всех, как pp в VDF).
    difficulty: D >= 1. Порог alpha = 1/D, т.е. вероятность успеха на каждом шаге ~ 1/D,
                значит среднее число шагов t равно D (геометрическое распределение).
    delta:      шаг чекпоинтов Pietrzak. ВАЖНО: в simple/vdf.py структура доказательства
                (split_T) зависит от delta, поэтому delta - публичный параметр протокола:
                доказывающий и проверяющий обязаны использовать одно и то же значение.
    """
    group: VDFGroup
    difficulty: int
    delta: int = 64

    def __post_init__(self) -> None:
        if self.difficulty < 1:
            raise ValueError(f"difficulty must be >= 1, got {self.difficulty}")
        if self.delta < 1:
            raise ValueError(f"delta must be >= 1, got {self.delta}")

    @property
    def target(self) -> int:
        """alpha * M: решение валидно, если F(s) <= target."""
        return HASH_MAX // self.difficulty
