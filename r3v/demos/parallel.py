"""Шаг 6a: параллельный prove - время доказательства против delta и числа процессов (замеры на вашей машине)."""
import math
import os
import time
from functools import reduce

from helpers.qr_group import QRGroup
from helpers.utils import generate_N
from simple.vdf import SimpleVDF

from r3v.hashing import hash_to_group
from r3v.parallel import parallel_vdf, recommended_delta
from r3v.puzzle import PUZZLE_DOMAIN


def add_arguments(parser) -> None:
    parser.add_argument("--n-bits", type=int, default=512, help="размер модуля N (бит)")
    parser.add_argument("--steps", type=int, default=200000, help="t: длина вычисления (число возведений в квадрат)")
    parser.add_argument("--deltas", default="64,256,1024,4096", help="проверяемые значения delta через запятую")
    parser.add_argument("--workers", default="2,4,8", help="числа процессов для параллельного prove")
    parser.add_argument("--repeats", type=int, default=2, help="повторов замера (берётся минимум)")


def _best(fn, repeats: int) -> tuple[float, object]:
    best, result = math.inf, None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    return best, result


def run(args) -> None:
    deltas = [int(x) for x in args.deltas.split(",")]
    workers = [int(x) for x in args.workers.split(",")]
    T = args.steps
    print(f"[1/3] Подготовка: N = {args.n_bits} бит, t = {T} шагов, логических ядер на машине: {os.cpu_count()}")
    group = QRGroup(generate_N(args.n_bits))
    x = hash_to_group(group, b"parallel benchmark")
    vdf = SimpleVDF(group, domain_separator=PUZZLE_DOMAIN)

    print("[2/3] Решение (последовательная цепочка возведений, параллелить нельзя)")
    step = reduce(math.gcd, deltas)                       # одно вычисление с шагом gcd даёт чекпоинты для всех delta
    start = time.perf_counter()
    solution = vdf.solve(x, T, step)
    t_solve = time.perf_counter() - start
    print(f"      {t_solve:.3f} с ({t_solve / T * 1e6:.2f} мкс на шаг без хэша F; в майнинге добавляется хэш на каждом шаге)")

    print("[3/3] Доказательство: prove/solve - во сколько раз доказывать дольше, чем решать;")
    print("      выигрыш - во сколько раз раньше можно опубликовать блок: (solve + prove_1) / (solve + prove_k)")
    best_sequential = (math.inf, None)
    for delta in deltas:
        checkpoints = {k: v for k, v in solution.checkpoints.items() if k % delta == 0 or k == T}
        t_seq, reference = _best(lambda: vdf.prove(x, solution.y, T, checkpoints, delta), args.repeats)
        assert vdf.verify(x, solution.y, T, reference, delta)
        if t_seq < best_sequential[0]:
            best_sequential = (t_seq, delta)
        print(f"      delta = {delta}: чекпоинтов {len(checkpoints)}, элементов в доказательстве {len(reference.mu_values)}")
        print(f"      {'процессов':>10} {'prove, с':>9} {'ускорение':>10} {'prove/solve':>12} {'выигрыш':>8}  доказательство")
        print(f"      {1:>10} {t_seq:>9.3f} {1.0:>10.2f} {t_seq / t_solve:>12.2f} {1.0:>8.2f}  эталон")
        for w in workers:
            with parallel_vdf(group, workers=w) as pvdf:
                pvdf.prove(x, solution.y, T, checkpoints, delta)           # прогрев: процессы стартуют при первом использовании
                t_par, proof = _best(lambda: pvdf.prove(x, solution.y, T, checkpoints, delta), args.repeats)
            same = proof.mu_values == reference.mu_values
            note = "совпадает" if same else "НЕ СОВПАДАЕТ!"
            if w > (os.cpu_count() or 1):
                note += " (процессов больше, чем ядер)"
            print(f"      {w:>10} {t_par:>9.3f} {t_seq / t_par:>10.2f} {t_par / t_solve:>12.2f} "
                  f"{(t_solve + t_seq) / (t_solve + t_par):>8.2f}  {note}")
    t_best, d_best = best_sequential
    print(f"      Лучший delta при одном процессе: {d_best} (prove/solve = {t_best / t_solve:.2f}); "
          f"эвристика 3*sqrt(t) даёт {recommended_delta(T)}.")
    print("      delta - публичный параметр протокола: его выбирают один раз для всей сети по ожидаемому t (= D).")
