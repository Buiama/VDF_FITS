"""Шаг 1: VDF-puzzle R3V - поиск решения, доказательство, проверка, простые атаки на проверку."""
import statistics
import time

from simple.models import VDFProof

from helpers.qr_group import QRGroup
from helpers.utils import generate_N
from r3v.params import PuzzleParams
from r3v.puzzle import VDFPuzzle


def add_arguments(parser) -> None:
    parser.add_argument("--n-bits", type=int, default=512, help="размер модуля N (бит)")
    parser.add_argument("--difficulty", type=int, default=64, help="D: среднее число шагов t")
    parser.add_argument("--delta", type=int, default=16, help="шаг чекпоинтов Pietrzak")
    parser.add_argument("--samples", type=int, default=20, help="сколько головоломок решить")


def run(args) -> None:
    print(f"[1/3] Генерация N ({args.n_bits} бит)...")
    t0 = time.perf_counter()
    group = QRGroup(generate_N(args.n_bits))
    print(f"      готово за {time.perf_counter() - t0:.2f} c")

    params = PuzzleParams(group=group, difficulty=args.difficulty, delta=args.delta)
    puzzle = VDFPuzzle(params)

    print(f"[2/3] Решаем {args.samples} головоломок (D={args.difficulty}, delta={args.delta})")
    print(f"      {'#':>3} {'t':>6} {'search,мс':>10} {'prove,мс':>9} {'verify,мс':>10} {'|proof|':>8}  ok")
    ts, search_s, prove_s, verify_s = [], [], [], []
    all_ok = True
    sample = None
    for i in range(args.samples):
        x = f"r3v-demo-input-{i}".encode()
        a = time.perf_counter()
        found = puzzle.search(x)
        b = time.perf_counter()
        proof = puzzle.prove(found)
        c = time.perf_counter()
        ok = puzzle.verify(x, found.t, found.s, proof)
        d = time.perf_counter()
        all_ok &= ok
        ts.append(found.t)
        search_s.append(b - a)
        prove_s.append(c - b)
        verify_s.append(d - c)
        if sample is None and len(proof.mu_values) >= 1:
            sample = (x, found, proof)
        print(f"      {i:>3} {found.t:>6} {(b - a) * 1e3:>10.2f} {(c - b) * 1e3:>9.2f} "
              f"{(d - c) * 1e3:>10.2f} {len(proof.mu_values):>8}  {'OK' if ok else 'FAIL'}")

    print()
    print(f"      все решения прошли проверку: {all_ok}")
    print(f"      среднее t = {statistics.mean(ts):.1f} (теория для геометрического: D = {args.difficulty}), "
          f"min = {min(ts)}, max = {max(ts)}")
    print(f"      цена одного шага (search): {sum(search_s) / sum(ts) * 1e6:.1f} мкс")
    print(f"      prove: в среднем {statistics.mean(prove_s) * 1e3:.2f} мс, "
          f"verify: в среднем {statistics.mean(verify_s) * 1e3:.2f} мс")

    print("[3/3] Атаки на проверку (ожидаем везде False):")
    if sample is None:
        print("      (все t оказались равны 1, увеличь --difficulty)")
        return
    x, found, proof = sample
    mus = list(proof.mu_values)
    mus[0] = group.sqr(mus[0])
    checks = {
        "чужой вход x": puzzle.verify(b"other input", found.t, found.s, proof),
        "неверное t (t+1)": puzzle.verify(x, found.t + 1, found.s, proof),
        "подменённое s": puzzle.verify(x, found.t, group.sqr(found.s), proof),
        "испорченное доказательство": puzzle.verify(x, found.t, found.s, VDFProof(mu_values=mus)),
        "завышенная сложность": VDFPuzzle(PuzzleParams(group=group, difficulty=1 << 200, delta=args.delta)
                                          ).verify(x, found.t, found.s, proof),
    }
    for name, result in checks.items():
        print(f"      {name:<28} -> {result}  {'OK' if result is False else 'ОШИБКА!'}")
