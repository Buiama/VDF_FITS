"""Шаг 6b: расширение «окно с таймаутом» - до и после на отказах и DoS из шага 5a, и цена в обычной работе."""
import random

from r3v.adversary import crash_policy, dos_policy, first_stall_round, stall_probability_exact
from r3v.sim import SimConfig, build_light, summarise, theory
from r3v.timeout import build_light_timeout


def add_arguments(parser) -> None:
    parser.add_argument("--nodes", type=int, default=60)
    parser.add_argument("--n-w", type=int, default=3)
    parser.add_argument("--difficulty", type=int, default=40)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--blocks", type=int, default=600)
    parser.add_argument("--theta-factor", type=float, default=4.0, help="theta в долях нормального интервала между блоками")
    parser.add_argument("--trials", type=int, default=30, help="случайных наборов отказавших на каждую долю f")
    parser.add_argument("--fractions", default="0.1,0.2,0.3,0.5")
    parser.add_argument("--seed", type=int, default=1)


def _cfg(args, **kw) -> SimConfig:
    base = dict(nodes=args.nodes, n_w=args.n_w, difficulty=args.difficulty, delay=args.delay, blocks=args.blocks,
                seed=args.seed)
    base.update(kw)
    return SimConfig(**base)


def _after(args, theta, policy=None, **kw):
    sim = build_light_timeout(_cfg(args, **kw), theta)
    if policy is not None:
        sim.disabled = policy
    sim.run()
    return sim


def _widened_share(sim) -> float:
    node = sim.nodes[0]
    chain = node.ledger.main_chain()
    if not chain:
        return 0.0
    protocol = node.protocol
    return sum(protocol.epoch(node.ledger.state(b.prev_hash), b.timestamp) >= 1 for b in chain) / len(chain)


def run(args) -> None:
    n, n_w = args.nodes, args.n_w
    interval, bph = theory(_cfg(args))
    theta = args.theta_factor * interval
    print(f"Окно с таймаутом: блок с отметкой времени ts допускает создателей из первых (e + 1) окон очереди, "
          f"e = floor((ts - ts_родителя) / theta); окно w допускается через w * theta после родителя.")
    print(f"N = {n}, N_w = {n_w}, D = {args.difficulty}, задержка {args.delay} с; нормальный интервал {interval:.1f} с, "
          f"theta = {args.theta_factor} x {interval:.1f} = {theta:.0f} с")

    print("[1/4] Наихудший случай из шага 5a: отказало всё первое окно очереди")
    crashed = set(range(n_w))
    before = build_light(_cfg(args))
    before.disabled = crash_policy(crashed)
    before.run()
    after = _after(args, theta, crash_policy(crashed))
    sa = summarise(after)
    print(f"      без расширения : {'ОСТАНОВКА на высоте ' + str(before.max_height_created) if before.stalled else 'цепь жива'}")
    print(f"      с расширением  : {'ОСТАНОВКА' if after.stalled else 'цепь жива'}, {sa.height} блоков, интервал {sa.mean_interval:.1f} с, "
          f"блоков с расширенным окном {_widened_share(after) * 100:.1f}% (мёртвое окно встречается раз в {n // n_w} раундов)")

    print("[2/4] Случайные отказы доли f узлов (то же множество отказавших для обоих вариантов)")
    print(f"      {'f':>5} {'остановок без расширения':>26} {'остановок с расширением':>24} {'интервал с расширением / норма':>32}")
    rng = random.Random(args.seed)
    base_interval = summarise(_after(args, theta)).mean_interval
    for f in [float(x) for x in args.fractions.split(",")]:
        c = round(f * n)
        stalled_before = stalled_after = 0
        ratios = []
        for _ in range(args.trials):
            dead = set(rng.sample(range(n), c))
            stalled_before += first_stall_round(n, n_w, dead) is not None
            sim = _after(args, theta, crash_policy(dead), blocks=min(args.blocks, 300))
            stalled_after += sim.stalled
            if not sim.stalled:
                ratios.append(summarise(sim).mean_interval / base_interval)
        exact = f" (точно {stall_probability_exact(n, n_w, c):.3f})" if n % n_w == 0 else ""
        mean_ratio = f"x{sum(ratios) / len(ratios):.2f}" if ratios else "-"
        print(f"      {f:>5} {stalled_before:>10} из {args.trials:<3}{exact:>13} {stalled_after:>12} из {args.trials:<3} {mean_ratio:>25}")

    print(f"[3/4] Целевой DoS: адверсарий выводит из строя d кандидатов окна 0 в каждом раунде")
    print(f"      {'d':>2} {'без расширения':>34} {'с расширением':>34}")
    for d in range(n_w + 1):
        plain = build_light(_cfg(args))
        plain.disabled = dos_policy(d)
        plain.run()
        ext = _after(args, theta, dos_policy(d))
        left = ("ОСТАНОВКА на высоте " + str(plain.max_height_created)) if plain.stalled else f"интервал {summarise(plain).mean_interval:.1f} с"
        right = ("ОСТАНОВКА") if ext.stalled else f"интервал {summarise(ext).mean_interval:.1f} с"
        print(f"      {d:>2} {left:>34} {right:>34}")
    print(f"      (чтобы остановить цепь с расширением, нужно выводить из строя ещё n_w кандидатов каждые theta = {theta:.0f} с)")

    print("[4/4] Цена в обычной работе (без отказов): выбор theta")
    print(f"      норма без расширения: {bph:.3f} блока на высоту, интервал {interval:.1f} с")
    print(f"      {'theta / норма':>14} {'блоков на высоту':>17} {'интервал, с':>12} {'расширенных блоков':>19}")
    for factor in (0.25, 0.5, 1, 2, 4, 8):
        sim = _after(args, factor * interval, blocks=max(args.blocks, 1500))
        s = summarise(sim)
        print(f"      {factor:>14} {s.blocks_per_height:>17.3f} {s.mean_interval:>12.1f} {_widened_share(sim) * 100:>18.1f}%")
    print("      Малое theta ускоряет цепь, но запускает лишних кандидатов (больше форков и вычислений); большое theta дорого "
          "при отказах.")
