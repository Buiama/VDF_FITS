"""Шаг 4: сеть честных нод R3V (лёгкий или реальный режим) - форки, интервалы между блоками, справедливость."""
import math
import time
from collections import Counter
from statistics import mean, pstdev

from helpers.qr_group import QRGroup
from helpers.utils import generate_N
from r3v.sim import SimConfig, build_light, build_real, summarise, theory


def add_arguments(parser) -> None:
    parser.add_argument("--mode", choices=["light", "real"], default="light",
                        help="light - без криптографии (быстро), real - настоящие подписи, VRF и доказательства")
    parser.add_argument("--nodes", type=int, default=20)
    parser.add_argument("--n-w", type=int, default=3)
    parser.add_argument("--difficulty", type=int, default=60, help="D: среднее число шагов puzzle одного кандидата")
    parser.add_argument("--step-time", type=float, default=1.0, help="длительность одного шага в симуляции, с")
    parser.add_argument("--delay", type=float, default=2.0, help="сетевая задержка доставки блока, с")
    parser.add_argument("--jitter", type=float, default=0.0, help="разброс задержки (доля, 0..1)")
    parser.add_argument("--blocks", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--speed0", type=float, default=1.0, help="множитель скорости узла 0 (остальные 1.0)")
    parser.add_argument("--delta", type=int, default=8, help="(real) шаг чекпоинтов")
    parser.add_argument("--n-bits", type=int, default=512, help="(real) размер N")
    parser.add_argument("--key-bits", type=int, default=1024, help="(real) размер RSA-ключей")


def run(args) -> None:
    cfg = SimConfig(nodes=args.nodes, n_w=args.n_w, difficulty=args.difficulty, delta=args.delta,
                    step_time=args.step_time, delay=args.delay, jitter=args.jitter, blocks=args.blocks,
                    seed=args.seed, speeds={0: args.speed0} if args.speed0 != 1.0 else {})
    print(f"[1/3] Конфигурация: режим {args.mode}, узлов {cfg.nodes}, N_w = {cfg.n_w}, D = {cfg.difficulty}, "
          f"шаг {cfg.step_time} с, задержка {cfg.delay} с (джиттер {cfg.jitter}), цель {cfg.blocks} блоков")
    if args.mode == "real":
        group = QRGroup(generate_N(args.n_bits))
        sim = build_real(cfg, group, key_bits=args.key_bits)
    else:
        sim = build_light(cfg)

    print("[2/3] Симуляция...")
    started = time.perf_counter()
    sim.run()
    wall = time.perf_counter() - started
    print(f"      смоделировано {sim.time:.0f} с сетевого времени за {wall:.2f} с реального, событий: {sim.events_processed}")

    s = summarise(sim)
    interval, bph = theory(cfg)
    per_height = Counter(h for _, _, h, _ in sim.created)
    se = pstdev([per_height[h] for h in range(1, s.height + 1)]) / math.sqrt(s.height)
    ok = abs(s.blocks_per_height - bph) <= 3 * se
    note = ("" if cfg.jitter == 0 else " (теория выведена для джиттера 0)")
    if cfg.speeds:
        note += " (теория выведена для равных скоростей, расхождение ожидаемо)"
    print("[3/3] Результаты")
    print(f"      главная цепочка: {s.height} блоков, всего создано {s.created}")
    print(f"      блоков на высоту: {s.blocks_per_height:.4f} ± {se:.4f} | теория {bph:.4f}  "
          f"{'в пределах 3σ' if ok else 'РАСХОЖДЕНИЕ'}{note}")
    print(f"      доля устаревших блоков: {s.stale_rate * 100:.2f}%, высот с конкурирующими блоками: {s.fork_heights}")
    print(f"      среднее время между блоками: {s.mean_interval:.2f} с | теория {interval:.2f} с{note}")
    print(f"      реорганизаций у узла 0: {s.reorg_events}, максимальная глубина: {s.max_reorg}")
    print(f"      сообщений на блок: {s.messages_per_block:.1f} (ожидаем N - 1 = {cfg.nodes - 1}: рассылает один лидер)")

    pks = [n.pk for n in sim.nodes]
    slots = [s.slots[pk] for pk in pks]
    wins = [s.wins[pk] for pk in pks]
    print(f"      слотов кандидата: min {min(slots)}, max {max(slots)} (ожидаем разницу <= 1)")
    print(f"      блоков на идентичность: min {min(wins)}, среднее {mean(wins):.1f}, max {max(wins)}; "
          f"CV {s.cv_observed:.3f} (для честной лотереи ожидаем около {s.cv_expected:.3f})")
    if cfg.speeds:
        share = wins[0] / s.height
        print(f"      узел 0 (скорость x{args.speed0}): доля блоков {share * 100:.1f}% при доле слотов "
              f"{slots[0] / sum(slots) * 100:.1f}% (поровну было бы {100 / cfg.nodes:.1f}%)")
