"""Шаг 5a: отказы, целевой DoS и equivocation против R3V - живость и форки."""
import random

from r3v.adversary import (EquivocatingNode, crash_policy, dos_policy, first_stall_round, stall_probability,
                           stall_probability_exact)
from r3v.private_attack import (dense_placement, nakamoto_success, random_placement, start_policies,
                                success_probability)
from r3v.sim import SimConfig, build_light, summarise, theory


def add_arguments(parser) -> None:
    parser.add_argument("--attack", choices=["crash", "window", "dos", "equivocation", "private"], required=True)
    parser.add_argument("--nodes", type=int, default=60)
    parser.add_argument("--n-w", type=int, default=3)
    parser.add_argument("--n-w-list", default="1,2,3,5", help="(crash) какие N_w сравнивать")
    parser.add_argument("--fractions", default="", help="доли нарушителей/отказавших через запятую")
    parser.add_argument("--trials", type=int, default=2000, help="(crash) выборок Монте-Карло")
    parser.add_argument("--difficulty", type=int, default=60)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--blocks", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ks", default="1,3,6", help="(private) глубины отката k")
    parser.add_argument("--placements", type=int, default=20, help="(private) случайных расстановок адверсария на ячейку")
    parser.add_argument("--select-trials", type=int, default=50, help="(private) прогонов на выбор лучшего старта")
    parser.add_argument("--eval-trials", type=int, default=300, help="(private) независимых прогонов на оценку")
    parser.add_argument("--big-nodes", type=int, default=1000, help="(private) N для таблицы идеального контроля позиций")


def _floats(text: str, default: str) -> list[float]:
    return [float(x) for x in (text or default).split(",")]


def run(args) -> None:
    {"crash": _crash, "window": _window, "dos": _dos, "equivocation": _equivocation, "private": _private}[args.attack](args)


def _cfg(args, n_w=None, nodes=None, blocks=None) -> SimConfig:
    return SimConfig(nodes=nodes or args.nodes, n_w=n_w or args.n_w, difficulty=args.difficulty, delay=args.delay,
                     blocks=blocks or args.blocks, seed=args.seed)


def _crash(args) -> None:
    fractions = _floats(args.fractions, "0.05,0.1,0.2,0.3")
    n_w_list = [int(x) for x in args.n_w_list.split(",")]
    rng = random.Random(args.seed)
    print(f"Отказ (crash/молчание) доли f узлов, N = {args.nodes}. В таблице: вероятность, что цепь остановится НАВСЕГДА")
    print("(у R3V нет таймаута: раунд, где все N_w кандидатов недоступны, не закончится никогда).")
    header = "  ".join(f"f={f:<4}" for f in fractions)
    print(f"      {'N_w':>4}  {header}   | блоков на высоту | интервал, с | метод")
    for n_w in n_w_list:
        cells, method = [], "точно"
        for f in fractions:
            c = round(f * args.nodes)
            if args.nodes % n_w == 0:
                cells.append(stall_probability_exact(args.nodes, n_w, c))
            else:
                method = "Монте-Карло"
                cells.append(stall_probability(args.nodes, n_w, c, args.trials, rng))
        interval, bph = theory(_cfg(args, n_w=n_w))
        print(f"      {n_w:>4}  " + "  ".join(f"{v:<6.3f}" for v in cells) + f"   | {bph:>16.3f} | {interval:>11.2f} | {method}")
    print("      (больше N_w - устойчивее к отказам, но больше форков: это и есть компромисс параметра)")

    print("Проверка симулятором: предсказание анализа против прогона (случайные наборы отказавших)")
    f = max(fractions)
    c = round(f * args.nodes)
    found = {}
    for _ in range(2000):
        crashed = set(rng.sample(range(args.nodes), c))
        found.setdefault(first_stall_round(args.nodes, args.n_w, crashed) is None, crashed)
        if len(found) == 2:
            break
    for no_stall, crashed in sorted(found.items(), reverse=True):
        predicted = first_stall_round(args.nodes, args.n_w, crashed)
        sim = build_light(_cfg(args, blocks=min(args.blocks, 400)))
        sim.disabled = crash_policy(crashed)
        sim.run()
        if no_stall:
            verdict = "OK" if not sim.stalled else "ОШИБКА: цепь остановилась"
            print(f"      f={f}, отказавших {c}: анализ - остановки нет | симуляция: цепь жива, высота {sim.max_height_created} {verdict}")
        else:
            ok = sim.stalled and sim.max_height_created == predicted - 1
            print(f"      f={f}, отказавших {c}: анализ - остановка в раунде {predicted} | симуляция: остановилась на высоте "
                  f"{sim.max_height_created} {'OK' if ok else 'РАСХОЖДЕНИЕ'}")


def _window(args) -> None:
    n, n_w = args.nodes, args.n_w
    print(f"Наихудший случай, N = {n}, N_w = {n_w}: сколько отказавших нужно, чтобы остановить цепь")
    spread = {i for i in range(n) if i % n_w != n_w - 1}                 # в каждом окне жив ровно один
    cases = {
        f"{n_w} отказавших, стоящих в одном окне очереди (узлы 0..{n_w - 1})": set(range(n_w)),
        f"{n_w - 1} отказавших в том же окне": set(range(n_w - 1)),
        f"{n_w} отказавших подряд, но со сдвигом на 1 (узлы 1..{n_w})": set(range(1, n_w + 1)),
        f"{len(spread)} отказавших ({len(spread) * 100 // n}% узлов), в каждом окне жив один": spread,
    }
    for name, crashed in cases.items():
        predicted = first_stall_round(n, n_w, crashed)
        sim = build_light(_cfg(args, blocks=min(args.blocks, 300)))
        sim.disabled = crash_policy(crashed)
        sim.run()
        state = (f"ОСТАНОВКА на высоте {sim.max_height_created} (предсказано: раунд {predicted})" if sim.stalled
                 else f"цепь жива, {summarise(sim).height} блоков")
        print(f"      {name:<62} -> {state}")
    print(f"      Вывод: остановить цепь могут всего {n_w} отказавших/подкупленных идентичностей в одном окне (при любом N),")
    print(f"      а при равномерном расположении цепь переживает отказ {len(spread) * 100 // n}% узлов; BFT выдерживает не больше N/3 = {n // 3}.")


def _dos(args) -> None:
    print(f"Целевой DoS: адверсарий знает кандидатов заранее и каждый раунд выводит из строя d из N_w = {args.n_w}")
    print(f"      {'d':>2} {'кандидатов осталось':>20} {'интервал, с':>12} {'теория, с':>10} {'блоков на высоту':>17}  итог")
    for d in range(args.n_w + 1):
        sim = build_light(_cfg(args))
        sim.disabled = dos_policy(d)
        sim.run()
        if sim.stalled:
            print(f"      {d:>2} {args.n_w - d:>20} {'-':>12} {'-':>10} {'-':>17}  ЦЕПЬ ОСТАНОВЛЕНА на высоте {sim.max_height_created}")
            continue
        s = summarise(sim)
        interval, _ = theory(_cfg(args, n_w=args.n_w - d))
        print(f"      {d:>2} {args.n_w - d:>20} {s.mean_interval:>12.2f} {interval:>10.2f} {s.blocks_per_height:>17.3f}  работает")
    print("      Стоимость атаки: d целей на каждый раунд; в PoW лидера заранее знать нельзя.")


def _equivocation(args) -> None:
    fractions = _floats(args.fractions, "0,0.1,0.2,0.4")
    nodes = min(args.nodes, 30)
    print(f"Equivocation: доля f узлов при выигрыше раунда рассылает два блока с одним решением puzzle (N = {nodes})")
    print(f"      {'f':>5} {'блоков на высоту':>17} {'устаревших':>11} {'форк-высот':>11} {'реорг. у узла 0':>16} {'макс. глубина':>14}")
    for f in fractions:
        rng = random.Random(100 + args.seed)
        byz = set(rng.sample(range(1, nodes), round(f * nodes)))          # узел 0 - честный наблюдатель
        sim = build_light(_cfg(args, nodes=nodes), node_classes={i: EquivocatingNode for i in byz})
        sim.run()
        s = summarise(sim)
        print(f"      {f:>5} {s.blocks_per_height:>17.3f} {s.stale_rate * 100:>10.1f}% {s.fork_heights:>11} "
              f"{s.reorg_events:>16} {s.max_reorg:>14}")
    print("      Штрафа за equivocation в R3V нет (puzzle не зависит от payload), поэтому оба блока валидны.")


def _private(args) -> None:
    fractions = _floats(args.fractions, "0.1,0.2,0.3")
    ks = [int(x) for x in args.ks.split(",")]
    rng = random.Random(args.seed)
    n, n_w, D, delay = args.nodes, args.n_w, args.difficulty, args.delay
    print(f"Атака приватной цепочкой: N = {n}, N_w = {n_w}, D = {D}, задержка {delay} с. Вероятность откатить >= k публичных блоков.")
    print("Адверсарий форкает цепь, не публикует свои блоки и выкладывает приватную ветку, когда она длиннее.")
    print("Приватная ветка требует адверсарного кандидата на КАЖДОЙ высоте: иначе она застревает навсегда.")
    print(f"      {'f':>5} {'k':>2} | {'случайный старт':>15} | {'лучший старт':>12} | {'PoW (q=f)':>10}")
    for f in fractions:
        for k in ks:
            random_ps, best_ps = [], []
            for _ in range(args.placements):
                adv = random_placement(n, round(f * n), rng)
                r, b = start_policies(n, n_w, adv, D, delay, k, rng, args.select_trials, args.eval_trials)
                random_ps.append(r)
                best_ps.append(b)
            print(f"      {f:>5} {k:>2} | {sum(random_ps) / len(random_ps):>15.4f} | {sum(best_ps) / len(best_ps):>12.4f} | "
                  f"{nakamoto_success(f, k):>10.4f}")
    print("      'лучший старт': адверсарий знает расписание кандидатов заранее (оно детерминировано) и выбирает момент форка.")

    big = args.big_nodes
    print(f"Идеализированный контроль позиций (верхняя оценка для адверсария), N = {big}: сколько идентичностей нужно для P >= 0.5")
    print("(адверсарий владеет N_w - 1 местами в каждом из R подряд идущих окон; честному нужно по одному месту в окне)")
    print(f"      {'k':>2} {'окон R':>7} {'идентичностей':>14} {'их доля':>8} {'P(успех)':>9} | {'PoW при той же доле':>20}")
    for k in sorted(set(ks) | {1, 2, 4, 6, 8}):
        for windows in range(1, 40):
            adv = dense_placement(n_w, windows)
            if len(adv) >= big:
                break
            p = success_probability(big, n_w, adv, D, delay, k, 1, 1000, rng)
            if p >= 0.5:
                share = len(adv) / big
                print(f"      {k:>2} {windows:>7} {len(adv):>14} {share:>8.2%} {p:>9.3f} | {nakamoto_success(share, k):>20.2e}")
                break
        else:
            print(f"      {k:>2} не достигнуто при R < 40")
    print("      Безопасность k-подтверждения здесь зависит от абсолютного числа идентичностей адверсария и их позиций, а не от доли.")
    print("      Условие модели: порядок в очереди определяется порядком вступления, и адверсарий может выбирать моменты вступления.")
