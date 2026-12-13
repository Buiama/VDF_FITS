"""Шаг 3: честные раунды R3V на одном ledger - очередь по возрасту, enrolment новичка, справедливость, атаки."""
import dataclasses
import random
import time
from collections import Counter

from helpers.qr_group import QRGroup
from helpers.utils import generate_N
from r3v.block import sign_block
from r3v.identity import MockAttestationService, create_genesis, make_enrollment
from r3v.ledger import AddStatus, Ledger
from r3v.params import PuzzleParams
from r3v.rsa_fdh import generate_keypair
from r3v.state import Protocol, ProtocolParams


def add_arguments(parser) -> None:
    parser.add_argument("--identities", type=int, default=8, help="число участников в genesis")
    parser.add_argument("--n-w", type=int, default=3, help="кандидатов в раунде (окно N_w)")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--enrol-at", type=int, default=10, help="в каком раунде вступает новичок (0 = никто)")
    parser.add_argument("--difficulty", type=int, default=32)
    parser.add_argument("--delta", type=int, default=8)
    parser.add_argument("--n-bits", type=int, default=512)
    parser.add_argument("--key-bits", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=11)


def run(args) -> None:
    rng = random.Random(args.seed)
    print(f"[1/4] Подготовка: N = {args.n_bits} бит, ключи {args.key_bits} бит, {args.identities} участников, N_w = {args.n_w}")
    group = QRGroup(generate_N(args.n_bits))
    keys = [generate_keypair(args.key_bits, rng) for _ in range(args.identities + 2)]  # + новичок + посторонний
    newcomer, stranger = keys[args.identities], keys[args.identities + 1]
    ias = MockAttestationService(generate_keypair(args.key_bits, rng))
    registry = create_genesis(ias, [(f"platform-{i}".encode(), keys[i].public) for i in range(args.identities)])
    protocol = Protocol(ProtocolParams(puzzle=PuzzleParams(group=group, difficulty=args.difficulty, delta=args.delta),
                                       n_w=args.n_w))
    ledger = Ledger(protocol, protocol.genesis_state(registry))
    index = {k.public: i for i, k in enumerate(keys)}
    sk_of = {k.public: k for k in keys}
    label = lambda pk: ("новичок" if pk == newcomer.public else str(index[pk]))

    print(f"[2/4] Раунды 1..{args.rounds} (в каждом: все кандидаты считают puzzle, побеждает меньший t)")
    slots, wins = Counter(), Counter()
    started = time.perf_counter()
    for r in range(1, args.rounds + 1):
        state = ledger.tip_state
        cands = protocol.candidates(state)
        slots.update(cands)
        enrollments = ()
        if r == args.enrol_at:
            enrollments = (make_enrollment(ias, b"platform-new", newcomer.public, keys[0], r,
                                           registry.genesis_hash, state.hash_at(r - 1)),)
        blocks = [protocol.produce_block(sk_of[pk], state, enrollments=enrollments) for pk in cands]
        winner = min(blocks, key=lambda b: b.t)
        result = ledger.add_block(winner)
        assert result.status is AddStatus.ACCEPTED, result
        wins[winner.creator] += 1
        if r <= 6 or r == args.enrol_at:
            note = "  <- в этом блоке заявка новичка" if enrollments else ""
            print(f"      раунд {r:>3}: кандидаты {[label(pk) for pk in cands]}, t = {[b.t for b in blocks]}, "
                  f"блок создал {label(winner.creator)}{note}")
    per_round = (time.perf_counter() - started) / args.rounds * 1e3
    print(f"      высота цепочки: {ledger.height}, форков не было, {per_round:.1f} мс на раунд (включая все puzzle кандидатов)")

    print("[3/4] Справедливость: сколько раз был кандидатом и сколько блоков создал")
    print(f"      {'участник':>9} {'слотов':>7} {'блоков':>7}")
    members = [k.public for k in keys[:args.identities]] + ([newcomer.public] if args.enrol_at else [])
    for pk in members:
        print(f"      {label(pk):>9} {slots[pk]:>7} {wins[pk]:>7}")
    print(f"      разброс слотов у участников (max - min): {max(slots[pk] for pk in members[:args.identities]) - min(slots[pk] for pk in members[:args.identities])}"
          f" (ожидаем <= 1 для участников из genesis)" )
    if args.enrol_at:
        print(f"      новичок вступил в раунде {args.enrol_at}, всего кандидатом был {slots[newcomer.public]} раз(а)")

    print("[4/4] Атаки на валидацию последнего блока (ожидаем везде отказ):")
    last = ledger.main_chain()[-1]
    parent = ledger.state(last.prev_hash)
    creator_sk = sk_of[last.creator]
    non_candidate = next(k for k in keys[:args.identities] if k.public not in protocol.candidates(parent))
    attacks = {
        "изменили payload, подпись и хэш не трогали": dataclasses.replace(last, payload=(b"steal",)),
        "t + 1, блок честно пере-подписан": sign_block(dataclasses.replace(last, t=last.t + 1), creator_sk, group),
        "блок не из очереди (не кандидат раунда)": protocol.produce_block(non_candidate, parent),
        "блок посторонней идентичности": protocol.produce_block(stranger, parent),
    }
    for name, block in attacks.items():
        print(f"      {name:<46} -> {protocol.validate(parent, block) or 'ПРИНЯТ (ошибка!)'}")
    replay = ledger.add_block(last)
    print(f"      {'повторная отправка того же блока':<46} -> {replay.status.value}")
