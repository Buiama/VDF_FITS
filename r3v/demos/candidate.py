"""Шаг 2: ключи RSA-FDH, кандидат раунда (VRF -> puzzle), реестр идентичностей и атаки на enrolment."""
import random
import time

from helpers.qr_group import QRGroup
from helpers.utils import generate_N
from r3v.encoding import element_to_bytes
from r3v.hashing import hash_to_group
from r3v.identity import MockAttestationService, create_genesis, make_enrollment
from r3v.params import PuzzleParams
from r3v.puzzle import VDFPuzzle
from r3v.rsa_fdh import generate_keypair, sign, verify_signature, vrf_prove, vrf_verify


def add_arguments(parser) -> None:
    parser.add_argument("--key-bits", type=int, default=1024, help="размер RSA-модуля для подписи и VRF")
    parser.add_argument("--n-bits", type=int, default=512, help="размер модуля N для VDF")
    parser.add_argument("--difficulty", type=int, default=64)
    parser.add_argument("--delta", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7, help="зерно генератора ключей (воспроизводимость)")


def _avg_ms(fn, repeats: int = 20) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1e3


def _report(name: str, result, expected) -> None:
    print(f"      {name:<44} -> {str(result):<5} {'OK' if result == expected else 'ОШИБКА!'}")


def run(args) -> None:
    rng = random.Random(args.seed)

    print(f"[1/3] Ключи RSA-FDH ({args.key_bits} бит)")
    start = time.perf_counter()
    sk = generate_keypair(args.key_bits, rng)
    print(f"      генерация пары ключей: {(time.perf_counter() - start) * 1e3:.1f} мс")
    pk = sk.public
    signature = sign(sk, b"msg")
    vrf = vrf_prove(sk, b"alpha")
    print(f"      sign {_avg_ms(lambda: sign(sk, b'msg')):.2f} мс | verify {_avg_ms(lambda: verify_signature(pk, b'msg', signature)):.2f} мс"
          f" | vrf_prove {_avg_ms(lambda: vrf_prove(sk, b'alpha')):.2f} мс | vrf_verify "
          f"{_avg_ms(lambda: vrf_verify(pk, b'alpha', vrf.beta, vrf.proof)):.2f} мс")

    print(f"[2/3] Кандидат раунда r: Algorithm 1, строки 3-12 (N = {args.n_bits} бит, D = {args.difficulty})")
    group = QRGroup(generate_N(args.n_bits))
    puzzle = VDFPuzzle(PuzzleParams(group=group, difficulty=args.difficulty, delta=args.delta))
    s_prev = hash_to_group(group, b"genesis seed")                  # решение предыдущего раунда s_{r-1}
    alpha = element_to_bytes(group, s_prev)
    out = vrf_prove(sk, alpha)                                      # (x_r, pi_x) <- VRF_sk(s_{r-1})
    solution = puzzle.solve(out.beta)                               # t_r, s_r, pi_s
    print(f"      x_r: {out.beta.hex()[:16]}..., |pi_x| = {len(out.proof)} байт, t_r = {solution.t}, "
          f"|pi_s| = {len(solution.proof.mu_values)} элементов")
    other_sk = generate_keypair(args.key_bits, rng)
    other_out = vrf_prove(other_sk, alpha)
    _report("VRF проверен (честный случай)", vrf_verify(pk, alpha, out.beta, out.proof), True)
    _report("puzzle проверен (честный случай)", puzzle.verify(out.beta, solution.t, solution.s, solution.proof), True)
    _report("VRF-выход под чужим ключом", vrf_verify(other_sk.public, alpha, out.beta, out.proof), False)
    _report("решение подставлено к чужому VRF-выходу", puzzle.verify(other_out.beta, solution.t, solution.s, solution.proof), False)
    _report("VRF с неверным s_{r-1}", vrf_verify(pk, element_to_bytes(group, hash_to_group(group, b"fake")), out.beta, out.proof), False)

    print("[3/3] Идентичности: genesis из 4 платформ и enrolment нового участника")
    ias = MockAttestationService(generate_keypair(args.key_bits, rng))
    keys = [generate_keypair(args.key_bits, rng) for _ in range(6)]
    registry = create_genesis(ias, [(f"platform-{i}".encode(), keys[i].public) for i in range(4)])
    print(f"      реестр после genesis: {len(registry)} идентичностей, hGB = {registry.genesis_hash.hex()[:16]}...")
    latest = b"\x00" * 32
    good = make_enrollment(ias, b"platform-4", keys[4].public, keys[0], 5, registry.genesis_hash, latest)
    registry.enroll(good, included_round=5)
    print(f"      новый участник принят (платформа 4), реестр: {len(registry)}")
    attacks = {
        "Sybil: та же платформа, другой ключ": make_enrollment(ias, b"platform-4", keys[5].public, keys[0], 6, registry.genesis_hash, latest),
        "повтор того же сообщения (replay)": good,
        "спонсор не из реестра": make_enrollment(ias, b"platform-5", keys[5].public, keys[5], 6, registry.genesis_hash, latest),
    }
    for name, enrollment in attacks.items():
        reason = registry.check_enrollment(enrollment)
        print(f"      {name:<44} -> {'отклонено: ' + reason if reason else 'ПРИНЯТО (ошибка!)'}")
