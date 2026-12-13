import argparse
import gc
import json
import math
import os
import platform
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from gmpy2 import mpz

from blind.basic import BasicBlindVDF
from blind.engine import BlinderEngine
from blind.hybrid import HybridBlindVDF
from blind.interactive import InteractiveBlindVDF
from helpers.executors import ProcessParallelExecutor, SequentialExecutor
from helpers.qr_group import QRGroup
from helpers.utils import generate_N, generate_x
from simple.vdf import SimpleVDF


@dataclass
class CallStats:
    calls: int = 0
    elapsed_s: float = 0.0
    extra_count: int = 0


@contextmanager
def isolated_gc():
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


@contextmanager
def track_method(target: Any, method_name: str, count_fn: Any = None):
    stats = CallStats()
    orig = getattr(target, method_name)

    def wrapper(*args, **kwargs):
        stats.calls += 1
        t0 = time.perf_counter()
        try:
            res = orig(*args, **kwargs)
        finally:
            stats.elapsed_s += time.perf_counter() - t0
        if count_fn is not None:
            stats.extra_count += count_fn(res)
        return res

    setattr(target, method_name, wrapper)
    try:
        yield stats
    finally:
        setattr(target, method_name, orig)


def measure_verify(verifier: Any, x: mpz, y: mpz, T: int, proof: Any, delta: int, iterations: int = 30
                   ) -> tuple[bool, float]:
    with isolated_gc():
        is_valid = True
        t_start = time.perf_counter()
        for _ in range(iterations):
            is_valid = is_valid and verifier.verify(x, y, T, proof, delta)
        avg_time_s = (time.perf_counter() - t_start) / iterations
    return is_valid, avg_time_s


@dataclass(frozen=True, slots=True)
class VDFBenchmarkResult:
    name: str
    mode: str
    rounds: int
    proof_len: int
    elements_sent: int
    blind_time_s: float
    solve_time_s: float
    prove_time_s: float
    unblind_time_s: float
    verify_time_s: float
    is_valid: bool
    y: mpz

    @property
    def total_time_s(self) -> float:
        return (
            self.blind_time_s
            + self.solve_time_s
            + self.prove_time_s
            + self.unblind_time_s
            + self.verify_time_s
        )

    @property
    def overhead_time_s(self) -> float:
        return self.total_time_s - self.solve_time_s


def benchmark_simple(vdf: SimpleVDF, mode: str, x: mpz, T: int, delta: int) -> VDFBenchmarkResult:
    with isolated_gc():
        t_start = time.perf_counter()
        sol = vdf.solve(x, T, delta)
        t_solve = time.perf_counter() - t_start

        t_start = time.perf_counter()
        proof = vdf.prove(x, sol.y, T, sol.checkpoints, delta)
        t_prove = time.perf_counter() - t_start

    is_valid, t_verify = measure_verify(vdf, x, sol.y, T, proof, delta)

    proof_len = len(proof.mu_values)
    elements_sent = 2 + proof_len

    return VDFBenchmarkResult(
        name="Simple",
        mode=mode,
        rounds=0,
        proof_len=proof_len,
        elements_sent=elements_sent,
        blind_time_s=0.0,
        solve_time_s=t_solve,
        prove_time_s=t_prove,
        unblind_time_s=0.0,
        verify_time_s=t_verify,
        is_valid=is_valid,
        y=sol.y,
    )


def benchmark_basic_blind(blind_vdf: BasicBlindVDF, mode: str, x: mpz, T: int, delta: int) -> VDFBenchmarkResult:
    with isolated_gc():
        with ExitStack() as stack:
            blind_stats = stack.enter_context(track_method(blind_vdf, "blind"))
            solve_stats = stack.enter_context(track_method(blind_vdf, "solve"))
            unblind_stats = stack.enter_context(track_method(blind_vdf, "unblind"))
            prove_stats = stack.enter_context(track_method(type(blind_vdf.vdf), "prove"))

            x_tilde, r, s = blind_vdf.blind(x)
            sol = blind_vdf.solve(x_tilde, T, delta)
            unblind_res = blind_vdf.unblind(x, sol, r, s, delta)

    pure_unblind_time = max(0.0, unblind_stats.elapsed_s - prove_stats.elapsed_s)

    is_valid, t_verify = measure_verify(blind_vdf, x, unblind_res.y, T, unblind_res.proof, delta)

    proof_len = len(unblind_res.proof.mu_values)
    elements_sent = len(sol.checkpoints)

    return VDFBenchmarkResult(
        name="BasicBlind",
        mode=mode,
        rounds=solve_stats.calls,
        proof_len=proof_len,
        elements_sent=elements_sent,
        blind_time_s=blind_stats.elapsed_s,
        solve_time_s=solve_stats.elapsed_s,
        prove_time_s=prove_stats.elapsed_s,
        unblind_time_s=pure_unblind_time,
        verify_time_s=t_verify,
        is_valid=is_valid,
        y=unblind_res.y,
    )


def benchmark_interactive_blind(blind_vdf: InteractiveBlindVDF, mode: str, x: mpz, T: int, delta: int
                                ) -> VDFBenchmarkResult:
    with isolated_gc():
        with ExitStack() as stack:
            blind_stats = stack.enter_context(track_method(blind_vdf, "blind"))
            unblind_stats = stack.enter_context(track_method(blind_vdf, "unblind_element"))
            init_stats = stack.enter_context(track_method(blind_vdf, "solve_initial"))
            step_stats = stack.enter_context(track_method(blind_vdf, "solve_step"))

            t_start = time.perf_counter()
            res = blind_vdf.prove_interactive(x=x, T=T, delta=delta)
            t_interactive_total = time.perf_counter() - t_start

    total_solve_time = init_stats.elapsed_s + step_stats.elapsed_s
    rounds_count = init_stats.calls + step_stats.calls
    t_prove_overhead = max(
        0.0, t_interactive_total - total_solve_time - blind_stats.elapsed_s - unblind_stats.elapsed_s
    )

    is_valid, t_verify = measure_verify(blind_vdf, x, res.y, T, res.proof, delta)

    proof_len = len(res.proof.mu_values)
    elements_sent = 3 + 2 * step_stats.calls

    return VDFBenchmarkResult(
        name="InteractiveBlind",
        mode=mode,
        rounds=rounds_count,
        proof_len=proof_len,
        elements_sent=elements_sent,
        blind_time_s=blind_stats.elapsed_s,
        solve_time_s=total_solve_time,
        prove_time_s=t_prove_overhead,
        unblind_time_s=unblind_stats.elapsed_s,
        verify_time_s=t_verify,
        is_valid=is_valid,
        y=res.y,
    )


def benchmark_hybrid_blind(blind_vdf: HybridBlindVDF, mode: str, x: mpz, T: int, delta: int,
                           s_rounds: int | None = None) -> VDFBenchmarkResult:
    with isolated_gc():
        with ExitStack() as stack:
            blind_stats = stack.enter_context(track_method(blind_vdf, "blind"))
            solve_stats = stack.enter_context(
                track_method(blind_vdf, "solve_round", count_fn=lambda cp: max(0, len(cp) - 1))
            )
            unblind_stats = stack.enter_context(track_method(blind_vdf, "unblind_checkpoints_for_step"))

            t_start = time.perf_counter()
            res = blind_vdf.prove_hybrid(x=x, T=T, delta=delta, s_rounds=s_rounds)
            t_hybrid_total = time.perf_counter() - t_start

    t_prove_overhead = max(
        0.0, t_hybrid_total - solve_stats.elapsed_s - blind_stats.elapsed_s - unblind_stats.elapsed_s
    )

    is_valid, t_verify = measure_verify(blind_vdf, x, res.y, T, res.proof, delta)

    proof_len = len(res.proof.mu_values)
    elements_sent = solve_stats.calls + solve_stats.extra_count

    return VDFBenchmarkResult(
        name="HybridBlind",
        mode=mode,
        rounds=solve_stats.calls,
        proof_len=proof_len,
        elements_sent=elements_sent,
        blind_time_s=blind_stats.elapsed_s,
        solve_time_s=solve_stats.elapsed_s,
        prove_time_s=t_prove_overhead,
        unblind_time_s=unblind_stats.elapsed_s,
        verify_time_s=t_verify,
        is_valid=is_valid,
        y=res.y,
    )


def format_t(T: int) -> str:
    k = round(math.log2(T))
    diff = T - (1 << k)
    if diff == 0:
        return f"2^{k}"
    sign = "+" if diff > 0 else "-"
    return f"2^{k} {sign} {abs(diff)}"


def format_t_slug(T: int) -> str:
    k = round(math.log2(T))
    diff = T - (1 << k)
    if diff == 0:
        return f"2pow{k}"
    sign = "+" if diff > 0 else "-"
    return f"2pow{k}{sign}{abs(diff)}"


def create_output_path(output_dir: str | Path, max_t: int) -> Path:
    dir_path = Path(output_dir)
    dir_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"vdf_maxT_{format_t_slug(max_t)}_{timestamp}.json"
    return dir_path / filename


def save_benchmark_report(output_path: Path, data: dict[str, Any]) -> None:
    tmp_path = output_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    tmp_path.replace(output_path)


def benchmark_result_to_dict(res: VDFBenchmarkResult) -> dict[str, Any]:
    return {
        "name": res.name,
        "mode": res.mode,
        "rounds": res.rounds,
        "proof_len": res.proof_len,
        "elements_sent": res.elements_sent,
        "blind_time_s": res.blind_time_s,
        "solve_time_s": res.solve_time_s,
        "prove_time_s": res.prove_time_s,
        "unblind_time_s": res.unblind_time_s,
        "verify_time_s": res.verify_time_s,
        "total_time_s": res.total_time_s,
        "overhead_time_s": res.overhead_time_s,
        "is_valid": res.is_valid,
    }


def print_result_row(T_str: str, res: VDFBenchmarkResult) -> None:
    blind_str = f"{res.blind_time_s:<10.4f}" if res.blind_time_s > 0 else f"{'-':<10}"
    unblind_str = f"{res.unblind_time_s:<11.4f}" if res.unblind_time_s > 0 else f"{'-':<11}"
    prove_str = f"{res.prove_time_s:<10.4f}" if res.prove_time_s > 0 else f"{'-':<10}"

    print(
        f"{T_str:<10} | {res.name:<18} | {res.mode:<4} | {res.rounds:<6} | {res.elements_sent:<7} | "
        f"{blind_str} | {res.solve_time_s:<10.4f} | {prove_str} | {unblind_str} | "
        f"{res.verify_time_s:<10.4f} | {res.total_time_s:<10.4f} | {res.overhead_time_s:<11.4f} | {res.is_valid}"
    )


def run_benchmarks_for_T(x: mpz, g: mpz, T: int, delta: int, domain_separator: bytes,
                         simple_vdf_seq: SimpleVDF, simple_vdf_par: SimpleVDF, blinder_engine: BlinderEngine
                         ) -> tuple[float, list[VDFBenchmarkResult]]:
    t_setup_start = time.perf_counter()
    setup = blinder_engine.create_setup(g, T, delta)
    t_setup = time.perf_counter() - t_setup_start

    basic_seq = BasicBlindVDF(vdf=simple_vdf_seq, setup=setup, domain_separator=domain_separator)
    interactive_seq = InteractiveBlindVDF(vdf=simple_vdf_seq, setup=setup, domain_separator=domain_separator)
    hybrid_seq = HybridBlindVDF(vdf=simple_vdf_seq, setup=setup, domain_separator=domain_separator)

    basic_par = BasicBlindVDF(vdf=simple_vdf_par, setup=setup, domain_separator=domain_separator)
    interactive_par = InteractiveBlindVDF(vdf=simple_vdf_par, setup=setup, domain_separator=domain_separator)
    hybrid_par = HybridBlindVDF(vdf=simple_vdf_par, setup=setup, domain_separator=domain_separator)

    results = [
        benchmark_simple(simple_vdf_seq, "Seq", x, T, delta),
        benchmark_simple(simple_vdf_par, "Par", x, T, delta),
        benchmark_basic_blind(basic_seq, "Seq", x, T, delta),
        benchmark_basic_blind(basic_par, "Par", x, T, delta),
        benchmark_interactive_blind(interactive_seq, "Seq", x, T, delta),
        benchmark_interactive_blind(interactive_par, "Par", x, T, delta),
        benchmark_hybrid_blind(hybrid_seq, "Seq", x, T, delta),
        benchmark_hybrid_blind(hybrid_par, "Par", x, T, delta),
    ]

    expected_y = results[0].y
    assert all(r.y == expected_y for r in results), f"Output mismatch between modes for T={T}!"
    assert all(r.is_valid for r in results), f"Proof verification failed for T={T}!"

    return t_setup, results


def parse_args() -> argparse.Namespace:
    default_t_values = [
        2 ** 17 - 1, 2 ** 17, 2 ** 17 + 1,
        2 ** 18 - 1, 2 ** 18, 2 ** 18 + 1,
        2 ** 20 - 1, 2 ** 20, 2 ** 20 + 1,
        # 2 ** 24 - 1, 2 ** 24, 2 ** 24 + 1,
        # 2 ** 27 - 1, 2 ** 27, 2 ** 27 + 1,
        # 2 ** 29 - 1, 2 ** 29, 2 ** 29 + 1,
        # 2**27,
        # 2**29
    ]

    parser = argparse.ArgumentParser(
        description="Benchmark suite for Pietrzak VDF and Blind VDF protocols."
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=2048,
        help="RSA modulus bit size (default: 2048)",
    )
    parser.add_argument(
        "--challenge-bits",
        type=int,
        default=128,
        help="Fiat-Shamir challenge bit length (default: 128)",
    )
    parser.add_argument(
        "-T",
        "--t-values",
        type=int,
        nargs="+",
        default=default_t_values,
        help="List of delay parameters T (e.g. -T 131072 262144 1048576)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Max worker processes for parallel mode (default: 8)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=12,
        help="Minimum batch size to use multiprocessing (default: 12)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save JSON benchmark reports (default: results)",
    )

    args = parser.parse_args()
    if args.bits < 64:
        parser.error("--bits must be at least 64")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if any(t < 1 for t in args.t_values):
        parser.error("All T values must be >= 1")

    return args


def run_blind_benchmarks(args: argparse.Namespace) -> None:
    n_bits = args.bits
    challenge_bits = args.challenge_bits
    max_workers = args.workers
    threshold = args.threshold
    bench_domain_sep = b"BENCHMARK_VDF"
    t_values = args.t_values

    output_path = create_output_path(output_dir=args.output_dir, max_t=max(t_values))

    print(f"Results will be saved to: {output_path}")
    print(f"Generating {n_bits}-bit RSA modulus N...")

    t0 = time.perf_counter()
    N = generate_N(bits=n_bits)
    group = QRGroup(N)
    x = generate_x(group)
    g = generate_x(group)
    t_group_setup = time.perf_counter() - t0

    print(f"Group setup completed in {t_group_setup:.2f} seconds.\n")

    header = (
        f"{'T':<10} | {'Impl':<18} | {'Mode':<4} | {'Rounds':<6} | {'Elems':<7} | "
        f"{'Blind (s)':<10} | {'Solve (s)':<10} | {'Prove (s)':<10} | {'Unblind (s)':<11} | "
        f"{'Verify (s)':<10} | {'Total (s)':<10} | {'Overhead(s)':<11} | {'Valid'}"
    )

    benchmark_data: dict[str, Any] = {
        "metadata": {
            "N_bits": n_bits,
            "challenge_bits": challenge_bits,
            "max_workers": max_workers,
            "threshold": threshold,
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "group_setup_time_s": t_group_setup,
        },
        "benchmarks": [],
    }

    with ProcessParallelExecutor(N=group.N, max_workers=max_workers, threshold=threshold) as parallel_executor:
        seq_executor = SequentialExecutor()

        simple_vdf_seq = SimpleVDF(
            group=group, challenge_bits=challenge_bits, domain_separator=bench_domain_sep, executor=seq_executor
        )
        simple_vdf_par = SimpleVDF(
            group=group, challenge_bits=challenge_bits, domain_separator=bench_domain_sep, executor=parallel_executor
        )
        blinder_engine_seq = BlinderEngine(vdf=simple_vdf_seq)

        warmup_T = 1 << 12
        run_benchmarks_for_T(
            x=x,
            g=g,
            T=warmup_T,
            delta=max(1, math.isqrt(warmup_T)),
            domain_separator=bench_domain_sep,
            simple_vdf_seq=simple_vdf_seq,
            simple_vdf_par=simple_vdf_par,
            blinder_engine=blinder_engine_seq,
        )

        print(header)
        print("-" * len(header))

        for T in t_values:
            delta = max(1, math.isqrt(T))
            t_setup, results = run_benchmarks_for_T(
                x=x,
                g=g,
                T=T,
                delta=delta,
                domain_separator=bench_domain_sep,
                simple_vdf_seq=simple_vdf_seq,
                simple_vdf_par=simple_vdf_par,
                blinder_engine=blinder_engine_seq,
            )

            t_str = format_t(T)
            print(f"[Setup T={T} ({t_str}, delta={delta}) completed in {t_setup:.4f}s]")

            for i in range(0, len(results), 2):
                print_result_row(str(T), results[i])
                print_result_row("", results[i + 1])

            print("-" * len(header))

            benchmark_data["benchmarks"].append(
                {
                    "T": T,
                    "T_formatted": t_str,
                    "delta": delta,
                    "blind_setup_time_s": t_setup,
                    "y": str(results[0].y),
                    "results": [benchmark_result_to_dict(r) for r in results],
                }
            )
            save_benchmark_report(output_path, benchmark_data)


if __name__ == "__main__":
    run_blind_benchmarks(parse_args())
