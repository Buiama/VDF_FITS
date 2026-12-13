import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROTOCOLS = ["Simple", "BasicBlind", "InteractiveBlind", "HybridBlind(Auto)"]
SHORT_NAMES = {
    "Simple": "Simple",
    "BasicBlind": "BasicBlind",
    "InteractiveBlind": "Interactive",
    "HybridBlind(Auto)": "Hybrid",
}
COLOURS = {
    "Simple": "#2b5c8f",
    "BasicBlind": "#d95f02",
    "InteractiveBlind": "#7570b3",
    "HybridBlind(Auto)": "#1b9e77",
}
MARKERS = {
    "Simple": "o",
    "BasicBlind": "s",
    "InteractiveBlind": "^",
    "HybridBlind(Auto)": "D",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualise VDF benchmark results.")
    parser.add_argument("--input", type=Path, default=Path("vdf_benchmarks.json"))
    parser.add_argument("--outdir", type=Path, default=Path("vdf_plots"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.outdir.exists():
        shutil.rmtree(args.outdir)
    args.outdir.mkdir(parents=True, exist_ok=True)

    with open(args.input, "r", encoding="utf-8") as f:
        raw = json.load(f)

    n_bits = int(raw.get("setup", {}).get("N_bits", 2048))
    kb_per_elem = (n_bits / 8.0) / 1024.0

    all_benchmarks = []
    for entry in raw["benchmarks"]:
        delay_t = int(entry["T"])
        by_key = {}
        for r in entry["results"]:
            name = r["name"]
            mode = r["mode"]
            rounds = int(r.get("rounds", 0))
            prove_s = float(r.get("prove_time_s", r.get("prove_time", 0.0)))
            unblind_s = float(r.get("unblind_time_s", r.get("unblind_time", 0.0)))
            total_s = float(r.get("total_time_s", r.get("total_time", 0.0)))
            overhead_s = float(r.get("overhead_time_s", r.get("total_without_solve_time", 0.0)))

            proof_len = int(r.get("proof_len", max(1, int(math.ceil(math.log2(max(2, delay_t)))))))
            if "elements_sent" in r:
                elements_sent = int(r["elements_sent"])
            elif name == "Simple":
                elements_sent = 2 + proof_len
            elif name == "BasicBlind":
                delta = max(1, int(round(math.sqrt(delay_t))))
                elements_sent = max(2, delay_t // delta)
            elif name == "InteractiveBlind":
                elements_sent = 2 + 2 * rounds
            else:
                prefix_rounds = max(0, rounds - 1)
                rem_t = max(1, delay_t >> prefix_rounds)
                delta = max(1, int(round(math.sqrt(rem_t))))
                elements_sent = 2 + 2 * prefix_rounds + max(1, rem_t // delta)

            by_key[(name, mode)] = {
                "rounds": rounds,
                "prove_s": prove_s,
                "unblind_s": unblind_s,
                "total_s": total_s,
                "overhead_s": overhead_s,
                "elements_sent": elements_sent,
            }

        all_benchmarks.append({
            "T": delay_t,
            "exp": int(round(math.log2(delay_t))),
            "by_key": by_key,
        })

    all_benchmarks.sort(key=lambda b: b["T"])
    pow2_benchmarks = [b for b in all_benchmarks if (b["T"] & (b["T"] - 1)) == 0]

    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 260,
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    export_data = {
        "N_bits": n_bits,
        "plot_01_odd_boundaries_stability": {},
        "plot_02_scalability_vs_T": {},
        "plot_03_parallel_speedup": {},
        "plot_04_rounds_traffic_rtt_tradeoff": {},
    }

    triplets = {}
    for b in all_benchmarks:
        k = b["exp"]
        offset = b["T"] - (1 << k)
        if offset in (-1, 0, 1):
            triplets.setdefault(k, {})[offset] = b

    ks = sorted(k for k, grp in triplets.items() if len(grp) == 3)
    offsets = [-1, 0, 1]
    offset_labels = [r"$2^k - 1$", r"$2^k$", r"$2^k + 1$"]
    bar_colours = ["#66c2a5", "#1b9e77", "#006d2c"]

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)
    x = np.arange(len(ks))
    w = 0.26
    panels = [
        (ax1, "Par", "1A. Per-Step Time for HybridBlind (Par) on 2^k ± 1 Triplets"),
        (ax2, "Seq", "1B. Per-Step Time for HybridBlind (Seq) on 2^k ± 1 Triplets"),
    ]
    global_max_us = 0.0
    for ax, mode, panel_title in panels:
        export_data["plot_01_odd_boundaries_stability"][mode] = {}
        for idx, (off, lbl, col) in enumerate(zip(offsets, offset_labels, bar_colours)):
            us_per_step = [
                (triplets[k][off]["by_key"][("HybridBlind(Auto)", mode)]["total_s"] / triplets[k][off]["T"]) * 1e6
                for k in ks
            ]
            export_data["plot_01_odd_boundaries_stability"][mode][f"2^k{off:+d}" if off != 0 else "2^k"] = {
                f"2^{k}": round(val, 6) for k, val in zip(ks, us_per_step)
            }
            global_max_us = max(global_max_us, max(us_per_step))
            bars = ax.bar(
                x + (idx - 1) * w, us_per_step, width=w, color=col,
                edgecolor="white", lw=0.6, label=lbl,
            )
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5, rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([rf"$2^{{{k}}}$" for k in ks])
        ax.set_xlabel("Scale of Delay Parameter T")
        ax.set_title(panel_title)
        ax.legend(title="Interval Boundary", fontsize=9, title_fontsize=9, loc="upper right")

    ax1.set_ylim(0, global_max_us * 1.25)
    ax1.set_ylabel("Normalised Total Time (total_time / T), µs/step")
    fig1.suptitle(
        "Stability of Generalised Interval Splitting (split_T) on Odd Boundaries",
        y=1.03, fontsize=13, fontweight="bold",
    )
    fig1.tight_layout()
    fig1.savefig(args.outdir / "01_odd_boundaries_stability.png", bbox_inches="tight")
    fig1.savefig(args.outdir / "01_odd_boundaries_stability.svg", bbox_inches="tight")

    t_vals = np.array([b["T"] for b in pow2_benchmarks], dtype=float)
    exps = [b["exp"] for b in pow2_benchmarks]

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    for proto in PROTOCOLS:
        c, mk = COLOURS[proto], MARKERS[proto]
        tot_seq = [b["by_key"][(proto, "Seq")]["total_s"] for b in pow2_benchmarks]
        tot_par = [b["by_key"][(proto, "Par")]["total_s"] for b in pow2_benchmarks]
        ovh_seq = [b["by_key"][(proto, "Seq")]["overhead_s"] for b in pow2_benchmarks]
        ovh_par = [b["by_key"][(proto, "Par")]["overhead_s"] for b in pow2_benchmarks]

        export_data["plot_02_scalability_vs_T"][SHORT_NAMES[proto]] = {
            f"2^{e}": {
                "total_seq_s": round(ts, 6),
                "total_par_s": round(tp, 6),
                "overhead_seq_s": round(os_, 6),
                "overhead_par_s": round(op, 6),
            }
            for e, ts, tp, os_, op in zip(exps, tot_seq, tot_par, ovh_seq, ovh_par)
        }

        ax1.plot(t_vals, tot_seq, color=c, marker=mk, lw=2.1, ms=6, label=f"{SHORT_NAMES[proto]} (Seq)")
        ax1.plot(
            t_vals, tot_par, color=c, marker=mk, lw=1.9, ms=6, ls="--",
            mfc="white", mew=1.6, label=f"{SHORT_NAMES[proto]} (Par)"
        )
        ax2.plot(t_vals, ovh_seq, color=c, marker=mk, lw=2.1, ms=6)
        ax2.plot(t_vals, ovh_par, color=c, marker=mk, lw=1.9, ms=6, ls="--", mfc="white", mew=1.6)

    ax2.plot(
        t_vals, 0.0038 * np.sqrt(t_vals), color="#555555", ls=":", lw=1.4, label=r"Reference $O(\sqrt{T})$ (slope 0.5)"
    )
    ax2.plot(t_vals, 0.011 * np.log2(t_vals), color="#888888", ls="-.", lw=1.4, label=r"Reference $O(\log T)$")

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(t_vals)
        ax.set_xticklabels([rf"$2^{{{e}}}$" for e in exps])
        ax.set_xlabel("Delay Parameter T (exact powers of two)")

    ax1.set_ylabel("Total Execution Time, s (log scale)")
    ax1.set_title("2A. Total Time vs T — O(T) Solve Dominance")
    ax1.legend(ncol=2, fontsize=8.5, loc="upper left", frameon=True)

    ax2.set_ylabel("Cryptographic Overhead Time, s (log scale)")
    ax2.set_title("2B. Overhead Time vs T — Asymptotic Scaling")
    ax2.legend(fontsize=8.8, loc="upper left", frameon=True)

    fig2.suptitle(
        "Asymptotic Scalability Across Delay Parameter T",
        y=1.03, fontsize=13, fontweight="bold",
    )
    fig2.tight_layout()
    fig2.savefig(args.outdir / "02_scalability_vs_T.png", bbox_inches="tight")
    fig2.savefig(args.outdir / "02_scalability_vs_T.svg", bbox_inches="tight")

    fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))
    for proto in PROTOCOLS:
        c, mk = COLOURS[proto], MARKERS[proto]
        par_speedup = []
        tot_speedup = []
        for b in pow2_benchmarks:
            r_seq = b["by_key"][(proto, "Seq")]
            r_par = b["by_key"][(proto, "Par")]
            work_seq = r_seq["unblind_s"] + r_seq["prove_s"]
            work_par = max(r_par["unblind_s"] + r_par["prove_s"], 1e-9)
            par_speedup.append(work_seq / work_par)
            tot_speedup.append(r_seq["total_s"] / max(r_par["total_s"], 1e-9))

        export_data["plot_03_parallel_speedup"][SHORT_NAMES[proto]] = {
            f"2^{e}": {
                "unblind_plus_prove_speedup": round(ps, 4),
                "total_time_speedup": round(ts, 4),
            }
            for e, ps, ts in zip(exps, par_speedup, tot_speedup)
        }

        ax1.plot(t_vals, par_speedup, color=c, marker=mk, lw=2.2, ms=6.5, label=SHORT_NAMES[proto])
        ax2.plot(t_vals, tot_speedup, color=c, marker=mk, lw=2.2, ms=6.5, label=SHORT_NAMES[proto])

    for ax in (ax1, ax2):
        ax.axhline(1.0, color="#222222", ls="--", lw=1.2, label="Break-even (1.0×)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(t_vals)
        ax.set_xticklabels([rf"$2^{{{e}}}$" for e in exps])
        ax.set_xlabel("Delay Parameter T")
        ax.set_ylabel(r"Speedup Factor $S = t_{\mathrm{Seq}} / t_{\mathrm{Par}}$")

    ax1.set_title("3A. Speedup of Parallelisable Phases (unblind + prove)")
    ax1.legend(fontsize=9, loc="upper left", frameon=True)

    ax2.set_ylim(0.75, 2.25)
    ax2.set_title("3B. Overall Speedup (total_time) — Amdahl's Law Limit")
    ax2.legend(fontsize=9, loc="upper right", frameon=True)

    fig3.suptitle(
        "Parallel Execution Efficiency (Seq vs Par) and Amdahl's Law",
        y=1.03, fontsize=13, fontweight="bold",
    )
    fig3.tight_layout()
    fig3.savefig(args.outdir / "03_parallel_speedup.png", bbox_inches="tight")
    fig3.savefig(args.outdir / "03_parallel_speedup.svg", bbox_inches="tight")

    fig4, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.4))
    export_data["plot_04_rounds_traffic_rtt_tradeoff"]["traffic_kb_by_T"] = {}
    for proto in PROTOCOLS:
        kb_vals = [b["by_key"][(proto, "Par")]["elements_sent"] * kb_per_elem for b in pow2_benchmarks]
        export_data["plot_04_rounds_traffic_rtt_tradeoff"]["traffic_kb_by_T"][SHORT_NAMES[proto]] = {
            f"2^{e}": round(kb, 3) for e, kb in zip(exps, kb_vals)
        }
        ax1.plot(t_vals, kb_vals, color=COLOURS[proto], marker=MARKERS[proto], lw=2.2, ms=6.5, label=SHORT_NAMES[proto])

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(t_vals)
    ax1.set_xticklabels([rf"$2^{{{e}}}$" for e in exps])
    ax1.set_xlabel("Delay Parameter T")
    ax1.set_ylabel(f"Communication Volume, KB ({n_bits}-bit elements)")
    ax1.set_title("4A. Network Traffic Scaling (KB vs T)")
    ax1.legend(fontsize=8.8, loc="upper left", frameon=True)

    b_max = pow2_benchmarks[-1]
    exp_max = b_max["exp"]
    rtts_ms = [0, 50, 100, 200]
    export_data["plot_04_rounds_traffic_rtt_tradeoff"][f"max_T_2^{exp_max}_par"] = {}
    for proto in PROTOCOLS:
        rec = b_max["by_key"][(proto, "Par")]
        rnds = rec["rounds"]
        kb = rec["elements_sent"] * kb_per_elem
        ovh = rec["overhead_s"]
        export_data["plot_04_rounds_traffic_rtt_tradeoff"][f"max_T_2^{exp_max}_par"][SHORT_NAMES[proto]] = {
            "rounds": rnds,
            "elements_sent": rec["elements_sent"],
            "traffic_kb": round(kb, 3),
            "overhead_par_s": round(ovh, 4),
            "total_par_s": round(rec["total_s"], 4),
            "effective_latency_s_by_rtt_ms": {
                str(rtt): round(rec["total_s"] + rnds * (rtt / 1000.0), 4) for rtt in rtts_ms
            },
        }
        ax2.scatter(
            rnds, kb, color=COLOURS[proto], marker=MARKERS[proto], s=135, zorder=5, edgecolors="#222222", lw=0.8
        )
        offset_xy = (8, -6) if rnds < 20 else (-12, 10)
        ha_align = "left" if rnds < 20 else "right"
        ax2.annotate(
            f"{SHORT_NAMES[proto]}\n({rnds} rds, {kb:.1f} KB, +{ovh:.1f}s)",
            xy=(rnds, kb), xytext=offset_xy, textcoords="offset points",
            ha=ha_align, fontsize=8.3, fontweight="bold", color=COLOURS[proto],
        )

    ax2.set_yscale("log")
    ax2.set_xlim(-2.5, max(b_max["by_key"][(p, "Par")]["rounds"] for p in PROTOCOLS) + 6)
    ax2.set_xlabel("Communication Rounds")
    ax2.set_ylabel("Communication Volume, KB (log scale)")
    ax2.set_title(rf"4B. Rounds vs Traffic Trade-Off at $T = 2^{{{exp_max}}}$")

    x_rtt = np.arange(len(rtts_ms))
    w_rtt = 0.19
    for idx, proto in enumerate(PROTOCOLS):
        rec = b_max["by_key"][(proto, "Par")]
        t_net = [rec["total_s"] + rec["rounds"] * (rtt / 1000.0) for rtt in rtts_ms]
        bars = ax3.bar(
            x_rtt + (idx - 1.5) * w_rtt, t_net, width=w_rtt,
            color=COLOURS[proto], edgecolor="white", lw=0.5, label=SHORT_NAMES[proto],
        )
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 35, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=7.0, rotation=90)

    ymax_rtt = max(
        b_max["by_key"][(p, "Par")]["total_s"] + b_max["by_key"][(p, "Par")]["rounds"] * 0.2
        for p in PROTOCOLS
    )
    ax3.set_ylim(0, ymax_rtt * 1.18)
    ax3.set_xticks(x_rtt)
    ax3.set_xticklabels([f"{r} ms" for r in rtts_ms])
    ax3.set_xlabel("Simulated Network Round-Trip Time (RTT)")
    ax3.set_ylabel(
        r"Effective Latency $T_{\mathrm{net}} = T_{\mathrm{total}} + \mathrm{Rounds} \times \mathrm{RTT}$, s"
    )
    ax3.set_title(rf"4C. Network-Adjusted Total Time ($T = 2^{{{exp_max}}}$, Par)")
    ax3.legend(fontsize=8.3, loc="upper left", frameon=True)

    fig4.suptitle(
        "Communication Trade-Off: Rounds, Bandwidth, and Simulated Network Latency (RTT)",
        y=1.03, fontsize=13, fontweight="bold",
    )
    fig4.tight_layout()
    fig4.savefig(args.outdir / "04_rounds_traffic_rtt_tradeoff.png", bbox_inches="tight")
    fig4.savefig(args.outdir / "04_rounds_traffic_rtt_tradeoff.svg", bbox_inches="tight")

    with open(args.outdir / "plots_data.json", "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2)

    print("Saved to:", args.outdir.resolve())
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
