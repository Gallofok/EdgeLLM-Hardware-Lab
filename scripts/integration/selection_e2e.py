#!/usr/bin/env python3
"""Head-to-head capture of three accepted candidates and the original; rule predates it.

See docs/q5_selection.md. Each candidate's binaries must be the ones its own accepted
capture timed. Fixture mode exercises the runner and report without a model or a Pi.
"""

import argparse
import csv
import json
import math
import os
import statistics as stats
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.integration.perf_run import (
    HARNESS,
    cool_down,
    graph_gate,
    hashes,
    model_gate,
    parse_bench,
    proof_valid,
)
from scripts.integration.run import native_rows, verify_linked_engine
from scripts.integration.validate import ADAPTIVE, DISPATCH, check, validate_graph, validate_model
from scripts.kernels.benchmark import operating_conditions
from scripts.pi.benchmark import bench_command
from scripts.pi.benchmark_parser import parse_native
from scripts.pi.common import ROOT, sha256, utc_now, write_json
from scripts.pi.model import load_versions
from scripts.pi.monitor import read_metrics, run_monitored
from scripts.quantized.neon_run import environment
from scripts.quantized.run import fixture_process

# variant -> (dispatch policy, default build, accepted capture whose binaries it must reuse)
CANDIDATES = {
    "plain": (None, "build/ggml-two-row-plain", "results/integration/two-row-plain-e2e-20261112"),
    "adaptive": (ADAPTIVE, "build/ggml-adaptive", "results/integration/adaptive-e2e-20261112"),
    "dispatch": (
        DISPATCH,
        "build/ggml-dispatch",
        "results/integration/dispatch-e2e-135m-cooled-20261112",
    ),
}
VARIANTS = ("original", *CANDIDATES)
LETTERS = dict(O="original", P="plain", A="adaptive", D="dispatch")
# Williams square: each variant runs first once and follows every other variant once.
ORDERS = ("OPDA", "PAOD", "ADPO", "DOAP")
RULE = dict(
    keep="dispatch",
    against=["plain", "adaptive"],
    mean_paired_ratio_at_least=0.99,
    groups=6,
    pairs_per_group=4,
    fallback="higher geometric mean over groups of the mean paired ratio against original",
    clean_throttle_raw=["0x0"],
)
PROTOCOL = dict(
    sessions=4,
    repetitions=3,
    prompt=128,
    gen=16,
    depth=0,
    threads=[1, 2, 4],
    warmup=True,
    audit_formal=False,
    orders=list(ORDERS),
    cool_to_c=55.0,
)
# Fixture slowdown factors on duration; smaller is faster. Synthetic, not evidence.
FIXTURE_FACTORS = dict(original=1.0, plain=0.88, adaptive=0.87, dispatch=0.87)


def plan():
    return [
        dict(
            id=f"s{s}-t{t}",
            session=s,
            threads=t,
            order=[LETTERS[c] for c in order],
        )
        for s, order in enumerate(ORDERS)
        for t in ((1, 2, 4) if s % 2 == 0 else (4, 2, 1))
    ]


def binary(variant, builds):
    if variant == "original":
        return ROOT / "build/llama/bin/llama-bench"
    return builds[variant] / "edgellm-llama-bench"


def accepted_hashes(variant):
    manifest = json.loads((ROOT / CANDIDATES[variant][2] / "manifest.json").read_text())
    check(manifest["status"] == "completed", "Accepted capture is incomplete")
    return manifest["artifact_hashes"], manifest["versions"]


def execute(output, builds=None, fixture=False, factors=None):
    output = Path(output).resolve()
    builds = {
        v: Path(b).resolve()
        for v, b in (builds or {v: ROOT / c[1] for v, c in CANDIDATES.items()}).items()
    }
    check(set(builds) == set(CANDIDATES), "A build is needed for every candidate")
    factors = dict(FIXTURE_FACTORS, **(factors or {}))
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    private = ROOT / ".state" / ("selection-private-" + output.name)
    if not fixture:
        private.mkdir(parents=True, exist_ok=False)
    pin = load_versions()
    m = dict(
        experiment="q5_selection",
        schema=1,
        data_kind="fixture" if fixture else "real",
        status="running",
        started_at=utc_now(),
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        versions=pin,
        protocol=PROTOCOL,
        rule=RULE,
        sessions=[],
        gates=[],
    )
    env = dict(os.environ)
    for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "EDGELLM_Q5_ROW4", "EDGELLM_Q5_AUDIT"):
        env.pop(k, None)

    def collect(identifier, variant, threads, reps=3, prompt=128, gen=16, audit=False):
        raw = output / "raw" / (identifier + ".json")
        command = bench_command(
            dict(threads=threads, prompt=prompt, gen=gen, depth=0, repetitions=reps), pin
        )
        command[0] = str(binary(variant, builds))
        if audit:
            command.append("--no-warmup")
        record = dict(
            id=identifier,
            variant=variant,
            threads=threads,
            raw=raw.relative_to(output).as_posix(),
            command=["<" + variant + "-build>/llama-bench", *command[1:]],
            audit=audit,
        )
        if fixture:
            data = []
            for phase in ("prefill", "decode"):
                item = json.loads((ROOT / f"tests/fixtures/{phase}-t{threads}.json").read_text())[0]
                item["samples_ns"] = [round(v * factors[variant]) for v in item["samples_ns"]]
                tokens = 128 if phase == "prefill" else 16
                item["samples_ts"] = [tokens * 1e9 / v for v in item["samples_ns"]]
                item["avg_ts"] = stats.mean(item["samples_ts"])
                item["stddev_ts"] = stats.stdev(item["samples_ts"])
                data.append(item)
            write_json(raw, data)
            process = fixture_process(raw, identifier)
        else:
            # Every variant waits under the same rule, so none inherits another's heat.
            record["cool_down"] = cool_down(PROTOCOL["cool_to_c"])
            child_env = dict(
                env,
                EDGELLM_Q5_ROW4="0" if variant == "original" else "1",
                EDGELLM_Q5_AUDIT="1" if audit else "0",
            )
            stderr = private / (identifier + ".stderr.txt")
            process, _ = run_monitored(
                command, raw, stderr, identifier, timeout_s=600, env=child_env
            )
            record["private_stderr_sha256"] = sha256(stderr)
        record["process"] = process
        if process["returncode"] or process["timed_out"] or process["interrupted"]:
            raise ValueError(identifier + " failed; evidence retained")
        if not audit:
            parse_bench(raw, pin, threads, reps, prompt, gen, fixture)
            return record
        rows = parse_native(
            raw,
            dict(
                n_threads=threads,
                n_gpu_layers=0,
                n_depth=0,
                repetitions=reps,
                llama_commit=pin["llama_commit"],
                model_filename=pin["model_filename"],
            ),
        )
        check(
            len(rows) == 1
            and rows[0]["prompt_tokens"] == prompt
            and rows[0]["generated_tokens"] == gen,
            "Proof workload mismatch",
        )
        lines = (private / (identifier + ".stderr.txt")).read_text().splitlines()
        proof = [
            json.loads(s.removeprefix("EDGELLM_AUDIT "))
            for s in lines
            if s.startswith("EDGELLM_AUDIT ")
        ]
        check(len(proof) == 1 and proof[0]["audit"] is True, "Execution proof missing")
        phase = "prefill" if prompt else "decode"
        policy = CANDIDATES[variant][0]
        check(proof_valid(proof[0], "compatible", phase, threads, policy), "Proof differs")
        write_json(raw.with_suffix(".audit.json"), proof[0])
        return record

    def artifact_hashes():
        return {v: hashes(builds[v], CANDIDATES[v][0]) for v in CANDIDATES}

    try:
        if not fixture:
            check(
                Path.cwd().resolve() == ROOT
                and not subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=ROOT, text=True
                ).strip(),
                "Run from a clean project root",
            )
            m["artifact_hashes"] = artifact_hashes()
            for v in CANDIDATES:
                accepted, versions = accepted_hashes(v)
                check(versions == pin, v + ": accepted capture used another model")
                check(m["artifact_hashes"][v] == accepted, v + ": binaries differ from accepted")
            m["environment_before"] = environment(pin)
            m["conditions_before"] = operating_conditions()
            for v in CANDIDATES:
                linked = subprocess.check_output(
                    ["ldd", str(binary(v, builds))], text=True, env=env
                )
                verify_linked_engine(linked, builds[v], model=True)
                (private / (v + "-ldd.txt")).write_text(linked)
            m["numerical_gates"], m["graph_gates"] = {}, {}
            for v, (policy, _, _) in CANDIDATES.items():
                harness = policy if policy in HARNESS else None
                if harness:
                    raw = output / f"raw/graph-{v}.jsonl"
                    process, _ = run_monitored(
                        [str(builds[v] / graph_gate(policy))],
                        raw,
                        private / f"graph-{v}.stderr.txt",
                        "graph-" + v,
                        timeout_s=300,
                        env=env,
                    )
                    check(not process["returncode"], v + ": graph gate failed")
                    m["graph_gates"][v] = validate_graph(native_rows(raw), policy=harness)
                raw = output / f"raw/numerical-{v}.jsonl"
                process, _ = run_monitored(
                    [str(builds[v] / model_gate(policy)), "models/" + pin["model_filename"]],
                    raw,
                    private / f"numerical-{v}.stderr.txt",
                    "numerical-" + v,
                    timeout_s=300,
                    env=env,
                )
                check(not process["returncode"], v + ": numerical gate failed")
                m["numerical_gates"][v] = validate_model(native_rows(raw), policy=harness)
            for v in VARIANTS:
                m["gates"].append(collect("smoke-" + v, v, 1, 1, 32, 8))
            for v in CANDIDATES:
                for t in PROTOCOL["threads"]:
                    for phase, prompt, gen in (("prefill", 128, 0), ("decode", 0, 16)):
                        m["gates"].append(
                            collect(f"proof-{v}-{phase}-t{t}", v, t, 1, prompt, gen, True)
                        )
            print("Numerical, smoke and dispatch gates passed for every candidate", flush=True)
        for session in plan():
            record = dict(session, runs=[])
            m["sessions"].append(record)
            for v in session["order"]:
                record["runs"].append(collect(session["id"] + "-" + v, v, session["threads"]))
                write_json(output / "manifest.json", m)
                print(m["data_kind"] + " " + session["id"] + " " + v + " complete", flush=True)
        if not fixture:
            check(artifact_hashes() == m["artifact_hashes"], "Artifacts changed during capture")
            m["environment_after"] = environment(pin)
            m["conditions_after"] = operating_conditions()
        m["status"] = "completed"
    except BaseException as e:
        m.update(status="failed", error_type=type(e).__name__)
        raise
    finally:
        m["finished_at"] = utc_now()
        m["files"] = {
            p.relative_to(output).as_posix(): sha256(p) for p in sorted((output / "raw").iterdir())
        }
        write_json(output / "manifest.json", m)
    return m


def summarize(source):
    source = Path(source).resolve()
    m = json.loads((source / "manifest.json").read_text())
    check(m.get("experiment") == "q5_selection" and m["status"] == "completed", "Incomplete")
    check(m["protocol"] == PROTOCOL and m["rule"] == RULE, "Protocol or rule differs")
    check(m["data_kind"] in ("real", "fixture"), "Unknown provenance")
    fixture = m["data_kind"] == "fixture"
    for name, digest in m["files"].items():
        p = (source / name).resolve()
        check(p.is_relative_to(source / "raw") and sha256(p) == digest, "Raw evidence mismatch")
    check(
        set(m["files"])
        == {p.relative_to(source).as_posix() for p in (source / "raw").iterdir() if p.is_file()},
        "Unhashed raw file",
    )
    if not fixture:
        expected = {"smoke-" + v for v in VARIANTS} | {
            f"proof-{v}-{phase}-t{t}"
            for v in CANDIDATES
            for phase in ("prefill", "decode")
            for t in PROTOCOL["threads"]
        }
        check({g["id"] for g in m["gates"]} == expected, "Gate matrix differs")
        for v, (policy, _, _) in CANDIDATES.items():
            harness = policy if policy in HARNESS else None
            check(
                validate_model(native_rows(source / f"raw/numerical-{v}.jsonl"), policy=harness)
                == m["numerical_gates"][v],
                v + ": numerical gate changed",
            )
            if harness:
                check(
                    validate_graph(native_rows(source / f"raw/graph-{v}.jsonl"), policy=harness)
                    == m["graph_gates"][v],
                    v + ": graph gate changed",
                )
            for t in PROTOCOL["threads"]:
                for phase in ("prefill", "decode"):
                    a = json.loads((source / f"raw/proof-{v}-{phase}-t{t}.audit.json").read_text())
                    check(
                        a["audit"] is True and proof_valid(a, "compatible", phase, t, policy),
                        v + ": execution proof missing",
                    )
    expected_plan = plan()
    check(len(m["sessions"]) == len(expected_plan), "Incomplete matrix")
    rates = {}
    exports, telemetry, processes = [], [], []
    for session, expected in zip(m["sessions"], expected_plan):
        check(all(session[k] == expected[k] for k in expected), "Changed order or case")
        check([r["variant"] for r in session["runs"]] == session["order"], "Misordered runs")
        for r in session["runs"]:
            check(not r["audit"], "Audited run cannot enter statistics")
            check(r["id"] == session["id"] + "-" + r["variant"], "Run identity differs")
            path = source / r["raw"]
            check(r["raw"] in m["files"], "Unhashed measurement")
            process = json.loads(path.with_suffix(".process.json").read_text())
            check(
                process == r["process"]
                and process["returncode"] == 0
                and not process["timed_out"]
                and not process["interrupted"],
                "Failed or altered process",
            )
            processes.append(process)
            telemetry += read_metrics(path.with_suffix(".metrics.csv"))
            for row in parse_bench(path, m["versions"], session["threads"], 3, fixture=fixture):
                rates[(session["session"], row["phase"], session["threads"], r["variant"])] = row[
                    "mean_ts"
                ]
                for i, (rate, ns) in enumerate(zip(row["samples_ts"], row["samples_ns"])):
                    exports.append(
                        dict(
                            data_kind=m["data_kind"],
                            session=session["session"],
                            variant=r["variant"],
                            threads=session["threads"],
                            phase=row["phase"],
                            repetition=i,
                            tokens_per_second=rate,
                            duration_ns=ns,
                            raw=r["raw"],
                            raw_row_index=row["raw_row_index"],
                            raw_sha256=m["files"][r["raw"]],
                        )
                    )
    comparisons = [("dispatch", "plain"), ("dispatch", "adaptive")] + [
        (v, "original") for v in CANDIDATES
    ]
    groups = []
    for phase in ("prefill", "decode"):
        for t in PROTOCOL["threads"]:
            g = dict(
                phase=phase,
                threads=t,
                mean_ts={
                    v: stats.mean(rates[(s, phase, t, v)] for s in range(4)) for v in VARIANTS
                },
                ratios={},
            )
            for a, b in comparisons:
                values = [rates[(s, phase, t, a)] / rates[(s, phase, t, b)] for s in range(4)]
                g["ratios"][a + "/" + b] = dict(
                    pairs=values,
                    mean=stats.mean(values),
                    sd=stats.stdev(values),
                    pairs_above_one=sum(x > 1 for x in values),
                )
            groups.append(g)
    samples = [s for s in telemetry if s["data_kind"] == m["data_kind"]]
    check(len(samples) == len(telemetry) and bool(samples), "Missing monitoring provenance")
    temperatures = [s["temperature_c"] for s in samples if s["temperature_c"] is not None]
    summary = dict(
        data_kind=m["data_kind"],
        source_commit=m["source_commit"],
        groups=groups,
        formal_processes=len(processes),
        formal_native_repetitions=len(exports),
        sensor_samples=len(samples),
        max_temperature_c=max(temperatures, default=None),
        throttled_raw=sorted(
            {s["throttled_raw"] for s in samples if s["throttled_raw"] is not None}
        ),
        current_throttle_flags=sorted(
            {
                k
                for s in samples
                for k, v in (s["throttled_states"] or {}).items()
                if v and k.endswith("_now")
            }
        ),
        missing_throttle_samples=sum(s["throttled_states"] is None for s in samples),
        peak_child_rss_mb=max(p["peak_rss_mb"] for p in processes),
    )
    return summary, exports, telemetry


def verdict(summary):
    """Apply the rule in docs/q5_selection.md to a summary."""
    groups = summary["groups"]
    check(
        sorted((g["phase"], g["threads"]) for g in groups)
        == sorted((p, t) for p in ("prefill", "decode") for t in (1, 2, 4))
        and all(
            len(r["pairs"]) == RULE["pairs_per_group"] for g in groups for r in g["ratios"].values()
        ),
        "Incomplete matrix; the rule cannot be applied",
    )
    clean = (
        summary["throttled_raw"] == RULE["clean_throttle_raw"]
        and not summary["current_throttle_flags"]
        and not summary["missing_throttle_samples"]
    )
    floor = RULE["mean_paired_ratio_at_least"]
    shortfalls = [
        dict(
            against=other,
            phase=g["phase"],
            threads=g["threads"],
            mean=g["ratios"]["dispatch/" + other]["mean"],
        )
        for g in groups
        for other in RULE["against"]
        if g["ratios"]["dispatch/" + other]["mean"] < floor
    ]
    geometric = {
        v: math.exp(stats.mean(math.log(g["ratios"][v + "/original"]["mean"]) for g in groups))
        for v in CANDIDATES
    }
    if not clean:
        outcome, chosen = "no_decision_unclean_conditions", None
    elif not shortfalls:
        outcome, chosen = "keep_dispatch", "dispatch"
    else:
        chosen = max(RULE["against"], key=lambda v: geometric[v])
        outcome = "keep_" + chosen
    return dict(
        rule=RULE,
        outcome=outcome,
        chosen=chosen,
        clean_conditions=clean,
        dispatch_shortfalls=shortfalls,
        geometric_mean_against_original=geometric,
    )


def generate(source, destination):
    summary, exports, telemetry = summarize(source)
    result = dict(summary, decision=verdict(summary))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "selection.json", result)
    with (destination / "selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(exports[0]))
        writer.writeheader()
        writer.writerows(exports)
    label = (
        "**Fixture synthetic data — not a measurement.**\n\n"
        if summary["data_kind"] == ("fixture")
        else ""
    )
    lines = [
        "# Head-to-head selection capture",
        "",
        label + f"Source commit `{summary['source_commit']}`. Rule: "
        "[docs/q5_selection.md](../../docs/q5_selection.md).",
        "",
        "| Phase | Threads | D/P mean | D/A mean | P/O mean | A/O mean | D/O mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in summary["groups"]:
        r = g["ratios"]
        lines.append(
            f"| {g['phase']} | {g['threads']} | "
            + " | ".join(
                f"{r[k]['mean']:.4f} ({r[k]['pairs_above_one']}/4)"
                for k in (
                    "dispatch/plain",
                    "dispatch/adaptive",
                    "plain/original",
                    "adaptive/original",
                    "dispatch/original",
                )
            )
            + " |"
        )
    d = result["decision"]
    lines += [
        "",
        f"Outcome: **{d['outcome']}**. Clean conditions: {d['clean_conditions']}. "
        f"Peak temperature: {summary['max_temperature_c']} C. Throttle values: "
        f"{summary['throttled_raw'] or 'none recorded'}; missing samples: "
        f"{summary['missing_throttle_samples']}.",
        "",
        f"{summary['formal_processes']} formal processes, "
        f"{summary['formal_native_repetitions']} native repetitions. Ratios are the mean of "
        "four per-session paired ratios; counts in brackets are pairs above one.",
        "",
    ]
    (destination / "selection.md").write_text("\n".join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("collect")
    for v in CANDIDATES:
        run.add_argument("--" + v, type=Path, default=ROOT / CANDIDATES[v][1])
    run.add_argument("--fixture", action="store_true")
    run.add_argument("--output", type=Path, required=True)
    show = sub.add_parser("report")
    show.add_argument("--input", type=Path, required=True)
    show.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        execute(args.output, {v: getattr(args, v) for v in CANDIDATES}, args.fixture)
    else:
        result = generate(args.input, args.reports)
        print(result["decision"]["outcome"])


if __name__ == "__main__":
    main()
