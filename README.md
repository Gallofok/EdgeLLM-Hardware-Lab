# EdgeLLM Hardware Lab

Hardware-aware LLM inference engineering: reproducible measurements first, kernel
optimization later. **Phase 1 targets Raspberry Pi 3 ARM CPU only.** Phase 2 adds
independent Scalar/NEON kernels and physical microbenchmarks. The default LLM
path uses unmodified GGML; an opt-in integration has now been evaluated. Intel, CUDA and Metal platforms are roadmap items only.

## Status

Implemented: environment diagnostics, pinned llama.cpp CPU build, verified GGUF
download, smoke test, 1/2/4-thread matrix, context-depth suite, resource monitoring,
raw-result validation, JSON/CSV export and Markdown/PNG reports. CI validates
software using **Fixture synthetic data**, never Raspberry Pi performance.

A real **Raspberry Pi 3 Model B Rev 1.2** running Debian 13 ARM64 completed
native compilation, verified model loading, smoke testing and the full 1/2/4-thread
baseline on 2026-10-31. The [real baseline report](reports/pi3_baseline.md) and
[checksummed raw evidence](results/pi3/baseline-20261031) are included. They are
physical-device measurements; CI continues to use isolated Fixture directories.
The [context study](reports/pi3-context-20261031/pi3_baseline.md) and
[its evidence](results/pi3/context-20261031) cover depths 0/128/512. Frequency
capping was observed near 80 Celsius in the final four-thread decode case; that
comparison is explicitly qualified. See [analysis](docs/pi3_baseline_analysis.md)
and [validation notes](docs/validation.md) for interpretation and limitations.

**Phase 2 has started with a scalar FP32 GEMV reference**, independent numerical
tests and a monitored native microbenchmark. See [build instructions and protocol](docs/scalar_gemv.md).
The [physical scalar baseline](docs/scalar_gemv_baseline.md) includes all 15 batch
samples and the inspected ARM64 disassembly.
An [ARM64 NEON implementation and paired protocol](docs/neon_gemv.md) now compare
both kernels on identical inputs with alternating execution order. INT4 remains
upcoming; the microbenchmark does not establish an LLM speedup.

The [physical paired report and chart](reports/pi3-neon-20261031/neon_gemv.md)
record 54 pairs across nine native Pi processes. Mean paired Scalar/NEON latency
ratios were 4.3225 (512x512), 4.1801 (2048x512) and 4.2218 (2048x2048).
All outputs passed the independent oracle; no current power/frequency flags were
sampled. Prior historical flags are retained and documented.

Agent work must not install or benchmark on a private Pi without device-operation
authorization. Setup does not reimage the system, expose SSH, change clocks,
voltages, boot configuration or install a public runner.

[Actual quantized inference profiling](docs/inference_profiling.md) is complete on
the physical Pi: nine processes and 15,166 user-cycle samples, with separate
Prefill/Decode and 1/4-thread controls. The dominant resolved function is
`ggml_vec_dot_q5_0_q8_0` (64.5–66.7% of prefill sampled periods; 39.7–51.4% of
decode). The file named Q4_K_M actually stores 51.8% of tensor bytes as Q5_0.
These are whole-process sampling shares, including load/warmup/teardown.
See the [real report](reports/pi3-profile-20261031/inference_profile.md),
[checksummed evidence](results/profiling/pi3-20261031) and
[source analysis / next target](docs/inference_profile_analysis.md).
The next candidate is Q5_0×Q8_0 against upstream's existing ARM vectorized path;
no end-to-end improvement is claimed.
The [Q5_0×Q8_0 correctness and upstream baseline](docs/q5_reference.md)
now adds an independent packed decoder/oracle and shape-matched paired row-dot tests.
Its deliberately scalar reference is a correctness baseline, not an optimized
candidate; the original ARM GGML library is the comparator.
The [real Pi report](reports/pi3-q5-20261031/q5_baseline.md) records 108 pairs
across 18 processes, with all outputs checked against the independent oracle.
The [baseline analysis](docs/q5_baseline_analysis.md) describes operating
conditions and the next candidate's acceptance gate.
An [ARM NEON Q5 candidate and row1 ablation](docs/q5_neon.md) now implement
four-row activation reuse in the original packed format. They are measured
against the original ARM GGML function; integration remains a separate gate.
The [physical candidate report](reports/pi3-q5-neon-20261031/q5_neon.md) records
108 balanced triplets. Mean upstream/row4 latency ratios were 1.265–1.402 across
six shapes; the slower row1 ablation is retained. These are standalone packed
kernel results, with [limits and next integration gate](docs/q5_neon_analysis.md),
not an end-to-end LLM improvement.

## Raspberry Pi quick start

Run these commands **on the Raspberry Pi terminal** (Raspberry Pi OS Lite 64-bit
recommended). Inspect the diagnostic output before installing dependencies.

```bash
# Fresh Lite images may not include Git.
sudo apt-get update
sudo apt-get install -y --no-install-recommends git
git clone https://github.com/Gallofok/EdgeLLM-Hardware-Lab.git
cd EdgeLLM-Hardware-Lab
bash scripts/pi/diagnose.sh
bash scripts/pi/setup.sh
bash scripts/pi/benchmark.sh --suite baseline
```

The installer may request `sudo` for APT. Builds default to **one job**; do not
increase concurrency on a 512 MiB/1 GiB device without checking available memory.
The model is SmolLM2-135M-Instruct Q4_K_M, **105,454,432 bytes**. Its full download
revision and SHA256, and the full llama.cpp commit, are pinned in
[config/versions.json](config/versions.json). SHA256 is verified before inference.
No paid API, GPU, Docker or chat service is involved.

Outputs:

```text
results/pi3/manifest.json          commands, provenance and per-case status
results/pi3/raw/                   native JSON, stderr, help, process stats, telemetry
results/pi3/benchmark.json         validated summaries and repetition samples
results/pi3/benchmark.csv          one row per timed repetition; pp/tg stay separate
results/pi3/system_metrics.csv     timestamped 1-second sensor observations
reports/pi3_baseline.md            environment, tables, limitations and evidence paths
reports/pi3_baseline.png           phase-specific throughput and sample SD chart
```

Keep the entire results directory: CSV rows identify the raw file, array row,
repetition and SHA256. A run directory is reserved exclusively and cannot be
silently overwritten. Reports can be regenerated without rerunning inference:

```bash
python3 scripts/report.py --input results/pi3 --reports reports
# A second independent experiment: depths 0, 128, 512; threads 1, 2, 4.
bash scripts/pi/benchmark.sh --suite context \
  --output results/pi3/context-01 --reports reports/context-01
# Repeat the baseline with a fresh results path.
bash scripts/pi/benchmark.sh --suite baseline \
  --output results/pi3/baseline-02 --reports reports/baseline-02
```

`--n-depth` prefills KV cache before the timed region. Baseline decode starts at
depth 0; it is **not** decode following the separate 128-token prefill test.
A pp32/tg8 smoke test gates every suite. Formal tests use native `-r 3` and keep
all three timed samples. See [experiment protocol](docs/experiment_protocol.md).

## Validate the software without a Pi

Requires Python 3.10+ for the pinned development plotting dependencies, plus
ShellCheck and CMake for the optional checks. Runtime sensor/scheduler code uses
only the Python standard library (Python 3.9+); reports additionally need
Matplotlib. On Raspberry Pi, setup installs the OS-packaged Matplotlib.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
shellcheck scripts/pi/*.sh
bash scripts/pi/benchmark.sh --fixture --output results/pi3/fixture-01 \
  --reports reports/fixture-01
python scripts/report.py --input results/pi3/fixture-01 --reports reports/fixture-01
cmake -S . -B build/api
cmake --build build/api --parallel 2
ctest --test-dir build/api --output-on-failure
```

Fixture replay runs the scheduler, strict native parser, statistics, exporters and
plot generator with clearly labeled synthetic inputs. It does not load an LLM or
validate ARM inference. Separate tests launch small local child processes to
check exit codes, timeouts and per-child peak RSS; these are software tests too.
Fixture outputs include data-kind fields and prominent report/chart labels.

## Reliability and publication

Missing temperature/frequency/throttle sensors produce `null` with reasons, never
invented zeros. `vcgencmd` historical flags may predate a run. A failed or timed-out
case stays in the report; SIGKILL is not automatically labeled OOM. A shared
cgroup OOM counter is only supporting evidence. Review local kernel logs to
confirm OOM attribution. See [troubleshooting](docs/pi3_setup.md).

Weights, build outputs, setup logs and generated runs are ignored by Git by default.
The explicitly curated, privacy-reviewed 2026-10-31 evidence and reports are versioned.
The reviewed Phase 2 scalar dataset is also versioned; other runs and reports
remain ignored. Diagnostics deliberately omit hostnames, IP addresses, CPU
serial numbers and complete `/proc/cpuinfo`. Raw stderr/build files can still
include local paths: review and redact identifiers before publishing artifacts.
Do not commit SSH keys, Wi-Fi settings, tokens or private host configuration.

- [Raspberry Pi setup and recovery](docs/pi3_setup.md)
- [Experiment protocol and metric semantics](docs/experiment_protocol.md)
- [Architecture and extension points](docs/architecture.md)
- [Roadmap and acceptance checklist](docs/roadmap.md)

Upstream sources: [llama.cpp benchmark at the pinned commit](https://github.com/ggml-org/llama.cpp/tree/a7a98e0fffed794396b3fbad4dcdbbc184963645/tools/llama-bench),
[model repository at the pinned revision](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c).

An experimental, default-off [GGML integration feasibility workflow](docs/ggml_integration.md)
checks real graph layouts, thread partitions, fallback behavior and model logits
before any end-to-end timing experiment. It uses a separate pinned engine build.

The [physical GGML numerical report](reports/pi3-ggml-20261031/ggml_correctness.md)
records 90 graph executions and 36 model-logit comparisons with zero difference
for the compatibility profile. The direct FMA prototype fails the original model
tolerance and remains in the evidence. See the [analysis](docs/ggml_integration_analysis.md);
previous FMA microbenchmark ratios do not apply to the compatibility profile.

The [physical end-to-end evaluation](docs/e2e_performance_analysis.md) is complete:
24 formal processes and 144 native throughput repetitions. The compatible profile
passes the numerical gate but reduces prefill throughput by 9.7–10.0% and decode
throughput by 14.8–18.1% versus the original at 1/2/4 threads. All four pairs in
each group are slower. It is rejected as a performance improvement for this
workload; keep the integration default off and use the original engine.
[Report and chart](reports/pi3-e2e-20261031/e2e.md),
[raw evidence](results/integration/e2e-20261031) and
[reproduction protocol](docs/e2e_performance.md) retain the negative result.

The [existing-library Q5 path study](docs/q5_path_profile_analysis.md) reproduces
the loss without running the LLM: compatible kernel calls take 14.9–23.4% longer
than original on six primary shapes, while the rejected FMA prototype remains
faster. Twenty-four monitored processes retain all observations. Reviewed
assembly shows conditional even/odd accumulator selection in the compatible
four-row loop, with no stack accesses or helper calls in that hot loop; it does
not establish an instruction-level cause. See the
[replayable report](reports/pi3-q5-path-profile-20261031/path_profile.md).

The [same-binary three-way control](docs/three_way_control_analysis.md) places the
loss on enabling the compatible path. Compiled in but OFF, throughput stays within
0.23–0.41% of the original in the unaffected groups; ON in the identical executable
costs 9.5–9.7% in prefill and 15.1–17.8% in decode. One four-thread decode process
hit a real under-voltage event, so that row's B/A and C/B values carry a documented
qualification. All 36 processes are retained; see the
[report](reports/pi3-three-way-20261031/ablation.md) and
[evidence](results/integration/three-way-20261031). No root cause is established.

The off-by-default [two-block compatible loop candidate](docs/q5_two_block.md) passed
its [physical kernel gate](docs/q5_two_block_analysis.md): 3.0–13.0% lower latency
than the original on all six primary synthetic shapes, with output bytes matching
the original. It loses at one row per call. It also passed the model-logit gate with
zero difference.

Its [end-to-end gate](docs/q5_two_block_e2e_analysis.md) then **rejected it under the
rule committed before measurement**: prefill throughput rose 8.2–8.8% but decode fell
7.7–8.9%, at every thread count, with no supply or throttle flag sampled. The candidate
stays off by default and no LLM speedup is claimed. See the
[report](reports/pi3-two-block-e2e-20261111/e2e.md) and
[evidence](results/integration/two-block-e2e-20261111).

The off-by-default [hybrid dispatch candidate](docs/q5_hybrid_dispatch.md) uses that
loop only for weight blocks that serve more than one activation vector. It was
[accepted end to end](docs/q5_hybrid_dispatch_analysis.md) under a rule committed
before measurement: prefill throughput rose 8.4–8.7% at 1, 2 and 4 threads, and
decode stayed within a 1% non-inferiority margin, about 0.5% slower at 1 and 2
threads. It is a prompt-processing gain, not a decode speedup, and covers one board
and one small model. See the [report](reports/pi3-hybrid-e2e-20261111/e2e.md) and
[evidence](results/integration/hybrid-e2e-20261111).

A [kernel diagnostic](docs/q5_reuse_diagnostic_analysis.md) locates the decode loss:
with 104 MB of weights the two-block loop is 12.7% faster than the original dot when
each block serves 16 vectors and 11.9% slower when each block is read once. The
mechanism is not established.

The off-by-default [two-row prefetching candidate](docs/q5_two_row.md) passed its kernel
gate at 1.28–1.32 times the original on all eight shapes, and was then
[rejected end to end](docs/q5_two_row_analysis.md) under a rule committed before
measurement. Prefill rose 16.6–18.2% and decode rose 15.9% and 13.8% at one and two
threads, but four-thread decode fell 2.5%, and the rule required every group to
improve.

The off-by-default [plain two-row candidate](docs/q5_two_row_plain.md), the same loop
without prefetch hints, was [accepted end to end](docs/q5_two_row_plain_analysis.md).
Prefill throughput rose 16.9–17.6% at 1, 2 and 4 threads and decode rose 11.8% and
10.2% at one and two threads; four-thread decode was unchanged (-0.09%). Its rule,
committed before measurement but written after the rejection above, required
improvement in those five groups and held four-thread decode to a 1% non-inferiority
margin. It does not raise the board's highest decode throughput, and it covers one
board and one small model. See the
[report](reports/pi3-two-row-plain-e2e-20261112/e2e.md) and
[evidence](results/integration/two-row-plain-e2e-20261112).

The off-by-default [thread-adaptive candidate](docs/q5_adaptive.md) issues the
prefetch hints only below the processor count. It was
[accepted end to end](docs/q5_adaptive_analysis.md) under the same rule: prefill rose
15.5–17.0%, decode rose 14.6% and 13.1% at one and two threads, and four-thread
decode was unchanged (-0.31%). Across separate captures it keeps more of the decode
gain than the plain loop and slightly less of the prefill gain; that comparison is
not paired.

A [wide candidate](docs/q5_wide.md) extended the plain loop to widths 896 and 960 for
a second model, SmolLM2-360M. It [failed its kernel gate at width 960](docs/q5_wide_analysis.md):
1.26–1.28 times the original on reused weights, but 2.5–7.0% slower on weights larger
than L2 that are read once. No end-to-end capture ran, and nothing is claimed for the
second model.

The [dispatch candidate](docs/q5_dispatch.md) chooses per call between the hinted loop,
the plain loop and the original dot. It passed its kernel gates at widths 576 and 960
at 1.25–1.31 times the original, including the single-pass shapes the wide candidate
lost. Its end-to-end captures on both models
[gave no decision](docs/q5_dispatch_analysis.md): the board reached its
frequency-capping temperature, and the rule withholds any verdict then. A
[cooled rerun](docs/q5_dispatch_rerun_analysis.md) accepted it on SmolLM2-135M, with
prefill 15.0–15.9% faster, decode 14.5% and 12.9% faster at one and two threads and
four-thread decode unchanged. The SmolLM2-360M rerun overheated again inside
four-thread processes, and a [third attempt in a cold room](docs/q5_hardware_cooling_analysis.md)
still capped in 22 samples, so by the rule fixed beforehand nothing is claimed for
the second model.

A [head-to-head capture](docs/q5_selection_analysis.md) of the three accepted
candidates, under a rule committed before it, keeps the **thread-adaptive candidate**:
the dispatch candidate fell 1.4–1.5% behind the plain loop in prefill at one and two
threads. The choice covers SmolLM2-135M only, and nothing is enabled by default.

The [campaign summary](docs/q5_campaign_summary.md) lists every candidate, rule and
open item in one place.

A [counter diagnostic](docs/decode_ceiling_diagnostic_analysis.md) probed the
four-thread decode limit. Its predeclared reading is inconclusive: original
four-thread decode pulls 0.847 times the memory lines per second of four sequential
readers, just under the 0.85 set for support. Every build reads the same 1.69 million
lines per token at every thread count, and none exceeded about 28 million lines per
second.
