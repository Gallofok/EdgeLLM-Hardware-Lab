# Original versus compatible GGML inference

Physical Raspberry Pi 3. Original official llama-bench versus the pinned official source wrapped
around the compatible integration. Fixture runs execute neither model nor gates.

| Phase | Threads | Original t/s ± SD | Compatible t/s ± SD | Paired ratio ± SD | Change |
|---|---:|---:|---:|---:|---:|
| prefill | 1 | 2.802870 ± 0.001471 | 3.263721 ± 0.000892 | 1.164421 ± 0.000455 | +16.442% |
| prefill | 2 | 5.576894 ± 0.002956 | 6.471029 ± 0.001062 | 1.160329 ± 0.000569 | +16.033% |
| prefill | 4 | 10.860929 ± 0.033588 | 12.537733 ± 0.044027 | 1.154395 ± 0.004729 | +15.439% |
| decode | 1 | 2.344286 ± 0.007331 | 2.729319 ± 0.008813 | 1.164251 ± 0.005037 | +16.425% |
| decode | 2 | 4.376163 ± 0.005282 | 5.050260 ± 0.002771 | 1.154039 ± 0.001177 | +15.404% |
| decode | 4 | 6.719349 ± 0.033084 | 6.694763 ± 0.049230 | 0.996360 ± 0.008914 | -0.364% |

Ratios are compatible/original throughput within each process pair, averaged over
four pairs. Each process has three native repetitions. SD describes four process
means or paired ratios; it is not a confidence interval. CSV rows retain the
native file, row index, SHA256 and integer duration. Every pair and execution
order is preserved in e2e.json.

Source: `5f92cf1931b371a3a229ed1d056a04b761604413`. Formal processes:
24; native throughput repetitions across both phases:
144. Smoke, numerical and audited proof runs
are excluded from timing statistics. Both use the same verified model, ARMv8-A,
Release, OpenMP/llamafile, batch/ubatch128, mmap1, poll0, GPU0, depth0 and warmup.
Fresh processes use the pinned official random-token harness with libc default
seed1. Decode begins at depth0; it is not conditioned on a 128-token prompt.

Compile and runtime integration defaults remain off. Formal compatible processes
explicitly enable the upstream-order profile with auditing off. Separate audited
runs without warmup prove actual dispatch for both phases at every thread count. The numerical
model gate is rerun before real timing. This comparison includes integration,
wrapper/build and inference overhead. It does not isolate one kernel instruction
or transfer the preceding FMA microbenchmark ratios.

Formal monitoring: 2732 samples. Maximum temperature:
80.592 °C. Sampled MHz: [1200.0].
Raw throttle: ['0x0', '0x20000', '0x20002']. Current flags:
['frequency_capped_now']. Missing throttle samples:
0. Peak child lifecycle RSS:
292.98828125 MiB. Cgroup OOM observations and unavailable reasons
remain in raw process JSON; unknown evidence is null.

Four pairs per configuration are a small sample. AB/BA order alternates across
four sessions; thread order reverses in odd sessions. Temperature, governor and
scheduling can drift. No affinity, governor, cooling, clock, voltage or swap
setting is changed. Lifecycle sampling cannot locate every timed-region event or
exclude brief throttling. Random-token pp128/tg16 at depth0 does not represent
arbitrary prompts, contexts or model quality. Official warmup and timing regions
remain unchanged. Complete stderr, loader paths and compiler dumps stay private;
public provenance contains allowlisted settings and hashes.
