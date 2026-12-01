# Physical Pi 3: the extra-cooled SmolLM2-360M rerun again gives no decision

Under the [extra-cooling protocol](q5_hardware_cooling.md) the dispatch candidate on
SmolLM2-360M gives **no decision** for the third time. Capping was active in 22
samples, all inside four-thread processes. By the consequence fixed in advance, the
second model is **left out of every claim**, and **no further thermal rerun is
planned**.

## Conditions

- **Cooling used:** a cold room only, with no heatsink or fan. The room temperature and
  the supply's rating, which the protocol required to be written down, were **not
  recorded** at the time of the capture. This is a deviation from the protocol. It does
  not change the outcome, which the board's own sensors decide.
- **Check before the capture:** one four-thread SmolLM2-360M process of formal length
  (pp128/tg16, three repetitions with warmup, 68 seconds) started from a board at
  about 31 degrees. It peaked at 69.3 degrees, every one of 65 one-second samples read
  `0x0`, and the clock stayed at 1200 MHz. The check passed. Its throughput is not a
  result.
- **Reboot:** after the check. `vcgencmd get_throttled` read `0x0` before the capture,
  with the board at 43.5 degrees.
- **Capture:** 2026-12-01 from 11:40:04 to 12:28:47 UTC, from clean source `5f92cf1`,
  on the library the width-960 kernel gate recorded. The build's compile-commands hash
  equals the one recorded for the earlier captures.

## Result

| Phase | Threads | Original mean t/s | Candidate mean t/s | Paired throughput change | Pairs favouring candidate |
|---|---:|---:|---:|---:|---:|
| Prefill | 1 | 2.8029 | 3.2637 | +16.442% | 4/4 |
| Prefill | 2 | 5.5769 | 6.4710 | +16.033% | 4/4 |
| Prefill | 4 | 10.8609 | 12.5377 | +15.439% | 4/4 |
| Decode | 1 | 2.3443 | 2.7293 | +16.425% | 4/4 |
| Decode | 2 | 4.3762 | 5.0503 | +15.404% | 4/4 |
| Decode | 4 | 6.7193 | 6.6948 | -0.364% | 2/4 |

**These figures decide nothing.** Peak temperature was 80.592 degrees. 58 of 2,732
lifecycle samples were at or above 79 degrees, and capping was active in 22. All of
them were in the four formal four-thread processes of sessions 1 and 3, which
peaked between 80.05 and 80.59 degrees. Once capping had occurred, every later sample
carried the latched flag.

This is milder than the [cooled rerun](q5_dispatch_rerun_analysis.md): peak 82.2
degrees with capping active in 149 samples there, against 80.6 and 22 here. It is still
over the line that the rule draws.

The same pattern as before appears in four-thread decode. Its pair ratios were 1.003,
0.989, 0.988 and 1.005. The two below one are sessions 1 and 3, the capped ones, in
which the candidate ran first. At four threads both builds run the original dot for
decode. A real difference is not expected, and capping is the likely explanation;
that is not proven.

Had the conditions been clean, all six groups would have passed: the five that must
improve did so with all 20 pairs favouring the candidate by 15–16%, and four-thread
decode was within the 1% margin. That sentence describes unclean data and is not a
claim.

## Why the check passed and the capture did not

The check ran one process from a cool board. In the capture, processes follow each
other without a pause, and thread order alternates between sessions: sessions 0 and 2
end with their two four-thread processes, and sessions 1 and 3 begin with theirs. Four
four-thread processes therefore run back to back twice, and the second pair of each
run is where the board crossed 80 degrees. A single process from a cool board does not
show this. **A
useful check for a back-to-back capture has to reproduce the back-to-back order**:
for example, one full session (six processes) in capture order. This applies to any
future capture on this board without a fan.

## Consequences, as fixed in advance

- SmolLM2-360M is left out of every claim. What stands for it is kernel-level only:
  1.25–1.31 times the original at width 960, bitwise graph equality and zero logit
  difference.
- No further thermal rerun on this model is planned. A heatsink and fan would be a new
  protocol, not a rerun of this one.
- The dispatch candidate's acceptance on SmolLM2-135M stands on its own capture.

See the [report](../reports/pi3-dispatch-e2e-360m-extra-cooled-20261201/e2e.md) and
[evidence](../results/integration/dispatch-e2e-360m-extra-cooled-20261201).
