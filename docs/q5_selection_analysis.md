# Physical Pi 3: the head-to-head capture keeps the thread-adaptive candidate

Under the [selection protocol](q5_selection.md), with its cool-down amendment committed
before the capture, the rule **does not keep the dispatch candidate (7)**. It falls
1.4–1.5% behind the plain loop (4) in prefill at one and two threads, below the 0.99
floor. By the fallback, the **thread-adaptive candidate (5)** is kept: its geometric
mean ratio against the original is 1.1250, against 1.1172 for the plain loop. Nothing
is enabled by default.

## Conditions

- Capture on 2026-12-01 from 14:36:20 to 15:13:55 UTC, from clean source `48e068f`,
  after a reboot with `vcgencmd get_throttled` at `0x0` and the board at 40.8 degrees.
- Each candidate's executable, libraries and gate harnesses matched the hashes in its
  own accepted capture. Each build's compile-commands hash also matches. Every
  candidate passed its model-logit gate, smoke process and six audited proofs again.
- **Clean:** all 1,954 lifecycle samples read `0x0`, none missing; peak 73.06 degrees.
- Cool-down waits before the 48 formal processes totalled 108 seconds; the longest was
  8 seconds.
- Cooling was a cold room, no heatsink or fan. The room temperature and the supply's
  rating were not recorded, a deviation from the protocol. It does not affect
  cleanliness, which the board's sensors decide.

## Result

Mean throughput in tokens per second over four sessions, and the mean of the four
paired ratios. Counts are pairs above one.

| Phase | Threads | Original | Plain (4) | Adaptive (5) | Dispatch (7) | D/P | D/A |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill | 1 | 7.991 | 9.398 | 9.351 | 9.260 | **0.9854** (0/4) | 0.9903 (0/4) |
| Prefill | 2 | 15.843 | 18.581 | 18.444 | 18.314 | **0.9856** (0/4) | 0.9930 (0/4) |
| Prefill | 4 | 30.694 | 35.265 | 35.520 | 35.335 | 1.0021 (3/4) | 0.9948 (0/4) |
| Decode | 1 | 6.135 | 6.847 | 7.024 | 7.011 | 1.0239 (4/4) | 0.9981 (0/4) |
| Decode | 2 | 11.043 | 12.171 | 12.418 | 12.457 | 1.0235 (4/4) | 1.0032 (2/4) |
| Decode | 4 | 16.436 | 16.399 | 16.417 | 16.361 | 0.9978 (2/4) | 0.9967 (1/4) |

Ratios against the original, the basis of the fallback:

| Phase | Threads | Plain | Adaptive | Dispatch |
|---|---:|---:|---:|---:|
| Prefill | 1 | 1.1761 | 1.1702 | 1.1588 |
| Prefill | 2 | 1.1728 | 1.1641 | 1.1560 |
| Prefill | 4 | 1.1489 | 1.1573 | 1.1512 |
| Decode | 1 | 1.1160 | 1.1449 | 1.1427 |
| Decode | 2 | 1.1022 | 1.1245 | 1.1281 |
| Decode | 4 | 0.9977 | 0.9988 | 0.9955 |
| Geometric mean | | 1.1172 | **1.1250** | 1.1205 |

The two shortfalls are consistent across sessions: D/P was 0.985–0.986 in all eight
pairs at one and two threads. D/A at one-thread prefill was 0.990 in every pair, just
above the floor.

## Reading

- **Prefill.** The dispatch candidate sends prefill to the plain loop, yet it ran
  1.4–1.5% slower than the plain candidate at one and two threads. The arithmetic is
  the same, so the difference lies in what surrounds it: the per-call choice, the
  separate library, or code placement. This capture cannot tell which.
- **Decode at one and two threads.** Hinted loops (5 and 7) lead the plain loop by
  about 2.4%, as the separate captures suggested. 5 and 7 are within 0.3% of each
  other, as expected, since they take the same hinted path there.
- **Four-thread decode.** All three are within 0.5% of the original. No candidate
  raises the board's highest decode throughput.

## What the choice means, and what it does not

- The adaptive candidate is the one to carry forward on this board and model. It is
  **not** enabled by default; that is a separate decision.
- The adaptive candidate has **never been tested at width 960**. The dispatch candidate
  was the only one to pass the kernel gate there, and the second model gave no decision
  end to end. The rule fixed in advance did not weigh this, and the choice describes
  SmolLM2-135M only.
- The capture describes short bursts from a cool start, not sustained load.

See the [report](../reports/pi3-selection-135m-20261201/selection.md) and
[evidence](../results/integration/selection-135m-20261201).
