# Choosing one accepted candidate: head-to-head protocol fixed in advance

Three candidates are accepted end to end on SmolLM2-135M, each in its own capture
against the original: the [plain two-row loop](q5_two_row_plain_analysis.md) (4), the
[thread-adaptive loop](q5_adaptive_analysis.md) (5) and the
[dispatch candidate](q5_dispatch_rerun_analysis.md) (7). Their captures were taken on
different days and under different thermal protocols, so their figures cannot be
compared with each other. This document fixes one capture that measures all of them
together, and the rule that picks the one to keep. **It was committed before the
capture and contains no measurement.** It decides which candidate is kept; it does not
enable anything by default.

## Why candidate 7 starts as the choice

Candidate 7 is the only one that also passed the kernel gate at width 960, including
the single-pass shapes on which candidate 6 lost. Candidates 4 and 5 have never been
tested at that width. In the separate captures, 7's prefill gain was one to two
points below 4's, but those captures were not paired with each other and cannot
settle the difference. The question this capture answers is
therefore narrow: **is candidate 7 measurably worse than 4 or 5 on the model where all
three were accepted?** If not, it is kept.

## The capture

- **Variants:** original (O), plain (P, candidate 4), adaptive (A, candidate 5) and
  dispatch (D, candidate 7). Each candidate uses the library and build directory its
  own accepted capture used; their hashes must match the ones recorded there.
- **Model:** SmolLM2-135M only.
- **Order:** four sessions in a Williams square, so each variant runs first once and
  follows every other variant once: OPDA, PAOD, ADPO, DOAP. Thread order alternates
  1, 2, 4 and 4, 2, 1 between sessions, as in the [paired protocol](e2e_performance.md).
- **Per process:** unchanged: prompt 128, generation 16, depth 0, three repetitions
  with warmup. That gives 48 formal processes, with four pairs per comparison and
  group.
- **Gates before timing:** each candidate's own model-logit gate, smoke process and
  audited proofs, as in its own protocol.
- **Cool-down:** before every smoke, proof and formal process the runner idles until
  the board reads 55 degrees Celsius or less, and gives up after 15 minutes, as in the
  [cooled protocol](q5_dispatch_rerun.md). It changes no system setting. Each wait and
  both temperatures are recorded with the process. (Amended before the capture; see
  below.)
- **Conditions:** after a reboot with `vcgencmd get_throttled` at `0x0`. The original
  cleanliness test applies: every throttle sample must read `0x0`, or the capture
  gives no decision. The room temperature and the supply's rating are recorded.

## Decision rule

The ratio for a pair is the throughput of D divided by the throughput of the other
candidate in the same session, phase and thread count. Groups are prefill and decode
at 1, 2 and 4 threads.

1. **Keep D** if, against P and against A, every one of the six groups has a mean
   paired ratio of at least 0.99.
2. **Otherwise** D is not kept. Among P and A, keep the one with the higher geometric
   mean, over the six groups, of its mean paired ratio against O. The losing comparison
   with D, its group and its size are published.
3. **Unclean conditions:** no decision. Nothing is chosen.

Ratios against O are reported for all three candidates. They do not reopen the
earlier acceptances, which stand on their own captures.

## Expectations, written down so they can be wrong

D and A take the same hinted path for decode at one and two threads, and the same
original dot at four threads, so their decode groups should differ by little. D sends
prefill to the plain loop and A sends it to the hinted loop at one and two threads, so
prefill is where they can differ. P has no hints and is expected to trail D and A in
decode at one and two threads by a few percent, as its separate capture did. These
expectations play no part in the rule.

## Amendment before the capture

The first version of this protocol ran processes back to back with no cool-down. Before
any selection capture, the [extra-cooled SmolLM2-360M rerun](q5_hardware_cooling_analysis.md)
showed that four four-thread processes in a row reach the capping temperature in a cold
room, and the [first uncooled dispatch capture](q5_dispatch_analysis.md) had already
capped on SmolLM2-135M. The cool-down was therefore added. It is the one used by the
[cooled rerun](q5_dispatch_rerun_analysis.md) that stayed at or below 75.2 degrees on
SmolLM2-135M. Unlike that rerun, the strict all-`0x0` test is kept, because a reboot
clears the latched flag. The candidates, order, rule and runner checks are unchanged.
Cooled figures describe short bursts from a cool start, not sustained load.

## Runner

`scripts/integration/selection_e2e.py` runs this capture and applies the rule. Before
timing it refuses any candidate whose executable, libraries or gate harnesses differ
from the hashes in that candidate's accepted capture, or whose capture used another
model. Fixture mode exercises the runner and report with synthetic data; fixture
telemetry has no throttle readings, so a fixture capture can never decide. Running it
on the board needs the same device-operation authorization as every earlier capture.

```bash
vcgencmd get_throttled          # must print throttled=0x0
python3 scripts/integration/selection_e2e.py collect --output .state/selection-135m
python3 scripts/integration/selection_e2e.py report --input .state/selection-135m \
  --reports reports/selection-135m
```

Build directories default to `build/ggml-two-row-plain`, `build/ggml-adaptive` and
`build/ggml-dispatch`; `--plain`, `--adaptive` and `--dispatch` override them.
