# Extra-cooled rerun on SmolLM2-360M: protocol fixed in advance

The [cooled rerun](q5_dispatch_rerun_analysis.md) accepted the dispatch candidate on
SmolLM2-135M and again gave **no decision** on SmolLM2-360M: every formal four-thread
process on that model heated the board past 80 degrees Celsius by itself, and no pause
between processes can prevent that. This document fixes the one remaining remedy. **It
was committed before the rerun and contains no measurement.**

## What changes, and only this

**More heat removed.** Either a heatsink and fan, or a room cold enough that the
uncooled board stays below 80 degrees Celsius through a four-thread process on this
model. Whichever is used, nothing is changed in software: no governor, clock, voltage
or firmware setting. The cooling used, the power supply's rating and the room
temperature at the start and end are written down and published with the capture. A
fan adds load to the supply; an [earlier under-voltage event](three_way_control_analysis.md)
makes a rated supply part of that option.

**A check that the cooling is enough,** described below, before the capture. If it
fails, the capture is not started.

**A reboot before the capture,** so the firmware's latched "capping has occurred" flag
clears. `vcgencmd get_throttled` must read `0x0` before the capture starts; if it does
not, the capture is not started.

## What returns

The **original uncooled protocol**: no `--cool-to`, no waits between processes, and
the original cleanliness test, under which every throttle sample must read `0x0`. The
weaker guarded test written for the cooled rerun is not used. Only the stricter test
can pass now that the flag has been cleared, so this capture is held to it.

## What does not change

The candidate, its library and its kernel capture at width 960; the model gate, smoke
processes and audited proofs; and the decision rule in the
[dispatch protocol](q5_dispatch.md): prefill at 1, 2 and 4 threads and decode at 1 and
2 threads must each have a mean paired ratio above 1 with at least three of four pairs
favouring the candidate; decode at 4 threads must have a mean paired ratio of at least
0.99; unclean conditions give no decision.

```bash
vcgencmd get_throttled          # must print throttled=0x0
python3 scripts/integration/two_row_e2e.py collect --candidate two_row_dispatch \
  --versions config/models/smollm2-360m-q4km.json --build build/ggml-dispatch \
  --kernel-capture .state/dispatch-kernel-960 --output .state/dispatch-e2e-360m-extra-cooled
```

## Allowed before the capture, and not evidence

One four-thread run on SmolLM2-360M, of the same length as a formal process, checks
that the board stays below 80 degrees. Its peak temperature is published; its
throughput is not recorded as a result. It runs before the reboot so that it cannot
latch the flag for the capture. With room cooling alone the margin depends on the
weather, so the check and the reboot are repeated if the room is warmer at the start of the
capture than during the check.

## Consequences fixed in advance

- **Accepted:** the dispatch candidate is described as accepted on both pinned models
  on this board, with cooling. The [campaign summary](q5_campaign_summary.md) records
  that the second model's result needed extra cooling, and which kind.
- **Rejected:** most likely through four-thread decode. It is published as a rejection
  on the second model; the first model's acceptance stands, and nothing is claimed to
  generalize.
- **Still unclean:** published as no decision. The second model is then left out of
  every claim, and no further thermal rerun is planned.

Figures from this capture are not comparable with the earlier uncooled or cooled captures in
absolute throughput. Only paired ratios within this capture are used.
