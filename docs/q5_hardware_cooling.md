# Hardware-cooled rerun on SmolLM2-360M: protocol fixed in advance

The [cooled rerun](q5_dispatch_rerun_analysis.md) accepted the dispatch candidate on
SmolLM2-135M and again gave **no decision** on SmolLM2-360M: every formal four-thread
process on that model heated the board past 80 degrees Celsius by itself, and no pause
between processes can prevent that. This document fixes the one remaining remedy. **It
was committed before the rerun and contains no measurement.**

## What changes, and only this

**Hardware cooling.** A heatsink on the SoC and a fan that runs whenever the board is
on. The fan is powered from the board's 5 V pins or its own supply and is not
controlled by software, so it changes no governor, clock, voltage or firmware setting
that the project would have to record. The cooling hardware, its mounting, the power
supply's rating and the room temperature are written down before the capture and
published with it. The fan adds load to the supply; an
[earlier under-voltage event](three_way_control_analysis.md) makes a rated supply part
of this change.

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
  --kernel-capture .state/dispatch-kernel-960 --output .state/dispatch-e2e-360m-fan
```

## Allowed before the capture, and not evidence

One short four-thread decode run on SmolLM2-360M may be used to confirm the cooling
keeps the board below 80 degrees. Its throughput is not recorded as a result, and it
is done before the reboot so that it cannot latch the flag for the capture.

## Consequences fixed in advance

- **Accepted:** the dispatch candidate is described as accepted on both pinned models
  on this board, with cooling. The [campaign summary](q5_campaign_summary.md) records
  that the second model's result needed a fan.
- **Rejected:** most likely through four-thread decode. It is published as a rejection
  on the second model; the first model's acceptance stands, and nothing is claimed to
  generalize.
- **Still unclean:** published as no decision. The second model is then left out of
  every claim, and no further thermal rerun is planned.

Fan-cooled figures are not comparable with the earlier uncooled or cooled captures in
absolute throughput. Only paired ratios within this capture are used.
