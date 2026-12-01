# Head-to-head selection capture

Source commit `48e068fb569d52849166126a929f4bad0b23334b`. Rule: [docs/q5_selection.md](../../docs/q5_selection.md).

| Phase | Threads | D/P mean | D/A mean | P/O mean | A/O mean | D/O mean |
|---|---:|---:|---:|---:|---:|---:|
| prefill | 1 | 0.9854 (0/4) | 0.9903 (0/4) | 1.1761 (4/4) | 1.1702 (4/4) | 1.1588 (4/4) |
| prefill | 2 | 0.9856 (0/4) | 0.9930 (0/4) | 1.1728 (4/4) | 1.1641 (4/4) | 1.1560 (4/4) |
| prefill | 4 | 1.0021 (3/4) | 0.9948 (0/4) | 1.1489 (4/4) | 1.1573 (4/4) | 1.1512 (4/4) |
| decode | 1 | 1.0239 (4/4) | 0.9981 (0/4) | 1.1160 (4/4) | 1.1449 (4/4) | 1.1427 (4/4) |
| decode | 2 | 1.0235 (4/4) | 1.0032 (2/4) | 1.1022 (4/4) | 1.1245 (4/4) | 1.1281 (4/4) |
| decode | 4 | 0.9978 (2/4) | 0.9967 (1/4) | 0.9977 (1/4) | 0.9988 (2/4) | 0.9955 (2/4) |

Outcome: **keep_adaptive**. Clean conditions: True. Peak temperature: 73.06 C. Throttle values: ['0x0']; missing samples: 0.

48 formal processes, 288 native repetitions. Ratios are the mean of four per-session paired ratios; counts in brackets are pairs above one.
