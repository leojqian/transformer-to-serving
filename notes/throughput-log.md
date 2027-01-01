# Throughput log

Stopped January 1, 2027; kept as history. Don't add rows.

One row per task. It tracks whether the setup is improving: more first-try passes, fewer corrections, no defects found after merge.

| Date | Task | Passed first try? | Corrections I gave | Defects caught in review | Defects found later | Rule added |
| --- | --- | --- | --- | --- | --- | --- |
| 12-27 | 00 scaffold | No | — | 1 (hook didn't block Write) | — | Added hook test to CI |
| 12-28 | 01 data and eval | Yes | 1 (rejected the first plan; gave the hand-off steps) | 5 by spec-review subagent: 2 bugs (split checked after load; tensors followed default device), 3 untested bullets (cache, device, global RNG) | — | PR body shows commands and output (AGENTS.md); spec lesson: every behavior bullet gets a criterion |
