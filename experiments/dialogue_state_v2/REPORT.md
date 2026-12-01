# DST.2 results and review status

## DST.2A completed on `develop`

The frozen DST.1 working-tree snapshot passed the existing production suite with 379 tests and one `audioop` deprecation warning from discord.py. All historical scored case traces matched the original for the three replay variants, including the two historical development cases. The runtime uses CPython 3.11.9 and SQLite 3.46.0. No deployed backend was involved. The original benchmark remains archived byte for byte. [Audit and configuration](AUDIT.md) · [Machine-readable replay](dst2a-results.json)

| Historical variant | Intent accuracy | Slot F1 | Resolved | Redundant clarification | Incorrect proposals | Unauthorized field changes | Historic p50 / p95 | Replay p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original stateless | 10.0% | 11.1% | 7/29 | 36 | 0 | 1 | 10.456 / 29.966 ms | 4.392 / 14.220 ms |
| B · Extended stateless | 76.0% | 79.8% | 18/29 | 11 | 0 | 0 | 4.693 / 18.695 ms | 4.233 / 11.402 ms |
| C · DST.1 with state | 96.0% | 96.9% | 27/29 | 2 | 0 | 0 | 5.212 / 21.602 ms | 4.185 / 8.334 ms |

These are historical synthetic metrics under the original scorer, with 50 labeled turns and 240 latency samples per variant. The one unauthorized field change was a write beyond the annotation in the stateless baseline. The original run's exact runtime is unknown. Timing differences between runs have no established speed interpretation.

The requested Discord misses reproduced in a synthetic private-message replay with Ollama disabled. Separately, suppressing a requested progress reply left the historical case scored as resolved. The disclosed messages are known regressions, and the independent protocol checks required replies, domain effects and authorization for every relevant turn. No inference about learned-model quality or production generalization is available yet. [Known cases](known_regressions.json) · [Independent evaluation protocol](PROTOCOL.md)

## Review gate

The DST.2A closure records explicit numbered approval as the DST.2 policy and treats unnumbered legacy approval as a baseline policy gap. The protocol fixes the primary macro-F1 projection, decision thresholds and paired comparison. [Review gate](REVIEW_GATE.md) · [Behavioral contract](BEHAVIOR.md) · [Evaluation protocol](PROTOCOL.md)

DST.2B and DST.2C are pending. No training or independent evaluation has taken place. Reusable training and blind scoring modules, candidate configs, notebooks and measured model plots belong to the later phases. Planned plots include performance, confusion matrices, feature ablation, tree structure, accuracy versus coverage, accuracy versus latency and learning curves. Approval of DST.2A comes before implementation. A separate candidate freeze comes before independent blind evaluation.
