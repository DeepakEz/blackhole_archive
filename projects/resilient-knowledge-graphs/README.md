# Resilient knowledge graphs

**Research question:** With limited memory, which beliefs should agents keep, merge, or forget so the network remains useful after disruption?

## Existing implementation

- [Enhanced Archive engine](../../blackhole_archive_enhanced.py): graph creation, merging, pruning, ledger, and structural utility measurements.
- [Epistemic cognitive layer](../../epistemic_cognitive_layer.py): uncertain beliefs, contradiction checks, and regulation.
- [Belief merging and pruning experiments](../../epistemic_enhancements.py).
- [Disturbance model](../../adversarial_pressure_layer.py): noise, congestion, and resource pressure.

## First experiment

Give a simple age-based retention rule and a belief-aware rule the same memory budget and the same observations. Inject matched disturbances after the graph is built. Use withheld questions with known answers to measure what remains retrievable and correct. Also report graph size and fragmentation, but treat them as diagnostics, not evidence of correctness.

**Status:** Graph and belief mechanisms exist. The current structural utility measure is not a held-out answer-quality benchmark.

[Back to the project map](../../README.md#research-projects)
