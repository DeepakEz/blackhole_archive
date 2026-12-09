# Information routing

**Research question:** Under limited bandwidth, time, and energy, which packets should be delivered first?

## Existing implementation

- [Enhanced Archive engine](../../blackhole_archive_enhanced.py): ant packet generation, graph queues, bee pickup and delivery, and reported counters.
- [Protocol definitions](../../blackhole_archive_protocols.py): packet formats and transport logic.
- [Packet value scoring and transport learning](../../epistemic_enhancements.py): research prototypes to inspect before assuming they are used by the enhanced engine.
- [Saved enhanced report](../../enhanced_results/enhanced_simulation_report.json): 425 packets generated, 4 transported, and a final queue length of 179. These are separate counters, not a reconciled packet ledger.

## First experiment

Track a small batch of packet IDs from generation to one terminal outcome: delivered, expired, dropped or rejected, or still outstanding at the end. Record intermediate queue and pickup events separately. Once those counts reconcile, compare first-in, first-out and value-prioritized routing using the same traffic, disturbance seeds, and resource budget. Report useful packets delivered, latency, and energy cost.

**Status:** The saved counters identify a gap to investigate, not the cause or a verified delivery rate.

[Back to the project map](../../README.md#research-projects)
