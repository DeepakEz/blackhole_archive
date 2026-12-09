# MycoBeaver

**Research question:** Can local cooperation produce better water management and more resilient infrastructure than simpler policies?

## Existing implementation

- [Grid environment](../../mycobeaver/environment.py): terrain, hydrology, resources, and construction.
- [Policy training and ablations](../../mycobeaver/training.py): PPO training, checkpoints, and comparisons with individual mechanisms disabled.
- [Overmind](../../mycobeaver/overmind.py) and [signal contracts](../../mycobeaver/contracts.py): supervisory adjustments to rates and budgets rather than direct control of agent actions.
- [Event memory](../../mycobeaver/semantic_memory.py): retrieves similar past events and discounts older ones.

## First experiment

Run the full trainer and the existing no-Overmind ablation with matched terrain seeds and the same training budget. Evaluate both on separate terrain seeds. Compare time spent flooded or dry, maintained structures, and colony survival. Report the spread across seeds rather than just the best run.

**Status:** Existing simulator and training code. This page proposes an experiment; it does not report a result.

[Back to the project map](../../README.md#research-projects)
