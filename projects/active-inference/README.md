# Active inference

**Research question:** Does representing uncertainty about position help an agent navigate better under noisy observations?

## Existing implementation

- [Spacetime navigation prototype](../../formal_active_inference_system.py): position beliefs, noisy observations, and action selection.
- [State-space model](../../formal_state_space.py) and [variational inference](../../formal_variational_inference.py): related mathematical components.
- [Stability monitor](../../formal_lyapunov_stability.py): a separate diagnostic component, not evidence of a general stability guarantee.
- [Archive environment](../../blackhole_archive_enhanced.py): shared navigation and resource constraints.

## First experiment

Compare the prototype against a controller that uses its latest observation directly. Match starting positions, noise seeds, movement rules, and energy budgets. Sweep observation noise and record goal completion, position error, and energy per successful run. Include a low-noise case to see when inference adds overhead without benefit.

**Status:** Navigation prototype. The proposed matched comparison has not been run as part of this repository organization.

[Back to the project map](../../README.md#research-projects)
