# Reporting a failure boundary

Robustera is a failure driven research loop for discovering, mapping, and hardening ML failure boundaries. A useful report should let another reader reproduce the boundary and see what changed after hardening.

## Include these details

- The model, dataset, and task being evaluated.
- The input conditions that trigger the failure, with a minimal example.
- The expected behaviour and the observed behaviour.
- How often the failure occurs across repeated runs or nearby inputs.
- The metric used to decide that the boundary has been crossed.
- Any mitigation or hardening step that was tried, and its effect on both failing and passing cases.

## Keep the report reproducible

Record package versions, random seeds, hardware, and data splits. Separate raw observations from interpretation, and link the run or artefact that supports each claim. If a result depends on a threshold, state the threshold before discussing the outcome.

## After hardening

Retest the original failing examples, nearby variants, and a normal validation set. Report regressions plainly, even when the targeted failure improves.
