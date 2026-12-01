# What can be reproduced

1. **Audit saved results:** inspect recorded trajectories, edit programs and frozen results. No GPU needed.
2. **Replay a fixed edit:** apply the recorded edit to the pinned starting checkpoint. This tests the implementation, not independent discovery.
3. **Repeat evaluation:** use the original evaluator and split order. Sampling, hardware, kernels and batching can change individual outputs even with fixed seeds.
4. **Repeat agent discovery:** use a new isolated editor and only its permitted packet. Published solutions and test records must be inaccessible to that editor. A new agent need not propose the same edit.

This is an exploratory research archive. No SOTA claim. Example-resampling intervals do not measure variation across editor attempts or training seeds. Existing test data are public here for inspection; a new experiment should reserve fresh data. No cloud provisioning or paid job is triggered by the quick checks.
