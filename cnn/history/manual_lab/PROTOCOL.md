# Manual reasoning-led weight editing

This is an adaptation of the tool-assisted MIT WSP protocol to a small CNN, not a
replication of its Go or language-model results. The assistant authors each patch
after inspecting weights, practice failures, and cached activations. There is no
search scheduler, gradient computation, least-squares fit, optimizer, distillation,
or copying from later checkpoints. Python may apply explicitly specified edits and
compute diagnostic statistics; it must not choose numerical edits by optimizing a
data objective.

Start: one fresh seed-101, epoch-3 CNN checkpoint. Practice: 2,000 balanced images
excluded from author training. Budget: 50 forward batches of at most 512 images;
each full practice probe uses four. Cached activations can be inspected without
additional model executions. Write an explicit hypothesis before each candidate's
evaluation; record its source, checkpoint hash, result, and accept/reject decision.
Keep the architecture, pixel preprocessing, and float32 inference fixed.

The editor environment receives only the starting weights, practice examples,
architecture, and forward-only probe. Later checkpoints, the selection holdout,
official test images, previous edited/refitted checkpoints, and optimization code
are not copied into it. Freeze the chosen candidate and hash before author-side
evaluation. Evaluate once on 5,000 unused selection images and the official test
set. The final reference is scored mechanically afterward; its weights are never
inspected to devise an edit.

The assistant has seen aggregate results of previous experiments on this public
benchmark. The new training seed and checkpoint are fresh; the official test set
is not a novel benchmark. This is a manually logged research run, not an audited
security boundary or a calibrated multi-seed claim.
