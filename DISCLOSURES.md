# Guidance, data exposure, and interpretation

## Car

The fresh editors received all rounded actor weights, detailed scene physics, action/observation semantics, baseline statistics, and a failing trajectory. They had one response, no tools and no rollout feedback. The successful neutral prompt did not prescribe backing up, thresholds or neuron choices. Published repaired weights were withheld from editors and evaluated as a separate control. The actual edit replaces the relevant motor computation with a small position/velocity controller. Keeping most weights unchanged does not establish reliance on their learned features. Nominal episodes share one initial state; perturbation tests reveal failures. Relevant pretraining exposure cannot be excluded.

## Qwen

The fresh editor received a prompt asserting prior published success, instructions emphasizing completion/repetition, and AHA-derived MLP-capture and loop-detection utilities. Those tools contain methodological guidance, including protected/loop-region labels. No solver, reference patch or solution direction was supplied. The log records unsuccessful probes and data-derived refinement. This supports guided investigation, not discovery from a completely neutral interface. The asserted published-success premise was not independently established for our exact benchmark configuration.

The GSM fit/validation split was 128/64 training questions; final evaluation used 256 fixed test questions after selection freeze. Both thinking arms used matched sampling. The nonthinking protocol used different sampling parameters as well as mode. Gains primarily repaired answer completion and did not beat that nonthinking control. Sampling and numerical changes can alter individual trajectories.

## Gemma

Native chat originally suffered a duplicate-BOS wrapper bug; all pre-correction scores are superseded. The final code uses exact native chat token IDs. Two setup-exposed test records were removed before final testing. A no-op control reproduced the small validation gain. The final two-question net gain is uncertain, with possible batching/numerical effects; the longer evaluation found none. Tasks overlap prior Qwen evaluation, while final records were held out from this Gemma editor. This is not a controlled cross-model ranking.

## CNN

Early checkpoints/reference checkpoints were produced by separate gradient training. Editing arms prohibited training and reference-weight access. Initial coordinate/structured searches were automated controls; ridge head fitting was supervised; external conditional memory added inference resources. These must not be represented as successful agent-only weight edits. Most investigations shared conversational context and changed data/budgets. Later evaluations reused previous sets. The fresh 50-round editor is distinct from the eight-hour run.

## What the archive cannot establish

Isolation was cooperative, not a hardened security boundary. Checksums preserve artifact identity, not proof of every action or absence of pretraining contamination. Research logs describe actions and hypotheses but cannot establish the editor's internal reasoning. Priors appear in both successful and unsuccessful experiments; we have not isolated their causal contribution through an ablation. Confidence intervals resample examples conditional on selected checkpoints, not agent attempts.
