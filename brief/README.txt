WEIGHT-SPACE PROGRAMMING — BLOG BRIEF

Start: weight-space-programming-visual-brief.pdf (14 pages)
Details: NOTES.txt (15 experiment stages, A–O)
Browse all figures: contact-sheet.png
Reusable art: figures/*.svg and figures/*.png
Original illustrative visuals: supplemental/ (sandal example, car trajectories, animated GIF)
Numerical inputs: data.json and cnn_results.csv
Rebuild figures: python render.py (requires matplotlib and numpy)
Verify available source hashes and numeric consistency: python verify.py

FIGURES
01. What did direct weight editing actually improve?
    01_research_arc.png / .svg
    These are separate experiments, not a matched ranking of architectures or tasks.
    Source: results/overnight-run.json; mit-car-run.json; qwen-gsm8k.json; qwen-gym.json; gemma-mixed.json

02. The working pipeline: inspect → intervene → verify
    02_pipeline.png / .svg
    Early search/refit controls and the later memory prototype had different permissions; they are labeled separately.
    Source: README.md; *_lab/PROTOCOL files; frozen result JSONs

03. The CNN was small enough to inspect, but still hard to repair
    03_cnn_edit_surface.png / .svg
    Architecture stayed fixed in weight-only arms. The memory-assisted system is shown separately.
    Source: experiment.py; manual_lab; rich_lab; feature_lab; circuit_lab

04. Early-checkpoint edits recovered only a small part of the gap
    04_cnn_parity.png / .svg
    485 feedback evaluations per checkpoint in the structured-search arm; no reference weights or predictions used by either arm.
    Source: results/parity-study.json → summary; README.md → Earlier-checkpoint parity study

05. CNN gains were small and inconsistent across follow-ups
    05_cnn_gain_intervals.png / .svg
    Intervals describe example uncertainty, not variation across agents or training seeds. Rows are not a budget ablation.
    Source: results/{manual-edit,rich-retry,long-run,iteration-run,overnight-run,feature-run,circuit-run,cnn-reproduction}.json

06. More investigation did not create a smooth improvement curve
    06_budget_trajectories.png / .svg
    Different seeds, feedback sets and protocols prevent interpreting the two panels as a controlled compute-scaling comparison.
    Source: results/long-run.json → splits; iteration-run.json → splits; corresponding audit JSONs

07. The overnight run: a measurable gain, far from parity
    07_overnight_gap.png / .svg
    Holdout n=5,000; gain CI [+0.14,+1.26] pp. Hosting lasted 7.84 hours; editor probe elapsed time totaled about 290 seconds.
    Source: results/overnight-run.json; README.md → Eight-hour GPU study; overnight_lab/RESULT.txt

08. The larger CNN gain came from additional inference memory
    08_memory_control.png / .svg
    Evaluation sets had been used previously. This is exploratory, and its added memory/compute prevents a like-for-like weight-only claim.
    Source: results/causal-run.json; causal_lab/RESULT.txt; causal_lab/conditional_memory.py

09. The car reproduction worked—and exposed a transfer boundary
    09_car_transfer.png / .svg
    One completion per prompt. Nominal episodes share one starting scene; this is not 1,024 distinct environments or a prompt-superiority test.
    Source: results/mit-car-run.json → verification.evaluations and controller; car_lab/RESULT.txt

10. Qwen improved sharply—but the nonthinking control matters
    10_qwen_gsm8k.png / .svg
    Nonthinking used different prescribed sampling settings, so it is a protocol control, not an isolated thinking-switch intervention.
    Source: results/qwen-gsm8k.json; saved sealed traces; qwen_lab/programs/RESULT.txt

11. The successful Qwen edits targeted answer-generation behavior
    11_qwen_mechanisms.png / .svg
    Both patches used original-model weights and fit statistics, with no SGD, constrained solver, learned adapter or final inference hooks.
    Source: qwen_lab/programs/RESULT.txt; gym_lab/programs/RESULT.txt; frozen patch hashes in result JSONs

12. A useful editing procedure did not make the old patch transferable
    12_gym_transfer.png / .svg
    Fresh instances from two public generator families; not the full suite or proof that the task templates were unseen in pretraining.
    Source: results/qwen-gym.json → protocols; saved primary sealed traces; gym_lab/PROTOCOL.txt

13. Gemma: the larger gain did not reappear
    13_gemma_controls.png / .svg
    Two setup-exposed items excluded. Only corrected single-BOS native inputs count; earlier duplicate-BOS runs are superseded.
    Source: results/gemma-mixed.json; gemma-mixed-audit.json; gemma-mixed-batch-audit.json

14. What the blog can claim—and what remains unresolved
    14_claims_and_limits.png / .svg
    Numbers in this brief come from saved frozen results. Mechanistic explanations are labeled interpretations where causality is incomplete.
    Source: All source hashes and numerical exports: data.json; complete experiment notes: NOTES.txt

SUPPLEMENTAL CAPTIONS
sandal-feature-example: one selected practice example corrected by the handwritten detector; aggregate test +0.08pp, separate holdout unchanged. Original plot copied without changes from results/manual-edit-example.*.
car-trajectories: representative nominal sampled trajectories. The successful neutral edit programs a run-up; performance on the leftward-velocity variant is poor. Copied without changes from car_lab/trajectories.png and artifacts/mit-car/trajectories.gif.

No model runs or paid GPU jobs were started to create this briefing.
