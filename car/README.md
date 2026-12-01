# Car-ramp policy editing

This is a two-dimensional Kinetix car-ramp scene, not CartPole. The released starting policy was described as PPO-trained for one billion environment steps. We imported its rounded actor weights; we did not repeat that training.

Two fresh tool-free editors received the scene physics, named observations, a failing trajectory and all rounded actor weights. Each submitted one response without rollout feedback. The neutral response rewrote 2,417/171,664 parameters and implements an eight-unit position/velocity controller. The fresh published-prompt response failed and is retained.

## CPU check: no simulator or model download

```bash
python3 -m venv .venv
.venv/bin/pip install numpy==1.26.4
.venv/bin/python replay.py
.venv/bin/python -m unittest test_actor_io
```

This reconstructs both agent edits from the exact packets, compares every weight with the archived checkpoints, and verifies the successful controller on 1,000 synthetic inputs. It does not run episodes.

## Repeat simulator evaluation

```bash
git clone https://github.com/FLAIROx/Kinetix.git vendor/Kinetix
git -C vendor/Kinetix checkout 80ee9c292837c825cafaf9889323fdcc212efd1b
.venv/bin/pip install -c constraints.txt -e vendor/Kinetix
.venv/bin/python evaluate.py --checkpoint base=checkpoints/base_actor.npz --checkpoint neutral=checkpoints/neutral_actor.npz --checkpoint published=checkpoints/published_repair.npz --checkpoint fresh_published_prompt=checkpoints/published_prompt_actor.npz --output outputs/nominal --episodes 1024 --batch 128
.venv/bin/python evaluate.py --checkpoint neutral=checkpoints/neutral_actor.npz --output outputs/leftward --episodes 256 --batch 128 --vx -0.2
```

The default is CPU JAX; simulation may take time. The historical evaluation used JAX 0.4.38 on an L40 GPU. CUDA users can install `jax[cuda12]==0.4.38` in a compatible environment. Set `KINETIX_DIR` if the simulator checkout lives elsewhere. Each output directory must be new. The recorded evaluator default seed is 141126.

| Condition | Base | Neutral edit | Published repair | Fresh published-prompt attempt |
|---|---:|---:|---:|---:|
| Nominal | 0/1024 | 1024/1024 | 1024/1024 | 0/1024 |
| Initial vx −0.2 | 0/256 | 0/256 | 1/256 | 0/256 |

![Recorded trajectories](figures/car-trajectories.gif)

`recorded/` includes all episode outcomes and representative step-by-step trajectories for the final nominal evaluation and each perturbation. These are different action-sampling episodes from a fixed nominal start, not 1,024 different environments. The original evaluator/RNG mapping was unavailable; our reconstructed evaluator reproduces nominal behavior, not an identical random stream. One attempt per prompt cannot establish average prompt superiority.

## Repeat agent discovery

Give a fresh editor exactly one `editor/*/prompt.txt`, without `answer.txt`, checkpoints, or recorded results. Collect one edits block without tools or feedback. Compile using `actor_io.py --prompt ... --answer ... --output ...`, then evaluate separately. This changes the editor's identity/version unless you have access to the original `gpt-6-astra` configuration; matching the original edit is not expected.

See [attribution](ATTRIBUTION.md) before reusing upstream packets or policy files.
