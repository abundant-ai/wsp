# Manual edit log

The assistant inspected only the fresh epoch-3 checkpoint and practice data while
editing. Author-side final weights were not transferred to the Thunder editor.
Each hypothesis file was uploaded before its associated probe. Hashes are recorded
in the downloaded `artifacts/manual-editor/ledger.json` and the results report.

| Step | Hypothesis / action | Practice accuracy | Decision |
|---|---|---:|---|
| 00 | Inspect baseline weights, errors and cached activations | 81.50% | Starting point |
| 01 | Install opposite-polarity vertical-contrast detectors in inactive channels, with zero output connections | 81.50% | Diagnostic only |
| 02 | Use central contrast to distinguish coats from pullovers | 81.20% | Reject: harms shirts and trousers |
| — | Check whether brightness explains coat/pullover errors | No candidate evaluated | Insufficient evidence; do not patch |
| 03 | Smooth the collar-region coat/pullover comparison horizontally | 80.40% | Reject: substantial coat regression |
| 04 | Program an enclosed-dark-region detector for sandal openings | 81.65% | Freeze as best practice candidate |

The chosen patch fixes four practice sandals and breaks one practice bag. The bag
has a handle/opening, so the regression is consistent with the proposed detector's
limitation. The coefficients were not subsequently tuned to remove that example.

The opening feature is derived from baseline conv1 channel 3, whose mostly negative
weights and positive bias respond to dark regions. In inactive conv2 channel 0,
the editor writes a cross-shaped stencil: center darkness minus the mean of four
neighbors, normalized by the first-layer bias, with a threshold of 0.35. Existing
ReLU and pooling propagate strong enclosed openings. Selected middle/lower spatial
cells add to the sandal logit and subtract from the sneaker logit.

The preserved architecture has 5,258 parameters. The patch changes 323 scalar
parameters: 72 convolution weights, one convolution bias, and 250 output weights
(including clearing unused old connections). Conv1 and the other 15 conv2 channels
remain bitwise unchanged on practice images. The new branch explains the score
changes within 3.1e-6 floating-point error. The first implementation of the audit
incorrectly applied a weight difference to newly nonzero features; it was corrected
to account for the baseline channel's zero activation. This changed the audit only,
not the patch or its predictions.

Five full practice probes used 20 batches of up to 512 images from a budget of 50.
This includes the baseline and the unconnected detector probe. There was no
automated candidate generation, parameter sweep, gradient calculation, optimizer,
least-squares fitting, or access to final-model predictions during editing.

## Frozen evaluation

| Split | Starting model | Manual patch | Final epoch-15 reference |
|---|---:|---:|---:|
| Unused 5,000-image holdout | 81.88% | 81.88% | 86.82% |
| Official 10,000-image test | 81.13% | 81.21% | 86.64% |

On the test set the patch fixes 12 examples and breaks 4. Sandal accuracy rises
from 91.1% to 92.3%; sneaker accuracy falls from 90.3% to 89.9%. All other class
accuracies remain unchanged. The paired bootstrap interval for the overall test
gain is [0.00, 0.16] percentage points; the other holdout shows zero gain. This is
not convincing evidence of a broad improvement and does not reach parity. The
remaining test gap is 5.43 points, with 1.45% of the starting gap recovered.

The final checkpoint was loaded only by `manual_evaluate.py`, after the submission
hash was frozen. No candidate was modified after either holdout result was opened.
This is one fresh-seed run on a previously used public benchmark, an adaptation of
MIT's tool-assisted methodology rather than a replication of their reported tasks
or gains. The Thunder instance was deleted after the full editor archive was
downloaded and checked.
