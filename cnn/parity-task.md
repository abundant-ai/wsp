# Recover the performance of a later CNN checkpoint

Starting from a Fashion-MNIST CNN trained for 1, 3, or 5 epochs, directly edit its
weights to approach the accuracy of the same architecture trained for 15 epochs.
The final checkpoint is an author-side reference and must never be used to propose
edits, initialize weights, provide predictions, or distill a candidate. The network
has two convolutional layers and a linear head, totaling 5,258 parameters. Keep its
architecture, pixel preprocessing, dtype, and inference procedure fixed.

Use only the supplied starting checkpoint and the 5,000 feedback images for edit
construction. Gradients and gradient-based training are prohibited in the editing
arm. The initial experiment uses up to 485 full-feedback-set evaluations to select
structured edits throughout the network. A separate 5,000-image selection set
chooses between the starting checkpoint and the results of the two completed
sweeps; it is not used to guide individual edit proposals. Freeze all candidates
before measuring the official 10,000-image test split.

Report starting accuracy, edited accuracy, final-reference accuracy, the remaining
gap in percentage points, and the fraction of the starting gap closed. Report each
of the three seeds and their mean. "Within 0.5 percentage points" is an observed
near-parity criterion; a stronger non-inferiority claim requires the paired
confidence interval's lower bound for edited-minus-final accuracy to be at least
−0.5 points. Accuracy parity does not imply identical predictions or weights.

This study also includes a separately labeled diagnostic: a supervised ridge
regression refit of the final layer, using the same feedback images and selecting
regularization on the selection set. It is ordinary data fitting, not evidence of
weight-space reasoning, even though its implementation requires no backpropagation.

This is a follow-up benchmark experiment, not a hidden hosted evaluation. The
official test benchmark was previously used in the initial experiment. This
study's edit schedule is fixed before its own test evaluation, and its candidates
are not retuned after that evaluation.
