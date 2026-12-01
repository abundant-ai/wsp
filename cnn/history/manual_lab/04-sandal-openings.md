Hypothesis 4, starting again from the original checkpoint: sandals mislabeled as
sneakers visibly contain openings between straps. Baseline conv1 channel 3 has
mostly negative weights and a positive bias, and its cached activations respond
to dark gaps. Build an enclosed-dark-region detector in inactive conv2 channel 0:
center darkness minus the average darkness of four neighbors, normalized by the
first-layer bias, followed by a -0.35 threshold and the existing ReLU/max pool.
Uniform exterior background should cancel; a dark opening surrounded by bright
straps should survive. Zero the old readout for this inactive channel. Add 1.5
times its responses in middle/lower shoe cells to sandal logits and subtract 0.5
times those responses from sneaker logits. No other output changes. These are
hand-specified geometric coefficients, not fitted parameters. Predict recovery of
some of the 14 sandal-to-sneaker failures, with a risk from patterned sneakers.
