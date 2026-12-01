The brightness hypothesis was not sufficiently supported: mean image brightness
is nearly equal for the coat/pullover error groups, so do not apply a global
brightness correction. The cached logit decomposition instead shows very large,
alternating top-row contributions to coat-versus-pullover decisions, and irregular
neighboring head weights. Hypothesis 3: the collar comparison is too sensitive to
horizontal position after pooling. Starting again from initial.pt, smooth only
the top two rows of the coat-minus-pullover readout with [0.25,0.5,0.25], using
replicated boundaries. Preserve their average readout exactly. This explicitly
reduces position sensitivity in the confusing comparison while leaving all other
class readouts and lower-body comparisons unchanged. One hand-selected strength,
no sweep. Predict fewer mutual coat/pullover errors.
