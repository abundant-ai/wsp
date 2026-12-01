Hypothesis 2: connect the new ridge detectors only to coat versus pullover. Their
mean central lower-torso contrast is larger for coats; the image examples show
openings/seams that closed-front pullovers often lack. Lateral subtraction would
mostly measure the existing silhouette, so use the central column directly.
Define s as the average of the two detectors' summed activations over central
column rows 2,3,4. Add 12*(s-0.02) to coat and -6*(s-0.02) to pullover. The threshold
and gains are hand chosen: a 0.04 contrast above threshold contributes 0.48 coat
logits, enough to affect uncertain cases without replacing the original classifier.
Predict fewer mutual coat/pullover errors; inspect regressions in other classes.
