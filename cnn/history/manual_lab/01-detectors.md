Hypothesis 1, recorded before evaluation: coats/shirts versus pullovers often differ
in a central vertical seam or opening. Baseline conv2 channels 0, 7, 14 and 15 are
zero on every practice example. Conv1 channel 4 is a positive luminance-like filter.
Use channels 0 and 7 to compute opposite-polarity vertical ridges from channel 4.
The spatial stencil is [-1/2, 1, -1/2], averaged vertically and normalized by the
first-layer filter's DC gain. A bias of -0.03 suppresses tiny contrasts. Set their
head columns to zero so this is an observational detector probe. Check central
versus lateral responses and whether the detector actually distinguishes the
confused classes before connecting it to logits. No parameter fitting or sweep.
