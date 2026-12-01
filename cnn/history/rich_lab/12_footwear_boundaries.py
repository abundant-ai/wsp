"""Candidate 8: one small explicit boundary correction for the remaining footwear errors."""
from lab import Patch,probe
hypothesis=('Sandal and ankle-boot predictions have high precision (182/189 and 193/199), '
            'while sneakers attract 10 true sandals and 7 true boots, versus only 4 and 3 errors '
            'in the reverse directions. Add .25 to sandal and boot biases, retaining the '
            'shirt/dress edits. The amplitude is manually selected; no fitted calibration.')
with Patch('12-footwear-boundaries',base='07-dress-boundary.pt',hypothesis=hypothesis,source=__file__) as w:
    w['head.bias'][5] += .25
    w['head.bias'][9] += .25
probe('12-footwear-boundaries.pt',name='12-footwear-boundaries',hypothesis=hypothesis)
