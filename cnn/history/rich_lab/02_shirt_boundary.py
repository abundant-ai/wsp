"""Candidate 1: explicitly shift an underrepresented class boundary."""
from lab import Patch,probe
hypothesis=('Shirt recall is 31%, predicted only 98/2000 times versus 200 true cases. '
            'Median true-shirt margin is -0.456 logits while rival recalls are much higher. '
            'A hand-selected +0.5 shirt bias may recover borderline shirts without changing features. '
            'This is a class-boundary calibration edit, not a claim of a new detector.')
with Patch('02-shirt-boundary',hypothesis=hypothesis,source=__file__) as w:
    w['head.bias'][6] += .5
probe('02-shirt-boundary.pt',name='02-shirt-boundary',hypothesis=hypothesis)
