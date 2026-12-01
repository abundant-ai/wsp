"""Candidate 4: adjust a high-precision, underpredicted class boundary."""
from lab import Patch,probe
hypothesis=('After the shirt edit, dress has 154 correct predictions among 173 predicted dresses '
            '(89% precision), versus 200 true dresses. This is substantially cleaner than the '
            'competing apparel predictions. Add a manually selected .5 dress bias to recover '
            'borderline dresses. No parameter sweep or fit.')
with Patch('07-dress-boundary',base='02-shirt-boundary.pt',hypothesis=hypothesis,source=__file__) as w:
    w['head.bias'][3] += .5
probe('07-dress-boundary.pt',name='07-dress-boundary',hypothesis=hypothesis)
