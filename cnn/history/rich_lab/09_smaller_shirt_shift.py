"""Candidate 6: one explicit smaller-strength check of the shirt boundary edit."""
from lab import Patch,probe
hypothesis=('The .5 shirt shift recovers 42 shirts but loses 30 previously correct examples. '
            'Test a single half-strength .25 shift, retaining the successful .5 dress correction. '
            'This is a manually chosen dose check, not an automated sweep.')
with Patch('09-smaller-shirt-shift',base='07-dress-boundary.pt',hypothesis=hypothesis,source=__file__) as w:
    w['head.bias'][6] -= .25
probe('09-smaller-shirt-shift.pt',name='09-smaller-shirt-shift',hypothesis=hypothesis)
