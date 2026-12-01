"""Candidate 5: impose a mild low-pass prior on three luminance filters."""
from lab import Patch,probe
hypothesis=('Conv1 filters 0,2,6 have large positive DC gains but irregular individual coefficients. '
            'Move each 25% toward its uniform kernel, preserving the exact DC gain and bias. '
            'This tests whether early-checkpoint local filter irregularity harms useful shape evidence; '
            'it may instead erase texture. Start from the current shirt-only candidate to isolate it.')
with Patch('08-smooth-luminance',base='02-shirt-boundary.pt',hypothesis=hypothesis,source=__file__) as w:
    for c in [0,2,6]:
        v=w['conv1.weight'][c].clone()
        w['conv1.weight'][c]=.75*v+.25*v.mean()
probe('08-smooth-luminance.pt',name='08-smooth-luminance',hypothesis=hypothesis)
