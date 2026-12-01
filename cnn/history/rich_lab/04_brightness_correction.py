"""Candidate 2: use an observed brightness-related feature for a conditional correction."""
from lab import Patch,probe,connections
hypothesis=('Wrong shirts are brighter on average (foreground .617 vs .483 for correct shirts). '
            'Conv2 channel 12 tracks image mean brightness (r=.954); its average is 3.43 vs 2.84. '
            'Starting from the +.5 boundary edit, add .75*(mean(channel12)-3) to the shirt logit. '
            'The round constants are manually chosen, not fitted or swept. This may also hurt bright coats.')
print(connections('conv2',12))
with Patch('04-brightness-correction',base='02-shirt-boundary.pt',hypothesis=hypothesis,source=__file__) as w:
    w['head.weight'].view(10,16,5,5)[6,12] += .75/25
    w['head.bias'][6] -= .75*3
probe('04-brightness-correction.pt',name='04-brightness-correction',hypothesis=hypothesis)
