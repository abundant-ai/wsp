"""Initial inspection; no weight changes or suggested diagnosis."""
import json
from lab import describe,probe,state
probe(name='baseline',hypothesis='Measure the starting model and cache its activations.')
print(json.dumps(describe(),indent=2))
s=state()
print('conv1 weights',s['conv1.weight'].tolist())
print('conv1 biases',s['conv1.bias'].tolist())
print('conv2 biases',s['conv2.bias'].tolist())
