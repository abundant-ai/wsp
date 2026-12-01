from lab import *
it=Iteration(1,__file__)
print('LAYERS',json.dumps(it.describe()))
it.probe(tag='baseline',split='all',keep=True)
it.finish('initial.pt','Verified GPU inference, complete weight/layer visibility, uncapped harness, and first safe incumbent. No weight edits yet.')
