from lab import *
it=Iteration(38,__file__);original=state('initial.pt')
# Restoring the originally unused channel's random readout is not the same as disconnecting the new feature.
def zero(s):s['head.weight'][:,350:375]=0
p=it.edit('seam-zero',zero,reason='Correct seam ablation: zero all outgoing connections, do not restore formerly inactive random readouts')
it.probe(p,tag='seam-zero',split='all')
for gain in [.5,1.5]:
 def edit(s,gain=gain):s['head.weight'].view(10,16,5,5)[6,14]*=gain
 p=it.edit('seam-gain-'+str(gain).replace('.','p'),edit,reason='Check local dose response of the retained fine-detail correction')
 it.probe(p,tag='gain-'+str(gain),split='all')
for gain in [.4,.6]:
 def edit(s,gain=gain):s['head.weight'][:,150:175]=original['head.weight'][:,150:175]*gain
 p=it.edit('six-'+str(gain).replace('.','p'),edit,reason='Check channel-six attenuation after later feature changes')
 it.probe(p,tag='six-'+str(gain),split='all')
it.finish(it.base,'Correct the seam ablation and check local component doses; prior random-readout restoration was not a clean ablation.')
