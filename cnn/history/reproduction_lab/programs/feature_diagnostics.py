import torch
from lab import Iteration,state
from model import load
torch.set_printoptions(precision=3,linewidth=180,sci_mode=False)
it=Iteration(11,__file__)
r=it.probe(tag='feature_diagnostics',ids=range(4000),keep=True)
s=state(it.base);w=s['head.weight'];v=w-w.mean(0,keepdim=True)
print('CENTERED_HEAD_ROW_NORMS',v.norm(dim=1))
print('CENTERED_HEAD_COSINES',torch.nn.functional.normalize(v,dim=1)@torch.nn.functional.normalize(v,dim=1).T)
dc=s['conv1.weight'].sum((1,2,3))
print('CONV2_INTENSITY_KERNELS',(s['conv2.weight']*dc[None,:,None,None]).sum(1))
for c in range(10):
 mask=r['y']==c
 print('B_CLASS_MEAN',c,r['b'][mask].mean((0,2,3)))
print('B_ZERO_FRACTION',(r['b']==0).float().mean((0,2,3)))
m=load(it.base).cuda();a,b,z=m.activations(torch.zeros(1,1,28,28,device='cuda'))
print('BLANK_B',b[0,:,0,0].cpu())
from PIL import Image,ImageDraw
im=Image.new('RGB',(17*70,10*90),'white');draw=ImageDraw.Draw(im)
for c in range(10):
 x=it.data['x'][r['y']==c].mean(0)[0]
 im.paste(Image.fromarray((x*255).numpy().astype('uint8')).resize((70,70)),(0,c*90))
 draw.text((0,c*90+72),str(c),fill='black')
 for k in range(16):
  a=r['b'][r['y']==c,k].mean(0);a=a/a.max().clamp_min(0.01)
  im.paste(Image.fromarray((a*255).numpy().astype('uint8')).resize((70,70)),((k+1)*70,c*90))
  draw.text(((k+1)*70,c*90+72),str(k),fill='black')
im.save('diagnostics/class_features.png')
