from lab import *
it=Iteration(12,__file__)
for direction in [-1,1]:
 for amount in [.125,.25]:
  def edit(s,direction=direction,amount=amount):
   w=s['head.weight'].view(10,16,5,5);ix=[0,2,3,4,6];h=w[ix].clone();q=F.pad(h,(0,0,1,1),mode='replicate');target=q[:,:,0:5] if direction==-1 else q[:,:,2:7];w[ix]=(1-amount)*h+amount*target
  p=it.edit(f'shift-{direction}-{amount}'.replace('.','p'),edit,reason='Test directional readout alignment suggested by asymmetric one-pixel vertical perturbations')
  it.probe(p,tag=f'{direction}-{amount}',split='all',cache='i01-baseline')
from PIL import Image,ImageDraw
base=diag('i01-baseline');image=Image.new('RGB',(8*90,4*110),'white');draw=ImageDraw.Draw(image)
for row,(truth,pred) in enumerate([(4,2),(6,0),(6,2),(7,9)]):
 ids=torch.where((base['y']==truth)&(base['z'].argmax(1)==pred))[0][:8]
 for col,i in enumerate(ids):
  arr=(it.data['x'][i,0].numpy()*255).astype('uint8');im=Image.fromarray(arr).resize((84,84));image.paste(im,(col*90,row*110));draw.text((col*90,row*110+85),f'{int(i)} {truth}->{pred}',fill='black')
image.save('error-grid.png')
it.finish(it.base,'Contrast edits failed confirmation; test spatial alignment directly and inspect recurring mistakes visually.')
