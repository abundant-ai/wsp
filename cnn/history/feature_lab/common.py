import hashlib,json,time,pathlib,torch
import torch.nn.functional as F
torch.set_num_threads(4);torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
ROOT=pathlib.Path('.')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p,d):pathlib.Path(p).write_text(json.dumps(d,indent=2)+'\n')
def read(p):return json.loads(pathlib.Path(p).read_text())
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def guard():
    if pathlib.Path('FREEZE.json').exists():raise RuntimeError('Frozen')
    if time.time()>=read('runtime.json')['editing_stop_unix']:raise RuntimeError('Deadline')
def data():
    guard();assert torch.cuda.is_available()
    d=load('input/development-features.pt');p=load('input/practice-features.pt');s=load('input/split.pt')
    return {name:{k:v[ids].cuda() for k,v in d.items() if k in ['h','z','y','ids']} for name,ids in s.items()} | {'practice':{k:v.cuda() for k,v in p.items() if k in ['h','z','y','ids']}}
def metrics(z,y,base):
    a=base.argmax(1)==y;b=z.argmax(1)==y
    return {'n':len(y),'accuracy':float(b.float().mean()*100),'ce':float(F.cross_entropy(z,y)),
        'rescues':int((~a&b).sum()),'regressions':int((a&~b).sum()),
        'class_accuracy':[float(b[y==c].float().mean()*100) for c in range(10)]}
def score(s,d):return F.linear(d['h'],s['head.weight'].cuda(),s['head.bias'].cuda())
def evaluate(name,s,sets,reason,source):
    guard();path=pathlib.Path('candidates')/(name+'.pt');path.parent.mkdir(exist_ok=True)
    if path.exists():raise ValueError('Immutable candidate')
    original=load('input/base.pt')
    assert s.keys()==original.keys()
    for k in s:assert s[k].shape==original[k].shape and s[k].dtype==original[k].dtype and torch.isfinite(s[k]).all()
    torch.save(s,path)
    out={'name':name,'reason':reason,'source':source,'source_sha256':sha(source),'checkpoint_sha256':sha(path),'changed':{k:int((s[k]!=original[k]).sum()) for k in s},'metrics':{},'time_unix':time.time()}
    for key,d in sets.items():
        z=score(s,d);out['metrics'][key]=metrics(z,d['y'],d['z'])
        torch.save({'z':z.cpu(),'y':d['y'].cpu(),'ids':d['ids'].cpu()},pathlib.Path('candidates')/(name+'-'+key+'.pt'))
    write(path.with_suffix('.json'),out)
    print(json.dumps(out),flush=True)
    return out
def pair_direction(d,s,a,b,margin=2.):
    h=d['h'];z=score(s,d);y=d['y'];top=z.topk(2,dim=1).indices
    use=(((top[:,0]==a)&(top[:,1]==b))|((top[:,0]==b)&(top[:,1]==a)))&((z[:,a]-z[:,b]).abs()<margin)
    ha=h[use&(y==a)];hb=h[use&(y==b)]
    mu_a=ha.mean(0);mu_b=hb.mean(0);delta=mu_a-mu_b
    w=(s['head.weight'][a]-s['head.weight'][b]).cuda();w=w/w.norm()
    v=delta-w*torch.dot(delta,w);v=v/v.norm()
    center=(mu_a+mu_b)/2
    q=(h-center)@v;scale=q[use&((y==a)|(y==b))].std().clamp_min(1e-6)
    return {'a':a,'b':b,'v':v.cpu(),'center':center.cpu(),'scale':scale.cpu(),'counts':[len(ha),len(hb)],'delta_norm':float(delta.norm()),'orthogonal_fraction':float((delta-w*torch.dot(delta,w)).norm()/delta.norm()),'margin':margin}
def add_pair(s,direction,strength):
    s={k:v.clone() for k,v in s.items()};a=direction['a'];b=direction['b'];v=direction['v'];c=direction['center'];scale=direction['scale']
    w=strength*v/scale;offset=-torch.dot(w,c)
    s['head.weight'][a]+=w/2;s['head.weight'][b]-=w/2
    s['head.bias'][a]+=offset/2;s['head.bias'][b]-=offset/2
    return s
