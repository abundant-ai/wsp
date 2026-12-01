"""Neutral tensor inspection, explicit edits, GPU probes, and audit records."""
import hashlib
import json
from pathlib import Path
import torch
from model import load

torch.set_num_threads(4)
torch.set_grad_enabled(False)
LABELS = ['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
AXES = {'conv1.weight':['output_channel','input_channel','kernel_row','kernel_col'],
        'conv2.weight':['output_channel','input_channel','kernel_row','kernel_col'],
        'conv1.bias':['output_channel'],'conv2.bias':['output_channel'],
        'head.weight':['class','flattened_channel_row_col'],'head.bias':['class']}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


def check_budget(used, units):
    milestones=[25,50,100,200]
    if used+units>200: raise ValueError('200-batch budget exhausted')
    for m in milestones:
        if not Path(f'milestone-{m}.json').exists() and used+units>m:
            raise ValueError(f'Save milestone {m} before crossing it; used={used}, requested={units}')


def mark(milestone,checkpoint,reason):
    import shutil
    ledger=json.loads(Path('ledger.json').read_text())
    used=sum(r['batches'] for r in ledger)
    if milestone not in [25,50,100,200] or used!=milestone:
        raise ValueError('Milestone must be saved at its exact budget')
    path=Path(f'milestone-{milestone}.json')
    if path.exists():raise ValueError('Milestone immutable')
    output=f'milestone-{milestone}.pt';shutil.copyfile(checkpoint,output)
    write_json(path,{'budget':used,'candidate':checkpoint,'sha256':sha(output),'reason':reason,
                     'ledger_sha256':sha('ledger.json')})
    print(json.dumps({'milestone':milestone,'checkpoint':checkpoint,'sha256':sha(output)}))


def indices(split):
    if split=='all':return None
    if split=='screen':return torch.cat([torch.arange(200*c,200*c+50) for c in range(10)])
    if split=='confirm':return torch.cat([torch.arange(200*c+50,200*c+200) for c in range(10)])
    raise ValueError(split)


def run(checkpoint,name,split='screen',hypothesis='',intervention=None):
    result=probe(checkpoint,name,indices=indices(split),hypothesis=hypothesis,intervention=intervention)
    result['split']=split
    return result


def candidate(name,base,edit,hypothesis,source,split='screen'):
    with Patch(name,base=base,hypothesis=hypothesis,source=source) as weights:edit(weights)
    return run(name+'.pt',name+'-'+split,split,hypothesis=hypothesis)


def state(path='initial.pt'):
    return {k:v.clone() for k,v in load(path).state_dict().items()}


def describe(path='initial.pt'):
    return {k:{'shape':list(v.shape),'axes':AXES[k], 'dtype':str(v.dtype),
               'min':float(v.min()),'max':float(v.max()),'norm':float(v.norm())}
            for k,v in state(path).items()}


def connections(layer, channel):
    if layer == 'conv1' and 0 <= channel < 8:
        return {'incoming':f'conv1.weight[{channel}, :, :, :]',
                'bias':f'conv1.bias[{channel}]',
                'outgoing':f'conv2.weight[:, {channel}, :, :]'}
    if layer == 'conv2' and 0 <= channel < 16:
        return {'incoming':f'conv2.weight[{channel}, :, :, :]',
                'bias':f'conv2.bias[{channel}]',
                'outgoing':f'head.weight[:, {25*channel}:{25*(channel+1)}]',
                'spatial_index':'flat_index = channel*25 + row*5 + col; row,col in 0..4'}
    raise ValueError('Invalid layer/channel')


def patch_report(before, after):
    report={}
    for name, a in before.items():
        b=after[name]; mask=a!=b; idx=mask.nonzero()
        if mask.any():
            report[name]={'changed_values':int(mask.sum()),'delta_norm':float((b-a).norm()),
                          'max_abs_delta':float((b-a).abs().max()),
                          'indices':idx.tolist(),'before':a[mask].tolist(),'after':b[mask].tolist()}
    return report


class Patch:
    def __init__(self,name,base='initial.pt',hypothesis='',source=None):
        if not name.replace('-','').replace('_','').isalnum():
            raise ValueError('Simple candidate name required')
        self.name,self.base,self.hypothesis,self.source=name,base,hypothesis,source
        self.before=state(base); self.weights={k:v.clone() for k,v in self.before.items()}

    def __enter__(self):
        return self.weights

    def __exit__(self,typ,value,traceback):
        if typ is not None: return False
        path=Path(self.name+'.pt')
        if path.exists(): raise ValueError('Candidate already exists')
        for k,a in self.before.items():
            b=self.weights[k]
            if b.shape!=a.shape or b.dtype!=a.dtype or not torch.isfinite(b).all():
                raise ValueError('Invalid edit: '+k)
        if self.weights.keys()!=self.before.keys(): raise ValueError('Tensor keys changed')
        temp=path.with_suffix('.tmp'); torch.save(self.weights,temp); temp.replace(path)
        write_json(path.with_suffix('.patch.json'),{
            'base':self.base,'base_sha256':sha(self.base),'candidate_sha256':sha(path),
            'hypothesis':self.hypothesis,'source':self.source,
            'source_sha256':sha(self.source) if self.source else None,
            'changes':patch_report(self.before,self.weights)})


@torch.inference_mode()
def probe(checkpoint='initial.pt',name='baseline',indices=None,intervention=None,
          hypothesis='',data_path='practice.pt',confirmation=False):
    """One invocation runs one checkpoint/intervention. Every actual batch is charged."""
    if not torch.cuda.is_available(): raise RuntimeError('GPU required')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ledger_path=Path('ledger.json')
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    if any(row['name']==name for row in ledger): raise ValueError('Probe name already used')
    if Path('freeze.json').exists() and not confirmation: raise ValueError('Submission frozen')
    data=torch.load(data_path,weights_only=True)
    ids=torch.arange(len(data['y'])) if indices is None else torch.as_tensor(indices,dtype=torch.long)
    if not len(ids): raise ValueError('No examples')
    units=(len(ids)+511)//512; used=sum(r['batches'] for r in ledger)
    check_budget(used,units)
    record={'name':name,'checkpoint':str(checkpoint),'sha256':sha(checkpoint),
            'data_sha256':sha(data_path),'batches':units,'examples':len(ids),
            'intervention':intervention,'hypothesis':hypothesis,'status':'started',
            'indices':ids.tolist(),
            'gpu':torch.cuda.get_device_name(),'torch':torch.__version__}
    ledger.append(record);write_json(ledger_path,ledger)
    model=load(checkpoint).cuda(); outputs={'conv1':[],'conv2':[],'logits':[]}
    for batch in ids.split(512):
        x=data['x'][batch].cuda()
        a=torch.nn.functional.max_pool2d(torch.relu(model.conv1(x)),2)
        if intervention and intervention['layer']=='conv1':
            a[:,intervention['channel']] *= intervention.get('scale',0.)
        b=torch.nn.functional.max_pool2d(torch.relu(model.conv2(a)),2)
        if intervention and intervention['layer']=='conv2':
            b[:,intervention['channel']] *= intervention.get('scale',0.)
        z=model.head(b.flatten(1))
        for k,v in [('conv1',a),('conv2',b),('logits',z)]:outputs[k].append(v.cpu())
    outputs={k:torch.cat(v) for k,v in outputs.items()}
    y=data['y'][ids]; z=outputs['logits']; pred=z.argmax(1)
    outputs.update(y=y,pred=pred,indices=ids)
    result={'accuracy_pct':float((pred==y).double().mean()*100),
            'cross_entropy':float(torch.nn.functional.cross_entropy(z,y)),
            'confusion':torch.bincount(y*10+pred,minlength=100).view(10,10).tolist()}
    for layer in ('conv1','conv2'):
        a=outputs[layer]
        result[layer]={'mean':a.mean((0,2,3)).tolist(),'zero_fraction':(a==0).float().mean((0,2,3)).tolist(),
                       'class_means':[a[y==i].mean((0,2,3)).tolist() for i in range(10)]}
    Path('diagnostics').mkdir(exist_ok=True)
    torch.save(outputs,Path('diagnostics')/(name+'.pt'))
    write_json(Path('diagnostics')/(name+'.json'),result)
    record.update(status='complete',accuracy_pct=result['accuracy_pct']);write_json(ledger_path,ledger)
    print(json.dumps({'name':name,'accuracy_pct':result['accuracy_pct'],
                      'cross_entropy':result['cross_entropy'],'batches_used':used+units}))
    return result


def render_channel(checkpoint,probe_name,layer,channel,out_path):
    """Weights, top activations, inputs and maps; no diagnostic interpretation."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    w=state(checkpoint)[layer+'.weight'][channel]
    d=torch.load(Path('diagnostics')/(probe_name+'.pt'),weights_only=True)
    data=torch.load('practice.pt',weights_only=True)
    a=d[layer][:,channel]; top=a.flatten(1).amax(1).topk(min(8,len(a))).indices
    fig,axes=plt.subplots(3,8,figsize=(16,6))
    limit=float(w.abs().max()) or 1.
    for i,ax in enumerate(axes[0]):
        if i<len(w):
            im=ax.imshow(w[i],cmap='coolwarm',vmin=-limit,vmax=limit)
            ax.set_title(f'input {i}')
        ax.axis('off')
    fig.colorbar(im,ax=list(axes[0]),fraction=.02,label='weight')
    for col,idx in enumerate(top):
        source=d['indices'][idx]
        axes[1,col].imshow(data['x'][source,0],cmap='gray',vmin=0,vmax=1)
        axes[1,col].set_title(f'id {int(source)} y={int(d["y"][idx])} p={int(d["pred"][idx])}')
        axes[2,col].imshow(a[idx],cmap='magma',vmin=0,vmax=float(a.max()))
        axes[1,col].axis('off');axes[2,col].axis('off')
    fig.suptitle(f'{layer} channel {channel}: weights / strongest examples / pooled activations')
    fig.savefig(out_path,dpi=130);plt.close(fig)
