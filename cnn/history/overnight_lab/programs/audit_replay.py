"""Replay saved candidate formulas against cached observations; never score a model."""
import contextlib,gc,io,traceback
import lab
from lab import *
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure

check_open()
real_iteration,real_write,real_save,real_figsave=lab.Iteration,lab.write,torch.save,Figure.savefig
records=[];selections=[];errors=[]
sources=sorted({read(p)['source'] for p in Path('.').glob('i*.pt.json')})

class Replay:
    def __init__(self,n,source):
        self.n=n;self.source=source;self.base='initial.pt' if n==1 else f'iter-{n-1:02}.pt'
        self.data=torch.load('practice.pt',weights_only=True);self.data_path='practice.pt'
        self.used=0;self.results={}
    def use_data(self,path):
        if Path(path).name not in ['practice.pt','development.pt']:raise ValueError('Non-editor dataset')
        self.data=torch.load(path,weights_only=True);self.data_path=path;return self
    def edit(self,name,fn,base=None,reason=''):
        base=base or self.base;p=f'i{self.n:02}-{name}.pt';meta=read(p+'.json')
        if sha(base)!=meta['base_hash'] or sha(self.source)!=meta['source_hash']:raise ValueError('Source/base changed')
        expected=state(p);actual=state(base);fn(actual)
        mismatch=[k for k in expected if not torch.equal(expected[k],actual[k])]
        records.append({'checkpoint':p,'hash':sha(p),'source_hash':sha(self.source),'bit_exact':not mismatch,'mismatching_tensors':mismatch})
        if mismatch:raise ValueError(f'Weight mismatch: {p}: {mismatch}')
        return p
    def probe(self,p=None,tag='probe',split='screen',ids=None,transform=None,intervention=None,cache=None,keep=False):
        name=f'i{self.n:02}-{tag}'
        out=cached(name) if keep else diag(name)
        if sha(p or self.base)!=sha(out['checkpoint']):raise ValueError('Probe checkpoint mismatch')
        self.results[name]=out;return out
    def finish(self,selected,interpretation):
        expected=read(f'iter-{self.n:02}.json')['selected']
        selections.append({'iteration':self.n,'selected':selected,'original':expected,'match':selected==expected})
        if selected!=expected:raise ValueError('Selection replay mismatch')

def blocked_save(*args,**kwargs):
    raise RuntimeError('Unexpected direct save in replay; extend audit explicitly')

try:
    lab.Iteration=Replay;lab.write=lambda *a,**k:None;torch.save=blocked_save;Figure.savefig=lambda *a,**k:None
    for source in sources:
        try:
            namespace={'__file__':source,'__name__':'__replay__'}
            with contextlib.redirect_stdout(io.StringIO()):exec(compile(Path(source).read_text(),source,'exec'),namespace)
            del namespace;gc.collect()
        except Exception as exc:
            errors.append({'source':source,'error':str(exc),'traceback':traceback.format_exc(limit=4)})
finally:
    lab.Iteration=real_iteration;lab.write=real_write;torch.save=real_save;Figure.savefig=real_figsave

report={'at_unix':time.time(),'candidate_sources':len(sources),'replayed_candidates':len(records),'expected_candidates':len(list(Path('.').glob('i*.pt.json'))),'new_model_forwards':0,'torch_version':torch.__version__,'records':records,'selections':selections,'errors':errors}
real_write('diagnostics/source-replay-audit.json',report)
print(json.dumps({k:v for k,v in report.items() if k not in ['records','selections']}))
if errors or len(records)!=report['expected_candidates']:raise RuntimeError('Replay audit incomplete or failed')
