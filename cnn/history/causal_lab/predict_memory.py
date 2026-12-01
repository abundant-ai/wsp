"""Run the frozen conditional-memory prototype on a .pt file containing x images.

This adds retrieval to the CNN; it is not a weight-only CNN checkpoint.
Images must be float32 [N,1,28,28] in [0,1]. Query labels are not read.
"""
import argparse,pathlib,torch
from conditional_memory import ConditionalMemory
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--bank',required=True)
    p.add_argument('--images',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args();target=pathlib.Path(a.output)
    if target.exists():raise FileExistsError(target)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=torch.load(a.images,map_location='cpu',weights_only=True);x=data['x'] if isinstance(data,dict) else data
    assert x.dtype==torch.float32 and x.ndim==4 and tuple(x.shape[1:])==(1,28,28)
    assert torch.isfinite(x).all() and x.min()>=0 and x.max()<=1
    runtime=ConditionalMemory(a.checkpoint,a.bank,a.device);result=runtime.predict(x);torch.save(result,target)
    print(f"Saved {len(x)} predictions; {int(result['gate'].sum())} used the memory vote.")
if __name__=='__main__':main()
