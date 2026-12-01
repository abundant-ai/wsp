"""Author-only GPU preparation. Never prints reference weights or performance."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
from pathlib import Path
import shutil
import time
import torch
from experiment import SmallCNN, get_data, digest, write_json
from parity_study import partition
import numpy as np


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('This retry requires CUDA')
    root = Path('artifacts/overnight-run')
    author, editor = root/'author', root/'editor'
    if root.exists():
        raise RuntimeError('Use a fresh run directory')
    author.mkdir(parents=True); editor.mkdir()
    x, y = get_data('train')
    rng=np.random.default_rng(5505)
    ids={k:[] for k in ('train','feedback','selection')}
    for label in range(10):
        group=rng.permutation(torch.where(y==label)[0].numpy())
        ids['feedback'].extend(group[:500]);ids['selection'].extend(group[500:1000]);ids['train'].extend(group[1000:])
    ids={k:torch.tensor(rng.permutation(v)) for k,v in ids.items()}
    torch.save(ids, author/'partitions.pt')
    feedback = ids['feedback']
    discovery, confirmation = [], []
    for label in range(10):
        group = feedback[y[feedback] == label]
        discovery.extend(group[:400].tolist())
        confirmation.extend(group[400:500].tolist())
    for name, indices, dest in [('practice',discovery,editor),
                                ('confirmation',confirmation,author),
                                ('holdout',ids['selection'],author), ('development',ids['train'],editor)]:
        indices = torch.as_tensor(indices)
        torch.save({'x':x[indices], 'y':y[indices], 'source_indices':indices}, dest/f'{name}.pt')
    torch.manual_seed(505)
    model = SmallCNN().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    xt, yt = x[ids['train']].cuda(), y[ids['train']].cuda()
    started = time.monotonic()
    for epoch in range(1, 16):
        model.train()
        for batch in torch.randperm(len(xt)).split(256):
            batch = batch.cuda()
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(xt[batch]),yt[batch])
            loss.backward(); opt.step()
        if epoch in (3,15):
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(state, author/f'epoch-{epoch}.pt')
        print(json.dumps({'epoch_completed':epoch,'elapsed_seconds':round(time.monotonic()-started,1)}),flush=True)
    shutil.copyfile(author/'epoch-3.pt',editor/'initial.pt')
    write_json(author/'protocol.json',{
        'seed':505, 'partition_seed':5505,'early_epoch':3,'final_epoch':15,'training_examples':50000,
        'practice_examples':4000,'confirmation_examples':1000,'holdout_examples':5000,
        'iteration_cap':None,'forward_batch_cap':None,'batch_size':512,'development_examples':50000,
        'training':'Adam lr=.001 batch=256; fixed epochs; no checkpoint selection',
        'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
        'cuda':torch.version.cuda,'training_seconds':time.monotonic()-started,
        'sha256':{str(p.relative_to(root)):digest(p) for p in root.rglob('*.pt')},
        'limitations':['Same assistant retains previous experiment context.',
                       'Public benchmark previously evaluated; only new reference weights withheld.']})
    print('Preparation complete; reference accuracy remains unmeasured.',flush=True)


if __name__ == '__main__':
    main()
