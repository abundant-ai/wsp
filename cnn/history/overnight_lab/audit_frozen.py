"""Post-freeze consistency audit. No model execution, mutation of frozen artifacts, or cleanup.

The gate is checked before reading any author asset. Run --gate-only during editing.
Actual reports are written under overnight_lab, outside the immutable backup.
"""
import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
E = ROOT / 'artifacts/overnight-run/editor'
A = ROOT / 'artifacts/overnight-run/author'
C = ROOT / 'artifacts/overnight-run-control'

def digest(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(pathlib.Path(path).read_text())

def gate():
    required = [E/'freeze.json', E/'STOP_EDITING', ROOT/'results/overnight-run.json']
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    return {'ready': not missing, 'missing': missing, 'author_assets_read': False}

def main(gate_only=False):
    g = gate()
    if gate_only:
        print(json.dumps(g)); return 0
    if not g['ready']:
        print(json.dumps(g)); return 2
    # Imports/data access that could expose withheld information occur only below the gate.
    import numpy as np
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0, str(ROOT))
    from experiment import get_data

    errors = []
    checks = []
    def check(name, ok, detail=None):
        row = {'name': name, 'passed': bool(ok)}
        if detail is not None: row['detail'] = detail
        checks.append(row)
        if not ok: errors.append(row)
    def same_number(a, b):
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(same_number(v,b[k]) for k,v in a.items())
        if isinstance(a, list):
            return isinstance(b, list) and len(a)==len(b) and all(same_number(x,y) for x,y in zip(a,b))
        if isinstance(a, (int,float)):
            return isinstance(b, (int,float)) and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)
        return a==b
    source_snapshot=read(ROOT/'overnight_lab/finalization-source-manifest.json')
    check('pre-freeze execution-source snapshot has no mismatches',not source_snapshot['errors'])
    for name, expected in source_snapshot['remote_source_hashes'].items():
        check('local source matches pre-freeze remote snapshot '+name,digest(ROOT/name)==expected)
    freeze=read(E/'freeze.json'); result=read(ROOT/'results/overnight-run.json')
    protocol=read(A/'protocol.json'); control=read(C/'config.json'); ledger=read(E/'ledger.json')
    check('result embeds identical freeze', result['freeze']==freeze)
    check('result embeds identical protocol', result['protocol']==protocol)
    check('frozen ledger hash', digest(E/'ledger.json')==freeze['ledger_hash'])
    check('probe counts', freeze['probe_calls']==len(ledger))
    check('batch counts', freeze['batches']==sum(x['batches'] for x in ledger))
    check('image evaluation counts', freeze['examples']==sum(x['examples'] for x in ledger))
    check('candidate counts', freeze['candidate_count']==len(list(E.glob('i*.pt.json'))))
    check('all editor probes complete', all(x['status']=='complete' for x in ledger))
    check('freeze after full authorized editing window', freeze['frozen_unix']>=control['editing_stop_unix'])
    check('freeze before hard hosting stop', freeze['frozen_unix']<=control['hard_stop_unix'])
    for name, expected in freeze['checkpoint_hashes'].items():
        check('frozen checkpoint '+name, digest(E/name)==expected)
    for name, expected in freeze['source_hashes'].items():
        check('frozen source '+name, digest(E/name)==expected)
    chosen=freeze['selected']; selected=E/chosen['checkpoint']
    check('frozen incumbent hash', digest(selected)==chosen['hash'])
    check('saved incumbent agrees', read(E/'incumbent.json')==chosen)
    paths={'initial':E/'initial.pt','final':selected,'reference':A/'epoch-15.pt'}
    hashes={k:digest(p) for k,p in paths.items()}
    check('result model hashes', hashes==result['hashes'])
    check('evaluation lock', read(A/'evaluation-lock.json')==hashes)
    for relative, expected in protocol['sha256'].items():
        p=ROOT/'artifacts/overnight-run'/relative
        check('preparation asset '+relative, digest(p)==expected)
    check('reference epoch and seeds', protocol['early_epoch']==3 and protocol['final_epoch']==15 and protocol['seed']==505 and protocol['partition_seed']==5505)
    check('unrestricted iteration/forward caps', protocol['iteration_cap'] is None and protocol['forward_batch_cap'] is None)
    check('evaluation ran on allocated GPU', result['device']=='cuda')
    initial=torch.load(paths['initial'],weights_only=True); final=torch.load(paths['final'],weights_only=True)
    shapes={'conv1.weight':[8,1,3,3],'conv1.bias':[8],'conv2.weight':[16,8,3,3],'conv2.bias':[16],'head.weight':[10,400],'head.bias':[10]}
    check('fixed tensor keys', final.keys()==shapes.keys())
    for k, shape in shapes.items():
        check('fixed finite float32 tensor '+k, list(final[k].shape)==shape and final[k].dtype==torch.float32 and bool(torch.isfinite(final[k]).all()))
    check('5258 parameters', sum(x.numel() for x in final.values())==5258)
    changes={k:int((v!=final[k]).sum()) for k,v in initial.items()}
    check('reported tensor changes', changes==result['changes'])

    # Independently reconstruct the seeded source partition and compare actual saved pixels.
    train_x,train_y=get_data('train'); parts=torch.load(A/'partitions.pt',weights_only=True)
    rng=np.random.default_rng(5505); expected={k:[] for k in ['train','feedback','selection']}
    for label in range(10):
        group=rng.permutation(torch.where(train_y==label)[0].numpy())
        expected['feedback'].extend(group[:500]);expected['selection'].extend(group[500:1000]);expected['train'].extend(group[1000:])
    expected={k:torch.tensor(rng.permutation(v)) for k,v in expected.items()}
    for k in expected: check('seeded partition '+k,torch.equal(parts[k],expected[k]))
    discovery=[];confirmation=[]
    for label in range(10):
        group=parts['feedback'][train_y[parts['feedback']]==label]
        discovery.extend(group[:400].tolist());confirmation.extend(group[400:500].tolist())
    source_ids={'practice':torch.tensor(discovery),'development':parts['train'],'confirmation':torch.tensor(confirmation),'holdout':parts['selection']}
    data={};dataset_records={}
    for name, ids in source_ids.items():
        p=(E if name in ['practice','development'] else A)/(name+'.pt');d=torch.load(p,weights_only=True);data[name]=d
        check(name+' canonical source indices',torch.equal(d['source_indices'],ids))
        check(name+' exact source pixels',torch.equal(d['x'],train_x[ids]))
        check(name+' exact source labels',torch.equal(d['y'],train_y[ids]))
        check(name+' unique indices',len(ids.unique())==len(ids))
        dataset_records[name]={'n':len(ids),'hash':digest(p),'labels_per_class':torch.bincount(d['y'],minlength=10).tolist()}
    joined=torch.cat(list(source_ids.values()))
    check('four splits disjoint and cover original60000',torch.equal(joined.sort().values,torch.arange(60000)))
    test_x,test_y=get_data('test')
    def compare(a,b,y):
        aa=(a.argmax(1)==y).numpy();bb=(b.argmax(1)==y).numpy();fixed=int((~aa&bb).sum());lost=int((aa&~bb).sum());n=len(y)
        draws=np.random.default_rng(505).multinomial(n,[fixed/n,lost/n,1-(fixed+lost)/n],size=10000)
        return {'before_pct':float(aa.mean()*100),'after_pct':float(bb.mean()*100),'gain_pp':100*(fixed-lost)/n,'ci95_pp':np.quantile((draws[:,0]-draws[:,1])*100/n,[.025,.975]).tolist(),'fixed':fixed,'regressed':lost}
    prediction_records={}
    for name,y in [('confirmation',data['confirmation']['y']),('holdout',data['holdout']['y']),('official_test',test_y)]:
        p=A/(name+'-predictions.pt');pred=torch.load(p,weights_only=True);reported=result['splits'][name]
        check(name+' prediction labels',torch.equal(pred['y'],y))
        check(name+' sample count',reported['examples']==len(y))
        for model in ['initial','final','reference']:
            z=pred[model];check(name+' finite prediction shape '+model,list(z.shape)==[len(y),10] and bool(torch.isfinite(z).all()))
        actual={'examples':len(y),'initial_pct':float((pred['initial'].argmax(1)==y).double().mean()*100),'reference_pct':float((pred['reference'].argmax(1)==y).double().mean()*100),'final':compare(pred['initial'],pred['final'],y),'final_vs_reference':compare(pred['reference'],pred['final'],y)}
        check(name+' complete reported metrics and bootstrap',same_number(actual,reported))
        prediction_records[name]={'hash':digest(p),'recomputed':actual}

    # A read-only live listing proves absence; this auditor never deletes anything.
    lifecycle=read(C/'lifecycle.json') if (C/'lifecycle.json').exists() else {}
    check('watchdog lifecycle says deleted',lifecycle.get('deleted') is True and lifecycle.get('instance_uuid')==control['instance_uuid'])
    observed=None
    try:
        completed=subprocess.run(['tnr','status','--json'],capture_output=True,text=True,timeout=30,check=True)
        instances=json.loads(completed.stdout);observed={'at_unix':time.time(),'target_present':any(x.get('uuid')==control['instance_uuid'] for x in instances),'instance_count':len(instances)}
        check('target absent in fresh provider listing',not observed['target_present'])
    except Exception as exc:
        check('fresh provider listing available',False,type(exc).__name__+': '+str(exc))
    check('deletion verified by hard hosting stop',lifecycle.get('verified_unix',float('inf'))<=control['hard_stop_unix'])
    elapsed=(lifecycle.get('verified_unix',time.time())-control['created_unix'])
    report={'at_unix':time.time(),'source_hash':digest(pathlib.Path(__file__)),'scope':'Post-freeze local artifact consistency, exact seeded source partition/pixel mapping, saved-prediction metric/bootstrap reconstruction, model schema, frozen provenance and fresh provider absence. No model inference, author-weight analysis, edits, reselection, finalization or deletion. This checks consistency of stored predictions; it does not independently rerun inference. Official-test input image hashes were not recorded by the finalizer; local public-data hashes and matching labels are reported without claiming independent proof of remote inference inputs.','execution_source_snapshot_hash':digest(ROOT/'overnight_lab/finalization-source-manifest.json'),'freeze_hash':digest(E/'freeze.json'),'result_hash':digest(ROOT/'results/overnight-run.json'),'protocol_hash':digest(A/'protocol.json'),'model_hashes':hashes,'datasets':dataset_records,'raw_dataset_hashes':{p.name:digest(p) for p in (ROOT/'data').glob('*.gz')},'predictions':prediction_records,'tensor_changes':changes,'lifecycle':lifecycle,'provider_observation':observed,'hosting_elapsed_seconds_to_verified_deletion':elapsed,'estimated_hosting_usd':elapsed/3600*control['hourly_gpu_hosting_usd'],'checks':checks,'errors':errors}
    output=ROOT/'overnight_lab/frozen-audit.json';temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(output)
    print(json.dumps({k:report[k] for k in ['at_unix','scope','hosting_elapsed_seconds_to_verified_deletion','estimated_hosting_usd','errors']}))
    return int(bool(errors))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--gate-only',action='store_true');args=parser.parse_args()
    raise SystemExit(main(args.gate_only))
