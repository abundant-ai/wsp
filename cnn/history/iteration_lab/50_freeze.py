from lab import *
it=Iteration(50,__file__)
for split in ['screen','confirm']:
 a=it.probe('initial.pt',tag=split+'-initial',split=split)
 b=it.probe(tag=split+'-final',split=split);print('PAIRED',split,paired(a,b))
it.finish(it.base,'Freeze the practice-selected final checkpoint; all future held-out measurements are reporting only, with no reselection.')
ledger=read('ledger.json');records={str(i):read(f'iter-{i:02}.json') for i in range(1,51)}
for i,r in records.items():
 assert r['hash']==sha(f'iter-{int(i):02}.pt')
 assert r['batches']==sum(x['batches'] for x in ledger if x['iteration']==int(i))<=100
assert all(x['status']=='complete' for x in ledger)
shutil.copyfile('iter-50.pt','final.pt')
write('freeze.json',{'checkpoint':'final.pt','hash':sha('final.pt'),'iterations':records,'batches':sum(x['batches'] for x in ledger),'examples':sum(x['examples'] for x in ledger),'probe_calls':len(ledger),'candidates':len(list(Path('.').glob('i*.pt.json'))),'ledger_hash':sha('ledger.json'),'sources':{p.name:sha(p) for p in sorted(Path('.').glob('*.py'))},'decision':'Final choice fixed before accessing author evaluation or reference weights.'})
print('FROZEN', {k:v for k,v in read('freeze.json').items() if k not in ['iterations','sources']})
