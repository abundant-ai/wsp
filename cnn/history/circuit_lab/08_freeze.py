from common import *
import shutil
guard();r=read('replication-results.json');early=read('compiled-path-results.json');early_context=read('relevant-context-results.json')['sets'];ranking=[]
for name in r['replication']['candidates']:
 discovery=(early if name in early['discovery']['candidates'] else early_context if name in early_context['discovery']['candidates'] else read('centered-candidate-results.json'))['discovery']['candidates'][name]
 stats=[discovery]+[r[sp]['candidates'][name] for sp in ['replication','diagnose','practice']]
 gain=sum(x['rescues']-x['regressions'] for x in stats);ranking.append({'name':name,'net_correct_all_development_plus_practice':gain,'total_n':sum(x['n'] for x in stats),'replication_gain_pp':r['replication']['candidates'][name]['gain_pp']})
ranking.sort(key=lambda x:x['net_correct_all_development_plus_practice'],reverse=True);chosen=ranking[0]['name'];assert chosen=='upper_middle_pair_margin'
p='candidates/'+chosen+'.pt';shutil.copyfile(p,'edited-cnn.pt');s=load(p);base=load('input/base.pt');m=load_model(p)
report={'unix':time.time(),'selected_challenger':chosen,'edited_checkpoint_sha256':sha('edited-cnn.pt'),'base_sha256':sha('input/base.pt'),'parameter_count':sum(v.numel() for v in s.values()),'changed_parameters':{k:int((s[k]!=base[k]).sum()) for k in s},'ranking':ranking,'candidate_count':len(list(pathlib.Path('candidates').glob('*.pt'))),'recommendation':'Retain starting CNN: all five finalists had negative net replication gains. Edited challenger is frozen for exploratory measurement, not adopted as an improvement.','selection_reason':'Among five finalists, greatest aggregate correct count over50000development+4000practice (+5/54000); no final evaluation accessed.','architecture_source_sha256':sha('model.py'),'sources':{p.name:sha(p) for p in pathlib.Path('.').glob('*.py')},'limitations':['Adaptive repeated development selection.','Final sets have been evaluated in earlier studies, so this is not a fresh blind test.','No evidence yet of a useful gain; epoch15 weights never accessed.']}
write('FREEZE.json',report);print(json.dumps(report),flush=True)
