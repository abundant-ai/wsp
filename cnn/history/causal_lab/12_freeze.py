from common import *
import shutil
guard();verified=read('compiler-verification10.json');assert verified['passed'];prototype=read('packaged-memory11.json')
assert sha('memory-bank11.pt')==prototype['bank_sha256'];assert sha('conditional_memory.py')==prototype['runtime_sha256']
assert all(r['actual_forward_metrics']['gain_pp']<=0 for r in verified['candidates'].values())
shutil.copyfile('input/base.pt','weight-submission.pt')
record={'unix':time.time(),'weight_submission_sha256':sha('weight-submission.pt'),'weight_submission_unchanged':True,'weight_candidates_tested':len(verified['candidates']),'selection':'No compiled weight candidate improved diagnosis; retain the starting CNN. No final evaluation consulted.','prototype':{'bank_sha256':sha('memory-bank11.pt'),'runtime_sha256':sha('conditional_memory.py'),'model_source_sha256':sha('model.py'),'bank_examples':40000,'bank_bytes':pathlib.Path('memory-bank11.pt').stat().st_size,'rule':'CNN top-two margin<1;5 nearest centered-cosine reference features;replace prediction only with>=4 agreeing labels;exclude exact input hashes','valid_fixed_cnn_submission':False},'prototype_editing_metrics':prototype,'source_sha256':sha(__file__),'limitations':['Final datasets were evaluated in earlier studies.','Prototype uses additional labeled memory and computation.','No epoch15 weights were accessed.']}
write('FREEZE.json',record);print(json.dumps(record),flush=True)
