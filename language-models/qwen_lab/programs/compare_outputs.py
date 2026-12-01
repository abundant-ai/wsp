"""Local evidence reporting; only outputs from this editor's permitted runs."""
import gzip,json,sys
from pathlib import Path

def rows(path):
    out=[]
    for p in sorted(Path(path).glob('batch-*.json.gz')):
        out.extend(json.load(gzip.open(p,'rt')))
    return out

def main():
    base=rows(sys.argv[1]);b={x['id']:x for x in base}
    print('BASE',len(base),'correct',sum(x['correct'] for x in base),'answered',sum(x['answered'] for x in base),'cut',sum(x['cut'] for x in base),'loop',sum(x['loop_onset'] is not None for x in base))
    if len(sys.argv)<3:
        for i,x in enumerate(base):
            print(i,x['id'],'correct',x['correct'],'gold',x['gold'],'pred',x['prediction'],'tokens',x['tokens'],'cut',x['cut'],'loop',x['loop_onset'],'dup',x['dup_frac'])
            if not x['correct']:
                print('PROBLEM',x['problem']);print('START',x['text'][:600]);print('END',x['text'][-900:])
        return
    other=rows(sys.argv[2]);pairs=[(b[x['id']],x) for x in other if x['id'] in b]
    summary={'n':len(pairs),'base_correct':sum(x['correct'] for x,y in pairs),'edited_correct':sum(y['correct'] for x,y in pairs),'rescued':[y['id'] for x,y in pairs if not x['correct'] and y['correct']],'damaged':[y['id'] for x,y in pairs if x['correct'] and not y['correct']],'answered_base':sum(x['answered'] for x,y in pairs),'answered_edit':sum(y['answered'] for x,y in pairs),'cut_base':sum(x['cut'] for x,y in pairs),'cut_edit':sum(y['cut'] for x,y in pairs),'loops_base':sum(x['loop_onset'] is not None for x,y in pairs),'loops_edit':sum(y['loop_onset'] is not None for x,y in pairs)}
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
