"""Plot audited frozen results; never open withheld results while editing."""
import json
import pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    required=[ROOT/'artifacts/overnight-run/editor/freeze.json',ROOT/'artifacts/overnight-run/editor/STOP_EDITING',ROOT/'results/overnight-run.json',ROOT/'overnight_lab/frozen-selection-audit.json',ROOT/'overnight_lab/frozen-audit.json',ROOT/'overnight_lab/frozen-editor-audit-summary.json']
    if any(not p.is_file() for p in required):raise RuntimeError('Frozen results and completed audits required before plotting')
    for p in required[-2:]:
        if json.loads(p.read_text())['errors']:raise RuntimeError('Audit has unresolved errors: '+str(p))
    result=json.loads(required[2].read_text());selection=json.loads(required[3].read_text())
    assert not selection['errors']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    initial={k:100*v['initial_correct']/v['n'] for k,v in selection['initial_to_current'].items()}
    current=dict(initial);xs=[0];ys={k:[0.] for k in initial}
    for row in selection['records']:
        if not row['retained']:
            current['confirmation']=row['confirmation_after'];current['development']=row['development_after']
            p=row['practice_paired'];c=row['confirmation_paired'];current['practice']=100*p['final_correct']/p['n'];current['screen']=100*(p['final_correct']-c['final_correct'])/(p['n']-c['n'])
        xs.append(row['iteration'])
        for k in initial:ys[k].append(current[k]-initial[k])
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.9),gridspec_kw={'width_ratios':[1.25,1]})
    specs=[('confirmation','Practice confirmation (3,000)','#0072B2'),('development','Development / original training (50,000)','#009E73'),('practice','All practice (4,000)','#D55E00'),('screen','Screen (1,000)','#777777')]
    for key,label,color in specs:axes[0].step(xs,ys[key],where='post',label=label,color=color,linewidth=1.8)
    axes[0].axhline(0,color='#bbbbbb',linewidth=.8);axes[0].set_xlabel('Closed model iteration');axes[0].set_ylabel('Accuracy change from epoch 3 (percentage points)');axes[0].set_title('Editor trajectory — reused adaptively');axes[0].legend(loc='best',fontsize=8,frameon=False);axes[0].grid(axis='y',alpha=.2)
    labels=[]
    for i,(key,label) in enumerate([('confirmation','Reserved confirmation'),('holdout','Reserved holdout'),('official_test','Official test')]):
        s=result['splits'][key];v=s['final'];lo,hi=v['ci95_pp'];gain=v['gain_pp']
        axes[1].errorbar(i,gain,yerr=[[gain-lo],[hi-gain]],fmt='o',capsize=5,color='#0072B2',markersize=6)
        labels.append(f'{label}\n(n={s["examples"]:,})')
    axes[1].axhline(0,color='#777777',linewidth=.9);axes[1].set_xticks(range(3),labels,fontsize=9);axes[1].set_ylabel('Frozen edit minus epoch 3 (percentage points)');axes[1].set_title('Single frozen evaluation, paired 95% bootstrap');axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('Eight-hour manual weight-editing study · seed 505',fontsize=14)
    fig.text(.01,.015,'Editor curves are descriptive, not selection-adjusted. Official test appeared in earlier studies. No checkpoint selection after freeze.',fontsize=8,color='#555555')
    fig.tight_layout(rect=[0,.06,1,.94])
    for suffix in ['png','svg']:fig.savefig(ROOT/f'results/overnight-run-summary.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    print('Wrote results/overnight-run-summary.png and .svg from audited frozen outputs.')
if __name__=='__main__':main()
