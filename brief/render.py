"""Render the blog briefing from data.json. Python + matplotlib + numpy only."""
import json,textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
HERE=Path(__file__).resolve().parent;D=json.loads((HERE/'data.json').read_text());F=HERE/'figures';F.mkdir(exist_ok=True)
BG='#F6F4EF';INK='#162C39';MUTED='#596B74';TEAL='#087F8C';GOLD='#C28A28';RED='#BB5348';BLUE='#4F78A8';GRAY='#9BA7AB';WHITE='#FFFFFF';PALE='#E4EEEC'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'text.color':INK,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.facecolor':BG,'figure.facecolor':BG,'svg.fonttype':'none','pdf.fonttype':42})
PDF=PdfPages(HERE/'weight-space-programming-visual-brief.pdf');INDEX=[]
def page(title,subtitle,section):
 fig=plt.figure(figsize=(16,9));fig.text(.055,.946,section.upper(),fontsize=11,color=TEAL,weight='bold');fig.text(.055,.892,title,fontsize=28,weight='bold');fig.text(.055,.844,subtitle,fontsize=13,color=MUTED)
 
 for item in fig.texts[1:]:
  fig.canvas.draw()
  while item.get_window_extent().width > fig.bbox.width*.90:
   item.set_fontsize(item.get_fontsize()-.5);fig.canvas.draw()
 ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off');return fig,ax
def text(ax,x,y,s,size=14,color=INK,weight='normal',ha='left',va='top'):
 return ax.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va=va,linespacing=1.45)
def box(ax,x,y,w,h,title,body='',color=TEAL,fill=WHITE,ts=17,bs=13):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.012',facecolor=fill,edgecolor=color,linewidth=1.3));text(ax,x+.016,y+h-.022,title,ts,color,'bold');text(ax,x+.016,y+h-.069,'\n'.join(textwrap.fill(line,width=max(18,int((w*1152-36)/(bs*.52)))) if line else '' for line in body.split('\n')),bs)
def arrow(ax,x1,y1,x2,y2,color=TEAL,style='-'):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=16,color=color,linewidth=1.8,linestyle=style))
def callout(ax,s,color=TEAL):
 ax.add_patch(FancyBboxPatch((.055,.115),.89,.085,boxstyle='round,pad=0.008',facecolor=PALE,edgecolor='none'));text(ax,.073,.172,s,14,color,va='center')
def finish(fig,name,caption,source):
 idx=len(INDEX)+1;fig.text(.055,.069,caption,fontsize=10,color=MUTED);fig.text(.055,.035,'SOURCE  '+source,fontsize=8.5,color=MUTED);fig.text(.945,.035,f'{idx:02d}',ha='right',fontsize=10,color=MUTED)
 fig.savefig(F/(name+'.png'),dpi=180,facecolor=BG);fig.savefig(F/(name+'.svg'),facecolor=BG);PDF.savefig(fig);INDEX.append({'number':idx,'file':name,'title':fig.texts[1].get_text(),'caption':caption,'source':source});plt.close(fig)
def chart(fig,rect):
 a=fig.add_axes(rect);a.set_axisbelow(True);a.grid(axis='x',color='#D9DFDC',lw=.7);return a

def barh(a,labels,values,colors,denom=None,xmax=100):
 y=np.arange(len(labels));a.barh(y,values,color=colors,height=.54);a.set_yticks(y,labels);a.invert_yaxis();a.set_xlim(0,xmax);a.set_xlabel('Accuracy (%)');
 for i,v in enumerate(values):
  label=f'{v:.1f}%'+(f'  ({round(v*denom/100)}/{denom})'if denom else '')
  a.text(v+.8,i,label,va='center',fontsize=12,weight='bold')

fig,ax=page('What did direct weight editing actually improve?','Our experiments, November 12–18, 2026 · visual source briefing prepared November 23','01 / The research arc')
for x,title,body,c in [(.055,'CNN classification','Fashion-MNIST · 5,258 weights\nEarly checkpoint → epoch-15 target\n\nSmall gains; a large gap remained.\nMore probes did not ensure parity.',BLUE),(.285,'Physical control','Car-ramp actor · 171,664 weights\nOne-shot edit from physical state\n\n100% on the nominal scene.\nA velocity perturbation broke it.',TEAL),(.515,'Qwen reasoning','Qwen3.5-0.8B · GSM8K → Gym\nRepair stalled answer generation\n\nLarge gains in thinking mode.\nThe old patch did not transfer well.',GOLD),(.745,'Gemma check','Gemma 3 1B IT · same task families\nFresh edits + unchanged control\n\nNo convincing broad gain.\nLonger-output result: no change.',RED)]:box(ax,x,.38,.20,.39,title,body,c,ts=18,bs=13)
text(ax,.065,.285,'Different successes imply different mechanisms',21,weight='bold');text(ax,.065,.24,'Calibration · a compiled controller · completion repair · additional memory as a separate control',15)
callout(ax,'The working question evolved from “can we reach parity?” to “which failure can an agent causally repair?”')
finish(fig,'01_research_arc','These are separate experiments, not a matched ranking of architectures or tasks.','results/overnight-run.json; mit-car-run.json; qwen-gsm8k.json; qwen-gym.json; gemma-mixed.json')

fig,ax=page('The working pipeline: inspect → intervene → verify','The common structure of the iterative studies; the car reproduction was a separate one-shot branch.','02 / Experiment design')
box(ax,.055,.52,.17,.25,'Starting material','Original checkpoint\nArchitecture + named axes\nLabeled development data',BLUE)
box(ax,.285,.52,.18,.25,'Inspect behavior','Forward samples + errors\nWeights + activations\nAblations / logit readouts',TEAL)
box(ax,.525,.52,.18,.25,'Author an edit','State a causal hypothesis\nWrite explicit tensor changes\nPreserve model architecture',TEAL)
box(ax,.765,.52,.18,.25,'Probe & select','Compare rescues / regressions\nCheck on development data\nKeep failed candidates',TEAL,bs=12)
for x1,x2 in [(.23,.28),(.47,.52),(.71,.76)]:arrow(ax,x1,.67,x2,.67)
arrow(ax,.85,.515,.85,.47);arrow(ax,.85,.47,.37,.47);arrow(ax,.37,.47,.37,.515);text(ax,.55,.50,'Revise the hypothesis',12,MUTED,ha='center')
box(ax,.055,.26,.35,.16,'Editing boundary','No SGD, numerical fitting or reference solution weights\nfor the agent-directed weight-only submissions.',BLUE,bs=12)
box(ax,.46,.26,.18,.16,'Freeze','Checkpoint + code hashes\nNo post-test reselection',GOLD,bs=12)
box(ax,.70,.26,.245,.16,'Evaluate & audit','Reserved examples + matched controls\nPaired changes, replay, cleanup',GOLD,bs=12)
arrow(ax,.85,.455,.55,.43,color=GOLD);arrow(ax,.65,.34,.695,.34,color=GOLD)
callout(ax,'Author-side training prepared CNN start/reference checkpoints. It was separate from the weight-editing process.')
finish(fig,'02_pipeline','Early search/refit controls and the later memory prototype had different permissions; they are labeled separately.','README.md; *_lab/PROTOCOL files; frozen result JSONs')

fig,ax=page('The CNN was small enough to inspect, but still hard to repair','28×28 grayscale Fashion-MNIST images · 10 clothing classes · 5,258 parameters','03 / Model and edit surface')
stages=[(.055,.14,'Image','1 × 28 × 28'),(.245,.18,'Conv 1 → 8','3×3 · ReLU · max pool'),(.475,.18,'Conv 8 → 16','3×3 · ReLU · max pool'),(.705,.24,'Linear 400 → 10','Class logits → prediction')]
for x,w,t,b in stages:box(ax,x,.61,w,.14,t,b,BLUE,bs=12)
for x1,x2 in [(.2,.24),(.43,.47),(.66,.70)]:arrow(ax,x1,.68,x2,.68)
box(ax,.055,.29,.27,.23,'Boundary edits','Shift class biases or gains.\nExample: dress +0.5, shirt +0.5.\nTwo changed scalars won the\n50-batch richer-tool run.',TEAL)
box(ax,.365,.29,.27,.23,'Feature edits','Reuse an inactive channel for\na sandal opening / seam detector.\nConnect it to selected classes.\nReadable does not imply useful.',GOLD)
box(ax,.675,.29,.27,.23,'Distributed edits','Project activation directions,\ncenter readout contributions,\ncoordinate filters and outputs.\nMany rescues also caused losses.',RED)
callout(ax,'A faithful implementation of a proposed feature is evidence about the computation—not yet evidence of better accuracy.')
finish(fig,'03_cnn_edit_surface','Architecture stayed fixed in weight-only arms. The memory-assisted system is shown separately.','experiment.py; manual_lab; rich_lab; feature_lab; circuit_lab')

fig,ax=page('Early-checkpoint edits recovered only a small part of the gap','Matched training trajectories · seeds 7, 19, 43 · official test means','04 / The first parity study')
a=chart(fig,[.10,.32,.82,.45]);a.grid(axis='y',color='#D9DFDC');a.grid(axis='x',visible=False)
p=D['parity'];epochs=[1,3,5];xs=np.arange(3);w=.22
series=[('Early checkpoint',GRAY,[next(z['early_accuracy_pct']for z in p if z['early_epoch']==e)for e in epochs]),('Structured search control',TEAL,[next(z['candidate_accuracy_pct']for z in p if z['early_epoch']==e and z['method']=='edited')for e in epochs]),('Supervised head refit',GOLD,[next(z['candidate_accuracy_pct']for z in p if z['early_epoch']==e and z['method']=='refit')for e in epochs])]
for j,(name,c,vals)in enumerate(series):
 bars=a.bar(xs+(j-1)*w,vals,w,color=c,label=name)
 for b,v in zip(bars,vals):a.text(b.get_x()+w/2,v+.6,f'{v:.2f}',ha='center',fontsize=11)
a.axhline(86.36,c=RED,ls='--',label='Epoch-15 reference: 86.36%');a.set_ylim(0,100);a.set_ylabel('Official test accuracy (%)');a.set_xticks(xs,['Epoch 1 start','Epoch 3 start','Epoch 5 start']);a.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=12)
callout(ax,'The ridge head refit is supervised fitting, not agent-directed WSP. The structured search was also a control.')
finish(fig,'04_cnn_parity','485 feedback evaluations per checkpoint in the structured-search arm; no reference weights or predictions used by either arm.','results/parity-study.json → summary; README.md → Earlier-checkpoint parity study')

fig,ax=page('CNN gains were small and inconsistent across follow-ups','Reserved-holdout differences with paired 95% bootstrap intervals; each row uses its own starting checkpoint.','05 / The CNN evidence')
rows=[r for r in D['cnn']if r['split']=='holdout'];a=chart(fig,[.30,.30,.48,.49]);a.axvline(0,color=INK,lw=1)
for i,r in enumerate(rows):
 c=RED if r['scope'].startswith('exploratory')else TEAL;lo,hi=r['ci'];a.errorbar(r['gain'],i,xerr=[[r['gain']-lo],[hi-r['gain']]],fmt='o',color=c,capsize=4,ms=7);a.text(1.58,i,f'{r["gain"]:+.2f} pp',va='center',fontsize=12)
a.set_yticks(range(len(rows)),[r['name']for r in rows]);a.invert_yaxis();a.set_xlim(-.65,1.5);a.set_xlabel('Accuracy change (percentage points)');text(ax,.30,.81,'Teal: earlier reserved holdouts   ·   Red: exploratory reuse',11,MUTED)
callout(ax,'The eight-hour run gained +0.70 pp on holdout, yet remained 3.20 pp below its epoch-15 reference.')
finish(fig,'05_cnn_gain_intervals','Intervals describe example uncertainty, not variation across agents or training seeds. Rows are not a budget ablation.','results/{manual-edit,rich-retry,long-run,iteration-run,overnight-run,feature-run,circuit-run,cnn-reproduction}.json')

fig,ax=page('More investigation did not create a smooth improvement curve','Two separate CNN runs; checkpoints were scored on final sets only after the run froze.','06 / Budgets and trajectories')
for rect,key,title in [([.08,.32,.39,.43],'long-run','200 forward batches'),([.57,.32,.36,.43],'iteration-run','50 investigation iterations')]:
 a=chart(fig,rect);a.set_title(title,loc='left',weight='bold');a.axhline(0,color=GRAY,lw=1)
 for split,label,c in [('holdout','Reserved holdout',TEAL),('official_test','Official test',GOLD)]:
  pts=D['trajectories'][key][split]['points'];xx=[0]+[int(k)for k in pts];yy=[0]+list(pts.values());a.plot(xx,yy,color=c,marker='o'if key=='long-run'else None,label=label,lw=2)
 a.set_ylim(-.6,1.0);a.set_xlabel('Forward batches'if key=='long-run'else 'Saved iteration');a.set_ylabel('Change from initial accuracy (pp)');a.legend(frameon=False,fontsize=11)
text(ax,.08,.25,'58 checkpoints · 100,000 image evaluations',13,MUTED);text(ax,.57,.25,'193 checkpoints · 974,001 image evaluations',13,MUTED)
callout(ax,'An iteration could contain diagnosis, controls and rejected edits. It was not necessarily an accepted weight change.')
finish(fig,'06_budget_trajectories','Different seeds, feedback sets and protocols prevent interpreting the two panels as a controlled compute-scaling comparison.','results/long-run.json → splits; iteration-run.json → splits; corresponding audit JSONs')

fig,ax=page('The overnight run: a measurable gain, far from parity','Seed 505 · 99 iterations · 77 candidate checkpoints · 4,753,030 editor image evaluations','07 / Where the CNN improvement came from')
a=chart(fig,[.21,.44,.64,.30]);barh(a,['Epoch-3 start','Frozen weight edit','Epoch-15 reference'],[83.2,83.9,87.1],[GRAY,TEAL,RED],xmax=100)
text(ax,.08,.375,'0.70 pp recovered',22,TEAL,'bold');text(ax,.39,.375,'3.20 pp still missing',22,RED,'bold');text(ax,.73,.375,'17.9% of gap closed',18,INK,'bold')
box(ax,.075,.225,.39,.10,'Mostly calibration in editor data','Bias-only stage: 306 of 327 net development rescues.',TEAL,ts=14,bs=11)
box(ax,.52,.225,.405,.10,'Plus explicit geometric computations','Concavity / neckline / forefoot readouts and filter symmetry.',BLUE,ts=14,bs=11)
callout(ax,'That contribution breakdown is sequential and measured on development data; it is not a held-out feature attribution.')
finish(fig,'07_overnight_gap','Holdout n=5,000; gain CI [+0.14,+1.26] pp. Hosting lasted 7.84 hours; editor probe elapsed time totaled about 290 seconds.','results/overnight-run.json; README.md → Eight-hour GPU study; overnight_lab/RESULT.txt')

fig,ax=page('The larger CNN gain came from additional inference memory','A useful diagnostic control—but it did not satisfy the fixed-architecture weight-edit objective.','08 / The important exception')
box(ax,.06,.58,.21,.16,'Existing CNN','Compute features + logits\nKeep weights unchanged',BLUE)
box(ax,.36,.58,.25,.16,'Conditional retrieval','If top-two logit margin < 1:\nquery 5 nearest feature vectors',GOLD,bs=12)
box(ax,.70,.58,.24,.16,'Prediction rule','If ≥4 neighbors agree:\nreplace the CNN prediction',GOLD,bs=12)
arrow(ax,.28,.66,.35,.66);arrow(ax,.62,.66,.69,.66)
box(ax,.36,.37,.25,.13,'Additional labeled memory','40,000 examples · 67.7 MB\nExact query duplicates excluded',GOLD,ts=15,bs=12);arrow(ax,.48,.51,.48,.57,GOLD)
text(ax,.08,.43,'Holdout',14,MUTED);text(ax,.08,.38,'83.90% → 85.56%',22,TEAL,'bold');text(ax,.08,.32,'+1.66 pp  [1.14, 2.20]',13)
text(ax,.70,.43,'Official test',14,MUTED);text(ax,.70,.38,'82.83% → 84.65%',22,TEAL,'bold');text(ax,.70,.32,'+1.82 pp  [1.43, 2.21]',13)
callout(ax,'Attempts to compress this decision rule into the original CNN failed. The valid weight-only submission stayed unchanged.')
finish(fig,'08_memory_control','Evaluation sets had been used previously. This is exploratory, and its added memory/compute prevents a like-for-like weight-only claim.','results/causal-run.json; causal_lab/RESULT.txt; causal_lab/conditional_memory.py')

fig,ax=page('The car reproduction worked—and exposed a transfer boundary','Success rate (%) · nominal scene n=1,024; each additional condition n=256','09 / Compiling a controller into weights')
evals=D['car']['evaluations'];conditions=list(evals);arms=['base','published_repair','neutral','published_prompt'];arr=np.array([[100*evals[c][a]['success']/evals[c][a]['episodes']for c in conditions]for a in arms])
a=fig.add_axes([.25,.36,.66,.39]);a.imshow(arr,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto');a.set_xticks(range(6),['Nominal','New action\nsampling seed','Position\n−0.10','Position\n+0.10','Velocity\n−0.20','Velocity\n+0.20']);a.set_yticks(range(4),['Original actor','Published repair control','Our neutral-prompt edit','Our published-prompt attempt']);a.tick_params(length=0)
for i in range(4):
 for j in range(6):a.text(j,i,f'{arr[i,j]:.1f}'if 0<arr[i,j]<1 else f'{arr[i,j]:.0f}',ha='center',va='center',color='white'if arr[i,j]>50 else INK,fontsize=17,weight='bold')
text(ax,.08,.265,'x-position + x-velocity',17,BLUE,'bold');text(ax,.39,.265,'8 reused hidden units',17,TEAL,'bold');text(ax,.70,.265,'Motor action logits',17,TEAL,'bold');arrow(ax,.32,.25,.38,.25);arrow(ax,.63,.25,.69,.25)
callout(ax,'The successful edit wrote a compact run-up controller. An initial leftward velocity caused it to skip the run-up.')
finish(fig,'09_car_transfer','One completion per prompt. Nominal episodes share one starting scene; this is not 1,024 distinct environments or a prompt-superiority test.','results/mit-car-run.json → verification.evaluations and controller; car_lab/RESULT.txt')

fig,ax=page('Qwen improved sharply—but the nonthinking control matters','GSM8K: fixed 256-question test subset · maximum 32,768 output tokens','10 / Completion repair')
keys=['base_thinking','edited_thinking','base_nonthinking'];labels=['Original thinking','Edited thinking','Original nonthinking'];cols=[GRAY,TEAL,GOLD]
a=chart(fig,[.23,.46,.66,.30]);barh(a,labels,[100*D['qwen']['arms'][k]['correct']/256 for k in keys],cols,256,xmax=65)
b=chart(fig,[.23,.25,.66,.14]);y=np.arange(3);cuts=[100*D['qwen']['arms'][k]['cut']/256 for k in keys];b.barh(y,cuts,color=cols,height=.5);b.set_yticks(y,labels,fontsize=11);b.invert_yaxis();b.set_xlim(0,100);b.set_xlabel('Responses reaching the token limit (%)',fontsize=12)
for i,v in enumerate(cuts):b.text(v+1,i,f'{v:.1f}%',va='center',fontsize=11)
callout(ax,'+13.67 pp versus original thinking; 53 rescues and 18 regressions. All 53 rescued originals had hit the token limit.')
finish(fig,'10_qwen_gsm8k','Nonthinking used different prescribed sampling settings, so it is a protocol control, not an isolated thinking-switch intervention.','results/qwen-gsm8k.json; saved sealed traces; qwen_lab/programs/RESULT.txt')

fig,ax=page('The successful Qwen edits targeted answer-generation behavior','No extra runtime model. Temporary diagnostic hooks were translated into existing weight tensors.','11 / What changed inside the network')
box(ax,.065,.49,.40,.28,'GSM8K: conditional MLP write','Layer 23 down-projection: D′ = D + u vᵀ\n\nv: direction active in late unfinished reasoning\nu: write toward the existing closing-token readout\n\n2,737,383 entries changed in one matrix.',TEAL,bs=13)
box(ax,.535,.49,.40,.28,'Reasoning Gym: tied embedding edit','Modify five existing token rows\n\nFour Wait/wait forms: suppress reconsideration\nClosing-thought token: encourage closure\n\n5,008 entries changed; input + output effects.',GOLD,bs=13)
box(ax,.065,.255,.40,.15,'Evidence used','Fit activations → matched-state interventions\n→ runtime controls → weight-only validation',TEAL,ts=16,bs=13)
box(ax,.535,.255,.40,.15,'What this did not establish','A new arithmetic algorithm, a general cube-state\nrepresentation, or automatic transfer to another model.',RED,ts=16,bs=13)
callout(ax,'The GSM8K edit was built from 32 fit questions and four successful closing traces. Its inferred mechanism is narrow.')
finish(fig,'11_qwen_mechanisms','Both patches used original-model weights and fit statistics, with no SGD, constrained solver, learned adapter or final inference hooks.','qwen_lab/programs/RESULT.txt; gym_lab/programs/RESULT.txt; frozen patch hashes in result JSONs')

fig,ax=page('A useful editing procedure did not make the old patch transferable','Reasoning Gym: 128 arithmetic + 128 cube questions · primary 8,192-token allowance','12 / New task, old patch, fresh edit')
keys=['base_thinking','legacy_thinking','edited_thinking','base_nonthinking'];labs=['Original\nthinking','Old GSM8K\npatch','Fresh Gym\nedit','Original\nnonthinking'];cols=[GRAY,RED,TEAL,GOLD]
a=chart(fig,[.10,.35,.46,.40]);x=np.arange(4);w=.34
for j,(task,label,c)in enumerate([('basic_arithmetic','Arithmetic',TEAL),('color_cube_rotation','Cube rotation',BLUE)]):
 vals=[100*D['gym']['8192']['arms'][k]['by_task'][task]['correct']/128 for k in keys];bars=a.bar(x+(j-.5)*w,vals,w,color=c,label=label)
 for z,v in zip(bars,vals):a.text(z.get_x()+w/2,v+1.5,f'{v:.1f}',ha='center',fontsize=11)
a.grid(axis='x',visible=False);a.grid(axis='y',color='#D9DFDC');a.set_ylim(0,100);a.set_xticks(x,labs,fontsize=11);a.set_ylabel('Accuracy (%)');a.legend(frameon=False,fontsize=11)
box(ax,.64,.57,.29,.19,'Overall primary accuracy','Original: 87/256\nOld patch: 76/256  (−4.30 pp)\nFresh edit: 104/256  (+6.64 pp)',TEAL,bs=14)
box(ax,.64,.32,.29,.18,'Longer-output subset','32,768 tokens · 64 questions\nOriginal: 28/64 → fresh edit: 36/64\nCube: 1/32 → 6/32 (still weak)',BLUE,bs=13)
callout(ax,'Fresh-edit rescues: 19 original cutoffs + 5 missing answers + 4 wrong answers; 11 regressions offset part of the gain.')
finish(fig,'12_gym_transfer','Fresh instances from two public generator families; not the full suite or proof that the task templates were unseen in pretraining.','results/qwen-gym.json → protocols; saved primary sealed traces; gym_lab/PROTOCOL.txt')

fig,ax=page('Gemma: the larger gain did not reappear','Nine fresh direct-edit candidates · selected before final evaluation · native Gemma 3 1B IT','13 / Cross-model check and numerical controls')
a=chart(fig,[.09,.40,.48,.36]);x=np.arange(3);w=.24;tasks=['gsm8k','basic_arithmetic','color_cube_rotation']
for j,(arm,label,c)in enumerate([('original','Original',GRAY),('noop','Unchanged control',BLUE),('edited','Edited',TEAL)]):
 vals=[100*D['gemma']['8192']['counts'][arm][t]['correct']/D['gemma']['8192']['counts'][arm][t]['n']for t in tasks];bars=a.bar(x+(j-1)*w,vals,w,color=c,label=label)
 for z,t in zip(bars,tasks):
  n=D['gemma']['8192']['counts'][arm][t]['correct'];a.text(z.get_x()+w/2,z.get_height()+1,f'{n}',ha='center',fontsize=11)
a.grid(axis='x',visible=False);a.grid(axis='y',color='#D9DFDC');a.set_ylim(0,80);a.set_xticks(x,['GSM8K\nn=255','Arithmetic\nn=127','Cube rotation\nn=128']);a.set_ylabel('Accuracy (%) · labels are correct counts');a.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,frameon=False,fontsize=10)
box(ax,.65,.55,.28,.21,'Main result','235/510 → 237/510\n+0.39 pp; 95% CI [−0.59,+1.37]\n\nUnchanged control: identical traces.',TEAL,bs=13)
box(ax,.65,.30,.28,.18,'Longer-output check','28,672 tokens · 96 questions\nOriginal / control / edited:\n41/96 in every arm.',BLUE,bs=14)
callout(ax,'All four changed cube cases used neither edited token. Batching/numerical variation is plausible; a semantic gain is unproven.')
finish(fig,'13_gemma_controls','Two setup-exposed items excluded. Only corrected single-BOS native inputs count; earlier duplicate-BOS runs are superseded.','results/gemma-mixed.json; gemma-mixed-audit.json; gemma-mixed-batch-audit.json')

fig,ax=page('What the blog can claim—and what remains unresolved','Keep the measured outcome, proposed mechanism and scope of generalization separate.','14 / An evidence map')
cols=[(.065,'Implemented change',BLUE),(.375,'Measured outcome',TEAL),(.685,'Limit of the evidence',RED)]
for x,t,c in cols:text(ax,x,.77,t,19,c,'bold')
rows=[('CNN calibration + features','Small gains; no epoch-15 parity','One-seed adaptive runs; reused tests'),('Car controller in existing units','Nominal 0% → 100% success','Fails the leftward-velocity variant'),('Qwen completion interventions','Higher task scores, fewer cutoffs','Not proof of new reasoning algorithms'),('Fresh Gemma weight edits','No convincing broad improvement','Nine candidates do not exhaust WSP'),('CNN + labeled feature memory','Larger classification improvement','Extra inference system; not weight-only')]
for i,(a,b,c)in enumerate(rows):
 y=.68-i*.085
 for x,s in zip([.065,.375,.685],[a,b,c]):text(ax,x,y,s,13)
 ax.plot([.065,.935],[y-.047,y-.047],color='#D8DFDA',lw=1)
text(ax,.065,.245,'A defensible narrative',15,weight='bold');text(ax,.34,.245,'Specific behaviors became editable; general improvement remains unresolved.',14)
callout(ax,'No SOTA claim. No controlled prompt-superiority claim. No inference that a few failed candidates make a task impossible.')
finish(fig,'14_claims_and_limits','Numbers in this brief come from saved frozen results. Mechanistic explanations are labeled interpretations where causality is incomplete.','All source hashes and numerical exports: data.json; complete experiment notes: NOTES.txt')
PDF.close();(HERE/'figure_index.json').write_text(json.dumps(INDEX,indent=2)+'\n');print('Rendered',len(INDEX),'figures and PDF.')
