"""Observational contrasts for unfinished reasoning versus observed answer transitions."""
import json
from pathlib import Path
import torch
from lab import load_model,write
from aha.model import decoder_layers

def main():
    tok,m=load_model();layers=decoder_layers(m)
    obj=torch.load('cache/fit32_states.pt',weights_only=False);ss=obj['stats'];rr=obj['records']
    bad=[i for i,r in enumerate(rr) if r['cut']]
    good=[i for i,r in enumerate(rr) if r['correct'] and 'pre_end' in r['windows']]
    print('GROUPS',bad,good,flush=True)
    results=[];directions={}
    for l in range(len(layers)):
        def mean(indices,key):return torch.stack([ss[i][l][key] for i in indices]).mean(0)
        b=mean(bad,'late_h_mean');early=mean(bad,'early_h_mean');g=mean(good,'pre_end_h_mean')
        rms=mean(good,'pre_end_h_rms');d=b-g;dt=b-early
        D=layers[l].mlp.down_proj.weight.float().cpu()
        # Protect means from the start of reasoning and completed answers via an orthogonal projection.
        protected=torch.stack([ss[i][l]['early_h_mean'] for i in range(len(rr))]+[ss[i][l]['pre_end_h_mean'] for i in good]).T
        Q=torch.linalg.qr(protected,mode='reduced').Q
        v=b-Q@(Q.T@b);v=v/v.norm().clamp_min(1e-8)
        scores=d.abs()/(rms+0.1*rms.mean()).clamp_min(1e-4);top=scores.topk(6).indices
        rnorm=mean(bad,'late_r_rms').norm()
        report={'layer':l,'bad_good_h_diff':d.norm().item(),'late_early_h_diff':dt.norm().item(),'difference_cosine':torch.nn.functional.cosine_similarity(d,dt,dim=0).item(),'diff_write_relative_residual':((D@d).norm()/rnorm).item(),'protected_direction_bad_score':(b@v).item(),'protected_direction_write_norm':(D@v).norm().item(),'protected_write_relative_residual':((D@v).norm()*(b@v).abs()/rnorm).item(),'top':[{'j':int(j),'bad':b[j].item(),'pre_end':g[j].item(),'early':early[j].item(),'score':scores[j].item()} for j in top]}
        directions[l]={'v':v,'bad':b,'end':g,'early':early,'resid_bad':mean(bad,'late_r_mean'),'resid_end':mean(good,'pre_end_r_mean')}
        results.append(report);print(json.dumps(report),flush=True)
    torch.save(directions,'cache/unfinished_directions.pt');write('evidence/unfinished_contrasts.json',results)
if __name__=='__main__':main()
