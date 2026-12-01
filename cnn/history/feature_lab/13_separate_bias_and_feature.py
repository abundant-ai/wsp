from common import *
sets=data();s=load('input/base.pt');chosen=load('candidates/11-coat-plus-top-error.pt')
dw=chosen['head.weight']-s['head.weight'];db=chosen['head.bias']-s['head.bias'];mu=sets['derive']['h'].mean(0).cpu();shift=dw@mu+db
offset={k:v.clone() for k,v in s.items()};offset['head.bias']+=shift
evaluate('13-matched-mean-bias-control',offset,sets,
 'Mechanism control: apply only the unconditional mean-logit shift of the best distributed-feature edit. This checks whether its gain could be explained by ordinary class-bias calibration.',__file__)
centered={k:v.clone() for k,v in chosen.items()};centered['head.bias']-=shift
evaluate('13-centered-feature-only',centered,sets,
 'Complementary control: retain all sample-dependent numerical feature effects, but remove the unconditional mean-logit shift. Mean logits equal the base on derive data.',__file__)
write('decomposition13.json',{'mean_logit_shift':shift.tolist(),'weight_delta_rank':int(torch.linalg.matrix_rank(dw)),'max_mean_preservation_error':float((score(centered,sets['derive']).mean(0)-score(s,sets['derive']).mean(0)).abs().max())})
