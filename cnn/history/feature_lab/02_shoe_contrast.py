from common import *
sets=data();s=load('input/base.pt');direction=load('directions01.pt')['7-9']
# Numerical boundary residual: orthogonal to the existing sneaker/boot margin.
# Half a logit RMS on the derivation boundary set is a chosen intervention scale,
# not a fitted coefficient. No candidate grid or automatic selection.
edited=add_pair(s,direction,.5)
evaluate('02-shoe-contrast',edited,sets,
 '7/9 boundary contrast persists in disjoint diagnosis (means +.477/-.446 SD). Add its residual direction to the margin at 0.5 logit RMS, split equally between the two class rows.',__file__)
# Negative-direction control uses the same edit magnitude, chosen before results.
evaluate('02-negative-control',add_pair(s,direction,-.5),sets,
 'Predeclared opposite-sign control for the same numerical feature.',__file__)
# Verify compiled weights reproduce the intended activation-dependent score patch.
ds=sets['diagnose'];z=score(s,ds);q=(ds['h']-direction['center'].cuda())@direction['v'].cuda()/direction['scale'].cuda()
z[:,7]+=.25*q;z[:,9]-=.25*q
actual=score(edited,ds)
write('equivalence02.json',{'max_logit_error':float((z-actual).abs().max()),'prediction_disagreements':int((z.argmax(1)!=actual.argmax(1)).sum())})
