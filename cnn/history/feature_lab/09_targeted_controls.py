from common import *
sets=data();s=load('input/base.pt')
r=load('directions08.pt')['4'];edit={k:v.clone() for k,v in s.items()};dw=-.25*r['v']/r['scale'];edit['head.weight'][4]+=dw;edit['head.bias'][4]-=dw@r['center']
evaluate('09-coat-error-direction',edit,sets,
 'Matched-confidence error direction has stable diagnostic bad/good means +.192/-.147 for coat. Test suppressing only its erroneous output drive at 0.25 RMS, analogous to08 but without forcing coat/shirt competition.',__file__)
shoe=add_pair(s,load('directions07.pt')['7-9'],.25)
evaluate('09-score-matched-shoe',shoe,sets,
 'The shoe numerical contrast remains +.353/-.339 SD on diagnosis after removing covariance with all existing logits. Earlier direct edits oversteered sandals; test this corrected direction at half the previous margin amplitude (0.25 RMS). Explicit adaptive scale change, not a sweep.',__file__)
