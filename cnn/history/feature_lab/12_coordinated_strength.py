from common import *
sets=data();s=load('input/base.pt');r=load('directions08.pt')['4'];top=load('directions11.pt')['0'];pullover=load('directions11.pt')['2']
def suppress(base,r,strength):
    edit={k:v.clone() for k,v in base.items()};dw=-strength*r['v']/r['scale'];c=r['class'];edit['head.weight'][c]+=dw;edit['head.bias'][c]-=dw@r['center'];return edit
# Explicit adaptive scale test:09 improved all three splits; its reverse harmed
# all three. Double the intervention to test whether the effect saturates.
coat=suppress(s,r,.5)
evaluate('12-stronger-coat-error',coat,sets,
 '09 quarter-strength coat correction improved derive, diagnosis and practice; opposite-sign11 worsened each. Test one doubled-strength intervention to establish whether additional suppression helps or overcorrects.',__file__)
joint=load('candidates/11-coat-plus-top-error.pt');joint=suppress(joint,pullover,.25)
evaluate('12-joint-three-error-directions',joint,sets,
 'Coordinated three-class error correction. The pullover branch improved derivation/CE but reduced practice when added alone; test whether adding it to the top+coat branch repairs interactions. Intermediate regressions do not prohibit this branch.',__file__)
