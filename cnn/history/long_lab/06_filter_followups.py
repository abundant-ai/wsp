from lab import candidate,mark
mark(50,'c17-filter-detail.pt','Best practice-confirmation accuracy 83.8667%; filter-detail edit also improves the screen. 17 candidates tested.')
def detail(w,channels,amount):
    for c in channels:
        a=w['conv1.weight'][c].clone();w['conv1.weight'][c]=a+amount*(a-a.mean())
base='c02-shirt-strong.pt'
candidate('c18-detail-filter2',base,lambda w:detail(w,[2],.25),
          'Isolate the successful contrast edit to filter 2 to identify which component matters.',__file__)
candidate('c19-detail-filter5',base,lambda w:detail(w,[5],.25),
          'Isolate the successful contrast edit to filter 5.',__file__)
candidate('c20-detail-filter6',base,lambda w:detail(w,[6],.25),
          'Isolate the successful contrast edit to filter 6.',__file__)
candidate('c21-detail-strong',base,lambda w:detail(w,[2,5,6],.5),
          'One stronger predeclared dose tests whether the observed detail gain is still increasing.',__file__)
candidate('c22-detail-mild',base,lambda w:detail(w,[2,5,6],.1),
          'One weaker dose tests whether the .25 edit already over-amplifies texture.',__file__)
candidate('c23-edge-detail','c17-filter-detail.pt',lambda w:detail(w,[1,3,4,7],.15),
          'Extend a smaller contrast correction to edge-like filters, preserving their DC gains.',__file__)
def norm_preserve(w):
    for c in [2,5,6]:
        a=w['conv1.weight'][c].clone();b=a+.25*(a-a.mean());w['conv1.weight'][c]=b*a.norm()/b.norm()
candidate('c24-detail-norm-control',base,norm_preserve,
          'Control for increased kernel norm: retain the contrast direction but restore each original norm.',__file__)
