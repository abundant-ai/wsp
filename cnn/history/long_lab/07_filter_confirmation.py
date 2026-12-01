from lab import run
for name in ['c18-detail-filter2','c19-detail-filter5','c20-detail-filter6','c21-detail-strong','c22-detail-mild','c23-edge-detail','c24-detail-norm-control']:
    run(name+'.pt',name+'-confirm','confirm',hypothesis='Resolve small screening differences and the filter-isolation, strength, and norm controls on 1500 examples.')
