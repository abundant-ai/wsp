from lab import run
names=['c35-shirt-midpoint','c36-shirt-half-detail','c37-trouser-boundary','c38-sandal-boundary',
       'c39-boot-boundary','c40-bag-boundary','c41-second-layer-detail','c42-second-layer-smooth',
       'c43-local-feature-detail','c44-neck-readout','c45-hem-readout','c46-dark-filter-detail',
       'c47-vertical-detail','c48-bright-gain']
for name in names:
    run(name+'.pt',name+'-confirm','confirm',hypothesis='Screen differences are mostly a few examples; resolve these explicitly authored late hypotheses on the larger practice subset.')
