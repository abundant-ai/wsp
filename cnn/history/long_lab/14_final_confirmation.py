from lab import run
for name in ['c49-footwear-combined','c50-independent-boundaries','c51-strong-detail-lower-bias',
             'c52-edge-detail-mid-bias','c53-luminance-stage2','c54-dark-stage2','c55-filter-pair']:
    run(name+'.pt',name+'-confirm','confirm',hypothesis='Larger practice check of the final interaction and component-isolation hypotheses.')
