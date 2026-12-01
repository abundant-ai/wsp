from lab import run
for name in ['c11-top-rebalance','c12-pullover-rebalance','c14-channel11-reduce','c15-channel0-gain','c17-filter-detail']:
    run(name+'.pt',name+'-confirm','confirm',hypothesis='Test the selected second-stage hypotheses on the larger practice subset.')
