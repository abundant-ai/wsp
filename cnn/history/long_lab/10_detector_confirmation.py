from lab import run,candidate
for name in ['c29-trouser-gap','c31-central-collar','c33-dress-center']:
    run(name+'.pt',name+'-confirm','confirm',hypothesis='Check the more plausible localized detector connections on the larger practice set.')
def gain(w):
    w['conv1.weight'][5]*=1.1;w['conv1.bias'][5]*=1.1
candidate('c34-filter5-gain','c17-filter-detail.pt',gain,
          'The norm-restoration control lost the detail benefit; test a 10% gain of filter 5 to separate activation strength from contrast structure.',__file__)
