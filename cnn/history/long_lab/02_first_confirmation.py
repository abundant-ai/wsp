from lab import run
for name in ['c01-shirt-half','c02-shirt-strong','c03-coat-down','c05-joint-boundaries']:
    run(name+'.pt',name+'-confirm','confirm',hypothesis='Check the manually selected boundary hypotheses on the separate 1500-example practice subset.')
