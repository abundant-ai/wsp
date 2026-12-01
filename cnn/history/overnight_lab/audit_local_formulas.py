"""Replay saved editor formulas on local CPU; preserve backed-up remote reports."""
import json,os,pathlib,runpy,sys
root=pathlib.Path(__file__).resolve().parents[1]
editor=root/'artifacts/overnight-run/editor'
assert (editor/'diagnostics/replay-inputs/i13-mean-b.pt').is_file()
sys.path.insert(0,str(editor));os.chdir(editor)
import lab
original_write=lab.write
def report_only(path,value):
    if str(path)!='diagnostics/weight-formula-audit.json':raise RuntimeError('Unexpected audit write: '+str(path))
    original_write(root/'overnight_lab/local-weight-formula-audit.json',value)
lab.write=report_only
runpy.run_path(str(root/'overnight_lab/programs/audit_weight_formulas.py'),run_name='__main__')
