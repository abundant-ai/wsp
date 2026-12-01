"""Incremental editor-cache backup only; never freezes, evaluates or deletes."""
import json, os, pathlib, shlex, subprocess, time
from remote import ROOT, config, atomic_text

c=config();dest=ROOT/'artifacts/overnight-run/editor/cache';dest.mkdir(parents=True,exist_ok=True)
state=ROOT/'artifacts/overnight-run-control/cache-backup-state.json'
timeout=max(1,min(3600,int(c['editing_stop_unix']-time.time()-120)))
record={'started_unix':time.time(),'pid':os.getpid(),'timeout_seconds':timeout,'scope':'Completed editor activation caches only; independent watchdog remains finalization/cleanup owner.','status':'running'}
atomic_text(state,json.dumps(record,indent=2)+'\n')
transport=shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-i',c['key_path'],'-p',str(c['port'])])
command=['rsync','-az','--partial','--timeout=30','--info=stats2','-e',transport,c['host']+':'+c['remote_root']+'/artifacts/overnight-run/editor/cache/',str(dest)+'/']
try:
    with (ROOT/'overnight_lab/cache-backup-output.txt').open('w') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
    record.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished_unix=time.time())
except Exception as exc:
    record.update(status='failed',error=type(exc).__name__,finished_unix=time.time())
    raise
finally:
    atomic_text(state,json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
if record.get('returncode',1):raise SystemExit(record.get('returncode',1))
