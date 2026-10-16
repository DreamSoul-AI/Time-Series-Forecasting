"""Sequential durable launcher: independent output directories, completion records."""
from pathlib import Path
from datetime import datetime
import os, sys, subprocess, json, hashlib, fcntl

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                  PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
logs=ROOT/'logs';logs.mkdir(exist_ok=True)
lock=(logs/'launcher.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def now():return datetime.now().astimezone().isoformat()
def save():
    tmp=logs/'run_status.tmp'
    tmp.write_text(json.dumps(status,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(logs/'run_status.json')
if (logs/'run_status.json').exists():
    raise RuntimeError('This experiment was already launched; refusing duplicate/restart')
manifest=json.loads((ROOT/'checks/preflight.json').read_text())
assert manifest['status']=='ready'
for name,expected in manifest['files'].items():
    h=hashlib.sha256()
    with Path(name).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    assert h.hexdigest()==expected,f'File changed after checks: {name}'
for arm in ['classification_gate','last_residual']:
    assert not (ROOT/'output'/arm).exists(),arm
import torch
assert torch.cuda.is_available()
status=dict(status='running',pid=os.getpid(),started_at=now(),
            execution='sequential',arms={a:dict(status='queued') for a in ['classification_gate','last_residual']})
save()
for arm in status['arms']:
    record=status['arms'][arm];record.update(status='training',started_at=now());save()
    out=ROOT/'output'/arm
    command=[sys.executable,'src/train.py','--config',str(ROOT/'configs'/f'{arm}.yml'),'--output_dir',str(out)]
    with (logs/f'{arm}.log').open('x') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=os.environ)
        record['training_pid']=process.pid;save()
        code=process.wait()
    record['training_exit_code']=code
    if code==0:
        record['status']='evaluating';save()
        with (logs/f'{arm}_score.log').open('x') as log:
            code=subprocess.call([sys.executable,'src/casas/evaluate.py','--predictions',
                str(out/'best_model_test_predictions.csv'),'--reference-train',
                '/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d30_tail/single_hh103_d30_train.csv',
                '--output',str(out/'offline_score.json')],stdout=log,stderr=subprocess.STDOUT)
        record['evaluation_exit_code']=code
    record.update(status='completed' if code==0 else 'failed',finished_at=now());save()
status.update(status='completed' if all(r['status']=='completed' for r in status['arms'].values()) else 'failed',
              finished_at=now())
save()
print(json.dumps(status,indent=2),flush=True)
sys.exit(0 if status['status']=='completed' else 1)
