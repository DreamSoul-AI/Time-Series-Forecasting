"""R0: re-run B_reference and last_residual from scratch with this directory src (two parallel arms)."""
from pathlib import Path
from datetime import datetime
import os, sys, subprocess, json, fcntl, time
R = Path(__file__).resolve().parent; os.chdir(R)
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                  PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
logs = R / "logs"; logs.mkdir(exist_ok=True)
lock = (logs / "r0.lock").open("a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
def now(): return datetime.now().astimezone().isoformat()
status_path = logs / "r0_status.json"
assert not status_path.exists(), "R0 already launched"
arms = ["R0_B_reference", "R0_last_residual"]
assert all(not (R / "output" / a).exists() for a in arms)
status = dict(status="running", pid=os.getpid(), started_at=now(), arms={a: dict(status="queued") for a in arms})
def save():
    tmp = logs / "r0_status.tmp"; tmp.write_text(json.dumps(status, indent=2) + "\n"); tmp.replace(status_path)
save()
running = {}; handles = {}
REF_TRAIN = "/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d30_tail/single_hh103_d30_train.csv"
for arm in arms:
    log = (logs / f"{arm}.log").open("x"); handles[arm] = log
    p = subprocess.Popen([sys.executable, "src/train.py", "--config", str(R / "configs" / f"{arm}.yml"),
                          "--output_dir", str(R / "output" / arm)],
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    running[arm] = p; status["arms"][arm].update(status="training", training_pid=p.pid, started_at=now()); save()
while running:
    for arm, p in list(running.items()):
        code = p.poll()
        if code is None: continue
        handles.pop(arm).close(); del running[arm]; rec = status["arms"][arm]
        if rec["status"] == "training":
            rec["training_exit_code"] = code
            if code == 0:
                out = R / "output" / arm; log = (logs / f"{arm}_score.log").open("x"); handles[arm] = log
                q = subprocess.Popen([sys.executable, "src/casas/evaluate.py", "--predictions", str(out / "best_model_test_predictions.csv"),
                                      "--reference-train", REF_TRAIN, "--output", str(out / "offline_score.json")],
                                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                running[arm] = q; rec.update(status="evaluating", evaluation_pid=q.pid); save(); continue
        else:
            rec["evaluation_exit_code"] = code
        rec.update(status="completed" if code == 0 else "failed", finished_at=now()); save()
    if running: time.sleep(10)
status.update(status="completed" if all(r["status"] == "completed" for r in status["arms"].values()) else "failed", finished_at=now()); save()
