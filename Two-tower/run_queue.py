"""Queue denoiser arms: at most MAX_PARALLEL at once, each started only when enough GPU memory is free.

Usage: python run_queue.py R1_last_velocity R2_last_x1 ...
Each arm runs preflight then --train with src/train_denoiser.py; status in logs/queue_<tag>_status.json.
"""
from pathlib import Path
from datetime import datetime
import os, sys, subprocess, json, fcntl, time

R = Path(__file__).resolve().parent; os.chdir(R)
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                  PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
MAX_PARALLEL = int(os.environ.get("MAX_PARALLEL", "2"))
MIN_FREE_BYTES = int(float(os.environ.get("MIN_FREE_GB", "12")) * 1024**3)
arms = sys.argv[1:]
assert arms, "name at least one arm"
tag = os.environ.get("QUEUE_TAG", arms[0])
logs = R / "logs"; logs.mkdir(exist_ok=True)
lock = (logs / f"queue_{tag}.lock").open("a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
status_path = logs / f"queue_{tag}_status.json"
assert not status_path.exists(), f"{status_path} exists; refusing duplicate queue"
for a in arms:
    assert (R / "configs" / f"{a}.yml").exists(), a
    assert not (R / "output" / a).exists(), f"output/{a} exists"
def now(): return datetime.now().astimezone().isoformat()
status = dict(status="running", pid=os.getpid(), started_at=now(), max_parallel=MAX_PARALLEL,
              arms={a: dict(status="queued") for a in arms})
def save():
    tmp = status_path.with_suffix(".tmp"); tmp.write_text(json.dumps(status, indent=2) + "\n"); tmp.replace(status_path)
save()
import torch
def free_bytes():
    try:
        return torch.cuda.mem_get_info()[0]
    except Exception:
        return 0
waiting = list(arms); running = {}; handles = {}
def launch(arm, stage):
    flag = "--preflight" if stage == "preflight" else "--train"
    log = (logs / f"{arm}_{stage}.log").open("x"); handles[arm] = log
    p = subprocess.Popen([sys.executable, "-u", "src/train_denoiser.py", "--config", str(R / "configs" / f"{arm}.yml"), flag],
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    running[arm] = p; status["arms"][arm].update(status=stage, pid=p.pid, **{f"{stage}_started_at": now()}); save()
last_launch = 0.0
while waiting or running:
    if waiting and len(running) < MAX_PARALLEL and time.time() - last_launch > 240 and free_bytes() > MIN_FREE_BYTES:
        launch(waiting.pop(0), "preflight"); last_launch = time.time()
    for arm, p in list(running.items()):
        code = p.poll()
        if code is None: continue
        handles.pop(arm).close(); del running[arm]; rec = status["arms"][arm]
        if rec["status"] == "preflight":
            rec["preflight_exit_code"] = code
            if code == 0:
                launch(arm, "training"); last_launch = time.time(); continue
        else:
            rec["training_exit_code"] = code
        rec.update(status="completed" if code == 0 else "failed", finished_at=now()); save()
    time.sleep(15)
status.update(status="completed" if all(r["status"] == "completed" for r in status["arms"].values()) else "failed", finished_at=now()); save()
