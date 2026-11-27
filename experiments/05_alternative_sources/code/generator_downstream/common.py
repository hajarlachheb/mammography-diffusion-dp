# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 7543204c441554b2da44e00b27337ffaac0b15364ba6517a1f228a77f26335bd
import csv
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WS = ROOT.parent.parent
PY = '$MDP_PYTHON'
DATA = Path('$MDP_DATA')
COMMIT = '20caed79441855870bae6f7efca1cac0ca8bac7e'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while b := f.read(1024 * 1024): h.update(b)
    return h.hexdigest()

def save(path, value, exclusive=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open('x') as f: json.dump(value, f, indent=2, default=str, allow_nan=False)
    else:
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')
        os.replace(tmp, path)

def csvwrite(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def readcsv(path): return list(csv.DictReader(Path(path).open()))

def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')

def status(stage, **extra):
    save(ROOT / 'STATUS.json', {'stage': stage, 'updated': now(), **extra})
    print(now(), stage, json.dumps(extra, default=str), flush=True)

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(r):
    random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch'].cpu())
    if r['cuda']: torch.cuda.set_rng_state_all([x.cpu() for x in r['cuda']])

def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def atomic_torch(path, value):
    tmp = Path(str(path) + '.tmp'); torch.save(value, tmp); os.replace(tmp, path)

def gpu(min_free=6500):
    while True:
        r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
        choices = [(int(x.split(',')[1]), int(x.split(',')[0])) for x in r.stdout.splitlines() if x.strip()]
        for free, index in sorted(choices, reverse=True):
            if free >= min_free: return index
        status('WAITING_GPU', required_free_MiB=min_free)
        time.sleep(30)

def run(cmd, logfile, gpu_index=None):
    env = {**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1'}
    if gpu_index is not None: env['CUDA_VISIBLE_DEVICES'] = str(gpu_index)
    with Path(logfile).open('a') as f:
        f.write('\nCOMMAND ' + json.dumps(cmd) + '\n'); f.flush()
        result = subprocess.run(cmd, cwd=WS, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError(f'Process exit {result.returncode}; see {logfile}')

def verify_frozen():
    freeze = json.loads((ROOT / 'SOURCE_FREEZE.json').read_text())
    for rel, digest in freeze['files'].items(): assert sha(ROOT / rel) == digest, f'Frozen source changed: {rel}'
    weight=Path('$TORCH_HOME/hub/checkpoints/swin_t-704ceda3.pth')
    assert sha(weight)==json.loads((ROOT/'checks/PREFLIGHT.json').read_text())['cached_swin_sha256']
    return freeze
