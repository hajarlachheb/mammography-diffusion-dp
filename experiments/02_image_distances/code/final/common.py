# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 4d975a77b1876669d041bb2b7935c79255debf80a1a3ddc60cbeed21b1a02d6d
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import sys,json,csv,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parents[1];OLD=OUT.parent/'midl_extended_image_metrics_20261116'
sys.path.insert(0,str(OLD/'scripts'))
import evaluate as accepted
GENS=accepted.GENS;NAMES=accepted.NAMES
def sha(p):return accepted.sha(p)
def dump(n,v):(OUT/n).write_text(json.dumps(v,indent=2))
def write(n,rr):
    with (OUT/n).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
def inputs():return {k:v for k,v in json.loads((OLD/'INPUTS.json').read_text()).items() if k!='bcdr'}
def plans(sizes=False):return [p for p in json.loads((OLD/'SHARED_SAMPLING_PLAN.json').read_text()) if p['scope']=='pooled' and (sizes or p['n']==400)]
def freeze():
    target=OUT/'PREVIOUS_ARTIFACT_HASHES.json'
    if target.exists():
        for r in json.loads(target.read_text()):assert sha(r['path'])==r['sha256'],r['path']
        return
    rr=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in OLD.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    dump(target.name,rr)
    expected={r['path']:r for r in accepted.rows(OLD/'INPUT_POOL_MANIFEST.csv')}
    counts={}
    for pool,pp in inputs().items():
        counts[pool]={}
        for p in pp:
            assert sha(p)==expected[p]['sha256'];label=Path(p).parent.name
            assert label==expected[p]['class'];counts[pool][label]=counts[pool].get(label,0)+1
        if pool in GENS:assert counts[pool]=={'is_benign_false':1500,'is_benign_true':1500}
    clean=accepted.ROOT/'analysis/clean_mcgan_comparison_20261114'
    cp=json.loads((clean/'synthetic/POOL_COMPLETE.json').read_text());tr=json.loads((clean/'generator/TRAIN_COMPLETE.json').read_text())
    assert tr['epochs']==1400 and sha(clean/'generator/epoch_1400.pt')==tr['sha256']==cp['checkpoint_sha256']
    original=json.loads((accepted.BASE/'SAMPLING_PLAN.json').read_text())['FID']['generator']
    for p in plans():assert p['real']==original[p['draw']]['real'] and p['other']==original[p['draw']]['other']
    dump('INPUT_VALIDATION.json',dict(counts=counts,all_input_hashes_match=True,clean_epoch=1400,checkpoint_sha256=cp['checkpoint_sha256'],accepted_indices_match=True))
    dump('SHARED_SAMPLING_PLAN.json',plans(True))
    dump('INPUTS.json',inputs())
if __name__=='__main__':freeze();print('PRESERVATION AND INPUT CHECKS PASSED',flush=True)
