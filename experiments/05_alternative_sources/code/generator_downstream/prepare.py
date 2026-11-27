# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 8187449147f87b5d15fe5f5db552fbed2e52cb6fb7e19e2438ff89426b275bfc
"""Isolated, fixed-LR downstream benchmark preparation; never reads test scores."""
import csv, json, hashlib, shutil, sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
WS=ROOT.parent.parent
OLD=WS/'analysis/clean_mcgan_comparison_20261114'
DATA=Path('$MDP_DATA')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return list(csv.DictReader(Path(p).open()))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def write(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 assert not (ROOT/'JOBS.json').exists(),'Preparation already exists'
 for d in ['scripts','provenance','logs','runs','mixed','checks']: (ROOT/d).mkdir(exist_ok=True)
 for name in ['common.py','classifier_hooks.py']:
  shutil.copy2(OLD/name,ROOT/name)
 for name in ['train_classifier.py','evaluate_classifier.py','accepted_r7.py']:
  shutil.copy2(OLD/'scripts'/name,ROOT/'scripts'/name)
 source=read(WS/'analysis/harmonized_generator_quality_20261114/INPUT_POOL_MANIFEST.csv')
 source=[r for r in source if r['pool'] in ['ccnet','sdxl','medfusion','pixart']]
 source += [dict(pool='clean_mcgan',**r) for r in read(OLD/'synthetic/POOL_MANIFEST.csv')]
 manifest=[]
 for r in source:
  assert sha(r['path'])==r['sha256'],r['path']
  manifest.append({k:r[k] for k in ['pool','class','path','sha256']})
 assert Counter(r['pool'] for r in manifest)==dict.fromkeys(['ccnet','sdxl','medfusion','pixart','clean_mcgan'],3000)
 for arm in ['ccnet','sdxl','medfusion','pixart','clean_mcgan']:
  assert Counter(r['class'] for r in manifest if r['pool']==arm)=={'is_benign_false':1500,'is_benign_true':1500}
 write(ROOT/'provenance/POOL_MANIFEST.csv',manifest)
 real=read(OLD/'provenance/REAL_COHORT_MANIFEST.csv')
 for r in real:assert sha(r['source_path'])==r['sha256']
 write(ROOT/'provenance/REAL_COHORT_MANIFEST.csv',real)
 train=[r for r in real if r['set']=='permitted_train1104'];assert len(train)==1104
 # Verify current historical comparator dataset membership by class and byte hash.
 expected=Counter((r['class'],r['sha256']) for r in train)
 assert Counter((p.parent.name,sha(p)) for p in (DATA/'clean_richard_stage1_v1/real_train').glob('*/*.png'))==expected
 expected.update((r['class'],r['sha256']) for r in manifest if r['pool']=='ccnet')
 assert Counter((p.parent.name,sha(p)) for p in (DATA/'clean_richard_stage1_v1/realsyn_train').glob('*/*.png'))==expected
 jobs=[]
 candidates=json.loads((OLD/'decisions/COMPARATOR_VALIDATION_DECISIONS.json').read_text())['selected_jobs']
 for j in candidates:
  if j['epsilon']!=1:continue
  assert j['lr']==.001 and sha(Path(j['output'])/'training_results.json')==j['training_sha256']
  jobs.append({**j,'arm':'ccnet' if j['arm']=='CCNET' else 'Real','reuse':True,'prediction_dir':j['output']})
 for seed in [42,43,44]:
  d=OLD/'runs'/f'CleanMCGAN_eps1_lr0.001_seed{seed}'
  assert (d/'training_results.json').exists()
  jobs.append(dict(arm='clean_mcgan',seed=seed,epsilon=1,lr=.001,output=str(d),reuse=True,prediction_dir=str(d/'selected')))
 for arm in ['sdxl','medfusion','pixart']:
  mixed=ROOT/'mixed'/arm
  for cls in ['is_benign_false','is_benign_true']:(mixed/cls).mkdir(parents=True,exist_ok=True)
  for r in train:
   target=mixed/r['class']/('real__'+Path(r['source_path']).name)
   target.symlink_to(r['source_path'])
  for r in manifest:
   if r['pool']==arm:(mixed/r['class']/('syn__'+Path(r['path']).name)).symlink_to(r['path'])
  assert len(list(mixed.glob('*/*.png')))==4104
  for seed in [42,43,44]:
   ident=f'{arm}_eps1_lr0.001_seed{seed}'
   jobs.append(dict(arm=arm,id=ident,seed=seed,epsilon=1,lr=.001,output=str(ROOT/'runs'/ident),reuse=False,data_path=str(mixed),prediction_dir=str(ROOT/'runs'/ident/'selected')))
 save(ROOT/'JOBS.json',jobs)
 save(ROOT/'PROTOCOL.json',dict(epsilon=1,delta=1e-4,lr=.001,seeds=[42,43,44],epochs=300,q=1/33,updates=9900,head='Linear(768,384),LeakyReLU(0.2),Linear(384,2)',synthetic_share=3000/4104,checkpoint_rule='max benign validation AUPRC within [0.75,1.05] epsilon; tie lower validation loss',bootstrap_draws=10000,bootstrap_seed=20261109,multiplicity='Bonferroni 98.75% intervals for four CC-NET contrasts per dataset and metric; 99.6875% sensitivity across all sixteen',test_selection=False,real_baseline_schedule='q=1/9,2700 updates; fixed epsilon and hyperparameters; separate comparator, not generator arm'))
 frozen={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'PROTOCOL.json',ROOT/'JOBS.json',ROOT/'provenance/POOL_MANIFEST.csv',ROOT/'provenance/REAL_COHORT_MANIFEST.csv',ROOT/'scripts/train_classifier.py',ROOT/'scripts/evaluate_classifier.py',ROOT/'common.py']}
 save(ROOT/'SOURCE_FREEZE.json',dict(files=frozen))
 print('Prepared',len(jobs),'jobs;',sum(not j['reuse'] for j in jobs),'new fits',flush=True)
if __name__=='__main__':main()
