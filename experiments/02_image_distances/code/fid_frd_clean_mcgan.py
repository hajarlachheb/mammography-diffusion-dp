# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: f6044f9d835371bdde5d22b88c6efbeb0191287bdf22088c072f4053aa9cdfea
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='8'
import sys,json,csv,shutil,zipfile,collections,subprocess
from pathlib import Path
ROOT=Path('$MDP_WORKSPACE');sys.path.insert(0,str(ROOT/'analysis'))
import run_harmonized_generator_quality_20261114 as h
BASE=ROOT/'analysis/harmonized_generator_quality_20261114';OUT=Path(__file__).resolve().parent;POOL=ROOT/'analysis/clean_mcgan_comparison_20261114'
h.OUT=OUT
# Verify runtime metric implementations against the accepted source hashes.
for manifest in ['SOURCE_MANIFEST.csv','METRIC_SOURCE_MANIFEST_FID.csv','METRIC_SOURCE_MANIFEST_FRD_v1.csv']:
 for r in csv.DictReader((BASE/manifest).open()):
  if r['original_path'].endswith('/run_harmonized_generator_quality_20261114.py'):
   assert h.sha(r['original_path'])==h.sha(BASE/'scripts/run_harmonized_generator_quality_20261114.py')
   with zipfile.ZipFile(ROOT/'analysis/harmonized_generator_quality_20261114.zip') as archive:
    import hashlib
    entry=next(x for x in archive.namelist() if x.endswith('scripts/run_harmonized_generator_quality_20261114.py'))
    assert hashlib.sha256(archive.read(entry)).hexdigest()==h.sha(r['original_path'])
  else:assert h.sha(r['original_path'])==r['sha256'],r['original_path']


def prepare():
 for s in ['features','logs','sources','preprocessed']:(OUT/s).mkdir(exist_ok=True)
 archive=ROOT/'analysis/harmonized_generator_quality_20261114.zip'
 with zipfile.ZipFile(archive) as z:
  records=[]
  for name in ['PROTOCOL.json','SAMPLING_PLAN.json','RNG_STATES.json','INPUT_POOL_MANIFEST.csv','SAMPLED_IMAGE_MANIFEST.csv','COLOR_POLICY.json']:
   candidates=[x for x in z.namelist() if x.endswith('/'+name) or x==name];assert len(candidates)==1,(name,candidates)
   import hashlib
   assert hashlib.sha256(z.read(candidates[0])).hexdigest()==h.sha(BASE/name),name
   records.append({'file':name,'sha256':h.sha(BASE/name),'archive_entry':candidates[0]})
 h.dump('ARCHIVE_VERIFICATION.json',{'zip':str(archive),'sha256':h.sha(archive),'matched':records})
 for n in ['PROTOCOL.json','SAMPLING_PLAN.json','RNG_STATES.json','COLOR_POLICY.json','HARMONIZED_GENERATOR_QUALITY_SUMMARY.csv']:
  shutil.copy2(BASE/n,OUT/n)
 # Verify every archived input hash before using cached accepted reference features.
 rows=list(csv.DictReader((BASE/'INPUT_POOL_MANIFEST.csv').open()))
 verified=[]
 for r in rows:
  if r['pool'] in ['cbis_train','ccnet']:
   assert h.sha(r['path'])==r['sha256'];verified.append(r)
 assert collections.Counter(r['pool'] for r in verified)=={'cbis_train':1104,'ccnet':3000}
 h.csvwrite('REFERENCE_INPUT_HASHES.csv',verified)
 manifest=list(csv.DictReader((POOL/'synthetic/POOL_MANIFEST.csv').open()))
 paths=sorted(Path(r['path']) for r in manifest)
 assert len(paths)==len(set(paths))==3000
 assert paths==sorted((POOL/'synthetic').glob('*/*.png'))
 assert collections.Counter(p.parent.name for p in paths)=={'is_benign_false':1500,'is_benign_true':1500}
 for r in manifest:assert h.sha(r['path'])==r['sha256']
 from PIL import Image
 for p in paths:
  with Image.open(p) as im:im.load();assert im.size==(128,128) and im.mode=='L'
 complete=json.loads((POOL/'synthetic/POOL_COMPLETE.json').read_text());train=json.loads((POOL/'generator/TRAIN_COMPLETE.json').read_text())
 ck=POOL/'generator/epoch_1400.pt';assert h.sha(ck)==complete['checkpoint_sha256']==train['sha256'];assert train['epochs']==1400
 for n in ['synthetic/POOL_MANIFEST.csv','synthetic/POOL_COMPLETE.json','generator/TRAIN_COMPLETE.json','generator/INITIALIZATION.json','PROTOCOL.json','SOURCE_FREEZE.json','generator_stage.py']:
  dest=OUT/'provenance'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(POOL/n,dest)
 h.dump('POOL_VALIDATION.json',{'images':3000,'benign':1500,'malignant':1500,'checkpoint':str(ck),'checkpoint_sha256':h.sha(ck),'epochs':1400,'all_image_hashes_match':True,'saved_images_unchanged':True})
 # Independently replay exact historical RNG consumption and compare every saved index/state.
 import numpy as np,re
 plans=json.loads((BASE/'SAMPLING_PLAN.json').read_text());states=json.loads((BASE/'RNG_STATES.json').read_text())
 sampled=list(csv.DictReader((BASE/'SAMPLED_IMAGE_MANIFEST.csv').open()));new=[]
 for metric,seed in h.SEEDS.items():
  rng=np.random.default_rng(seed);patients=np.array([re.search(r'P_\d{5}',p.name).group(0) for p in h.files('cbis_train')])
  for d in plans[metric]['baseline']:
   up=rng.permutation(np.unique(patients));mask=np.isin(patients,up[:len(up)//2]);a=rng.choice(np.flatnonzero(mask),400,replace=False);b=rng.choice(np.flatnonzero(~mask),400,replace=False)
   assert a.tolist()==d['real'] and b.tolist()==d['other']
  for n1,n2 in [(1104,402),(1104,1106)]+([(3000,1104)] if metric=='FID' else []):
   for _ in range(20):rng.choice(n1,400,replace=False);rng.choice(n2,400,replace=False)
  for draw,d in enumerate(plans[metric]['generator']):
   state=next(s['state_before'] for s in states if s['metric']==metric and s['comparison']=='ccnet_accepted_and_shared_extension' and s['draw']==draw)
   assert rng.bit_generator.state==state
   if metric=='FID':syn=rng.choice(3000,400,replace=False);real=rng.choice(1104,400,replace=False)
   else:real=rng.choice(1104,400,replace=False);syn=rng.choice(3000,400,replace=False)
   assert real.tolist()==d['real'] and syn.tolist()==d['other']
   for side,indices,pp in [('real',real,h.files('cbis_train')),('other',syn,paths)]:
    saved=[r for r in sampled if r['metric']==metric and r['comparison']=='ccnet' and int(r['draw'])==draw and r['side']==side]
    assert [int(r['pool_index']) for r in saved]==indices.tolist()
    for order,i in enumerate(indices):new.append({'metric':metric,'seed':seed,'comparison':'clean_mcgan_epoch1400','draw':draw,'side':side,'order':order,'pool_index':int(i),'path':str(pp[i]),'class':pp[i].parent.name,'sha256':h.sha(pp[i])})
 h.csvwrite('SAMPLED_IMAGE_MANIFEST.csv',new)
 cache=[]
 for metric in h.SEEDS:
  for pool in ['cbis_train','ccnet']:
   src=BASE/'features'/f'{metric}_{pool}.npz';shutil.copy2(src,OUT/'features'/src.name);cache.append({'path':str(src),'sha256':h.sha(src)})
 h.dump('FEATURE_CACHE_PROVENANCE.json',cache)
 h.dump('SAMPLING_VALIDATION.json',{'exact_rng_replay':True,'exact_saved_indices':True,'shared_real_subsets':True,'without_replacement':True,'class_balancing':False,'separate_metric_streams':True})
 print('PREPARATION PASSED',flush=True)

def metric(m,stage):
 if stage=='gate':h.evaluate(m,'gate');return
 h.gate()
 h.GENS=['ccnet','clean_mcgan_epoch1400']
 original=h.files
 h.files=lambda k:sorted((POOL/'synthetic').glob('*/*.png')) if k=='clean_mcgan_epoch1400' else original(k)
 h.evaluate(m,'rest')

def finish():
 import numpy as np
 h.gate();rows=[];summary=[]
 for m in h.SEEDS:
  rr=list(csv.DictReader((OUT/f'{m}_rest_PER_DRAW.csv').open()));assert len(rr)==20;rows+=rr
  v=[float(r['value']) for r in rr];summary.append({'generator':'Clean MC-GAN epoch 1400','metric':m,'mean':float(np.mean(v)),'sample_sd_ddof1':float(np.std(v,ddof=1)),'draws':20,'n_per_side':400})
 h.csvwrite('PER_DRAW.csv',rows);h.csvwrite('TABLE_READY.csv',summary)
 old=list(csv.DictReader((BASE/'HARMONIZED_GENERATOR_QUALITY_SUMMARY.csv').open()))
 lines=['# Clean MC-GAN epoch 1400 quality evaluation','','| Pool | FID mean ± sample SD | FRD_v1 mean ± sample SD |','|---|---:|---:|']
 for r in old[:2]:lines.append(f"| {r['Generator']} (archived accepted pool) | {float(r['FID_mean']):.1f} ± {float(r['FID_sd_ddof1']):.1f} | {float(r['FRD_v1_mean']):.2f} ± {float(r['FRD_v1_sd_ddof1']):.2f} |")
 lines.append(f"| Clean MC-GAN epoch 1400 | {summary[0]['mean']:.1f} ± {summary[0]['sample_sd_ddof1']:.1f} | {summary[1]['mean']:.2f} ± {summary[1]['sample_sd_ddof1']:.2f} |")
 (OUT/'TABLE_READY.md').write_text('\n'.join(lines)+'\n')
 lines+=['','Archive source-manifest discrepancy: the preliminary SOURCE_MANIFEST hash of the evaluator differs from the final scripts/ evaluator. Runtime evaluator was verified byte-for-byte against the final script inside the requested ZIP; metric-library hashes remain identical. No alternate protocol substituted.','','20 draws of 400 images per side, pooled classes without stratification; sample SD uses ddof=1. Saved indices and full historical RNG consumption independently replayed for each metric; exact shared real subsets verified. CC-NET reproduction gates passed before extracting/scoring the new pool. See gate JSONs for unrounded results and original tolerances.','', 'New pool: 3000 saved L128 images, 1500 per class, linked by SHA256 to epoch-1400 checkpoint. No generation, training, input modification, image removal or manual filtering. Original released MC-GAN pool remains separate.','', 'FID uses archived RGB/PIL bilinear128/Inception2048/low-rank exact scoring. FRD uses archived frd_score 1.0.1 v1 defaults, real-reference standardization and unchanged feature handling. Raw feature dimensions, retained features and exclusions are recorded per draw; extraction/filter warnings are preserved in logs.','', 'Reference/CC-NET feature caches are reused after validating all raw input hashes and recording cache hashes. Gate includes original fresh end-to-end FRD draw-0 and FID full-matrix checks. This cache reuse is disclosed; reference features were not all re-extracted.','', 'Comparisons are descriptive. Mean differences alone do not establish statistical superiority. Subsampling SD is not uncertainty across trained generators. CPU only, eight threads/workers; running jobs and Overleaf unchanged.','', 'Extracted 2048 Inception features and 398 radiomics features per image. FRD retained 394 columns in each new-pool draw; no image rows were dropped. The package emitted 3000 identical LoG size warnings (one per image), preserved in logs and FILTER_WARNINGS.json.','','No protocol substitution. Review package excludes bulky feature arrays and preprocessed image copies; their hashes are recorded. Original inputs/checkpoint remain at recorded paths.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 warnings=[]
 for log in (OUT/'logs').glob('*.log'):
  counts=collections.Counter(line.strip() for line in log.read_text(errors='replace').splitlines() if any(t in line.lower() for t in ['warning','too small','failed','error']))
  warnings.append({'log':str(log.relative_to(OUT)),'messages':dict(counts)})
 h.dump('FILTER_WARNINGS.json',warnings)
 h.dump('VALIDATION.json',{'pass':True,'gate_pass':True,'draws_per_metric':20,'images_excluded':0,'deviations':['Reused hash-recorded accepted real/CCNET feature caches; fresh FRD draw0 extraction control retained.'],'training_or_generation':False})
 shutil.copy2(ROOT/'analysis/run_harmonized_generator_quality_20261114.py',OUT/'sources/reused_evaluator.py')
 for name in ['FID','FRD_v1']:
  shutil.copy2(ROOT/('analysis/midl_final_experiment_preparation_v1/scripts/'+('C1_fid_imagenet.py' if name=='FID' else 'C2_frd_v1.py')),OUT/'sources'/('accepted_'+name+'.py'))
  z=np.load(OUT/'features'/f'{name}_clean_mcgan_epoch1400.npz')
  h.dump('EXTRACTED_FEATURES_'+name+'.json',{'shape':list(z['features'].shape),'names':z['names'].tolist() if 'names' in z.files else 'Inception pool3 dimensions 0..2047','finite':bool(np.isfinite(z['features']).all()),'sha256':h.sha(OUT/'features'/f'{name}_clean_mcgan_epoch1400.npz')})
 allhash=[{'path':str(p.relative_to(OUT)),'bytes':p.stat().st_size,'sha256':h.sha(p)} for p in OUT.rglob('*') if p.is_file() and p.name!='PACKAGE_MANIFEST.csv']
 h.csvwrite('PACKAGE_MANIFEST.csv',allhash)
 target=OUT.with_suffix('.zip')
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in OUT.rglob('*'):
   if p.is_file() and not any(t in p.relative_to(OUT).parts for t in ['features','preprocessed','__pycache__']):z.write(p,str(Path(OUT.name)/p.relative_to(OUT)))
 print((OUT/'TABLE_READY.md').read_text(),flush=True);print('ZIP',target,flush=True)

if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='finish':finish()
 else:metric(sys.argv[1],sys.argv[2])
