# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 4edd3eb47dcec55c05ae75ede926ffcbdd4b69f9a89a3e2acd536375bdb831cb
"""Validate already-computed quality outputs and package evidence; no metric computation."""
import sys,csv,json,hashlib,zipfile,collections,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/harmonized_generator_quality_20261114'
def read(p):return list(csv.DictReader(p.open()))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
assert json.loads((OUT/'CCNET_REPRODUCTION_GATE.json').read_text())['pass']
allrows=[]
for metric in ['FID','FRD_v1']:
 for stage in ['gate','rest']:allrows+=read(OUT/f'{metric}_{stage}_PER_DRAW.csv')
assert len(allrows)==240
write('HARMONIZED_GENERATOR_QUALITY_PER_DRAW_LONG.csv',allrows)
groups=collections.defaultdict(list)
for r in allrows:
 assert int(r['valid_rows_D1'])==int(r['valid_rows_D2'])==400 and int(r['excluded_image_rows'])==0
 groups[(r['comparison'],r['metric'])].append(r)
assert len(groups)==12 and all(len(v)==20 and len({r['draw'] for r in v})==20 for v in groups.values())
labels={'ccnet':'CC-NET','mcgan':'MC-GAN','sdxl':'SDXL','medfusion':'MedFusion','pixart':'PixArt','real_train_A_B':'Real train A / B'}
wide=[];summary=[]
for comp in labels:
 vals={}
 for metric in ['FID','FRD_v1']:
  rr=sorted(groups[(comp,metric)],key=lambda r:int(r['draw']));v=[float(r['value']) for r in rr];vals[metric]=rr
  assert all(float('-inf')<x<float('inf') for x in v)
  vals[metric+'_mean']=statistics.mean(v);vals[metric+'_sd']=statistics.stdev(v)
 for i in range(20):
  a,b=vals['FID'][i],vals['FRD_v1'][i]
  wide.append({'Generator':labels[comp],'Real reference':'CBIS-DDSM train B' if comp=='real_train_A_B' else 'CBIS-DDSM train','draw':i,'FID':a['value'],'FRD_v1':b['value'],'FID_seed':a['seed'],'FRD_v1_seed':b['seed'],'N_per_side':400,'FID_feature_count':a['retained_features'],'FRD_raw_feature_count':b['raw_features'],'FRD_retained_feature_count':b['retained_features'],'FRD_valid_real_images':b['valid_rows_D1'],'FRD_valid_other_images':b['valid_rows_D2'],'FID_FRD_draws_paired':False})
 summary.append({'Generator':labels[comp],'Real reference':'CBIS-DDSM train B (patient-disjoint from A)' if comp=='real_train_A_B' else 'CBIS-DDSM train','FID_mean':vals['FID_mean'],'FID_sd_ddof1':vals['FID_sd'],'FRD_v1_mean':vals['FRD_v1_mean'],'FRD_v1_sd_ddof1':vals['FRD_v1_sd'],'FID mean ± SD ↓':f"{vals['FID_mean']:.1f} ± {vals['FID_sd']:.1f}",'FRD_v1 mean ± SD ↓':f"{vals['FRD_v1_mean']:.2f} ± {vals['FRD_v1_sd']:.2f}",'N_per_side':400,'draws':20,'scope':'pooled benign+malignant','SD_interpretation':'variation across image subsamples; sample SD ddof=1'})
write('HARMONIZED_GENERATOR_QUALITY_PER_DRAW.csv',wide);write('HARMONIZED_GENERATOR_QUALITY_SUMMARY.csv',summary)
manifest=read(OUT/'SAMPLED_IMAGE_MANIFEST.csv');assert len(manifest)==192000
mg=collections.defaultdict(list)
for r in manifest:mg[(r['metric'],r['comparison'],r['draw'],r['side'])].append(r)
assert all(len(v)==400 and len({r['path'] for r in v})==400 for v in mg.values())
for metric in ['FID','FRD_v1']:
 for i in range(20):
  refs=[r['path'] for r in mg[(metric,'ccnet',str(i),'real')]]
  for comp in ['mcgan','sdxl','medfusion','pixart']:assert refs==[r['path'] for r in mg[(metric,comp,str(i),'real')]]
  a={__import__('re').search(r'P_\d{5}',r['path']).group() for r in mg[(metric,'real_train_A_B',str(i),'real')]}
  b={__import__('re').search(r'P_\d{5}',r['path']).group() for r in mg[(metric,'real_train_A_B',str(i),'other')]};assert not a&b
classcounts=[]
for key,rr in mg.items():
 c=collections.Counter(r['class'] for r in rr);classcounts.append(dict(zip(['metric','comparison','draw','side'],key),**c))
write('SAMPLED_CLASS_COUNTS.csv',classcounts)
# Rehash all original images to verify no input changed during evaluation.
inputrows=read(OUT/'INPUT_POOL_MANIFEST.csv');assert len(inputrows)==16104
assert all(sha(Path(r['path']))==r['sha256'] for r in inputrows)
inputaudit=[]
for pool in sorted({r['pool'] for r in inputrows}):
 rr=[r for r in inputrows if r['pool']==pool];hh=collections.Counter(r['sha256'] for r in rr)
 inputaudit.append({'pool':pool,'valid_image_count':len(rr),'nonidentical_RGB_images':sum(r['rgb_channels_identical']=='False' for r in rr),'unique_byte_hashes':len(hh),'duplicate_byte_hash_excess':sum(n-1 for n in hh.values()),'duplicate_policy':'retained; no deduplication or resampling'})
write('INPUT_VALIDITY_AND_COLOR_AUDIT.csv',inputaudit)
g=[s for s in summary if s['Generator']!='Real train A / B'];bestfid=min(g,key=lambda r:r['FID_mean']);bestfrd=min(g,key=lambda r:r['FRD_v1_mean'])
protocol=json.loads((OUT/'PROTOCOL.json').read_text());policy=json.loads((OUT/'COLOR_POLICY.json').read_text())
legacy=[]
for comp in ['syn_ccnet_vs_real_ddsm','syn_mcgan_vs_real_ddsm','syn_sdxl_vs_real_ddsm','syn_medfusion_vs_real_ddsm','syn_pixart_vs_real_ddsm']:
 p=ROOT.parent/'results/fid_frd_comparisons'/comp/'fid_frd_metrics.json';d=json.loads(p.read_text())
 assert d['synthetic_data_path']==str(ROOT.parent/'data/cbis-ddsm/train')
 key={'syn_ccnet_vs_real_ddsm':'ccnet','syn_mcgan_vs_real_ddsm':'mcgan','syn_sdxl_vs_real_ddsm':'sdxl','syn_medfusion_vs_real_ddsm':'medfusion','syn_pixart_vs_real_ddsm':'pixart'}[comp]
 assert d['real_data_path']==next(r['path'] for r in json.loads((OUT/'INPUT_POOL_SUMMARY.json').read_text()) if r['pool']==key)
 dest=OUT/'sources/legacy_pool_provenance'/comp/'fid_frd_metrics.json';dest.parent.mkdir(parents=True,exist_ok=True);__import__('shutil').copy2(p,dest)
 legacy.append({'pool':key,'original_metric_file':str(p),'archived_file':str(dest.relative_to(OUT)),'sha256':sha(p),'use':'historical FRD_v0 file retained solely to verify original pool paths; not included in new score table'})
write('LEGACY_POOL_PATH_VERIFICATION.csv',legacy)
table='| Generator | Real reference | FID mean ± SD ↓ | FRD_v1 mean ± SD ↓ |\n|---|---|---:|---:|\n'+''.join(f"| {s['Generator']} | {s['Real reference']} | {s['FID mean ± SD ↓']} | {s['FRD_v1 mean ± SD ↓']} |\n" for s in summary)
report=f'''# Harmonized generator quality comparison

Completed CPU-only evaluation of existing pools, without generator/classifier training or new image generation. Original historical results were preserved. All means and sample SDs (ddof=1) summarize 20 image subsamples of 400 per side, pooling benign and malignant images. SD is not variation across training seeds or a confidence interval.

{table}

Lowest generator mean FID: **{bestfid['Generator']}**. Lowest generator mean FRD_v1: **{bestfrd['Generator']}**. Metric rankings alone do not establish diagnostic utility or privacy.

## Reproduction gate and sampling

CCNET_REPRODUCTION_GATE.json records both accepted targets, reproduced means/SDs, differences and prespecified tolerances (FID 0.001 absolute; FRD 0.0001). All four targets passed before extending to the other generators. Features were freshly extracted, not copied from historical feature caches. The accepted low-rank FID formula was checked against pytorch-fid covariance sqrtm for first draws; FRD cached-feature results were checked against fresh end-to-end extraction on the first CC-NET draw. See CONTROLS files.

The original FID seed is 20261029; FRD seed is 20261030. Original RNG consumption before the accepted CC-NET row was replayed, including the preceding comparisons and patient permutations. FID and FRD streams are separate; a common draw number does not mean paired images between metrics. SAMPLING_PLAN.json, RNG_STATES.json and SAMPLED_IMAGE_MANIFEST.csv preserve all image choices and states. Within each metric/draw, all five generators use the exact accepted CC-NET real-reference subset. Each synthetic pool contains 3,000 images, so its sorted-index sample follows the accepted CC-NET draw as well. Sampling is uniform without replacement within each draw and unstratified: class counts fluctuate according to the pools' distributions. All synthetic source pools are 1,500 benign/1,500 malignant; real train is 579 benign/525 malignant. Repeats may share images. SAMPLED_CLASS_COUNTS.csv records realized class counts. Matching sorted indices also gives the five generators the same class counts within each metric/draw, without enforcing 200/200 balance.

MC-GAN's new means differ from its saved Phase-C means because the original script consumed fresh RNG draws after the CC-NET comparison; it did not share the same reference subsets. This extension deliberately reuses the accepted CC-NET subsets across all five generators as requested. This sampling-policy difference is documented, not a failed MC-GAN reproduction or a tuning step. CC-NET's original draws and both metric seeds remain unchanged.

Real train A/B uses the accepted procedure: for each draw, randomly permute unique patient IDs, split the patients in half, then draw 400 images per side. Partitions are redrawn for each repeat, not fixed across all 20 repeats. Patient disjointness is verified per draw. The reference is not train-versus-itself zero distance.

## Exact metric and preprocessing

FID reuses the saved Phase-C extract() and fid_lowrank() functions: RGB conversion, PIL bilinear resize to 128×128 for inputs requiring resize, pytorch-fid InceptionV3 2048-dimensional pool3, its internal 299 resize and [-1,1] normalization. The FID weight path, size and SHA-256 are recorded; accepted SciPy sqrtm compatibility shim is retained for reference checks.

FRD calls installed frd_score 1.0.1 compute_features and compute_frd with frd_version=v1. The bundled package code and extraction_2d.yaml define Original+LoG+Wavelet extraction, intensity normalization, binning, resampling and other settings. Do not infer these settings from the metric name. Normalization is real-reference D1 z-score per draw; v1 casts features to float32, filters invalid rows before normalization and invalid columns afterward; the reported distance is log(d_F²), the accepted code convention. It is not the alternative half-log paper convention. The raw feature count and retained counts are recorded per draw. No image row was removed. Feature-column exclusions are recorded by name for every draw. No sample replacement or reduction of N occurred.

Color policy: {policy}. The original accepted FRD preprocessing only allows identical RGB channels. A non-identical RGB MedFusion input triggered that assertion during initial validation. The selected color policy is explicitly documented rather than silently treating colored outputs as grayscale. CC-NET gate preprocessing remains identical to Phase C. FID retains RGB as in the accepted pipeline. No historical FRD_v0 score was used or converted.

## Evidence and limitations

INPUT_POOL_MANIFEST.csv contains paths, class labels, dimensions/modes, validity and file SHA-256 for all 16,104 inputs. Every image decoded successfully and all source image hashes were verified again after evaluation. Current pool identities match the named historical pools; immutable historical image membership is not available. Input hashes pin this run. Script/package/configuration hashes, Python/package versions, feature-cache hashes, seeds and execution logs are bundled. Fresh feature caches are included; derived grayscale image copies remain available in the execution directory but are excluded from the ZIP because original-file identities and transformations are documented.

The accepted YAML requests LoG filters, but the package emits “Image too small to apply LoG filter” warnings for these 2D images after its internal resampling. The configuration was not changed to suppress this; actual extracted feature names/counts are preserved. These warnings are not discarded image samples. Numerical reproduction and controls determine whether the pipeline matches the accepted run.

See FAILURE_AND_MISSING_EVIDENCE.md for resolved startup/input-policy issues and remaining limitations. The five-generator result compares distributional quality under this protocol. It does not validate generator training-data independence, diagnostic transfer or formal privacy.
'''
(OUT/'REPORT.md').write_text(report)
(OUT/'FAILURE_AND_MISSING_EVIDENCE.md').write_text('''# Failures, exclusions and missing evidence

- Initial strict channel validation found a colored MedFusion image. No sample was discarded; color policy is explicitly documented in COLOR_POLICY.json. The full input audit finds non-identical RGB channels in all 3,000 MedFusion images and none in the other pools.
- An early FID gate invocation occurred before sampling-plan preparation completed, failed before feature extraction, and was retried after preparation. Original failure log is retained.
- Any other execution errors and recoveries are retained in FAILURES.log and execution logs; review these with VALIDATION.json. No failed numerical gate is silently accepted.
- No decoded image exclusions or FRD image-row exclusions are permitted. All completed draws retain 400 images per side. Feature-column exclusions follow the accepted v1 package and are listed separately.
- Historical immutable per-image membership and original generation seeds/prompts are unavailable; no new generation was performed. Current hashes define the evaluated pools.
- No downstream classifier evaluation, diagnostic utility or privacy assessment is included. Generator ancestry concerns are not resolved by quality scores.
''')
(OUT/'EXECUTION_COMMANDS.md').write_text('''# Execution

Working directory: $MDP_WORKSPACE

Preparation and gate aggregation use system python with numpy/Pillow. FID gate/rest use $MDP_PYTHON with PYTHONPATH=analysis/harmonized_generator_quality_20261114/pylib (symlink to the recorded pytorch_fid package). FRD gate/rest use $MDP_PYTHON with ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1. The runner sets OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=8, accepted FID torch threads=8, and FRD workers=8. Worker/thread counts bound resource use; both numerical gates passed with these settings. CPU only; existing GPU workloads were left untouched.

Commands, in dependency order:

```bash
python analysis/run_harmonized_generator_quality_20261114.py prepare
PYTHONPATH=analysis/harmonized_generator_quality_20261114/pylib $MDP_PYTHON analysis/run_harmonized_generator_quality_20261114.py FID gate
ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 $MDP_PYTHON analysis/run_harmonized_generator_quality_20261114.py FRD_v1 gate
python analysis/run_harmonized_generator_quality_20261114.py gate
PYTHONPATH=analysis/harmonized_generator_quality_20261114/pylib $MDP_PYTHON analysis/run_harmonized_generator_quality_20261114.py FID rest
ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 $MDP_PYTHON analysis/run_harmonized_generator_quality_20261114.py FRD_v1 rest
python analysis/finalize_harmonized_generator_quality_20261114.py
```

FID and FRD gate jobs ran independently in parallel; both passed before rest jobs began. The two rest jobs also ran independently in parallel. Original Phase-C scripts were imported for feature extraction/metric functions rather than executed as standalone programs, because their standalone output paths point at existing results. Archived scripts and configurations preserve the original code; the runner supplies new output paths, manifests, shared reference draws, counts and the explicitly documented color extension.
''')
validation={'CCNET_gate_pass':True,'comparisons':6,'per_draw_metric_values':len(allrows),'wide_rows':len(wide),'sample_manifest_rows':len(manifest),'input_images':len(inputrows),'input_hashes_unchanged':True,'same_real_reference_per_metric_draw':True,'all_draws_without_replacement':True,'baseline_patient_disjoint_per_draw':True,'N_per_side':400,'R':20,'sd_ddof':1,'training_or_new_image_generation':False,'included_feature_caches':True}
# Refresh final source snapshots and hash every archived payload, excluding checksums themselves.
for name in ['run_harmonized_generator_quality_20261114.py','finalize_harmonized_generator_quality_20261114.py']:
 p=ROOT/'analysis'/name;d=OUT/'scripts'/name;d.parent.mkdir(exist_ok=True);__import__('shutil').copy2(p,d)
payload=[]
for p in sorted(OUT.rglob('*')):
 if not p.is_file() or p.is_symlink() or any(s in p.relative_to(OUT).parts for s in ['preprocessed','pylib','__pycache__']) or p.name in ['PACKAGE_MANIFEST.csv','VALIDATION.json','finalize.log']:continue
 payload.append({'path':str(p.relative_to(OUT)),'bytes':p.stat().st_size,'sha256':sha(p)})
write('PACKAGE_MANIFEST.csv',payload)
validation['payload_hashes_verified']=all(sha(OUT/r['path'])==r['sha256'] for r in payload)
(OUT/'VALIDATION.json').write_text(json.dumps(validation,indent=2))
zpath=OUT.with_suffix('.zip')
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for r in payload:z.write(OUT/r['path'],r['path'])
 for name in ['PACKAGE_MANIFEST.csv','VALIDATION.json']:z.write(OUT/name,name)
with zipfile.ZipFile(zpath) as z:assert z.testzip() is None
zpath.with_suffix('.zip.sha256').write_text(sha(zpath)+'  '+zpath.name+'\n')
print(table);print(json.dumps(validation,indent=2));print(zpath)
