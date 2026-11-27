# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 718b02fe81cce9511be95a0442ff0e200de8822e3c243fcebdebc13ea63eb2a8
from run import *
import importlib.metadata as md

def main():
 valid=json.loads((OUT/'PAIRED_VALIDATION.json').read_text());assert valid['computed_contrasts']==72 and not valid['missing_runs'],valid
 pairs=list(csv.DictReader((OUT/'PAIRED_CONTRASTS.csv').open()));conds=list(csv.DictReader((OUT/'CONDITION_METRICS.csv').open()))
 assert len(pairs)==72 and len(conds)==72
 assert len({(r['backbone'],r['epsilon'],r['dataset'],r['contrast'],r['metric']) for r in pairs})==72
 lines=['# Paired training-route comparisons','','All rows use seeds 42, 43, 44 only, validation-selected checkpoints and saved LR choices. Values are malignant-positive. Test confidence intervals use the accepted paired patient/group bootstrap (1000 attempts, RNG 20261109, percentile 2.5/97.5%). Training-seed variation is separately recorded in CSV.','','| Backbone | ε | Dataset | Contrast | AUROC difference [95% group CI] | AUPRC difference [95% group CI] |','|---|---:|---|---|---:|---:|']
 for r in pairs:
  if r['metric']!='auroc':continue
  p=next(x for x in pairs if all(x[k]==r[k] for k in ['backbone','epsilon','dataset','contrast']) and x['metric']=='auprc_mal')
  fmt=lambda x:f"{float(x['difference']):+.4f} [{float(x['patient_group_ci95_lo']):+.4f}, {float(x['patient_group_ci95_hi']):+.4f}]"
  lines.append(f"| {r['backbone']} | {r['epsilon']} | {r['dataset']} | {r['contrast']} | {fmt(r)} | {fmt(p)} |")
 (OUT/'PAIRED_TABLE.md').write_text('\n'.join(lines)+'\n')
 report='''# CC-NET membership audit and paired training routes

CC-NET's exact historical training-image membership remains unrecovered. The paired route calculations are complete for both backbones, ε=1,6,60, both evaluation datasets, all three requested contrasts and both malignant-positive metrics: 72 results. All use common seeds 42,43,44 and identical evaluation images. MC-GAN and the pending tuned synthetic-share study are separate workstreams; neither was used to select or calculate these comparisons.

## Generator evidence

Directly verified now: the surviving best checkpoint has epoch=22, optimizer step=110, scheduler last_epoch=110, best_loss=0.10683121596736347. It has model/optimizer/scheduler and scalar metadata, but no loader, dataset object, image list, manifest, saved arguments or patient list. CHECKPOINT_METADATA_INSPECTION.json lists its keys. SHA256 of this 10,391,879,409-byte file is in CCNET_CHECKPOINT_HASHES.csv. The distinct unet_final.pt also survives and is separately hashed; a sole surviving *best* checkpoint is not the only possible generation source.

The contemporaneous training log names $MDP_DATA/cbis-ddsm/train, batch=4, accumulation=64, 25 epochs, seed=2. That path no longer exists. The log saves the best checkpoint immediately after the minimum epoch-22 training loss; training_info.json corroborates that loss. No validation loader or validation metric appears in those surviving records. This supports training-loss checkpoint selection, not validation-based generator checkpoint selection.

The manuscript CC-NET pool is identified at $MDP_DATA/synthetic_ldm_ccnet: 3000 saved images, 1500 per class. Its link to diffusion_best_model.pth remains INFERRED. No contemporaneous generation command/config/log, checkpoint-to-image binding, random-seed/latent record or file-level historical loader manifest was recovered. The current generation/training scripts are later revisions; their defaults are not historical evidence. Earlier broad searches are archived in TASK3_GENERATOR_PROVENANCE.md; this audit rechecked surviving model records, checkpoint metadata and current paths.

Reconstruction, not direct membership: sibling checkpoint step counts on the same training path imply 1089–1104 images on 8 December 2025 under prepared-loader accumulation. Applying that accumulation behavior to the CC-NET run fits the current 1104-image train split and excludes train+val/test combinations. The original December CC-NET script is missing, so alternative accumulation behavior and historical folder contents cannot be ruled out definitively. The exact historical number of files/patients, duplicates and overlaps are UNKNOWN. Strong train-only inference must not be promoted to verified membership.

Current accepted splits were freshly checked using encoded-file SHA256, decoded grayscale pixel hashes and patient identifiers. Train: 1104 images/578 patients; validation: 192/102; test: 402/212. Within-split duplicate excess is zero, and pairwise patient/hash/pixel overlap is zero. Counts and aggregate input digests are exported without individual patient IDs. These present-day split checks do not establish historical loader membership. The earlier report records that the folders were copied after generator training; preserved mtimes alone do not close this gap.

Validation use: no direct evidence of validation images entering generator training or checkpoint selection was found. Their exclusion from training is strongly inferred, not proven. Generator-family selection and other development use remain UNKNOWN because no contemporaneous prespecified decision record survives. Earlier downstream classifier logs suggest test-as-validation in an older classifier protocol; this does not prove those tests selected the generator family. Accepted current classifier validation decisions are distinct from this historical uncertainty.

## Paired comparisons

See PAIRED_TABLE.md for all contrasts, CONDITION_METRICS.csv for route means and seed SDs, PER_SEED_METRICS.csv for all 108 per-run/dataset measurements, and PAIRED_CONTRASTS.csv for unrounded differences, test intervals, seed difference SD/t intervals and BCDR image-bootstrap sensitivity. Source predictions/checkpoints and hashes are inventoried. AUROC/AUPRC were recomputed and matched against each saved metrics JSON. No inference, training, image generation or checkpoint/LR selection was performed.

The same bootstrap draw is applied to every model and each of the three fixed training seeds. Each replicate averages metric differences across matched seeds; it does not ensemble probabilities or resample the seed axis. Test intervals are conditional on these trained models and omit training-seed uncertainty. Seed SD and t intervals are separate. The accepted LR-extension rc_stats_fast.py implementation is included, B=1000 and RNG=20261109. Single-class test resamples are skipped under the accepted rule. No ten-versus-three-seed pairing is used.

CBIS grouping is by filename patient IDs. BCDR grouping uses the accepted reconstructed numeric filename ID. It is not fully validated against external metadata, and IDs may collide across BCDR D01/D02 sources; treat its group intervals as assumption-dependent. The separately reported BCDR image bootstrap is a sensitivity analysis, not an equivalent patient-level interval. Identical image sets and labels were checked in every paired comparison. Alignment group counts are exported.

Descriptive pattern: on CBIS at ε=1, both backbones have positive augmentation-minus-real and pretraining-minus-real AUROC differences with group intervals above zero. At ε=60, Swin augmentation-minus-real is negative with its group interval below zero; pretraining-minus-real includes zero. Conclusions vary by metric/dataset/privacy level; inspect the full tables rather than selecting favorable cells. No multiplicity correction was applied, and these are conditional exploratory intervals, not a blanket claim of route superiority.

## Resolved and unresolved

Resolved: current pool identity, surviving checkpoint hashes and metadata, best-checkpoint training-loss evidence, present-day split counts/duplicates/overlap, accepted prediction source paths, common-seed matching, identical-image alignment and all requested paired differences.

Unresolved: the exact historical CC-NET loader membership and image/patient counts; definitive historical val/test overlap; the precise checkpoint and sampling settings that created the manuscript pool; generator-family/development selection history. No new record recovered here proves an existing cohort was excluded from *all* generator training and selection. BCDR is an external candidate with no BCDR training path in the surviving generator log, but unknown development/family selection history prevents calling it demonstrably untouched.

Smallest additional evaluation, proposed only: first recover any original frozen loader/generation manifest and dated decision record. If unavailable, evaluate the already frozen models on a genuinely untouched external cohort with documented exclusion from all generator development and selection, prespecified metrics/settings and patient-level uncertainty. A cohort-size choice needs a desired precision/power target. This audit does not request or run retraining, image generation or that evaluation.

## Files and reproducibility

run.py resolves accepted validation decisions, prediction paths and saved reuse mappings, verifies metrics and computes paired bootstrap intervals. audit.py verifies checkpoint hashes and current split counts. inspect_checkpoint.py reads checkpoint metadata with CPU memory mapping. finalize.py assembles this report and ZIP. The evidence directory contains prior audit reports, training logs, training metadata and later code copies marked as such. EXECUTION_COMMANDS.md and VERSIONS.json record invocation and packages.

No raw images, per-image predictions, patient ID lists or directly identifying patient information are included. Accepted results and Overleaf were unchanged. Existing GPU jobs continued; all new work was CPU read-only on source artifacts. The quality-evaluation ZIP is separate at analysis/clean_mcgan_quality_20261116.zip.
'''
 (OUT/'REPORT.md').write_text(report)
 scripts=ROOT/'analysis/midl_reviewer_controls_20261109/scripts'
 for n in ['rc_stats.py','rc_stats_fast.py']:shutil.copy2(scripts/n,OUT/'evidence'/n)
 shutil.copy2(ROOT/'analysis/CCNET_AUDIT_AND_PAIRED_ROUTES_SERVER_PROMPT_20261116.md',OUT/'REQUEST.md')
 (OUT/'EXECUTION_COMMANDS.md').write_text('CPU only; no source artifacts modified.\n\n```bash\npython analysis/ccnet_audit_paired_routes_20261116/run.py\npython analysis/ccnet_audit_paired_routes_20261116/audit.py\n$MDP_PYTHON analysis/ccnet_audit_paired_routes_20261116/inspect_checkpoint.py\npython analysis/ccnet_audit_paired_routes_20261116/finalize.py\n```\nThe paired script resumes fully calculated six-row backbone/epsilon/dataset groups in this new output directory. Delete no accepted results; use a fresh output directory for a full rerun. B=1000; seed=20261109.\n')
 dump('VERSIONS.json',{'python':sys.version,'executable':sys.executable,'packages':{k:md.version(k) for k in ['numpy','scipy','scikit-learn','Pillow']},'checkpoint_inspector':'$MDP_PYTHON; torch 2.5.1; mmap=True CPU'})
 dump('VALIDATION.json',{'pass':True,'paired_metric_contrasts':72,'per_seed_dataset_rows':len(list(csv.DictReader((OUT/'PER_SEED_METRICS.csv').open()))),'no_missing_prediction_runs':True,'common_seeds':[42,43,44],'exact_historical_generator_membership':'unresolved, not substituted by current folder','no_training_generation_inference':True,'patient_information':'aggregate counts only; raw images/per-image predictions/IDs not packaged'})
 files=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='PACKAGE_MANIFEST.csv']
 write('PACKAGE_MANIFEST.csv',[{'path':str(p.relative_to(OUT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files])
 target=OUT.with_suffix('.zip')
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files+[OUT/'PACKAGE_MANIFEST.csv']:z.write(p,str(Path(OUT.name)/p.relative_to(OUT)))
 with zipfile.ZipFile(target) as z:assert z.testzip() is None
 print('EXPORTED',target,flush=True)
if __name__=='__main__':main()
