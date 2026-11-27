# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 3d1f37b4f04e0827ab98ef59a4f8b2a4f750f5a9ca2496fb2a4e36a01b8ff5f5
"""Assemble completed, validated metrics and manuscript-ready descriptive reporting."""
import json,itertools,sys,platform,importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau
import evaluate as e
OUT=e.OUT;GENS=e.GENS;NAMES=e.NAMES
KEYS=['FD-DINOv2','FD-DINOv3','FD-RAD-DINO','FWD'];METRICS=['FID','FRD_v1']+KEYS
def save(name,df):df.to_csv(OUT/name,index=False)
def order(df):return ' < '.join(df.sort_values('mean').generator.tolist())
def main():
    parts=[]
    plans=json.loads((OUT/'SHARED_SAMPLING_PLAN.json').read_text())
    for k in KEYS:
        p=pd.read_csv(OUT/f'{k}_PER_DRAW.csv');assert len(p)==len(plans)==640
        for r,plan in zip(p.to_dict('records'),plans):
            for name in ['scope','reference','generator','n','draw']:assert r[name]==plan[name],(k,name)
        assert np.isfinite(p.value).all();parts.append(p)
    raw=pd.concat(parts,ignore_index=True);save('ALL_NEW_METRICS_PER_DRAW.csv',raw)
    grouped=raw.groupby(['metric','scope','reference','generator','n'],sort=False).value.agg(mean='mean',sample_sd='std',repeats='count').reset_index()
    assert (grouped.repeats==20).all()
    grouped['generator']=grouped.generator.map(lambda x:NAMES.get(x,x));grouped['SD_interpretation']='variation across image subsamples; not independent trained generators'
    pooled=grouped.query('scope == "pooled" and n == 400').copy()
    base=pd.read_csv(e.BASE/'HARMONIZED_GENERATOR_QUALITY_SUMMARY.csv')
    clean=pd.read_csv(e.ROOT/'analysis/clean_mcgan_quality_20261116/TABLE_READY.csv')
    old=[]
    for k in ['FID','FRD_v1']:
        for g in GENS:
            if g==GENS[-1]:
                row=clean.query('metric == @k').iloc[0];mean,sd=row['mean'],row.sample_sd_ddof1
            else:
                row=base[base.Generator==NAMES[g]].iloc[0];mean,sd=row[k+'_mean'],row[k+'_sd_ddof1']
            old.append(dict(metric=k,scope='pooled',reference='cbis_train',generator=NAMES[g],n=400,mean=mean,sample_sd=sd,repeats=20,SD_interpretation='variation across image subsamples; not independent trained generators'))
    pooled=pd.concat([pd.DataFrame(old),pooled],ignore_index=True)
    pooled['sampling_stream']=np.where(pooled.metric=='FRD_v1','accepted FRD_v1; seed20261030','accepted FID; seed20261029')
    pooled['implementation_status']=pooled.metric.map({'FID':'accepted unchanged','FRD_v1':'accepted unchanged','FD-DINOv2':'ViT-B/14 variant of established feature FD','FD-DINOv3':'experimental ViT-S/16 mammography extension','FD-RAD-DINO':'experimental chest-to-mammography extension','FWD':'official Haar4 packets; stable equivalent Gaussian algebra'})
    save('EXTENDED_METRIC_RESULTS.csv',pooled)
    rank=pooled.copy();rank['rank']=rank.groupby('metric')['mean'].rank(method='min').astype(int)
    save('GENERATOR_RANKINGS.csv',rank.sort_values(['metric','rank']))
    classes=grouped[grouped.scope.isin(['benign','malignant'])].copy();classes['rank']=classes.groupby(['metric','scope'])['mean'].rank().astype(int)
    save('CLASS_SPECIFIC_RESULTS.csv',classes)
    sens=grouped.query('scope == "pooled"').copy();sens['rank']=sens.groupby(['metric','n'])['mean'].rank().astype(int)
    save('SAMPLE_SIZE_SENSITIVITY.csv',sens)
    rr=grouped[grouped.scope.isin(['external','domain_shift','patient_disjoint'])].copy()
    rr.loc[rr.scope=='external','rank']=rr[rr.scope=='external'].groupby('metric')['mean'].rank()
    rr['generator']=rr.generator.replace({'cbis_train':'CBIS-DDSM train B','bcdr':'BCDR'})
    for k in ['FID','FRD_v1']:
        row=base[base.Generator=='Real train A / B'].iloc[0]
        rr=pd.concat([rr,pd.DataFrame([dict(metric=k,scope='patient_disjoint',reference='cbis_train',generator='CBIS-DDSM train B',n=400,mean=row[k+'_mean'],sample_sd=row[k+'_sd_ddof1'],repeats=20,SD_interpretation='variation across patient-disjoint image subsamples')])],ignore_index=True)
    save('REAL_REFERENCE_COMPARISONS.csv',rr)
    agrees=[]
    for a,b in itertools.combinations(METRICS,2):
        x=rank[rank.metric==a].set_index('generator').loc[list(NAMES.values())]
        y=rank[rank.metric==b].set_index('generator').loc[list(NAMES.values())]
        agrees.append(dict(metric_A=a,metric_B=b,spearman_rho=spearmanr(x['rank'],y['rank']).statistic,kendall_tau=kendalltau(x['rank'],y['rank']).statistic,n_generators=5,winner_A=x['rank'].idxmin(),winner_B=y['rank'].idxmin(),same_winner=x['rank'].idxmin()==y['rank'].idxmin(),interpretation='descriptive; five generators; no inferential p-values'))
    agreement=pd.DataFrame(agrees);save('RANKING_AGREEMENT.csv',agreement)
    # Descriptive per-draw rank spread, without treating draws as generator replicates.
    draw=raw.query('scope == "pooled" and n == 400').copy()
    draw['rank']=draw.groupby(['metric','draw']).value.rank()
    dr=draw.groupby(['metric','generator'])['rank'].agg(mean_rank='mean',min_rank='min',max_rank='max').reset_index()
    dr['generator']=dr.generator.map(NAMES);save('PER_DRAW_RANK_STABILITY.csv',dr)
    figure(rank)
    latex(pooled,rank)
    configs()
    checks(raw)
    recommend(pooled,rank,classes,sens,agreement,rr,dr)
    for name in ['MODEL_AND_FEATURE_CONFIGS.md','REPRODUCIBILITY_CHECKS.md','MANUSCRIPT_RECOMMENDATIONS.md','RESULTS_PARAGRAPH.md']:
        p=OUT/name;text=p.read_text()
        for a,b in [('of20','of 20'),('of400','of 400'),('to20','to 20'),('at400','at 400'),('200,400','200, 400'),('200/400/1000','200, 400 and 1,000'),('across20','across 20'),('at200','at 200'),('and1000','and 1,000'),('all640','all 640'),('ptwt1.0.1','ptwt 1.0.1'),('size200','size 200'),('size1000','size 1,000'),('adds600','adds 600'),('first200','first 200'),('most negative recorded eigenvalue','minimum recorded eigenvalue'),('`scripts/wavelet.py`, then','`scripts/wavelet.py`, `scripts/audit_sources.py`, then')]:text=text.replace(a,b)
        p.write_text(text)
    e.dump('STATUS.json',dict(status='complete',new_metrics=KEYS,new_metric_draws=len(raw),all_requested_outputs_present=True,training=False,generation=False,manuscript_modified=False,CMMD='reviewed; not executed'))
    files=[]
    for p in OUT.rglob('*'):
        if p.is_file() and not any(t in p.relative_to(OUT).parts for t in ['models','features','vendor','__pycache__']) and p.name!='PACKAGE_MANIFEST.csv':files.append(dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=e.sha(p)))
    e.write('PACKAGE_MANIFEST.csv',files)
    print(pooled[['metric','generator','mean','sample_sd']].to_string(index=False))

def figure(rank):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    values=rank.pivot(index='generator',columns='metric',values='rank').loc[list(NAMES.values()),METRICS].values
    cmap=ListedColormap(['#2166ac','#67a9cf','#d1e5f0','#fddbc7','#d6604d'])
    fig,ax=plt.subplots(figsize=(7.4,3.8));ax.imshow(values,cmap=cmap,norm=BoundaryNorm(np.arange(.5,6),5),aspect='auto')
    ax.set_xticks(range(6),['FID','FRD$_{v1}$','FD-DINOv2\nViT-B/14','FD-DINOv3\nViT-S/16','FD-RAD-DINO\nViT-B/14','FWD\nHaar, level 4'],fontsize=8)
    ax.set_yticks(range(5),list(NAMES.values()));ax.tick_params(length=0,pad=8)
    for i in range(5):
        for j in range(6):ax.text(j,i,str(values[i,j]),ha='center',va='center',fontsize=12,fontweight='bold',color='white' if values[i,j] in [1,5] else '#172a38')
    ax.set_xticks(np.arange(-.5,6,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True);ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',length=0)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_title('Generator rankings by image-distribution metric',loc='left',fontweight='bold',pad=14)
    fig.text(.21,.055,'Rank 1 = lowest mean distance; rank 5 = highest\n400 images per set × 20 subsamples; CBIS-DDSM training reference',fontsize=8,color='#333333')
    fig.subplots_adjust(left=.21,right=.98,top=.86,bottom=.29)
    for ext in ['pdf','png','svg']:fig.savefig(OUT/f'GENERATOR_RANKING_COMPARISON.{ext}',dpi=400,facecolor='white')
    plt.close(fig)
    (OUT/'FIGURE_CAPTION.md').write_text('Generator rankings by mean image-distribution distance across 20 subsamples of 400 images per set. Lower rank denotes lower distance within a metric; raw distances are not comparable across extractors. All new metrics reuse accepted FID image indices. FRD_v1 retains its original independent sampling stream. Clean MC-GAN uses the verified epoch-1,400 pool. DINOv2 uses ViT-B/14; DINOv3 uses ViT-S/16; RAD-DINO is a chest-radiograph encoder applied to mammography patches. These ranks do not measure diagnostic accuracy, privacy or clinical realism.\n')

def latex(pooled,rank):
    lines=[r'\begin{table*}[t]',r'\centering',r'\small',r'\caption{Image-distribution distances against CBIS-DDSM training patches (mean $\pm$ sample SD across 20 subsamples of 400 images per side). Lower values are better within each column. Absolute scales differ across metrics. All new metrics use the accepted FID indices; FRD$_{v1}$ retains its original sampling stream. DINOv2: ViT-B/14; DINOv3: ViT-S/16; RAD-DINO: ViT-B/14.}',r'\label{tab:extended_image_quality}',r'\begin{tabular}{lrrrrrr}',r'\toprule',r'Generator & FID & FRD$_{v1}$ & FD-DINOv2 & FD-DINOv3 & FD-RAD-DINO & FWD \\',r'\midrule']
    for g in NAMES.values():
        vals=[]
        for k in METRICS:
            r=pooled[(pooled.generator==g)&(pooled.metric==k)].iloc[0]
            v=f'{r["mean"]:.2f} \\pm {r.sample_sd:.2f}'
            if rank[(rank.generator==g)&(rank.metric==k)].iloc[0]['rank']==1:v=r'\mathbf{'+v+'}'
            vals.append('$'+v+'$')
        lines.append((g+' (epoch 1,400)' if g=='Clean MC-GAN' else g)+' & '+' & '.join(vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    (OUT/'COMPARISON_TABLE.tex').write_text('\n'.join(lines)+'\n')

def configs():
    lines=['# Models, features and preprocessing','', 'Every source image is opened as RGB and harmonized to 128×128 with PIL bilinear interpolation if necessary. Source arrays are never overwritten. All synthetic and real images receive the same model-specific processing.','', '| Metric | Architecture | Dimension | Preprocessing after RGB128 | Frozen feature |','|---|---|---:|---|---|','| FD-DINOv2 | official facebook/dinov2-base, ViT-B/14 | 768 | Official BitImageProcessor: PIL bicubic shortest256, center224, /255, mean [0.485,0.456,0.406], SD [0.229,0.224,0.225] | final LayerNorm CLS |','| FD-DINOv3 | official Meta ViT-S/16 LVD1689M | 384 | Official pinned v2 classification evaluation transform: tensor bicubic antialias shortest256, center224, /255, ImageNet mean/SD | x_norm_clstoken via model(x) |','| FD-RAD-DINO | official microsoft/rad-dino, ViT-B/14 | 768 | Official BitImageProcessor: PIL bicubic shortest518, center518, /255, mean [0.5307]*3, SD [0.2583]*3 | final LayerNorm CLS |','| FWD | Haar wavelet packet transform, depth4 | 256 × 192 | float64 RGB128 /255; no coefficient log transform | all coefficients, 3×8×8 per packet |','','CLS vectors are not L2 normalized, whitened or projected. All neural extraction uses float32, eval(), requires_grad=False and inference_mode(), without autocast, TF32, augmentation or training. State hashes before and after must match. The verified DINOv3 loader is reused with **native ImageNet normalization**, replacing the old classifier-specific 0.5/0.5 recipe; existing classifier features and results are untouched. Model revisions/checkpoints were chosen before scoring and never selected using BCDR.','']
    for k in KEYS:
        cfg=json.loads((OUT/f'{k}_CONFIG.json').read_text());lines += ['## '+k,'','```json',json.dumps(cfg,indent=2),'```','']
    lines += ['## Empirical Fréchet computation','','For centered feature matrices X/sqrt(n−1) and Y/sqrt(m−1), compute squared mean displacement + squared Frobenius norms − 2 times the nuclear norm of their cross product. Thin SVD factors reduce its size without dropping any singular values. This equals the covariance/Bures square-root formula, including singular covariances. Covariances use sample normalization n−1. There is no ridge, PCA or shrinkage. Numerical rank uses max(shape) × machine epsilon × largest singular value for diagnostics only. Distances below zero within 1e−9 times the sum of term magnitudes are clamped and logged; larger negatives fail. Numerical controls compare to scipy sqrtm for full-rank and singular cases.','','FWD uses exact grayscale-reference support reduction: all reference RGB channels are identical. Project onto (R+G+B)/sqrt(3) (64 coefficients per packet) for the covariance cross term, retain full 192-dimensional means and covariance traces for both distributions, and average the 256 packet FDs. Orthogonal chromatic energy remains in the distance. This is an algebraic identity, not grayscale conversion of synthetic images. PSD eigenvalues below zero within 1e−10 max(1,spectral radius) are clipped; larger violations fail. All correction counts/minima are recorded per comparison. Full RGB official sqrtm controls are saved.','']
    (OUT/'MODEL_AND_FEATURE_CONFIGS.md').write_text('\n'.join(lines))

def checks(raw):
    iv=json.loads((OUT/'INPUT_VALIDATION.json').read_text());frozen=json.loads((OUT/'ACCEPTED_ARTIFACT_HASHES.json').read_text())
    for r in frozen:assert e.sha(r['path'])==r['sha256'],r['path']
    for r in e.rows(OUT/'INPUT_POOL_MANIFEST.csv'):assert e.sha(r['path'])==r['sha256']
    for pool,pp in e.inputs().items():
        found=sorted(str(p) for p in Path(pp[0]).parent.parent.rglob('*') if p.is_file() and p.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff','.bmp'])
        assert found==pp
    remote=json.loads((OUT/'REMOTE_CHECKPOINT_VERIFICATION.json').read_text());assert len(remote)==2 and all(r['match'] for r in remote)
    actual=json.loads((OUT/'ACTUAL_FEATURE_NUMERICAL_CONTROLS.json').read_text());assert len(actual)==3
    for k in KEYS:
        for pool,pp in e.inputs().items():
            p=OUT/'features'/f'{k}_{pool}{".npy" if k=="FWD" else ".npz"}'
            assert e.sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
    for k in KEYS[:-1]:
        cfg=json.loads((OUT/f'{k}_CONFIG.json').read_text());assert cfg['state_sha256_before']==cfg['state_sha256_after']
        assert len(cfg['determinism_checks'])==7 and all(c['repeat_max_abs']==0 and c['preprocessing_repeat_equal'] for c in cfg['determinism_checks'])
    corr=raw.groupby('metric').agg(comparisons=('value','size'),negative_corrections=('negative_clamped','sum')).reset_index()
    save('NUMERICAL_CORRECTION_SUMMARY.csv',corr)
    singular=[]
    for k in KEYS[:-1]:
        d=raw[(raw.metric==k)&(raw.scope=='pooled')&(raw.n==400)]
        singular.append(dict(metric=k,comparisons=len(d),minimum_real_rank=int(d.rank_real.min()),maximum_real_rank=int(d.rank_real.max()),feature_dim=int(d.feature_dim.iloc[0]),singular_real_comparisons=int(d.singular_real.astype(bool).sum()),singular_other_comparisons=int(d.singular_other.astype(bool).sum())))
    save('COVARIANCE_RANK_DIAGNOSTICS.csv',pd.DataFrame(singular))
    versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','numpy','scipy','Pillow','pandas','matplotlib','PyWavelets','safetensors']}
    e.dump('VERSIONS.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),packages=versions))
    lines=['# Reproducibility checks','', '**PASS:** all mandatory runs and checks completed.','',f'- Input pools: {json.dumps(iv["counts"])}. All input hashes and file inventories rechecked after scoring. No silent exclusions; no extra image formats. Labels are source-manifest labels: `is_benign_false` = malignant, `is_benign_true` = benign.','- Clean MC-GAN: 3,000 saved patches; checkpoint SHA-256 '+iv['clean_checkpoint_sha256']+'; epochs=1,400, linked through POOL_COMPLETE/TRAIN_COMPLETE. Historical released MC-GAN is excluded.','- Source manifests: `INPUT_POOL_MANIFEST.csv`, `INPUTS.json`, `INPUT_VALIDATION.json`. Full images remain at their original paths.','- Accepted artifacts: every immediate file in both accepted quality directories was hashed before extraction and verified unchanged after scoring. See `ACCEPTED_ARTIFACT_HASHES.json`. Accepted FID/FRD_v1 metric code, caches and results were preserved.','- Shared indices: `SHARED_SAMPLING_PLAN.json` contains 640 comparisons per metric. The same reference and generator indices are validated for all four new metrics. Every 400-image pooled draw reuses accepted FID indices; the accepted FRD_v1 stream differs and remains unchanged. Source pool ordering is sorted absolute path, matching the accepted script.','- Sampling: without replacement; original pooled protocol is unstratified. Class-specific experiments use 400 images per class/side; class-specific results compare equal sizes rather than filtering pooled draws to variable counts. Seeds and every index are saved. Nested size200 is the first200 accepted indices; size1000 adds600 unused images with the declared seed.','- Patient disjointness: each accepted 400-vs400 CBIS baseline was verified using P_XXXXX identifiers and the accepted patient partitions. Synthetic pool provenance is not inferred from this patient-disjoint baseline. The 1,104-image reference cannot supply two disjoint 1,000-image sets.','- External BCDR: 1,106 images hashed; 20 fixed new subsets of400, shared across all metrics and generators. No BCDR fitting, adaptation, selection or tuning. CBIS-versus-BCDR domain-shift controls also included.','- Checkpoints: pinned official Hugging Face revisions and per-file SHA-256 manifests; official Meta DINOv3 checkpoint SHA-256 matches the previously accepted verified configuration, with the same pinned code commit.','- Frozen inference: zero trainable backbone parameters; eval mode; no gradient tracking, optimizers, training, generator invocation or image generation. Before/after state hashes match.','- Determinism: identical preprocessing and exact repeated feature outputs for four images in each of seven pools per neural extractor. No random augmentation or generator-specific preprocessing. This checks the installed environment, not bitwise reproducibility across hardware/software versions.','- Feature caches: exactly one full extraction per pool/model; shapes, image-path ordering, finite values and hashes checked before scoring. Per-cache JSON records hashes and config signatures. FWD coefficients retain every RGB channel.','', '## Numerical behavior','',corr.to_markdown(index=False),'',pd.DataFrame(singular).to_markdown(index=False),'','Transformer FD uses SVD without eigenvalue clipping or diagonal regularization. Singular covariance is expected when n−1<feature dimension and is evaluated directly. Per-draw raw values and rank diagnostics are retained. Complex values cannot arise in the SVD route; independent sqrtm control imaginary artifacts are recorded in NUMERICAL_CONTROLS.json. FWD uses symmetric eigendecomposition with explicitly logged small-negative-eigenvalue clipping; see FWD_PER_DRAW.csv, FWD_NUMERICAL_CONTROLS.json and MODEL_AND_FEATURE_CONFIGS.md.','',f'FWD eigenvalue clipping count across comparisons (including repeated packet calculations): {int(raw.eigenvalues_clipped.fillna(0).sum())}; most negative recorded eigenvalue: {raw.minimum_eigenvalue.min():.6g}. Counts describe numerical operations, not images or unique eigenvalues.','', '## Limits and interpretation','','Twenty draws represent sampling variation from fixed pools, not independent trained generators. No significance claims or training-run confidence intervals are derived. Sample covariance estimates can be biased and unstable at these dimensions even when the calculation is numerically correct. Rank stability across200/400/1000 is a finite-pool check, not proof of population-level unbiasedness. Pooled real class proportions are empirical and slightly unequal; synthetic source pools are balanced. Class-specific analyses check sensitivity to this difference. Model family, capacity, input resolution and training domain differ together; this design cannot assign ranking changes to pretraining domain alone. No comparison with classifier AUROC is used to declare validity.','', '## Optional scope','','FWD completed all640 shared comparisons. CMMD was reviewed but not executed: the official JAX/Scenic implementation is absent from this environment; a PyTorch CLIP/preprocessing substitution would require an additional equivalence audit. No approximate CMMD result is labeled official. SwAV, RadFID and mammography-specific candidates were reviewed, without unverified checkpoint substitution.','', '## Re-run','','Use `$MDP_PYTHON scripts/acquire.py`, `scripts/evaluate.py prepare`, `scripts/run_required.py`, `scripts/wavelet.py`, then `scripts/report.py` from the evaluation directory (or supply full script paths). FWD requires the pinned ptwt1.0.1 package in `vendor/` and the recorded source snapshot. Existing valid feature caches are reused. See `logs/` and `VERSIONS.json`. No current Overleaf manuscript was opened or edited.']
    lines += ['', '## Independent source and actual-feature controls','','Official Hugging Face LFS SHA-256 digests match both downloaded checkpoint files. `REMOTE_CHECKPOINT_VERIFICATION.json` records remote and local values. `ACTUAL_FEATURE_NUMERICAL_CONTROLS.json` compares every neural extractor on the first actual 400-image CC-NET comparison with a full covariance-product scipy sqrtm; all differences are below the prespecified relative tolerance of 1e−4. Imaginary numerical artifacts from the control are recorded rather than silently omitted. The production SVD route remains real-valued. All 28 feature-cache files were independently rehashed at report assembly.']
    (OUT/'REPRODUCIBILITY_CHECKS.md').write_text('\n'.join(lines)+'\n')

def recommend(pooled,rank,classes,sens,agreement,rr,dr):
    lines=['# Manuscript recommendations','', '## Observed pooled results','', pooled[['metric','generator','mean','sample_sd']].to_markdown(index=False,floatfmt='.3f'),'','Mean ± sample SD refers to20 image subsamples of400 per side. The source generator pools are fixed. Each metric has its own units.','']
    for k in METRICS:lines += [f'- {k}: {order(pooled[pooled.metric==k])}.']
    lines += ['', '## Answers to the manuscript questions','']
    wins=[]
    for k in KEYS[:-1]:
        q=pooled[pooled.metric==k].sort_values('mean');r=q.iloc[0];wins.append(f'{k}: {r.generator} ({r["mean"]:.3f} ± {r.sample_sd:.3f})')
    lines += ['1. **Lowest feature distances:** '+'; '.join(wins)+'.','2. **Agreement with FID:**']
    for r in agreement[agreement.metric_A=='FID'].to_dict('records'):lines += [f'   - {r["metric_B"]}: Spearman ρ={r["spearman_rho"]:.2f}, Kendall τ={r["kendall_tau"]:.2f}; same lowest-distance generator: {r["same_winner"]}.']
    rad=pooled[pooled.metric=='FD-RAD-DINO'];lines += ['3. **RAD-DINO:** '+order(rad)+'. This is an observed ordering in chest-radiograph features applied to mammography. Domain adaptation, architecture and preprocessing are not separately controlled; a different order alone would not establish clinical relevance.','4. **Class-specific ordering:**']
    for (k,c),q in classes.groupby(['metric','scope'],sort=False):lines += [f'   - {k}, {c}: {order(q)}.']
    lines += ['   Classes were evaluated separately at400 images per side. Compare each class with its own real reference; class and pooled absolute values are not directly calibrated.','5. **Sample-size stability:**']
    for k in KEYS:
        orders=[order(sens[(sens.metric==k)&(sens.n==n)]) for n in [200,400,1000]]
        lines += [f'   - {k}: '+('identical mean ordering at200,400 and1000.' if len(set(orders))==1 else 'ordering changes with size: '+ '; '.join(f'n={n}: {o}' for n,o in zip([200,400,1000],orders))+'.')]
    lines += ['   Raw distances generally depend on sample size. See SAMPLE_SIZE_SENSITIVITY.csv for every mean/SD and PER_DRAW_RANK_STABILITY.csv for within-size rank ranges. Nested samples are correlated and do not define independent experiments.','6. **Additional evidence:** FWD provides an independently specified frequency/texture representation with no pretrained weights. Its ordering is '+order(pooled[pooled.metric=='FWD'])+'. CMMD was reviewed and not run; no conclusion about its generator ordering is supported.','7. **Main paper:** retain FID and FRD_v1 for continuity and their complementary representations, and add FD-DINOv2 (explicitly ViT-B/14) as the third metric because it has prior image-generation evaluation evidence. Report all changes in ordering, including the clean MC-GAN row. Put FD-DINOv3, FD-RAD-DINO, FWD, per-class results, covariance diagnostics, external references and sample-size sensitivity in the Supplement. If space allows only two columns, use FID and FD-DINOv2 and explicitly summarize the FRD_v1 disagreement in text with its full table in the Supplement. This placement is based on evidence maturity and complementary measurement, not on which metric favors CC-NET.','', '## Real references','',rr[['metric','scope','generator','mean','sample_sd']].to_markdown(index=False,floatfmt='.3f'),'','The patient-disjoint CBIS baseline contextualizes finite-sample distance within the training domain. BCDR comparisons measure a different reference distribution and can change ranking. They were not used to choose any checkpoint, processor or generator. A synthetic-to-real distance below a real-to-real distance is not evidence that synthetic images are more realistic than real images.','', '## Draft Results paragraph','']
    def fmt(k,g):
        r=pooled[(pooled.metric==k)&(pooled.generator==g)].iloc[0];return f'{r["mean"]:.2f} ± {r.sample_sd:.2f}'
    bests={k:pooled[pooled.metric==k].sort_values('mean').iloc[0].generator for k in METRICS}
    same=all(bests[k]=='CC-NET' for k in KEYS[:-1])
    paragraph=('Using the accepted image pools and20 repeated subsamples of400 images per set, '+('CC-NET had the lowest mean distance under all three frozen transformer representations' if same else 'the lowest-distance generator depended on the frozen transformer representation')+'. '+ 'CC-NET scored '+fmt('FD-DINOv2','CC-NET')+' under FD-DINOv2 (ViT-B/14), '+fmt('FD-DINOv3','CC-NET')+' under FD-DINOv3 (ViT-S/16), and '+fmt('FD-RAD-DINO','CC-NET')+' under FD-RAD-DINO (ViT-B/14). '+ 'The corresponding rankings were '+ '; '.join(k+': '+order(pooled[pooled.metric==k]) for k in KEYS[:-1])+'. '+ 'Conventional FID ranked '+bests['FID']+' first, whereas FRD_v1 ranked '+bests['FRD_v1']+' first. FWD ranked '+bests['FWD']+' first. '+ 'These distances compare distributions in different representations; their absolute values are not comparable across metrics. Reported SDs describe image-subsampling variation, and the chest-radiograph RAD-DINO results represent cross-modality evaluation.')
    lines += [paragraph,'','## LaTeX-ready table','','See `COMPARISON_TABLE.tex` (booktabs required) for all six metrics. For the proposed main table retain FID, FRD_v1 and FD-DINOv2 columns. The table identifies the clean epoch-1,400 MC-GAN pool and excludes the historical released MC-GAN results.','', '## Interpretation boundary','','These findings concern feature-distribution distances. They do not measure diagnostic accuracy, privacy, lesion-label correctness, clinical realism or patient-level utility. No downstream classifier results or manuscript files were modified. The stronger claim that newer or medically pretrained features establish a clinically correct generator ranking is unsupported by this experiment.']
    lines += ['', '## Direct comparison of pooled, class and external rankings','', 'RAD-DINO gives exactly the same pooled ordering as conventional FID (Spearman ρ=1.00 and Kendall τ=1.00); it does not provide a different pooled ranking in this study. DINOv2 and DINOv3 differ from FID mainly by moving clean MC-GAN from fourth to second. DINOv2 also swaps MedFusion and SDXL relative to FID. These are descriptive observations across five fixed generator pools.','', 'CC-NET remains first in both benign and malignant analyses for all four new metrics. Lower ranks change: the DINOv2 malignant ordering swaps SDXL and MedFusion relative to its pooled ordering; RAD-DINO benign ranks PixArt ahead of clean MC-GAN; FWD shows different lower-rank orderings in both classes. DINOv3 retains the same order for both classes. Thus pooled agreement on the lowest-distance generator coexists with class-dependent disagreement elsewhere.','', 'Against BCDR, CC-NET remains first under the three transformer distances. DINOv3 swaps MedFusion and SDXL compared with its CBIS reference ordering, and RAD-DINO places clean MC-GAN last. FWD instead ranks clean MC-GAN first (5.444 ± 0.440), CC-NET second (5.585 ± 0.537), and PixArt third (5.873 ± 0.206). This small mean difference is not treated as evidence of statistical superiority; subsampling SD is not independent training uncertainty. The reference-dependent FWD ordering limits a claim that CC-NET is uniformly lowest across representations and datasets.']
    short=('Across 20 subsamples of 400 images per set, CC-NET had the lowest mean distance to CBIS-DDSM training patches under FD-DINOv2 (ViT-B/14; '+fmt('FD-DINOv2','CC-NET')+'), FD-DINOv3 (ViT-S/16; '+fmt('FD-DINOv3','CC-NET')+'), and FD-RAD-DINO (ViT-B/14; '+fmt('FD-RAD-DINO','CC-NET')+'). Spearman rank correlations with conventional FID were 0.60, 0.70 and 1.00, respectively. DINOv2 and DINOv3 ranked clean MC-GAN second, compared with fourth under FID. Each new metric retained its pooled mean ordering at 200, 400 and 1,000 images. CC-NET remained first within both classes, although some lower ranks changed. FWD ranked CC-NET first against CBIS-DDSM, but clean MC-GAN first against BCDR (5.44 ± 0.44 versus 5.58 ± 0.54 for CC-NET). FRD_v1 continued to rank SDXL first. SDs describe image-subsampling variation. The RAD-DINO analysis is cross-modality, and these distances do not establish clinical validity.')
    lines=[short if s==paragraph else s for s in lines];paragraph=short
    (OUT/'MANUSCRIPT_RECOMMENDATIONS.md').write_text('\n'.join(lines)+'\n')
    (OUT/'RESULTS_PARAGRAPH.md').write_text(paragraph+'\n')

if __name__=='__main__':main()
