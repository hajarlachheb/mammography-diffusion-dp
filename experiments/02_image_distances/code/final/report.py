# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 9be480b1e4cd3bccd1090be6832d4db1bee6e430f6c9025297cb206c04903ad0
import common as c
import json,itertools,shutil,zipfile,sys,importlib.metadata
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau
O=c.OUT
L='FD-DINOv2-ViTL14';B='FD-DINOv2-ViTB14';F3='FWD_Haar_L3_128';F4='FWD_Haar_L4_128';F256='FWD_Haar_L4_256'
def save(n,d):d.to_csv(O/n,index=False)
def summarise(raw,key,architecture,resolution,level=0):
    df=raw.query('scope == "pooled"').copy()
    if 'n' not in df:df['n']=400
    out=df.groupby(['generator','n']).value.agg(mean='mean',sample_sd_ddof1='std',draws='count').reset_index();assert (out.draws==20).all()
    out['metric']=key;out['architecture']=architecture;out['resolution']=resolution;out['level']=level
    out['rank']=out.groupby('n')['mean'].rank(method='min').astype(int)
    out['generator']=out.generator.map(c.NAMES)
    return out
def order(df):return ' < '.join(df.sort_values('rank').generator.tolist())
def changes(a,b):
    x=a.set_index('generator')['rank'];y=b.set_index('generator')['rank']
    return '; '.join(f'{g}: {int(x[g])} → {int(y[g])}' for g in c.NAMES.values() if x[g]!=y[g]) or 'none'
def value(df,key,g):
    r=df[(df.metric==key)&(df.generator==g)].iloc[0]
    return f'{r["mean"]:.3f} ± {r.sample_sd_ddof1:.3f}'
def main():
    paths={L:O/'DINOV2_LARGE_PER_DRAW.csv',F3:O/(F3+'_PER_DRAW.csv'),F256:O/(F256+'_PER_DRAW.csv')}
    new={k:pd.read_csv(p) for k,p in paths.items()}
    assert len(new[L])==300 and len(new[F3])==len(new[F256])==100
    for key,df in new.items():
        pp=c.plans(key==L)
        assert not df.duplicated(['generator','n','draw']).any()
        for r,p in zip(df.to_dict('records'),pp):
            for k in ['scope','reference','generator','n','draw']:assert r[k]==p[k],(key,k)
        assert np.isfinite(df.value).all()
    base_raw=pd.read_csv(c.OLD/'FD-DINOv2_PER_DRAW.csv').query('scope == "pooled"')
    f4_raw=pd.read_csv(c.OLD/'FWD_PER_DRAW.csv').query('scope == "pooled" and n == 400')
    base=summarise(base_raw,B,'DINOv2 ViT-B/14; normalized CLS; 768-d',128)
    large=summarise(new[L],L,'DINOv2 ViT-L/14; normalized CLS; 1024-d',128)
    f4=summarise(f4_raw,F4,'Haar wavelet; 256 packets × 192 coefficients',128,4)
    f3=summarise(new[F3],F3,'Haar wavelet; 64 packets × 768 coefficients',128,3)
    f256=summarise(new[F256],F256,'Haar wavelet; 256 packets × 768 coefficients',256,4)
    old=pd.read_csv(c.OLD/'EXTENDED_METRIC_RESULTS.csv')
    for oldkey,recalculated in [('FD-DINOv2',base.query('n == 400')),('FWD',f4)]:
        for r in recalculated.to_dict('records'):
            q=old[(old.metric==oldkey)&(old.generator==r['generator'])].iloc[0]
            assert abs(q['mean']-r['mean'])<1e-9 and abs(q.sample_sd-r['sample_sd_ddof1'])<1e-9
    fwd=pd.concat([f3,f4,f256],ignore_index=True);save('FWD_LEVEL_COMPARISON.csv',fwd)
    dino=pd.concat([base,large],ignore_index=True);save('SAMPLE_SIZE_SENSITIVITY.csv',dino)
    d400=dino.query('n == 400');save('DINOV2_BACKBONE_COMPARISON.csv',d400)
    kept=old[~old.metric.isin(['FD-DINOv2','FWD'])].copy().rename(columns={'sample_sd':'sample_sd_ddof1','repeats':'draws'})
    kept['rank']=kept.groupby('metric')['mean'].rank().astype(int)
    kept['architecture']=kept.metric.map({'FID':'Inception-v3 pool3; 2048-d','FRD_v1':'frd_score 1.0.1 v1 radiomics','FD-DINOv3':'DINOv3 ViT-S/16; normalized CLS; 384-d','FD-RAD-DINO':'RAD-DINO ViT-B/14; normalized CLS; 768-d'})
    kept['resolution']=128;kept['level']=0
    cols=['metric','architecture','resolution','level','generator','n','mean','sample_sd_ddof1','draws','rank']
    allmetrics=pd.concat([kept[cols],d400[cols],fwd[cols]],ignore_index=True)
    save('FINAL_GENERATOR_RANKINGS.csv',allmetrics)
    agreement=[]
    for a,b in [(F4,F3),(F3,F256),(B,L),('FID',L),('FRD_v1',L),(F3,L),('FID',F3),('FRD_v1',F3)]:
        x=allmetrics[allmetrics.metric==a].set_index('generator').loc[list(c.NAMES.values())]
        y=allmetrics[allmetrics.metric==b].set_index('generator').loc[list(c.NAMES.values())]
        agreement.append(dict(metric_A=a,metric_B=b,Spearman_rho=spearmanr(x['rank'],y['rank']).statistic,Kendall_tau=kendalltau(x['rank'],y['rank']).statistic,ranking_changes=changes(x.reset_index(),y.reset_index()),interpretation='descriptive; five generators'))
    agree=pd.DataFrame(agreement);save('RANKING_AGREEMENT.csv',agree)
    latex(allmetrics,['FID','FRD_v1',L],'MAIN_PAPER_TABLE.tex','Main comparison against CBIS-DDSM train. DINOv2 uses official ViT-L/14 normalized CLS features (1024 dimensions).',label='tab:quality_main')
    supplementary=[]
    for keys,title,label in [([B,L,'FD-DINOv3','FD-RAD-DINO'],'Frozen feature-extractor comparison: DINOv2 ViT-B/14 (768-d), DINOv2 ViT-L/14 (1024-d), DINOv3 ViT-S/16 (384-d), RAD-DINO ViT-B/14 (768-d).','tab:quality_features'),([F3,F4,F256],'FWD configuration sensitivity: Haar level3 at128, level4 at128, and level4 at256 (upsampled from the common harmonized128 input). Values across configurations have different scales.','tab:quality_fwd')]:
        supplementary.append(latex(allmetrics,keys,None,title,label))
    (O/'SUPPLEMENTARY_TABLE.tex').write_text('\n\n'.join(supplementary)+'\n')
    notes(allmetrics,dino,agree,new)
    checks(new)
    figure(allmetrics)
    c.dump('STATUS.json',dict(status='complete',new_comparisons=500,FWD_level3_128=True,DINOv2_ViTL14=True,FWD_level4_256=True,previous_results_preserved=True,training=False,generation=False,classifier_changes=False,manuscript_changes=False))
    print(allmetrics[['metric','generator','mean','sample_sd_ddof1','rank']].to_string(index=False),flush=True)

def latex(df,keys,filename,title,label):
    headers={'FID':r'\shortstack{FID\\Inception-v3}','FRD_v1':r'\shortstack{FRD$_{v1}$\\radiomics}',L:r'\shortstack{FD-DINOv2\\ViT-L/14}',B:r'\shortstack{FD-DINOv2\\ViT-B/14}','FD-DINOv3':r'\shortstack{FD-DINOv3\\ViT-S/16}','FD-RAD-DINO':r'\shortstack{FD-RAD-DINO\\ViT-B/14}',F3:r'\shortstack{FWD Haar\\128, level 3}',F4:r'\shortstack{FWD Haar\\128, level 4}',F256:r'\shortstack{FWD Haar\\256, level 4}'}
    lines=[r'\begin{table*}[t]',r'\centering',r'\small',r'\caption{'+title+r' Mean $\pm$ sample SD across 20 draws of400 images per side. Lower is better within a column; raw scales differ. All new metrics reuse accepted FID indices; FRD$_{v1}$ retains its original stream.}',r'\label{'+label+'}',r'\begin{tabular}{l'+'r'*len(keys)+'}',r'\toprule','Generator & '+' & '.join(headers[k] for k in keys)+r' \\',r'\midrule']
    for g in c.NAMES.values():
        vals=[]
        for key in keys:
            r=df[(df.metric==key)&(df.generator==g)].iloc[0];v=f'{r["mean"]:.2f} \\pm {r.sample_sd_ddof1:.2f}'
            if r['rank']==1:v=r'\mathbf{'+v+'}'
            vals.append('$'+v+'$')
        lines.append((g+' (epoch1,400)' if g=='Clean MC-GAN' else g)+' & '+' & '.join(vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    text='\n'.join(lines).replace('of400','of 400').replace('epoch1,400','epoch 1,400').replace('level3','level 3').replace('level4','level 4').replace('at128','at 128').replace('at256','at 256').replace('harmonized128','harmonized 128')
    if filename:(O/filename).write_text(text+'\n')
    return text

def notes(allmetrics,dino,agree,new):
    lines=['# Final image-quality metric recommendations','','All numerical summaries use sample SD (ddof=1) across20 draws from fixed image pools. Rankings compare means within each configuration.','', '## FWD decomposition and resolution','']
    for key in [F3,F4,F256]:
        q=allmetrics[allmetrics.metric==key];winner=q.sort_values('rank').iloc[0]
        lines += [f'- {key}: {order(q)}. Lowest mean: {winner.generator}, {value(allmetrics,key,winner.generator)}.']
    lines += ['', 'Level4/128 → level3/128 rank changes: '+changes(allmetrics[allmetrics.metric==F4],allmetrics[allmetrics.metric==F3])+'.', 'Level3/128 → level4/256 rank changes: '+changes(allmetrics[allmetrics.metric==F3],allmetrics[allmetrics.metric==F256])+'.','','Use **Haar level3 at128×128** as the primary FWD configuration, following the [official resolution recommendation](https://github.com/BonnBytes/PyTorch-FWD#usage). Preserve level4/128 as the previous sensitivity result. The 256-pixel result uses bilinear upsampling of the same harmonized128 images and is an interpolation/resolution sensitivity experiment. It does not recover missing high-resolution detail. Do not interpret differences in absolute FWD across these settings as improvements on one shared scale.','', '## DINOv2 backbone','']
    for key in [B,L]:
        q=allmetrics[allmetrics.metric==key];winner=q.sort_values('rank').iloc[0]
        lines += [f'- {key}: {order(q)}. Lowest mean: {winner.generator}, {value(allmetrics,key,winner.generator)}.']
    lines += ['', 'ViT-B/14 → ViT-L/14 rank changes: '+changes(allmetrics[allmetrics.metric==B],allmetrics[allmetrics.metric==L])+'.','','The official ViT-L/14 final normalized CLS embedding has1024 dimensions, compared with768 for ViT-B/14. Its official processor configuration is identical to the accepted base processor. There is no additional L2 normalization. Checkpoint selection precedes scoring. Backbone sensitivity changes capacity and learned representation together; numerical FD magnitudes across the two backbones are not calibrated to a common scale.','', '## Sample-size sensitivity','']
    for key in [B,L]:
        q=dino[dino.metric==key];orders=[order(q[q.n==n]) for n in [200,400,1000]]
        lines += [f'- {key}: '+('same mean ordering at200,400 and1,000.' if len(set(orders))==1 else '; '.join(f'n={n}: {s}' for n,s in zip([200,400,1000],orders))+'.')]
    lines += ['', 'ViT-L/14 covariance rank is at most n−1 at all three sample sizes, including1,000<1,024. The accepted float64 SVD calculation evaluates singular empirical covariances directly; it does not add a diagonal ridge, whiten features or reduce dimension. Per-draw rank and correction diagnostics are saved. Nested image subsets are correlated. Stability across these sizes does not establish population-level unbiasedness.','', '## Agreement across metrics','',agree.to_markdown(index=False,floatfmt='.3f'),'','All metric orders, including disagreements:','']
    for key,q in allmetrics.groupby('metric',sort=False):lines += [f'- {key}: {order(q)}.']
    lines += ['', '## Main paper and Supplement','','Use FID, FRD_v1 and FD-DINOv2 **ViT-L/14** in the proposed main-paper table. The larger DINOv2 backbone matches the architecture recommended by the prior feature-FD literature; its placement is based on that evidence, rather than whether it favors a particular generator. Use the resolution-recommended **FWD Haar level3/128** when describing FWD. Put the full backbone and wavelet sensitivity tables, DINOv3 ViT-S/16 and RAD-DINO ViT-B/14 in the Supplement. The tables retain the FRD_v1 disagreement explicitly. Prior class-specific and BCDR findings remain in the previous package and are not replaced by these CBIS-only sensitivity checks.','','`MAIN_PAPER_TABLE.tex` and `SUPPLEMENTARY_TABLE.tex` require booktabs; neither changes the manuscript. All columns list their exact extractors or wavelet configurations. No metric is omitted from `FINAL_GENERATOR_RANKINGS.csv` based on its winner.','', '## Results paragraph','']
    best={k:allmetrics[allmetrics.metric==k].sort_values('rank').iloc[0].generator for k in [F3,L]}
    paragraph=(f'Using the same20 draws of400 images per side, the recommended FWD configuration (Haar level3,128×128) ranked {best[F3]} first ({value(allmetrics,F3,best[F3])}). '+f'The level3 ordering was {order(allmetrics[allmetrics.metric==F3])}; rank changes from level4 were {changes(allmetrics[allmetrics.metric==F4],allmetrics[allmetrics.metric==F3])}. '+f'FD-DINOv2 with official ViT-L/14 features ranked {best[L]} first ({value(allmetrics,L,best[L])}); its ordering was {order(allmetrics[allmetrics.metric==L])}. '+f'Rank changes from ViT-B/14 were {changes(allmetrics[allmetrics.metric==B],allmetrics[allmetrics.metric==L])}. '+ 'The sample-size sensitivity results are reported separately. FRD_v1 retained a different lowest-distance generator, SDXL (5.65 ±0.10), compared with CC-NET (7.24 ±0.84). Distances use representation-specific scales, and SDs describe image-subsampling variation rather than independent generator-training uncertainty.')
    stable_large=len({order(dino[(dino.metric==L)&(dino.n==n)]) for n in [200,400,1000]})==1
    paragraph=(f'Across20 accepted draws of400 images per side, CC-NET had the lowest mean FD-DINOv2 with official ViT-L/14 features ({value(allmetrics,L,"CC-NET")}) and the lowest FWD with the recommended Haar level3/128 configuration ({value(allmetrics,F3,"CC-NET")}). '+f'ViT-B/14 → ViT-L/14 rank changes were {changes(allmetrics[allmetrics.metric==B],allmetrics[allmetrics.metric==L])}; FWD level4/128 → level3/128 changes were {changes(allmetrics[allmetrics.metric==F4],allmetrics[allmetrics.metric==F3])}. '+f'DINOv2 ranked {order(allmetrics[allmetrics.metric==L])}; FWD ranked {order(allmetrics[allmetrics.metric==F3])}. '+('ViT-L/14 retained this ordering at200,400 and1,000 images. ' if stable_large else 'ViT-L/14 ordering changed with sample size (Supplement). ')+f'FWD level4/256 rank changes relative to level3/128 were {changes(allmetrics[allmetrics.metric==F3],allmetrics[allmetrics.metric==F256])}. '+ 'FRD_v1 retained a different winner, SDXL (5.65 ±0.10), versus CC-NET (7.24 ±0.84). Absolute scales differ across configurations; SDs describe image-subsampling variation, not independent generator-training uncertainty.')
    lines += [paragraph]
    replacements=[('across20','across 20'),('Across20','Across 20'),('of400','of 400'),('same20','same 20'),('Level3','Level 3'),('Level4','Level 4'),('level3','level 3'),('level4','level 4'),('level 3,128','level 3, 128'),('at128','at 128'),('at200,400','at 200, 400'),('and1,000','and 1,000'),('has1024','has 1,024'),('with768','with 768'),('including1,000','including 1,000'),('±0.','± 0.'),('harmonized128','harmonized 128')]
    text='\n'.join(lines)
    for a,b in replacements:text=text.replace(a,b);paragraph=paragraph.replace(a,b)
    (O/'FINAL_METRIC_RECOMMENDATIONS.md').write_text(text+'\n');(O/'RESULTS_PARAGRAPH.md').write_text(paragraph+'\n')

def checks(new):
    c.freeze()
    for r in json.loads((c.OLD/'ACCEPTED_ARTIFACT_HASHES.json').read_text()):assert c.sha(r['path'])==r['sha256']
    for r in c.accepted.rows(c.OLD/'INPUT_POOL_MANIFEST.csv'):
        if r['pool']!='bcdr':assert c.sha(r['path'])==r['sha256']
    for key,files in [(L,list((O/'features').glob(L+'_*.npz'))),(F3,list((O/'features').glob(F3+'_*.npy'))),(F256,list((O/'features').glob(F256+'_*.npy')))]:
        assert len(files)==6
        for p in files:assert c.sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
    cfg=json.loads((O/'DINOV2_LARGE_CONFIG.json').read_text());assert cfg['state_sha256_before']==cfg['state_sha256_after']
    assert cfg['feature_dim']==1024 and cfg['ViTB_processor_fields_identical'] and cfg['trainable_parameters']==0
    assert len(cfg['determinism_checks'])==6 and all(r['repeat_max_abs']==0 and r['preprocessing_equal'] for r in cfg['determinism_checks'])
    remote=json.loads((O/'REMOTE_CHECKPOINT_VERIFICATION.json').read_text());assert remote['match']
    diag=[]
    for key,df in new.items():
        for n,q in df.groupby('n'):
            diag.append(dict(metric=key,n=int(n),comparisons=len(q),negative_distance_corrections=int(q.negative_clamped.sum()),eigenvalue_corrections=int(q.eigenvalues_clipped.sum()) if 'eigenvalues_clipped' in q else 0,minimum_eigenvalue=float(q.minimum_eigenvalue.min()) if 'minimum_eigenvalue' in q else None,minimum_real_rank=int(q.rank_real.min()) if 'rank_real' in q else None,maximum_real_rank=int(q.rank_real.max()) if 'rank_real' in q else None))
    save('NUMERICAL_DIAGNOSTICS.csv',pd.DataFrame(diag))
    lines=['# Reproducibility checks','','**PASS:** all requested comparisons and optional256-pixel sensitivity completed.','','- Previous results, code, model files and feature caches were frozen before extraction and rehashed at completion; see `PREVIOUS_ARTIFACT_HASHES.json`. No accepted result was overwritten. Python import caches are excluded from the preservation inventory.','- All six input pools match the previous ordered manifests and SHA-256 values. Exactly3,000 images per generator, 1,500 per class; CBIS contains1,104 images. Source-manifest labels were verified against paths. Clean MC-GAN provenance links the saved pool to the accepted epoch-1,400 checkpoint.','- Every new400-image comparison uses the accepted FID generator draw: identical real indices across all five generators and equivalent synthetic indices across equal-sized pools. The saved nested200/400/1,000 plans are shared across DINOv2 backbones. Per-draw files are checked row-for-row against plans.','- Exactly100 new comparisons for each FWD configuration;300 for ViT-L/14 across three sample sizes. Every mean and sample SD was recalculated from20 per-draw values. Recalculated old ViT-B/14 and FWD128-level4 summaries match prior accepted means/SDs to1e−9.','- No files were silently excluded, no labels changed, and no generator-specific preprocessing introduced. RGB color is retained; exact grayscale-reference support reduction retains full synthetic RGB means and covariance traces.','- Frozen DINOv2 ViT-L/14: official revision/checkpoint below; final LayerNorm CLS1024; no extra L2 normalization; eval/inference mode and zero trainable parameters. Before/after state SHA-256 matches. Four images spanning both classes per pool give bitwise-identical repeated features and preprocessing in this environment.','- FWD uses the identical accepted transform function, support-reduction function, symmetric PSD calculation, numerical tolerances and packet aggregation. Only level changes for the required128-pixel comparison. The optional256-pixel condition upsamples the same harmonized inputs. Each packet coefficient bank is computed once, checked deterministic and hashed.','- The accepted Fréchet implementation uses float64 sample covariance (n−1) and an exact SVD/nuclear-norm Bures identity. Singular covariance is evaluated directly. No ridge, PCA, fitting or shrinkage is introduced. Negative distances within accepted roundoff tolerance would be clamped and counted; larger negatives fail.','- Independent numerical controls: ViT-L/14 actual400-image CC-NET comparison versus full1024×1024 covariance-product scipy sqrtm, self-distance control, and first/last wavelet packets versus full RGB SVD distance. Complex artifacts from the sqrtm control are explicitly recorded; production SVD and symmetric eigenvalue routes remain real-valued.','', '## Model source and settings','','```json',json.dumps(cfg,indent=2),'```','','## Numerical diagnostics','',pd.DataFrame(diag).to_markdown(index=False),'','FWD covariance eigenvalues below zero within the accepted tolerance are clipped to zero and counted; no correction is silent. These counts concern numerical operations, not excluded images. Rank deficiency of the full RGB packet covariance is expected because references are grayscale and sample sizes are finite.','', '## Controls and provenance','','See `DINOV2_LARGE_NUMERICAL_CONTROL.json`, `FWD_Haar_L3_128_NUMERICAL_CONTROLS.json`, `FWD_Haar_L4_256_NUMERICAL_CONTROLS.json`, `REMOTE_CHECKPOINT_VERIFICATION.json`, `FWD_OFFICIAL_SOURCE.json`, `DINOV2_LARGE_CONFIG.json` and per-cache JSON files. Model weights and features stay local; no weights/images are included in the review archive.','', '## Interpretation limits','','The20 repeats describe sampling sensitivity of fixed generators. They do not represent independent trained generators or justify training-run significance claims. Absolute distances across backbones, levels or resolutions are not calibrated to a common scale. Covariance rank deficiency is handled numerically but finite-sample bias is not removed. These metrics do not establish diagnostic accuracy, privacy or clinical realism. Prior FRD disagreement, class-specific changes and external BCDR exceptions remain relevant.','', '## Re-run','','Use the recorded Python interpreter to run `scripts/common.py`, `scripts/acquire_large.py`, `scripts/dino_large.py`, `scripts/fwd_sensitivity.py 3 128`, `scripts/fwd_sensitivity.py 4 256`, and `scripts/report.py`. Existing verified caches are reused. The previous evaluation supplies pinned metric code and ptwt1.0.1. No generator training, image generation, classifier modification or manuscript edit was performed.']
    text='\n'.join(lines)
    for a,b in [('optional256','optional 256'),('Exactly3','Exactly 3'),('contains1','contains 1'),('new400','new 400'),('nested200','nested 200'),('Exactly100','Exactly 100'),(';300','; 300'),('from20','from 20'),('to1e','to 1e'),('CLS1024','CLS 1024'),('required128','required 128'),('actual400','actual 400'),('full1024','full 1024'),('The20','The 20'),('ptwt1','ptwt 1')]:text=text.replace(a,b)
    (O/'REPRODUCIBILITY_CHECKS.md').write_text(text+'\n')
    c.dump('VERSIONS.json',dict(python=sys.version,executable=sys.executable,packages={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','numpy','scipy','Pillow','pandas','PyWavelets']}))
    for p in [c.OLD/'scripts/evaluate.py',c.OLD/'scripts/wavelet.py',c.OLD/'sources/BonnBytes--PyTorch-FWD/src/pytorchfwd/freq_math.py']:
        shutil.copy2(p,O/'sources'/('accepted_'+p.name))

def figure(df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=[B,L,F4,F3,F256]
    m=df.pivot(index='generator',columns='metric',values='rank').loc[list(c.NAMES.values()),keys].values
    fig,ax=plt.subplots(figsize=(8,3.8));ax.imshow(m,vmin=1,vmax=5,cmap='RdYlBu_r',aspect='auto')
    ax.set_yticks(range(5),list(c.NAMES.values()));ax.set_xticks(range(5),['DINOv2\nViT-B/14','DINOv2\nViT-L/14','FWD Haar\n128, level4','FWD Haar\n128, level3','FWD Haar\n256, level4'])
    for i in range(5):
        for j in range(5):ax.text(j,i,str(m[i,j]),ha='center',va='center',fontweight='bold',color='white' if m[i,j] in [1,5] else 'black')
    ax.set_title('Generator-rank sensitivity (1 = lowest distance)',loc='left');fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(O/('FINAL_RANK_SENSITIVITY.'+ext),dpi=350)
    plt.close(fig)
if __name__=='__main__':main()
