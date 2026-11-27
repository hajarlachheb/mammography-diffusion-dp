# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: ae179bb3d6277086ec6c557c1c3aae4d827b098de70a5a9bbbe3232d2ba69664
"""Publication outputs from locked, validation-selected models; no model selection."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import sys,json,csv
import numpy as np
from scipy.stats import t,spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
from prepare import ROOT,WS,sha,read,write,save
sys.path.insert(0,str(WS/'analysis/midl_reviewer_controls_20261109/scripts'))
from rc_stats import patient_of
from rc_stats_fast import metrics
ARMS=['Real','ccnet','sdxl','medfusion','pixart','clean_mcgan']
LABELS=dict(Real='Real',ccnet='CC-NET',sdxl='SDXL',medfusion='MedFusion',pixart='PixArt',clean_mcgan='Clean MC-GAN')
MET=['auroc','auprc_mal'];SEEDS=[42,43,44];B=10000
def load_predictions(p):
 rr=read(p)
 pred={r['class_name']+'/'+r['filename']:(int(r['malignant_label']),float(r['malignant_probability'])) for r in rr}
 assert len(pred)==len(rr)
 return pred
def main():
 assert (ROOT/'DECISIONS_LOCKED.json').exists()
 jobs=json.loads((ROOT/'JOBS.json').read_text());runs={};per=[];sources=[]
 for j in jobs:
  for ds in ['cbis_ddsm','bcdr']:
   p=Path(j['prediction_dir'])/f'predictions_{ds}_test_metrics.csv'
   pred=load_predictions(p)
   assert len(pred)==(402 if ds=='cbis_ddsm' else 1106)
   assert all(y==int(k.startswith('is_benign_false/')) and np.isfinite(v) and 0<=v<=1 for k,(y,v) in pred.items())
   keys=sorted(pred);y=np.array([pred[k][0] for k in keys]);v=np.array([pred[k][1] for k in keys]);mm=metrics(y,v)
   assert abs(mm['auroc']-roc_auc_score(y,v))<1e-12 and abs(mm['auprc_mal']-average_precision_score(y,v))<1e-12
   stored=json.loads((Path(j['prediction_dir'])/'test_metrics.json').read_text())['datasets'][ds]['malignant']
   assert abs(mm['auroc']-stored['auc_roc'])<1e-9 and abs(mm['auprc_mal']-stored['auc_prc'])<1e-9
   runs[j['arm'],j['seed'],ds]=pred
   per.append(dict(generator=LABELS[j['arm']],seed=j['seed'],dataset=ds,epsilon=1,delta=.0001,learning_rate=.001,AUROC=mm['auroc'],AUPRC=mm['auprc_mal'],run_directory=j['output']))
   sources.append(dict(generator=LABELS[j['arm']],seed=j['seed'],dataset=ds,path=str(p),sha256=sha(p)))
 write(ROOT/'PER_SEED_RESULTS.csv',per);write(ROOT/'provenance/PREDICTION_SOURCES.csv',sources)
 summary=[]
 for a in ARMS:
  for ds in ['cbis_ddsm','bcdr']:
   rows=[r for r in per if r['generator']==LABELS[a] and r['dataset']==ds];assert len(rows)==3
   for m in ['AUROC','AUPRC']:
    v=np.array([r[m] for r in rows]);sd=v.std(ddof=1);hw=t.ppf(.975,2)*sd/np.sqrt(3)
    summary.append(dict(generator=LABELS[a],dataset=ds,metric=m,mean=v.mean(),sample_sd=sd,n_seeds=3,seed_t95_low=v.mean()-hw,seed_t95_high=v.mean()+hw))
 write(ROOT/'GENERATOR_COMPARISON.csv',summary)
 contrasts=[];group_rows=[]
 pairs=[('ccnet',a) for a in ARMS[2:]]+[(a,'Real') for a in ARMS[1:]]
 for ds in ['cbis_ddsm','bcdr']:
  keys=sorted(runs['Real',42,ds]);y=np.array([runs['Real',42,ds][k][0] for k in keys])
  for pred in [runs[a,s,ds] for a in ARMS for s in SEEDS]:
   assert sorted(pred)==keys and [pred[k][0] for k in keys]==y.tolist()
  probs=np.array([[[runs[a,s,ds][k][1] for k in keys] for s in SEEDS] for a in ARMS])
  ids=np.array([patient_of(k) for k in keys]);units=np.unique(ids);groups=[np.flatnonzero(ids==u) for u in units]
  group_rows.append(dict(dataset=ds,images=len(keys),groups=len(units),grouping='CBIS patient' if ds=='cbis_ddsm' else 'reconstructed numeric BCDR ID; possible D01/D02 collisions'))
  def stat(ix):return np.array([[[metrics(y[ix],probs[a,s,ix])[m] for m in MET] for s in range(3)] for a in range(6)])
  point=stat(np.arange(len(y)));rng=np.random.default_rng(20261109);boot=[]
  for b in range(B):
   ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
   if len(np.unique(y[ix]))==2:boot.append(stat(ix).mean(1))
   if (b+1)%1000==0:print(ds,'bootstrap',b+1,flush=True)
  boot=np.array(boot);np.savez_compressed(ROOT/f'BOOTSTRAP_{ds}.npz',metrics=boot,arms=ARMS,metric_names=MET,seed=20261109,draws=B)
  for a,z in pairs:
   ai=ARMS.index(a);zi=ARMS.index(z)
   for mi,m in enumerate(MET):
    differences=point[ai,:,mi]-point[zi,:,mi];mu=differences.mean();sd=differences.std(ddof=1);hw=t.ppf(.975,2)*sd/np.sqrt(3)
    samples=boot[:,ai,mi]-boot[:,zi,mi];lo,hi=np.percentile(samples,[2.5,97.5]);adj=np.percentile(samples,[.625,99.375]);global_adj=np.percentile(samples,[.15625,99.84375])
    contrasts.append(dict(contrast=LABELS[a]+' minus '+LABELS[z],dataset=ds,metric='AUROC' if mi==0 else 'AUPRC',mean_difference=mu,paired_group_ci95_low=lo,paired_group_ci95_high=hi,paired_seed_sd=sd,seed_t95_low=mu-hw,seed_t95_high=mu+hw,seed42_difference=differences[0],seed43_difference=differences[1],seed44_difference=differences[2],ccnet_family_ci98p75_low=adj[0] if z!='Real' else '',ccnet_family_ci98p75_high=adj[1] if z!='Real' else '',ccnet_global_ci99p6875_low=global_adj[0] if z!='Real' else '',ccnet_global_ci99p6875_high=global_adj[1] if z!='Real' else '',bootstrap_requested=B,bootstrap_valid=len(boot),bootstrap_seed=20261109,groups=len(units)))
 write(ROOT/'PAIRED_CONTRASTS.csv',contrasts);write(ROOT/'checks/GROUPING.csv',group_rows)
 def get(a,ds,m):return next(r for r in summary if r['generator']==LABELS[a] and r['dataset']==ds and r['metric']==m)
 def fmt(a,ds,m):
  r=get(a,ds,m);return f"{r['mean']:.3f} $\\pm$ {r['sample_sd']:.3f}"
 table=['\\begin{table}[t]','\\centering','\\caption{Fixed-budget downstream classification ($\\epsilon=1$, $\\delta=10^{-4}$). Malignant-positive metrics are mean $\\pm$ sample SD across three matched seeds. All augmentation arms use 1,104 real and 3,000 synthetic patches; Real uses its accepted real-only DP schedule.}','\\label{tab:generator-downstream}','\\begin{tabular}{lcccc}','\\toprule',' & \\multicolumn{2}{c}{CBIS-DDSM} & \\multicolumn{2}{c}{BCDR} \\\\','Source & AUROC & AUPRC & AUROC & AUPRC \\\\','\\midrule']
 for a in ARMS:table.append(LABELS[a]+' & '+' & '.join(fmt(a,d,m) for d in ['cbis_ddsm','bcdr'] for m in ['AUROC','AUPRC'])+' \\\\')
 table+=['\\bottomrule','\\end{tabular}','\\end{table}']
 (ROOT/'MANUSCRIPT_TABLE.tex').write_text('\n'.join(table)+'\n')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 fig,axs=plt.subplots(2,2,figsize=(8.3,5.7),sharex=True)
 for ri,m in enumerate(['AUROC','AUPRC']):
  for ci,ds in enumerate(['cbis_ddsm','bcdr']):
   ax=axs[ri,ci]
   for x,a in enumerate(ARMS):
    r=get(a,ds,m);color='#b33c35' if a=='ccnet' else '#33658a' if a!='Real' else '#666666'
    ax.errorbar(x,r['mean'],yerr=r['sample_sd'],fmt='o',color=color,capsize=3,ms=5)
    vals=[p[m] for p in per if p['generator']==LABELS[a] and p['dataset']==ds]
    ax.scatter(x+np.array([-.12,0,.12]),vals,s=12,color=color,alpha=.5)
   ax.axhline(get('Real',ds,m)['mean'],color='#888888',lw=.8,ls='--');ax.set_ylabel(m);ax.grid(axis='y',alpha=.18)
   ax.set_title(('CBIS-DDSM test' if ci==0 else 'BCDR external test') if ri==0 else '')
   ax.set_xticks(range(6),[LABELS[a] for a in ARMS],rotation=30,ha='right')
 fig.suptitle('Frozen Swin-T at $\\epsilon=1$, $\\delta=10^{-4}$',fontsize=12)
 fig.text(.5,.01,'Points: seed mean; bars: sample SD over seeds 42, 43, 44; faint points: individual seeds.',ha='center',fontsize=8)
 fig.tight_layout(rect=[0,.04,1,.96])
 for ext in ['pdf','png']:fig.savefig(ROOT/f'GENERATOR_DOWNSTREAM.{ext}',dpi=400,bbox_inches='tight')
 conclusions=[]
 for ds in ['cbis_ddsm','bcdr']:
  for m in ['AUROC','AUPRC']:
   best=max(ARMS[1:],key=lambda a:get(a,ds,m)['mean']);cc=get('ccnet',ds,m)
   conclusions.append(f"{ds} {m}: highest generator mean is {LABELS[best]} ({get(best,ds,m)['mean']:.4f}); CC-NET is {cc['mean']:.4f} ± {cc['sample_sd']:.4f}.")
 for ds in ['cbis_ddsm','bcdr']:
  for m in ['AUROC','AUPRC']:
   r=next(r for r in contrasts if r['contrast']=='CC-NET minus Real' and r['dataset']==ds and r['metric']==m)
   conclusion='positive difference supported by the unadjusted paired interval' if r['paired_group_ci95_low']>0 else 'negative difference supported by the unadjusted paired interval' if r['paired_group_ci95_high']<0 else 'paired interval includes zero; improvement is not established'
   conclusions.append(f"CC-NET versus Real, {ds} {m}: {conclusion}; difference {r['mean_difference']:+.4f}. Real has a different dataset-size-dependent DP schedule.")
 interval_lines=[]
 for r in contrasts:
  line=f"{r['dataset']} {r['metric']}, {r['contrast']}: {r['mean_difference']:+.4f}, paired group 95% CI [{r['paired_group_ci95_low']:+.4f}, {r['paired_group_ci95_high']:+.4f}]; paired seed SD {r['paired_seed_sd']:.4f}."
  if r['ccnet_family_ci98p75_low']!='':line+=f" Four-comparison CI [{r['ccnet_family_ci98p75_low']:+.4f}, {r['ccnet_family_ci98p75_high']:+.4f}]."
  interval_lines.append(line)
 # Compare only completed harmonized FID/FRD summaries; exclude exposed historical MC-GAN.
 quality=[]
 qpath=WS/'analysis/harmonized_generator_quality_20261114/HARMONIZED_GENERATOR_QUALITY_SUMMARY.csv'
 raw_qrows=read(qpath)
 qrows=[dict(generator=r['Generator'],metric=m,mean=r[m+'_mean']) for r in raw_qrows for m in ['FID','FRD_v1']]
 save(ROOT/'checks/QUALITY_SOURCE_COLUMNS.json',dict(path=str(qpath),sha256=sha(qpath),rows=raw_qrows,clean_mcgan=read(WS/'analysis/clean_mcgan_quality_20261116/TABLE_READY.csv')))
 quality_text='Completed image-quality results are referenced in checks/QUALITY_SOURCE_COLUMNS.json; the historical exposed MC-GAN rows are excluded. Quality-to-downstream rank agreement requires matching the generator identifiers and metric direction; no quality score selected these classifiers.'
 # Automatically identify accepted summary columns, retaining raw evidence for review.
 if qrows:
  genkey=next((k for k in ['generator','pool','source','arm'] if k in qrows[0]),None)
  metkey=next((k for k in ['metric'] if k in qrows[0]),None)
  meankey=next((k for k in ['mean','metric_mean'] if k in qrows[0]),None)
  if genkey and metkey and meankey:
   mapping={'ccnet':'ccnet','cc-net':'ccnet','sdxl':'sdxl','medfusion':'medfusion','pixart':'pixart'}
   for qm in ['FID','FRD_v1']:
    qq={mapping[str(r[genkey]).lower()]:float(r[meankey]) for r in qrows if str(r[genkey]).lower() in mapping and r[metkey]==qm}
    clean=read(WS/'analysis/clean_mcgan_quality_20261116/TABLE_READY.csv');qq.update({'clean_mcgan':float(r['mean']) for r in clean if r['metric']==qm})
    if len(qq)==5:
     qorder=sorted(qq,key=qq.get)
     for ds in ['cbis_ddsm','bcdr']:
      for m in ['AUROC','AUPRC']:
       order=sorted(qq,key=lambda a:-get(a,ds,m)['mean']);rho=spearmanr([-qq[a] for a in qq],[get(a,ds,m)['mean'] for a in qq]).statistic
       quality.append(dict(quality_metric=qm,dataset=ds,downstream_metric=m,quality_best_to_worst=' > '.join(LABELS[a] for a in qorder),downstream_best_to_worst=' > '.join(LABELS[a] for a in order),spearman_rho=rho))
 # Extend rank agreement to every completed final metric configuration.
 finalq=WS/'analysis/midl_metric_final_validation_20261116/FINAL_GENERATOR_RANKINGS.csv'
 if finalq.exists():
  latest=read(finalq);quality=[]
  save(ROOT/'checks/FINAL_QUALITY_SOURCE.json',dict(path=str(finalq),sha256=sha(finalq),rows=latest))
  mapping={v:k for k,v in LABELS.items() if k!='Real'}
  for qm in sorted({r['metric'] for r in latest}):
   qq={mapping[r['generator']]:float(r['mean']) for r in latest if r['metric']==qm and r['generator'] in mapping}
   assert len(qq)==5,(qm,qq)
   qorder=sorted(qq,key=qq.get)
   for ds in ['cbis_ddsm','bcdr']:
    for m in ['AUROC','AUPRC']:
     order=sorted(qq,key=lambda a:-get(a,ds,m)['mean']);rho=spearmanr([-qq[a] for a in qq],[get(a,ds,m)['mean'] for a in qq]).statistic
     quality.append(dict(quality_metric=qm,dataset=ds,downstream_metric=m,quality_best_to_worst=' > '.join(LABELS[a] for a in qorder),downstream_best_to_worst=' > '.join(LABELS[a] for a in order),spearman_rho=rho))
 if quality:
  write(ROOT/'QUALITY_DOWNSTREAM_RANKS.csv',quality)
  quality_text='\n'.join(f"{r['quality_metric']} versus {r['dataset']} {r['downstream_metric']}: rank correlation {r['spearman_rho']:.2f}; quality order {r['quality_best_to_worst']}; downstream order {r['downstream_best_to_worst']}." for r in quality)
 para=(f"At $\\epsilon=1$ and $\\delta=10^{{-4}}$, CC-NET augmentation achieved malignant-positive AUROCs of {fmt('ccnet','cbis_ddsm','AUROC')} on CBIS-DDSM and {fmt('ccnet','bcdr','AUROC')} on BCDR across three training seeds. "
       f"The corresponding AUPRCs were {fmt('ccnet','cbis_ddsm','AUPRC')} and {fmt('ccnet','bcdr','AUPRC')}. ")
 for ds in ['cbis_ddsm','bcdr']:
  rr=[r for r in contrasts if r['dataset']==ds and r['metric']=='AUROC' and r['ccnet_family_ci98p75_low']!=''];wins=[r['contrast'].split(' minus ')[1] for r in rr if r['ccnet_family_ci98p75_low']>0];losses=[r['contrast'].split(' minus ')[1] for r in rr if r['ccnet_family_ci98p75_high']<0]
  para+=f"On {'CBIS-DDSM' if ds=='cbis_ddsm' else 'BCDR'}, paired group bootstrap intervals adjusted for four CC-NET comparisons supported higher AUROC than {', '.join(wins) if wins else 'none of the other generators'}"
  para+=(f" and lower AUROC than {', '.join(losses)}" if losses else '')+'. '
 for ds in ['cbis_ddsm','bcdr']:
  r=next(r for r in contrasts if r['contrast']=='CC-NET minus Real' and r['dataset']==ds and r['metric']=='AUROC')
  para+=f"The AUROC difference versus Real was {r['mean_difference']:+.3f} on {'CBIS-DDSM' if ds=='cbis_ddsm' else 'BCDR'} (paired 95\\% CI {r['paired_group_ci95_low']:+.3f} to {r['paired_group_ci95_high']:+.3f}). "
 para+='These intervals condition on the trained models; training-seed SDs are reported separately. Historical diffusion provenance and reconstructed BCDR groups limit interpretation.'
 (ROOT/'MANUSCRIPT_RESULTS.md').write_text(para+'\n')
 stats='''Paired whole-group bootstrap follows the accepted procedure: CBIS patient IDs; reconstructed BCDR numeric filename IDs; NumPy default_rng(20261109); single-class draws skipped. Each of 10,000 draws is identical across all six sources and all three seeds. The statistic averages three seed-specific metric differences, without probability ensembling or seed resampling. Percentile 95% intervals quantify test-sampling uncertainty conditional on these fits. Sample SD and Student-t intervals (df=2) for paired seed differences are separate and imprecise with three seeds. BCDR IDs may collide across D01/D02 and were not fully validated against metadata; its group intervals depend on this reconstruction.

Multiplicity sensitivity uses Bonferroni 98.75% percentile intervals for four CC-NET contrasts within each dataset/metric family. Additional 99.6875% intervals cover all sixteen CC-NET contrasts across both datasets and metrics. Bootstrap intervals are approximate; adjusted extreme quantiles are less precise. No test metric selects checkpoints, learning rate, seeds, source or training schedule. Real contrasts are reported descriptively without a blanket adjusted superiority claim. Non-significant intervals do not establish equivalence. Image-quality subsample SDs and training-seed SDs have different meanings.
'''
 (ROOT/'STATISTICAL_ANALYSIS.md').write_text(stats+'\n'+'\n\n'.join(interval_lines)+'\n')
 (ROOT/'FINAL_REPORT.md').write_text('# Fixed-budget generator downstream comparison\n\n'+'\n\n'.join(conclusions)+'\n\n'+para+'\n\n'+quality_text+'\n\n'+stats+'\nSee GENERATOR_PROVENANCE.md and EXPERIMENT_CONFIGS.md for provenance and schedule limitations. Only the fixed epsilon=1, LR=0.001, three-seed benchmark was run. Accepted experiments and Overleaf were unchanged.\n')
 save(ROOT/'checks/FINAL_VALIDATION.json',dict(per_seed_rows=len(per),summary_rows=len(summary),contrast_rows=len(contrasts),expected=(36,24,36),identical_images_labels=True,malignant_metrics_recomputed=True,complete=True))
 assert (len(per),len(summary),len(contrasts))==(36,24,36)
 print('ALL PUBLICATION OUTPUTS COMPLETE',flush=True)
from pathlib import Path
if __name__=='__main__':main()
