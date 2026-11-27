#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: aae5a782c56ab9776ffe73db2c7ec4c4e8fea1e20b3667670f66e4fa594f2956
"""Report only completed runs; preserve missing settings and separate uncertainty sources."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT.parents[1]
sys.path.insert(0,str(BASE/'analysis/midl_reviewer_controls_20261109/scripts'))
from rc_stats import load_swin_preds,patient_of
from rc_stats_fast import metrics,paired_bootstrap_all
from opacus.accountants import RDPAccountant
ARMS=('Real','Mixed','RealMatched'); DS=('cbis_ddsm','bcdr'); MET=('auroc','auprc_mal')
DELTAS=(1e-7,1e-6,1e-5,1e-4,.01,.1); PF=Path('$MDP_RESULTS/paper_final')
with open(ROOT/'DELTA_NOISE_CALIBRATION.csv') as f:
 CAL={(r['arm'],float(r['delta'])):r for r in csv.DictReader(f)}
def dump(rows,name):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with open(ROOT/name,'w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def source(a,d,s):
 if d is None:return ROOT/'runs'/f'{a}_NONPRIVATE_lr1e-3_seed{s}'
 if d==1e-4:return PF/f'task1_lr_check/runs/{a}_lr1e-3_eps6_seed{s}'
 tag=f'{d:.0e}'.replace('e-0','e-')
 return (ROOT/'runs' if d>.0001 else PF/'delta_ablation/swin_runs')/f'{a}_eps6_delta{tag}_lr1e-3_seed{s}'
rows=[]; pred={}; lookup={}; missing=[]
for d in (*DELTAS,None):
 for a in ARMS:
  for s in (42,43,44):
   p=source(a,d,s)
   if not (p/'test_metrics.json').exists() or not (p/'training_results.json').exists():
    missing.append(dict(arm=a,delta=d,seed=s,path=str(p)));continue
   tr=json.loads((p/'training_results.json').read_text());tm=json.loads((p/'test_metrics.json').read_text());args=tr['rc_args'];dp=tr['rc_dp_setup'];ep=tm['epoch']
   assert args['learning_rate']==.001 and args['epochs']==300 and len(tr['train_loss'])==300
   assert args['head_type']=='ref_mlp' and args['freeze_backbone'] and args['unfreeze_last_n']==1
   assert args['optimizer']=='adamw' and args['weight_decay']==1e-8
   if d is not None:
    assert args['delta']==d and dp['max_grad_norm']==1 and args['dp_accountant']=='rdp'
    assert 4.5<=tr['epsilon'][ep]<=6.3 and tr['epsilon'][-1]<=6
   else:
    assert args['no_dp'] and not args['enable_dp'] and dp is None
    assert not tr['epsilon']
    selected=max(range(300),key=lambda i:(tr['val_auprc'][i],-tr['val_loss'][i]))
    assert ep==selected,(p,ep,selected)
   if dp:
    expected=9 if a=='Real' else 33
    assert dp['steps_per_epoch']==expected and abs(dp['sample_rate']-1/expected)<1e-12
    assert dp['n_train']==(4104 if a=='Mixed' else 1104)
    assert abs(dp['noise_multiplier']-float(CAL[a,d]['sigma']))<1e-12
    accountant=RDPAccountant();accountant.history=[(dp['noise_multiplier'],dp['sample_rate'],300*expected)]
    assert abs(accountant.get_epsilon(d)-tr['epsilon'][-1])<6e-6
   log=(p/'train.log').read_text(errors='ignore')
   assert 'Trainable parameters: 296,066' in log
   assert 'Learning rates: backbone=0.001, head=0.001' in log
   realized=sum(x.get('logical_steps',0) for x in tr.get('grad_diag',[]) if isinstance(x,dict))
   if dp and realized:assert realized==300*dp['steps_per_epoch']
   r=dict(arm=a,delta=d,privacy='NONPRIVATE' if d is None else ('weak_privacy_exploratory' if d>.0001 else 'DP'),seed=s,source_path=str(p),config_path=str(p/'job.json'),checkpoint_path=str(p/'best_model.pth'),target_epsilon=6 if d else None,achieved_epsilon_full=tr['epsilon'][-1] if d else None,achieved_epsilon_selected=tr['epsilon'][ep] if d else None,sigma=dp['noise_multiplier'] if dp else 0,sampling_rate=dp['sample_rate'] if dp else None,optimizer_updates=300*dp['steps_per_epoch'] if dp else 300*int(np.ceil((4104 if a=='Mixed' else 1104)/args['batch_size'])),updates_from_grad_diagnostics=realized or None,completed_epochs=len(tr['train_loss']),selected_epoch_1based=ep+1,validation_selection_metric='benign AUPRC',validation_selected_value=tr['val_auprc'][ep],learning_rate=.001,optimizer='AdamW',weight_decay=1e-8,config_json=json.dumps(args,sort_keys=True))
   for ds in DS:
    pp=load_swin_preds(p,ds);pred[a,d,s,ds]=pp;ks=sorted(pp);mm=metrics([pp[k][0] for k in ks],[pp[k][1] for k in ks])
    for met in MET:
     stored=tm['datasets'][ds]['malignant']['auc_roc' if met=='auroc' else 'auc_prc']
     assert abs(mm[met]-stored)<1e-4
     r[f'{ds}_{met}']=mm[met]
   rows.append(r);lookup[a,d,s]=r
dump(rows,'DELTA_ALL_RUNS.csv');(ROOT/'MISSING_RUNS.json').write_text(json.dumps(missing,indent=2))
summary=[]
for d in (*DELTAS,None):
 for a in ARMS:
  rr=[r for r in rows if r['arm']==a and r['delta']==d]
  if not rr:continue
  r=dict(arm=a,delta=d,privacy=rr[0]['privacy'],n_seeds=len(rr),sigma=rr[0]['sigma'])
  for ds in DS:
   for met in MET:
    v=[x[f'{ds}_{met}'] for x in rr];r[f'{ds}_{met}_mean']=np.mean(v);r[f'{ds}_{met}_sd']=np.std(v,ddof=1) if len(v)>1 else None
  summary.append(r)
dump(summary,'DELTA_SUMMARY.csv')
contrasts=[]
if '--bootstrap' in sys.argv:
 pairs=[]
 for d in DELTAS:
  pairs.extend([(f'Mixed minus {a}','Mixed',d,a,d) for a in ('Real','RealMatched')])
 for a in ARMS:
  pairs.extend([('delta effect vs 1e-4',a,d,a,1e-4) for d in DELTAS if d!=1e-4])
  pairs.extend([('DP minus nonprivate',a,d,a,None) for d in DELTAS])
 pairs.extend([(f'nonprivate Mixed minus {a}','Mixed',None,a,None) for a in ('Real','RealMatched')])
 for label,a,d,b,e in pairs:
  if not all((x,z,s) in lookup for x,z in ((a,d),(b,e)) for s in (42,43,44)):continue
  for ds in DS:
   pa=[pred[a,d,s,ds] for s in (42,43,44)];pb=[pred[b,e,s,ds] for s in (42,43,44)];ks=sorted(pa[0])
   for pp in pa+pb:
    assert sorted(pp)==ks and all(pp[k][0]==pa[0][k][0] for k in ks)
   boot=paired_bootstrap_all(ks,pa,pb,B=1000,seed=20261109,cluster=True)
   for met in MET:
    v=np.array([lookup[a,d,s][f'{ds}_{met}']-lookup[b,e,s][f'{ds}_{met}'] for s in (42,43,44)])
    mu=v.mean();sd=v.std(ddof=1);half=t.ppf(.975,2)*sd/np.sqrt(3)
    contrasts.append(dict(comparison=label,arm_a=a,delta_a=d,arm_b=b,delta_b=e,dataset=ds,metric=met,mean_difference=mu,seed_sd=sd,seed_t95_low=mu-half,seed_t95_high=mu+half,test_group_boot95_low=boot[met][1],test_group_boot95_high=boot[met][2],bootstrap_valid=boot[met][3],test_groups=len(set(map(patient_of,ks))),group_source='patient IDs' if ds=='cbis_ddsm' else 'reconstructed patients',seed42=v[0],seed43=v[1],seed44=v[2]))
 dump(contrasts,'DELTA_PAIRED_CONTRASTS.csv')
elif (ROOT/'DELTA_PAIRED_CONTRASTS.csv').exists():
 with open(ROOT/'DELTA_PAIRED_CONTRASTS.csv') as f:contrasts=list(csv.DictReader(f))
else:dump([dict(status='pending bootstrap analysis')],'DELTA_PAIRED_CONTRASTS.csv')
fig,axs=plt.subplots(1,2,figsize=(11,4),sharey=True)
for ax,ds in zip(axs,DS):
 for a in ARMS:
  rr=[r for r in summary if r['arm']==a and r['delta'] is not None and r['n_seeds']==3]
  ax.errorbar([r['delta'] for r in rr],[r[f'{ds}_auroc_mean'] for r in rr],yerr=[r[f'{ds}_auroc_sd'] for r in rr],marker='o',capsize=3,label=a)
 ax.set_xscale('log');ax.set_xlim(5e-8,.2);ax.axvspan(.005,.2,color='orange',alpha=.12);ax.text(.015,.97,'Weak privacy',transform=ax.get_xaxis_transform(),va='top');ax.set_title('CBIS-DDSM' if ds=='cbis_ddsm' else 'BCDR');ax.set_xlabel('δ');ax.grid(alpha=.2)
axs[0].set_ylabel('AUROC (mean ± sample SD, 3 seeds)');axs[1].legend();fig.tight_layout();fig.savefig(ROOT/'DELTA_AUROC.png',dpi=200);plt.close(fig)
with open(ROOT/'DELTA_NOISE_CALIBRATION.csv') as f:cal=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(6,4))
for a in ('Real','Mixed'):
 rr=[r for r in cal if r['arm']==a and r['status']=='supported'];ax.plot([float(r['delta']) for r in rr],[float(r['sigma']) for r in rr],'o-',label=a)
ax.set_xscale('log');ax.axvspan(.005,.2,color='orange',alpha=.12);ax.set_xlabel('δ (ε target = 6)');ax.set_ylabel('Calibrated noise multiplier σ');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(ROOT/'DELTA_NOISE.png',dpi=200);plt.close(fig)
complete=sum(r['delta'] in (.01,.1) for r in rows);npcomplete=sum(r['delta'] is None for r in rows)
lines=['# Extended δ ablation',f'\nStatus: {complete}/18 new DP runs and {npcomplete}/9 separate non-private runs completed. Missing runs are listed in MISSING_RUNS.json. Figures show completed three-seed settings only. No missing result is imputed.', '\nThe accepted 36 original runs are reused without modification. Exact paths, checkpoint paths and complete saved arguments are in DELTA_ALL_RUNS.csv; source hashes are in SOURCE_HASHES.json.', '\n## Protocol','Frozen ImageNet Swin-T; Linear(768,384), LeakyReLU(0.2), Linear(384,2); 296,066 trainable parameters. AdamW, lr 0.001, weight decay 1e-8; 300 epochs; label smoothing 0.1; accepted augmentation and normalization. DP clipping norm 1, Poisson sampling, RDP accountant. Real: N=1104, q=1/9, 2700 updates; Mixed: N=4104 (1104 real + fixed 3000 synthetic), q=1/33, 9900 updates; matched Real: N=1104, q=1/33, 9900 updates. Validation benign AUPRC selects checkpoints with ε in [4.5,6.3]. Non-private runs use the same validation metric without an ε selection restriction.', '\n## Privacy interpretation',r'Approximate DP requires Pr[M(D)∈S] ≤ exp(ε) Pr[M(D′)∈S] + δ for adjacent datasets. At δ=1 the right side is at least 1, while the left side is at most 1. Every mechanism satisfies it; it imposes no restriction. We never calibrate or label non-private training as ε=6, δ=1.', '\nδ=0.01 and 0.1 are exploratory weak-privacy settings: they exceed 1/1104≈0.000906 by factors 11.04 and 110.4, and 1/4104≈0.000244 by 41.04 and 410.4. The guarantee concerns record-level classifier-head training, not patient-level privacy or the non-private CC-NET generator. Validation selection is inherited; a privacy guarantee for the entire selection/release procedure is not established here.', '\nSources: [DP definition](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf); [Opacus calibration](https://opacus.ai/api/_modules/opacus/accountants/utils.html).', '\n## Table A: completed settings','|Arm|δ|σ|CBIS AUROC|CBIS malignant AUPRC|BCDR AUROC|BCDR malignant AUPRC|','|---|---|---|---|---|---|---|']
for r in summary:
 vals=[f"{r[f'{ds}_{met}_mean']:.4f} ± {r[f'{ds}_{met}_sd']:.4f}" if r['n_seeds']>1 else f"{r[f'{ds}_{met}_mean']:.4f} (n=1)" for ds in DS for met in MET]
 lines.append('|'+ '|'.join([r['arm'],str(r['delta']) if r['delta'] else 'NONPRIVATE',f"{r['sigma']:.6f}",*vals])+'|')
lines+=['\n## Paired effects and uncertainty','DELTA_PAIRED_CONTRASTS.csv reports all available paired effects, sample SD of three paired seed differences, seed t intervals (df=2), and 1000 paired patient/group bootstrap intervals (seed 20261109). Each resample is shared by arms and seeds; the statistic averages within-seed metric differences. BCDR groups use the established reconstructed-patient mapping. Bootstrap intervals describe test sampling conditional on these trained seeds; seed variability is separate. No multiplicity adjustment or equivalence test is applied.','\n|Contrast|Dataset|Metric|Difference|Test group 95% CI|Seed SD|','|---|---|---|---|---|---|']
for r in contrasts:
 if 'mean_difference' not in r:continue
 lines.append(f"|{r['arm_a']} δ={r['delta_a']} − {r['arm_b']} δ={r['delta_b']}|{r['dataset']}|{r['metric']}|{float(r['mean_difference']):+.4f}|[{float(r['test_group_boot95_low']):+.4f}, {float(r['test_group_boot95_high']):+.4f}]|{float(r['seed_sd']):.4f}|")
lines+=['\n## Interpretation','An interval containing zero does not establish equivalence. No equivalence margin was prespecified. Descriptive ranges below concern this classifier-head setting only. '+('All 18 DP extension runs are complete.' if complete==18 else 'The larger-δ question remains pending until all 18 new DP runs pass validation.'),'\nEach row below gives the full range of mean changes relative to δ=1e-4, the largest absolute change, and that change divided by the baseline between-seed sample SD. Ratios below 1 describe scale; they do not negate evidence in paired intervals. “Protective” covers δ=1e-5 to 1e-7; “weak” covers completed δ=0.01/0.1.','|Arm|Dataset|Metric|Range of δ means|Baseline seed SD|Protective change range|Weak change range|Largest change / baseline SD|','|---|---|---|---|---|---|---|---|']
for a in ARMS:
 for ds in DS:
  for met in MET:
   rr=[r for r in summary if r['arm']==a and r['delta'] is not None and r['n_seeds']==3]
   b=next(r for r in rr if r['delta']==1e-4);key=f'{ds}_{met}_mean';sd=b[f'{ds}_{met}_sd'];vals=[r[key] for r in rr]
   ranges=[]
   for weak in (False,True):
    v=[r[key]-b[key] for r in rr if r['delta']!=1e-4 and (r['delta']>.0001)==weak]
    ranges.append(f'[{min(v):+.4f}, {max(v):+.4f}]' if v else 'pending')
   ratio=max(abs(v-b[key]) for v in vals)/sd if sd else float('nan')
   lines.append(f'|{a}|{ds}|{met}|[{min(vals):.4f}, {max(vals):.4f}]|{sd:.4f}|{ranges[0]}|{ranges[1]}|{ratio:.3f}|')
lines+=['\nThe paired contrast table supplies the corresponding effect-specific uncertainty. Compare signs and magnitudes across the two datasets and three arms; do not pool their responses into a single “unchanged” claim. Any practical trade-off requires a utility gain large enough to justify the markedly weaker δ, and cannot be inferred from reduced σ alone.']
lines+=['\n## Numerical answers by arm','For each endpoint below, a test-bootstrap interval excluding zero indicates a detectable difference conditional on the three trained seeds. Intervals are unadjusted for multiple comparisons. Seed t intervals remain in the contrast CSV.']
for a in ARMS:
 for d in (1e-7,.01,.1):
  cc=[r for r in contrasts if r['arm_a']==a and r['arm_b']==a and r.get('delta_a') not in (None,'','None') and float(r['delta_a'])==d and r.get('delta_b') not in (None,'','None') and float(r['delta_b'])==1e-4]
  if not cc:
   lines.append(f'\n{a}, δ={d} versus 1e-4: pending.');continue
  for met in MET:
   c=[r for r in cc if r['metric']==met]
   if len(c)!=2:continue
   same=np.sign(float(c[0]['mean_difference']))==np.sign(float(c[1]['mean_difference']))
   details=[]
   for r in c:
    lo=float(r['test_group_boot95_low']);hi=float(r['test_group_boot95_high']);mu=float(r['mean_difference'])
    details.append(f"{r['dataset']} {mu:+.4f} [95% CI {lo:+.4f}, {hi:+.4f}]; "+('interval excludes zero' if lo>0 or hi<0 else 'interval includes zero'))
   lines.append(f"\n{a}, δ={d}, {met}: "+'; '.join(details)+f'. Mean directions {"agree" if same else "differ"} across datasets.')
for a in ('Real','Mixed','RealMatched'):
 c=[r for r in cal if r['arm']==a];base=next(float(r['sigma']) for r in c if float(r['delta'])==1e-4)
 for r in c:
  if float(r['delta']) in (.01,.1) and r['status']=='supported': lines.append(f"\n{a}: at δ={r['delta']}, σ={float(r['sigma']):.6f}, a {100*(1-float(r['sigma'])/base):.2f}% reduction from δ=1e-4.")
(ROOT/'DELTA_EXTENSION_REPORT.md').write_text('\n'.join(lines)+'\n')
recommend=['# Manuscript recommendations','Do not include δ=1 as a private condition. Report the non-private boundary separately, and identify δ=0.01/0.1 as weak privacy. No formal equivalence claim is supported. '+('The DP extension is complete.' if complete==18 else 'The DP extension is pending.')+f' Non-private comparisons: {npcomplete}/9 complete. The manuscript is unchanged.','\nResults paragraph'+(':' if not missing and '--bootstrap' in sys.argv else ' (provisional until all runs and paired analysis complete):')]
parts=[]
for a in ARMS:
 for ds in DS:
  rr=[r for r in contrasts if r['arm_a']==a and r['arm_b']==a and r.get('delta_a') not in (None,'','None') and float(r['delta_a'])==1e-7 and r.get('delta_b') not in (None,'','None') and float(r['delta_b'])==1e-4 and r['dataset']==ds]
  for r in rr:
   if r['metric']=='auroc':parts.append(f"{a} {ds}: {float(r['mean_difference']):+.4f} (95% CI {float(r['test_group_boot95_low']):+.4f} to {float(r['test_group_boot95_high']):+.4f})")
tail='Larger δ values weaken the privacy guarantee; results at δ=10⁻² and 10⁻¹ are pending.'
if complete==18:
 v=[r[f'{ds}_auroc_mean']-next(b[f'{ds}_auroc_mean'] for b in summary if b['arm']==r['arm'] and b['delta']==1e-4) for r in summary if r['delta'] in (.01,.1) and r['n_seeds']==3 for ds in DS]
 tail=f'Increasing δ to 10⁻² or 10⁻¹ changed mean AUROC by {min(v):+.4f} to {max(v):+.4f} relative to 10⁻⁴ across arms and datasets. These exploratory settings weaken the privacy guarantee. These descriptive changes do not establish equivalence.'
 tail+=(' Refreshed paired intervals are reported in the contrast table.' if '--bootstrap' in sys.argv else ' Paired intervals for the new conditions await the final bootstrap refresh.')
recommend.append('Reducing δ from 10⁻⁴ to 10⁻⁷ at ε=6 changed AUROC by '+ '; '.join(parts)+'. Intervals use paired patient/group test bootstraps; seed variability is reported separately. '+tail+' Findings apply to classifier-head DP-SGD.' if parts else 'Pending paired bootstrap analysis.')
(ROOT/'MANUSCRIPT_RECOMMENDATIONS.md').write_text('\n\n'.join(recommend)+'\n')
print(f'Completed: {len(rows)} runs; extension {complete}/18; nonprivate {npcomplete}/9',flush=True)
