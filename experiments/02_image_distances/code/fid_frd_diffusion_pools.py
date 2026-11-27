# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 6479b5d3323519f6057b96927437ce6287503432fcc8a4f70f16855819f866ff
"""Evidence-preserving Phase-C reproduction and five-pool extension. No training/sampling of images."""
import os
for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_k]='8'
import sys,json,csv,hashlib,shutil,re,importlib.util,platform,datetime,traceback,contextlib,io
from pathlib import Path
import numpy as np
from functools import lru_cache
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/harmonized_generator_quality_20261114'
DATA=ROOT.parent/'data'
PHASE=ROOT/'analysis/midl_final_experiment_preparation_v1'
SETS={'cbis_train':'cbis-ddsm/train','ccnet':'synthetic_ldm_ccnet','mcgan':'synthetic_mcgan','sdxl':'synthetic_ldm_sdxl','medfusion':'synthetic_ldm_medfusion','pixart':'synthetic_ldm_pixart_corrected'}
SEEDS={'FID':20261029,'FRD_v1':20261030}
GENS=['ccnet','mcgan','sdxl','medfusion','pixart']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)))
def csvwrite(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
@lru_cache(None)
def files(k):return sorted(p for c in ['is_benign_false','is_benign_true'] for p in (DATA/SETS[k]/c).glob('*.png'))
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def snapshot(path):
    path=Path(path);dest=OUT/'sources'/str(path).lstrip('/');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    return {'original_path':str(path),'archive_path':str(dest.relative_to(OUT)),'bytes':path.stat().st_size,'sha256':sha(path)}
def prepare():
    OUT.mkdir(exist_ok=True)
    for sub in ['features','logs','pylib']:(OUT/sub).mkdir(exist_ok=True)
    link=OUT/'pylib/pytorch_fid'
    if not link.exists():link.symlink_to('$MDP_VENV/lib/python3.12/site-packages/pytorch_fid',target_is_directory=True)
    source=[snapshot(__file__)]
    for p in (PHASE/'scripts').glob('C[12]*.py'):source.append(snapshot(p))
    for p in (PHASE/'phaseC_quality').glob('*'):
        if p.suffix in ['.json','.csv']:source.append(snapshot(p))
    rows=[];summ=[]
    for k in SETS:
        ps=files(k);assert len(ps)>=400,(k,len(ps));counts={};dims={}
        for p in ps:
            with Image.open(p) as im:
                im.load();a=np.asarray(im);w,h=im.size;mode=im.mode
                identical=(a.ndim==2 or (a.shape[2]==3 and np.array_equal(a[:,:,0],a[:,:,1]) and np.array_equal(a[:,:,1],a[:,:,2])))
                # Record colored inputs; FRD extension awaits explicit color-policy selection.
            counts[p.parent.name]=counts.get(p.parent.name,0)+1;dk=f'{w}x{h}:{mode}';dims[dk]=dims.get(dk,0)+1
            rows.append({'pool':k,'path':str(p),'class':p.parent.name,'width':w,'height':h,'mode':mode,'rgb_channels_identical':identical,'bytes':p.stat().st_size,'sha256':sha(p),'valid':True})
        # Fail on extra image formats rather than silently omitting them.
        known=set(ps)
        extra=[str(p) for p in (DATA/SETS[k]).rglob('*') if p.suffix.lower() in ['.jpg','.jpeg','.tif','.tiff','.bmp'] or (p.suffix.lower()=='.png' and p not in known)]
        assert not extra,(k,extra)
        summ.append({'pool':k,'path':str(DATA/SETS[k]),'count':len(ps),'class_counts':counts,'dimensions':dims,'invalid_images':0})
    csvwrite('INPUT_POOL_MANIFEST.csv',rows);dump('INPUT_POOL_SUMMARY.json',summ)
    # Replay RNG consumption preceding the accepted CC-NET row, preserving both original streams.
    # Each real-half comparison creates a new patient partition per draw (as in Phase C).
    manifests=[];plans={};states=[]
    for metric,seed in SEEDS.items():
        rng=np.random.default_rng(seed);base=[]
        ps=np.array([re.search(r'P_\d{5}',p.name).group(0) for p in files('cbis_train')])
        for r in range(20):
            state=rng.bit_generator.state;up=rng.permutation(np.unique(ps));mask=np.isin(ps,up[:len(up)//2]);assert min(mask.sum(),(~mask).sum())>=400
            a=rng.choice(np.flatnonzero(mask),400,replace=False);b=rng.choice(np.flatnonzero(~mask),400,replace=False)
            assert not set(ps[a])&set(ps[b]);base.append({'real':a.tolist(),'other':b.tolist(),'partition_A_patients':up[:len(up)//2].tolist(),'partition_B_patients':up[len(up)//2:].tolist()})
            states.append({'metric':metric,'comparison':'real_train_A_B','draw':r,'state_before':state})
        for n1,n2 in [(1104,402),(1104,1106)]+([(3000,1104)] if metric=='FID' else []):
            for r in range(20):rng.choice(n1,400,replace=False);rng.choice(n2,400,replace=False)
        draws=[]
        for r in range(20):
            state=rng.bit_generator.state
            if metric=='FID':syn=rng.choice(3000,400,replace=False);real=rng.choice(1104,400,replace=False)
            else:real=rng.choice(1104,400,replace=False);syn=rng.choice(3000,400,replace=False)
            draws.append({'real':real.tolist(),'other':syn.tolist()});states.append({'metric':metric,'comparison':'ccnet_accepted_and_shared_extension','draw':r,'state_before':state})
        plans[metric]={'baseline':base,'generator':draws}
        for comp in ['real_train_A_B']+GENS:
            for r,d in enumerate(base if comp=='real_train_A_B' else draws):
                for side,key,idx in [('real','cbis_train',d['real']),('other','cbis_train' if comp=='real_train_A_B' else comp,d['other'])]:
                    pp=files(key)
                    for order,i in enumerate(idx):
                        assert i<len(pp)
                        manifests.append({'metric':metric,'seed':seed,'comparison':comp,'draw':r,'side':side,'order':order,'pool':key,'pool_index':i,'path':str(pp[i]),'class':pp[i].parent.name})
    dump('SAMPLING_PLAN.json',plans);dump('RNG_STATES.json',states);csvwrite('SAMPLED_IMAGE_MANIFEST.csv',manifests)
    dump('PROTOCOL.json',{'N':400,'R':20,'seeds':SEEDS,'class_policy':'uniform pooled sampling without replacement; unstratified, no forced balance; balanced synthetic source pools, empirical real proportions','extension':'reuse CC-NET accepted real indices and synthetic indices for each equal-size generator pool; identical real reference per metric/draw','FID_preprocessing':'RGB then PIL bilinear 128 if necessary, accepted internal Inception resize 299','FRD_preprocessing':'identical RGB channels -> channel0, PIL bilinear128; L128 used directly','FRD':'frd_score 1.0.1 defaults v1; D1 real zscore; log(d_F^2); invalid feature processing unchanged; fail if any NaN image row would be removed','gate_tolerances':{'fid_mean_sd_abs':0.001,'frd_mean_sd_abs':0.0001},'CPU_threads':8,'FRD_workers':8,'historical_artifacts_preserved':True})
    csvwrite('SOURCE_MANIFEST.csv',source)
    print('PREPARED',summ,flush=True)
def versions(metric):
    import importlib.metadata as md
    names=['numpy','scipy','Pillow']+(['torch','torchvision','pytorch-fid'] if metric=='FID' else ['frd-score','pyradiomics','SimpleITK','PyWavelets'])
    vs={}
    for n in names:
        try:vs[n]=md.version(n)
        except md.PackageNotFoundError:
            matching=[d for d in md.distributions(path=['$MDP_VENV/lib/python3.12/site-packages']) if d.metadata['Name'].lower().replace('_','-')==n.lower().replace('_','-')]
            vs[n]=matching[0].version+' (imported through recorded package symlink)' if matching else 'not found'
    dump(f'VERSIONS_{metric}.json',{'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':vs})
def fid_features(k,accepted):
    path=OUT/'features'/f'FID_{k}.npz'
    if path.exists():return np.load(path)['features']
    a=accepted.extract(files(k),harm128=True);assert a.shape==(len(files(k)),2048) and np.isfinite(a).all()
    np.savez(path,features=a,paths=np.array([str(p) for p in files(k)]));print('FID extracted',k,a.shape,flush=True);return a
def frd_features(k,accepted):
    path=OUT/'features'/f'FRD_v1_{k}.npz'
    if path.exists():z=np.load(path);return z['features'],z['names'].tolist(),z['paths'].tolist()
    accepted.SCR=OUT/'preprocessed';accepted.SCR.mkdir(exist_ok=True)
    if k in ['cbis_train','ccnet']:
        pp=accepted.harmonise(files(k),k)
    else:
        policy=json.loads((OUT/'COLOR_POLICY.json').read_text());assert policy['FRD_conversion']=='PIL.convert(L)'
        pp=[]
        for p in files(k):
            with Image.open(p) as im:
                if im.size==(128,128) and im.mode=='L':pp.append(str(p));continue
                q=accepted.SCR/f'g128_{k}'/p.parent.name/p.name;q.parent.mkdir(parents=True,exist_ok=True)
                grey=im.convert('L').resize((128,128),Image.BILINEAR);grey.save(q);pp.append(str(q))
    ext=accepted.frd.get_feature_extractor(frd_version='v1')
    a,dicts,_=accepted.frd.compute_features(pp,ext,num_workers=8,frd_version='v1')
    names=list(dicts[0]);assert a.shape==(len(pp),len(names));assert not np.isnan(a).any(),f'{k}: NaN image features would cause row removal; STOP'
    np.savez(path,features=a,names=np.array(names),paths=np.array(pp));print('FRD extracted',k,a.shape,flush=True);return a,names,pp
def evaluate(metric,stage):
    versions(metric)
    if stage=='rest':assert json.loads((OUT/'CCNET_REPRODUCTION_GATE.json').read_text())['pass']
    plans=json.loads((OUT/'SAMPLING_PLAN.json').read_text())[metric];ps={};names=None
    if metric=='FID':
        ac=module('accepted_fid',PHASE/'scripts/C1_fid_imagenet.py');get=lambda k:fid_features(k,ac)
        from pytorch_fid import fid_score,inception
        source=[snapshot(fid_score.__file__),snapshot(inception.__file__)]
        weight=Path('$TORCH_HOME/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth')
        dump('FID_WEIGHT_MANIFEST.json',{'path':str(weight),'sha256':sha(weight),'bytes':weight.stat().st_size})
    else:
        ac=module('accepted_frd',PHASE/'scripts/C2_frd_v1.py');assert ac.frd_score.__version__=='1.0.1'
        source=[snapshot(ac.frd.__file__),snapshot(ac.frd_score.__file__)]
        for p in (Path(ac.frd.__file__).parent/'configs').glob('*.yaml'):source.append(snapshot(p))
        def get(k):
            nonlocal names
            a,n,pp=frd_features(k,ac)
            assert names is None or n==names;names=n;ps[k]=pp;return a
    csvwrite(f'METRIC_SOURCE_MANIFEST_{metric}.csv',source)
    feats={'cbis_train':get('cbis_train')}
    for k in (['ccnet'] if stage=='gate' else GENS[1:]):feats[k]=get(k)
    rows=[];exclusions=[];controls=[]
    if metric=='FRD_v1':
        original=ac.frd.compute_features;orig_stats=ac.frd.compute_statistics_of_paths;where={p:(k,i) for k,pp in ps.items() for i,p in enumerate(pp)}
        def cached(files,feature_extractor,**kw):
            a=np.asarray([feats[where[str(p)][0]][where[str(p)][1]] for p in files]);return a,[dict(zip(names,a[0]))]*len(a),[None]*len(a)
        current={}
        def statswrap(*args,**kw):
            ret=orig_stats(*args,**kw);current['valid_rows_D1']=len(ret[2][0]);current['valid_rows_D2']=len(ret[2][1]);current['retained_features']=len(ret[3]);current['dropped_features']=[n for n in names if n not in ret[3]];return ret
        ac.frd.compute_features=cached;ac.frd.compute_statistics_of_paths=statswrap
    for comp in (['real_train_A_B','ccnet'] if stage=='gate' else GENS[1:]):
        other='cbis_train' if comp=='real_train_A_B' else comp
        for r,d in enumerate(plans['baseline'] if comp=='real_train_A_B' else plans['generator']):
            a,b=feats['cbis_train'][d['real']],feats[other][d['other']]
            extra={'valid_rows_D1':400,'valid_rows_D2':400,'raw_features':2048 if metric=='FID' else len(names)}
            if metric=='FID':
                value=ac.fid_lowrank(a,b)
                if r==0 and stage=='gate':
                    ref=ac.fid(a,b);assert abs(value-ref)<=1e-4*abs(ref);controls.append({'comparison':comp,'lowrank':value,'pytorch_fid':ref,'relative_difference':abs(value-ref)/abs(ref)})
                extra.update(retained_features=2048,excluded_image_rows=0)
            else:
                current.clear()
                with contextlib.redirect_stdout(io.StringIO()):value=float(ac.frd_score.compute_frd([[ps['cbis_train'][i] for i in d['real']],[ps[other][i] for i in d['other']]],frd_version='v1',num_workers=1))
                assert current['valid_rows_D1']==400 and current['valid_rows_D2']==400,current
                extra.update({k:v for k,v in current.items() if k!='dropped_features'});extra['excluded_image_rows']=0
                exclusions.append({'comparison':comp,'draw':r,'feature_names':current['dropped_features']})
            assert np.isfinite(value),(metric,comp,r,value)
            row={'metric':metric,'comparison':comp,'real_reference':'CBIS-DDSM train A' if comp=='real_train_A_B' else 'CBIS-DDSM train','draw':r,'seed':SEEDS[metric],'value':value,**extra};rows.append(row)
            print(metric,comp,r,value,flush=True)
        csvwrite(f'{metric}_{stage}_PER_DRAW.csv',rows)
    if metric=='FRD_v1':
        ac.frd.compute_features=original;ac.frd.compute_statistics_of_paths=orig_stats
        dump(f'FRD_FEATURE_EXCLUSIONS_{stage}.json',exclusions)
        if stage=='gate':
            # One independent extraction control on the first accepted CC-NET draw.
            d=plans['generator'][0]
            vv=float(ac.frd_score.compute_frd([[ps['cbis_train'][i] for i in d['real']],[ps['ccnet'][i] for i in d['other']]],frd_version='v1',num_workers=8))
            expected=next(q['value'] for q in rows if q['comparison']=='ccnet' and q['draw']==0)
            assert abs(vv-expected)<1e-4
            controls.append({'comparison':'ccnet_draw0','cached':expected,'fresh_end_to_end':vv,'abs_difference':abs(vv-expected)})
    dump(f'CONTROLS_{metric}_{stage}.json',controls)
    if stage=='gate':
        vals=[r['value'] for r in rows if r['comparison']=='ccnet'];target=(65.97425763301044,3.0197367037647638) if metric=='FID' else (7.24376172045568,0.8446956239414019)
        mean=float(np.mean(vals));sd=float(np.std(vals,ddof=1));tol=.001 if metric=='FID' else .0001
        result={'metric':metric,'mean':mean,'sample_sd':sd,'accepted_mean':target[0],'accepted_sd':target[1],'mean_difference':mean-target[0],'sd_difference':sd-target[1],'absolute_tolerance':tol,'pass':abs(mean-target[0])<tol and abs(sd-target[1])<tol}
        dump(f'GATE_{metric}.json',result);assert result['pass'],result
    print('DONE',metric,stage,flush=True)
def gate():
    g={m:json.loads((OUT/f'GATE_{m}.json').read_text()) for m in SEEDS};dump('CCNET_REPRODUCTION_GATE.json',{'pass':all(v['pass'] for v in g.values()),'metrics':g,'tolerances_set_before_run':True});assert all(v['pass'] for v in g.values())
if __name__=='__main__':
    try:
        if sys.argv[1]=='prepare':prepare()
        elif sys.argv[1]=='gate':gate()
        else:evaluate(sys.argv[1],sys.argv[2])
    except Exception:
        if OUT.exists():
            with (OUT/'FAILURES.log').open('a') as f:f.write(datetime.datetime.now().isoformat()+' '+repr(sys.argv)+'\n'+traceback.format_exc())
        raise
