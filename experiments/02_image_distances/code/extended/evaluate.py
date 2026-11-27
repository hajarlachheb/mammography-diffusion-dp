# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 4eeeda60b3e7c52614b64a60cdd0301a64874fbc4c08cfc792ea325175503d58
"""Frozen image-quality evaluation; run prepare, extract <model>, score <model>.

No generator, classifier, optimizer or training code is invoked.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='4'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,csv,hashlib,re,time,subprocess,collections
from pathlib import Path
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parents[1]; ROOT=OUT.parents[1]
BASE=ROOT/'analysis/harmonized_generator_quality_20261114'
CLEAN=ROOT/'analysis/clean_mcgan_comparison_20261114'
GENS=['ccnet','sdxl','medfusion','pixart','clean_mcgan_epoch1400']
NAMES=dict(zip(GENS,['CC-NET','SDXL','MedFusion','PixArt','Clean MC-GAN']))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(n,v): (OUT/n).write_text(json.dumps(v,indent=2))
def rows(p):return list(csv.DictReader(open(p)))
def write(n,rr):
    with (OUT/n).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
def inputs():return json.loads((OUT/'INPUTS.json').read_text())
def prepare():
    accepted=rows(BASE/'INPUT_POOL_MANIFEST.csv'); records=[]; pools={}
    for k in ['cbis_train']+GENS[:-1]:
        rr=sorted([r for r in accepted if r['pool']==k],key=lambda r:r['path'])
        pools[k]=[r['path'] for r in rr];records+=rr
    rr=sorted(rows(CLEAN/'synthetic/POOL_MANIFEST.csv'),key=lambda r:r['path'])
    pools[GENS[-1]]=[r['path'] for r in rr]
    records += [dict(r,pool=GENS[-1]) for r in rr]
    bcdr=sorted((ROOT.parent/'data/bcdr/test').glob('*/*.png'))
    pools['bcdr']=[str(p) for p in bcdr]
    records += [dict(pool='bcdr',path=str(p),**{'class':p.parent.name},sha256=sha(p)) for p in bcdr]
    assert {k:len(v) for k,v in pools.items()}==dict(cbis_train=1104,bcdr=1106,**{g:3000 for g in GENS})
    counts={};checked=[]
    for k,pp in pools.items():
        assert len(pp)==len(set(pp))
        found=sorted(str(p) for p in Path(pp[0]).parent.parent.rglob('*') if p.is_file() and p.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff','.bmp'])
        assert found==pp,(k,'unexpected/missing image')
        counts[k]=dict(collections.Counter(Path(p).parent.name for p in pp))
        if k in GENS:assert counts[k]=={'is_benign_false':1500,'is_benign_true':1500}
    for r in records:
        assert sha(r['path'])==r['sha256'],r['path']
        with Image.open(r['path']) as im:im.load()
        checked.append({k:r[k] for k in ['pool','path','class','sha256']})
    complete=json.loads((CLEAN/'synthetic/POOL_COMPLETE.json').read_text())
    train=json.loads((CLEAN/'generator/TRAIN_COMPLETE.json').read_text())
    assert sha(CLEAN/'generator/epoch_1400.pt')==complete['checkpoint_sha256']==train['sha256'] and train['epochs']==1400
    dump('INPUTS.json',pools);write('INPUT_POOL_MANIFEST.csv',checked)
    frozen=[]
    for d in [BASE,ROOT/'analysis/clean_mcgan_quality_20261116']:
        for p in d.glob('*'):
            if p.is_file():frozen.append(dict(path=str(p),sha256=sha(p)))
    dump('ACCEPTED_ARTIFACT_HASHES.json',frozen)
    plans=json.loads((BASE/'SAMPLING_PLAN.json').read_text())['FID']
    # Explicit plans shared across every new extractor; 400 pooled indices are untouched.
    new=[]
    for draw in range(20):
        d=plans['generator'][draw]
        for n in [200,400,1000]:
            if n==400:a,b=d['real'],d['other']
            elif n==200:a,b=d['real'][:200],d['other'][:200]
            else:
                rng=np.random.default_rng(2026111600+draw)
                a=d['real']+rng.choice(np.setdiff1d(np.arange(1104),d['real']),600,replace=False).tolist()
                b=d['other']+rng.choice(np.setdiff1d(np.arange(3000),d['other']),600,replace=False).tolist()
            for g in GENS:new.append(dict(scope='pooled',reference='cbis_train',generator=g,n=n,draw=draw,real=a,other=b))
        bd=plans['baseline'][draw]
        patients=[re.search(r'P_\d{5}',Path(p).name).group(0) for p in pools['cbis_train']]
        assert not {patients[i] for i in bd['real']}&{patients[i] for i in bd['other']}
        new.append(dict(scope='patient_disjoint',reference='cbis_train',generator='cbis_train',n=400,draw=draw,real=bd['real'],other=bd['other']))
        ext=np.random.default_rng(2026111700+draw).choice(1106,400,replace=False).tolist()
        for g in GENS:new.append(dict(scope='external',reference='bcdr',generator=g,n=400,draw=draw,real=ext,other=d['other']))
        new.append(dict(scope='domain_shift',reference='cbis_train',generator='bcdr',n=400,draw=draw,real=d['real'],other=ext))
        for label in ['is_benign_false','is_benign_true']:
            # Same synthetic indices work because every pool has identical sorted class blocks.
            ai=[i for i,p in enumerate(pools['cbis_train']) if Path(p).parent.name==label]
            bi=[i for i,p in enumerate(pools['ccnet']) if Path(p).parent.name==label]
            n=min(400,len(ai),len(bi));rng=np.random.default_rng(2026111800+draw+(100 if label.endswith('true') else 0))
            a=rng.choice(ai,n,replace=False).tolist();b=rng.choice(bi,n,replace=False).tolist()
            for g in GENS:
                assert all(Path(pools[g][i]).parent.name==label for i in b)
                new.append(dict(scope='benign' if label.endswith('true') else 'malignant',reference='cbis_train',generator=g,n=n,draw=draw,real=a,other=b))
    dump('SHARED_SAMPLING_PLAN.json',new)
    dump('INPUT_VALIDATION.json',dict(counts=counts,all_hashes_match=True,images_excluded=0,clean_checkpoint_sha256=complete['checkpoint_sha256'],clean_epochs=1400,accepted_FID_indices_reused=True,patient_disjoint_verified=True))
    print('PREPARED',counts,flush=True)

def extract(key):
    import torch, torchvision, transformers
    from torchvision import transforms as T
    from transformers import AutoModel,AutoImageProcessor
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if key=='FD-DINOv3':
        cfg=json.loads((ROOT/'analysis/midl_dinov3_lambda_ablation_v1/configs/DINOV3_VERIFIED_CONFIG.json').read_text())['backbone']
        assert sha(cfg['weights_file'])==cfg['weights_sha256']
        assert subprocess.check_output(['git','-C',cfg['code_dir'],'rev-parse','HEAD'],text=True).strip()==cfg['code_commit']
        sys.path.insert(0,cfg['code_dir'])
        from dinov3.hub.backbones import dinov3_vits16
        from dinov3.data.transforms import make_classification_eval_transform
        model=dinov3_vits16(pretrained=True,weights=cfg['weights_file']);transform=make_classification_eval_transform()
        forward=lambda x:model(x)
        source=dict(weights_file=cfg['weights_file'],weights_sha256=cfg['weights_sha256'],revision=cfg['code_commit'],architecture='ViT-S/16',feature_dim=384)
        preprocessing='RGB; PIL bilinear128 harmonization; official DINOv3 v2 ToImage, tensor bicubic antialias resize short edge256, center crop224, float32 /255, ImageNet mean/std'
        for f in ['dinov3/data/transforms.py','dinov3/hub/backbones.py']:
            dest=OUT/'sources/dinov3'/f;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((Path(cfg['code_dir'])/f).read_bytes())
    else:
        repo='facebook--dinov2-base' if key=='FD-DINOv2' else 'microsoft--rad-dino'
        d=OUT/'models'/repo;source=json.loads((d/'VERIFIED_SOURCE.json').read_text())
        for n,h in source['sha256'].items():assert sha(d/n)==h
        model=AutoModel.from_pretrained(d,local_files_only=True,attn_implementation='eager')
        processor=AutoImageProcessor.from_pretrained(d,local_files_only=True)
        transform=lambda im:processor(images=im,return_tensors='pt')['pixel_values'][0]
        forward=lambda x:model(pixel_values=x).last_hidden_state[:,0]
        source.update(architecture='ViT-B/14',feature_dim=model.config.hidden_size)
        preprocessing=processor.to_dict()
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    model.eval().requires_grad_(False).to(device)
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    def statehash():
        h=hashlib.sha256()
        for n,p in model.state_dict().items():h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    initial=statehash();checks=[]
    def load(p):
        with Image.open(p) as im:
            im=im.convert('RGB')
            if im.size!=(128,128):im=im.resize((128,128),Image.Resampling.BILINEAR)
            return transform(im)
    class Images(torch.utils.data.Dataset):
        def __init__(self,pp):self.pp=pp
        def __len__(self):return len(self.pp)
        def __getitem__(self,i):return load(self.pp[i])
    config=dict(metric=key,source=source,preprocessing=preprocessing,feature_layer='final LayerNorm CLS token',pooling='CLS only; no L2 normalization',device=device,dtype='float32; no autocast; TF32 disabled',torch=torch.__version__,torchvision=torchvision.__version__,transformers=transformers.__version__,frozen=True,training=False)
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    for pool,pp in inputs().items():
        target=OUT/'features'/f'{key}_{pool}.npz';meta=target.with_suffix('.json')
        if target.exists():
            old=json.loads(meta.read_text());assert old['configuration_sha256']==signature and old['sha256']==sha(target)
            z=np.load(target);assert z['paths'].tolist()==pp
            with torch.inference_mode():
                x=torch.stack([load(p) for p in pp[:4]]).to(device)
                a=forward(x);b=forward(x);delta=float((a-b).abs().max());assert delta==0
                checks.append(dict(pool=pool,repeat_max_abs=delta,preprocessing_repeat_equal=bool(torch.equal(torch.stack([load(p) for p in pp[:4]]),x.cpu()))))
            continue
        start=time.time();ff=[];loader=torch.utils.data.DataLoader(Images(pp),batch_size=8 if key=='FD-RAD-DINO' else 32,num_workers=4,shuffle=False,pin_memory=True)
        with torch.inference_mode():
            x=torch.stack([load(p) for p in pp[:4]]).to(device)
            a=forward(x);b=forward(x);delta=float((a-b).abs().max());assert delta==0
            checks.append(dict(pool=pool,repeat_max_abs=delta,preprocessing_repeat_equal=bool(torch.equal(torch.stack([load(p) for p in pp[:4]]),x.cpu()))))
            for j,x in enumerate(loader):
                ff.append(forward(x.to(device)).float().cpu().numpy())
                if j%50==0:print(key,pool,j*loader.batch_size,'/',len(pp),flush=True)
        f=np.concatenate(ff);assert f.shape==(len(pp),source['feature_dim']) and np.isfinite(f).all()
        np.savez(target,features=f,paths=np.array(pp))
        meta.write_text(json.dumps(dict(configuration_sha256=signature,sha256=sha(target),shape=list(f.shape),seconds=time.time()-start),indent=2))
        print('EXTRACTED',key,pool,f.shape,time.time()-start,flush=True)
    final=statehash();assert initial==final
    config.update(state_sha256_before=initial,state_sha256_after=final,determinism_checks=checks,configuration_sha256=signature)
    dump(f'{key}_CONFIG.json',config)

def fd(a,b):
    """Exact empirical Gaussian FD via Bures nuclear norm; valid for singular covariance.
    Avoid forming nonsymmetric covariance products or adding an arbitrary ridge.
    """
    import scipy.linalg as la
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    ma=a.mean(0);mb=b.mean(0);x=(a-ma)/np.sqrt(len(a)-1);y=(b-mb)/np.sqrt(len(b)-1)
    # Thin SVD factors keep matrix square root in min(n-1,d) dimensions.
    _,sx,vx=la.svd(x,full_matrices=False,check_finite=False,lapack_driver='gesdd')
    _,sy,vy=la.svd(y,full_matrices=False,check_finite=False,lapack_driver='gesdd')
    tx=sx.max()*max(x.shape)*np.finfo(float).eps;ty=sy.max()*max(y.shape)*np.finfo(float).eps
    rx=int((sx>tx).sum());ry=int((sy>ty).sum())
    # Do not truncate tiny singular values; report numerical rank only.
    s=la.svdvals((sx[:,None]*vx)@(sy[:,None]*vy).T,check_finite=False)
    mean=float(np.sum((ma-mb)**2));tr=float(np.sum(x*x)+np.sum(y*y));cross=float(2*s.sum())
    raw=mean+tr-cross;tol=1e-9*max(1,mean+tr+cross)
    assert raw>=-tol,(raw,tol)
    return max(0,raw),dict(raw_value=raw,negative_clamped=raw<0,rank_real=rx,rank_other=ry,feature_dim=a.shape[1],singular_real=rx<a.shape[1],singular_other=ry<a.shape[1],complex_artifact=False,ridge_added=0)

def numerical_check():
    from scipy.linalg import sqrtm
    rng=np.random.default_rng(7);report=[]
    for n,d in [(40,7),(7,12)]:
        a=rng.normal(size=(n,d));b=rng.normal(size=(n,d))
        v,_=fd(a,b);ca=np.cov(a,rowvar=False);cb=np.cov(b,rowvar=False)
        root=sqrtm(ca@cb);control=float(np.sum((a.mean(0)-b.mean(0))**2)+np.trace(ca+cb)-2*np.trace(root).real)
        assert abs(v-control)<1e-5;selfv,_=fd(a,a);assert selfv<1e-9
        report.append(dict(n=n,d=d,nuclear_fd=v,sqrtm_control=control,abs_difference=abs(v-control),sqrtm_max_imag=float(np.max(np.abs(root.imag))),self_fd=selfv))
    dump('NUMERICAL_CONTROLS.json',report)

def score(key):
    numerical_check();features={}
    for pool,pp in inputs().items():
        p=OUT/'features'/f'{key}_{pool}.npz';z=np.load(p)
        assert z['paths'].tolist()==pp and np.isfinite(z['features']).all()
        if key!='FWD':assert sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
        features[pool]=z['features']
    output=OUT/f'{key}_PER_DRAW.csv';done=rows(output) if output.exists() else []
    plans=json.loads((OUT/'SHARED_SAMPLING_PLAN.json').read_text())
    for i,p in enumerate(plans):
        if i<len(done):continue
        a=features[p['reference']][p['real']];b=features[p['generator']][p['other']]
        v,diag=fd(a,b)
        done.append(dict(metric=key,**{k:v for k,v in p.items() if k not in ['real','other']},value=v,**diag))
        if i%20==0:write(output.name,done);print('SCORED',key,i,'/',len(plans),flush=True)
    write(output.name,done);print('SCORES COMPLETE',key,len(done),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='extract':extract(sys.argv[2])
    elif sys.argv[1]=='score':score(sys.argv[2])
