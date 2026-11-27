# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: f626c91b0a0b6d95a5efdb51bb38504955ca78d9afe322bc1e2312c05690932e
import common as c
import os,json,time,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch,transformers,torchvision
from transformers import AutoModel,AutoImageProcessor
from PIL import Image
torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
KEY='FD-DINOv2-ViTL14';d=c.OUT/'models/facebook--dinov2-large'
def extract():
    source=json.loads((d/'VERIFIED_SOURCE.json').read_text())
    for n,h in source['sha256'].items():assert c.sha(d/n)==h
    processor=AutoImageProcessor.from_pretrained(d,local_files_only=True)
    base=json.loads((c.OLD/'models/facebook--dinov2-base/preprocessor_config.json').read_text())
    large=json.loads((d/'preprocessor_config.json').read_text())
    for name in ['size','crop_size','image_mean','image_std','resample','do_resize','do_center_crop','do_rescale','rescale_factor','do_normalize']:
        assert base.get(name)==large.get(name),(name,base.get(name),large.get(name))
    model=AutoModel.from_pretrained(d,local_files_only=True,attn_implementation='eager').eval().requires_grad_(False).to('cuda:0')
    assert model.config.hidden_size==1024 and not model.training and not any(p.requires_grad for p in model.parameters())
    def statehash():
        h=hashlib.sha256()
        for n,p in model.state_dict().items():h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=statehash();checks=[]
    def load(p):
        with Image.open(p) as im:
            im=im.convert('RGB')
            if im.size!=(128,128):im=im.resize((128,128),Image.Resampling.BILINEAR)
            return processor(images=im,return_tensors='pt')['pixel_values'][0]
    class Images(torch.utils.data.Dataset):
        def __init__(self,pp):self.pp=pp
        def __len__(self):return len(self.pp)
        def __getitem__(self,i):return load(self.pp[i])
    cfg=dict(metric=KEY,architecture='DINOv2 ViT-L/14',feature_dim=1024,source=source,preprocessing=processor.to_dict(),harmonization='RGB; PIL bilinear128 before official processor',feature='last_hidden_state[:,0,:], after final LayerNorm',extra_L2_normalization=False,mode='eval',trainable_parameters=0,dtype='float32; no autocast; TF32 disabled',device='cuda:0',torch=torch.__version__,torchvision=torchvision.__version__,transformers=transformers.__version__,ViTB_processor_fields_identical=True)
    signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    with torch.inference_mode():
        for pool,pp in c.inputs().items():
            target=c.OUT/'features'/f'{KEY}_{pool}.npz';meta=target.with_suffix('.json')
            testpaths=pp[:2]+pp[-2:];x=torch.stack([load(p) for p in testpaths]).cuda()
            a=model(pixel_values=x).last_hidden_state[:,0];b=model(pixel_values=x).last_hidden_state[:,0]
            diff=float((a-b).abs().max());assert diff==0
            checks.append(dict(pool=pool,repeat_max_abs=diff,preprocessing_equal=bool(torch.equal(x.cpu(),torch.stack([load(p) for p in testpaths])))))
            if target.exists():
                md=json.loads(meta.read_text());assert md['signature']==signature and md['sha256']==c.sha(target)
                z=np.load(target);assert z['paths'].tolist()==pp;continue
            start=time.time();ff=[]
            loader=torch.utils.data.DataLoader(Images(pp),batch_size=16,num_workers=4,shuffle=False,pin_memory=True)
            for j,x in enumerate(loader):
                ff.append(model(pixel_values=x.cuda()).last_hidden_state[:,0].cpu().numpy())
                if j%50==0:print('EXTRACT',pool,j*16,'/',len(pp),flush=True)
            f=np.concatenate(ff);assert f.shape==(len(pp),1024) and np.isfinite(f).all()
            np.savez(target,features=f,paths=np.array(pp));meta.write_text(json.dumps(dict(sha256=c.sha(target),signature=signature,shape=list(f.shape),seconds=time.time()-start),indent=2))
            print('EXTRACTED',pool,time.time()-start,flush=True)
    after=statehash();assert before==after
    cfg.update(state_sha256_before=before,state_sha256_after=after,determinism_checks=checks,configuration_sha256=signature)
    c.dump('DINOV2_LARGE_CONFIG.json',cfg)

def score():
    features={}
    for pool,pp in c.inputs().items():
        p=c.OUT/'features'/f'{KEY}_{pool}.npz';assert c.sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
        z=np.load(p);assert z['paths'].tolist()==pp;features[pool]=z['features']
    dest=c.OUT/'DINOV2_LARGE_PER_DRAW.csv';done=c.accepted.rows(dest) if dest.exists() else []
    for i,p in enumerate(c.plans(True)):
        if i<len(done):continue
        a=features['cbis_train'][p['real']];b=features[p['generator']][p['other']]
        val,diag=c.accepted.fd(a,b)
        done.append(dict(metric=KEY,architecture='ViT-L/14',resolution=128,**{k:v for k,v in p.items() if k not in ['real','other']},value=val,**diag))
        if i%20==0:c.write(dest.name,done);print('SCORE',i,'/300',flush=True)
    c.write(dest.name,done)
    from scipy.linalg import sqrtm
    p=next(p for p in c.plans() if p['generator']=='ccnet');a=features['cbis_train'][p['real']].astype(float);b=features['ccnet'][p['other']].astype(float)
    val,diag=c.accepted.fd(a,b);root=sqrtm(np.cov(a,rowvar=False)@np.cov(b,rowvar=False));control=float(np.sum((a.mean(0)-b.mean(0))**2)+np.trace(np.cov(a,rowvar=False)+np.cov(b,rowvar=False))-2*np.trace(root).real)
    assert abs(val-control)<1e-4*max(1,val)
    selfval,_=c.accepted.fd(a,a);assert selfval<1e-8
    c.dump('DINOV2_LARGE_NUMERICAL_CONTROL.json',dict(SVD_FD=val,full_covariance_sqrtm_FD=control,abs_difference=abs(val-control),sqrtm_max_imaginary=float(np.max(np.abs(root.imag))),self_FD=selfval,**diag))
    print('LARGE COMPLETE',flush=True)
if __name__=='__main__':extract();score()
