# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 283436f0a8f15092b51fd6a71f3d21c603309f2d70daf6ab987e9f3873f2d8cc
"""Official FWD packets; exact reduced-support Gaussian FD for grayscale references."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import sqrtm
import evaluate as e
OUT=e.OUT
sys.path.insert(0,str(OUT/'vendor'))
sys.path.insert(0,str(OUT/'sources/BonnBytes--PyTorch-FWD/src'))
import torch
from torchvision.transforms import ToTensor
from PIL import Image
from pytorchfwd.freq_math import forward_wavelet_packet_transform,calculate_frechet_distance
torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.use_deterministic_algorithms(True)

def extract():
    checks=[]
    for pool,pp in e.inputs().items():
        target=OUT/'features'/f'FWD_{pool}.npy'
        if target.exists():
            assert np.load(target,mmap_mode='r').shape==(len(pp),256,3,64)
            assert e.sha(target)==json.loads(target.with_suffix('.json').read_text())['sha256'];continue
        a=np.lib.format.open_memmap(target.with_suffix('.part.npy'),mode='w+',dtype='float64',shape=(len(pp),256,3,64))
        for start in range(0,len(pp),32):
            xx=[]
            for p in pp[start:start+32]:
                with Image.open(p) as im:
                    im=im.convert('RGB')
                    if im.size!=(128,128):im=im.resize((128,128),Image.Resampling.BILINEAR)
                    xx.append(ToTensor()(im))
            x=torch.stack(xx)
            f=forward_wavelet_packet_transform(x,'haar',4,False).reshape(len(xx),256,3,64).numpy()
            if start==0:
                again=forward_wavelet_packet_transform(x,'haar',4,False).reshape(f.shape).numpy()
                assert np.array_equal(f,again);checks.append(dict(pool=pool,repeat_max_abs=0))
            a[start:start+len(xx)]=f
        a.flush();del a;target.with_suffix('.part.npy').rename(target)
        target.with_suffix('.json').write_text(json.dumps(dict(sha256=e.sha(target),shape=[len(pp),256,3,64],paths_sha256=e.sha(OUT/'INPUTS.json'))))
        print('FWD EXTRACTED',pool,flush=True)
    e.dump('FWD_CONFIG.json',dict(source=json.loads((OUT/'sources/BonnBytes--PyTorch-FWD/REVISION.json').read_text()),wavelet='haar',level=4,packets=256,features_per_packet=192,coefficient_log=False,preprocessing='RGB; PIL bilinear128 if needed; ToTensor float64 [0,1]; official ptwt transform',aggregation='arithmetic mean packet FD',weights='none',ptwt='1.0.1',checks=checks,numerics='exact grayscale-reference support; negative covariance eigenvalues clipped only within tolerance, recorded per draw'))

def stats(f,indices,reference=False):
    x=np.array(f[indices],dtype=np.float64)
    if reference:assert np.array_equal(x[:,:,0],x[:,:,1]) and np.array_equal(x[:,:,1],x[:,:,2])
    m=x.mean(0);center=x-m
    trace=(center*center).sum((0,2,3))/(len(indices)-1)
    proj=center.sum(2)/np.sqrt(3)
    proj=proj.transpose(1,2,0)
    c=proj@proj.transpose(0,2,1)/(len(indices)-1)
    return m,trace,c

def clip_eigh(c):
    v,u=np.linalg.eigh((c+c.transpose(0,2,1))/2)
    tol=1e-10*np.maximum(1,np.max(np.abs(v),axis=1))
    assert np.all(v.min(1)>=-tol)
    diag=dict(eigenvalues_clipped=int((v<0).sum()),minimum_eigenvalue=float(v.min()))
    return np.maximum(v,0),u,diag

def distance(a,b):
    ma,ta,ca=a;mb,tb,cb=b
    v,u,da=clip_eigh(ca);root=(u*np.sqrt(v)[:,None,:])@u.transpose(0,2,1)
    mid=root@cb@root
    vv,_,db=clip_eigh(mid)
    raw=((ma-mb)**2).sum((1,2))+ta+tb-2*np.sqrt(vv).sum(1)
    tolerance=1e-8*np.maximum(1,ta+tb)
    assert np.all(raw>=-tolerance)
    return float(np.maximum(raw,0).mean()),dict(raw_value=float(raw.mean()),negative_clamped=int((raw<0).sum()),eigenvalues_clipped=da['eigenvalues_clipped']+db['eigenvalues_clipped'],minimum_eigenvalue=min(da['minimum_eigenvalue'],db['minimum_eigenvalue']),feature_dim=192,complex_artifact=False,ridge_added=0)

def score():
    ff={k:np.load(OUT/'features'/f'FWD_{k}.npy',mmap_mode='r') for k in e.inputs()}
    plans=json.loads((OUT/'SHARED_SAMPLING_PLAN.json').read_text());out=OUT/'FWD_PER_DRAW.csv';done=e.rows(out) if out.exists() else []
    # One reference factorization reused across the five equal-reference comparisons.
    cached={};lastdraw=-1;controls=[]
    for i,p in enumerate(plans):
        if i<len(done):continue
        if p['draw']!=lastdraw:cached={};lastdraw=p['draw']
        def get(pool,idx,ref=False):
            key=(pool,tuple(idx))
            if key not in cached:cached[key]=stats(ff[pool],idx,ref)
            return cached[key]
        a=get(p['reference'],p['real'],True);b=get(p['generator'],p['other'])
        val,diag=distance(a,b)
        if not controls:
            # Full 192-dimensional official sqrtm control for low and high-frequency packets.
            for packet in [0,1,255]:
                x=np.asarray(ff[p['reference']][p['real'],packet]).reshape(p['n'],192)
                y=np.asarray(ff[p['generator']][p['other'],packet]).reshape(p['n'],192)
                official=calculate_frechet_distance(x.mean(0),np.cov(x,rowvar=False),y.mean(0),np.cov(y,rowvar=False))
                low,_=distance(tuple(z[packet:packet+1] for z in a),tuple(z[packet:packet+1] for z in b))
                assert abs(official-low)<1e-4*max(1,abs(official))
                controls.append(dict(packet=packet,official=official,reduced_support=low,abs_difference=abs(official-low)))
            e.dump('FWD_NUMERICAL_CONTROLS.json',controls)
        done.append(dict(metric='FWD',**{k:v for k,v in p.items() if k not in ['real','other']},value=val,**diag))
        if i%20==0:e.write(out.name,done);print('FWD SCORED',i,'/',len(plans),flush=True)
    e.write(out.name,done);print('FWD COMPLETE',flush=True)

if __name__=='__main__':extract();score()
