# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 2efce77a1be924fac18473329aee3f57c43146fe8c391672f15ee752e02eed66
import common as c
import sys,json,time
import numpy as np
sys.path.insert(0,str(c.OLD/'scripts'))
import wavelet as accepted_fwd
import torch
from torchvision.transforms import ToTensor
from PIL import Image
torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
def run(level,resolution):
    key=f'FWD_Haar_L{level}_{resolution}';packets=4**level;width=resolution//(2**level);coefs=width**2
    checks=[]
    for pool,pp in c.inputs().items():
        target=c.OUT/'features'/f'{key}_{pool}.npy'
        if target.exists():
            assert c.sha(target)==json.loads(target.with_suffix('.json').read_text())['sha256'];continue
        tmp=target.with_suffix('.part.npy');a=np.lib.format.open_memmap(tmp,mode='w+',dtype='float64',shape=(len(pp),packets,3,coefs))
        for start in range(0,len(pp),16):
            xx=[]
            for p in pp[start:start+16]:
                with Image.open(p) as im:
                    im=im.convert('RGB')
                    if im.size!=(128,128):im=im.resize((128,128),Image.Resampling.BILINEAR)
                    if resolution!=128:im=im.resize((resolution,resolution),Image.Resampling.BILINEAR)
                    xx.append(ToTensor()(im))
            x=torch.stack(xx);f=accepted_fwd.forward_wavelet_packet_transform(x,'haar',level,False).reshape(len(xx),packets,3,coefs).numpy()
            if start==0:
                b=accepted_fwd.forward_wavelet_packet_transform(x,'haar',level,False).reshape(f.shape).numpy();assert np.array_equal(f,b)
                checks.append(dict(pool=pool,max_abs_repeat=0))
            a[start:start+len(xx)]=f
        a.flush();del a;tmp.rename(target)
        target.with_suffix('.json').write_text(json.dumps(dict(sha256=c.sha(target),shape=[len(pp),packets,3,coefs],input_manifest_sha256=c.sha(c.OLD/'INPUTS.json')),indent=2))
        print('EXTRACTED',key,pool,flush=True)
    c.dump(key+'_CONFIG.json',dict(metric=key,wavelet='haar',level=level,resolution=resolution,packets=packets,feature_dim_per_packet=3*coefs,reference_support_dimension=coefs,log_scale=False,aggregation='arithmetic mean of packet FD',preprocessing='RGB; accepted PIL bilinear128 harmonization; optional PIL bilinear256 upsample from harmonized128; ToTensor float64 /255',resolution_sensitivity='256 case uses same harmonized information; interpolation experiment, not native high-resolution recovery',numerics='unchanged accepted grayscale-support reduction; full RGB means/traces; symmetric PSD sqrt; explicit small-negative clipping tolerances unchanged',determinism_checks=checks,source_revision=json.loads((c.OLD/'sources/BonnBytes--PyTorch-FWD/REVISION.json').read_text())['revision']))
    ff={pool:np.load(c.OUT/'features'/f'{key}_{pool}.npy',mmap_mode='r') for pool in c.inputs()}
    dest=c.OUT/(key+'_PER_DRAW.csv');done=c.accepted.rows(dest) if dest.exists() else [];cache={};prev=-1;controls=[]
    for i,p in enumerate(c.plans()):
        if i<len(done):continue
        if p['draw']!=prev:cache={};prev=p['draw']
        def get(pool,idx,reference=False):
            t=(pool,tuple(idx))
            if t not in cache:cache[t]=accepted_fwd.stats(ff[pool],idx,reference)
            return cache[t]
        a=get('cbis_train',p['real'],True);b=get(p['generator'],p['other'])
        val,diag=accepted_fwd.distance(a,b);diag['feature_dim']=3*coefs
        if not controls:
            for packet in [0,packets-1]:
                x=ff['cbis_train'][p['real'],packet].reshape(400,3*coefs);y=ff[p['generator']][p['other'],packet].reshape(400,3*coefs)
                control,dd=c.accepted.fd(x,y)
                reduced,_=accepted_fwd.distance(tuple(z[packet:packet+1] for z in a),tuple(z[packet:packet+1] for z in b))
                assert abs(control-reduced)<1e-5*max(1,control),(control,reduced)
                controls.append(dict(packet=packet,full_RGB_SVD=control,reduced_support=reduced,absolute_difference=abs(control-reduced),**dd))
            c.dump(key+'_NUMERICAL_CONTROLS.json',controls)
        done.append(dict(metric=key,level=level,resolution=resolution,**{k:v for k,v in p.items() if k not in ['real','other']},value=val,**diag))
        if i%5==0:c.write(dest.name,done);print('SCORED',key,i,'/100',flush=True)
    c.write(dest.name,done);print('COMPLETE',key,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
