# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 547a4106c983db7dd47f1f5aa63b5494a6acb37231cfbae8fed4fa154c779175
"""Clean allowlisted MC-GAN training and prescribed-pool generation."""
import argparse
import sys
import traceback
from collections import Counter
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from common import *
sys.path.insert(0,str(ROOT/'vendor'))
from gan_compare.training.networks.generation.dcgan.generator import Generator
from gan_compare.training.networks.generation.dcgan.discriminator import Discriminator

def networks():
    cfg=json.loads((ROOT/'PROTOCOL.json').read_text())['generator']
    kwargs=dict(nc=2,ngpu=1,image_size=128,conditional=True,leakiness=cfg['leakiness'],n_cond=2,is_condition_categorical=True,num_embedding_dimensions=50,is_instance_norm_used=False)
    g=Generator(nz=100,ngf=64,**kwargs); d=Discriminator(ndf=64,kernel_size=6,**kwargs)
    def init(module):
        # Verbatim initialization math from pinned generation/utils.py.
        if 'Conv' in module.__class__.__name__: torch.nn.init.normal_(module.weight.data,0,0.02)
        elif 'BatchNorm' in module.__class__.__name__:
            torch.nn.init.normal_(module.weight.data,1,0.02);torch.nn.init.constant_(module.bias.data,0)
    g.apply(init);d.apply(init)
    assert isinstance(d.main[-1],torch.nn.Sigmoid)
    d.main[-1]=torch.nn.Identity()  # BCEWithLogits compatibility; no trainable layer change.
    return g,d

class AllowlistDataset(Dataset):
    def __init__(self):
        self.rows=readcsv(ROOT/'provenance/GENERATOR_ALLOWLIST.csv')
        assert len(self.rows)==1104 and len({r['patient_id'] for r in self.rows})==578
        assert Counter(r['class'] for r in self.rows)=={'is_benign_false':525,'is_benign_true':579}
        self.images=[]
        for r in self.rows:
            assert sha(r['source_path'])==r['sha256']
            assert r['patient_id'].startswith('cbis:')
            with Image.open(r['source_path']) as image:
                assert image.size==(128,128), (r['source_path'],image.size)
                self.images.append(transforms.functional.to_tensor(image.convert('L')))
        self.transform=transforms.Compose([transforms.RandomHorizontalFlip(.5),transforms.RandomVerticalFlip(.5),transforms.RandomResizedCrop(128,scale=(.95,1.),ratio=(.95,1.1),antialias=True)])
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        condition=0 if self.rows[index]['class']=='is_benign_false' else 1
        return self.transform(self.images[index]),condition,index

def finite(value,name):
    if not torch.isfinite(value).all():raise FloatingPointError('Nonfinite '+name)

def train():
    verify_frozen(); cfg=json.loads((ROOT/'PROTOCOL.json').read_text())['generator']
    assert cfg['checkpoint_epoch']==1400 and cfg['seed']==42
    if (ROOT/'generator/TRAIN_COMPLETE.json').exists():return
    seed(42);torch.set_num_threads(4)
    device=torch.device('cuda');torch.cuda.set_per_process_memory_fraction(.16)
    dataset=AllowlistDataset()
    loader=DataLoader(dataset,batch_size=16,shuffle=True,num_workers=0,drop_last=True)
    assert len(loader)==69 and len(dataset)%16==0
    # Decode the actual dataset once; this manifest is from loaded records, not folder names.
    csvwrite(ROOT/'provenance/ACTUAL_LOADED_GENERATOR_MANIFEST.csv',dataset.rows)
    save(ROOT/'checks/GENERATOR_LOADER.json',{'loaded':1104,'patients':578,'class_counts':dict(Counter(r['class'] for r in dataset.rows)),'input_range':[float(min(x.min() for x in dataset.images)),float(max(x.max() for x in dataset.images))],'allowlist_sha256':sha(ROOT/'provenance/GENERATOR_ALLOWLIST.csv'),'all_file_hashes_verified':True,'epochs_fixed':1400,'no_validation_or_test_loader':True})
    g,d=networks();g=g.to(device);d=d.to(device)
    og=torch.optim.Adam(g.parameters(),lr=1e-4,betas=(.5,.999));od=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(.5,.999))
    lossfn=torch.nn.BCEWithLogitsLoss();start=0;updates=0;g_updates=0
    path=ROOT/'generator/resume.pt'
    if path.exists():
        ck=torch.load(path,map_location=device,weights_only=False)
        assert ck['allowlist_sha256']==sha(ROOT/'provenance/GENERATOR_ALLOWLIST.csv')
        assert ck['protocol_sha256']==sha(ROOT/'PROTOCOL.json')
        g.load_state_dict(ck['generator']);d.load_state_dict(ck['discriminator']);og.load_state_dict(ck['optim_generator']);od.load_state_dict(ck['optim_discriminator'])
        start=ck['epochs_completed'];updates=ck['updates'];g_updates=ck['generator_updates'];restore_rng(ck['rng'])
        # Discard uncommitted log suffix while preserving it as an interruption record.
        if (ROOT/'generator/history.jsonl').exists():
            lines=(ROOT/'generator/history.jsonl').read_text().splitlines()
            committed=[line for line in lines if json.loads(line)['epoch']<=start]
            if len(lines)!=len(committed):
                (ROOT/'generator'/f'interrupted_history_{time.time_ns()}.jsonl').write_text('\n'.join(lines)+'\n')
                (ROOT/'generator/history.jsonl').write_text('\n'.join(committed)+'\n')
    else:
        save(ROOT/'generator/INITIALIZATION.json',{'seed':42,'source':'scratch','released_checkpoint_loaded':False,'initial_generator_sha256':__import__('hashlib').sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in g.state_dict().values())).hexdigest(),'protocol_sha256':sha(ROOT/'PROTOCOL.json'),'command':sys.argv,'environment':{'torch':torch.__version__,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')},'started':now()},exclusive=True)
    def checkpoint(epoch):
        ck={'generator':g.state_dict(),'discriminator':d.state_dict(),'optim_generator':og.state_dict(),'optim_discriminator':od.state_dict(),'rng':rng_state(),'epochs_completed':epoch,'epoch_index0':epoch-1,'updates':updates,'generator_updates':g_updates,'allowlist_sha256':sha(ROOT/'provenance/GENERATOR_ALLOWLIST.csv'),'protocol_sha256':sha(ROOT/'PROTOCOL.json'),'prescribed_checkpoint_epoch':1400,'use_dp':False}
        atomic_torch(path,ck)
        if epoch==1400:atomic_torch(ROOT/'generator/epoch_1400.pt',ck)
    for epoch in range(start,1400):
        g.train();d.train();seen=[];dl=[];gl=[];beg=time.time()
        d_iteration=1  # Verbatim public counter initialization each epoch.
        for real,cond,indices in loader:
            seen.extend(indices.tolist());real=real.to(device);cond=cond.to(device)
            z=torch.randn(16,100,1,1,device=device);fakecond=torch.randint(0,2,(16,),device=device)
            fake=g(z,fakecond);finite(fake,'generator output')
            d.zero_grad();od.zero_grad()
            real_logits=d(real,cond).view(-1);fake_logits=d(fake.detach(),fakecond).view(-1)
            labels=torch.empty(16,device=device).uniform_(.7,1.2)
            lossd=lossfn(real_logits,labels)+lossfn(fake_logits,torch.zeros_like(fake_logits))
            finite(lossd,'D loss');lossd.backward()
            for name,p in d.named_parameters():
                if p.grad is not None:finite(p.grad,'D gradient '+name)
            od.step()
            if d_iteration!=1:
                d_iteration+=1
            else:
                d_iteration=0
                g.zero_grad();og.zero_grad()
                lossg=lossfn(d(fake,fakecond).view(-1),torch.ones(16,device=device))
                finite(lossg,'G loss');lossg.backward()
                for name,p in g.named_parameters():
                    if p.grad is not None:finite(p.grad,'G gradient '+name)
                og.step();g_updates+=1;gl.append(float(lossg.detach()))
            updates+=1;dl.append(float(lossd.detach()))
        assert sorted(seen)==list(range(1104))
        for model in [g,d]:
            for name,p in model.state_dict().items():finite(p,'network state '+name)
        assert len(dl)==69 and len(gl)==35 and g_updates==35*(epoch+1)
        row={'epoch':epoch+1,'updates':updates,'generator_updates':g_updates,'loss_D':float(np.mean(dl)),'loss_G':float(np.mean(gl)),'actual_loaded_samples':len(seen),'unique_samples':len(set(seen)),'order_sha256':__import__('hashlib').sha256(np.asarray(seen,dtype=np.int32).tobytes()).hexdigest(),'seconds':time.time()-beg}
        with (ROOT/'generator/history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (epoch+1)%5==0 or epoch==0:checkpoint(epoch+1)
        status('GENERATOR_TRAINING',**row,checkpoint_epoch=1400)
    target=ROOT/'generator/epoch_1400.pt'
    assert updates==96600 and g_updates==49000
    save(ROOT/'generator/TRAIN_COMPLETE.json',{'finished':now(),'epochs':1400,'updates':updates,'generator_updates':g_updates,'checkpoint':str(target),'sha256':sha(target),'allowlist_sha256':sha(ROOT/'provenance/GENERATOR_ALLOWLIST.csv')},exclusive=True)

def generate():
    verify_frozen()
    if (ROOT/'synthetic/POOL_COMPLETE.json').exists():return
    assert (ROOT/'generator/TRAIN_COMPLETE.json').exists()
    target=ROOT/'generator/epoch_1400.pt';ck=torch.load(target,map_location='cpu',weights_only=False)
    assert ck['epochs_completed']==1400 and ck['prescribed_checkpoint_epoch']==1400
    seed(20261114);torch.set_num_threads(4)
    g,_=networks();g.load_state_dict(ck['generator']);g.eval()
    gen=torch.Generator().manual_seed(20261114)
    latent=torch.randn(3000,100,1,1,generator=gen);conditions=torch.cat([torch.zeros(1500,dtype=torch.long),torch.ones(1500,dtype=torch.long)])
    latentfile=ROOT/'synthetic/LATENTS_AND_CONDITIONS.pt'
    if latentfile.exists():
        old=torch.load(latentfile,weights_only=True);assert torch.equal(old['latent'],latent) and torch.equal(old['conditions'],conditions)
    else:atomic_torch(latentfile,{'latent':latent,'conditions':conditions,'sampling_seed':20261114,'checkpoint_sha256':sha(target)})
    def forward(z,c):
        with torch.no_grad():x=g(z,c)
        assert x.shape==(len(z),1,128,128);finite(x,'generated image')
        assert float(x.min())>=-1.000001 and float(x.max())<=1.000001
        return x
    # Both classes checked with the exact latents that will appear in the fixed pool.
    indices=torch.tensor([0,1,1500,1501]);probe=forward(latent[indices],conditions[indices])
    save(ROOT/'checks/GENERATION_PREFLIGHT.json',{'passed':True,'sampling_seed':20261114,'conditions':conditions[indices].tolist(),'label_mapping':{'0':'malignant','1':'benign'},'native_range':[float(probe.min()),float(probe.max())],'shape':list(probe.shape),'conversion':'fixed clamp[0,1],round255x,uint8; all outputs retained','checkpoint_sha256':sha(target)})
    rows=[];negative=0;above=0;count=0;minimum=1.;maximum=-1.
    for start in range(0,3000,32):
        x=forward(latent[start:start+32],conditions[start:start+32])
        negative+=int((x<0).sum());above+=int((x>1).sum());count+=x.numel();minimum=min(minimum,float(x.min()));maximum=max(maximum,float(x.max()))
        pixels=(x.clamp(0,1)*255).round().to(torch.uint8).numpy()
        for offset,array in enumerate(pixels):
            i=start+offset;condition=int(conditions[i]);cls='is_benign_false' if condition==0 else 'is_benign_true'
            path=ROOT/'synthetic'/cls/f'clean_mcgan_{i:04d}.png';path.parent.mkdir(exist_ok=True)
            # Resume only if bytes are the deterministic prescribed sample.
            import io
            b=io.BytesIO();Image.fromarray(array[0]).save(b,format='PNG');raw=b.getvalue()
            if path.exists():assert path.read_bytes()==raw,f'Existing generated bytes differ: {path}'
            else:path.write_bytes(raw)
            rows.append({'index':i,'condition':condition,'class':cls,'path':str(path),'relative_path':str(path.relative_to(ROOT/'synthetic')),'sha256':sha(path),'width':128,'height':128,'mode':'L'})
    assert Counter(r['class'] for r in rows)=={'is_benign_false':1500,'is_benign_true':1500}
    csvwrite(ROOT/'synthetic/POOL_MANIFEST.csv',rows)
    canonical=''.join(r['relative_path']+'\t'+r['sha256']+'\n' for r in sorted(rows,key=lambda r:r['relative_path']))
    digest=__import__('hashlib').sha256(canonical.encode()).hexdigest()
    for r in readcsv(ROOT/'provenance/GENERATOR_ALLOWLIST.csv'):
        path=ROOT/'mixed'/r['class']/('real__'+Path(r['source_path']).name);path.parent.mkdir(exist_ok=True)
        if not path.exists():path.symlink_to(r['source_path'])
    for r in rows:
        path=ROOT/'mixed'/r['class']/('syn__'+Path(r['path']).name)
        if not path.exists():path.symlink_to(r['path'])
    save(ROOT/'synthetic/POOL_COMPLETE.json',{'finished':now(),'images':3000,'per_class':1500,'pool_digest':digest,'checkpoint_sha256':sha(target),'latent_file_sha256':sha(latentfile),'manifest_sha256':sha(ROOT/'synthetic/POOL_MANIFEST.csv'),'raw_min':minimum,'raw_max':maximum,'negative_clipping_fraction':negative/count,'above1_clipping_fraction':above/count,'manual_filtering':False,'mixed_records':4104},exclusive=True)
    status('POOL_COMPLETE',pool_digest=digest)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['train','generate']);args=parser.parse_args()
    try:(train if args.stage=='train' else generate)()
    except BaseException as error:
        save(ROOT/'generator'/f'FAILURE_{args.stage}_{time.time_ns()}.json',{'error':str(error),'traceback':traceback.format_exc(),'time':now(),'protocol_changed':False})
        raise
