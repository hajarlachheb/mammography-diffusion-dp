# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: e95b7fd2871958b37e36706f44caa09bdb66635adc797572d695b3f8378693df
from run import *
from PIL import Image

def audit():
 sources=[]
 for p in [ROOT/'analysis/ccnet_provenance_check_20261110/CCNET_PROVENANCE_CHECK.md',ROOT/'analysis/ccnet_provenance_check_20261110/CCNET_PROVENANCE_CHECK.json',PF/'task3_generator_provenance/TASK3_GENERATOR_PROVENANCE.md',ROOT/'analysis/table1_synthetic_quality_review_20261114/CCNET_SELECTION_EVIDENCE.md']:
  sources.append(evidence(p))
 model=Path('$MDP_MODELS/ldm_ccnet_mammography')
 for p in model.glob('*'):
  if p.suffix in ['.json','.log']:sources.append(evidence(p))
 for p in [ROOT/'src/generation/train_ldm_ccnet.py',ROOT/'src/generation/generate_ldm_ccnet.py']:
  sources.append(evidence(p))
 ck=[]
 for p in [model/'diffusion_best_model.pth',model/'unet_final.pt']:
  ck.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'pool_link':'INFERRED for best checkpoint; final checkpoint also survives; no generation-time binding manifest'})
 write('CCNET_CHECKPOINT_HASHES.csv',ck)
 data=Path('$MDP_DATA/cbis-ddsm');sets={};counts=[]
 for split in ['train','val','test']:
  ps=sorted(data.glob(split+'/*/*.png'));records=[]
  for p in ps:
   with Image.open(p) as im:
    a=np.asarray(im.convert('L'));decoded=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
   records.append({'sha256':sha(p),'pixel_sha256':decoded,'patient':re.search(r'P_\d{5}',p.name).group(0)})
  sets[split]=records
  counts.append({'split':split,'evidence':'current accepted folder; reconstructed candidate membership, NOT historical loader manifest','images':len(ps),'patients':len(set(r['patient'] for r in records)),'duplicate_file_hash_excess':len(ps)-len(set(r['sha256'] for r in records)),'duplicate_decoded_pixel_excess':len(ps)-len(set(r['pixel_sha256'] for r in records)),'sorted_file_hash_list_digest':hashlib.sha256('\n'.join(sorted(r['sha256'] for r in records)).encode()).hexdigest()})
 write('CURRENT_SPLIT_COUNTS.csv',counts)
 overlap=[]
 for a,b in [('train','val'),('train','test'),('val','test')]:
  overlap.append({'split_A':a,'split_B':b,'patient_overlap':len({r['patient'] for r in sets[a]}&{r['patient'] for r in sets[b]}),'file_hash_overlap':len({r['sha256'] for r in sets[a]}&{r['sha256'] for r in sets[b]}),'decoded_pixel_overlap':len({r['pixel_sha256'] for r in sets[a]}&{r['pixel_sha256'] for r in sets[b]}),'historical_generator_overlap':'UNKNOWN: original loader membership unrecovered'})
 write('CURRENT_SPLIT_OVERLAP.csv',overlap)
 # Pool identity is established, its checkpoint ancestry is not.
 pool=Path('$MDP_DATA/synthetic_ldm_ccnet');ps=sorted(pool.glob('*/*.png'))
 assert len(ps)==3000
 dump('CCNET_POOL_IDENTITY.json',{'path':str(pool),'images':3000,'class_counts':dict(collections.Counter(p.parent.name for p in ps)),'sorted_image_hash_digest':hashlib.sha256('\n'.join(sha(p) for p in ps).encode()).hexdigest(),'checkpoint_link':'INFERRED, not proven; missing sampling command/log/config, checkpoint-to-image manifest and latent/seed records'})
 write('AUDIT_SOURCE_MANIFEST.csv',sources)
 dump('AUDIT_FINDINGS.json',{'historical_file_membership':'UNRECOVERED','current_candidate_train_images':1104,'current_candidate_train_patients':578,'val_and_test_generator_training_exclusion':'strongly inferred from paths and step-count evidence, NOT directly verified','checkpoint_selection':'training-loss-based epoch22 supported by contemporaneous log and training_info','generator_family_selection':'UNKNOWN; later classifier test-as-validation evidence does not establish original family-selection decision','BCDR':'external cohort; no BCDR path in surviving generator training args; historical exclusion from all generator development/selection not demonstrable without decision records','smallest_additional_evaluation':'First recover a frozen loader/generation manifest and prespecified selection record if any. If none can be recovered, a fixed-model evaluation on an untouched external cohort with a documented development exclusion, prespecified settings and patient-group uncertainty. No generator retraining requested or run; cohort size requires a precision/power target.'})
 print('AUDIT COMPLETE',flush=True)
if __name__=='__main__':audit()
