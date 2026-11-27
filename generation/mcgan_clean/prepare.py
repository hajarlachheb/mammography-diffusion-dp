# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: fbe3cb26b590492c5b731c11c8c545a9f2cea302cb63eb7afddc6bb7a796ce34
"""Freeze the requested protocol, exact real cohorts and instrumented accepted R7 trainer."""
import difflib
import json
import shutil
from collections import Counter
from pathlib import Path
from common import *

assert not (ROOT / 'PROTOCOL.json').exists(), 'Preparation is immutable; use existing prepared artifacts'
for name in ['logs', 'generator', 'synthetic', 'mixed', 'runs', 'decisions', 'checks', 'exports', 'scripts', 'provenance']:
    (ROOT / name).mkdir(exist_ok=True)
audit = WS / 'analysis/mcgan_provenance_resolution_20261114'
with __import__('zipfile').ZipFile(audit.with_suffix('.zip')) as z: assert z.testzip() is None
source_rows = readcsv(audit / 'evidence/IMAGE_MANIFEST.csv')
rows = [r for r in source_rows if r['set'] in ['permitted_train1104','validation192','test402','bcdr_test1106']]
for r in rows: assert sha(r['source_path']) == r['sha256'], r['source_path']
train = [r for r in rows if r['set'] == 'permitted_train1104']
assert len(train) == 1104 and len({r['patient_id'] for r in train}) == 578
assert Counter(r['class'] for r in train) == {'is_benign_false':525,'is_benign_true':579}
for split in ['validation192','test402','bcdr_test1106']:
    held = [r for r in rows if r['set'] == split]
    assert not {r['patient_id'] for r in train} & {r['patient_id'] for r in held}
    assert not {r['sha256'] for r in train} & {r['sha256'] for r in held}
csvwrite(ROOT / 'provenance/REAL_COHORT_MANIFEST.csv', rows)
csvwrite(ROOT / 'provenance/GENERATOR_ALLOWLIST.csv', train)
save(ROOT / 'checks/COHORTS.json', {'train_patches':1104,'train_patients':578,'train_malignant':525,'train_benign':579,'validation':192,'cbis_test':402,'bcdr_test':1106,'byte_and_namespaced_patient_overlap':0,'bcdr_identifier_limit':'Dataset-scoped IDs do not establish cross-dataset identity','audit_zip_sha256':sha(audit.with_suffix('.zip'))}, exclusive=True)

# The public architectural modules are used directly, unchanged.
public = audit / 'evidence/public/mammo_code'
for rel in ['gan_compare/training/io.py','gan_compare/scripts/train_gan.py','gan_compare/configs/gan/dcgan_config.yaml','gan_compare/dataset/mammo_dataset.py']:
    target = ROOT / 'vendor' / rel; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(public/rel,target)
for rel in ['config.yml','metadata.json','__init__.py']:
    shutil.copy2(audit/'evidence/public/package_7382545'/rel, ROOT/'provenance'/('released_reference_'+rel.replace('__init__.py','generation_code.txt')))
r7 = Path('$MDP_RESULTS/paper_final/eps1_reviewer_controls/scripts/train_classifier_r.py')
original = r7.read_text(); text = original
shutil.copy2(r7, ROOT / 'scripts/accepted_r7.py')
hook = (ROOT / 'classifier_hooks.py').read_text()
text = text.replace("_RC = {'last_val': {}, 'diag': None}", "_RC = {'last_val': {}, 'diag': None}\n" + hook)
needle = "    _y = np.asarray(all_labels); _p = np.asarray(all_probs, dtype=np.float64)"
assert text.count(needle)==1
text=text.replace(needle, needle+"\n    _RC['validation_labels']=_y.copy(); _RC['validation_probs']=_p.copy()")
assert text.count('    for epoch in range(args.epochs):') == 1
text = text.replace('    for epoch in range(args.epochs):', '''    _clean_out = Path(args.output_dir)
    _clean_loaded = _clean_resume_load(_clean_out, model, optimizer, privacy_engine)
    _clean_start = 0
    if _clean_loaded:
        results = _clean_loaded['results']
        _clean_start = _clean_loaded['next_epoch']
        best_val_acc = _clean_loaded['tracking']['best_val_acc']
        best_val_auprc = _clean_loaded['tracking']['best_val_auprc']
        best_val_loss = _clean_loaded['tracking']['best_val_loss']
        best_selection_loss = _clean_loaded['tracking']['best_selection_loss']
        best_early_stopping_auprc = _clean_loaded['tracking']['best_early_stopping_auprc']
        saved_best_checkpoint = _clean_loaded['tracking']['saved_best_checkpoint']
        patience_counter = _clean_loaded['tracking']['patience_counter']
        epoch = _clean_start-1
        current_epsilon = results['epsilon'][-1]
        val_acc = results['val_acc'][-1]
        val_loss = results['val_loss'][-1]
        val_auprc = results['val_auprc'][-1]
    _clean_actual_lr = [float(g['lr']) for g in optimizer.param_groups]
    assert _clean_actual_lr and all(x == args.learning_rate for x in _clean_actual_lr)
    assert len(train_dataset)==4104 and len(val_dataset)==192
    assert len(train_loader)==33 and abs(train_loader.sample_rate-1/33)<1e-15
    with (_clean_out/'LR_CHECK.json').open('w') as _f:
        json.dump({'requested':args.learning_rate,'actual_optimizer_lrs':_clean_actual_lr,'PASS':True},_f)
    for epoch in range(_clean_start, args.epochs):''')
marker = '        # Early stopping check'
assert text.count(marker) == 1
extra = '''        # Observe only: persist exact accepted optimizer/accountant/selection state.
        _clean_epoch_save(locals(), _RC, args)

'''
text = text.replace(marker, extra + marker)
assert "results['rc_args']" in text
(ROOT / 'scripts/train_classifier.py').write_text(text)
(ROOT / 'provenance/CLASSIFIER_INSTRUMENTATION.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=str(r7),tofile='scripts/train_classifier.py')))
shutil.copy2(WS / 'src/evaluation/evaluate_classifier.py', ROOT / 'scripts/evaluate_classifier.py')
protocol = {'created':now(),'public_repo':'https://github.com/RichardObi/mammo_dp','public_commit':COMMIT,
 'generator':{'seed':42,'checkpoint_epoch':1400,'epoch_semantics':'1400 complete passes; epoch_index0=1399','initialization':'scratch','use_dp':False,
 'allowlist_sha256':sha(ROOT/'provenance/GENERATOR_ALLOWLIST.csv'),'images':1104,'patients':578,'class_mapping':{'is_benign_false':0,'is_benign_true':1},
 'image_size':128,'input_range':[0,1],'nz':100,'ngf':64,'ndf':64,'nc_including_condition':2,'n_cond':2,'embedding_dimensions':50,'normalization':'BatchNorm2d',
 'generator_kernel':4,'discriminator_kernel':6,'leakiness':0.1,'batch_size':16,'batches_per_epoch':69,'optimizer':'Adam','lr_g':1e-4,'lr_d':1e-4,'betas':[0.5,0.999],'weight_decay':0,
 'smoothing_real':[0.7,1.2],'fake_label':0,'G_target':1,'updates':'D every batch; G on batch indices0,2,...68; public d_iters_per_g_update=1 and epoch-local counter reset;69D/35G per epoch','expected_D_updates':96600,'expected_G_updates':49000,
 'augmentation':{'horizontal_flip':0.5,'vertical_flip':0.5,'random_resized_crop_scale':[0.95,1.0],'random_resized_crop_ratio':[0.95,1.1],'note':'pinned public script values; reference prose differs'},
 'compatibility':'same public G/D parameterized architecture; D final Sigmoid expressed in BCEWithLogitsLoss to preserve targets above1 under currentPyTorch; no target clipping',
 'resume':'epoch-boundary checkpoints, G/D/Adam/RNG/order state; no alternate epoch selection'},
 'generation':{'seed':20261114,'n':3000,'per_class':1500,'batch_size':32,'conversion':'fixed saturation to real training range[0,1], multiply255, round nearest, uint8 grayscalePNG; report clipping fractions; replaces historical modulo-overflow conversion','pool_shared_across_runs':True,'filtering':'none; any invalid/nonfinite sample fails stage'},
 'classifier':{'epsilon':[1,6,60],'delta':1e-4,'lr_grid':[1e-5,1e-4,1e-3,1e-2],'seeds':[42,43,44],'runs':36,'epochs':300,'records':4104,'q':1/33,'updates_per_epoch':33,'updates':9900,'requested_batch':128,'expected_batch':124,'physical_batch':32,'head':'ref_mlp','backbone':'frozen ImageNet Swin-T','optimizer':'AdamW','weight_decay':1e-8,'label_smoothing':0.1,'C':1,'accountant':'RDP','secure_mode':False,'checkpoint_rule':'max validation benign AUPRC within[.75,1.05]×epsilon; exact tie lower validation loss','LR_rule':'three-seed validation mean; exact tie smallestLR','test_firewall':'ALL_DECISIONS_LOCKED.json saved+hashed before any test evaluation'},
 'bootstrap':{'draws':1000,'rng_seed':20261109,'unit':'CBIS patient; reconstructed BCDR patient/group','statistic':'mean seed-matched metric difference; same group resample for all seeds and arms','seed_uncertainty':'sample SD and separate Student-t interval; ten-seed summaries excluded'},
 'privacy_scope':'non-private generator; classifier-only accountant, not end-to-end or patient DP'}
save(ROOT / 'PROTOCOL.json',protocol,exclusive=True)
jobs=[{'id':f'CleanMCGAN_eps{e}_lr{lr:g}_seed{s}','epsilon':e,'lr':lr,'seed':s,'output':str(ROOT/'runs'/f'CleanMCGAN_eps{e}_lr{lr:g}_seed{s}')} for e in [1,6,60] for lr in [1e-5,1e-4,1e-3,1e-2] for s in [42,43,44]]
save(ROOT / 'JOBS.json',jobs,exclusive=True)
print('PREPARED: exact allowlist, pinned architecture, 36 classifier jobs',flush=True)
