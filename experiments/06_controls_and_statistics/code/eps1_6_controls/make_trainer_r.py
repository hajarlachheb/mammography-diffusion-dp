#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 8dbe103c60face2f86867ff3b6c589a7d6c0b789ca5f887a9ebf4b2abb860d4f
"""Build train_classifier_r.py = accepted instrumented trainer train_classifier_rc.py (sha 31559ee2...) + opt-in additions for the
reviewer controls of 2026-11-13. Every change is an exact string replacement that must match once. With no new flag the trainer
consumes every RNG stream exactly as train_classifier_rc.py does (checked by the per-lane gate: bit-identical rerun of an accepted run).

Additions:
  --r_step_log PATH            Lane R2. Per logical step: ||sum of clipped per-sample grads||, realised noise norm, their ratio, cosine
                               between the noisy sum and the clean clipped sum, number of sampled records. Norms and one dot product
                               only; no RNG use; the update is unchanged. Written as PATH (.npz) at the end of training.
  auprc_mal_gate head          always on (file output only): head with the best validation malignant-positive AUPRC inside the eps
                               window, next to the existing auprc_gate / auroc_gate heads. best_model.pth logic untouched.
  --r_loss_class_weights a,b   Lane R4b option 1: CrossEntropyLoss(weight=[a, b]) in class-index order (0 = is_benign_false = malignant,
                               1 = is_benign_true = benign).
  --r_postclip_class_weights a,b  Lane R4b option 2: each per-sample clipped gradient is multiplied by the weight of its class
                               (weights <= 1, so the per-record sensitivity stays <= C and the accounting is unchanged).
"""
import sys, hashlib
from pathlib import Path

SRC = Path('$MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109/scripts/train_classifier_rc.py')
OUT = Path(sys.argv[1])
EXPECT = '31559ee2e9dcadf9bd31b6465bb5731d757e97a91a7e5f7fbeb0ac43ad5534ff'
text = SRC.read_text()
assert hashlib.sha256(SRC.read_bytes()).hexdigest() == EXPECT, 'instrumented trainer changed'


def rep(old, new):
    global text
    n = text.count(old)
    assert n == 1, (n, old[:90])
    text = text.replace(old, new)


# flags
rep("    parser.add_argument('--rc_no_grad_diag', action='store_true', help='[rc] disable aggregate DP grad diagnostics')\n",
    "    parser.add_argument('--rc_no_grad_diag', action='store_true', help='[rc] disable aggregate DP grad diagnostics')\n"
    "    parser.add_argument('--r_step_log', type=str, default=None, help='[r] per-step DP gradient signal/noise log (.npz)')\n"
    "    parser.add_argument('--r_loss_class_weights', type=str, default=None, help='[r] a,b = CrossEntropyLoss class weights (index order)')\n"
    "    parser.add_argument('--r_postclip_class_weights', type=str, default=None, help='[r] a,b <= 1 = per-class factor on each clipped per-sample gradient')\n")

# per-step log inside the existing add_noise wrapper (after the noise has been added; reads p.grad / p.summed_grad only)
rep("        D['sum_ratio'] += sig / max(noise, 1e-12)\n",
    "        D['sum_ratio'] += sig / max(noise, 1e-12)\n"
    "        if _RC.get('step_log') is not None:\n"
    "            _dot = sum((p.grad.float().reshape(-1) * p.summed_grad.float().reshape(-1)).sum() for p in self.params).item()\n"
    "            _gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in self.params)).item()\n"
    "            _RC['step_log'].append((sig, noise, sig / max(noise, 1e-12), _dot / max(_gn * sig, 1e-30), _RC.get('_last_bs', 0)))\n")
# number of sampled records of this logical step: cur_bs is reset just above, so capture it before the reset
rep("        D['steps'] += 1; D['sum_bs'] += D['cur_bs']; D['cur_bs'] = 0\n",
    "        _RC['_last_bs'] = D['cur_bs']\n"
    "        D['steps'] += 1; D['sum_bs'] += D['cur_bs']; D['cur_bs'] = 0\n")

# post-clip class weights: same code as opacus 1.5.4 DPOptimizer.clip_and_accumulate with the clip factor multiplied by w[label]
rep("def _rc_pop_diag(opt):\n",
    "def _install_postclip_weights(opt, w):\n"
    "    import types\n"
    "    from opacus.optimizers.optimizer import _check_processed_flag, _mark_as_processed\n"
    "    assert float(max(w)) <= 1.0 + 1e-12 and float(min(w)) > 0\n"
    "    wt = torch.tensor(w, dtype=torch.float32)\n"
    "    def clip_and_accumulate(self):\n"
    "        if len(self.grad_samples[0]) == 0:\n"
    "            f = torch.zeros((0,), device=self.grad_samples[0].device)\n"
    "        else:\n"
    "            per_param_norms = [g.reshape(len(g), -1).norm(2, dim=-1) for g in self.grad_samples]\n"
    "            per_sample_norms = torch.stack(per_param_norms, dim=1).norm(2, dim=1)\n"
    "            f = (self.max_grad_norm / (per_sample_norms + 1e-6)).clamp(max=1.0)\n"
    "            lab = _RC['cur_labels']\n"
    "            assert len(lab) == len(f), (len(lab), len(f))\n"
    "            f = f * wt.to(f.device)[lab]\n"
    "        for p in self.params:\n"
    "            _check_processed_flag(p.grad_sample)\n"
    "            grad_sample = self._get_flat_grad_sample(p)\n"
    "            grad = torch.einsum('i,i...', f, grad_sample)\n"
    "            if p.summed_grad is not None:\n"
    "                p.summed_grad += grad\n"
    "            else:\n"
    "                p.summed_grad = grad\n"
    "            _mark_as_processed(p.grad_sample)\n"
    "    opt.clip_and_accumulate = types.MethodType(clip_and_accumulate, opt)\n"
    "\n\n"
    "def _rc_pop_diag(opt):\n")
rep("            for batch_idx, (images, labels) in enumerate(memory_safe_data_loader):\n"
    "                if batch_idx == 0:\n"
    "                    print(f\"  Processing first batch (batch {batch_idx+1})...\", flush=True)\n"
    "                images, labels = images.to(device), labels.to(device)\n",
    "            for batch_idx, (images, labels) in enumerate(memory_safe_data_loader):\n"
    "                if batch_idx == 0:\n"
    "                    print(f\"  Processing first batch (batch {batch_idx+1})...\", flush=True)\n"
    "                images, labels = images.to(device), labels.to(device)\n"
    "                _RC['cur_labels'] = labels\n")
rep("        if not args.rc_no_grad_diag:\n            _install_grad_diag(optimizer)\n",
    "        if args.r_postclip_class_weights:\n"
    "            _w = [float(x) for x in args.r_postclip_class_weights.split(',')]\n"
    "            print(f'[r] post-clip class weights (class-index order) = {_w}; sensitivity stays <= C', flush=True)\n"
    "            _install_postclip_weights(optimizer, _w)\n"
    "        if not args.rc_no_grad_diag:\n            _install_grad_diag(optimizer)\n"
    "        if args.r_step_log:\n"
    "            assert not args.rc_no_grad_diag\n"
    "            _RC['step_log'] = []\n")

# loss class weights
rep("    # Collect trainable params and optionally use a larger learning rate for the\n",
    "    if args.r_loss_class_weights:\n"
    "        _w = torch.tensor([float(x) for x in args.r_loss_class_weights.split(',')], dtype=torch.float32).to(device)\n"
    "        print(f'[r] loss class weights (class-index order) = {_w.tolist()}', flush=True)\n"
    "        criterion = nn.CrossEntropyLoss(weight=_w, label_smoothing=ls)\n"
    "\n"
    "    # Collect trainable params and optionally use a larger learning rate for the\n")

# extra head: best validation malignant-positive AUPRC inside the eps window
rep("        for _name, _val, _gate in (('auprc_gate', val_auprc, _gate_orig), ('auroc_gate', _rc_auroc, _gate_orig),\n",
    "        for _name, _val, _gate in (('auprc_gate', val_auprc, _gate_orig), ('auroc_gate', _rc_auroc, _gate_orig),\n"
    "                                   ('auprc_mal_gate', _RC['last_val'].get('auprc_other'), _gate_orig),\n")

# write the step log
rep("    _rc_save_head(model, Path(args.output_dir) / 'rc_head_final.pt',",
    "    if _RC.get('step_log') is not None:\n"
    "        _sl = np.asarray(_RC['step_log'], dtype=np.float64).reshape(-1, 5)\n"
    "        np.savez_compressed(args.r_step_log, steps=_sl, columns=np.array(['sum_clipped_norm', 'noise_norm', 'ratio', 'cosine_noisy_vs_clean', 'n_sampled_records']),\n"
    "                            steps_per_epoch=len(train_loader), sigma=float(optimizer.noise_multiplier), C=float(optimizer.max_grad_norm))\n"
    "        print(f'[r] step log: {_sl.shape[0]} steps -> {args.r_step_log}', flush=True)\n"
    "    _rc_save_head(model, Path(args.output_dir) / 'rc_head_final.pt',")

OUT.write_text(text)
print('written', OUT, hashlib.sha256(text.encode()).hexdigest())
