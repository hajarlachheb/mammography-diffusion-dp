#!/usr/bin/env python3
"""Export the CC-NET weights for public release.

The training checkpoint (diffusion_best_model.pth, ~10.4 GB) also holds the AdamW optimizer and scheduler state.
This script keeps only the class-conditioned U-Net state dict (U-Net + benign/malignant embedding), checks that it is
the epoch-22 checkpoint used for the paper, and writes a weights-only file that generate_ccnet.py loads directly.

    python generation/ccnet/export_release_weights.py \
        --checkpoint models/ldm_ccnet_mammography/diffusion_best_model.pth \
        --output ccnet_cbis_ddsm_epoch22_unet.pt
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

PAPER_CHECKPOINT_SHA256 = '822f9f205d99ee146bfbe7204a8449ce0f8a97a5b2f12cecc7953e3260d5d6d6'


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--skip_hash', action='store_true', help='skip the (slow) sha256 check of the 10 GB input')
    a = ap.parse_args()

    if not a.skip_hash:
        digest = sha256(a.checkpoint)
        if digest != PAPER_CHECKPOINT_SHA256:
            raise SystemExit(f'input sha256 {digest} is not the paper checkpoint {PAPER_CHECKPOINT_SHA256}')

    # Our own training checkpoint (contains optimizer objects), so full unpickling is needed here.
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    assert ck['epoch'] == 22 and abs(ck['scale_factor'] - 0.1) < 1e-12, (ck['epoch'], ck['scale_factor'])
    assert ck['source_model'] == 'Manojb/stable-diffusion-2-1-base', ck['source_model']
    state = {k: v.contiguous() for k, v in ck['model'].items()}
    torch.save(state, a.output)

    # Sanity check: the release file must load without unpickling arbitrary objects.
    torch.load(a.output, map_location='cpu', weights_only=True)
    info = {
        'file': a.output.name,
        'sha256': sha256(a.output),
        'bytes': a.output.stat().st_size,
        'tensors': len(state),
        'epoch': ck['epoch'],
        'best_loss': ck['best_loss'],
        'scale_factor': ck['scale_factor'],
        'source_model': ck['source_model'],
        'derived_from_checkpoint_sha256': PAPER_CHECKPOINT_SHA256 if not a.skip_hash else 'not checked',
    }
    a.output.with_suffix('.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
