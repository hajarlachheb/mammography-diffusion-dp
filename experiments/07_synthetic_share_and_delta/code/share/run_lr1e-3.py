# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: ad6e4cf536a508cb7c2279b494399877b72072bbc3e36efcf50fc6d9a8279919
"""One additional GPU worker: domain visualization, then tuned lambda fits."""
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parent
DATA=Path('$MDP_DATA')

def main():
    if not (ROOT/'figures/COMPLETE.json').exists():
        cmd=[sys.executable,str(ROOT/'scripts/feature_plot.py'),
             '--include_imagenet_baseline','--data_paths',
             'CBIS-DDSM='+str(DATA/'clean_richard_stage1_v1/real_train'),
             'CC-NET='+str(ROOT/'ccnet_only'),'BCDR='+str(DATA/'bcdr/test'),
             '--output_dir',str(ROOT/'figures'),'--model','swin_t',
             '--device','cuda','--batch_size','32','--num_workers','2',
             '--max_samples_per_dataset','500','--perplexity','30',
             '--seed','42','--normalize_05','--save_feature_cache',
             '--skip_per_checkpoint_plots']
        (ROOT/'figures/COMMAND.json').write_text(json.dumps(cmd,indent=2)+'\n')
        with (ROOT/'logs/features.log').open('a') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        import csv
        from collections import Counter
        rows=list(csv.DictReader((ROOT/'figures/tsne_points.csv').open()))
        counts=Counter(row['dataset'] for row in rows)
        assert counts=={'CBIS-DDSM':500,'CC-NET':500,'BCDR':500},counts
        (ROOT/'figures/COMPLETE.json').write_text(json.dumps(dict(counts=counts,dimensions=768,perplexity=30,seed=42),indent=2)+'\n')
        (ROOT/'figures/CAPTION.md').write_text(
            'Frozen ImageNet Swin-T feature space for 500 class-stratified random patches '
            'per domain: real CBIS-DDSM training, synthetic CC-NET, and real BCDR test. '
            'Features use the accepted 224×224 preprocessing and mean/std 0.5 normalization. '
            'A single joint t-SNE uses feature standardization, perplexity 30, PCA initialization '
            'and random seed 42. Color indicates domain; the companion plot shows diagnostic class. '
            'BCDR is used for descriptive visualization only. No training or parameter selection '
            'uses these coordinates. Local separation is exploratory evidence of feature differences; '
            '2D distances do not quantify domain shift or establish the cause of generalization errors.\n')
    subprocess.run([sys.executable,str(ROOT/'pipeline.py')],check=True)

if __name__=='__main__':
    try: main()
    except BaseException:
        (ROOT/'WORKER_FAILURE.txt').write_text(traceback.format_exc())
        raise
