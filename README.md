# Refining rare predicates in video scene graphs

University project (Praktikum) at the CAMP chair, TU Munich, 2026. Full write-up in [`report/report_Geisenheyner.pdf`](report/report_Geisenheyner.pdf).

In Action Genome, a few contact predicates like `holding` and `touching` make up most of the labels. The rare ones (`drinking_from`, `eating`, `wiping`, `writing_on`, `twisting`) are mostly more specific versions of those, and scene graph models recover them poorly.

I kept a pretrained TEMPURA model frozen and trained a small head on top that adds a correction to its contact logits. The last layer starts at zero, so training begins exactly at the baseline. One variant also gets a 12-number description of how the object and person boxes move between frames.

Results on the PredCls protocol (mean recall at K=20):

| | all predicates | 5 rare ones |
|---|---|---|
| A: TEMPURA, frozen | 0.403 | 0.069 |
| B: + correction head | 0.499 | 0.273 |
| C: + correction head + motion | 0.497 | 0.249 |
| same head, replacing instead of correcting | 0.371 | 0.019 |

The gain comes from predicting a correction, not from the motion feature. The same head trained to replace TEMPURA's output ends up below the baseline.

## Code

```
src/        cache_features.py   run frozen TEMPURA once, save features, logits, motion, labels
            train_head.py       train the correction head on the cache
            eval_head.py        evaluate A/B/C with TEMPURA's own evaluator
analysis/   diagnostics and figures for the report
cluster/    SLURM job scripts from my runs
patches/    the small changes TEMPURA needs to build on a current setup
```

TEMPURA ([Nag et al., CVPR 2023](https://github.com/sayaknag/unbiasedSGG)) is not included. Clone it separately and apply what's described in [`patches/README.md`](patches/README.md).

## How I ran it

I trained everything on a GPU cluster with SLURM; the job scripts I used are in `cluster/` (partition names and paths are specific to my setup, so adjust them). The steps, in order:

1. Set up the environment TEMPURA needs (Python 3.7, PyTorch 1.10 with CUDA 11.1) and apply the changes in `patches/`.
2. Download Action Genome and reproduce the TEMPURA baseline.
3. Run the frozen backbone once and cache its features, logits and motion features (`src/cache_features.py`, ~376k training pairs).
4. Train the correction heads on the cache (`src/train_head.py`) and evaluate A/B/C (`src/eval_head.py`).

The Python entry points in `src/` don't depend on SLURM, so they also run on any single machine with a GPU.

Once the cache exists, most analysis scripts run on a CPU in seconds and only need `numpy`, `matplotlib` and `gensim`:

```bash
python3 analysis/confusion_analysis.py
python3 analysis/text_embedding_analysis.py --out results/
python3 analysis/motion_diagnostics.py --ag_root $AG_ROOT --out results/
```
