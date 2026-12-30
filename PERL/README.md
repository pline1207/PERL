# PERL | Phase-Encoding Restoration Learning

PERL reconstructs a clean MRI slice from a central band of the motion-corrupted image's phase-encoding spectrum. This workflow uses the IXI V11 model for Moderate and Heavy motion.

## Setup

Use Python 3.10+ with PyTorch installed for your device. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python train.py --help
python inference.py --help
```

Use precomputed NPZ slices with two aligned 2D arrays, `corrupted` and `clean`. Keep all slices from one subject in the same fold. The examples assume `data/heavy/1/IXI001_v0_s010.npz` and four more fold directories numbered 2 through 5. For fold evaluation, filenames must start with IXI followed by digits and a hyphen or underscore. Substitute a real filename for `IXI001_v0_s010.npz`. For Moderate, use `data/moderate/1/` through `data/moderate/5/`.

## Training

```bash
CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --data_root data --severity heavy --cv_fold 1 \
  --output_dir runs/heavy_fold1 --random_flip \
  --pe_lowfreq_axis row --pe_keep_ratio 0.80 --sampling_mode direct \
  --epochs 25 --batch_size 8 --val_batch_size 8 --lr 8e-5 \
  --num_workers 8 --verify_samples 128 --eval_samples 400 \
  --log_every 100 --save_every 5 --seed 42
```

Fold 1 is held out for testing, fold 2 for validation and folds 3–5 for training. Repeat with each test fold and a fresh output directory. Validation wraps from fold 5 to fold 1. For Moderate, change both the severity and run directory. Use `--amp false` on hardware without BF16 support.

The trainer saves the checkpoint with the highest validation PSNR in `checkpoints/best_val_psnr.pt` under the run directory and evaluates it after training. The example samples up to 400 slices per validation and test split. Set `--eval_samples 0` to use both full splits during training.

## Inference

Use a trusted V11 run directory containing `checkpoints/best_val_psnr.pt`. Keep `config.json` alongside the checkpoints directory for runs without embedded settings. Weights and MRI data are excluded from this repository.

```bash
python inference.py --run-dir runs/heavy_fold1 \
  --input data/heavy/1/IXI001_v0_s010.npz --output predictions/example.npy
```

This is the original paired-slice export path. It reads both keys during preprocessing. Only the processed corrupted image enters the model. The exporter uses EMA weights when present and follows the checkpoint's sampling mode. The example produces a single 256 × 256 float32 array in [0, 1]. Pass `--device cpu` for CPU inference. Choose an unused output filename.

## Full-fold evaluation

```bash
python evaluate.py --source train.py --run-dir runs/heavy_fold1 \
  --data-root data --fold 1 --samples 0 --device cuda:0
```

This command uses the existing direct-prediction evaluator. It reads the fold definitions from all five directories and scores the test fold only. Each evaluation creates a directory under `runs/heavy_fold1/interim_tests/` with `test_metrics.json`, `per_sample_metrics.csv`, evaluation metadata and a copy of the evaluated weights. Use `--samples 32` for a short check.

## IXI Severe (V13)

These archived scripts use a separate model and dataset layout. Inspect the original arguments before running them.

- Training `python experiments/severe/train_bbdm_v13_severe_full.py --help`
- Evaluation `python experiments/severe/eval_v13_severe_fulltest.py --help`

The replay requires CUDA and the training data root recorded in the checkpoint. Supply the V13 training file as `--source`.

## MR-ART (V12)

These archived scripts use a separate model and dataset layout. Inspect the original arguments before running them.

- Training `python experiments/mrart/train_bbdm_fullcorr_spectralcond_v11init_mrart.py --help`
- Evaluation `python experiments/mrart/retest_ours_mrart_v12_symlinkfix.py --help`

The original replay also requires the matching training source, saved V12 configuration, sample manifest and dataset paths. Check the source against your checkpoint before setting `--source`.
