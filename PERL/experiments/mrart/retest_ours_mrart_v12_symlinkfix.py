#!/usr/bin/env python3
"""Test-only evaluation of a saved MR-ART V12 spectral BBDM checkpoint.

For --test-cohort config, retain logical paths within the V12 8_1_1 split,
including symlinks whose targets are under V12 ALLTEST/test/heavy.
Reject unexpected external symlink targets and train/val subject overlap.
Does not train or overwrite the original run files.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch

RUN_NAME = "mrart_v12_fullcorr_spectralcond_v11init_5ep"
V12_NAME = "MR_ART_V12_AXIAL_TRANSPOSE_8_1_1"
V12_MANIFEST_ROOTS = {
    "MR_ART_V12_AXIAL_TRANSPOSE_8_1_1",
    "MR_ART_V12_AXIAL_TRANSPOSE_ALLTEST",
}
DEFAULT_SOURCE = "train_bbdm_v13_fullcorr_lfhf_psnrfocus_from_v11.py"


def fail(message: str):
    raise RuntimeError(message)


def get_options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--source", type=Path, default=None,
                   help="The EXACT Python training source used for this checkpoint")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--test-cohort", choices=["original", "config"], default="original",
                   help="original: exact saved manifest paths; config: current 8_1_1/test/heavy files (new evaluation)")
    p.add_argument("--all-test", action="store_true",
                   help="Evaluate every slice in the selected test cohort rather than the original eval_samples subset")
    return p.parse_args()


def load_source(path: Path):
    spec = importlib.util.spec_from_file_location("original_v12_bbdm_source", path)
    if spec is None or spec.loader is None:
        fail(f"Cannot import source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # guarded main() in original script is NOT called

    # Find the original 3-channel model class without changing its implementation.
    if not hasattr(module, "SpectralConditionUNet"):
        import ast
        tree = ast.parse(path.read_text(encoding="utf-8"))
        candidates = []
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Assign):
                    continue
                is_input_conv = any(
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                    and t.attr == "input_conv"
                    for t in sub.targets
                )
                call = sub.value
                if (
                    is_input_conv
                    and isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "Conv2d"
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and call.args[0].value == 3
                ):
                    candidates.append(node.name)
                    break

        if len(candidates) != 1:
            fail(f"3-channel model class must be unique; found: {candidates}")

        original_name = candidates[0]
        original_class = getattr(module, original_name)
        module.SpectralConditionUNet = original_class
        print(f"[MODEL CLASS] {original_name} (original 3-channel class)", flush=True)
    needed = ("SpectralConditionUNet", "BrownianBridgeDiffusion", "PrecomputedBridgeDataset",
              "discover_split_records", "subject_balanced_subset_records", "make_loader", "evaluate",
              "parse_int_list", "build_parser")
    missing = [name for name in needed if not hasattr(module, name)]
    if missing:
        fail(f"Wrong training source {path}; missing: {missing}. Pass --source EXACT_TRAIN_SCRIPT.py")
    return module


def settings_from_original(module, config: dict, saved_args: dict, output_dir: Path):
    # Parse module defaults, and then restore saved experiment arguments.
    defaults = module.build_parser().parse_args([
        "--data_root", str(saved_args.get("data_root", config.get("data_root", ""))),
        "--output_dir", str(output_dir),
    ])
    params = vars(defaults)
    params.update(config)
    params.update(saved_args)  # checkpoint is the exact state being evaluated
    params["output_dir"] = output_dir
    return SimpleNamespace(**params)


def main():
    cli = get_options()
    project = cli.project.expanduser().resolve()
    run = (cli.run_dir or project / "runs" / RUN_NAME).expanduser().resolve()
    ckpt_path = run / "checkpoints" / "best_val_psnr.pt"
    config_path = run / "config.json"
    manifest_path = run / "paired_samples.json"
    for path in (ckpt_path, config_path, manifest_path):
        if not path.is_file():
            fail(f"Missing: {path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        fail("config.json must be an object")
    print("[CHECKPOINT]", ckpt_path, flush=True)
    print("[CONFIG]", config_path, flush=True)
    # Only load a checkpoint that you created and trust. PyTorch optimizer payloads require weights_only=False.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        fail("Checkpoint must contain a 'model' state_dict")
    saved_args = ckpt.get("args") or {}
    if isinstance(saved_args, argparse.Namespace):
        saved_args = vars(saved_args)
    if not isinstance(saved_args, dict):
        fail("Unsupported checkpoint 'args' field")

    for key in ("data_root", "cv_fold", "severity", "input_key", "target_key",
                "normalization", "pe_lowfreq_axis", "pe_keep_ratio", "image_size",
                "sampling_mode", "sample_steps", "eval_samples"):
        if key in config and key in saved_args and str(config[key]) != str(saved_args[key]):
            fail(f"Checkpoint/config disagree on {key}: {saved_args[key]!r} vs {config[key]!r}")

    original_root = saved_args.get("data_root", config.get("data_root", ""))
    root = Path(str(original_root)).expanduser().resolve()
    if root.name != V12_NAME:
        fail(f"This runner is V12 ONLY. Saved data_root is {root}; expected */{V12_NAME}")
    if int(saved_args.get("cv_fold", config.get("cv_fold", 0))) != 0:
        fail("This run unexpectedly uses CV folds; cannot assume V12 train/val/test split")

    source = cli.source
    if source is None:
        named = saved_args.get("source_script") or config.get("source_script")
        if named:
            source = Path(str(named))
        else:
            source = project / DEFAULT_SOURCE
    source = Path(source).expanduser()
    if not source.is_absolute():
        source = project / source
    source = source.resolve()
    if not source.is_file():
        fail(f"Training source missing: {source}. Specify --source /path/to/original_training.py")
    print("[SOURCE]", source, flush=True)
    m = load_source(source)

    tag = f"retest_{cli.test_cohort}_{'all' if cli.all_test else 'subset'}_"
    output = (cli.output_dir or run / (tag + datetime.now().strftime("%Y%m%d_%H%M%S"))).expanduser().resolve()
    if output.exists():
        fail(f"Refusing to overwrite existing output: {output}")
    args = settings_from_original(m, config, saved_args, output)
    if cli.all_test:
        args.eval_samples = 0
        args.max_test_batches = 0
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(original_manifest, dict) or not isinstance(original_manifest.get("test"), list):
        fail("paired_samples.json lacks original 'test' list")
    # Two explicitly different cohorts; never claim they are interchangeable.
    if cli.test_cohort == "original":
        test_paths = []
        observed_roots = set()
        absent = []
        for item in original_manifest["test"]:
            raw_path = item.get("archive_path") if isinstance(item, dict) else item
            if not isinstance(raw_path, str):
                fail("Unexpected item in saved test manifest")
            path = Path(raw_path).expanduser().resolve()
            if (path.parent.name != str(args.severity) or path.parent.parent.name != "test"
                    or path.parents[2].name not in V12_MANIFEST_ROOTS):
                fail(f"Manifest path is not under an expected MR-ART V12 test split: {path}")
            observed_roots.add(path.parents[2])
            if not path.is_file():
                absent.append(path)
            test_paths.append(path)
        if len(observed_roots) != 1:
            fail(f"Manifest mixes multiple test roots: {sorted(map(str, observed_roots))}")
        actual_test_root = next(iter(observed_roots))
        if absent:
            fail(f"{len(absent)} original test files missing (example: {absent[0]}). "
                 "Cannot replay EXACTLY without the original files. If you want "
                 "a NEW evaluation on the 8_1_1 cohort, pass "
                 "--test-cohort config --all-test instead.")
        if actual_test_root != root:
            print(f"[SPLIT WARNING] Saved config data_root: {root}", flush=True)
            print(f"[SPLIT WARNING] Saved manifest test root: {actual_test_root}", flush=True)
            print("[SPLIT WARNING] Evaluating original manifest, NOT the 8_1_1 cohort. "
                  "Do not compare directly to 8_1_1 baselines without verifying "
                  "identical test samples.", flush=True)
    else:
        split = root / "test" / str(args.severity)
        if not split.is_dir():
            fail(f"Missing config V12 test folder: {split}")
        # IMPORTANT: Path.resolve() follows symlinks. The V12 8_1_1 split may
        # contain NPZ links to files physically stored in V12 ALLTEST/test/heavy.
        # Preserve the *logical* 8_1_1/test/heavy path in the evaluated cohort.
        # Only use resolve() to validate the physical file target separately.
        logical_split = split.absolute()
        allowed_real_roots = {logical_split.resolve()}
        allowed_real_roots.add((root.parent / "MR_ART_V12_AXIAL_TRANSPOSE_ALLTEST"
                                / "test" / str(args.severity)).resolve())
        test_paths = [Path(r.archive_path).expanduser().absolute()
                      for r in m.discover_split_records(split)]
        actual_test_root = root
        if len(test_paths) != 4480:
            fail(f"8_1_1 test split has {len(test_paths)} files; expected 4480. "
                 "Inspect your data before running a comparison.")
        bad_files = []
        linked_count = 0
        for p in test_paths:
            if not p.is_relative_to(logical_split) or not p.is_file():
                bad_files.append((p, "missing or outside logical 8_1_1 test split"))
                continue
            physical = p.resolve()
            if physical != p:
                linked_count += 1
            if not any(physical.is_relative_to(allowed) for allowed in allowed_real_roots):
                bad_files.append((p, f"unexpected physical target {physical}"))
        if bad_files:
            fail(f"{len(bad_files)} invalid config test paths; "
                 f"first: {bad_files[0][0]} ({bad_files[0][1]})")
        print(f"[PATH CHECK] all 4480 logical paths are in {logical_split}; "
              f"{linked_count} resolve to another physical path", flush=True)
        # This checkpoint may have been trained with an ALLTEST-based manifest.
        # Reject an 8_1_1 comparison if it would evaluate a training/val subject.
        if not all(isinstance(original_manifest.get(k), list) and original_manifest[k]
                   for k in ("train", "val")):
            fail("Saved train/val manifest is missing; cannot exclude subject leakage "
                 "for the new 8_1_1 test cohort.")
        def subject_ids(items):
            result = set()
            for item in items:
                raw = item.get("archive_path") if isinstance(item, dict) else item
                if not isinstance(raw, str):
                    fail("Unexpected path in train/val manifest")
                result.add(m.subject_key_from_sample_key(m.canonical_sample_key(raw)))
            return result
        new_test_subjects = subject_ids([str(p) for p in test_paths])
        excluded_subjects = subject_ids(original_manifest["train"] + original_manifest["val"])
        overlap = new_test_subjects & excluded_subjects
        if overlap:
            fail(f"SUBJECT LEAKAGE: {len(overlap)} of the config test subjects "
                 f"are in this checkpoint's saved train/val manifest. "
                 f"Examples: {sorted(overlap)[:5]}. Do not report this "
                 "as held-out testing; use original manifest or retrain "
                 "with a proper 8_1_1 subject split.")
        print(f"[LEAKAGE CHECK] 0 overlapping subjects; "
              f"test={len(new_test_subjects)} train/val={len(excluded_subjects)}", flush=True)
        print("[NEW COHORT] Evaluating config V12 8_1_1 test split; "
              "this is NOT an exact replay of the original ALLTEST manifest.", flush=True)
    if len(set(test_paths)) != len(test_paths):
        fail("Duplicate test paths in saved manifest")
    test_records = [m.SampleRecord(archive_path=str(p)) for p in test_paths]
    if not cli.all_test:
        test_records = m.subject_balanced_subset_records(test_records, int(args.eval_samples))
    print(f"[TEST] cohort={cli.test_cohort} | {len(test_records)} / {len(test_paths)} test slices", flush=True)
    if cli.test_cohort == "original" and len(test_paths) != 4480:
        print(f"[NOTE] Original manifest has {len(test_paths)} test slices, not 4480. "
              "Do not label this as the 8_1_1 test cohort.", flush=True)
    if not test_records:
        fail("Empty test split")

    ds_params = {
        "records": test_records,
        "image_size": int(args.image_size),
        "input_key": str(args.input_key),
        "target_key": str(args.target_key),
        "normalization": str(args.normalization),
        "random_flip": False,
        "pe_lowfreq_axis": str(args.pe_lowfreq_axis),
        "pe_keep_ratio": float(args.pe_keep_ratio),
        "brain_mask_key": getattr(args, "brain_mask_key", "brain_mask"),
    }
    ds_signature = inspect.signature(m.PrecomputedBridgeDataset)
    ds = m.PrecomputedBridgeDataset(**{k: v for k, v in ds_params.items() if k in ds_signature.parameters})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = m.make_loader(ds, int(args.val_batch_size), shuffle=False,
                           num_workers=int(args.num_workers), pin_memory=device.type == "cuda")

    network = m.SpectralConditionUNet(
        base_channels=int(args.base_channels),
        channel_mults=m.parse_int_list(args.channel_mults) if isinstance(args.channel_mults, str) else args.channel_mults,
        num_res_blocks=int(args.num_res_blocks),
        attention_downsample_factors=m.parse_int_list(args.attention_downsample_factors)
            if isinstance(args.attention_downsample_factors, str) else args.attention_downsample_factors,
        dropout=float(args.dropout),
    )
    bridge = m.BrownianBridgeDiffusion(
        model=network, timesteps=int(args.timesteps),
        bridge_noise_scale=float(args.bridge_noise_scale), objective=str(args.objective),
    )
    weights = ckpt.get("ema_model")
    used = "ema_model" if weights is not None else "model"
    if weights is None:
        weights = ckpt["model"]
    try:
        bridge.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        fail(f"Architecture mismatch with source {source}. NOT EVALUATED.\n{exc}\n"
             "Pass --source pointing at the original V12 training script.")
    bridge.to(device).eval()
    print(f"[MODEL] loaded {used}; checkpoint epoch={ckpt.get('epoch', 'unknown')}; device={device}", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    samples = output / "samples"
    samples.mkdir()
    if hasattr(m, "set_global_seed"):
        m.set_global_seed(int(args.seed))
    with torch.inference_mode():
        stats = m.evaluate(bridge, loader, device, args, split_name="test",
                           sample_dir=samples, epoch=int(ckpt.get("epoch", 0)))
    metrics = asdict(stats) if is_dataclass(stats) else stats
    if not isinstance(metrics, dict):
        fail("Unexpected evaluator return type")
    (output / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    provenance = {
        "checkpoint": str(ckpt_path), "checkpoint_state": used,
        "checkpoint_epoch": ckpt.get("epoch"), "source_script": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "config_dataset_root": str(root), "actual_test_root": str(actual_test_root),
        "test_cohort": cli.test_cohort, "split_root_discrepancy": actual_test_root != root,
        "test_count": len(test_records),
        "test_path_sha256": hashlib.sha256("\n".join(str(r.archive_path) for r in test_records).encode()).hexdigest(),
        "full_test": cli.all_test, "eval_samples": args.eval_samples,
        "max_test_batches": args.max_test_batches, "sampling_mode": args.sampling_mode,
        "sample_steps": args.sample_steps,
    }
    (output / "retest_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[DONE]", output / "test_metrics.json", flush=True)
    for name in ("output_full_psnr", "output_full_ssim", "output_foreground_psnr", "output_foreground_ssim", "number_of_samples"):
        if name in metrics:
            print(f"  {name}: {metrics[name]}", flush=True)


if __name__ == "__main__":
    main()
