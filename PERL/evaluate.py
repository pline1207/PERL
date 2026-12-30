from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
DEFAULT_SOURCE = 'mri_motion_bbdm_logonly/train_bbdm_npz_pe_lowfreq_bridge_nocond_5fold_v11.py'

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def resolve_path(value, root):
    path = Path(value).expanduser()
    candidate = path if path.is_absolute() else root / path
    if candidate.exists():
        return candidate.resolve()
    if '/JODDI/' in str(path):
        candidate = root / str(path).split('/JODDI/', 1)[1]
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f'Path not found: {value}')

def freeze_checkpoint(source, target):
    with source.open('rb') as reader:
        before = os.fstat(reader.fileno())
        with target.open('xb') as writer:
            shutil.copyfileobj(reader, writer, length=4 * 1024 * 1024)
        after = os.fstat(reader.fileno())
    need((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Checkpoint changed during copying. Run again.')
    need(target.stat().st_size == before.st_size, 'Incomplete checkpoint copy.')
    return dict(size_bytes=before.st_size, mtime_ns=before.st_mtime_ns)

def choose_state(checkpoint, requested):
    if requested == 'auto':
        requested = 'ema_model' if checkpoint.get('ema_model') is not None else 'model'
    need(isinstance(checkpoint.get(requested), dict), f'Checkpoint does not contain {requested}.')
    return (requested, checkpoint[requested])

def subject_key(sample_key):
    match = re.match('^(IXI\\d+)(?=[_-])', sample_key)
    need(match is not None, f'Cannot parse subject ID: {sample_key}')
    return match.group(1)

def integer_list(value):
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    return [int(x.strip()) for x in str(value).split(',') if x.strip()]

def load_source(path, root):
    sys.path.insert(0, str(root / 'mri_motion_bbdm_logonly'))
    sys.path.insert(0, str(path.parent))
    name = 'ixi_best_evaluation_native'
    spec = importlib.util.spec_from_file_location(name, path)
    need(spec is not None and spec.loader is not None, 'Cannot import the training source.')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def build_network(native, args):
    conditional = 'condition' in inspect.signature(native.BrownianBridgeDiffusion.direct_endpoint).parameters
    name = 'RawConditionUNet' if conditional else 'NoConditionUNet'
    need(hasattr(native, name), f'Missing model definition: {name}')
    network = getattr(native, name)(base_channels=args.base_channels, channel_mults=integer_list(args.channel_mults), num_res_blocks=args.num_res_blocks, attention_downsample_factors=integer_list(args.attention_downsample_factors), dropout=args.dropout)
    if conditional:
        need(args.raw_condition_mode in ('raw', 'residual'), 'Unknown raw_condition_mode.')
    return (network, conditional)

def predict_direct(native, bridge, corrupted, args, conditional):
    lowfreq = native.centered_pe_lowfrequency_projection_torch(corrupted, args.pe_lowfreq_axis, args.pe_keep_ratio)
    endpoint = lowfreq * 2.0 - 1.0
    if not conditional:
        return bridge.direct_endpoint(endpoint)
    if args.raw_condition_mode == 'raw':
        condition = corrupted * 2.0 - 1.0
    elif args.raw_condition_mode == 'residual':
        condition = 2.0 * (corrupted - lowfreq)
    else:
        raise RuntimeError(f'Unknown condition mode: {args.raw_condition_mode}')
    return bridge.direct_endpoint(endpoint, condition)

def _valid_records_uncached(records, args):
    import numpy as np
    valid, excluded = ([], [])
    for index, record in enumerate(records, 1):
        try:
            with np.load(record.archive_path, allow_pickle=False) as archive:
                corrupted = archive[args.input_key]
                clean = archive[args.target_key]
                if corrupted.shape != clean.shape:
                    raise ValueError('Shape mismatch')
                if not np.isfinite(corrupted).all() or not np.isfinite(clean).all():
                    raise ValueError('Non-finite image values')
            valid.append(record)
        except Exception as exc:
            excluded.append(dict(path=str(record.archive_path), error=repr(exc)))
        if index % 2000 == 0:
            print(f'[DATA CHECK] {index}/{len(records)}, excluded={len(excluded)}', flush=True)
    need(bool(valid), 'No valid test samples.')
    return (valid, excluded)

def valid_records(records, args):
    # PERL_DATA_CHECK_CACHE_V1
    import hashlib
    import inspect
    import json
    import os
    from pathlib import Path
    import tempfile

    records = list(records)
    paths = [os.path.abspath(os.fspath(r.archive_path)) for r in records]
    rule = hashlib.sha256(inspect.getsource(_valid_records_uncached).encode()).hexdigest()
    context = [1, rule, str(args.input_key), str(args.target_key),
               str(getattr(args, "severity", "")), int(getattr(args, "cv_fold", 0))]

    def signature():
        manifest = []
        for path in paths:
            st = os.stat(path)
            manifest.append([path, st.st_size, st.st_mtime_ns, st.st_ctime_ns])
        return hashlib.sha256(json.dumps([context, manifest], separators=(",", ":")).encode()).hexdigest()

    folder = Path(os.environ.get("PERL_DATA_CHECK_CACHE_DIR",
                                 str(Path(__file__).resolve().parent / "data_check_cache")))
    print(f"[DATA CACHE] Checking file signatures for {len(records)} files", flush=True)
    try:
        fingerprint = signature()
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"[DATA CACHE OFF] {exc}", flush=True)
        return _valid_records_uncached(records, args)

    cache = folder / f"valid_fold{getattr(args, 'cv_fold', 0)}_{fingerprint}.json"
    refresh = os.environ.get("PERL_DATA_CHECK_REFRESH", "0") == "1"

    def check(condition):
        if not condition:
            raise ValueError("Invalid data-check cache payload")

    if not refresh:
        try:
            payload = json.loads(cache.read_text())
            indices, excluded = payload["valid_indices"], payload["excluded"]
            check(payload["fingerprint"] == fingerprint and payload["record_count"] == len(records))
            check(isinstance(indices, list) and indices and all(type(i) is int for i in indices))
            check(indices == sorted(set(indices)) and 0 <= indices[0] <= indices[-1] < len(records))
            check(isinstance(excluded, list) and len(indices) + len(excluded) == len(records))
            retained = set(indices)
            check([os.path.abspath(e["path"]) for e in excluded] == [v for i, v in enumerate(paths) if i not in retained])
            check(all(isinstance(e["error"], str) for e in excluded))
            print(f"[DATA CACHE HIT] valid={len(indices)}, excluded={len(excluded)}; {cache}", flush=True)
            return [records[i] for i in indices], excluded
        except (OSError, ValueError, KeyError, TypeError, AssertionError):
            pass

    print(f"[DATA CACHE MISS] Checking {len(records)} files; results will be cached", flush=True)
    valid, excluded = _valid_records_uncached(records, args)
    try:
        after = signature()
    except OSError as exc:
        print(f"[DATA CACHE NOT SAVED] {exc}", flush=True)
        return valid, excluded

    if after != fingerprint:
        raise RuntimeError("Test files changed during DATA CHECK; rerun the evaluation")

    transient = ("OSError(", "PermissionError(", "FileNotFoundError(", "TimeoutError(",
                 "BlockingIOError(", "ConnectionError(", "ConnectionResetError(")
    if any(e["error"].startswith(transient) for e in excluded):
        print("[DATA CACHE NOT SAVED] File I/O errors; the next evaluation will recheck", flush=True)
        return valid, excluded

    valid_ids = {id(r) for r in valid}
    indices = [i for i, r in enumerate(records) if id(r) in valid_ids]
    if len(indices) != len(valid):
        raise RuntimeError("Unexpected validation record identities")

    payload = dict(fingerprint=fingerprint, record_count=len(records),
                   valid_indices=indices, excluded=excluded)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=folder, prefix=".valid_", suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            json.dump(payload, f, separators=(",", ":"), allow_nan=False)
        os.replace(temporary, cache)
        print(f"[DATA CACHE SAVED] {cache}", flush=True)
    except OSError as exc:
        print(f"[DATA CACHE NOT SAVED] {exc}", flush=True)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return valid, excluded

def resolve_run_dir(opt, root):
    if opt.run_dir is not None:
        return resolve_path(opt.run_dir, root)
    need(opt.fold is not None, 'Specify --run-dir or --fold.')
    patterns = ('*source_only*/config.json', '*source_only*/*/config.json', '*source_only*/*/*/config.json', 'runs/*source_only*/config.json', 'runs/*source_only*/*/config.json')
    candidates = set()
    for pattern in patterns:
        for config in root.glob(pattern):
            checkpoint = config.parent / 'checkpoints' / opt.checkpoint_name
            if not checkpoint.is_file():
                continue
            try:
                saved = json.loads(config.read_text(encoding='utf-8'))
                if int(saved.get('cv_fold', -1)) == opt.fold:
                    candidates.add(config.parent.resolve())
            except (OSError, ValueError, TypeError):
                continue
    need(bool(candidates), f'No source-only checkpoint for fold {opt.fold}. Specify --run-dir.')
    need(len(candidates) == 1, 'Multiple matching runs. Specify one with --run-dir:\n' + '\n'.join((str(path) for path in sorted(candidates))))
    return candidates.pop()

def run(opt):
    root = opt.root.resolve()
    run_dir = resolve_run_dir(opt, root)
    print(f'[Run directory] {run_dir}', flush=True)
    import torch
    checkpoint_path = run_dir / 'checkpoints' / opt.checkpoint_name
    need(checkpoint_path.is_file(), f'Missing checkpoint: {checkpoint_path}')
    need(opt.batch_size > 0 and opt.workers >= 0 and (opt.samples >= 0), 'Invalid batch-size, workers, or samples.')
    device = torch.device(opt.device)
    if device.type == 'cuda':
        need(torch.cuda.is_available(), 'CUDA GPU unavailable.')
    if opt.source is not None:
        source = resolve_path(opt.source, root)
    elif (run_dir / 'original_training_source.py').is_file():
        source = run_dir / 'original_training_source.py'
    else:
        source = resolve_path(DEFAULT_SOURCE, root)
    native = load_source(source, root)
    for name in ('build_parser', 'build_cv_records', 'PrecomputedBridgeDataset', 'BrownianBridgeDiffusion', 'make_loader', 'centered_pe_lowfrequency_projection_torch', 'to_zero_one', 'batch_psnr', 'batch_ssim', 'subject_balanced_subset_records'):
        need(hasattr(native, name), f'Missing training API: {name}')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = opt.output.resolve() if opt.output is not None else run_dir / 'interim_tests' / f'{Path(opt.checkpoint_name).stem}_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(status='starting', checkpoint_path=str(checkpoint_path), evaluation_source=str(source), evaluation_source_sha256=file_sha(source), device=str(device), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), checkpoint_selection=opt.checkpoint_name, test_scores_for_monitoring_only=True, training_files_modified=False, output=str(output))
    write_json(output / 'evaluation_metadata.json', metadata)
    started = time.time()
    try:
        staged = output / '_checkpoint_copy.pt'
        metadata['checkpoint_file_stat'] = freeze_checkpoint(checkpoint_path, staged)
        metadata['checkpoint_sha256'] = file_sha(staged)
        checkpoint = torch.load(staged, map_location='cpu', weights_only=False, mmap=True)
        saved = checkpoint.get('args')
        if saved is not None and (not isinstance(saved, dict)):
            saved = vars(saved)
        need(isinstance(saved, dict), 'Checkpoint has no training arguments.')
        data_root = resolve_path(opt.data_root if opt.data_root is not None else saved.get('data_root', saved.get('dataroot', '')), root)
        args = native.build_parser().parse_args(['--data_root', str(data_root), '--output_dir', str(output)])
        for key, value in saved.items():
            if hasattr(args, key):
                setattr(args, key, value)
        fold = int(saved.get('cv_fold', 0))
        need(fold in range(1, 6), 'Invalid checkpoint fold.')
        need(opt.fold is None or opt.fold == fold, f'Requested fold={opt.fold}, checkpoint fold={fold}.')
        args.data_root = data_root
        args.output_dir = output
        args.random_flip = False
        args.eval_samples = opt.samples
        args.max_test_batches = 0
        args.sampling_mode = 'direct'
        args.val_batch_size = opt.batch_size
        args.num_workers = opt.workers
        native.set_global_seed(int(args.seed))
        state_name, weights = choose_state(checkpoint, opt.state)
        epoch = int(checkpoint.get('epoch', -1))
        network, conditional = build_network(native, args)
        bridge = native.BrownianBridgeDiffusion(model=network, timesteps=args.timesteps, bridge_noise_scale=args.bridge_noise_scale, objective=args.objective)
        bridge.load_state_dict(weights, strict=True)
        torch.save(dict(epoch=epoch, args=saved, **{state_name: weights}), output / 'evaluated_model.pt')
        bridge.to(device).eval()
        del weights, checkpoint
        staged.unlink()
        records = native.build_cv_records(data_root, args.severity, fold)['test']
        original_count = len(records)
        if conditional:
            records, excluded = valid_records(records, args)
        else:
            excluded = []
        write_json(output / 'test_exclusions.json', excluded)
        full_count = len(records)
        if opt.samples > 0:
            records = native.subject_balanced_subset_records(records, opt.samples)
        need(bool(records), 'Empty test split.')
        keys = [native.canonical_sample_key(Path(r.archive_path)) for r in records]
        need(len(keys) == len(set(keys)), 'Duplicate test sample IDs.')
        dataset_args = dict(image_size=args.image_size, input_key=args.input_key, target_key=args.target_key, normalization=args.normalization, random_flip=False, pe_lowfreq_axis=args.pe_lowfreq_axis, pe_keep_ratio=args.pe_keep_ratio)
        if conditional:
            dataset_args['brain_mask_key'] = args.brain_mask_key
        dataset = native.PrecomputedBridgeDataset(records, **dataset_args)
        loader = native.make_loader(dataset, opt.batch_size, shuffle=False, num_workers=opt.workers, pin_memory=device.type == 'cuda')
        metadata.update(status='evaluating', checkpoint_epoch=epoch, checkpoint_state=state_name, cv_fold=fold, severity=args.severity, seed=args.seed, pe_keep_ratio=args.pe_keep_ratio, expected_samples=len(records), full_test_samples=full_count, original_test_records=original_count, excluded_test_records=len(excluded), full_test=len(records) == full_count, test_sample_keys_sha256=hashlib.sha256('\n'.join(keys).encode()).hexdigest(), precision='original FP32 evaluation; no autocast', metrics='original trainer batch_psnr and batch_ssim; full image', network_class=type(network).__name__, raw_condition_mode=getattr(args, 'raw_condition_mode', None), network_input_channels=network.input_conv.in_channels, saved_args=saved)
        write_json(output / 'evaluation_metadata.json', metadata)
        print(f'[Checkpoint] epoch={epoch}, state={state_name}, fold={fold}, severity={args.severity}, r={args.pe_keep_ratio}, samples={len(records)}/{full_count}', flush=True)
        print(f'[MODEL] {type(network).__name__}, condition={getattr(args, 'raw_condition_mode', None)}', flush=True)
        print(f'[Output] {output}', flush=True)
        rows = []
        inference_started = time.time()
        with torch.inference_mode():
            for index, batch in enumerate(loader):
                corrupted = batch['input'].to(device, non_blocking=True)
                target = batch['target'].to(device, non_blocking=True)
                prediction = predict_direct(native, bridge, corrupted, args, conditional)
                restored = native.to_zero_one(prediction)
                input_psnr = native.batch_psnr(corrupted, target).cpu().tolist()
                input_ssim = native.batch_ssim(corrupted, target).cpu().tolist()
                psnr = native.batch_psnr(restored, target).cpu().tolist()
                ssim = native.batch_ssim(restored, target).cpu().tolist()
                batch_keys = list(batch['sample_key'])
                need(len(batch_keys) == len(psnr) == len(ssim), 'Batch and metric counts differ.')
                for key, p, s, ip, iss in zip(batch_keys, psnr, ssim, input_psnr, input_ssim):
                    need(math.isfinite(p) and math.isfinite(s), 'Non-finite test score.')
                    rows.append(dict(sample_key=key, subject=subject_key(key), fold=fold, psnr=p, ssim=s, input_psnr=ip, input_ssim=iss))
                if (index + 1) % 100 == 0 or len(rows) == len(records):
                    elapsed = time.time() - inference_started
                    eta = elapsed * (len(records) - len(rows)) / len(rows)
                    print(f'[TEST] {len(rows)}/{len(records)}, elapsed={elapsed:.1f}s, ETA={eta / 60:.1f}min', flush=True)
        need([r['sample_key'] for r in rows] == keys, 'Test sample order or count mismatch.')
        with (output / 'per_sample_metrics.csv').open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        people = defaultdict(list)
        for row in rows:
            people[row['subject']].append(row)
        result = dict(checkpoint_epoch=epoch, checkpoint_state=state_name, cv_fold=fold, severity=args.severity, pe_keep_ratio=args.pe_keep_ratio, full_test=metadata['full_test'], excluded_test_records=len(excluded), number_of_samples=len(rows), number_of_subjects=len(people), output_full_psnr=math.fsum((r['psnr'] for r in rows)) / len(rows), output_full_ssim=math.fsum((r['ssim'] for r in rows)) / len(rows), elapsed_seconds=time.time() - started, input_full_psnr=math.fsum((r['input_psnr'] for r in rows)) / len(rows), input_full_ssim=math.fsum((r['input_ssim'] for r in rows)) / len(rows))
        write_json(output / 'test_metrics.json', result)
        metadata.update(status='complete', **result)
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        print(f'Results: {output}', flush=True)
    except BaseException as exc:
        metadata.update(status='failed', error=repr(exc), elapsed_seconds=time.time() - started)
        raise
    finally:
        write_json(output / 'evaluation_metadata.json', metadata)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--checkpoint-name', default='best_val_psnr.pt')
    parser.add_argument('--state', choices=('auto', 'ema_model', 'model'), default='auto')
    parser.add_argument('--fold', type=int, choices=range(1, 6))
    parser.add_argument('--source', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--samples', type=int, default=0)
    run(parser.parse_args())
if __name__ == '__main__':
    main()
