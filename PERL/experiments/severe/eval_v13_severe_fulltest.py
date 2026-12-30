#!/usr/bin/env python3
"""Full-test only V13 severe replay. Never calls training main()."""
import argparse, hashlib, importlib.util, inspect, json, sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import SimpleNamespace
import torch

p=argparse.ArgumentParser()
p.add_argument('--source', type=Path, required=True)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--data-root',type=Path,required=True)
p.add_argument('--fold',type=int,choices=range(1,6),required=True)
p.add_argument('--out-dir',type=Path,required=True)
p.add_argument('--batch-size',type=int,default=8)
p.add_argument('--workers',type=int,default=2)
c=p.parse_args()
src=c.source.resolve(); ckpath=c.checkpoint.resolve(); root=c.data_root.resolve(); out=c.out_dir.resolve()
for path in (src,ckpath):
    if not path.is_file(): raise FileNotFoundError(path)
if not root.is_dir(): raise FileNotFoundError(root)
if out.exists(): raise FileExistsError(f'Refusing to overwrite: {out}')
if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU unavailable; refusing CPU full test')
# Only load checkpoints created locally by the user (torch weights_only=False).
ck=torch.load(ckpath,map_location='cpu',weights_only=False)
if not isinstance(ck,dict) or 'model' not in ck: raise RuntimeError('Invalid checkpoint format')
saved=ck.get('args') or {}
if isinstance(saved,argparse.Namespace): saved=vars(saved)
if not isinstance(saved,dict): raise RuntimeError('Checkpoint args are not a dict')
configpath=ckpath.parent.parent/'config.json'
config=json.loads(configpath.read_text()) if configpath.is_file() else {}
meta={**config,**saved}
if str(meta.get('severity','')).lower()!='severe':
    raise RuntimeError(f"Checkpoint severity mismatch: {meta.get('severity')!r}")
if int(meta.get('cv_fold',-1))!=c.fold:
    raise RuntimeError(f"Checkpoint fold mismatch: {meta.get('cv_fold')!r} != {c.fold}")
oldroot=meta.get('data_root', meta.get('dataroot'))
if not oldroot or Path(str(oldroot)).expanduser().resolve()!=root:
    raise RuntimeError(f'Checkpoint data_root mismatch: {oldroot} != {root}')
# Import the original training definitions, WITHOUT running main/train.
spec=importlib.util.spec_from_file_location('exact_v13_severe_src',src)
if spec is None or spec.loader is None: raise RuntimeError('Cannot import source')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
required=['build_parser','discover_fold_records','PrecomputedBridgeDataset','make_loader',
          'RawConditionUNet','BrownianBridgeDiffusion','parse_int_list','evaluate']
missing=[n for n in required if not hasattr(m,n)]
if missing: raise RuntimeError(f'Original source API differs (NOT evaluating): {missing}')
defaults=m.build_parser().parse_args(['--data_root',str(root),'--output_dir',str(out)])
a={**vars(defaults),**meta}
a.update(data_root=root,output_dir=out,severity='severe',cv_fold=c.fold,
         eval_samples=0,max_test_batches=0,max_val_batches=0,
         val_batch_size=c.batch_size,num_workers=c.workers,random_flip=False)
args=SimpleNamespace(**a)
if hasattr(m,'set_global_seed'):m.set_global_seed(int(args.seed))
records=m.discover_fold_records(root,c.fold,'severe')
# _V13_BAD_NPZ_FILTER
import numpy as _np_check
from pathlib import Path as _PathCheck

_original_count = len(records)
_valid_records = []
_excluded_records = []

for _idx, _rec in enumerate(records, 1):
    try:
        with _np_check.load(_rec.archive_path, allow_pickle=False) as _npz:
            _corrupted = _npz["corrupted"]
            _clean = _npz["clean"]

            if _corrupted.shape != _clean.shape:
                raise ValueError("Shape mismatch")

            if not _np_check.isfinite(_corrupted).all():
                raise ValueError("Non-finite corrupted")

            if not _np_check.isfinite(_clean).all():
                raise ValueError("Non-finite clean")

        _valid_records.append(_rec)

    except Exception as _exc:
        _excluded_records.append(
            f"{_rec.archive_path} | {type(_exc).__name__}: {_exc}"
        )
        print(f"[SKIP CORRUPTED] {_rec.archive_path}", flush=True)

    if _idx % 1000 == 0:
        print(
            f"[DATA CHECK] {_idx}/{_original_count} "
            f"bad={len(_excluded_records)}",
            flush=True
        )

records = _valid_records

if not records:
    raise RuntimeError("No valid test samples remain")

_fold_tag = _PathCheck(records[0].archive_path).parent.name
_report_path = (
    _PathCheck(__file__).resolve().parent
    / f"v13_severe_excluded_fold{_fold_tag}.txt"
)
_report_path.write_text(
    "\n".join(_excluded_records)
    + ("\n" if _excluded_records else "")
)

print(
    f"[FILTER RESULT] Total={_original_count} "
    f"Valid={len(records)} "
    f"Excluded={len(_excluded_records)}",
    flush=True
)
if not records:raise RuntimeError('Empty test fold')
paths=[str(Path(rec.archive_path).resolve()) for rec in records]
if len(set(paths))!=len(paths):raise RuntimeError('Duplicate test records')
expected=root/'severe'/str(c.fold)
if expected.is_dir():
    actual=sum(1 for _ in expected.rglob('*.npz'))
    if len(records) + len(_excluded_records) != actual:raise RuntimeError(f'Wrong fold contents {len(records)} != {actual}')
print(f'[FULL TEST] fold={c.fold}, N={len(records)}, eval_samples=0, max_test_batches=0',flush=True)
print(f'[CHECKPOINT] {ckpath} epoch={ck.get("epoch")}',flush=True)
print(f'[SOURCE] {src}',flush=True)
ds_args=dict(records=records,image_size=int(args.image_size),input_key=str(args.input_key),
             target_key=str(args.target_key),normalization=str(args.normalization),
             random_flip=False,pe_lowfreq_axis=str(args.pe_lowfreq_axis),
             pe_keep_ratio=float(args.pe_keep_ratio),
             brain_mask_key=getattr(args,'brain_mask_key','brain_mask'))
sig=inspect.signature(m.PrecomputedBridgeDataset)
dataset=m.PrecomputedBridgeDataset(**{k:v for k,v in ds_args.items() if k in sig.parameters})
if len(dataset)!=len(records): raise RuntimeError('Dataset length mismatch')
device=torch.device('cuda:0')
loader=m.make_loader(dataset,c.batch_size,shuffle=False,num_workers=c.workers,pin_memory=True)
ints=lambda v:m.parse_int_list(v) if isinstance(v,str) else v
net=m.RawConditionUNet(base_channels=int(args.base_channels),
        channel_mults=ints(args.channel_mults),num_res_blocks=int(args.num_res_blocks),
        attention_downsample_factors=ints(args.attention_downsample_factors),dropout=float(args.dropout))
bridge=m.BrownianBridgeDiffusion(model=net,timesteps=int(args.timesteps),
        bridge_noise_scale=float(args.bridge_noise_scale),objective=str(args.objective))
weights=ck.get('ema_model'); chosen='ema_model' if weights is not None else 'model'
if weights is None: weights=ck['model']
bridge.load_state_dict(weights,strict=True)
bridge=bridge.to(device).eval()
out.mkdir(parents=True,exist_ok=False); (out/'samples').mkdir()
with torch.inference_mode():
    stats=m.evaluate(bridge,loader,device,args,split_name='test',
                     sample_dir=out/'samples',epoch=int(ck.get('epoch',0)))
metrics=asdict(stats) if is_dataclass(stats) else stats
if not isinstance(metrics,dict):raise RuntimeError('Unexpected evaluation stats')
if int(metrics.get('number_of_samples',-1))!=len(records):
    raise RuntimeError(f'INCOMPLETE TEST! samples={metrics.get("number_of_samples")}, expected={len(records)}')
(out/'test_metrics.json').write_text(json.dumps(
    json.loads(json.dumps(metrics), parse_constant=lambda x: None),
    indent=2,
    ensure_ascii=False,
    allow_nan=False
))
provenance=dict(fold=c.fold,checkpoint=str(ckpath),checkpoint_state=chosen,epoch=ck.get('epoch'),
  source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
  sample_count=len(records),data_root=str(root),eval_samples=0,max_test_batches=0)
(out/'provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False))
print('[DONE]',out/'test_metrics.json',flush=True)
for k in ('number_of_samples','output_full_psnr','output_full_ssim','output_foreground_psnr','output_foreground_ssim'):
    print(f'{k}: {metrics.get(k)}',flush=True)
