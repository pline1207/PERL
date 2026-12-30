"""PERL functions extracted from run_heavy_model_outputs.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import train as v11


class ModelCache:
    def __init__(self, device, run_dir):
        self.device = device
        self.run_dir = run_dir
        self.ours = {}

    def get_ours(self, fold: int):
        if fold not in self.ours:
            exp_dir = self.run_dir
            ckpt_path = exp_dir / 'checkpoints' / 'best_val_psnr.pt'
            cfg_path = exp_dir / 'config.json'
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            saved_args = dict(ckpt.get('args', {}))
            if not saved_args and cfg_path.exists():
                saved_args = json.loads(cfg_path.read_text())
            def cfg(name, default):
                return saved_args.get(name, default)
            channel_mults = v11.parse_int_list(str(cfg('channel_mults', '1,2,4,8')))
            attention_factors = v11.parse_int_list(str(cfg('attention_downsample_factors', '8')))
            network = v11.NoConditionUNet(
                base_channels=int(cfg('base_channels', 64)),
                channel_mults=channel_mults,
                num_res_blocks=int(cfg('num_res_blocks', 2)),
                attention_downsample_factors=attention_factors,
                dropout=float(cfg('dropout', 0.0)),
            )
            bridge = v11.BrownianBridgeDiffusion(
                model=network,
                timesteps=int(cfg('timesteps', 1000)),
                bridge_noise_scale=float(cfg('bridge_noise_scale', 0.06)),
                objective=str(cfg('objective', 'x0')),
            ).to(self.device)
            state = ckpt['ema_model'] if ckpt.get('ema_model') is not None else ckpt['model']
            bridge.load_state_dict(state, strict=True)
            bridge.eval()
            args = SimpleNamespace(
                image_size=int(cfg('image_size', 256)),
                normalization=str(cfg('normalization', 'auto')),
                pe_lowfreq_axis=str(cfg('pe_lowfreq_axis', 'row')),
                pe_keep_ratio=float(cfg('pe_keep_ratio', 0.80)),
                sampling_mode=str(cfg('sampling_mode', 'direct')),
                sample_steps=int(cfg('sample_steps', 20)),
            )
            self.ours[fold] = (args, bridge)
        return self.ours[fold]


@torch.no_grad()
def infer_ours(cache: ModelCache, fold: int, npz_path: Path) -> np.ndarray:
    args, bridge = cache.get_ours(fold)
    with np.load(npz_path, allow_pickle=False) as archive:
        corrupted = v11.select_npz_array(archive, 'corrupted', npz_path)
        clean = v11.select_npz_array(archive, 'clean', npz_path)
    corrupted = v11.squeeze_to_2d(corrupted, f'corrupted:{npz_path.name}')
    clean = v11.squeeze_to_2d(clean, f'clean:{npz_path.name}')
    corrupted = v11.normalize_image(corrupted, args.normalization, f'corrupted:{npz_path.name}')
    clean = v11.normalize_image(clean, args.normalization, f'clean:{npz_path.name}')
    stacked = torch.from_numpy(np.stack([corrupted, clean], axis=0)).float().unsqueeze(0)
    stacked = F.interpolate(stacked, size=(args.image_size, args.image_size), mode='bilinear', align_corners=False).squeeze(0)
    input_01 = stacked[0:1].clamp(0.0, 1.0).unsqueeze(0).to(cache.device)
    lowfreq_01 = v11.centered_pe_lowfrequency_projection_torch(input_01, args.pe_lowfreq_axis, args.pe_keep_ratio)
    y = lowfreq_01 * 2.0 - 1.0
    if args.sampling_mode == 'direct':
        output = bridge.direct_endpoint(y)
    else:
        output = bridge.sample(y, sample_steps=args.sample_steps)
    out01 = v11.to_zero_one(output)
    return out01[0, 0].detach().cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    opt = parser.parse_args()
    if opt.output.suffix != ".npy":
        parser.error("Use a .npy output path")
    if opt.output.exists():
        parser.error("Choose a new output path")
    cache = ModelCache(torch.device(opt.device), opt.run_dir)
    # The run directory selects one checkpoint, so the cache needs only one slot.
    pred = infer_ours(cache, 0, opt.input)
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    with opt.output.open("xb") as handle:
        np.save(handle, pred)
    print(opt.output, pred.shape, pred.dtype)
