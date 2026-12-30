"""Local LingBot-Depth v0.5 adapter. No automatic network access or fallback."""

import hashlib
import sys
from pathlib import Path

import numpy as np

REPO = "robbyant/lingbot-depth-pretrain-vitl-14-v0.5"
REVISION = "79204ed6b837f4fdd192cf563e59481fecfa0295"
SHA256 = "b60cf27ddbd0e51e9b59b03475c0d39d02d2e48ecf8dbb5866f04d46802b3c23"
FILENAME = "lingbot-v0.5.pt"


def verify_weights(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("LingBot-Depth checkpoint SHA-256 mismatch")


def complete(frame, predict):
    """Retain valid raw returns, including all measured discontinuities."""
    raw = frame.setdefault("measured_depth_m", frame["depth_m"].copy())
    missing = ~np.isfinite(raw) | (raw <= 0)
    if missing.all():
        raise ValueError("no metric depth available")
    if missing.any() and "filled_mask" not in frame:
        clean = np.where(missing, 0.0, raw).astype(np.float32)
        predicted = np.asarray(predict(frame["rgb"], clean, frame["K"]))
        if predicted.shape != raw.shape:
            raise ValueError("invalid completion shape")
        valid = missing & np.isfinite(predicted) & (predicted > 0.05) & (predicted < 5.0)
        result = raw.copy()
        result[valid] = predicted[valid]
        frame.update(depth_m=result, filled_mask=valid)
    mask = frame.setdefault("filled_mask", np.zeros(raw.shape, bool))
    return {"missing": int(missing.sum()), "filled": int(mask.sum())}


class LingBotDepth:
    def __init__(self, root=Path(__file__).resolve().parents[2] / "assets/models", *, device="cuda", tokens=1200):
        source = Path(root).resolve() / "lingbot-depth"
        weights = source.parent / FILENAME
        if not (source / "mdm/model/v2.py").is_file() or not weights.is_file():
            raise RuntimeError(
                "missing LingBot-Depth assets in assets/models"
            )
        verify_weights(weights)
        sys.path.insert(0, str(source))
        from mdm.model.v2 import MDMModel

        self.model = MDMModel.from_pretrained(str(weights)).eval().to(device)
        self.device = device
        self.tokens = tokens

    def __call__(self, rgb, depth, K):
        import torch

        h, w = depth.shape
        if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
            raise ValueError("expected registered RGB uint8 and Z in metres")
        intrinsics = np.array(K, dtype=np.float32, copy=True)
        intrinsics[0] /= w
        intrinsics[1] /= h
        with torch.inference_mode():
            image = torch.as_tensor(np.ascontiguousarray(rgb), device=self.device)
            result = self.model.infer(
                image.permute(2, 0, 1).float()[None] / 255.0,
                depth_in=torch.as_tensor(depth, device=self.device, dtype=torch.float32)[None],
                intrinsics=torch.as_tensor(intrinsics, device=self.device)[None],
                num_tokens=self.tokens,
                use_fp16=str(self.device).startswith("cuda"),
            )
            return result["depth"][0].float().cpu().numpy()
