"""metal_aoi_defect dataset + augmentation (datasets/aoi_v1/{train,val}).

Train: native-resolution 672 px crops (scale jitter 0.8-1.25 on 60 % of crops; thin scratches stay >= ~1.2 px);
       75 % of crops on images that have defects are centred on a uniformly chosen defect INSTANCE (tiny pits
       get the same chance as large stains), the rest on the part / anywhere; flips + rot90 only (no arbitrary
       rotation: re-sampling would smear 1-px truth); photometric jitter, light blur, sensor noise, JPEG.
Val:   full 1024 x 1024 frames, no resize (the network pads to 1036 internally).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_records(split_dir: Path) -> list[dict]:
    recs: dict[int, dict] = {}
    for line in (split_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if all((split_dir / sub / r[k]).exists() for sub, k in (("images", "rgb_file"), ("masks", "mask_file"), ("inst", "inst_file"))):
            recs[int(r["index"])] = r
    return [recs[k] for k in sorted(recs)]


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class AOIDataset(Dataset):
    def __init__(self, split_dir: Path, train: bool, crop: int = 672, focus_p: float = 0.75):
        self.dir = Path(split_dir)
        self.train = train
        self.crop = crop
        self.focus_p = focus_p
        self.recs = load_records(self.dir)

    def __len__(self) -> int:
        return len(self.recs)

    def _read(self, r: dict):
        img = cv2.cvtColor(cv2.imread(str(self.dir / "images" / r["rgb_file"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.dir / "masks" / r["mask_file"]), cv2.IMREAD_UNCHANGED)
        inst = cv2.imread(str(self.dir / "inst" / r["inst_file"]), cv2.IMREAD_UNCHANGED)
        return img, mask, inst

    def _crop(self, rng, img, mask, inst):
        H, W = mask.shape
        s = float(rng.uniform(0.8, 1.25)) if rng.random() < 0.6 else 1.0
        win = int(min(round(self.crop / s), H, W))
        ids = [int(k) for k in np.unique(inst) if k > 0]
        if ids and rng.random() < self.focus_p:
            ys, xs = np.nonzero(inst == ids[int(rng.integers(0, len(ids)))])
            j = int(rng.integers(0, len(xs)))
            cx, cy = xs[j] + rng.uniform(-0.35, 0.35) * win, ys[j] + rng.uniform(-0.35, 0.35) * win
        elif rng.random() < 0.7 and (mask >= 1).any():
            ys, xs = np.nonzero(mask >= 1)
            j = int(rng.integers(0, len(xs)))
            cx, cy = float(xs[j]), float(ys[j])
        else:
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        x0 = int(np.clip(round(cx - win / 2), 0, W - win))
        y0 = int(np.clip(round(cy - win / 2), 0, H - win))
        img, mask = img[y0:y0 + win, x0:x0 + win], mask[y0:y0 + win, x0:x0 + win]
        if win != self.crop:
            interp = cv2.INTER_AREA if win > self.crop else cv2.INTER_CUBIC
            img = cv2.resize(img, (self.crop, self.crop), interpolation=interp)
            mask = cv2.resize(mask, (self.crop, self.crop), interpolation=cv2.INTER_NEAREST)
        return img, mask

    @staticmethod
    def _photometric(rng, img: np.ndarray) -> np.ndarray:
        x = img.astype(np.float32)
        if rng.random() < 0.8:
            x = x * rng.uniform(0.75, 1.25) + rng.uniform(-18, 18)
        if rng.random() < 0.5:
            x = x * rng.uniform(0.92, 1.08, 3)[None, None, :]
        if rng.random() < 0.4:
            x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** rng.uniform(0.8, 1.25)
        if rng.random() < 0.15:
            x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.3, 0.9)))
        if rng.random() < 0.35:
            x = x + rng.normal(0, rng.uniform(1.0, 6.0), x.shape)
        x = np.clip(x, 0, 255).astype(np.uint8)
        if rng.random() < 0.3:
            ok, buf = cv2.imencode(".jpg", x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])
            x = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
        return np.ascontiguousarray(x)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        img, mask, inst = self._read(r)
        if not self.train:
            return to_tensor(img), torch.from_numpy(mask.astype(np.int64)), torch.from_numpy(inst.astype(np.uint8)), idx
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
        img, mask = self._crop(rng, img, mask, inst)
        if rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if rng.random() < 0.5:
            img, mask = img[::-1], mask[::-1]
        k = int(rng.integers(0, 4))
        if k:
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        img = self._photometric(rng, np.ascontiguousarray(img))
        return to_tensor(img), torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64)), torch.zeros(1, dtype=torch.uint8), idx
