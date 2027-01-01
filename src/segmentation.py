import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .terrain import BLOCKED, NUM_CLASSES, grid_labels

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize(images):
    x = torch.as_tensor(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN) / STD


class CropDataset(Dataset):
    def __init__(self, images, masks, size=512, scale=(0.55, 1.0), repeats=1):
        self.images, self.masks = images, masks
        self.size, self.scale, self.repeats = size, scale, repeats

    def __len__(self):
        return len(self.images) * self.repeats

    def __getitem__(self, i):
        rng = np.random.default_rng()
        img, mask = self.images[i % len(self.images)], self.masks[i % len(self.images)]
        h, w = mask.shape
        side = int(rng.uniform(*self.scale) * min(h, w))
        y0, x0 = rng.integers(0, h - side + 1), rng.integers(0, w - side + 1)
        img = Image.fromarray(img[y0:y0 + side, x0:x0 + side]).resize((self.size, self.size), Image.BILINEAR)
        mask = Image.fromarray(mask[y0:y0 + side, x0:x0 + side]).resize((self.size, self.size), Image.NEAREST)
        img, mask = np.asarray(img), np.asarray(mask)
        k = rng.integers(4)
        img, mask = np.rot90(img, k), np.rot90(mask, k)
        if rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        img = img.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
        img = np.clip(img, 0, 255).astype(np.uint8)
        x = normalize([np.ascontiguousarray(img)])[0]
        return x, torch.tensor(np.array(mask), dtype=torch.long)


@torch.no_grad()
def predict_masks(model, images, device="cuda", batch_size=16, tau=None):
    out = []
    for i in range(0, len(images), batch_size):
        x = normalize(images[i:i + batch_size]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(pixel_values=x).logits
        logits = F.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
        labels = logits.argmax(1)
        if tau is not None:
            blocked = torch.as_tensor(BLOCKED, device=logits.device)
            p = logits.softmax(1)
            risky = (p[:, blocked].sum(1) >= tau) & ~blocked[labels]
            labels = torch.where(risky, logits.masked_fill(~blocked.view(1, -1, 1, 1), -1e4).argmax(1), labels)
        out.append(labels.cpu().numpy().astype(np.uint8))
    return np.concatenate(out)


def predict_grids(model, images, device="cuda", tau=None, **grid_kw):
    return np.stack([grid_labels(m, **grid_kw) for m in predict_masks(model, images, device, tau=tau)])


def confusion(pred, gt, n=NUM_CLASSES):
    return np.bincount(gt.ravel().astype(np.int64) * n + pred.ravel(), minlength=n * n).reshape(n, n)


def iou_per_class(conf):
    inter = np.diag(conf)
    union = conf.sum(0) + conf.sum(1) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)
