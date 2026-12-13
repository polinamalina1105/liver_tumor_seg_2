"""Soft-voting ансамбли U-Net++ (timm-энкодеры) для server.py.

Архитектура скопирована из core/models.py без изменений, чтобы ключи
state_dict совпадали с best_model.pth. Предобработка повторяет core/data.py:
окно HU [-100, 200] -> [0, 1], 3 соседних среза (z-1, z, z+1),
нормализация ImageNet, вход 512x512. Ансамбль: среднее softmax всех моделей,
порог = среднее Val-порогов участников, правило
p2 >= t -> опухоль; иначе p1 > p0 -> печень; иначе фон.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch import nn
import timm

ENCODERS = {
    "resnet50": "resnet50.a1_in1k",
    "densenet201": "densenet201.tv_in1k",
    "efficientnet_b4": "efficientnet_b4.ra2_in1k",
    "convnextv2_nano": "convnextv2_nano.fcmae_ft_in22k_in1k",
}
FILE_PREFIX = {
    "resnet50": "resnet50",
    "densenet201": "densenet201",
    "efficientnet_b4": "efficientnetb4",
    "convnextv2_nano": "convnextv2nano",
}
DECODER_CHANNELS = (16, 24, 48, 80, 128, 192)
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)
HU_WINDOW = (-100.0, 200.0)
IMAGE_SIZE = 512

# Val-пороги из ensemble/<encoder>/fold_<k>/best_threshold.json.
# Используются, только если рядом с весами нет thresholds.json.
DEFAULT_THRESHOLDS = {
    "resnet50_fold1": 0.80, "resnet50_fold2": 0.10, "resnet50_fold3": 0.35,
    "densenet201_fold1": 0.20, "densenet201_fold2": 0.35, "densenet201_fold3": 0.10,
    "efficientnetb4_fold1": 0.10, "efficientnetb4_fold2": 0.35, "efficientnetb4_fold3": 0.10,
    "convnextv2nano_fold1": 0.10, "convnextv2nano_fold2": 0.40, "convnextv2nano_fold3": 0.10,
}

ENSEMBLES = {
    "ensemble4": dict(
        name="Ансамбль 4 модели (fold 1)",
        members=[("densenet201", 1), ("convnextv2_nano", 1),
                 ("efficientnet_b4", 1), ("resnet50", 1)],
    ),
    "ensemble12": dict(
        name="Ансамбль 12 моделей",
        members=[(e, f) for f in (1, 2, 3)
                 for e in ("densenet201", "convnextv2_nano", "efficientnet_b4", "resnet50")],
    ),
}


class ConvBlock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        n_groups = 8 if output_channels >= 8 else 1
        self.block = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(n_groups, output_channels), nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(n_groups, output_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LiverUNet(nn.Module):
    def __init__(self, encoder_name, architecture="unetpp", pretrained=False):
        super().__init__()
        if architecture not in ("unet", "unetpp"):
            raise ValueError("architecture должна быть unet или unetpp")
        self.encoder_name = encoder_name
        self.architecture = architecture
        self.timm_name = ENCODERS[encoder_name]
        self.encoder = timm.create_model(self.timm_name, pretrained=pretrained,
                                         features_only=True, in_chans=3)
        original_channels = self.encoder.feature_info.channels()
        reductions = self.encoder.feature_info.reduction()
        idx = []
        for scale in (4, 8, 16, 32):
            matches = [i for i, r in enumerate(reductions) if r == scale]
            if not matches:
                raise RuntimeError(f"{self.timm_name}: нет признаков масштаба /{scale}: {reductions}")
            idx.append(matches[-1])
        self.feature_indices = idx
        self.feature_channels = [original_channels[i] for i in idx]
        self.input_full = ConvBlock(3, DECODER_CHANNELS[0])
        self.input_half = nn.Sequential(nn.AvgPool2d(2), ConvBlock(3, DECODER_CHANNELS[1]))
        self.encoder_project = nn.ModuleList([
            nn.Conv2d(inp, out, kernel_size=1)
            for inp, out in zip(self.feature_channels, DECODER_CHANNELS[2:])
        ])
        if architecture == "unetpp":
            self.nested = nn.ModuleDict()
            for depth in range(1, 6):
                for level in range(6 - depth):
                    channels = depth * DECODER_CHANNELS[level] + DECODER_CHANNELS[level + 1]
                    self.nested[f"x{level}_{depth}"] = ConvBlock(channels, DECODER_CHANNELS[level])
        else:
            self.decoder = nn.ModuleDict()
            for level in range(4, -1, -1):
                self.decoder[f"x{level}"] = ConvBlock(
                    DECODER_CHANNELS[level] + DECODER_CHANNELS[level + 1], DECODER_CHANNELS[level])
        self.output = nn.Conv2d(DECODER_CHANNELS[0], 3, kernel_size=1)

    def forward(self, x):
        feats = self.encoder(x)
        layers = [self.input_full(x), self.input_half(x)]
        for index, project in zip(self.feature_indices, self.encoder_project):
            layers.append(project(feats[index]))
        if self.architecture == "unet":
            z = layers[5]
            for level in range(4, -1, -1):
                z = F.interpolate(z, size=layers[level].shape[-2:], mode="bilinear", align_corners=False)
                z = self.decoder[f"x{level}"](torch.cat((layers[level], z), dim=1))
            return self.output(z)
        nodes = {(i, 0): feature for i, feature in enumerate(layers)}
        for depth in range(1, 6):
            for level in range(6 - depth):
                skips = [nodes[level, d] for d in range(depth)]
                up = F.interpolate(nodes[level + 1, depth - 1], size=skips[0].shape[-2:],
                                   mode="bilinear", align_corners=False)
                nodes[level, depth] = self.nested[f"x{level}_{depth}"](torch.cat([*skips, up], 1))
        return self.output(nodes[0, 5])


def weight_name(encoder, fold):
    return f"{FILE_PREFIX[encoder]}_fold{fold}"


def read_thresholds(weights_dir):
    path = Path(weights_dir) / "thresholds.json"
    values = dict(DEFAULT_THRESHOLDS)
    if path.is_file():
        values.update({k: float(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()})
    return values


def load_state_dict(path):
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Исходные best_model.pth содержат numpy-метаданные: weights_only=True их не читает.
        # Допустимо только для собственных доверенных файлов.
        data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict) and "model" in data and isinstance(data["model"], dict):
        architecture = data.get("architecture", "unetpp")
        data = data["model"]
    else:
        architecture = "unetpp"
    return data, architecture


class ModelCache:
    """Одна копия каждой модели на все ансамбли (fold 1 входит в оба)."""

    def __init__(self, weights_dir, device):
        self.dir = Path(weights_dir)
        self.device = device
        self.models = {}
        self.hashes = {}

    def get(self, encoder, fold):
        key = weight_name(encoder, fold)
        if key not in self.models:
            path = self.dir / f"{key}.pth"
            if not path.is_file():
                raise FileNotFoundError(f"Нет файла весов {path}")
            state, architecture = load_state_dict(path)
            net = LiverUNet(encoder, architecture, pretrained=False)
            net.load_state_dict(state, strict=True)
            net.to(self.device).eval()
            self.models[key] = net
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    h.update(chunk)
            self.hashes[key] = h.hexdigest()
        return self.models[key]


class EnsembleBackend:
    def __init__(self, ensemble_id, cache, batch_size=4):
        spec = ENSEMBLES[ensemble_id]
        self.id = ensemble_id
        self.name = spec["name"]
        self.device = cache.device
        self.batch_size = max(1, int(batch_size))
        thresholds = read_thresholds(cache.dir)
        keys = [weight_name(e, f) for e, f in spec["members"]]
        self.nets = [cache.get(e, f) for e, f in spec["members"]]
        self.threshold = float(np.mean([thresholds[k] for k in keys]))
        digest = hashlib.sha256("".join(cache.hashes[k] for k in keys).encode()).hexdigest()[:16]
        self.version = f"{ensemble_id}:t={self.threshold:.4f}:{digest}"
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.mean = torch.tensor(NORMALIZE_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(NORMALIZE_STD, device=self.device).view(1, 3, 1, 1)

    def _probabilities(self, x):
        total = None
        for net in self.nets:
            if self.use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(x)
            else:
                logits = net(x)
            p = torch.softmax(logits.float(), dim=1)
            total = p if total is None else total + p
        return total / len(self.nets)

    @torch.inference_mode()
    def predict(self, image, progress, only=None):
        low, high = HU_WINDOW
        volume = sitk.GetArrayFromImage(image).astype(np.float32)
        volume = (np.clip(volume, low, high) - low) / (high - low)
        depth, h, w = volume.shape
        mask = np.zeros(volume.shape, np.uint8)
        indices = [only] if only is not None else list(range(depth))
        resize = (h, w) != (IMAGE_SIZE, IMAGE_SIZE)
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start:start + self.batch_size]
            stack = np.stack([volume[[max(0, z - 1), z, min(depth - 1, z + 1)]] for z in batch])
            x = torch.from_numpy(stack).to(self.device)
            if resize:
                x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                                  align_corners=False, antialias=True)
            x = (x - self.mean) / self.std
            p = self._probabilities(x)
            if resize:
                p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
            tumor = p[:, 2] >= self.threshold
            liver = ~tumor & (p[:, 1] > p[:, 0])
            pred = torch.zeros(tumor.shape, dtype=torch.uint8, device=p.device)
            pred[liver] = 1
            pred[tumor] = 2
            mask[batch] = pred.cpu().numpy()
            progress(int(100 * min(start + len(batch), len(indices)) / len(indices)))
        return mask


def load_ensembles(weights_dir, device, batch_size=4, wanted=None):
    """Возвращает {id: backend} и {id: ошибка}; отсутствие части весов не роняет сервер."""
    cache = ModelCache(weights_dir, device)
    engines, errors = {}, {}
    for ensemble_id in wanted or ENSEMBLES:
        try:
            engines[ensemble_id] = EnsembleBackend(ensemble_id, cache, batch_size)
        except Exception as e:
            errors[ensemble_id] = str(e)
    return engines, errors
