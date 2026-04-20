"""2D Brain Tumor Dataset with configurable augmentation for autoresearch.

Extracted from gen_ucsf_2d_training.py with parameterized augmentation.
"""
import os
import re
import glob
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

SEED = 42


def discover_samples(base_dir):
    """Discover all FLAIR/T1c/MASK triplets from 2D UCSF directory structure."""
    grades = ["G2", "G3", "G4"]
    samples = []

    for grade in grades:
        flair_dir = os.path.join(base_dir, grade, f'{grade} FLAIR')
        t1c_dir = os.path.join(base_dir, grade, f'{grade} T1c')
        mask_dir = os.path.join(base_dir, grade, f'{grade} MASK')

        if not os.path.isdir(flair_dir):
            continue

        flair_files = sorted(glob.glob(os.path.join(flair_dir, '*.png')))

        for flair_path in flair_files:
            fname = os.path.basename(flair_path)
            match = re.match(r'(UCSF-PDGM-\d+)_FLAIR_(\w+_slice\d+)\.png', fname)
            if not match:
                continue

            patient_id = match.group(1)
            slice_info = match.group(2)

            t1c_fname = f'{patient_id}_T1c_{slice_info}.png'
            mask_fname = f'{patient_id}_FLAIR_{slice_info}_mask.png'

            t1c_path = os.path.join(t1c_dir, t1c_fname)
            mask_path = os.path.join(mask_dir, mask_fname)

            if os.path.exists(t1c_path) and os.path.exists(mask_path):
                samples.append({
                    'grade': grade,
                    'patient_id': patient_id,
                    'slice_info': slice_info,
                    'flair': flair_path,
                    't1c': t1c_path,
                    'mask': mask_path,
                })

    return samples


class BrainTumor2DDataset(Dataset):
    """2D Brain Tumor Segmentation Dataset with configurable augmentation.

    Returns:
        image: [2, H, W] - channel 0 = FLAIR, channel 1 = T1c
        mask:  [1, H, W] - binary segmentation mask
    """

    def __init__(self, sample_list, img_size=256, augment=False, aug_config=None):
        self.samples = sample_list
        self.img_size = img_size
        self.augment = augment
        # Default augmentation probabilities
        self.aug = {
            "hflip_prob": 0.5,
            "vflip_prob": 0.3,
            "rot90_prob": 0.3,
            "intensity_prob": 0.2,
            "intensity_range": [0.9, 1.1],
            "noise_prob": 0.1,
            "noise_std": 0.02,
            "elastic_prob": 0.0,
            "elastic_alpha": 20.0,
            "elastic_sigma": 3.0,
            "cutout_prob": 0.0,
            "cutout_size": 32,
        }
        if aug_config:
            self.aug.update(aug_config)

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path):
        """Load PNG, convert to grayscale, resize, normalize to [0, 1]."""
        img = Image.open(path).convert('L')
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        return np.array(img, dtype=np.float32) / 255.0

    def _load_mask(self, path):
        """Load mask PNG, convert to grayscale, resize with nearest, binarize."""
        mask = Image.open(path).convert('L')
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        return (np.array(mask, dtype=np.float32) > 127).astype(np.float32)

    def _elastic_deform(self, flair, t1c, mask):
        """Apply elastic deformation to both images and mask."""
        from scipy.ndimage import gaussian_filter, map_coordinates
        alpha = self.aug["elastic_alpha"]
        sigma = self.aug["elastic_sigma"]
        shape = flair.shape
        dx = gaussian_filter(np.random.randn(*shape), sigma) * alpha
        dy = gaussian_filter(np.random.randn(*shape), sigma) * alpha
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        coords = [np.clip(y + dy, 0, shape[0] - 1), np.clip(x + dx, 0, shape[1] - 1)]
        flair = map_coordinates(flair, coords, order=1, mode='reflect').astype(np.float32)
        t1c = map_coordinates(t1c, coords, order=1, mode='reflect').astype(np.float32)
        mask = map_coordinates(mask, coords, order=0, mode='reflect').astype(np.float32)
        return flair, t1c, mask

    def _cutout(self, flair, t1c):
        """Apply random cutout to both images."""
        size = self.aug["cutout_size"]
        h, w = flair.shape
        y = random.randint(0, h - size)
        x = random.randint(0, w - size)
        flair[y:y+size, x:x+size] = 0.0
        t1c[y:y+size, x:x+size] = 0.0
        return flair, t1c

    def __getitem__(self, i):
        s = self.samples[i]
        flair = self._load_image(s['flair'])
        t1c = self._load_image(s['t1c'])
        mask = self._load_mask(s['mask'])

        if self.augment:
            # Random horizontal flip
            if random.random() < self.aug["hflip_prob"]:
                flair = np.fliplr(flair).copy()
                t1c = np.fliplr(t1c).copy()
                mask = np.fliplr(mask).copy()

            # Random vertical flip
            if random.random() < self.aug["vflip_prob"]:
                flair = np.flipud(flair).copy()
                t1c = np.flipud(t1c).copy()
                mask = np.flipud(mask).copy()

            # Random 90-degree rotation
            if random.random() < self.aug["rot90_prob"]:
                k_rot = random.choice([1, 2, 3])
                flair = np.rot90(flair, k_rot).copy()
                t1c = np.rot90(t1c, k_rot).copy()
                mask = np.rot90(mask, k_rot).copy()

            # Intensity augmentation
            if random.random() < self.aug["intensity_prob"]:
                lo, hi = self.aug["intensity_range"]
                flair = np.clip(flair * (lo + random.random() * (hi - lo)), 0, 1)
                t1c = np.clip(t1c * (lo + random.random() * (hi - lo)), 0, 1)

            # Gaussian noise
            if random.random() < self.aug["noise_prob"]:
                std = self.aug["noise_std"]
                flair = np.clip(flair + np.random.normal(0, std, flair.shape).astype(np.float32), 0, 1)
                t1c = np.clip(t1c + np.random.normal(0, std, t1c.shape).astype(np.float32), 0, 1)

            # Elastic deformation
            if self.aug["elastic_prob"] > 0 and random.random() < self.aug["elastic_prob"]:
                flair, t1c, mask = self._elastic_deform(flair, t1c, mask)

            # Cutout
            if self.aug["cutout_prob"] > 0 and random.random() < self.aug["cutout_prob"]:
                flair, t1c = self._cutout(flair, t1c)

        image = np.stack([flair, t1c], axis=0)  # [2, H, W]
        mask = mask[np.newaxis, ...]  # [1, H, W]

        return torch.from_numpy(image).float(), torch.from_numpy(mask).float()


def build_dataloaders(config):
    """Build train and val dataloaders from config."""
    data_dir = config.get("data_dir", os.environ.get("DATA_DIR", "../2D UCSF"))
    img_size = config.get("img_size", 256)
    batch_size = config.get("batch_size", 16)
    num_workers = config.get("num_workers", 4)
    aug_config = config.get("augmentation", {})

    samples = discover_samples(data_dir)
    if not samples:
        raise RuntimeError(f"No samples found in {data_dir}")

    # Patient-level split
    unique_patients = sorted(set(s['patient_id'] for s in samples))
    train_patients, val_patients = train_test_split(
        unique_patients, test_size=0.2, random_state=SEED
    )
    train_patients_set = set(train_patients)
    val_patients_set = set(val_patients)

    train_samples = [s for s in samples if s['patient_id'] in train_patients_set]
    val_samples = [s for s in samples if s['patient_id'] in val_patients_set]

    train_ds = BrainTumor2DDataset(train_samples, img_size=img_size, augment=True, aug_config=aug_config)
    val_ds = BrainTumor2DDataset(val_samples, img_size=img_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, len(train_samples), len(val_samples)
