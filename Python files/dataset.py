#Import dataset code van de TA's
import io
import random
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Deze backbones van een pretrained backbone -> imagenet normalisatie, wordt gebruikt bij de build_transforms functie


def read_metadata(path, training=True):
    """Read metadata and return a pandas DataFrame.

    Required columns:
        Training: isic_id, patient_id, target
        Test: isic_id
    """
    df = pd.read_csv(path, low_memory=False)

    # Check required columns and missing identifiers.
    required = ["isic_id", "patient_id", "target"] if training else ["isic_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"kolommen ontbreken in {path}: {missing}")
    if df[required].isna().any().any():
        raise ValueError(f"lege waarden in {required}")
    if df["isic_id"].duplicated().any():
        raise ValueError("isic_id komt meer dan 1 keer voor")

    # Check that training targets contain only 0 and 1.
    if training:
        if not set(df["target"].unique()) <= {0, 1}:
            raise ValueError(f"target bevat andere waarden dan 0/1: {df['target'].unique()}")
        df["target"] = df["target"].astype(int)
    return df



def make_folds(metadata, n_splits=5, seed=42, n_tries=20):
    #
    best, best_score = None, np.inf
    for s in range(seed, seed + n_tries):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=s)
        folds = np.zeros(len(metadata), dtype=int)
        for k, (_, idx) in enumerate(sgkf.split(metadata, metadata["target"], groups=metadata["patient_id"])):
            folds[idx] = k
        pos = np.bincount(folds, weights=metadata["target"].values, minlength=n_splits)
        size = np.bincount(folds, minlength=n_splits)
        # relatieve spreiding van maligne + beelden per fold (lager = gelijker)
        score = pos.std() / pos.mean() + size.std() / size.mean()
        if score < best_score:
            best, best_score = folds, score
    return best



def split_metadata(metadata, seed=42, n_splits=5, fold=0):
    """Return training and validation DataFrames.

    Requirements:
        - No patient appears in both splits.
        - Both splits contain both target classes.
        - Every input row belongs to exactly one split.
        - The split is reproducible.
    """
    # TODO: Split the data using patient_id as the grouping variable.
    # Hint: Consider sklearn.model_selection.StratifiedGroupKFold.
    # TODO: Check patient overlap and class distributions.
    
    # 5 folds -> 1 fold (~20%) als validatie. Zoals gedaan in de EEG taak
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(metadata, metadata["target"], groups=metadata["patient_id"]))
    train_idx, val_idx = folds[fold]

    train_df = metadata.iloc[train_idx].reset_index(drop=True)
    val_df = metadata.iloc[val_idx].reset_index(drop=True)

    # checks uit de opgave
    overlap = set(train_df["patient_id"]) & set(val_df["patient_id"])
    assert len(overlap) == 0, f"{len(overlap)} patiënten zitten in beide splits"
    assert train_df["target"].nunique() == 2 and val_df["target"].nunique() == 2, "een split mist een klasse"
    assert len(train_df) + len(val_df) == len(metadata)
    assert set(train_df["isic_id"]).isdisjoint(val_df["isic_id"])

    print(f"train: {len(train_df)} beelden, {train_df['target'].sum()} maligne, "
          f"{train_df['patient_id'].nunique()} patiënten")
    print(f"val:   {len(val_df)} beelden, {val_df['target'].sum()} maligne, "
          f"{val_df['patient_id'].nunique()} patiënten")
    return train_df, val_df

def sample_negatives(df, neg_per_pos=50, seed=0):
    # Alle maligne beelden + een random deel van de benigne beelden
    # Epoch oproepen met telkens een andere seed, dan ziet het model over epochs veel verschillende benigne beelden,
    # maar is een epoch veel sneller. Epoch = "one complete pass of the entire training dataset through the learning algorithm"
    
    pos = df[df["target"] == 1]
    neg = df[df["target"] == 0]
    n_neg = min(len(neg), len(pos) * neg_per_pos)
    neg = neg.sample(n_neg, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


class RandomRot90:
    # De letstels telkens draaien, dit zorgt voor augmentatie zoals besproken in de exploratie.

    ROTATIONS = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]

    def __call__(self, img):
        r = random.choice(self.ROTATIONS)
        return img if r is None else img.transpose(r)

def build_transforms(image_size=224, training=True):
    """Return a transform mapping an RGB PIL image to a tensor [3, H, W]."""
    # TODO: Resize the image.
    # TODO: Apply augmentation only during training.
    # TODO: Convert to a tensor and normalize.
    if training:
        steps = [
            # beetje in- en uitzoomen, want varierende breedtes van de foto's (73-215) pixels
            T.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            RandomRot90(),
            # hue NIET veranderen aangezien de kleur de "belangrijkste" feature was op eerste zicht
            T.RandomApply([T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0)], p=0.7),
            # sommige foto's zijn wazig, model daar op trainen
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
        ]
    else:
        steps = [T.Resize((image_size, image_size))]

    steps += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)


class ISICDataset(Dataset):
    """Load images from a competition HDF5 file.

    Each item must contain:
        image: float32 tensor with shape [3, H, W]
        isic_id: string

    Training items must also contain:
        target: scalar float32 tensor

    After batching, images have shape [B, 3, H, W] and targets have
    shape [B].

    Extra (van ons): als meta_features meegegeven wordt (array [N, F], al geschaald
    met MetaScaler), bevat elk item ook 'meta': float32 tensor [F].
    """

    def __init__(self, metadata, image_path, transform, training=True, meta_features=None):
        self.metadata = metadata.reset_index(drop=True).copy()
        self.image_path = Path(image_path)
        self.transform = transform
        self.training = training

        self.meta = None
        if meta_features is not None:
            assert len(meta_features) == len(self.metadata), "meta_features en metadata zijn niet even lang"
            self.meta = torch.as_tensor(np.asarray(meta_features), dtype=torch.float32)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        # TODO: Open the HDF5 file using h5py.File.
        # TODO: Read the encoded image bytes using isic_id as the key.
        # Hint: Decode the bytes using io.BytesIO and PIL.Image.
        # TODO: Convert the image to RGB and apply self.transform.
        # TODO: Return a dictionary following the contract above.
        # Include target only when self.training is True.
        # Use a context manager for the HDF5 file. Do not share an
        # open file handle between DataLoader workers.

        row = self.metadata.iloc[index]
        isic_id = str(row["isic_id"])

        with h5py.File(self.image_path, "r") as f:
            raw = f[isic_id][()]

        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image = self.transform(image)

        item = {"image": image, "isic_id": isic_id}
        if self.meta is not None:
            item["meta"] = self.meta[index]
        if self.training:
            item["target"] = torch.tensor(row["target"], dtype=torch.float32)
        return item


