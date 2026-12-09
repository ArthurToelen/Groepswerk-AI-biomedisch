# CNN trainen op alle 5 folds en out-of-fold (OOF) voorspellingen maken, om later te combineren met LightGBM.
# Apart van main.py zodat het template van de TA ongewijzigd blijft. Gebruikt wel model.py, dataset.py en metrics.py.
#
# Verschil met main.py:
# - Alle beelden worden 1 keer in het geheugen gelezen. ISICDataset opent het HDF5-bestand voor elk beeld opnieuw
#   (zo vraagt het contract van de TA), maar dat maakte een run met 5 epochs ~2u30 traag.
# - Het doel om op te trainen is te kiezen: "target" (maligne) of "lesion" (heeft een lesion_id, ~56x meer positieven,
#   zie hulptarget_lesion_id). Valideren gebeurt altijd op "target", want dat is wat de competitie meet.
# - Vast aantal epochs, geen beste epoch kiezen op de validatiefold. Zo is de OOF-voorspelling eerlijk
#   (de validatiefold wordt nergens voor gebruikt).
import io
import random
import time

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from dataset import build_transforms, sample_negatives
from metrics import score_pauc
from model import SkinLesionClassifier, predict


def load_images(image_path, isic_ids):
    # Alle JPEG-bytes in 1 groot numpy-buffer + de startpositie van elk beeld.
    # 1 buffer i.p.v. 400k losse bytes-objecten: zo kopiëren de DataLoader-workers het geheugen niet.
    chunks, offsets = [], [0]
    with h5py.File(image_path, "r") as f:
        for isic_id in isic_ids:
            raw = np.frombuffer(bytes(f[isic_id][()]), dtype=np.uint8)
            chunks.append(raw)
            offsets.append(offsets[-1] + len(raw))
    index = {isic_id: k for k, isic_id in enumerate(isic_ids)}
    return {"buffer": np.concatenate(chunks), "offsets": np.array(offsets), "index": index}


class MemoryDataset(Dataset):
    # Zelfde items als ISICDataset (image, isic_id, target), maar de beelden komen uit het geheugen
    def __init__(self, metadata, images, transform, target_col=None):
        self.ids = metadata["isic_id"].astype(str).values
        self.targets = metadata[target_col].values.astype(np.float32) if target_col else None
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        k = self.images["index"][self.ids[i]]
        start, end = self.images["offsets"][k], self.images["offsets"][k + 1]
        image = Image.open(io.BytesIO(self.images["buffer"][start:end].tobytes())).convert("RGB")
        item = {"image": self.transform(image), "isic_id": self.ids[i]}
        if self.targets is not None:
            item["target"] = torch.tensor(self.targets[i])
        return item


def train_fold(df, folds, fold, images, train_target="target", epochs=5, image_size=128, lr=3e-4,
               batch_size=64, neg_per_pos=50, num_workers=4, seed=42, pretrained=True, save_path=None):
    """Train 1 CNN met fold `fold` als validatie. Geeft de voorspellingen op de validatiefold terug.
    Met save_path worden de gewichten na de laatste epoch bewaard (nodig om later op de testset te voorspellen)."""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = df[folds != fold].reset_index(drop=True).copy()
    val_df = df[folds == fold].reset_index(drop=True)
    # sample_negatives werkt op de kolom "target": bij het hulpdoel tijdelijk vervangen door lesion
    train_df["target"] = train_df[train_target].astype(int)

    train_tf = build_transforms(image_size, training=True)
    val_tf = build_transforms(image_size, training=False)
    val_loader = DataLoader(MemoryDataset(val_df, images, val_tf), batch_size=batch_size * 2,
                            shuffle=False, num_workers=num_workers)

    model = SkinLesionClassifier(pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for epoch in range(epochs):
        t0 = time.time()
        epoch_df = sample_negatives(train_df, neg_per_pos=neg_per_pos, seed=seed + epoch)
        train_loader = DataLoader(MemoryDataset(epoch_df, images, train_tf, target_col="target"),
                                  batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
        for group in optimizer.param_groups:
            group["lr"] = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))

        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images_b = batch["image"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images_b), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(images_b)

        # Valideren op de echte target (maligne), enkel om het verloop te zien
        val_ids, val_probs = predict(model, val_loader, device)
        val_pauc = score_pauc(val_df["target"].values, val_probs)
        print(f"  fold {fold} | epoch {epoch + 1}/{epochs} | {len(epoch_df)} beelden | "
              f"loss {total_loss / len(train_loader.dataset):.4f} | val pAUC {val_pauc:.4f} | {time.time() - t0:.0f}s")

    if save_path is not None:
        torch.save(model.state_dict(), save_path)
    # voorspellingen van de laatste epoch = de OOF voor deze fold
    return val_df["isic_id"].values, np.array(val_probs)


def run_oof(df, folds, images, save_dir=None, name="cnn", **kwargs):
    """CNN op elke fold trainen. Geeft (oof, fold_scores) terug, oof in dezelfde volgorde als df.
    Met save_dir worden de gewichten per fold bewaard als {save_dir}/{name}_fold{k}.pt."""
    oof = np.zeros(len(df))
    fold_scores = []
    position = {isic_id: k for k, isic_id in enumerate(df["isic_id"].values)}
    for fold in np.unique(folds):
        save_path = None if save_dir is None else f"{save_dir}/{name}_fold{fold}.pt"
        ids, probs = train_fold(df, folds, fold, images, save_path=save_path, **kwargs)
        oof[[position[i] for i in ids]] = probs
        score = score_pauc(df["target"].values[folds == fold], oof[folds == fold])
        fold_scores.append(score)
        print(f"fold {fold} klaar: pAUC {score:.4f}")
    return oof, np.array(fold_scores)


# ---------- Voor de submission: 1 CNN op alle trainingsdata, en voorspellen op de testset ----------

def train_full(df, images, train_target="target", epochs=5, image_size=128, lr=3e-4, batch_size=64,
               neg_per_pos=50, num_workers=4, seed=42, pretrained=True):
    """Zelfde training als train_fold, maar op alle data (geen validatiefold). Geeft het getrainde model terug."""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = df.reset_index(drop=True).copy()
    train_df["target"] = train_df[train_target].astype(int)
    train_tf = build_transforms(image_size, training=True)

    model = SkinLesionClassifier(pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for epoch in range(epochs):
        t0 = time.time()
        epoch_df = sample_negatives(train_df, neg_per_pos=neg_per_pos, seed=seed + epoch)
        train_loader = DataLoader(MemoryDataset(epoch_df, images, train_tf, target_col="target"),
                                  batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
        for group in optimizer.param_groups:
            group["lr"] = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))

        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images_b = batch["image"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images_b), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(images_b)
        print(f"  alle data | epoch {epoch + 1}/{epochs} | {len(epoch_df)} beelden | "
              f"loss {total_loss / len(train_loader.dataset):.4f} | {time.time() - t0:.0f}s")
    return model


def predict_images(model, df, images, image_size=128, batch_size=128, num_workers=4):
    """Kansen voor alle beelden in df, in dezelfde volgorde als df."""
    device = next(model.parameters()).device
    loader = DataLoader(MemoryDataset(df, images, build_transforms(image_size, training=False)),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers)
    ids, probs = predict(model, loader, device)
    assert list(ids) == list(df["isic_id"].astype(str)), "volgorde van de voorspellingen klopt niet"
    return np.array(probs)


def predict_folds(weight_paths, df, images, image_size=128, batch_size=128, num_workers=4):
    """Gemiddelde kans van de fold-modellen voor alle beelden in df.
    Zo komen de CNN-features op de testset van hetzelfde soort modellen (getraind op 80% van de data)
    als de OOF-features waarop LightGBM getraind is."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds = []
    for path in weight_paths:
        model = SkinLesionClassifier(pretrained=False)
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)
        preds.append(predict_images(model, df, images, image_size=image_size, batch_size=batch_size,
                                    num_workers=num_workers))
    return np.mean(preds, axis=0)
