# Beeldmodel (CNN) trainen en voorspellen.
# Apart van main.py zodat het template van de TA voorlopig ongewijzigd blijft.
# Gebruik: python train_cnn.py --mode train --data-dir <map met de Kaggle-data>

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import (
    ISICDataset,
    build_transforms,
    make_folds,
    read_metadata,
    sample_negatives,
    split_metadata,
)
from metrics import score_pauc
from model import SkinLesionClassifier, predict


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_training(args):
    """Build the training pipeline and save the best checkpoint."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    metadata = read_metadata(args.data_dir / "train-metadata.csv", training=True)
    image_path = args.data_dir / "train-image.hdf5"

    # Zelfde vaste folds als LightGBM (make_folds), zodat we de voorspellingen later kunnen combineren.
    # split_metadata gebruikt een andere verdeling, daarom hier niet.
    folds = make_folds(metadata, n_splits=5, seed=args.seed)
    train_df = metadata[folds != args.fold].reset_index(drop=True)
    val_df = metadata[folds == args.fold].reset_index(drop=True)
    print(f"fold {args.fold} | train: {len(train_df)} beelden, {train_df['target'].sum()} maligne | "
          f"val: {len(val_df)} beelden, {val_df['target'].sum()} maligne")

    train_tf = build_transforms(args.image_size, training=True)
    val_tf = build_transforms(args.image_size, training=False)

    # Validatie: de volledige fold (ook alle benigne), anders klopt de pAUC niet
    val_loader = DataLoader(ISICDataset(val_df, image_path, val_tf, training=True),
                            batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers)

    model = SkinLesionClassifier(pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    # Mixed precision op GPU: sneller en minder geheugen
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_pauc = -1.0
    history = []

    for epoch in range(args.epochs):
        # Elke epoch alle maligne + een andere random set benigne beelden (zie sample_negatives)
        epoch_df = sample_negatives(train_df, neg_per_pos=args.neg_per_pos, seed=args.seed + epoch)
        train_loader = DataLoader(ISICDataset(epoch_df, image_path, train_tf, training=True),
                                  batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                                  drop_last=True)

        # learning rate per epoch iets lager (cosinus), dan zijn de laatste epochs rustiger
        lr = args.lr * 0.5 * (1 + np.cos(np.pi * epoch / args.epochs))
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(images)
        train_loss = total_loss / max(len(train_loader.dataset), 1)

        # Beste checkpoint kiezen op de competitie-metric, niet op de loss
        val_ids, val_probs = predict(model, val_loader, device)
        val_pauc = score_pauc(val_df["target"].values, val_probs)
        history.append({"epoch": epoch + 1, "lr": lr, "train_loss": train_loss, "val_pauc": val_pauc})
        print(f"epoch {epoch + 1}/{args.epochs} | lr {lr:.2e} | train loss {train_loss:.4f} | val pAUC {val_pauc:.4f}")

        if val_pauc > best_pauc:
            best_pauc = val_pauc
            torch.save({
                "model_state": model.state_dict(),
                "image_size": args.image_size,
                "fold": args.fold,
                "epoch": epoch + 1,
                "val_pauc": val_pauc,
            }, args.checkpoint)
            # voorspellingen op de validatiefold bewaren, later nodig om te combineren met LightGBM
            pd.DataFrame({"isic_id": val_ids, "target": val_df["target"].values, "cnn": val_probs}) \
                .to_csv(args.output_dir / f"val_preds_fold{args.fold}.csv", index=False)

    pd.DataFrame(history).to_csv(args.output_dir / f"history_fold{args.fold}.csv", index=False)
    print(f"beste val pAUC: {best_pauc:.4f} -> {args.checkpoint}")


def run_prediction(args):
    """Load a checkpoint and export submission.csv."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Zonder pretrained gewichten aanmaken (geen internet nodig), daarna onze gewichten laden
    model = SkinLesionClassifier(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])

    test_df = read_metadata(args.data_dir / "test-metadata.csv", training=False)
    tf = build_transforms(checkpoint["image_size"], training=False)
    loader = DataLoader(ISICDataset(test_df, args.data_dir / "test-image.hdf5", tf, training=False),
                        batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers)

    isic_ids, probs = predict(model, loader, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "submission.csv"
    pd.DataFrame({"isic_id": isic_ids, "target": probs}).to_csv(out, index=False)
    print(f"{len(isic_ids)} voorspellingen -> {out}")


if __name__ == "__main__":

  parser = argparse.ArgumentParser(description="ISIC 2024 CNN trainen")

  parser.add_argument(
      "--mode", choices=("train", "predict"), default="train"
  )
  parser.add_argument("--data-dir", type=Path, default=Path("data"))
  parser.add_argument(
      "--checkpoint", type=Path, default=Path("outputs/model.pt")
  )
  parser.add_argument(
      "--output-dir", type=Path, default=Path("outputs")
  )
  parser.add_argument("--epochs", type=int, default=5)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--image-size", type=int, default=224)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-workers", type=int, default=0)
  # extra van ons
  parser.add_argument("--fold", type=int, default=0)
  parser.add_argument("--neg-per-pos", type=int, default=50)
  parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")

  args = parser.parse_args()

  if args.mode == "train":
      run_training(args)
  else:
      run_prediction(args)
