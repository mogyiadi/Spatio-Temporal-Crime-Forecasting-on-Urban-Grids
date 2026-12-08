from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from crime_forecast.src.data.window_dataset import CrimeWindowDataModule, WindowConfig
from crime_forecast.src.evaluation import armse
from crime_forecast.src.model.model_variants import VariantName, build_variant_dataset, build_variant_model


@dataclass
class TrainConfig:
    npz_path: str = "data/processed/nypd_2012_2013.npz"
    meta_path: str = "data/processed/nypd_2012_2013_meta.json"
    output_dir: str = "runs/base"

    # model variant and lookback window settings
    variant: VariantName = "base"
    history_len: int = 5
    horizon: int = 1
    distance_weighted: bool = False
    sigma_km: float = 2.0

    # list of feature channel indices to keep for ablation runs
    feature_indices: list[int] | None = None

    # stgcn architecture hyperparameters
    hidden_channels: int = 32
    out_channels: int = 32
    num_layers: int = 1
    kernel_size: int = 2
    cheb_k: int = 2
    dropout: float = 0.2

    # training loop and early stopping hyperparameters
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15
    seed: int = 69


def move_inputs_to_device(
    batch_x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    # move either a single input tensor or the paired daily/weekly tensors to the active device
    if isinstance(batch_x, (list, tuple)):
        daily_x, weekly_x = batch_x
        return daily_x.to(device), weekly_x.to(device)
    return batch_x.to(device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in loader:
        inputs = move_inputs_to_device(batch_x, device)
        targets = batch_y.to(device)

        # reset gradients, run forward pass, and compute prediction error
        optimizer.zero_grad()
        predictions = model(inputs, edge_index, edge_weight)
        loss = criterion(predictions, targets)

        # backpropagate
        loss.backward()
        optimizer.step()

        batch_size = targets.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    cell_ids: list[str],
    target_dates: list[str],
    device: torch.device,
) -> tuple[float, float, pd.DataFrame]:
    # switch to evaluation mode
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for batch_x, batch_y in loader:
        inputs = move_inputs_to_device(batch_x, device)
        targets = batch_y.to(device)

        predictions = model(inputs, edge_index, edge_weight)
        loss = criterion(predictions, targets)

        batch_size = targets.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # collect batch outputs
        all_preds.append(predictions.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    pred_matrix = np.concatenate(all_preds, axis=0)
    target_matrix = np.concatenate(all_targets, axis=0)

    # format predictions and ground truth as dataframes
    pred_df = pd.DataFrame(pred_matrix, index=target_dates, columns=cell_ids)
    actual_df = pd.DataFrame(target_matrix, index=target_dates, columns=cell_ids)
    pred_df.index.name = "day"
    actual_df.index.name = "day"

    mean_loss = total_loss / max(total_samples, 1)
    score_armse = armse(actual_df, pred_df)
    return mean_loss, score_armse, pred_df


def run_training(cfg: TrainConfig) -> dict[str, float]:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_path = Path(cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # load scaled features, raw targets, and spatial grid edges
    window_cfg = WindowConfig(
        history_len=cfg.history_len,
        horizon=cfg.horizon,
        distance_weighted=cfg.distance_weighted,
        sigma_km=cfg.sigma_km,
    )
    dm = CrimeWindowDataModule(
        npz_path=cfg.npz_path,
        meta_path=cfg.meta_path,
        cfg=window_cfg,
    )

    # keep only selected feature channels during ablation
    if cfg.feature_indices is not None:
        dm.x_scaled = dm.x_scaled[:, :, cfg.feature_indices]

    # build chronological datasets for train, validation, and test splits
    train_ds = build_variant_dataset(dm, split="train", variant=cfg.variant)
    val_ds = build_variant_dataset(dm, split="val", variant=cfg.variant)
    test_ds = build_variant_dataset(dm, split="test", variant=cfg.variant)

    # shuffle training windows across epochs while preserving order for validation and test
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    num_nodes = dm.x_scaled.shape[1]
    base_in_channels = dm.x_scaled.shape[2]

    # build the selected stgcn variant and move model and graph tensors to device
    model = build_variant_model(
        variant=cfg.variant,
        num_nodes=num_nodes,
        base_in_channels=base_in_channels,
        history_len=cfg.history_len,
        hidden_channels=cfg.hidden_channels,
        out_channels=cfg.out_channels,
        num_layers=cfg.num_layers,
        kernel_size=cfg.kernel_size,
        cheb_k=cfg.cheb_k,
        dropout=cfg.dropout,
    ).to(device)

    edge_index = dm.edge_index.to(device)
    edge_weight = dm.edge_weight.to(device)

    # optimize mean squared error so training aligns directly with armse evaluation
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    best_val_armse = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = out_path / "best_model.pt"
    history: list[dict[str, float]] = []

    print(
        f"Training variant '{cfg.variant}' on {device} "
        f"({num_nodes} cells, {base_in_channels} base features)"
    )

    for epoch in range(1, cfg.epochs + 1):
        train_mse = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            edge_index=edge_index,
            edge_weight=edge_weight,
            device=device,
        )

        val_mse, val_armse, _ = evaluate_split(
            model=model,
            loader=val_loader,
            criterion=criterion,
            edge_index=edge_index,
            edge_weight=edge_weight,
            cell_ids=dm.cell_ids,
            target_dates=val_ds.target_dates,
            device=device,
        )

        history.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "val_armse": val_armse,
            }
        )

        print(
            f"Epoch {epoch:03d}/{cfg.epochs:03d} | "
            f"train_mse: {train_mse:.4f} | "
            f"val_mse: {val_mse:.4f} | "
            f"val_armse: {val_armse:.4f}"
        )

        # save a checkpoint whenever validation armse reaches a new best score
        if val_armse < best_val_armse:
            best_val_armse = val_armse
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_armse": val_armse,
                    "config": asdict(cfg),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        # stop training early if validation error stops improving
        if epochs_without_improvement >= cfg.patience:
            print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch})")
            break

    # restore the best saved model before scoring the untouched test set
    best_checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    test_mse, test_armse, test_pred_df = evaluate_split(
        model=model,
        loader=test_loader,
        criterion=criterion,
        edge_index=edge_index,
        edge_weight=edge_weight,
        cell_ids=dm.cell_ids,
        target_dates=test_ds.target_dates,
        device=device,
    )

    print(
        f"Finished '{cfg.variant}' | "
        f"best_epoch: {best_epoch} | "
        f"best_val_armse: {best_val_armse:.4f} | "
        f"test_armse: {test_armse:.4f}"
    )

    # export test predictions, training curve, and summary metrics to the output folder
    test_pred_df.to_csv(out_path / "test_predictions.csv")
    pd.DataFrame(history).to_csv(out_path / "training_history.csv", index=False)

    summary = {
        "variant": cfg.variant,
        "best_epoch": best_epoch,
        "best_val_armse": best_val_armse,
        "test_mse": test_mse,
        "test_armse": test_armse,
    }
    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    config = TrainConfig(
        # dataset and save location
        npz_path="data/processed/nypd_2012_2013.npz",
        meta_path="data/processed/nypd_2012_2013_meta.json",
        output_dir="runs/base",

        # model variant ("base", "calendar", "week_lag", or "two_branch") and window setup
        variant="base",
        history_len=5,
        horizon=1,
        distance_weighted=False,
        sigma_km=2.0,

        # set to a list of channel indices (e.g. [0, 1, 2]) to drop features during ablation
        feature_indices=None,

        # stgcn network dimensions
        hidden_channels=32,
        out_channels=32,
        num_layers=1,
        kernel_size=2,
        cheb_k=2,
        dropout=0.2,

        # training schedule and reproducibility
        batch_size=32,
        epochs=100,
        learning_rate=1e-3,
        weight_decay=1e-4,
        patience=15,
        seed=69,
    )

    # launch training with the chosen settings
    run_training(config)