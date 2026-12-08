from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..data.window_dataset import CrimeWindowDataModule
from .stgcn import STGCN

VariantName = Literal["base", "calendar", "week_lag", "two_branch"]


def build_calendar_features(dates: list[str]) -> np.ndarray:
    # one hot encode the day of the week and weekend flag for each date string
    num_days = len(dates)
    cal = np.zeros((num_days, 8), dtype=np.float32)
    for idx, raw_date in enumerate(dates):
        try:
            parsed = date.fromisoformat(raw_date[:10])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid ISO date at index {idx}: {raw_date!r}") from exc
        weekday = parsed.weekday()
        cal[idx, weekday] = 1.0
        if weekday >= 5:
            cal[idx, 7] = 1.0
    return cal


class VariantWindowDataset(Dataset):
    # build aligned windows across all weekly pattern variants on identical target dates
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        dates: list[str],
        history_len: int,
        horizon: int,
        variant: VariantName = "base",
        shared_min_origin: int | None = None,
    ):
        self.variant = variant
        self.history_len = history_len
        self.horizon = horizon

        if len(dates) != len(x) or len(y) != len(x):
            raise ValueError("x, y, and dates must contain the same number of days")

        if variant in ("week_lag", "two_branch"):
            parsed_dates = []
            for idx, raw_date in enumerate(dates):
                try:
                    parsed_dates.append(date.fromisoformat(raw_date[:10]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"invalid ISO date at index {idx}: {raw_date!r}"
                    ) from exc
            if any(
                current - previous != timedelta(days=1)
                for previous, current in zip(parsed_dates, parsed_dates[1:])
            ):
                raise ValueError(
                    "weekly variants require dates for consecutive calendar days"
                )

        # align start index across variants so every model predicts the exact same days
        default_min_origin = 7 + history_len - 1
        start_origin = (
            shared_min_origin if shared_min_origin is not None else default_min_origin
        )
        if start_origin < history_len - 1:
            raise ValueError("shared_min_origin cannot be smaller than history_len - 1")
        if variant in ("week_lag", "two_branch") and start_origin < default_min_origin:
            raise ValueError(
                f"variant '{variant}' requires shared_min_origin >= {default_min_origin}"
            )

        self.origins = list(range(start_origin, len(x) - horizon))
        if not self.origins:
            raise ValueError("split is too short for the requested history and horizon")

        self.origin_dates = [dates[t] for t in self.origins]
        self.target_dates = [dates[t + horizon] for t in self.origins]

        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.cal = (
            torch.from_numpy(build_calendar_features(dates))
            if variant == "calendar"
            else None
        )

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        t = self.origins[idx]
        x_daily = self.x[t - self.history_len + 1 : t + 1]
        y_target = self.y[t + self.horizon]

        if self.variant == "base":
            return x_daily, y_target

        if self.variant == "calendar":
            assert self.cal is not None
            # broadcast calendar covariates across all grid nodes at each time step
            cal_win = self.cal[t - self.history_len + 1 : t + 1]
            cal_nodes = cal_win.unsqueeze(1).expand(-1, x_daily.shape[1], -1)
            return torch.cat([x_daily, cal_nodes], dim=-1), y_target

        # extract the matching window shifted back by seven days
        x_weekly = self.x[t - 7 - self.history_len + 1 : t - 7 + 1]

        if self.variant == "week_lag":
            return torch.cat([x_daily, x_weekly], dim=-1), y_target

        if self.variant == "two_branch":
            return (x_daily, x_weekly), y_target

        raise ValueError(f"unknown variant '{self.variant}'")


class DualBranchSTGCN(nn.Module):
    # two branch spatiotemporal network combining recent daily and lagged weekly windows
    def __init__(
        self,
        num_nodes: int,
        in_channels: int,
        history_len: int,
        hidden_channels: int = 32,
        out_channels: int = 32,
        num_layers: int = 1,
        kernel_size: int = 2,
        cheb_k: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.daily_branch = STGCN(
            num_nodes=num_nodes,
            in_channels=in_channels,
            history_len=history_len,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            kernel_size=kernel_size,
            cheb_k=cheb_k,
            dropout=dropout,
        )
        self.weekly_branch = STGCN(
            num_nodes=num_nodes,
            in_channels=in_channels,
            history_len=history_len,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            kernel_size=kernel_size,
            cheb_k=cheb_k,
            dropout=dropout,
        )

        total_shrink = num_layers * 2 * (kernel_size - 1)
        remaining_steps = history_len - total_shrink
        fused_dim = 2 * remaining_steps * out_channels

        # fuse daily and weekly node embeddings into a single nonnegative prediction
        self.output_head = nn.Sequential(
            nn.Linear(fused_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def _encode_branch(
        self,
        branch: STGCN,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = x
        for block in branch.blocks:
            h = block(h, edge_index, edge_weight)
            h = branch.dropout(h)
        batch_size, rem_steps, num_nodes, channels = h.shape
        return h.permute(0, 2, 1, 3).reshape(batch_size, num_nodes, rem_steps * channels)

    def forward(
        self,
        x: tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_daily, x_weekly = x
        h_daily = self._encode_branch(self.daily_branch, x_daily, edge_index, edge_weight)
        h_weekly = self._encode_branch(
            self.weekly_branch, x_weekly, edge_index, edge_weight
        )
        fused = torch.cat([h_daily, h_weekly], dim=-1)
        raw_counts = self.output_head(fused).squeeze(-1)
        return F.softplus(raw_counts)


def build_variant_dataset(
    dm: CrimeWindowDataModule,
    split: str,
    variant: VariantName = "base",
) -> VariantWindowDataset:
    # slice the datamodule arrays using the exact same chronological boundaries
    bounds = {
        "train": (0, dm.train_end),
        "val": (dm.train_end, dm.val_end),
        "test": (dm.val_end, dm.x_scaled.shape[0]),
    }
    if split not in bounds:
        raise ValueError(f"unknown split '{split}'")
    start, end = bounds[split]
    return VariantWindowDataset(
        x=dm.x_scaled[start:end],
        y=dm.y_raw[start:end],
        dates=dm.dates[start:end],
        history_len=dm.cfg.history_len,
        horizon=dm.cfg.horizon,
        variant=variant,
    )


def build_variant_model(
    variant: VariantName,
    num_nodes: int,
    base_in_channels: int,
    history_len: int,
    hidden_channels: int = 32,
    out_channels: int = 32,
    num_layers: int = 1,
    kernel_size: int = 2,
    cheb_k: int = 2,
    dropout: float = 0.2,
) -> nn.Module:
    # instantiate the matching model architecture and input width for a variant
    if variant == "two_branch":
        return DualBranchSTGCN(
            num_nodes=num_nodes,
            in_channels=base_in_channels,
            history_len=history_len,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            kernel_size=kernel_size,
            cheb_k=cheb_k,
            dropout=dropout,
        )

    in_channels_map: dict[VariantName, int] = {
        "base": base_in_channels,
        "calendar": base_in_channels + 8,
        "week_lag": base_in_channels * 2,
    }
    return STGCN(
        num_nodes=num_nodes,
        in_channels=in_channels_map[variant],
        history_len=history_len,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_layers=num_layers,
        kernel_size=kernel_size,
        cheb_k=cheb_k,
        dropout=dropout,
    )