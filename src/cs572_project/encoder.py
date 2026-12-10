from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


class MLPEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: Sequence[int] = (128, 64),
        dataframe_columns: Sequence[str] | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.dataframe_columns = (
            list(dataframe_columns) if dataframe_columns is not None else None
        )

        layers = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.ReLU(),
                ]
            )
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, latent_dim))
        self.network = nn.Sequential(*layers)

    def _to_tensor(self, x: torch.Tensor | pd.DataFrame) -> torch.Tensor:
        if isinstance(x, pd.DataFrame):
            if self.dataframe_columns is not None:
                missing = set(self.dataframe_columns) - set(x.columns)
                if missing:
                    raise ValueError(f"DataFrame is missing columns: {sorted(missing)}")
                x = x.loc[:, self.dataframe_columns]

            # Convert numeric DataFrame values to float32.
            x = torch.as_tensor(
                x.to_numpy(dtype=np.float32, copy=True),
                dtype=torch.float32,
            )
        elif not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)

        # Match the model's device and dtype.
        parameter = next(self.parameters())
        return x.to(device=parameter.device, dtype=parameter.dtype)

    def forward(self, x: torch.Tensor | pd.DataFrame) -> torch.Tensor:
        x = self._to_tensor(x)
        if x.ndim != 2:
            raise ValueError(
                f"Expected a 2D input (batch, features); got shape {tuple(x.shape)}"
            )
        return self.network(x)

    def encode(self, x: torch.Tensor | pd.DataFrame) -> torch.Tensor:
        return self.forward(x)


def make_pairs(playlists, rng, pairs_per_playlist=12):
    pairs = []
    for p in playlists:
        if len(p) < 2:
            continue

        a = rng.choice(p, size=pairs_per_playlist)
        b = rng.choice(p, size=pairs_per_playlist)
        pairs.extend((int(i), int(j)) for i, j in zip(a, b) if i != j)

    if not pairs:
        raise ValueError("No training pairs found")
    return np.asarray(pairs, dtype=np.int64)


def train_encoder(x, playlists, seed, epochs, batch_size, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MLPEncoder(x.shape[1], 32, hidden_dims=(128, 64), dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    features = torch.from_numpy(x).to(device)

    for epoch in range(epochs):
        pairs = make_pairs(playlists, rng)
        rng.shuffle(pairs)
        model.train()
        losses = []

        for batch in np.array_split(
            pairs, max(1, int(np.ceil(len(pairs) / batch_size)))
        ):
            if len(batch) < 2:
                continue

            left = F.normalize(model(features[batch[:, 0]]), dim=1)
            right = F.normalize(model(features[batch[:, 1]]), dim=1)
            # In-batch negatives; some may be false negatives due to overlapping playlists.
            logits = left @ right.T / 0.15
            labels = torch.arange(len(batch), device=device)
            loss = (
                F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
            ) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}/{epochs} contrastive_loss={np.mean(losses):.4f}")

    model.eval()

    with torch.no_grad():
        embedding = np.concatenate(
            [
                model(features[i : i + 4096]).cpu().numpy()
                for i in range(0, len(x), 4096)
            ]
        )

    return model.cpu(), embedding
