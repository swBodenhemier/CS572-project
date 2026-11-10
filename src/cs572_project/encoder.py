from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn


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
