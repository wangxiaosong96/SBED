"""Equations (5), (19)-(25); learned aggregation is not exactly the FJ state."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from .forest import normalize_channel


def torch_sparse(matrix):
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, coo.shape, check_invariants=True).coalesce()


class SBED(nn.Module):
    def __init__(self, features, n_users, cross, same, diagonal, config):
        super().__init__()
        self.config, self.n_users = dict(config), int(n_users)
        d = config["hidden_dim"]
        self.register_buffer("features", torch.as_tensor(features, dtype=torch.float32))
        if config["aggregation"] != "direct" and config["normalize_channels"]:
            cross, same = normalize_channel(cross), normalize_channel(same)
        self.register_buffer("cross", torch_sparse(cross))
        self.register_buffer("same", torch_sparse(same))
        self.register_buffer("diagonal", torch.as_tensor(diagonal, dtype=torch.float32))
        if config["spectral"]:
            def encoder():
                return nn.Sequential(nn.Linear(features.shape[1], config["encoder_width"]), nn.ReLU(),
                                     nn.Dropout(config["dropout"]), nn.Linear(config["encoder_width"], d))
            self.user_encoder, self.item_encoder = encoder(), encoder()
        else:
            self.id_embedding = nn.Embedding(len(features), d)
        self.user_gate, self.item_gate = nn.Linear(3 * d, d), nn.Linear(3 * d, d)
        self.norm = nn.LayerNorm(d)
        self.user_projection, self.item_projection = nn.Linear(d, d), nn.Linear(d, d)
        self.decoder = nn.Sequential(nn.Linear(4 * d + 1, config["decoder_width"]), nn.ReLU(),
                                     nn.Dropout(config["decoder_dropout"]), nn.Linear(config["decoder_width"], 1))

    def encode(self):
        if self.config["spectral"]:
            h = torch.cat((self.user_encoder(self.features[:self.n_users]),
                           self.item_encoder(self.features[self.n_users:])), dim=0)
        else:
            h = self.id_embedding.weight
        if not self.config["equilibrium"]:
            return h
        mc, ms = torch.sparse.mm(self.cross, h), torch.sparse.mm(self.same, h)
        if self.config["aggregation"] == "direct":
            return self.diagonal[:, None] * h + mc + ms
        if self.config["gate"]:
            combined = torch.cat((h, mc, ms), dim=1)
            gate = torch.cat((torch.sigmoid(self.user_gate(combined[:self.n_users])),
                              torch.sigmoid(self.item_gate(combined[self.n_users:]))), dim=0)
        else:
            gate = 0.5
        residual = h if self.config["self_term"] == "identity" else self.diagonal[:, None] * h
        return self.norm(residual + gate * mc + (1 - gate) * ms)

    def decode(self, z, users, items, coefficients):
        u, i = self.user_projection(z[users]), self.item_projection(z[self.n_users + items])
        if not self.config["compatibility"]:
            coefficients = torch.zeros_like(coefficients)
        features = torch.cat((u, i, abs(u - i), u * i, coefficients[:, None]), dim=1)
        return self.decoder(features).squeeze(-1)
