"""Neural numerical benchmarks (Section 3.6.4, Appendix A.2, Table A2).

All read the scaled four-variable window and output the standardised
one-observation change.  The architectures reproduce the parameter counts of
Table A2 (e.g. width 64: LSTM L=30 -> 17,985; TCN L=10 -> 38,273, L=30 -> 87,681;
Transformer -> 33,857; PatchTST L=10 -> 34,689; iTransformer L=10 -> 34,241,
L=90 -> 39,361); see tests/test_param_counts.py.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from ..models.layers import SinusoidalPositionalEncoding, init_weights
from ..utils import set_seed

N_VARS = 4


class LSTMBench(nn.Module):
    def __init__(self, L, width, dropout=0.0, **_):
        super().__init__()
        self.rnn = nn.LSTM(N_VARS, width, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.out(self.drop(h[:, -1])).squeeze(-1)


class _CausalConv(nn.Module):
    def __init__(self, c_in, c_out, k, dilation):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)

    def forward(self, x):                                       # x [B, C, L]
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, dilation, dropout):
        super().__init__()
        self.c1, self.c2 = _CausalConv(c_in, c_out, 3, dilation), _CausalConv(c_out, c_out, 3, dilation)
        self.drop = nn.Dropout(dropout)
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None

    def forward(self, x):
        h = self.drop(torch.relu(self.c1(x)))
        h = self.drop(torch.relu(self.c2(h)))
        return torch.relu(h + (x if self.down is None else self.down(x)))


def tcn_dilations(L: int, kernel: int = 3) -> list[int]:
    """Dilations 1, 2, 4, ... until the receptive field covers the selected history."""
    dil, rf = [], 1
    while rf < L:
        d = 2 ** len(dil)
        dil.append(d)
        rf += 2 * (kernel - 1) * d                              # two convolutions per residual block
    return dil or [1]


class TCNBench(nn.Module):
    def __init__(self, L, width, dropout=0.0, **_):
        super().__init__()
        chans = [N_VARS] + [width] * len(tcn_dilations(L))
        self.blocks = nn.Sequential(*[_TCNBlock(chans[i], chans[i + 1], d, dropout) for i, d in enumerate(tcn_dilations(L))])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        h = self.blocks(x.transpose(1, 2))[:, :, -1]
        return self.out(self.drop(h)).squeeze(-1)


def _encoder(width, n_heads, ff_dim, dropout):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(width, n_heads, ff_dim, dropout, batch_first=True), 1,
                                 enable_nested_tensor=False)


class TransformerBench(nn.Module):
    """Temporal Transformer: sinusoidal positions and one two-head encoder layer."""

    def __init__(self, L, width, dropout=0.0, n_heads=2, ff_dim=128, **_):
        super().__init__()
        self.inp = nn.Linear(N_VARS, width)
        self.pe = SinusoidalPositionalEncoding(width, max(L, 8) + 1)
        self.enc = _encoder(width, n_heads, ff_dim, dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        h = self.enc(self.pe(self.inp(x)))
        return self.out(self.drop(h[:, -1])).squeeze(-1)


class PatchTSTBench(nn.Module):
    """Shared channel-independent patch embedding (length 8, stride 4, right replication padding),
    one encoder layer and a multivariate-to-single-price flatten readout."""

    def __init__(self, L, width, dropout=0.0, n_heads=2, ff_dim=128, patch_len=8, stride=4, **_):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (L + stride - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len, width)
        self.pos = nn.Parameter(torch.zeros(self.n_patches, width))
        self.enc = _encoder(width, n_heads, ff_dim, dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(N_VARS * self.n_patches * width, 1)

    def forward(self, x):                                       # x [B, L, V]
        B = x.shape[0]
        z = x.transpose(1, 2)                                   # [B, V, L]
        z = torch.cat([z, z[..., -1:].expand(-1, -1, self.stride)], dim=-1)    # right replication padding
        patches = z.unfold(-1, self.patch_len, self.stride)    # [B, V, P, patch_len]
        h = self.embed(patches) + self.pos                      # shared across channels
        h = self.enc(h.reshape(B * N_VARS, self.n_patches, -1))
        return self.out(self.drop(h.reshape(B, -1))).squeeze(-1)


class ITransformerBench(nn.Module):
    """Each variate history is a token; a single-target head reads the close token."""

    def __init__(self, L, width, dropout=0.0, n_heads=2, ff_dim=128, **_):
        super().__init__()
        self.embed = nn.Linear(L, width)
        self.enc = _encoder(width, n_heads, ff_dim, dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        h = self.enc(self.embed(x.transpose(1, 2)))             # [B, V, width]
        return self.out(self.drop(h[:, 0])).squeeze(-1)         # close is variate 0


ARCHS = {"lstm": LSTMBench, "tcn": TCNBench, "transformer": TransformerBench, "patchtst": PatchTSTBench,
         "itransformer": ITransformerBench}


def build_benchmark(arch: str, L: int, width: int, dropout: float, fixed: dict | None = None) -> nn.Module:
    kwargs = {k: v for k, v in (fixed or {}).items()}
    model = ARCHS[arch](L=L, width=width, dropout=dropout, **kwargs)
    init_weights(model)
    return model


def fit_neural(arch: str, wd, splits: dict, hp: dict, fixed: dict, ocfg: dict, seed: int, device) -> tuple[dict, int, dict]:
    """Train with AdamW (epoch cap 200, patience 20, clip 1, tolerance 1e-6); best validation checkpoint."""
    set_seed(seed)
    L = int(hp["lookback"])
    model = build_benchmark(arch, L, int(hp["width"]), float(hp["dropout"]), fixed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"]),
                            betas=tuple(ocfg["betas"]), eps=float(ocfg["eps"]))
    to_t = lambda a: torch.as_tensor(a, device=device)
    Xtr, ytr = to_t(wd.windows(splits["train"], L)), to_t(wd.target(splits["train"]))
    Xs = {s: to_t(wd.windows(ix, L)) for s, ix in splits.items()}
    gen = torch.Generator().manual_seed(int(seed))
    bs = int(hp["batch_size"])
    best, best_state, wait, best_epoch = float("inf"), None, 0, 0

    @torch.no_grad()
    def _pred(split):
        model.eval()
        out = [model(Xs[split][s:s + 1024]).double().cpu().numpy() for s in range(0, len(Xs[split]), 1024)]
        return wd.restore(splits[split], np.concatenate(out))

    for epoch in range(1, int(ocfg["max_epochs"]) + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(device)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            loss = nn.functional.mse_loss(model(Xtr[b]), ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(ocfg["clip_norm"]))
            opt.step()
        val = float(np.sqrt(np.mean((_pred("val") - wd.y[splits["val"]]) ** 2)))
        if not np.isfinite(val):
            break
        if val < best - float(ocfg["min_delta"]):
            best, best_state, wait, best_epoch = val, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            wait += 1
            if wait >= int(ocfg["patience"]):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    preds = {s: _pred(s) for s in splits}
    n_params = int(sum(p.numel() for p in model.parameters()))
    return preds, n_params, {"best_val_rmse": best, "best_epoch": best_epoch}


# External architecture controls. The three CEEMDAN variants use archived causal
# components. MM-iTransformer is single-scale. All use train-only scaling and
# history positions i-L,...,i-1.
EXTERNAL_ARCHS = ("ceemdan_lstm", "ceemdan_tcn_lstm", "ceemdan_news_lstm", "mm_itransformer")


class ExternalComponentBench(nn.Module):
    """Protocol-matched external architecture controls (not exact paper replicas).

    CEEMDAN variants return four standardized component levels (B, 4).
    MM-iTransformer returns one standardized price change (B,), without CEEMDAN.
    News variants use point-in-time Semantic/CSI and document availability, no PII.
    """
    def __init__(self, arch, L, width, dropout=0.0, sem_dim=768, csi_dim=8, n_heads=2, ff_dim=128):
        super().__init__()
        if arch not in EXTERNAL_ARCHS:
            raise ValueError(arch)
        self.arch, self.L = arch, int(L)
        self.uses_news = arch in ("ceemdan_news_lstm", "mm_itransformer")
        self.uses_components = arch != "mm_itransformer"
        channels = 2 * N_VARS if self.uses_components else N_VARS
        if self.uses_news:
            self.text_proj = nn.Linear(sem_dim + csi_dim, width)
            channels += width + 1
        self.drop = nn.Dropout(dropout)
        if arch == "mm_itransformer":
            self.embed = nn.Linear(L, width)
            self.encoder = _encoder(width, n_heads, ff_dim, dropout)
            self.out = nn.Linear(width, 1)
        else:
            if arch == "ceemdan_tcn_lstm":
                self.tcn = nn.Sequential(*[_TCNBlock(channels if i == 0 else width, width, d, dropout)
                                          for i, d in enumerate(tcn_dilations(L))])
                channels = width
            self.rnn = nn.LSTM(channels, width, batch_first=True)
            self.out = nn.Linear(width, 4)
        init_weights(self)

    def forward(self, data, idx):
        if idx.ndim != 1 or idx.numel() == 0 or int(idx.min()) < self.L:
            raise ValueError("Invalid target indices for external history window")
        pos = idx[:, None] - self.L + torch.arange(self.L, device=idx.device)[None, :]
        x = data["X_std"][pos]
        if self.uses_components:
            x = torch.cat((x, data["R_std"][pos]), dim=-1)
        if self.uses_news:
            av = data["doc_avail"][pos].unsqueeze(-1)
            text = torch.cat((data["sem"][pos], data["csi"][pos]), dim=-1)
            x = torch.cat((x, self.text_proj(text) * av, av), dim=-1)
        if self.arch == "mm_itransformer":
            z = self.encoder(self.embed(x.transpose(1, 2)))
            return self.out(self.drop(z[:, 0])).squeeze(-1)  # close token
        if self.arch == "ceemdan_tcn_lstm":
            x = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        z, _ = self.rnn(x)
        return self.out(self.drop(z[:, -1]))


def fit_external(arch, md, splits, hp, fixed, ocfg, seed, device):
    """Validation-selected fit with distinct component and single-scale targets."""
    from ..models.iesf_net import restore
    from ..training.trainer import iesf_loss
    from ..data.dataset import _safe_std
    set_seed(int(seed))
    L = int(hp["lookback"])
    if not 0 < L <= md.partition.reserve:
        raise ValueError("External lookback exceeds reserved history")
    single_scale = arch == "mm_itransformer"
    close = np.asarray(md["close"], dtype=np.float64)
    if single_scale:
        # Do not call md.stats() or md.tensors(): both access the CEEMDAN archive.
        # Match the train-only scaling and change target of WindowData, without R.
        X = np.asarray(md["X_raw"])
        X_train = X[:md.partition.train_end]
        f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)
        data = {"X_std": f32((X - X_train.mean(0)) / _safe_std(X_train))}
        for key in ("sem", "csi", "doc_avail"):
            data[key] = f32(md[key])
        train_ix = md.partition.targets("train")
        dy = close[train_ix] - close[train_ix - 1]
        dy_mean, dy_std = float(dy.mean()), float(_safe_std(dy))
        train_target = torch.zeros(len(close), dtype=torch.float32, device=device)
        train_target[torch.as_tensor(train_ix, dtype=torch.long, device=device)] = f32((dy - dy_mean) / dy_std)
    else:
        data = md.tensors(device)
    model = ExternalComponentBench(arch, L, int(hp["width"]), float(hp["dropout"]),
                                   sem_dim=md.arrays.get("sem", np.empty((0, 768))).shape[1],
                                   csi_dim=md.arrays.get("csi", np.empty((0, 8))).shape[1],
                                   n_heads=int(fixed.get("n_heads", 2)), ff_dim=int(fixed.get("ff_dim", 128))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"]),
                            betas=tuple(ocfg["betas"]), eps=float(ocfg["eps"]))
    tr = torch.as_tensor(splits["train"], dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(int(seed))
    bs = int(hp["batch_size"])
    best, best_state, wait = float("inf"), None, 0
    @torch.no_grad()
    def pred(split):
        model.eval()
        ix = splits[split]
        parts = []
        bs_eval = int(ocfg.get("eval_batch_size", 256))
        if len(ix) == 0:
            return np.empty(0, dtype=np.float64)
        for start in range(0, len(ix), bs_eval):
            b = torch.as_tensor(ix[start:start + bs_eval], dtype=torch.long, device=device)
            r = model(data, b)
            if single_scale:
                # One-step change restoration, identical to the numerical benchmarks.
                d_hat = r.double().cpu().numpy()
                parts.append(close[ix[start:start + bs_eval] - 1] + dy_mean + dy_std * d_hat)
            else:
                comp = restore(r, data, b, anchor=False)
                parts.append(comp.double().cpu().numpy().sum(axis=1))
        return np.concatenate(parts, axis=0)
    for epoch in range(int(ocfg["max_epochs"])):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen).to(device)]
        for b in perm.split(bs):
            r = model(data, b)
            if single_scale:
                loss = nn.functional.mse_loss(r, train_target[b])
            else:
                loss = iesf_loss(r, data, b, float(fixed.get("eta", 0.01)), anchor=False)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(ocfg["clip_norm"]))
            opt.step()
        val = float(np.sqrt(np.mean((pred("val") - close[splits["val"]]) ** 2)))
        if not np.isfinite(val):
            break
        if val < best - float(ocfg["min_delta"]):
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= int(ocfg["patience"]):
                break
    if best_state is None:
        raise RuntimeError("External baseline did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)
    return {s: pred(s) for s in splits}, sum(p.numel() for p in model.parameters() if p.requires_grad)
