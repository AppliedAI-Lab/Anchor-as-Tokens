"""Spatial-anchor database (paper Sec. IV-B, Appendix D).

Offline, from the *scaled training split only*:
  1. cut the series into length-(Th + Tf) segments with stride `stride`, and treat every
     (segment, node) pair as one sample  S_{i,n} = [H_{i,n} || F_{i,n}]          (Eq. 9)
  2. pretrain a small causal TCN encoder f_phi on H -> F forecasting (MSE), keep the
     checkpoint with the lowest internal-validation MSE, discard the linear head
  3. K-means (k-means++ init, pure torch) on the embeddings e_{i,n} = f_phi(H_{i,n})  (Eq. 10)
  4. prototype of cluster k = mean of the complete segments in it                  (Eq. 11)

At use time every (window, node) history is embedded by the same frozen encoder and
assigned to its nearest centroid (Eq. 12); the prototype is split into the history anchor
A^h_spa (model input) and the future anchor A^f_spa (used only by the anchor loss).

Prototypes are stored as absolute values in the same scaled space as the input.
The TCN lives only here: it contributes no parameters to the forecasting model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


# --------------------------------------------------------------------------- #
# TCN encoder
# --------------------------------------------------------------------------- #

class Chomp1d(nn.Module):
    """Removes the right padding so that Conv1d becomes causal."""

    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[..., :-self.chomp_size]


class TCNBlock(nn.Module):
    """Two dilated causal convolutions + residual connection."""

    def __init__(self, c_in, c_out, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(c_in, c_out, kernel_size, padding=pad, dilation=dilation)),
            Chomp1d(pad), nn.GELU(), nn.Dropout(dropout),
            weight_norm(nn.Conv1d(c_out, c_out, kernel_size, padding=pad, dilation=dilation)),
            Chomp1d(pad), nn.GELU(), nn.Dropout(dropout),
        )
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None

    def forward(self, x):
        res = x if self.down is None else self.down(x)
        return F.gelu(self.net(x) + res)


def default_dilations(sample_len, kernel_size=3, hidden_blocks_max=6):
    """Dilations 1, 2, 4, ... until the receptive field covers `sample_len`.

    Receptive field of n blocks (2 convs each) = 1 + 2 * (k - 1) * sum(dilations).
    """
    dilations, rf = [], 1
    d = 1
    while rf < sample_len and len(dilations) < hidden_blocks_max:
        dilations.append(d)
        rf += 2 * (kernel_size - 1) * d
        d *= 2
    return tuple(dilations) if dilations else (1,)


class TCNEncoder(nn.Module):
    """(B, T, F) -> (B, emb_dim), read at the last time step (its receptive field spans the window)."""

    def __init__(self, features, emb_dim, sample_len, hidden=32, kernel_size=3,
                 dilations=None, dropout=0.1):
        super().__init__()
        if dilations is None:
            dilations = default_dilations(sample_len, kernel_size)
        blocks, c_in = [], features
        for d in dilations:
            blocks.append(TCNBlock(c_in, hidden, kernel_size, d, dropout))
            c_in = hidden
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, emb_dim)
        self.emb_dim = emb_dim
        self.dilations = tuple(dilations)
        self.receptive_field = 1 + 2 * (kernel_size - 1) * sum(dilations)

    def forward(self, x):
        h = self.blocks(x.transpose(1, 2))   # (B, hidden, T)
        return self.head(h[:, :, -1])        # (B, emb_dim)


# --------------------------------------------------------------------------- #
# Encoder pretraining (Appendix D, Eq. 27)
# --------------------------------------------------------------------------- #

def train_encoder(hist, fut, features, sample_len, predict_len, emb_dim,
                  epochs=20, lr=1e-3, batch_size=4096, dropout=0.1, seed=42,
                  val_frac=0.05, log=print):
    """Pretrain the TCN encoder on H -> F forecasting; returns the frozen encoder (eval mode).

    5% of the training segments are held out as an internal validation subset; the
    checkpoint with the lowest validation MSE is kept and the linear head is discarded.
    """
    device = hist.device
    n = hist.shape[0]

    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)

    encoder = TCNEncoder(features, emb_dim, sample_len, dropout=dropout).to(device)
    head = nn.Linear(emb_dim, predict_len * features).to(device)

    n_params = sum(p.numel() for p in encoder.parameters())
    log(f"[spa] TCNEncoder: dilations={encoder.dilations} "
        f"receptive_field={encoder.receptive_field} (>= h={sample_len}) params={n_params:,}")

    perm = torch.randperm(n, generator=gen).to(device)
    n_val = max(1, int(n * val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    optim = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=lr)
    best_val, best_state = float('inf'), None

    for ep in range(epochs):
        encoder.train(); head.train()
        order = train_idx[torch.randperm(train_idx.numel(), generator=gen).to(device)]
        tot, cnt = 0.0, 0
        for s in range(0, order.numel(), batch_size):
            idx = order[s:s + batch_size]
            pred = head(encoder(hist[idx])).view(-1, predict_len, features)
            loss = F.mse_loss(pred, fut[idx])
            optim.zero_grad(); loss.backward(); optim.step()
            tot += loss.item() * idx.numel(); cnt += idx.numel()
        train_mse = tot / max(cnt, 1)

        encoder.eval(); head.eval()
        with torch.no_grad():
            vt, vc = 0.0, 0
            for s in range(0, val_idx.numel(), batch_size):
                idx = val_idx[s:s + batch_size]
                pred = head(encoder(hist[idx])).view(-1, predict_len, features)
                vt += F.mse_loss(pred, fut[idx]).item() * idx.numel(); vc += idx.numel()
            val_mse = vt / max(vc, 1)

        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().clone() for k, v in encoder.state_dict().items()}

        log(f"[spa] encoder epoch {ep:>3d}  train_mse={train_mse:.5f}  val_mse={val_mse:.5f}")

    if best_state is not None:
        encoder.load_state_dict(best_state)
    encoder.eval()
    log(f"[spa] encoder done, best val_mse={best_val:.5f}")
    return encoder


# --------------------------------------------------------------------------- #
# K-means (pure torch, runs on GPU)
# --------------------------------------------------------------------------- #

def _sqdist(A, B):
    """(n, d), (m, d) -> (n, m) squared L2 distances."""
    return (A.pow(2).sum(1, keepdim=True) - 2.0 * A @ B.t() + B.pow(2).sum(1).unsqueeze(0)).clamp_(min=0)


def _min_sqdist(X, C, chunk=8192):
    """(min squared distance, argmin), computed in chunks to bound memory."""
    dists, labels = [], []
    for s in range(0, X.shape[0], chunk):
        d, i = _sqdist(X[s:s + chunk], C).min(dim=1)
        dists.append(d); labels.append(i)
    return torch.cat(dists), torch.cat(labels)


def _kmeanspp_init(X, K, gen, chunk=8192):
    n = X.shape[0]
    first = torch.randint(n, (1,), generator=gen).item()
    centers = [X[first]]
    closest, _ = _min_sqdist(X, X[first].unsqueeze(0), chunk)
    for _ in range(K - 1):
        w = closest.clamp(min=0).double()
        if not torch.isfinite(w).all() or w.sum() <= 0:
            pick = torch.randint(n, (1,), generator=gen).item()
        else:
            pick = torch.multinomial(w.cpu() / w.cpu().sum(), 1, generator=gen).item()
        centers.append(X[pick])
        d, _ = _min_sqdist(X, X[pick].unsqueeze(0), chunk)
        closest = torch.minimum(closest, d)
    return torch.stack(centers)


def kmeans_torch(X, K, iters=100, seed=42, tol=1e-5, chunk=8192, log=print):
    """K-means++ initialisation + Lloyd iterations. Returns (centroids, labels, inertia)."""
    n, d = X.shape
    if K > n:
        raise ValueError(f"spa_clusters={K} is larger than the number of samples {n}")

    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)

    C = _kmeanspp_init(X, K, gen, chunk).clone()

    labels = torch.zeros(n, dtype=torch.long, device=X.device)
    inertia = float('inf')
    for it in range(iters):
        dist2, labels = _min_sqdist(X, C, chunk)
        inertia = dist2.sum().item()

        sums = torch.zeros_like(C)
        counts = torch.zeros(K, device=X.device)
        sums.index_add_(0, labels, X)
        counts.index_add_(0, labels, torch.ones(n, device=X.device))

        empty = counts == 0
        new_C = sums / counts.clamp(min=1).unsqueeze(1)
        if empty.any():
            # re-seed empty clusters at the points farthest from their centroid
            far = dist2.topk(int(empty.sum().item())).indices
            new_C[empty] = X[far]

        shift = (new_C - C).pow(2).sum(1).max().sqrt().item()
        C = new_C
        if shift < tol:
            log(f"[spa] k-means converged at iteration {it} (shift={shift:.2e}) inertia={inertia:.4f}")
            break
    else:
        log(f"[spa] k-means ran all {iters} iterations, inertia={inertia:.4f}")

    dist2, labels = _min_sqdist(X, C, chunk)
    return C, labels, dist2.sum().item()


# --------------------------------------------------------------------------- #
# Database construction
# --------------------------------------------------------------------------- #

@torch.no_grad()
def embed_queries(hist, encoder, batch_size=8192):
    """(n, Th, F) -> (n, emb_dim) keys from the frozen TCN encoder."""
    encoder.eval()
    out = []
    for s in range(0, hist.shape[0], batch_size):
        out.append(encoder(hist[s:s + batch_size]))
    return torch.cat(out, dim=0)


def make_chunks(train_scaled, sample_len, predict_len, stride):
    """(T, N, F) -> (M * N, Th + Tf, F): sliding windows with step `stride`, one sample per node."""
    T, N, Fdim = train_scaled.shape
    L = sample_len + predict_len
    if T < L:
        raise ValueError(f"training split too short ({T}) for segment length {L}")
    starts = list(range(0, T - L + 1, stride))
    if starts[-1] != T - L:
        starts.append(T - L)
    win = torch.stack([train_scaled[s:s + L] for s in starts], dim=0)              # (M, L, N, F)
    chunks = win.permute(0, 2, 1, 3).reshape(len(starts) * N, L, Fdim).contiguous()
    return chunks, len(starts)


def build_spatial_db(train_scaled, sample_len, predict_len, stride, n_clusters,
                     emb_dim=32, enc_epochs=20, enc_lr=1e-3, dropout=0.1, seed=42,
                     kmeans_iters=100, log=print):
    """Builds the spatial-anchor database from the scaled training split (T_train, N, F)."""
    device = train_scaled.device
    features = train_scaled.shape[-1]
    L = sample_len + predict_len

    chunks, n_windows = make_chunks(train_scaled, sample_len, predict_len, stride)
    hist = chunks[:, :sample_len].contiguous()
    fut = chunks[:, sample_len:].contiguous()
    log(f"[spa] segments: {n_windows} windows x {train_scaled.shape[1]} nodes "
        f"= {chunks.shape[0]:,} samples, L={L}, stride={stride}")

    encoder = train_encoder(
        hist, fut, features=features, sample_len=sample_len, predict_len=predict_len,
        emb_dim=emb_dim, epochs=enc_epochs, lr=enc_lr, dropout=dropout, seed=seed, log=log,
    )

    keys = embed_queries(hist, encoder).float()
    centroids, labels, inertia = kmeans_torch(keys, n_clusters, iters=kmeans_iters, seed=seed, log=log)

    counts = torch.zeros(n_clusters, device=device)
    counts.index_add_(0, labels, torch.ones(labels.numel(), device=device))

    # prototype P_k = mean of the complete (Th + Tf) segments in cluster k   (Eq. 11)
    values = torch.zeros(n_clusters, L, features, device=device)
    values.index_add_(0, labels, chunks)
    values = values / counts.clamp(min=1).view(-1, 1, 1)

    nz = counts[counts > 0]
    log(f"[spa] cluster sizes: min={int(nz.min())} median={int(nz.median())} "
        f"max={int(nz.max())} empty={int((counts == 0).sum())}/{n_clusters}")

    return {
        'centroids': centroids.detach().cpu(),
        'values': values.detach().cpu(),
        'counts': counts.detach().cpu(),
        'encoder_state': {k: v.cpu() for k, v in encoder.state_dict().items()},
        'meta': {
            'sample_len': sample_len, 'predict_len': predict_len, 'stride': stride,
            'n_clusters': n_clusters, 'emb_dim': emb_dim, 'features': features, 'seed': seed,
            'n_windows': n_windows, 'n_samples': int(chunks.shape[0]), 'inertia': inertia,
        },
    }


def load_encoder(db, device):
    """Rebuilds the frozen TCN encoder stored in the database."""
    meta = db['meta']
    enc = TCNEncoder(meta['features'], meta['emb_dim'], meta['sample_len']).to(device)
    enc.load_state_dict({k: v.to(device) for k, v in db['encoder_state'].items()})
    enc.eval()
    return enc


# --------------------------------------------------------------------------- #
# Retrieval (Eq. 12)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def assign_clusters(hist_windows, db, encoder=None, chunk=8192):
    """Nearest-centroid assignment for every (window, node).

    hist_windows: (W, Th, N, F), already scaled.  Returns cluster indices (W, N) int16.
    """
    device = hist_windows.device
    W, h, N, Fdim = hist_windows.shape
    if encoder is None:
        encoder = load_encoder(db, device)

    flat = hist_windows.permute(0, 2, 1, 3).reshape(W * N, h, Fdim).contiguous()
    keys = embed_queries(flat, encoder).float()
    centroids = db['centroids'].to(device).float()

    _, labels = _min_sqdist(keys, centroids, chunk)
    return labels.view(W, N).to(torch.int16)
