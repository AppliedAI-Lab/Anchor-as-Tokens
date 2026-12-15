import numpy as np
import pandas as pd
import torch
import torch.utils.data

from data.scaler import StandardScaler
from data.spatial_anchor import build_spatial_db, assign_clusters, load_encoder
from utils.utils import get_adjacency_matrix

# The test set is always the last TEST_FRAC of the series and the validation set is the
# `val_ratio` block right before it; the training set starts at the beginning.
TEST_FRAC = 0.2


def generate_sample_by_sliding_window(data, sample_len, step=1):
    sample = []
    for i in range(0, data.shape[0] - sample_len, step):
        sample.append(torch.unsqueeze(data[i:i + sample_len], 0))

    if (data.shape[0] - sample_len) % step != 0:
        sample.append(torch.unsqueeze(data[-sample_len:], 0))

    return torch.concat(sample, dim=0)


def ffill_zeros(data):
    """Forward-fills zeros along time (dim 0), per node/channel. Leading zeros are kept."""
    T = data.shape[0]
    t = torch.arange(T, device=data.device).view(-1, *([1] * (data.dim() - 1))).expand_as(data)
    idx = torch.where(data != 0, t, torch.zeros_like(t))
    idx = torch.cummax(idx, dim=0).values
    return torch.gather(data, 0, idx)


class BasicDataset(torch.utils.data.Dataset):
    """One sample:

    - history   (Th, N, input_dim)   X^c, scaled
    - target    (Tf, N, output_dim)  Y, kept RAW (the prediction is inverse-transformed before L1)
    - spa_hist  (Th, N, input_dim)   A^h_spa, scaled
    - spa_tgt   (Tf, N, input_dim)   A^f_spa, scaled (used only by the anchor loss)
    - timestamp (Th + Tf, 5)         [month, day, weekday, hour, minute]

    The anchors are materialised lazily from the per-(window, node) cluster index `spa_idx`
    and the shared prototype table `spa_values` (K, Th + Tf, F).
    """

    def __init__(self, history, target, spa_idx, spa_values, spa_hist_slice, spa_tgt_slice,
                 timestamp) -> None:
        self.history = history
        self.target = target
        self.spa_idx = spa_idx                  # (W, N) int16
        self.spa_values = spa_values            # (K, L, F), one shared copy on the GPU
        self.spa_hist_slice = spa_hist_slice
        self.spa_tgt_slice = spa_tgt_slice
        self.timestamp = timestamp

    def __len__(self):
        return self.history.shape[0]

    def __getitem__(self, index):
        v = self.spa_values[self.spa_idx[index].long()]           # (N, L, F)
        spa_hist = v[:, self.spa_hist_slice].permute(1, 0, 2)     # (Th, N, F)
        spa_tgt = v[:, self.spa_tgt_slice].permute(1, 0, 2)       # (Tf, N, F)
        return self.history[index], self.target[index], spa_hist, spa_tgt, self.timestamp[index]


class DataProvider():
    node_num: int
    features: int
    data: torch.Tensor       # (T, node_num, features)
    timestamp: torch.Tensor  # (T, 5)

    def __init__(self, data_path, adj_path, dataset) -> None:
        self.dataset = dataset
        self.data, self.node_num, self.features, \
            self.adj_mx, self.distance_mx, \
            self.timestamp = self.read_data(data_path, adj_path)

    def getdataset(self, sample_len, output_len, window_size, input_dim, output_dim,
                   train_ratio, val_ratio, spa_cfg, log=print):

        self.data = self.data.float().cuda()
        self.timestamp = self.timestamp.cuda()

        all_len = self.data.shape[0]
        train_len = int(all_len * train_ratio)
        test_len = int(all_len * TEST_FRAC)
        val_len = int(all_len * val_ratio)

        test_range = [all_len - test_len, all_len]
        val_range = [test_range[0] - val_len, test_range[0]]
        train_range = [0, train_len]

        if train_range[1] > val_range[0]:
            raise ValueError(
                f"train overlaps val: train_len={train_len} > val_start={val_range[0]} "
                f"(train_ratio + val_ratio must be <= {1 - TEST_FRAC}).")

        # --fill_missing: inputs (history, scaler, anchor DB) are forward-filled, targets stay raw
        in_data = ffill_zeros(self.data) if spa_cfg.get('fill_missing', False) else self.data
        if in_data is not self.data:
            log(f"[fill_missing] forward-filled {(self.data == 0).float().mean().item():.2%} zero entries on the input side")
        train_data = in_data[train_range[0]:train_range[1]]

        # ===== scaler: fitted on the training split only =====
        dim = train_data.shape[-1]
        mean = [train_data[..., i:i + 1].mean() for i in range(dim)]
        std = [train_data[..., i:i + 1].std() for i in range(dim)]
        self.scaler = StandardScaler(mean, std)

        def split_windows(rng):
            d = self.data[rng[0]:rng[1]]
            d_in = in_data[rng[0]:rng[1]]
            te = self.timestamp[rng[0]:rng[1]]

            s_d = generate_sample_by_sliding_window(d, sample_len=window_size)
            s_in = s_d if d_in is d else generate_sample_by_sliding_window(d_in, sample_len=window_size)
            s_te = generate_sample_by_sliding_window(te, sample_len=window_size)

            x = self.scaler.transform(s_in[:, :sample_len, ..., :input_dim])
            y = s_d[:, -output_len:, ..., :output_dim]                      # RAW
            return x, y, s_te

        train_x, train_y, train_te = split_windows(train_range)
        val_x, val_y, val_te = split_windows(val_range)
        test_x, test_y, test_te = split_windows(test_range)

        # ===== spatial-anchor database: built from the training split only =====
        train_scaled = self.scaler.transform(train_data[..., :input_dim])
        self.spa_db = build_spatial_db(
            train_scaled,
            sample_len=sample_len,
            predict_len=output_len,
            stride=spa_cfg['stride'],
            n_clusters=spa_cfg['n_clusters'],
            emb_dim=spa_cfg['emb_dim'],
            enc_epochs=spa_cfg['enc_epochs'],
            dropout=spa_cfg.get('dropout', 0.1),
            seed=spa_cfg['seed'],
            log=log,
        )
        self.spa_db['meta']['train_range'] = list(train_range)

        spa_values = self.spa_db['values'].cuda()          # (K, L, F_in)
        L = spa_values.shape[1]
        encoder = load_encoder(self.spa_db, spa_values.device)

        spa_hist_slice = slice(0, sample_len)
        spa_tgt_slice = slice(max(L - output_len, 0), L)

        mk = lambda x, y, te: BasicDataset(
            history=x, target=y, spa_idx=assign_clusters(x, self.spa_db, encoder),
            spa_values=spa_values, spa_hist_slice=spa_hist_slice, spa_tgt_slice=spa_tgt_slice,
            timestamp=te)

        return mk(train_x, train_y, train_te), mk(val_x, val_y, val_te), mk(test_x, test_y, test_te)

    def getadj(self):
        return self.adj_mx, self.distance_mx


def generatetimestamp(start, periods, freq):
    time = pd.date_range(start=start, periods=periods, freq=freq)

    month = np.reshape(time.month, (-1, 1))
    dayofmonth = np.reshape(time.day, (-1, 1))
    dayofweek = np.reshape(time.weekday, (-1, 1))
    hour = np.reshape(time.hour, (-1, 1))
    minute = np.reshape(time.minute, (-1, 1))

    timestamp = np.concatenate((month, dayofmonth, dayofweek, hour, minute), -1)
    return torch.tensor(timestamp)


timestampfun = {
    'PEMS08': lambda T: generatetimestamp(start='20160701 00:00:00', periods=T, freq='5min'),
    'PEMS07': lambda T: generatetimestamp(start='20170501 00:00:00', periods=T, freq='5min'),
    'PEMS04': lambda T: generatetimestamp(start='20180101 00:00:00', periods=T, freq='5min'),
    'PEMS03': lambda T: generatetimestamp(start='20180901 00:00:00', periods=T, freq='5min'),
}


class PEMSFLOWProvider(DataProvider):
    """PEMS03/04/07/08 flow: <name>.npz (key 'data', (T, N, F)) + <name>.csv edge list."""

    def read_data(self, data_path, adj_path=None):
        data = torch.from_numpy(np.load(data_path)['data'][..., :])
        T, node_num, features = data.shape

        id_filename = adj_path.replace('csv', 'txt') if 'PEMS03' in self.dataset else None
        adj_mx, distance_mx = get_adjacency_matrix(adj_path, node_num, id_filename)
        adj_mx = np.where(np.eye(node_num).astype('bool'), 1, adj_mx)

        timestamp = timestampfun[self.dataset[:6]](T)
        return data, node_num, features, adj_mx, distance_mx, timestamp


class SpeedProvider(DataProvider):
    """PEMS-BAY / METR-LA speed, built from the DCRNN h5 files. The npz holds
    data (T, N, 1), timestamp (T,) = minutes since epoch in local time, adj (N, N).

    - timestamps come from the real index (PEMS-BAY misses one hour at the 2017 DST switch)
    - adj_mx is binarised, symmetrised and given a unit diagonal (same convention as PEMS)
    - zeros mean missing data: run with --mask_zero (and --fill_missing on the input side)
    """

    def read_data(self, data_path, adj_path=None):
        z = np.load(data_path)
        data = torch.from_numpy(z['data'].astype(np.float32))
        T, node_num, features = data.shape

        w = z['adj'].astype(np.float32)
        adj_mx = ((w > 0) | (w.T > 0)).astype(np.float32)
        adj_mx = np.where(np.eye(node_num).astype('bool'), 1, adj_mx)
        distance_mx = np.maximum(w, w.T)

        time = pd.to_datetime(z['timestamp'].astype(np.int64), unit='m')
        timestamp = torch.tensor(np.stack([time.month, time.day, time.weekday,
                                           time.hour, time.minute], -1))
        return data, node_num, features, adj_mx, distance_mx, timestamp
