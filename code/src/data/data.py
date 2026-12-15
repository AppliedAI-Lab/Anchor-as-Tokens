import os

import torch
import torch.utils.data

from data.data_provider import PEMSFLOWProvider, SpeedProvider, BasicDataset
from data.scaler import StandardScaler

data_dict = {
    'PEMS03FLOW': PEMSFLOWProvider,
    'PEMS04FLOW': PEMSFLOWProvider,
    'PEMS07FLOW': PEMSFLOWProvider,
    'PEMS08FLOW': PEMSFLOWProvider,
    # speed datasets (7:1:2 split, run with --mask_zero); the adjacency matrix is read from the npz
    'PEMS-BAY': SpeedProvider,
    'METR-LA': SpeedProvider,
}

_SPLIT_FIELDS = ('history', 'target', 'spa_idx', 'timestamp')


def data_loader(dataset, batch_size, shuffle=True, drop_last=True):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                       shuffle=shuffle, drop_last=drop_last)


def cache_filename(dataset, sample_len, predict_len, train_ratio, val_ratio, input_dim, spa_cfg):
    """The cache key must encode everything that changes the cached content."""
    parts = [
        dataset,
        f"h{sample_len}p{predict_len}",
        f"tr{train_ratio}va{val_ratio}",
        f"in{input_dim}",
        f"K{spa_cfg['n_clusters']}s{spa_cfg['stride']}tcn",
        f"forecastd{spa_cfg['emb_dim']}",
    ]
    if spa_cfg['enc_epochs'] != 20:
        parts.append(f"ep{spa_cfg['enc_epochs']}")
    if spa_cfg['seed'] != 42:
        parts.append(f"seed{spa_cfg['seed']}")
    if spa_cfg.get('fill_missing', False):
        parts.append("ffill")
    return "_".join(parts) + "_datasets.pt"


def load_data(dataset, batch_size, sample_len, output_len, window_size, input_dim, output_dim,
              train_ratio, val_ratio, data_path, adj_path, spa_cfg,
              force_rebuild=False, log=print):
    """Builds (or loads from cache) the three splits together with the spatial-anchor database.

    The cache `<key>_datasets.pt` is written next to the data file.
    """
    data_dir = os.path.dirname(os.path.abspath(data_path))
    saved_path = os.path.join(data_dir, cache_filename(
        dataset, sample_len, output_len, train_ratio, val_ratio, input_dim, spa_cfg))
    dataprovider = data_dict[dataset](data_path, adj_path, dataset)

    if os.path.exists(saved_path) and not force_rebuild:
        log(f"[load_data] Loading cached data from: {saved_path}")
        saved = torch.load(saved_path, weights_only=False)

        spa_values = saved['spa_values'].cuda()
        spa_hist_slice = slice(*saved['spa_hist_slice'])
        spa_tgt_slice = slice(*saved['spa_tgt_slice'])

        def rebuild(key):
            d = saved[key]
            return BasicDataset(**{f: d[f].cuda() for f in _SPLIT_FIELDS},
                                spa_values=spa_values,
                                spa_hist_slice=spa_hist_slice, spa_tgt_slice=spa_tgt_slice)

        train_set = rebuild('train_dataset')
        val_set = rebuild('val_dataset')
        test_set = rebuild('test_dataset')

        mean = [torch.tensor(m) for m in saved['scaler_mean']]
        std = [torch.tensor(s) for s in saved['scaler_std']]
        scaler = StandardScaler(mean, std)
        dataprovider.scaler = scaler
        dataprovider.spa_db = saved.get('spa_db')

    else:
        log("[load_data] Building datasets and the spatial-anchor database (this may take a while)...")
        train_set, val_set, test_set = dataprovider.getdataset(
            sample_len=sample_len, output_len=output_len, window_size=window_size,
            input_dim=input_dim, output_dim=output_dim,
            train_ratio=train_ratio, val_ratio=val_ratio, spa_cfg=spa_cfg, log=log)

        scaler = dataprovider.scaler
        dump = lambda s: {f: getattr(s, f).cpu() for f in _SPLIT_FIELDS}
        saved = {
            'train_dataset': dump(train_set),
            'val_dataset': dump(val_set),
            'test_dataset': dump(test_set),
            'spa_values': train_set.spa_values.cpu(),
            'spa_hist_slice': (train_set.spa_hist_slice.start, train_set.spa_hist_slice.stop),
            'spa_tgt_slice': (train_set.spa_tgt_slice.start, train_set.spa_tgt_slice.stop),
            'spa_db': dataprovider.spa_db,
            'scaler_mean': [m.item() if hasattr(m, 'item') else m for m in scaler.mean],
            'scaler_std': [s.item() if hasattr(s, 'item') else s for s in scaler.std],
        }
        log(f"[load_data] Saving cache to: {saved_path}")
        torch.save(saved, saved_path)

    train_loader = data_loader(train_set, batch_size=batch_size)
    val_loader = data_loader(val_set, batch_size=batch_size)
    test_loader = data_loader(test_set, batch_size=batch_size, shuffle=False, drop_last=False)

    adj_mx, distance_mx = dataprovider.getadj()

    return train_loader, val_loader, test_loader, scaler, dataprovider.node_num, adj_mx, distance_mx
