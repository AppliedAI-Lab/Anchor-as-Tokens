"""Phase 1 (optional): build the window cache and the spatial-anchor database, then exit.

`main.py` builds the same cache on demand, so this script only lets you prepare the data
(e.g. for several datasets) without starting a training run. Add --force to rebuild.

    cd code/src
    python build_data.py --dataset PEMS08FLOW \
        --data_path ../../data/traffic/PEMS08/PEMS08.npz \
        --adj_filename ../../data/traffic/PEMS08/PEMS08.csv \
        --train_ratio 0.6 --val_ratio 0.2 --spa_clusters 64
"""

import sys

from data.data import load_data, cache_filename
from utils.argsinit import InitArgs, spa_cfg_from_args


def main():
    force = '--force' in sys.argv
    args = InitArgs([a for a in sys.argv[1:] if a != '--force'])

    output_len = args.predict_len
    window_size = args.sample_len + args.predict_len
    spa_cfg = spa_cfg_from_args(args)

    print(f"dataset {args.dataset}  Th/Tf {args.sample_len}/{args.predict_len}  "
          f"K={spa_cfg['n_clusters']} stride={spa_cfg['stride']} emb_dim={spa_cfg['emb_dim']}")
    print("cache file:", cache_filename(args.dataset, args.sample_len, output_len,
                                        args.train_ratio, args.val_ratio, args.input_dim, spa_cfg))

    train_loader, val_loader, test_loader, scaler, node_num, _, _ = load_data(
        dataset=args.dataset, batch_size=args.batch_size,
        sample_len=args.sample_len, output_len=output_len, window_size=window_size,
        input_dim=args.input_dim, output_dim=args.output_dim,
        train_ratio=args.train_ratio, val_ratio=args.val_ratio,
        data_path=args.data_path, adj_path=args.adj_filename,
        spa_cfg=spa_cfg, force_rebuild=force)

    tr = train_loader.dataset
    counts = (tr.spa_idx.long().flatten().bincount(minlength=tr.spa_values.shape[0]))
    print(f"nodes={node_num}  windows train/val/test = "
          f"{len(tr)}/{len(val_loader.dataset)}/{len(test_loader.dataset)}")
    print(f"clusters used by training windows: {(counts > 0).sum().item()}/{tr.spa_values.shape[0]}")


if __name__ == '__main__':
    main()
