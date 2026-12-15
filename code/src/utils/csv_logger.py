import csv
import os
from datetime import datetime

# hyperparameters copied from args into every row
ARG_COLUMNS = [
    'desc', 'dataset', 'model', 'llm_layers',
    'time_token', 'use_anchor_spa', 'anchor_loss_weight', 'ablation_drop_token',
    'node_emb_dim', 't_dim', 'token_dim', 'sag_dim', 'sag_tokens', 'trunc_k', 'dropout',
    'sample_len', 'predict_len', 'train_ratio', 'val_ratio',
    'spa_clusters', 'spa_stride', 'spa_emb_dim',
    'lr', 'weight_decay', 'batch_size', 'epoch', 'patience',
]


def log_result_to_csv(args, mae, rmse, mape, total_params, total_trainable_params,
                      seed=None, avg_train_time=None, log_dir=None, csv_path=None):
    """Appends one row per run to <log_root>/experiment_results.csv."""
    if csv_path is None:
        csv_path = os.path.join(args.log_root, 'experiment_results.csv')
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)

    row = {'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'seed': seed}
    row.update({k: getattr(args, k, '') for k in ARG_COLUMNS})
    row.update({
        'mae': f"{float(mae):.4f}",
        'rmse': f"{float(rmse):.4f}",
        'mape_pct': f"{float(mape) * 100:.4f}",
        'total_params': total_params,
        'trainable_params': total_trainable_params,
        'avg_train_time_s': f"{avg_train_time:.2f}" if avg_train_time is not None else '',
        'log_dir': log_dir or '',
    })

    new_file = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return csv_path
