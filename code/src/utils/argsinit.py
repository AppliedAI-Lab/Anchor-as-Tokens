import argparse


def AddDataArgs(parser):
    parser.add_argument("--dataset", type=str, default="PEMS08FLOW",
                        help="PEMS03FLOW | PEMS04FLOW | PEMS07FLOW | PEMS08FLOW | PEMS-BAY | METR-LA")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--adj_filename", default=None, type=str)
    parser.add_argument("--sample_len", default=12, type=int, help="input length T_h")
    parser.add_argument("--predict_len", default=12, type=int, help="forecast horizon T_f")
    parser.add_argument("--train_ratio", default=0.6, type=float)
    parser.add_argument("--val_ratio", default=0.2, type=float,
                        help="the test set is always the last 20%% of the series")
    parser.add_argument("--input_dim", default=1, type=int)
    parser.add_argument("--output_dim", default=1, type=int)
    parser.add_argument("--steps_per_day", default=288, type=int,
                        help="time slots per day (288 for 5-minute data)")
    parser.add_argument("--fill_missing", action="store_true",
                        help="forward-fill zeros (missing values) on the input side; targets stay raw. "
                             "Used for the speed datasets.")


def AddSpatialAnchorArgs(parser):
    """Offline spatial-anchor database (paper Sec. IV-B, Appendix D). All of these are part of the cache key."""
    parser.add_argument("--spa_clusters", default=64, type=int, help="number of anchor clusters K_s")
    parser.add_argument("--spa_stride", default=12, type=int,
                        help="stride used to cut the training split into (T_h + T_f) segments")
    parser.add_argument("--spa_emb_dim", default=32, type=int, help="TCN embedding dimension")
    parser.add_argument("--spa_enc_epochs", default=20, type=int, help="TCN pretraining epochs")
    parser.add_argument("--spa_seed", default=42, type=int, help="seed of TCN pretraining and k-means")


def AddModelArgs(parser):
    parser.add_argument("--model", default="gpt2", type=str, choices=["gpt2", "transformer"],
                        help="gpt2: frozen pretrained GPT-2 (ST-AaT). "
                             "transformer: trainable 3-layer Transformer (ablation).")
    parser.add_argument("--llm_path", default="gpt2", type=str,
                        help="local directory or Hugging Face id of the GPT-2 checkpoint")
    parser.add_argument("--llm_layers", default=3, type=int)
    parser.add_argument("--causal", default=0, type=int, help="causal mask for --model transformer")
    parser.add_argument("--drop_wte", default=1, type=int,
                        help="replace the unused GPT-2 token-embedding table by Identity")

    parser.add_argument("--node_embedding", action="store_true", help="use the Laplacian node embedding E_N")
    parser.add_argument("--time_token", action="store_true",
                        help="use the Multi-factor Temporal Tokenizer (omit for the 'w/o MFTT' ablation)")
    parser.add_argument("--ablation_drop_token", type=int, default=-1,
                        help="zero one MFTT token: 0=trend 1=season 2=residual 3=grad 4=stats 5=attn (-1 = keep all)")

    parser.add_argument("--dropout", default=0.05, type=float)
    parser.add_argument("--trunc_k", default=64, type=int, help="number of Laplacian eigenvectors K_e")
    parser.add_argument("--t_dim", default=64, type=int, help="time-embedding dimension d_t")
    parser.add_argument("--node_emb_dim", default=64, type=int, help="node-embedding dimension d_n")
    parser.add_argument("--token_dim", default=256, type=int, help="width of the temporal/spatial tokens")
    parser.add_argument("--sag_dim", default=256, type=int, help="hidden dimension of token compression")
    parser.add_argument("--sag_tokens", default=128, type=int, help="number of compressed tokens M")

    parser.add_argument("--use_anchor_spa", action="store_true",
                        help="feed the retrieved spatial-anchor stream (omit for the 'w/o Spatial Anchor' ablation)")
    parser.add_argument("--anchor_loss_weight", default=0.05, type=float,
                        help="lambda_anc of the Spatial Anchor Loss (Eq. 22); 0 = 'w/o Spatial Anchor Loss'")


def AddTrainArgs(parser):
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--lr_factor", default=0.1, type=float, help="ReduceLROnPlateau factor")
    parser.add_argument("--lr_patience", default=10, type=int, help="ReduceLROnPlateau patience")
    parser.add_argument("--min_lr", default=1e-6, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--epoch", default=500, type=int)
    parser.add_argument("--val_epoch", default=1, type=int)
    parser.add_argument("--test_epoch", default=5, type=int)
    parser.add_argument("--patience", default=50, type=int, help="early-stopping patience (validations)")
    parser.add_argument("--mask_zero", action="store_true",
                        help="ignore target == 0 in L_pred, MAE and RMSE (speed datasets)")
    parser.add_argument("--seed", default=None, type=int, help="random seed (random if omitted, and logged)")


def InitArgs(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--desc", default='ST-AaT', type=str, help="run name")
    parser.add_argument("--log_root", default='../logs', type=str, help="log root directory")
    parser.add_argument("--from_pretrained_model", default=None, type=str)
    parser.add_argument("--zero_shot", action="store_true", help="evaluate --from_pretrained_model without training")
    parser.add_argument("--save_result", action="store_true", help="save test predictions to test.npz")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")

    AddDataArgs(parser)
    AddSpatialAnchorArgs(parser)
    AddModelArgs(parser)
    AddTrainArgs(parser)

    return parser.parse_args(argv)


def spa_cfg_from_args(args):
    """Spatial-anchor settings passed to the data layer."""
    return {
        'n_clusters': args.spa_clusters,
        'stride': args.spa_stride,
        'emb_dim': args.spa_emb_dim,
        'enc_epochs': args.spa_enc_epochs,
        'seed': args.spa_seed,
        'dropout': 0.1,
        'fill_missing': args.fill_missing,
    }
