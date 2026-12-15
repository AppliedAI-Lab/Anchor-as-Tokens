import copy
import json
import os
import random
import string
import time

import numpy as np
import torch

from data.data import load_data
from logger import getlogger
from model.llm import GPT2, Transformer
from model.model import STAaT
from utils.argsinit import InitArgs, spa_cfg_from_args
from utils.csv_logger import log_result_to_csv
from utils.metrics import MAE_torch, RMSE_torch, MAPE_torch
from utils.utils import get_time_str, check_dir, draw_loss_line

random_str = lambda: ''.join(random.sample(string.ascii_letters + string.digits, 6))

MASK_EPS = 1e-4   # "non-zero" threshold for --mask_zero


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _prep_batch(batch):
    """(B, T, N, F) -> (B, N, T*F) for every tensor that enters the model."""
    history, target, spa_hist, spa_tgt, timestamp = batch
    B, T, N, F = history.shape
    flat = lambda t: t.permute(0, 2, 1, 3).contiguous().view(t.shape[0], t.shape[2], -1)
    return flat(history), flat(spa_hist), flat(spa_tgt), timestamp, target, B, N


def TrainEpoch(loader, model, optim, loss_fn, scaler, need_step: bool):
    model.train() if need_step else model.eval()

    loss_item, count = 0.0, 0
    epoch_start = time.time()

    for batch in loader:
        x, x_spa, y_spa, timestamp, target, B, N = _prep_batch(batch)

        with torch.set_grad_enabled(need_step):
            predict, other_loss = model(x, x_spa, y_spa, timestamp)

        predict = predict.view(B, N, -1, args.output_dim).permute(0, 2, 1, 3).contiguous()  # (B, T, N, F)
        predict = scaler.inverse_transform(predict)
        # the target is stored raw, so L_pred is an MAE in the original units
        loss = loss_fn(predict, target)

        # the reported train/val loss is the pure L_pred (comparable across loss settings)
        loss_item += loss.item()
        count += 1

        if need_step:
            optim.zero_grad()
            L = loss                      # L = L_pred + L_struc + L_anc
            for l in other_loss:
                L = L + l
            L.backward()
            optim.step()

    return loss_item / max(count, 1), time.time() - epoch_start


def TestEpoch(loader, model, scaler, save=False, final=False):
    with torch.no_grad():
        model.eval()
        targets, predicts = [], []

        for batch in loader:
            x, x_spa, y_spa, timestamp, target, B, N = _prep_batch(batch)
            predict, _ = model(x, x_spa, y_spa, timestamp)
            predict = predict.view(B, N, -1, args.output_dim).permute(0, 2, 1, 3).contiguous()
            targets.append(target.detach())
            predicts.append(predict.detach())

        targets = torch.concat(targets, dim=0)
        predicts = scaler.inverse_transform(torch.concat(predicts, dim=0))

        P, Y = predicts[:, -args.predict_len:], targets[:, -args.predict_len:]
        mv = MASK_EPS if args.mask_zero else None
        mae = MAE_torch(pred=P, true=Y, mask_value=mv)
        rmse = RMSE_torch(pred=P, true=Y, mask_value=mv)
        mape = MAPE_torch(pred=P, true=Y)

        if final:
            for h in range(P.shape[1]):
                m_ = MAE_torch(pred=P[:, h], true=Y[:, h], mask_value=mv).item()
                r_ = RMSE_torch(pred=P[:, h], true=Y[:, h], mask_value=mv).item()
                p_ = MAPE_torch(pred=P[:, h], true=Y[:, h]).item() * 100
                mylogger.info(f"Horizon {h + 1:>2d}  MAE {m_:.4f}  RMSE {r_:.4f}  MAPE {p_:.4f}%")

    if save:
        np.savez(os.path.join(LOG_DIR, 'test.npz'), targets=targets.cpu().numpy(), predicts=predicts.cpu().numpy())

    return mae, rmse, mape


def Train(args, model, scaler):
    max_epoch = 0 if args.zero_shot else args.epoch

    optim = torch.optim.AdamW([
        {'params': (p for name, p in model.named_parameters() if ('bias' not in name) and p.requires_grad),
         'weight_decay': args.weight_decay},
        {'params': (p for name, p in model.named_parameters() if ('bias' in name) and p.requires_grad)}
    ], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode='min', factor=args.lr_factor, patience=args.lr_patience, min_lr=args.min_lr)

    if args.mask_zero:
        # masked MAE: ignore target == 0, renormalised to keep the L1 scale
        def loss_fn(pred, true):
            m = (true > MASK_EPS).float()
            m = m / m.mean().clamp_min(1e-8)
            return (torch.abs(pred - true) * m).mean()
    else:
        loss_fn = torch.nn.L1Loss()

    best_loss = 1e9
    best_model = copy.deepcopy(model.grad_state_dict())
    patience_count = 0
    train_loss_line, val_loss_line = {'x': [], 'y': []}, {'x': [], 'y': []}
    train_times = []

    for epoch in range(max_epoch):
        train_loss, train_time = TrainEpoch(train_loader, model, optim, loss_fn, scaler, need_step=True)
        train_times.append(train_time)
        train_loss_line['x'].append(epoch)
        train_loss_line['y'].append(train_loss)
        mylogger.info(f"epoch {epoch} train_loss:{train_loss:.4f}  train_time:{train_time:.2f}s")

        if epoch % args.val_epoch == 0:
            val_loss, _ = TrainEpoch(val_loader, model, optim, loss_fn, scaler, need_step=False)
            val_loss_line['x'].append(epoch)
            val_loss_line['y'].append(val_loss)
            if wandb is not None:
                wandb.log({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

            if val_loss < best_loss:
                patience_count = 0
                best_loss = val_loss
                best_model = copy.deepcopy(model.grad_state_dict())
            else:
                patience_count += 1

            mylogger.info(f"[Validation] epoch {epoch} val_loss:{val_loss}")
            scheduler.step(val_loss)

        if epoch % args.test_epoch == 0:
            mae, rmse, mape = TestEpoch(test_loader, model, scaler)
            mylogger.info(f"[Test] epoch {epoch} mae:{mae} rmse:{rmse} mape:{mape}")

        mylogger.info(f"[Scheduler] epoch {epoch} lr:{optim.param_groups[0]['lr']}")

        if patience_count >= args.patience:
            mylogger.info('early stop')
            break

    # evaluate the checkpoint with the best validation loss
    model.load_state_dict(best_model, strict=False)
    mae, rmse, mape = TestEpoch(test_loader, model, scaler, save=args.save_result, final=True)
    mylogger.info(f"[Test] best model mae:{mae} rmse:{rmse} mape:{mape}")
    if wandb is not None:
        wandb.log({"test_mae": mae, "test_rmse": rmse, "test_mape": mape})

    if max_epoch:
        draw_loss_line(train_loss_line, val_loss_line, os.path.join(LOG_DIR, 'loss.png'))

    avg_train_time = sum(train_times) / len(train_times) if train_times else 0.0
    return mae, rmse, mape, avg_train_time


def getllm(args):
    if args.model == 'gpt2':
        return GPT2(args.llm_path, args.llm_layers, drop_wte=bool(args.drop_wte))
    if args.model == 'transformer':
        return Transformer(args.causal, args.llm_layers)
    raise ValueError(f"unsupported --model {args.model}")


if __name__ == '__main__':

    args = InitArgs()

    seed = args.seed if args.seed is not None else random.randint(0, 100000)
    set_seed(seed)

    wandb = None
    if args.wandb:
        import wandb   # credentials from `wandb login` or the WANDB_API_KEY environment variable
        wandb.init(project=f"ST-AaT_{args.dataset}", name=args.desc, config=vars(args))

    output_len = args.predict_len
    window_size = args.sample_len + args.predict_len

    basemodel = getllm(args)

    train_loader, val_loader, test_loader, scaler, node_num, adj_mx, distance_mx = load_data(
        dataset=args.dataset, batch_size=args.batch_size,
        sample_len=args.sample_len, output_len=output_len, window_size=window_size,
        input_dim=args.input_dim, output_dim=args.output_dim,
        train_ratio=args.train_ratio, val_ratio=args.val_ratio,
        data_path=args.data_path, adj_path=args.adj_filename,
        spa_cfg=spa_cfg_from_args(args))

    LOG_DIR = os.path.join(args.log_root, f'{get_time_str()}_{args.desc}_{random_str()}')
    check_dir(args.log_root, mkdir=True)
    check_dir(LOG_DIR, mkdir=True)
    mylogger = getlogger(os.path.join(LOG_DIR, 'experiments.log'))

    # sigma_Y in Eq. (22): std of the output channel(s) used by the scaler
    pred_scale = sum(float(s) for s in scaler.std[:args.output_dim]) / args.output_dim

    mylogger.info(args)
    mylogger.info(f'seed:{seed}  pred_scale(sigma_Y):{pred_scale:.4f}')

    model = STAaT(basemodel=basemodel, sample_len=args.sample_len, output_len=output_len,
                  input_dim=args.input_dim, output_dim=args.output_dim,
                  node_emb_dim=args.node_emb_dim,
                  sag_dim=args.sag_dim, sag_tokens=args.sag_tokens,
                  adj_mx=adj_mx, dis_mx=distance_mx,
                  use_node_embedding=args.node_embedding, use_time_token=args.time_token,
                  use_anchor_spa=args.use_anchor_spa,
                  anchor_loss_weight=args.anchor_loss_weight, pred_scale=pred_scale,
                  dropout=args.dropout, trunc_k=args.trunc_k, t_dim=args.t_dim,
                  ablation_drop_token=args.ablation_drop_token,
                  steps_per_day=args.steps_per_day,
                  token_dim=args.token_dim).cuda()

    if args.from_pretrained_model is not None:
        model.load(args.from_pretrained_model)
    elif args.zero_shot:
        mylogger.info('--zero_shot needs --from_pretrained_model')
        exit()

    mylogger.info(model)
    for line in model.params_report().split("\n"):
        mylogger.info(line)
    total_params, total_trainable_params = model.params_num()

    mae, rmse, mape, avg_train_time = Train(args, model, scaler)

    csv_path = log_result_to_csv(args, mae, rmse, mape, total_params, total_trainable_params,
                                 seed=seed, avg_train_time=avg_train_time, log_dir=LOG_DIR)
    mylogger.info(f"Results appended to: {csv_path}")

    summary = {
        "run_id": os.path.basename(LOG_DIR),
        "dataset": args.dataset,
        "seed": seed,
        "params": {"total_params": total_params, "total_trainable_params": total_trainable_params},
        "avg_train_time_per_epoch_s": round(avg_train_time, 3),
        "metrics": {"mae": float(mae), "rmse": float(rmse), "mape": float(mape)},
        "args": vars(args),
    }
    with open(os.path.join(LOG_DIR, 'results_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    model.save(os.path.join(LOG_DIR, f'{args.desc}.pth'))
