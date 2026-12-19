import argparse
import copy
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm
from pytorch_msssim import ssim

from datasets_RS import MyDataset_Pan
from CR_20261211 import CR_module_1208
from utils_CR import AverageMeter, calc_psnr, calc_ssim, get_logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def all_finite_model(model):
    return all(torch.isfinite(p).all().item() for p in model.parameters())


def all_finite_optimizer(optimizer):
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all().item():
                return False
    return True


def restore_good_state(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)
    optimizer.zero_grad(set_to_none=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-file', type=str, default='/root/autodl-tmp/real_dataset')
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--num-epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--debug-anomaly', action='store_true',
                        help='Enable autograd anomaly detection; slow, for debugging only.')
    parser.add_argument('--resume', type=str, default='',
                        help='Optional model state_dict checkpoint to resume from.')
    args = parser.parse_args()

    args.train_file = os.path.join(args.base_file, 's2_cloudy_train')
    args.train_s1 = os.path.join(args.base_file, 's1_train')
    args.trainlabel_root = os.path.join(args.base_file, 's2_train')
    args.eval_file = os.path.join(args.base_file, 's2_cloudy_val')
    args.eval_s1 = os.path.join(args.base_file, 's1_val')
    args.evallabel_root = os.path.join(args.base_file, 's2_val')
    args.outputs_dir = os.path.join(args.base_file, 'outputs', 'NEW_stable')
    os.makedirs(args.outputs_dir, exist_ok=True)

    set_seed(args.seed)
    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = CR_module_1208(dim=32, spectral_num=4).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    criterion_l1 = nn.SmoothL1Loss().to(device)

    train_dataset = MyDataset_Pan(args.train_file, args.train_s1, args.trainlabel_root)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
        drop_last=True
    )
    eval_dataset = MyDataset_Pan(args.eval_file, args.eval_s1, args.evallabel_root)
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
    )

    logger = get_logger(os.path.join(args.outputs_dir, 'logger_description.log'))
    logger.info('Start training with numerically safeguarded model.')

    best_psnr = float('-inf')
    best_ssim = float('-inf')
    best_epoch = 0
    patience_count = 0

    # Snapshot includes buffers as well as trainable parameters.
    last_good_model = copy.deepcopy(model.state_dict())
    last_good_optimizer = copy.deepcopy(optimizer.state_dict())

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        epoch_losses = AverageMeter()
        successful_batches = 0
        skipped_batches = 0

        with tqdm(total=len(train_dataset), desc=f'epoch:{epoch}/{args.num_epochs}') as bar:
            for batch_idx, data in enumerate(train_loader):
                pan_img, input_img, label_img = data
                x0 = pan_img.to(device, non_blocking=True)
                x1 = input_img.to(device, non_blocking=True)
                target = label_img.to(device, non_blocking=True)
                batch_n = x0.shape[0]

                # Dataset is expected to be normalized to [0, 1]. Do not silently
                # replace invalid values: report and skip the offending batch.
                if not (torch.isfinite(x0).all() and torch.isfinite(x1).all()
                        and torch.isfinite(target).all()):
                    print(f'[WARN] Epoch {epoch}, batch {batch_idx}: non-finite input/label; skipped.')
                    skipped_batches += 1
                    bar.update(batch_n)
                    continue

                if (x0.min() < -1e-4 or x0.max() > 1.0001 or
                    x1.min() < -1e-4 or x1.max() > 1.0001 or
                    target.min() < -1e-4 or target.max() > 1.0001):
                    print(f'[WARN] Epoch {epoch}, batch {batch_idx}: values outside expected [0,1]; '
                          f'x0=({x0.min().item():.4g},{x0.max().item():.4g}), '
                          f'x1=({x1.min().item():.4g},{x1.max().item():.4g}), '
                          f'y=({target.min().item():.4g},{target.max().item():.4g}); skipped.')
                    skipped_batches += 1
                    bar.update(batch_n)
                    continue

                optimizer.zero_grad(set_to_none=True)

                try:
                    outputs = model(x0, x1)
                    if not torch.isfinite(outputs).all():
                        raise FloatingPointError('model output contains NaN/Inf')

                    # L1 uses the un-clipped prediction; clipping is only for SSIM,
                    # as in the original training objective.
                    outputs_for_ssim = outputs.clamp(0.0, 1.0)
                    loss_l1 = criterion_l1(outputs, target)
                    loss_ssim = 1.0 - ssim(
                        outputs_for_ssim, target,
                        data_range=1.0, size_average=True
                    )
                    loss = loss_l1 * 10.0 + loss_ssim * 0.1

                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f'loss is non-finite (L1={loss_l1.detach().item()}, '
                            f'SSIM={loss_ssim.detach().item()})'
                        )

                    if args.debug_anomaly:
                        with torch.autograd.detect_anomaly(check_nan=True):
                            loss.backward()
                    else:
                        loss.backward()

                    bad_grad_names = [
                        name for name, param in model.named_parameters()
                        if param.grad is not None and not torch.isfinite(param.grad).all()
                    ]
                    if bad_grad_names:
                        raise FloatingPointError('non-finite gradients: ' + ', '.join(bad_grad_names[:12]))

                    # This also checks the global norm before applying clipping.
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=1.0, error_if_nonfinite=True
                    )
                    if not torch.isfinite(grad_norm):
                        raise FloatingPointError(f'non-finite global gradient norm: {grad_norm.item()}')

                    optimizer.step()

                    if not all_finite_model(model):
                        raise FloatingPointError('model parameters became non-finite after optimizer.step()')
                    if not all_finite_optimizer(optimizer):
                        raise FloatingPointError('Adam optimizer state became non-finite')

                    # Commit only after both parameters and optimizer state are valid.
                    last_good_model = copy.deepcopy(model.state_dict())
                    last_good_optimizer = copy.deepcopy(optimizer.state_dict())

                    epoch_losses.update(float(loss.detach().item()), batch_n)
                    successful_batches += 1
                    bar.set_postfix(loss=f'{epoch_losses.avg:.6f}', skipped=skipped_batches)

                except (FloatingPointError, RuntimeError) as exc:
                    print(f'[WARN] Epoch {epoch}, batch {batch_idx}: {exc}; restoring last valid state.')
                    restore_good_state(model, optimizer, last_good_model, last_good_optimizer)
                    skipped_batches += 1

                finally:
                    bar.update(batch_n)

        if successful_batches == 0:
            logger.error(f'Epoch {epoch}: no successful training batches; stopping to avoid saving an invalid epoch.')
            print(f'Epoch {epoch}: all batches failed. Stop training and inspect the first error above.')
            break

        train_loss = float(epoch_losses.avg)
        np.savetxt(os.path.join(args.outputs_dir, 'mapping_lossLog.txt'),
                   np.asarray([train_loss]) if epoch == 1 else
                   np.append(np.loadtxt(os.path.join(args.outputs_dir, 'mapping_lossLog.txt')).reshape(-1), train_loss))
        torch.save(model.state_dict(), os.path.join(args.outputs_dir, f'epoch_{epoch}.pth'))

        # Validation
        model.eval()
        epoch_psnr = AverageMeter()
        epoch_ssim = AverageMeter()
        valid_eval_batches = 0

        with torch.no_grad():
            for batch_idx, data in enumerate(eval_loader):
                pan_img, input_img, label_img = data
                x0 = pan_img.to(device, non_blocking=True)
                x1 = input_img.to(device, non_blocking=True)
                target = label_img.to(device, non_blocking=True)

                if not (torch.isfinite(x0).all() and torch.isfinite(x1).all()
                        and torch.isfinite(target).all()):
                    print(f'[VAL WARN] batch {batch_idx}: non-finite input/label; skipped.')
                    continue

                outputs = model(x0, x1)
                if not torch.isfinite(outputs).all():
                    print(f'[VAL WARN] batch {batch_idx}: model output NaN/Inf; skipped.')
                    continue

                outputs = outputs.clamp(0.0, 1.0)
                psnr_val = calc_psnr(outputs, target)
                ssim_val = calc_ssim(outputs, target)

                psnr_tensor = torch.as_tensor(psnr_val)
                ssim_tensor = torch.as_tensor(ssim_val)
                if torch.isfinite(psnr_tensor).all() and torch.isfinite(ssim_tensor).all():
                    epoch_psnr.update(float(psnr_tensor.item()), x0.shape[0])
                    epoch_ssim.update(float(ssim_tensor.item()), x0.shape[0])
                    valid_eval_batches += 1

        if valid_eval_batches == 0:
            logger.error(f'Epoch {epoch}: no valid validation batches; skipping model selection.')
            continue

        val_psnr = float(epoch_psnr.avg)
        val_ssim = float(epoch_ssim.avg)
        print(f'train loss: {train_loss:.6f}; eval PSNR: {val_psnr:.6f}; eval SSIM: {val_ssim:.6f}; skipped: {skipped_batches}')

        if val_psnr > best_psnr:
            best_epoch = epoch
            best_psnr = val_psnr
            best_ssim = val_ssim
            patience_count = 0
            torch.save(model.state_dict(), os.path.join(args.outputs_dir, 'best.pth'))
        else:
            patience_count += 1
            print(f'{patience_count} out of {args.patience}')
            if patience_count >= args.patience:
                print('early stopping!')
                break

        logger.info(
            f'Epoch:[{epoch}/{args.num_epochs}] train_loss={train_loss:.6f} '
            f'eval_ssim={val_ssim:.6f} eval_psnr={val_psnr:.6f} '
            f'skipped_batches={skipped_batches}'
        )
        print(f'best epoch: {best_epoch}, PSNR: {best_psnr:.6f}, SSIM: {best_ssim:.6f}')

    logger.info('Training finished.')


if __name__ == '__main__':
    main()
