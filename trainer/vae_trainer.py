
import os
import wandb
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

from model.gmm import get_mixture_coef, get_mixture_coef_max, get_loss, sample_from_params, selected_mean_loss
from utils.visual import plot_line_cv2
from utils.mask import downsample_mask
from utils.ddp import reduce_loss, is_main_process, ddp_print, ddp_log_to_wandb

def train_vae_one_epoch(vae, config, train_loader, optimizer, scheduler, epoch, num_epochs, device, ddp=False):
    vae.train()
    total_gmm_loss = 0.0
    total_ce_loss = 0.0
    total_kl_loss = 0.0
    total_ctc_loss = 0.0
    total_style_loss = 0.0
    total_total_loss = 0.0

    gmm_weight, kl_weight, pen_weight, ctc_weight, style_weight = config.gmm_weight, config.kl_weight, config.pen_weight, config.ctc_weight, config.style_weight
    get_ctc_loss = ctc_weight != 0
    get_style_loss = style_weight != 0

    # The coordinate auxiliary term defaults to zero for original training.
    xy_weight = getattr(config, 'gmm_mean_weight', 0.0)
    epoch_metrics = {name: 0.0 for name in ('total', 'reconstruction', 'gmm', 'pen', 'kl', 'ctc', 'style', 'xy_mean')}
    sample_count = ctc_valid_count = ctc_invalid_count = updated_batches = skipped_batches = 0
    steps_per_epoch = len(train_loader)
    for i, batch in tqdm(enumerate(train_loader), desc=f"Epoch {epoch + 1}", unit="batch"):
        global_step = epoch * steps_per_epoch + i + 1
        data, mask, text_idx, char_points_idx, writer_id = batch
        data, mask, text_idx, writer_id = data.to(device), mask.to(device), text_idx.to(device), writer_id.to(device)

        optimizer.zero_grad(set_to_none=True)

        pad_mask = downsample_mask(mask, compression_factor=8)

        data = data.permute(0, 2, 1)    # [B, T, 5] → [B, 5, T]

        output, ctc_loss, kl_loss, style_loss = vae(data, pad_mask, text_idx, writer_id, get_ctc_loss, get_style_loss)

        # 获取连续值和 one-hot 向量的真值
        x_true = data[:, :1, :]
        y_true = data[:, 1:2, :]
        pen_state_true = data[:, 2:, :]
        
        # 获取 GMM 参数
        pi, mu1, mu2, sigma1, sigma2, corr, pen, pen_logits = get_mixture_coef_max(output, num_mixture=20)

        # 计算损失
        loss_d, loss_c = get_loss(pi, mu1, mu2, sigma1, sigma2, corr, pen, pen_logits, x_true, y_true, pen_state_true)

        gmm_loss = (loss_d * mask).sum() / mask.sum()
        ce_loss = loss_c
        xy_mean = selected_mean_loss(pi,mu1,mu2,x_true,y_true,mask,
                                    beta=getattr(config,'gmm_mean_beta',.25))
        kl_loss = kl_loss.mean()
        ctc_loss = ctc_loss.mean()
        style_loss = style_loss.mean()

        total_loss = gmm_loss * gmm_weight + ce_loss * pen_weight + kl_loss * kl_weight
        if xy_weight:
            total_loss += xy_mean * xy_weight

        if ctc_weight != 0:
            total_loss += ctc_loss * ctc_weight
        if style_weight != 0:
            total_loss += style_loss * style_weight

        if ddp:
            is_finite = torch.isfinite(total_loss).to(dtype=torch.float32)
            torch.distributed.all_reduce(is_finite, op=torch.distributed.ReduceOp.MIN)
            skip_step = (is_finite.item() == 0)
        else:
            skip_step = (not torch.isfinite(total_loss).item())

        if skip_step:
            skipped_batches += 1
            if (not ddp) or torch.distributed.get_rank() == 0:
                def safe_item(x):
                    try:
                        return x.item()
                    except Exception:
                        return float("nan")

                print(
                    f"[Warning] Skipping step at epoch {epoch}, step {i}: "
                    f"Total Loss: {safe_item(total_loss):.4f}, "
                    f"GMM Loss: {safe_item(gmm_loss):.4f}, "
                    f"CE Loss: {safe_item(ce_loss):.4f}, "
                    f"KL Loss: {safe_item(kl_loss):.4f}, "
                    f"CTC Loss: {safe_item(ctc_loss):.4f}, "
                    f"Style Loss: {safe_item(style_loss):.4f}"
                )

            # 释放所有仍可能持有计算图引用的 tensor
            del total_loss
            del gmm_loss, ce_loss, kl_loss, ctc_loss, style_loss
            del loss_d, loss_c
            del pi, mu1, mu2, sigma1, sigma2, corr, pen, pen_logits
            del x_true, y_true, pen_state_true
            del output
            del pad_mask
            del data, mask, text_idx, writer_id, char_points_idx, batch

            torch.cuda.empty_cache()   # 仅异常分支用一次即可
            continue

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), max_norm=10.0)
        optimizer.step()
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        batch_size = data.size(0)
        values = dict(total=total_loss, reconstruction=gmm_loss*gmm_weight+ce_loss*pen_weight,
                      gmm=gmm_loss, pen=ce_loss, kl=kl_loss, ctc=ctc_loss, style=style_loss, xy_mean=xy_mean)
        for name, value in values.items():
            epoch_metrics[name] += float(value.detach()) * batch_size
        sample_count += batch_size
        updated_batches += 1
        if get_ctc_loss:
            target_lengths = (text_idx >= 0).sum(1)
            repeats = ((text_idx[:,1:] == text_idx[:,:-1]) & (text_idx[:,1:] >= 0)).sum(1)
            eligible = (target_lengths > 0) & (pad_mask.sum(1) >= target_lengths+repeats)
            ctc_valid_count += int(eligible.sum())
            ctc_invalid_count += batch_size-int(eligible.sum())
            
        if ddp:
            total_loss = reduce_loss(total_loss)
            gmm_loss = reduce_loss(gmm_loss)
            ce_loss = reduce_loss(ce_loss)
            kl_loss = reduce_loss(kl_loss)

            if get_ctc_loss:
                ctc_loss = reduce_loss(ctc_loss)
            else:
                ctc_loss = torch.tensor(0.0, device=total_loss.device)

            if get_style_loss:
                style_loss = reduce_loss(style_loss)
            else:
                style_loss = torch.tensor(0.0, device=total_loss.device)

            # 每 50 step 输出一次
            if is_main_process() and global_step % 50 == 0:
                ddp_print(
                    f'Epoch [{epoch + 1}/{num_epochs}], '
                    f'Step [{i}/{steps_per_epoch}], '
                    f'LR: {current_lr:.6f}, '
                    f'Total Loss: {total_loss.item():.4f}, '
                    f'GMM Loss: {gmm_loss.item():.4f}, '
                    f'CE Loss: {ce_loss.item():.4f}, '
                    f'KL Loss: {kl_loss.item():.4f}, '
                    f'CTC Loss: {ctc_loss.item():.4f}, '
                    f'Style Loss: {style_loss.item():.4f}'
                )
        
        else:
            print(f'Epoch [{epoch + 1}/{num_epochs}], LR: {current_lr}, Total Loss: {total_loss.item():.4f}, GMM Loss: {gmm_loss.item():.4f}, CE Loss: {ce_loss.item():.4f}, KL Loss: {kl_loss.item():.4f}, CTC Loss: {ctc_loss.item():.4f}, Style Loss: {style_loss.item():.4f}')
        
        # 正常 step 结束后统一清理
        del total_loss
        del gmm_loss, ce_loss, kl_loss, ctc_loss, style_loss
        del loss_d, loss_c
        del pi, mu1, mu2, sigma1, sigma2, corr, pen, pen_logits
        del x_true, y_true, pen_state_true
        del output
        del pad_mask
        del data, mask, text_idx, writer_id, char_points_idx, batch

    result = {name: value/max(sample_count, 1) for name, value in epoch_metrics.items()}
    result.update(ctc_valid_samples=ctc_valid_count, ctc_invalid_samples=ctc_invalid_count,
                  updated_batches=updated_batches, skipped_batches=skipped_batches)
    return result


@torch.no_grad()
def val_vae_one_epoch(model, config, val_loader, device):
    """Full validation using the same original VAE/GMM losses; no writer loss for unseen authors."""
    model.eval()
    totals = {name: 0.0 for name in ('total', 'reconstruction', 'gmm', 'pen', 'kl', 'ctc', 'style', 'xy_mean')}
    samples = valid_count = invalid_count = 0
    for data, mask, labels, _, _ in tqdm(val_loader, desc='validation', unit='batch'):
        data, mask, labels = data.to(device), mask.to(device), labels.to(device)
        pad_mask = downsample_mask(mask, compression_factor=8)
        data = data.permute(0, 2, 1)
        output, ctc, kl, _ = model(data, pad_mask, labels, None,
                                   get_ctc_loss=config.ctc_weight != 0, get_style_loss=False)
        pi, mx, my, sx, sy, corr, pen, logits = get_mixture_coef_max(output, num_mixture=20)
        loss_d, loss_c = get_loss(pi, mx, my, sx, sy, corr, pen, logits,
                                  data[:, :1], data[:, 1:2], data[:, 2:])
        gmm = (loss_d*mask).sum()/mask.sum()
        xy_mean = selected_mean_loss(pi,mx,my,data[:,:1],data[:,1:2],mask,
                                    beta=getattr(config,'gmm_mean_beta',.25))
        reconstruction = gmm*config.gmm_weight+loss_c*config.pen_weight
        total = reconstruction+kl.mean()*config.kl_weight+ctc.mean()*config.ctc_weight
        if getattr(config,'gmm_mean_weight',0.0):
            total += xy_mean*config.gmm_mean_weight
        if not torch.isfinite(total):
            raise FloatingPointError('Non-finite original VAE validation loss')
        values = dict(total=total, reconstruction=reconstruction, gmm=gmm, pen=loss_c,
                      kl=kl.mean(), ctc=ctc.mean(), style=total.new_zeros(()), xy_mean=xy_mean)
        size = data.size(0)
        for name, value in values.items():
            totals[name] += float(value)*size
        samples += size
        if config.ctc_weight != 0:
            lengths = (labels >= 0).sum(1)
            repeats = ((labels[:,1:] == labels[:,:-1]) & (labels[:,1:] >= 0)).sum(1)
            eligible = (lengths > 0) & (pad_mask.sum(1) >= lengths+repeats)
            valid_count += int(eligible.sum())
            invalid_count += size-int(eligible.sum())
    if not samples:
        raise ValueError('Empty validation loader')
    result = {name: value/samples for name, value in totals.items()}
    result.update(ctc_valid_samples=valid_count, ctc_invalid_samples=invalid_count)
    return result


def val_vae_one_batch(model, val_loader, epoch, device, save_path):
    model.eval()
    model = model.module if hasattr(model, 'module') else model
    os.makedirs(save_path, exist_ok=True)

    with torch.no_grad():
        for p, batch in tqdm(enumerate(val_loader), desc=f"Epoch {epoch + 1}", unit="batch"):
            data, mask, labels, char_points_idx, writer_id = batch
            data, mask = data.to(device), mask.to(device)

            data = data.permute(0, 2, 1)    # [B, T, 5] → [B, 5, T]

            output = model.val(data)

            # sample from gmm
            pi, mu1, mu2, sigma1, sigma2, corr, pen, pen_logits = get_mixture_coef(output, num_mixture=20)

            for i in range(data.size(0)):
                sample_idx = i
                seq_len = int(mask[i].sum().item())
                params = [
                    pi[sample_idx].cpu(),  # 混合系数
                    mu1[sample_idx].cpu(),  # 第一个分量的均值
                    mu2[sample_idx].cpu(),  # 第二个分量的均值
                    sigma1[sample_idx].cpu(),  # 第一个分量的标准差
                    sigma2[sample_idx].cpu(),  # 第二个分量的标准差
                    corr[sample_idx].cpu(),  # 相关系数 
                    pen[sample_idx].cpu()  # 结束状态的概率
                ]

                # 生成样本
                if getattr(model.config,'decoder_only',False):
                    # Repair previews must match mu/argmax evaluation, rather
                    # than sampling a mixture component at every point.
                    index=pi[i,:,:seq_len].argmax(0,keepdim=True)
                    xy=torch.stack((mu1[i,:,:seq_len].gather(0,index)[0],
                                    mu2[i,:,:seq_len].gather(0,index)[0]),1)
                    states=F.one_hot(pen[i,:,:seq_len].argmax(0),3)
                    recon=torch.cat((xy,states),1).cpu().numpy()
                else:
                    recon = sample_from_params(params, temp=0.1, max_seq_len=seq_len, greedy=True) # T 5
                plot_line_cv2(data[i], save_path=f"{save_path}/gt_{p}_{i}.png", canvas_height=256, padding=20, line_thickness=2)
                plot_line_cv2(recon, save_path=f"{save_path}/recon_{p}_{i}.png", canvas_height=256, padding=20, line_thickness=2)

            break

