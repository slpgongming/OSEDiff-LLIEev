"""ELoRA v2 专用事件活跃区归一化损失与错位事件门控拒止损失。"""

import torch
import torch.nn.functional as F

from models.elora_v2_utils import collect_elora_v2_gates


def build_event_focus_mask(events, tau=1.0, dilate_kernel=3):
    """
    从事件体素构造稳定、不依赖单点 amax 的空间活跃权重 w_ev in [0, 1]。

    旧版 event_edge_loss 除以整图最大值 amax 并按整图面积求均值，
    导致正常边缘权重被单点噪点压到 ~0.05、再被 95% 零像素稀释 20 倍。
    此处改用固定阈值 tau 饱和 + 可选膨胀，保证权重尺度跨样本稳定。
    """
    activity = events.float().abs().sum(dim=1, keepdim=True)
    if dilate_kernel and int(dilate_kernel) > 1:
        k = int(dilate_kernel)
        activity = F.max_pool2d(activity, kernel_size=k, stride=1, padding=k // 2)
    return (activity / max(float(tau), 1e-6)).clamp(0.0, 1.0)


def active_normalized_event_loss(pred, gt, events, *, tau=1.0, dilate_kernel=3, pixel_weight=0.5, grad_weight=1.0):
    """
    事件活跃区归一化结构与重建损失：
        L = sum(w_ev * (pixel_weight * |pred - gt| + grad_weight * |grad(pred) - grad(gt)|)) / (sum(w_ev) + eps)

    按每个样本的事件活跃像素权重和归一化，使稀疏事件帧（2% 活跃）与密集帧（20% 活跃）
    都能向事件分支回传量级稳定、充足的有效梯度。全零事件样本返回精确 0.0。
    """
    pred_f = pred.float()
    gt_f = gt.float()
    w_ev = build_event_focus_mask(events, tau=tau, dilate_kernel=dilate_kernel)
    if w_ev.shape[-2:] != pred_f.shape[-2:]:
        w_ev = F.adaptive_max_pool2d(w_ev, output_size=pred_f.shape[-2:])

    total = torch.zeros((), device=pred_f.device, dtype=torch.float32)
    valid_samples = 0

    pred_luma = pred_f.mean(dim=1, keepdim=True)
    gt_luma = gt_f.mean(dim=1, keepdim=True)
    pred_dx = pred_luma[:, :, :, 1:] - pred_luma[:, :, :, :-1]
    gt_dx = gt_luma[:, :, :, 1:] - gt_luma[:, :, :, :-1]
    pred_dy = pred_luma[:, :, 1:, :] - pred_luma[:, :, :-1, :]
    gt_dy = gt_luma[:, :, 1:, :] - gt_luma[:, :, :-1, :]

    for idx in range(pred_f.shape[0]):
        w_i = w_ev[idx : idx + 1]
        denom_pix = w_i.sum()
        if denom_pix.item() <= 1e-6:
            continue
        pix_err = (pred_f[idx : idx + 1] - gt_f[idx : idx + 1]).abs().mean(dim=1, keepdim=True)
        loss_pix = (w_i * pix_err).sum() / denom_pix.clamp_min(1e-6)

        wx = torch.maximum(w_i[:, :, :, 1:], w_i[:, :, :, :-1])
        wy = torch.maximum(w_i[:, :, 1:, :], w_i[:, :, :-1, :])
        loss_gx = (wx * (pred_dx[idx : idx + 1] - gt_dx[idx : idx + 1]).abs()).sum() / wx.sum().clamp_min(1e-6)
        loss_gy = (wy * (pred_dy[idx : idx + 1] - gt_dy[idx : idx + 1]).abs()).sum() / wy.sum().clamp_min(1e-6)

        total = total + float(pixel_weight) * loss_pix + float(grad_weight) * (loss_gx + loss_gy)
        valid_samples += 1

    if valid_samples == 0:
        return pred_f.sum() * 0.0
    return total / float(valid_samples)


def shuffled_gate_rejection_loss(unet, shuffled_mask):
    """
    错位/噪声事件门控拒止损失：
    对 batch 中标记为 shuffled_mask[b] == True 的样本，惩罚所有 ELoRA v2 层的门控值，
    促使零锚点令牌与内容门控学会抑制空间错位事件与随机暗电流噪点。
    """
    if shuffled_mask is None or not bool(shuffled_mask.any().item()):
        ref_device = next(unet.parameters()).device
        return torch.zeros((), device=ref_device, dtype=torch.float32)

    gates = collect_elora_v2_gates(unet)
    if not gates:
        return torch.zeros((), device=shuffled_mask.device, dtype=torch.float32)

    mask = shuffled_mask.to(device=gates[0].device, dtype=torch.bool)
    losses = []
    for gate in gates:
        selected = gate[mask].float()
        if selected.numel() > 0:
            losses.append(selected.abs().mean())
    if not losses:
        return torch.zeros((), device=mask.device, dtype=torch.float32)
    return torch.stack(losses).mean()


def make_shuffled_or_noise_events(events, prob, *, generator=None):
    """
    以概率 prob 将 batch 中部分样本的事件替换为同 batch 错位事件（B>=2 时循环移位）
    或空间随机脉冲噪点（B==1 或事件全零时的保底），返回 (events_out, shuffled_mask)。
    """
    bsz = events.shape[0]
    shuffled_mask = torch.zeros(bsz, device=events.device, dtype=torch.bool)
    if prob <= 0.0:
        return events, shuffled_mask

    out = events.clone()
    for idx in range(bsz):
        u = torch.rand((), generator=generator, device=events.device).item()
        if u >= prob:
            continue
        shuffled_mask[idx] = True
        if bsz >= 2:
            donor = (idx + 1) % bsz
            out[idx] = events[donor]
        else:
            # batch_size == 1 时构造稀疏随机脉冲事件（约 2% 像素激活），模拟随机错位噪点。
            rand_mask = torch.rand(
                (1, 1, events.shape[-2], events.shape[-1]),
                generator=generator,
                device=events.device,
            ) < 0.02
            rand_vals = torch.rand(
                events[idx : idx + 1].shape,
                generator=generator,
                device=events.device,
                dtype=torch.float32,
            ) * 1.5
            out[idx : idx + 1] = (rand_vals * rand_mask.float()).to(dtype=events.dtype)
    return out, shuffled_mask
