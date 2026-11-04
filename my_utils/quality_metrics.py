"""统一 Y/RGB 指标口径：同一对 RGB 图像分别计算亮度和三通道误差。"""

DISTORTION_NAMES = ("psnr_y", "ssim_y", "psnr_rgb", "ssim_rgb")
METRIC_NAMES = (*DISTORTION_NAMES, "lpips")
METRIC_PROTOCOL = "dual-channel-v1: Y (YCbCr), RGB; LPIPS float RGB; whole-set FID from PNG"


def build_quality_metrics(device, include_lpips=True):
    """显式区分通道口径；RGB SSIM 按库实现汇总三通道，避免依赖默认值。"""
    import pyiqa

    metrics = {
        f"{name}_{channel}": pyiqa.create_metric(
            name, test_y_channel=(channel == "y"), color_space="ycbcr", device=device
        ).eval()
        for channel in ("y", "rgb") for name in ("psnr", "ssim")
    }
    if include_lpips:
        metrics["lpips"] = pyiqa.create_metric("lpips", device=device).eval()
    return metrics


def compute_quality_metrics(prediction, target, metrics):
    """输入 [1,3,H,W]、[-1,1]；所有指标共用原有 FP32 裁剪及归一化。"""
    prediction = prediction.float().clamp(-1, 1) * 0.5 + 0.5
    target = target.float().clamp(-1, 1) * 0.5 + 0.5
    return {name: float(metric(prediction, target).item()) for name, metric in metrics.items()}


def format_quality_metrics(values):
    """日志明确写出通道名称，防止把 Y 与 RGB 数值混淆。"""
    labels = {"psnr_y": "PSNR-Y", "ssim_y": "SSIM-Y", "psnr_rgb": "PSNR-RGB",
              "ssim_rgb": "SSIM-RGB", "lpips": "LPIPS"}
    return " | ".join(f"{labels[name]}={values[name]:.4f}" for name in METRIC_NAMES)
