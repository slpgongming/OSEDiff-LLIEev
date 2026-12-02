import os
import glob
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF

from dataloaders.event_voxel_layout import concentrate_event_voxel


def _timestamp_sort_key(path):
    """按文件名中的数值时间戳排序，避免字符串排序导致 10 排在 2 前面。"""
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


@dataclass
class EventFilmSample:
    low_path: str
    normal_path: str
    scene_name: str
    frame_index: int
    split_event_path: str = None
    whole_event_path: str = None


class SDEEventFilmDataset(Dataset):
    """
    SDE 室内低光增强数据集。

    作用：
    - 按 scene/low 与 scene/normal 中排序后的 index 配对 RGB/GT；
    - 参考 references/eglol.py，从 low 下的事件 .npz 读取事件流；
    - 将事件裁剪到和 RGB 相同的空间区域，再体素化为 [C_event,H,W]。

    注意：
    这里默认采用 EGLol 风格的有符号事件体素：polarity=0 视为 -1，
    正负事件累加到同一个时间 bin，因此默认 event_channels=event_bins=5。
    """

    def __init__(self, split="train", args=None, root_dir=None):
        super().__init__()
        self.args = args
        self.split = split
        from dataloaders.event_denoising import nonnegative_milliseconds
        self.event_denoise_ms = nonnegative_milliseconds(getattr(args, "event_denoise_ms", 0))
        self.event_denoise_time_unit = getattr(args, "event_denoise_time_unit", "us")
        if self.event_denoise_ms and split != "test":
            raise ValueError("event_denoise_ms is inference-only (split=test).")
        self.root_dir = root_dir or getattr(args, "train_data_root")
        self.image_size = int(getattr(args, "image_size", 256))
        self.event_bins = int(getattr(args, "event_bins", 5))
        self.event_representation = str(getattr(args, "event_representation", "signed5")).strip().lower()
        if self.event_representation not in {"signed5", "polarity10"}:
            raise ValueError(
                f"Unsupported event_representation={self.event_representation!r}; use signed5 or polarity10."
            )
        default_channels = 2 * self.event_bins if self.event_representation == "polarity10" else self.event_bins
        self.event_channels = int(getattr(args, "event_channels", default_channels))
        if self.event_representation == "signed5" and self.event_channels != self.event_bins:
            raise ValueError(
                "当前实现参考 references/eglol.py，signed5 模式要求 event_channels == event_bins。"
            )
        if self.event_representation == "polarity10" and self.event_channels != 2 * self.event_bins:
            raise ValueError(
                f"polarity10 模式要求 event_channels == 2 * event_bins ({2 * self.event_bins})，收到 {self.event_channels}。"
            )
        self.eval_spatial_protocol = str(getattr(args, "eval_spatial_protocol", "auto")).strip().upper()
        if self.eval_spatial_protocol == "AUTO":
            self.eval_spatial_protocol = "auto"
        if self.eval_spatial_protocol not in {"auto", "R", "C", "F"}:
            raise ValueError(
                f"Unsupported eval_spatial_protocol={self.eval_spatial_protocol!r}; use auto, R, C, or F."
            )
        # 两条事件分支保持固定的 5 通道输入，但可以独立压缩有效时间 bin 数。
        # n=1 会把全部事件累加到 channel/bin 0，用于复现旧版 timestamp float32
        # 精度丢失时的 voxel 布局；n=5 则保持修复后的标准 5-bin 表示。
        self.clora_event_active_bins = self._validate_active_bins(
            getattr(args, "clora_event_active_bins", self.event_bins),
            "clora_event_active_bins",
        )
        self.rgb_event_active_bins = self._validate_active_bins(
            getattr(args, "rgb_event_active_bins", self.event_bins),
            "rgb_event_active_bins",
        )
        self.fixed_prompt = getattr(args, "fixed_prompt", "high quality, bright, detailed photo")
        self.neg_prompt = getattr(args, "neg_prompt", "")
        self.event_ablation_mode = getattr(args, "event_ablation_mode", "correct")
        self.require_ground_truth = bool(getattr(args, "require_ground_truth", True))
        self.return_geometry = bool(getattr(args, "return_geometry", False))
        self.polarity_refinement = getattr(args, "refinement_encoder", "hdrev") == "idea9"
        if self.event_ablation_mode not in {"correct", "zero", "shuffled"}:
            raise ValueError(
                f"Unsupported event_ablation_mode={self.event_ablation_mode}."
            )
        self.return_raw_event_voxel = bool(
            getattr(args, "return_raw_event_voxel", False)
        )
        from dataloaders.sdsd_preprocessing import find_sdsd_root
        from dataloaders.scene_split_utils import resolve_allowed_scenes
        self.is_sdsd = find_sdsd_root(self.root_dir) is not None
        self.allowed_scenes = resolve_allowed_scenes(
            getattr(args, "scene_split", None),
            getattr(args, "scene_subset", "all"),
        )
        self.samples = self._scan_samples(self.root_dir)
        if self.allowed_scenes is not None:
            self.samples = [s for s in self.samples if s.scene_name in self.allowed_scenes]
        if not self.samples:
            raise RuntimeError(f"No SDE samples found under: {self.root_dir}")
        print(
            f"[SDEEventFilmDataset] Loaded {len(self.samples)} samples from "
            f"{self.root_dir}; active bins: cLoRA={self.clora_event_active_bins}/"
            f"{self.event_bins}, RGB-event={self.rgb_event_active_bins}/{self.event_bins}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        low_img = Image.open(sample.low_path).convert("RGB")
        # 无 GT 推理只用 low 的占位张量复用几何处理，绝不把它作为标签返回。
        normal_img = Image.open(sample.normal_path).convert("RGB") if sample.normal_path else low_img
        width, height = low_img.size
        if self.is_sdsd and (low_img.size != (346, 260) or normal_img.size != low_img.size):
            raise ValueError('Prepared SDSD requires paired 346x260 RGB images.')

        raw_or_voxel = self._load_event_for_sample(sample)
        if self.event_ablation_mode == "shuffled":
            donor_index = self._shuffled_event_index(index)
            donor = self.samples[donor_index]
            raw_or_voxel = self._load_event_for_sample(donor)
            with Image.open(donor.low_path) as donor_image:
                donor_width, donor_height = donor_image.size
            raw_or_voxel = self._remap_event_extent(
                raw_or_voxel,
                source_width=donor_width,
                source_height=donor_height,
                target_width=width,
                target_height=height,
            )
        if self.event_denoise_ms and raw_or_voxel.ndim != 2:
            raise ValueError("Event denoising requires raw [t,x,y,p], not precomputed voxels.")
        low_t = transforms.ToTensor()(low_img)
        normal_t = transforms.ToTensor()(normal_img)

        # 裁剪、翻转和直角旋转共享同一组参数，保证 RGB、GT、各事件视图对齐。
        need_geometry = (
            self.return_geometry
            or self.polarity_refinement
            or self.event_representation == "polarity10"
        )
        processed = self._aligned_preprocess(
            low_t=low_t,
            normal_t=normal_t,
            raw_or_voxel=raw_or_voxel,
            width=width,
            height=height,
            return_geometry=need_geometry,
        )
        low_t, normal_t, event_t = processed[:3]

        # RGB tensors use torchvision normalization: [0,1] -> [-1,1] per channel.
        # Keep torch.nn.functional as F for interpolation below; its normalize API is Lp-norm,
        # not image mean/std normalization, so using F.normalize here would crash.
        low_t = TF.normalize(low_t, mean=[0.5], std=[0.5])
        normal_t = TF.normalize(normal_t, mean=[0.5], std=[0.5])
        if self.event_ablation_mode == "zero":
            event_t = torch.zeros_like(event_t)
        raw_event_t = event_t
        if self.event_representation == "polarity10":
            from dataloaders.sde_event_structure_dataset import refinement_polarity_voxel
            events_clora = refinement_polarity_voxel(raw_or_voxel, processed[3])
            if self.event_ablation_mode == "zero":
                events_clora.zero_()
            events_refinement = events_clora.clone() if self.polarity_refinement else self._normalize_event_voxel_refinement(
                self._concentrate_event_voxel(event_t, self.rgb_event_active_bins)
            )
        else:
            # 同一份原始 5-bin voxel 在归一化前分别重排，确保 cLoRA 与 RGB-event
            # encoder 可以独立复现实验条件，同时两路的输入通道数始终为 event_bins=5。
            # edge loss 只使用跨 bin 的空间活动区域，因此继续保存未压缩 voxel，避免
            # 两个模型输入分支选择不同 n 时让辅助损失的空间监督也随之漂移。
            clora_event_t = self._concentrate_event_voxel(
                event_t, self.clora_event_active_bins
            )
            events_clora = self._normalize_event_voxel(clora_event_t)
            if self.polarity_refinement:
                from dataloaders.sde_event_structure_dataset import refinement_polarity_voxel
                events_refinement = refinement_polarity_voxel(raw_or_voxel, processed[3])
                if self.event_ablation_mode == "zero":
                    events_refinement.zero_()
            else:
                refinement_event_t = self._concentrate_event_voxel(event_t, self.rgb_event_active_bins)
                events_refinement = self._normalize_event_voxel_refinement(refinement_event_t)

        output = {
            "conditioning_pixel_values": low_t,
            "output_pixel_values": normal_t,
            "events": events_clora,
            "events_refinement": events_refinement,
            "prompt": [self.fixed_prompt],
            "neg_prompt": self.neg_prompt,
            "scene_name": sample.scene_name,
            "frame_id": os.path.splitext(os.path.basename(sample.low_path))[0],
            "frame_index": sample.frame_index,
            "low_path": sample.low_path,
            "normal_path": sample.normal_path,
        }
        if self.return_raw_event_voxel:
            output["event_voxel_raw"] = raw_event_t
        if self.return_geometry:
            output["geometry"] = processed[3]
        if sample.normal_path is None:
            output.pop("output_pixel_values")
            output.pop("normal_path")
        return output

    def _validate_active_bins(self, value, name):
        """校验有效 bin 数；通道维固定不变，因此只允许 1 到 event_bins。"""
        value = int(value)
        if not 1 <= value <= self.event_bins:
            raise ValueError(
                f"{name} must be in [1, {self.event_bins}], got {value}."
            )
        return value

    @staticmethod
    def _concentrate_event_voxel(event, active_bins):
        """保留数据集内部调用入口，具体实现位于可独立测试的轻量模块。"""
        return concentrate_event_voxel(event, active_bins)

    def _shuffled_event_index(self, index):
        """batch size=1 时也使用固定、可复现且不等于自身的 dataset 错配。"""
        if len(self.samples) < 2:
            raise RuntimeError("shuffled ablation requires at least two samples.")
        offset = max(1, len(self.samples) // 2)
        donor_index = (int(index) + offset) % len(self.samples)
        if donor_index == index:
            donor_index = (int(index) + 1) % len(self.samples)
        return donor_index

    def _remap_event_extent(
        self,
        event,
        source_width,
        source_height,
        target_width,
        target_height,
    ):
        """把错配事件映射到目标图像坐标系，随后复用目标 RGB 的 crop/flip。"""
        if event.ndim == 3:
            return F.interpolate(
                event.unsqueeze(0),
                size=(target_height, target_width),
                mode="nearest",
            )[0]
        event = event.clone()
        if event.numel() > 0 and (source_width, source_height) != (target_width, target_height):
            # 只缩放坐标，避免 int64 原地浮点乘法报错或损失时间戳精度。
            event[:, 1] = event[:, 1].double() * (target_width / max(float(source_width), 1.0))
            event[:, 2] = event[:, 2].double() * (target_height / max(float(source_height), 1.0))
        return event

    def _scan_samples(self, root_dir):
        if self.is_sdsd:
            from dataloaders.sdsd_preprocessing import scan_sdsd
            rows = scan_sdsd(root_dir, getattr(self.args, 'sdsd_frame_policy', 'evlight_code'))
            return [EventFilmSample(low_path=r['low_path'], normal_path=r['normal_path'],
                                   scene_name=r['scene'], frame_index=r['index'],
                                   split_event_path=r['event_path']) for r in rows]
        samples = []
        for scene_name in sorted(os.listdir(root_dir)):
            scene_dir = os.path.join(root_dir, scene_name)
            if not os.path.isdir(scene_dir):
                continue
            low_dir = os.path.join(scene_dir, "low")
            normal_dir = os.path.join(scene_dir, "normal")
            if not os.path.isdir(low_dir) or (self.require_ground_truth and not os.path.isdir(normal_dir)):
                continue

            low_files = sorted(
                glob.glob(os.path.join(low_dir, "*.png")), key=_timestamp_sort_key
            )
            normal_files = sorted(
                glob.glob(os.path.join(normal_dir, "*.png")), key=_timestamp_sort_key
            )
            if not self.require_ground_truth:
                normal_files = [None] * len(low_files)
            whole_event_path = os.path.join(low_dir, "lowlight_event.npz")
            split_event_files = sorted(
                (
                    p for p in glob.glob(os.path.join(low_dir, "*.npz"))
                    if os.path.basename(p)
                    not in {"lowlight_event.npz", "normalight_event.npz"}
                ),
                key=_timestamp_sort_key,
            )

            pair_count = min(len(low_files), len(normal_files))
            for i in range(pair_count):
                split_event_path = split_event_files[i] if i < len(split_event_files) else None
                samples.append(EventFilmSample(
                    low_path=low_files[i],
                    normal_path=normal_files[i],
                    scene_name=scene_name,
                    frame_index=i,
                    split_event_path=split_event_path,
                    whole_event_path=whole_event_path if os.path.exists(whole_event_path) else None,
                ))
        return samples

    def _load_event_for_sample(self, sample):
        if sample.split_event_path is not None:
            return self._read_npz_event(sample.split_event_path)
        if sample.whole_event_path is not None:
            events = self._read_npz_event(sample.whole_event_path)
            return self._slice_whole_event(events, sample)
        if self.polarity_refinement or self.event_representation == "polarity10":
            return torch.empty(0, 4, dtype=torch.long)
        # 没有事件文件时返回全零体素，便于调试数据路径，但训练日志会显示 event_activity=0。
        with Image.open(sample.low_path) as img:
            w, h = img.size
        return torch.zeros(self.event_channels, h, w, dtype=torch.float32)

    def _read_npz_event(self, path):
        data = np.load(path, allow_pickle=True)
        keys = list(data.keys())
        if {"timestamp", "x", "y", "polarity"}.issubset(keys):
            event = np.stack(
                [data["timestamp"], data["x"], data["y"], data["polarity"]],
                axis=1,
            )
        else:
            arr = data["arr_0"] if "arr_0" in keys else data[keys[0]]
            if arr.dtype.fields is not None:
                event = np.stack(
                    [arr["timestamp"], arr["x"], arr["y"], arr["polarity"]],
                    axis=1,
                )
            else:
                event = arr
        data.close()
        if self.is_sdsd:
            from dataloaders.sdsd_preprocessing import validate_raw_events
            validate_raw_events(event)
        if isinstance(event, np.ndarray) and event.ndim == 3:
            # 已经是 voxel 的情况，支持 [C,H,W] 或 [H,W,C]。
            event_t = torch.from_numpy(event).float()
            if event_t.shape[0] != self.event_channels and event_t.shape[-1] == self.event_channels:
                event_t = event_t.permute(2, 0, 1).contiguous()
            return event_t
        # 原始 SDE 时间戳约为 1e15。必须保留 npz 的 int64 精度，
        # 裁剪后先减去起始时间，再转 float32 做时间 binning；否则 float32
        # 会截断低位，导致绝大多数事件都落入同一个时间 bin。
        return torch.from_numpy(np.asarray(event))

    def _slice_whole_event(self, events, sample):
        if events.ndim == 3:
            return events
        low_dir = os.path.dirname(sample.low_path)
        low_files = sorted(
            glob.glob(os.path.join(low_dir, "*.png")), key=_timestamp_sort_key
        )
        idx = sample.frame_index
        if len(events) == 0:
            return events

        # EGLol 的规则：当前 frame 的事件窗口由前后相邻 frame timestamp 决定。
        start_t = events[0, 0] if idx == 0 else int(os.path.splitext(os.path.basename(low_files[idx - 1]))[0])
        end_t = events[-1, 0] if idx >= len(low_files) - 1 else int(os.path.splitext(os.path.basename(low_files[idx + 1]))[0])
        mask = (events[:, 0] > start_t) & (events[:, 0] < end_t)
        sliced = events[mask]
        return sliced if len(sliced) > 0 else events[:0]

    def _aligned_preprocess(self, low_t, normal_t, raw_or_voxel, width, height, return_geometry=False):
        scale = 1.0
        if self.split == "train":
            crop_h = crop_w = self.image_size
            if height < crop_h or width < crop_w:
                scale = max(crop_h / max(height, 1), crop_w / max(width, 1))
                new_h, new_w = int(round(height * scale)), int(round(width * scale))
                low_t = F.interpolate(low_t.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)[0]
                normal_t = F.interpolate(normal_t.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)[0]
                raw_or_voxel = self._scale_event(raw_or_voxel, scale)
                height, width = new_h, new_w
            top = random.randint(0, height - crop_h)
            left = random.randint(0, width - crop_w)
            # 五选一且各占 20%：0/90/180/270 度或水平翻转，二者不叠加。
            augmentation = random.randrange(5)
            do_flip = augmentation == 4
            rot90_k = augmentation if augmentation < 4 else 0
        else:
            protocol = self.eval_spatial_protocol
            if protocol == "auto":
                protocol = "C" if self.is_sdsd else "R"
            if protocol == "F":
                # 全图原分辨率协议：不裁剪、不缩放到方形，供 ELoRA v2 任意长宽比推理使用。
                top, left = 0, 0
                crop_h, crop_w = height, width
            elif protocol == "C":
                crop_size = self.image_size
                if crop_size > min(height, width):
                    raise ValueError('Test crop exceeds image dimensions.')
                top = (height - crop_size) // 2
                left = (width - crop_size) // 2
                crop_h = crop_w = crop_size
            else:
                # R 协议：中心方形裁剪再缩放至 image_size x image_size。
                crop_size = min(height, width)
                top = (height - crop_size) // 2
                left = (width - crop_size) // 2
                crop_h = crop_w = crop_size
            do_flip = False
            rot90_k = 0

        low_crop = low_t[:, top:top + crop_h, left:left + crop_w]
        normal_crop = normal_t[:, top:top + crop_h, left:left + crop_w]
        event_crop = self._crop_event(raw_or_voxel, top, left, crop_h, crop_w)

        if do_flip:
            low_crop = torch.flip(low_crop, dims=[2])
            normal_crop = torch.flip(normal_crop, dims=[2])
            event_crop = torch.flip(event_crop, dims=[2])

        if rot90_k:
            low_crop = torch.rot90(low_crop, rot90_k, dims=(-2, -1))
            normal_crop = torch.rot90(normal_crop, rot90_k, dims=(-2, -1))
            event_crop = torch.rot90(event_crop, rot90_k, dims=(-2, -1))

        target_size = None if (self.split != "train" and self.eval_spatial_protocol == "F") else self.image_size
        if target_size is not None and (crop_h != target_size or crop_w != target_size):
            low_crop = F.interpolate(low_crop.unsqueeze(0), size=(target_size, target_size), mode="bilinear", align_corners=False)[0]
            normal_crop = F.interpolate(normal_crop.unsqueeze(0), size=(target_size, target_size), mode="bilinear", align_corners=False)[0]
            event_crop = F.interpolate(event_crop.unsqueeze(0), size=(target_size, target_size), mode="nearest")[0]
        result = (low_crop, normal_crop, event_crop)
        if return_geometry:
            # 记录已抽取的几何参数，供 idea9 双极性/结构视图复用，禁止重新抽样。
            result += (dict(scale=scale, top=top, left=left, crop_h=crop_h,
                            crop_w=crop_w, flip=do_flip, rot90_k=rot90_k,
                            image_size=target_size),)
            if getattr(self, "event_denoise_ms", 0):
                result[3].update(event_denoise_ms=self.event_denoise_ms,
                                 event_denoise_time_unit=self.event_denoise_time_unit)
        return result

    def _scale_event(self, event, scale):
        if event.ndim == 3:
            return F.interpolate(event.unsqueeze(0), scale_factor=scale, mode="nearest")[0]
        event = event.clone()
        if event.numel() > 0:
            event[:, 1] = event[:, 1] * scale
            event[:, 2] = event[:, 2] * scale
        return event

    def _crop_event(self, event, top, left, crop_h, crop_w):
        if event.ndim == 3:
            return event[:, top:top + crop_h, left:left + crop_w].float()
        if event.numel() == 0:
            return torch.zeros(self.event_bins, crop_h, crop_w, dtype=torch.float32)

        # raw event 格式为 [t,x,y,p]。EGLol 中 x/y 命名有些混乱，这里按常规 x=列, y=行。
        x = event[:, 1]
        y = event[:, 2]
        mask = (x >= left) & (x < left + crop_w) & (y >= top) & (y < top + crop_h)
        crop_event = event[mask].clone()
        if crop_event.numel() == 0:
            return torch.zeros(self.event_bins, crop_h, crop_w, dtype=torch.float32)
        crop_event[:, 1] -= left
        crop_event[:, 2] -= top
        # 在 int64 精度下先转为相对时间，避免绝对时间戳转 float32 后低位丢失。
        event_start = crop_event[0, 0].clone()
        crop_event[:, 0] -= event_start
        if getattr(self, "event_denoise_ms", 0):
            from dataloaders.event_denoising import spatiotemporal_support_mask
            # 先固定原始裁区时钟；过滤后不能用残余事件重新拉伸 bin 边界。
            bounds = (crop_event[0, 0].clone(), crop_event[-1, 0].clone())
            keep = spatiotemporal_support_mask(crop_event.numpy(), crop_h, crop_w,
                                               self.event_denoise_ms, self.event_denoise_time_unit)
            return self._generate_voxel_grid(crop_event[torch.from_numpy(keep)], crop_h, crop_w,
                                             time_bounds=bounds)
        return self._generate_voxel_grid(crop_event, crop_h, crop_w)

    def _generate_voxel_grid(self, event, height, width, time_bounds=None):
        if not event.numel():
            return torch.zeros(self.event_bins, height, width, dtype=torch.float32)
        event_start, event_end = (event[0, 0], event[-1, 0]) if time_bounds is None else time_bounds
        relative_t = event[:, 0] - event_start
        # 此处时间戳已经相对化，可安全转换为 float32 计算时间 bin。
        denom = torch.clamp((event_end - event_start).to(torch.float32), min=1.0)
        ch = (relative_t.to(torch.float32) / denom * self.event_bins).long()
        ch.clamp_(0, self.event_bins - 1)
        ex = event[:, 1].long().clamp_(0, width - 1)
        ey = event[:, 2].long().clamp_(0, height - 1)
        ep = event[:, 3].float()
        ep[ep == 0] = -1.0

        voxel = torch.zeros(self.event_bins, height, width, dtype=torch.float32)
        voxel.index_put_((ch, ey, ex), ep, accumulate=True)
        return voxel

    def _normalize_event_voxel(self, event):
        denom = event.abs().mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        event = event / denom
        return event.clamp(-5.0, 5.0) / 5.0

    @staticmethod
    def _normalize_event_voxel_refinement(event, eps=1e-6):
        """按预训练 EventPyramidEncoder 分布，仅标准化非零 voxel 值。"""
        output = torch.zeros_like(event)
        nonzero_mask = event != 0
        values = event[nonzero_mask]
        if values.numel() == 0:
            return output
        mean = values.mean()
        std = values.std(unbiased=False)
        if not torch.isfinite(std) or std < eps:
            # 常数事件只携带计数而没有可稳定标准化的方差，置零最安全。
            return output
        output[nonzero_mask] = (values - mean) / (std + eps)
        return output
