"""Stage2/3 多优化器 AMP：累积结束后解缩放，独立跳步，统一更新 scale。"""
import logging
import math

import torch

from models.training_finite_checks import require_finite


class MultiOptimizerAMP:
    """借用 Accelerate 的 scaler，但显式管理 PyTorch 多优化器更新顺序。"""

    def __init__(self, accelerator, optimizers, schedulers, max_grad_norm, set_grads_to_none=False,
                 parameter_names=None):
        self.accelerator = accelerator
        self.optimizers = dict(optimizers)
        self.schedulers = dict(schedulers)
        # AcceleratedOptimizer.step 会自行 update；AMP 路径必须交给底层 optimizer。
        self.raw = {name: getattr(opt, "optimizer", opt) for name, opt in self.optimizers.items()}
        self.scaler = getattr(accelerator, "scaler", None)
        if self.scaler is not None and not self.scaler.is_enabled():
            self.scaler = None
        self.max_grad_norm = max_grad_norm
        self.set_grads_to_none = set_grads_to_none
        self.parameter_names = parameter_names or {}
        self.attempted_steps = 0
        self.updates = {name: 0 for name in self.raw}
        self.skipped = {name: 0 for name in self.raw}
        seen = set()
        self.parameters = {}
        for name, opt in self.raw.items():
            params = [p for group in opt.param_groups for p in group["params"]]
            ids = [id(p) for p in params]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError("AMP optimizers must own disjoint parameter sets.")
            seen.update(ids)
            self.parameters[name] = params

    def _any_rank(self, flag):
        value = torch.as_tensor(flag, device=self.accelerator.device, dtype=torch.int32)
        return bool(self.accelerator.reduce(value, reduction="sum").item())

    def step(self, *, step, batch=None):
        # 中间 micro-batch 不解缩放、不裁剪、不清空梯度，也不改变 scale。
        if not self.accelerator.sync_gradients:
            return {}
        scale_before = self.scaler.get_scale() if self.scaler is not None else 1.0
        scaler_before = self.scaler.state_dict() if self.scaler is not None else None
        overflow, norms, local_bad = {}, {}, {}
        for name, opt in self.raw.items():
            params = [p for p in self.parameters[name] if p.grad is not None]
            if self._any_rank(not params):
                raise RuntimeError(f"Optimizer {name} has no gradients on at least one rank.")
            if self.scaler is not None:
                self.scaler.unscale_(opt)
            flags = torch.stack([torch.isfinite(p.grad.detach()).all() for p in params])
            bad = self._any_rank(~flags.all())
            local_bad[name] = [self.parameter_names.get(id(params[i]), f"{name}.grad[{i}]")
                               for i, ok in enumerate(flags.cpu().tolist()) if not ok]
            if bad and self.scaler is None:
                require_finite(self.accelerator, ((f"{name}.{i}", p.grad) for i, p in enumerate(params)),
                               phase=f"{name}_gradient", step=step, batch=batch)
            norm = None
            if not bad:
                norm = torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            # 有限元素的范数也可能溢出；在任何 optimizer 更新前全卡共同判定。
            bad_norm = self._any_rank(norm is not None and not torch.isfinite(norm).item())
            if bad_norm and self.scaler is None:
                require_finite(self.accelerator, [(f"{name}_norm", norm)],
                               phase=f"{name}_unscaled_norm", step=step, batch=batch)
            overflow[name] = bad or bad_norm
            norms[name] = float(norm) if norm is not None and torch.isfinite(norm).item() else None

        # 每个 optimizer 独立决定是否更新；同一 optimizer 在所有 rank 一致跳步。
        for name, opt in self.raw.items():
            if not overflow[name]:
                if self.scaler is not None:
                    self.scaler.step(opt)
                else:
                    self.optimizers[name].step()
                self.updates[name] += 1
                self.schedulers[name].step()
            else:
                self.skipped[name] += 1

        if self.scaler is not None:
            self.scaler.update()  # 所有有效 optimizer 处理完毕后，仅调用一次。
            if any(overflow.values()):
                # update 的本地 found_inf 不一定包含其他 rank 的异常，或裁剪范数溢出。
                # 用公开 state_dict/load_state_dict 接口统一回退一次并重置增长计数；
                # 不访问 GradScaler 的私有 found_inf/optimizer 状态。
                scaler_before["scale"] = scale_before * self.scaler.get_backoff_factor()
                scaler_before["_growth_tracker"] = 0
                self.scaler.load_state_dict(scaler_before)
            scale_after = self.scaler.get_scale()
            if not math.isfinite(scale_after) or scale_after <= 0:
                raise FloatingPointError(f"Invalid AMP loss scale after step {step}: {scale_after}")
        else:
            scale_after = 1.0
        self.attempted_steps += 1
        logs = {"amp/scale_before": scale_before, "amp/loss_scale": scale_after}
        for name in self.raw:
            logs[f"amp/{name}_overflow"] = int(overflow[name])
            logs[f"amp/{name}_skipped_steps"] = self.skipped[name]
            logs[f"amp/{name}_updates"] = self.updates[name]
            if norms[name] is not None:
                logs[f"grad/{name}_norm"] = norms[name]
            if overflow[name]:
                logging.warning(
                    "[AMP] step=%s rank=%s optimizer=%s skipped; scale=%g->%g; bad_grad_names=%s",
                    step, self.accelerator.process_index, name, scale_before, scale_after,
                    local_bad[name][:8] or "another rank or nonfinite norm",
                )
        # 跳过的梯度同样必须丢弃，不能污染下一组累积。
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=self.set_grads_to_none)
        return logs

    def state_dict(self):
        return {"version": 1, "attempted_steps": self.attempted_steps,
                "updates": dict(self.updates), "skipped": dict(self.skipped)}

    def restore(self, checkpoint, *, fallback_step=0):
        """恢复计数和 scaler；旧 checkpoint 明确告警后使用新的默认 scale。"""
        state = checkpoint.get("additional_info", {}).get("amp_training_state")
        if state is not None:
            if state.get("version") != 1 or set(state["updates"]) != set(self.raw):
                raise ValueError("AMP checkpoint optimizer policy/version mismatch.")
            attempted = int(state["attempted_steps"])
            for name in self.raw:
                updates, skipped = int(state["updates"][name]), int(state["skipped"][name])
                if min(updates, skipped, attempted) < 0 or updates + skipped != attempted:
                    raise ValueError(f"Invalid AMP checkpoint counters for {name}.")
            self.attempted_steps = attempted
            self.updates = {name: int(state["updates"][name]) for name in self.raw}
            self.skipped = {name: int(state["skipped"][name]) for name in self.raw}
        else:
            # 旧训练采用严格检查，已完成的步数没有被 AMP 跳过。
            self.attempted_steps = fallback_step
            self.updates = {name: fallback_step for name in self.raw}
        saved_scaler = checkpoint.get("scaler_state_dict")
        if self.scaler is not None:
            if saved_scaler:
                self.scaler.load_state_dict(saved_scaler)
                logging.info("[Resume] Restored AMP scaler: scale=%g", self.scaler.get_scale())
            else:
                logging.warning("[Resume] Checkpoint has no AMP scaler state; starting a new scale=%g.",
                                self.scaler.get_scale())
        elif saved_scaler:
            logging.info("[Resume] Saved FP16 scaler is inactive in the current precision mode.")
