"""用真实 GradScaler 验证多优化器跳步、增长频率、累积和恢复。"""
import ast
import copy
import io
import importlib.util
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path

import torch

from models.training_amp import MultiOptimizerAMP


class AcceleratorStub:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    process_index = 0
    sync_gradients = True

    def __init__(self, scaler):
        self.scaler = scaler

    def reduce(self, value, reduction):
        return value


class OptimizerWrapper:
    """模拟 Accelerate 的底层 optimizer 入口；AMP 不应调用 wrapper.step。"""
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.step_calls = 0

    def step(self):
        self.step_calls += 1
        self.optimizer.step()

    def zero_grad(self, **kwargs):
        self.optimizer.zero_grad(**kwargs)


def make_scaler(device, **kwargs):
    if device.type == "cuda":
        return torch.cuda.amp.GradScaler(**kwargs)
    if not hasattr(torch.amp, "GradScaler"):
        raise unittest.SkipTest("CPU GradScaler needs newer PyTorch; use CUDA on torch 2.0.")
    return torch.amp.GradScaler("cpu", **kwargs)


def build(scaled=True, device=None, growth_interval=2):
    device = device or AcceleratorStub.device
    scaler = make_scaler(device, init_scale=8, growth_interval=growth_interval) if scaled else None
    accelerator = AcceleratorStub(scaler)
    accelerator.device = device
    params = {name: torch.nn.Parameter(torch.tensor([1.0], device=device))
              for name in ("generator", "regularizer")}
    opts = {name: OptimizerWrapper(torch.optim.SGD([p], lr=0.1)) for name, p in params.items()}
    schedulers = {name: torch.optim.lr_scheduler.StepLR(opt.optimizer, step_size=10)
                  for name, opt in opts.items()}
    controller = MultiOptimizerAMP(accelerator, opts, schedulers, 100.0, set_grads_to_none=True)
    return accelerator, params, opts, schedulers, controller


def backward(accelerator, params, divisor=1):
    for p in params.values():
        loss = p.square().sum() / divisor
        (accelerator.scaler.scale(loss) if accelerator.scaler else loss).backward()


def distributed_worker(rank, rendezvous, use_cuda):
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    torch.distributed.init_process_group("nccl" if use_cuda else "gloo", init_method=rendezvous, rank=rank,
                                         world_size=2, timeout=timedelta(seconds=40))
    try:
        acc, params, _, schedulers, ctl = build(device=device, growth_interval=1)
        acc.process_index = rank
        def reduce(value, reduction):
            torch.distributed.all_reduce(value)
            return value
        acc.reduce = reduce
        backward(acc, params)
        if rank == 1:
            params["generator"].grad.fill_(float("inf"))
        result = ctl.step(step=1)
        assert result["amp/generator_overflow"] == 1
        assert result["amp/regularizer_overflow"] == 0
        assert params["generator"].item() == 1.0
        assert abs(params["regularizer"].item() - 0.8) < 1e-6
        assert acc.scaler.get_scale() == 4.0
        assert acc.scaler.state_dict()["_growth_tracker"] == 0
        assert schedulers["generator"].last_epoch == 0
        assert schedulers["regularizer"].last_epoch == 1
        backward(acc, params)
        ctl.step(step=2)
        assert acc.scaler.get_scale() == 8.0
    finally:
        torch.distributed.destroy_process_group()


class AMPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @unittest.skipUnless(importlib.util.find_spec("accelerate"), "Accelerate is not installed")
    def test_accelerate_prepared_adamw_and_accumulation(self):
        from accelerate import Accelerator
        acc = Accelerator(cpu=not torch.cuda.is_available(), mixed_precision="fp16",
                          gradient_accumulation_steps=2)
        acc.scaler = make_scaler(acc.device, init_scale=8, growth_interval=2)
        models = [torch.nn.Linear(1, 1) for _ in range(2)]
        opts = [torch.optim.AdamW(model.parameters(), lr=0.001) for model in models]
        schedulers = [torch.optim.lr_scheduler.StepLR(opt, 10) for opt in opts]
        gen, reg, opt, opt_reg, sched, sched_reg = acc.prepare(*models, *opts, *schedulers)
        ctl = MultiOptimizerAMP(acc, {"generator": opt, "regularizer": opt_reg},
                                {"generator": sched, "regularizer": sched_reg}, 1.0)
        for i in range(4):
            with acc.accumulate(gen, reg):
                for model in (gen, reg):
                    acc.backward(model(torch.ones(1, 1, device=acc.device)).square().mean())
                if i == 3:
                    next(gen.parameters()).grad.fill_(float("inf"))
                if acc.sync_gradients:
                    ctl.step(step=i // 2 + 1)
        self.assertEqual(ctl.updates, {"generator": 1, "regularizer": 2})
        self.assertEqual(acc.scaler.get_scale(), 4)
        self.assertEqual(sched.state_dict()["last_epoch"], 1)
        self.assertEqual(sched_reg.state_dict()["last_epoch"], 2)
        self.assertEqual(int(opt.optimizer.state[next(gen.parameters())]["step"]), 1)
        acc.end_training()

    def test_growth_once_per_effective_batch(self):
        acc, params, opts, _, ctl = build()
        backward(acc, params)
        ctl.step(step=1)
        self.assertEqual(acc.scaler.get_scale(), 8)
        backward(acc, params)
        ctl.step(step=2)
        self.assertEqual(acc.scaler.get_scale(), 16)
        self.assertEqual(ctl.updates, {"generator": 2, "regularizer": 2})
        self.assertEqual([x.step_calls for x in opts.values()], [0, 0])

    def test_independent_skip_backoff_and_recovery(self):
        acc, params, _, schedulers, ctl = build()
        backward(acc, params)
        ctl.step(step=1)
        old_gen = params["generator"].detach().clone()
        old_epoch = schedulers["generator"].last_epoch
        backward(acc, params)
        params["generator"].grad.fill_(float("nan"))
        result = ctl.step(step=2)
        torch.testing.assert_close(params["generator"], old_gen)
        self.assertEqual(schedulers["generator"].last_epoch, old_epoch)
        self.assertEqual(schedulers["regularizer"].last_epoch, old_epoch + 1)
        self.assertEqual(acc.scaler.get_scale(), 4)
        self.assertEqual(acc.scaler.state_dict()["_growth_tracker"], 0)
        self.assertNotIn("grad/generator_norm", result)
        self.assertTrue(all(p.grad is None for p in params.values()))
        backward(acc, params)
        ctl.step(step=3)
        self.assertEqual(acc.scaler.get_scale(), 4)
        self.assertEqual(ctl.skipped["generator"], 1)

    def test_both_optimizers_overflow_backoff_only_once(self):
        acc, params, _, schedulers, ctl = build()
        backward(acc, params)
        for p in params.values():
            p.grad.fill_(float("inf"))
        ctl.step(step=1)
        self.assertEqual(acc.scaler.get_scale(), 4)
        self.assertEqual(ctl.updates, {"generator": 0, "regularizer": 0})
        self.assertTrue(all(s.last_epoch == 0 for s in schedulers.values()))

    def test_real_float16_backward_overflow(self):
        acc, params, _, _, ctl = build()
        # 前向及 loss 有限，但缩放后的反向中间值超出 FP16 范围。
        with torch.autocast(device_type=acc.device.type, dtype=torch.float16):
            value = torch.nn.functional.linear(torch.tensor([[200.0]], device=acc.device),
                                               params["generator"].view(1, 1))
            loss = value.float().square().mean()
        self.assertTrue(torch.isfinite(loss))
        acc.scaler.scale(loss).backward()
        acc.scaler.scale(params["regularizer"].square().sum()).backward()
        self.assertFalse(torch.isfinite(params["generator"].grad).all())
        ctl.step(step=1)
        self.assertEqual(acc.scaler.get_scale(), 4)
        backward(acc, params)
        ctl.step(step=2)
        self.assertEqual(ctl.updates["generator"], 1)

    def test_accumulation_does_not_unscale_or_clear_early(self):
        acc, params, _, _, ctl = build()
        acc.sync_gradients = False
        backward(acc, params, divisor=2)
        before = params["generator"].grad.clone()
        self.assertEqual(ctl.step(step=1), {})
        torch.testing.assert_close(params["generator"].grad, before)
        self.assertEqual(acc.scaler.get_scale(), 8)
        acc.sync_gradients = True
        backward(acc, params, divisor=2)
        result = ctl.step(step=1)
        self.assertAlmostEqual(result["grad/generator_norm"], 2.0)
        self.assertAlmostEqual(params["generator"].item(), 0.8, places=6)

    def test_nonfinite_clip_norm_also_backs_off(self):
        acc, params, _, _, ctl = build()
        backward(acc, params)
        # 两个有限元素的平方和可溢出 float32；不能把这次当作正常 scale 增长。
        extra = torch.nn.Parameter(torch.ones(2, device=acc.device))
        opt = torch.optim.SGD([extra], lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, 1)
        ctl = MultiOptimizerAMP(acc, {"generator": opt}, {"generator": scheduler}, 1.0)
        extra.grad = torch.full_like(extra, 1e30)
        result = ctl.step(step=1)
        self.assertEqual(result["amp/generator_overflow"], 1)
        self.assertEqual(acc.scaler.get_scale(), 4)
        torch.testing.assert_close(extra, torch.ones_like(extra))

    def test_no_scaler_keeps_strict_failure(self):
        acc, params, _, schedulers, ctl = build(scaled=False)
        backward(acc, params)
        params["regularizer"].grad.fill_(float("inf"))
        with self.assertRaises(FloatingPointError):
            ctl.step(step=1)
        self.assertEqual(params["generator"].item(), 1)
        self.assertEqual(schedulers["generator"].last_epoch, 0)

    def test_checkpoint_roundtrip_matches_uninterrupted(self):
        acc, params, opts, schedulers, ctl = build()
        backward(acc, params)
        ctl.step(step=1)
        saved = {"scaler_state_dict": acc.scaler.state_dict(),
                 "additional_info": {"amp_training_state": ctl.state_dict()},
                 "weights": {k: p.detach().clone() for k, p in params.items()},
                 "optimizers": {k: copy.deepcopy(o.optimizer.state_dict()) for k, o in opts.items()},
                 "schedulers": {k: copy.deepcopy(s.state_dict()) for k, s in schedulers.items()}}
        buffer = io.BytesIO()
        torch.save(saved, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=False)
        acc2, params2, opts2, schedulers2, ctl2 = build()
        for name in params:
            params2[name].data.copy_(saved["weights"][name])
            opts2[name].optimizer.load_state_dict(saved["optimizers"][name])
            schedulers2[name].load_state_dict(saved["schedulers"][name])
        ctl2.restore(saved)
        for a, p, c in ((acc, params, ctl), (acc2, params2, ctl2)):
            backward(a, p)
            c.step(step=2)
        self.assertEqual(acc.scaler.state_dict(), acc2.scaler.state_dict())
        self.assertEqual(ctl.state_dict(), ctl2.state_dict())
        for name in params:
            torch.testing.assert_close(params[name], params2[name])

    def test_old_checkpoint_warns_and_preserves_step_counters(self):
        acc, _, _, _, ctl = build()
        with self.assertLogs(level="WARNING") as caught:
            ctl.restore({}, fallback_step=3000)
        self.assertIn("no AMP scaler state", caught.output[0])
        self.assertEqual(ctl.updates["generator"], 3000)
        self.assertEqual(acc.scaler.get_scale(), 8)

    def test_entry_saves_scaler_and_counters_at_both_save_sites(self):
        path = Path(__file__).resolve().parents[1] / "train_event_film_lora_osediff.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "save_model"]
        self.assertEqual(len(calls), 2)
        for call in calls:
            keywords = {k.arg: k.value for k in call.keywords}
            self.assertEqual(ast.unparse(keywords["scaler"]), "amp_steps.scaler")
            self.assertIn("amp_training_state", ast.unparse(keywords["additional_info"]))

    def test_one_rank_overflow_skips_same_optimizer_on_both_ranks(self):
        if not torch.distributed.is_available():
            self.skipTest("Distributed unavailable")
        use_cuda = torch.cuda.device_count() >= 2 and torch.distributed.is_nccl_available()
        if not use_cuda and (not torch.distributed.is_gloo_available() or not hasattr(torch.amp, "GradScaler")):
            self.skipTest("Need two CUDA GPUs or CPU GradScaler with Gloo")
        with tempfile.TemporaryDirectory() as folder:
            context = torch.multiprocessing.spawn(distributed_worker,
                args=((Path(folder) / "store").as_uri(), use_cuda), nprocs=2, join=False)
            deadline = time.monotonic() + 90
            try:
                while not context.join(timeout=1):
                    if time.monotonic() >= deadline:
                        self.fail("Two-rank AMP test exceeded 90 seconds.")
            finally:
                for process in context.processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
