"""标准库测试：不加载模型，核查范围选择、指标汇总和失败后的文件保留。"""

import csv
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "checkpoint_range", ROOT / "test_event_film_lora_checkpoint_range.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class CheckpointRangeTests(unittest.TestCase):
    def test_requested_range_and_endpoint(self):
        self.assertEqual(evaluation.checkpoint_steps(10, 100, 20),
                         [10000, 30000, 50000, 70000, 90000])
        self.assertEqual(evaluation.checkpoint_steps(10, 30, 10), [10000, 20000, 30000])
        self.assertEqual(evaluation.checkpoint_steps(10, 15, 10), [10000])
        self.assertEqual(evaluation.checkpoint_steps(0, 2, 1), [0, 1000, 2000])
        self.assertEqual(evaluation.checkpoint_steps(7, 7, 3), [7000])
        # 覆盖 1k～10k 的每个整数间隔，且起止点均无需对齐到 10k。
        for interval in range(1, 11):
            with self.subTest(interval_k=interval):
                steps = evaluation.checkpoint_steps(3, 37, interval)
                self.assertEqual(steps[0], 3000)
                self.assertTrue(all(b - a == interval * 1000 for a, b in zip(steps, steps[1:])))
                self.assertLessEqual(steps[-1], 37000)
                self.assertGreater(steps[-1] + interval * 1000, 37000)
        for values in ((20, 10, 1), (1, 20, 0), (-1, 20, 1), (0, -1, 1),
                       (1, 20, -1), (1, 20, 1.5), (1.5, 20, 1), (1, 20.5, 1)):
            with self.assertRaises(ValueError):
                evaluation.checkpoint_steps(*values)

    def test_integer_k_evaluation_for_both_stages(self):
        # 用假评测器核查完整入口的权重选择、stage 透传和 CSV 步数，不加载模型。
        for stage in (2, 3):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                checkpoints = root / "checkpoints"
                checkpoints.mkdir()
                for step in (1000, 4000, 7000):
                    (checkpoints / f"model_{step}.pkl").touch()
                commands = []

                def fake_evaluator(command, check):
                    commands.append(command)
                    self.assertTrue(check)
                    self.assertEqual(command[command.index("--stage") + 1], str(stage))
                    destination = Path(command[command.index("--output_dir") + 1])
                    (destination / "metrics_event_film_ablation_overall.csv").write_text(
                        "mode,count,psnr_y,ssim_y,psnr_rgb,ssim_rgb,lpips,fid\n"
                        "correct,3,25,0.8,23,0.7,0.2,12\n", encoding="utf-8")

                output = root / "metrics"
                with patch.object(evaluation.subprocess, "run", side_effect=fake_evaluator):
                    evaluation.main([
                        "--training_result_dir", str(root), "--start_k", "1", "--end_k", "8",
                        "--interval_k", "3", "--output_dir", str(output),
                        "--stage", str(stage), "--ablation_modes", "correct",
                    ])
                self.assertEqual([
                    Path(command[command.index("--osediff_path") + 1]).name for command in commands
                ], ["model_1000.pkl", "model_4000.pkl", "model_7000.pkl"])
                with (output / "checkpoint_metrics.csv").open(newline="", encoding="utf-8") as handle:
                    self.assertEqual([row["step"] for row in csv.DictReader(handle)], ["1000", "4000", "7000"])

    def test_missing_checkpoints_and_final_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = Path(directory) / "checkpoints"
            checkpoint_dir.mkdir()
            (checkpoint_dir / "model_10000.pkl").touch()
            (checkpoint_dir / "model_final.pkl").touch()
            with self.assertRaisesRegex(ValueError, "model_20000.pkl"):
                evaluation.select_checkpoints(directory, [10000, 20000])
            selected = evaluation.select_checkpoints(directory, [10000, 20000], True)
            self.assertEqual([step for step, _ in selected], [10000])

    def test_single_mode_and_incomplete_metrics(self):
        args, forwarded, modes = evaluation.parse_args([
            "--training_result_dir", "run", "--start_k", "10", "--end_k", "20",
            "--output_dir", "metrics", "--ablation_modes", "correct",
            "--unet_lora_parts", "none",
        ])
        self.assertEqual(modes, ["correct"])
        self.assertEqual(forwarded, ["--unet_lora_parts", "none"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            path.write_text("mode,count,psnr,ssim,lpips\ncorrect,2,25,0.8,0.2\n", encoding="utf-8")
            with self.assertRaises(KeyError):
                evaluation.read_metrics(path, "model.pkl", 10000, ["correct"])

    def test_incremental_summary_and_temporary_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = root / "checkpoints"
            checkpoints.mkdir()
            for step in (10000, 20000):
                (checkpoints / f"model_{step}.pkl").touch()
            output = root / "metrics"
            commands = []

            def fake_evaluator(command, check):
                commands.append(command)
                self.assertTrue(check)
                self.assertEqual(Path(command[1]).name, "test_event_film_lora_metrics.py")
                self.assertIn("--calculate_fid", command)
                self.assertNotIn("--save_debug_vis", command)
                destination = Path(command[command.index("--output_dir") + 1])
                with (destination / "metrics_event_film_ablation_overall.csv").open(
                        "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["mode", "count", *evaluation.METRICS])
                    writer.writeheader()
                    for mode in ("correct", "zero"):
                        writer.writerow(dict(mode=mode, count=3, psnr_y=25, ssim_y=.8,
                                             psnr_rgb=23, ssim_rgb=.7, lpips=.2, fid=12))
                if len(commands) == 2:
                    raise subprocess.CalledProcessError(1, command)

            with patch.object(evaluation.subprocess, "run", side_effect=fake_evaluator):
                with self.assertRaises(subprocess.CalledProcessError):
                    evaluation.main([
                        "--training_result_dir", str(root), "--start_k", "10", "--end_k", "20",
                        "--output_dir", str(output), "--stage", "3",
                    ])
            self.assertEqual([path.name for path in output.iterdir()], ["checkpoint_metrics.csv"])
            with (output / "checkpoint_metrics.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["step"] for row in rows], ["10000", "10000"])
            self.assertEqual([row["mode"] for row in rows], ["correct", "zero"])
            self.assertEqual(set(rows[0]), set(evaluation.FIELDS))

    def test_outdoor_82k_to_100k_six_metrics(self):
        # 此次部署的十个权重必须全部覆盖，且 RGB 列不能误写为 Y 的数值。
        steps = evaluation.checkpoint_steps(82, 100, 2)
        self.assertEqual(steps, list(range(82000, 100001, 2000)))
        self.assertEqual(len(steps), 10)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = root / "checkpoints"
            checkpoints.mkdir()
            for step in steps:
                (checkpoints / f"model_{step}.pkl").touch()

            def fake_evaluator(command, check):
                self.assertTrue(check)
                self.assertEqual(command[command.index("--ablation_modes") + 1], "correct")
                destination = Path(command[command.index("--output_dir") + 1])
                (destination / "metrics_event_film_ablation_overall.csv").write_text(
                    "mode,count,psnr_y,ssim_y,psnr_rgb,ssim_rgb,lpips,fid\n"
                    "correct,2503,23,0.77,21,0.65,0.23,101\n", encoding="utf-8")

            output = root / "metrics"
            with patch.object(evaluation.subprocess, "run", side_effect=fake_evaluator):
                evaluation.main(["--training_result_dir", str(checkpoints), "--start_k", "82",
                                 "--end_k", "100", "--interval_k", "2", "--stage", "3",
                                 "--output_dir", str(output), "--ablation_modes", "correct"])
            self.assertEqual([p.name for p in output.iterdir()], ["checkpoint_metrics.csv"])
            with (output / "checkpoint_metrics.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(r["step"]) for r in rows], steps)
            self.assertTrue(all(r["psnr_y"] != r["psnr_rgb"] and r["ssim_y"] != r["ssim_rgb"] for r in rows))
            path = Path(directory) / "metrics.csv"
            path.write_text("mode,count,psnr_y,ssim_y,psnr_rgb,ssim_rgb,lpips,fid\n"
                            "correct,2503,23,0.77,21,0.65,0.23,101\n", encoding="utf-8")
            row = evaluation.read_metrics(path, "model_82000.pkl", 82000, ["correct"])[0]
            self.assertEqual(row["psnr_y"], 23)
            self.assertEqual(row["psnr_rgb"], 21)
            self.assertEqual(row["ssim_y"], .77)
            self.assertEqual(row["ssim_rgb"], .65)
            self.assertEqual(set(row), set(evaluation.FIELDS))
            # 旧的四指标 CSV 缺少通道含义，必须拒绝，不能补零或复用 Y 值。
            path.write_text("mode,count,psnr,ssim,lpips,fid\ncorrect,2503,23,.77,.23,101\n",
                            encoding="utf-8")
            with self.assertRaises(KeyError):
                evaluation.read_metrics(path, "model_82000.pkl", 82000, ["correct"])


if __name__ == "__main__":
    unittest.main()
