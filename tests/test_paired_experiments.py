import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import paired_experiments as queue
from tools.score_training_epochs import inference_headroom


class PairedExperimentsTest(unittest.TestCase):
    def setUp(self):
        self.cfg = queue.read_yaml(queue.REPO / "configs/paired_experiments.yml")
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def batches(self, gpu):
        key = "backbones" if gpu == 0 else "guidance"
        return {"gpu": gpu, "batches": dict.fromkeys(self.cfg[key], 6)}

    def test_all_jobs_and_controls_use_calibration_and_common_head(self):
        measured = self.batches(0)
        measured["batches"].update(repvit30=3, repvit14=3)
        arms = queue.make_plan(self.cfg, 0, measured)
        self.assertEqual([a["name"] for a in arms], ["control_b6", "control_b3", *self.cfg["backbones"]])
        for a in arms:
            config = queue.make_arm_config(self.cfg, a, "test", "pretrain", 10)
            self.assertEqual(config["TRAINER"]["BATCH_SIZE"], a["batch"])
            self.assertEqual(config["TRAINER"]["SAVE_EVERY_N_EPOCHS"], 1)
            self.assertEqual(config["DGIM"]["SHARED_HEAD_SEED"], 66)
        measured["batches"]["repvit14"] = 4
        with self.assertRaises(ValueError):
            queue.make_plan(self.cfg, 0, measured)

    def test_guidance_student_only_controls_share_strength_batch_and_schedule(self):
        measured = self.batches(1)
        measured["teacher_overrides"] = {"hard_negative": {"WEIGHT": .015}}
        arms = {a["name"]: a for a in queue.make_plan(self.cfg, 1, measured)}
        for name in ("hard_negative", "student_only"):
            pre = queue.make_arm_config(self.cfg, arms[name], "test", "pretrain", 10)
            fine = queue.make_arm_config(self.cfg, arms[name], "test", "finetune", 4)
            self.assertEqual(pre["TEACHER"]["WEIGHT"], .015)
            self.assertFalse(fine["TEACHER"]["ENABLED"])
        self.assertEqual(arms["student_only"]["teacher"]["MODE"], "decision_rank_student")

    def test_v20_fixed_backbone_batches_and_coarse_recompute_in_both_stages(self):
        profile_path = queue.REPO / "configs/paired_batches_v20.yml"
        self.cfg["batch_profile"] = queue.read_batch_profile(profile_path, 0)
        measured = self.batches(0)
        expected = dict(inception=8, pki=7, faster=8, mamba=7, repvit30=3, repvit14=3)
        engine = self.new_queue(0, measured)
        self.assertEqual({name: a["batch"] for name, a in engine.arms.items()},
                         {**expected, "control_b8": 8, "control_b7": 7, "control_b3": 3})
        for arm in engine.arms.values():
            for stage in ("pretrain", "finetune"):
                cfg = queue.make_arm_config(self.cfg, arm, "new", stage, 1)
                self.assertEqual(cfg["TRAINER"]["BATCH_SIZE"], arm["batch"])
                self.assertEqual(cfg["TRAINER"].get("CHECKPOINT_COARSE", False), arm["batch"] >= 7)
        engine.lower_batch("pki", "screen", "CUDA out of memory")
        self.assertEqual(engine.arms["pki"]["batch"], 7)
        self.assertIn("minimum batch 7", engine.state["failures"]["pki/screen"])
        self.assertNotIn("batch_overrides", engine.state)

    def test_v20_gpu1_uses_pilot_strengths_at_batch_eight(self):
        self.cfg["batch_profile"] = queue.read_batch_profile(queue.REPO / "configs/paired_batches_v20.yml", 1)
        measured = self.batches(1)
        measured["teacher_overrides"] = {name: {"WEIGHT": value} for name, value in (
            ("hard_negative", .015), ("positive_weight", .125), ("fine_windows", .25))}
        arms = queue.make_plan(self.cfg, 1, measured)
        self.assertTrue(all(arm["batch"] == 8 for arm in arms))
        self.assertEqual({a["name"]: a["teacher"]["WEIGHT"] for a in arms},
                         dict(control_b8=0., hard_negative=.015, student_only=.015,
                              positive_weight=.125, fine_windows=.25))
        self.assertEqual(set(measured["batches"].values()), {6})

    def test_fixed_batch_profile_requires_measured_eight_and_inherits_base(self):
        original = self.cfg
        self.cfg = queue.load_experiment_settings(queue.REPO / "configs/guidance_batch8.yml")
        self.assertEqual(self.cfg["trainer"], {**original["trainer"], "CHECKPOINT_COARSE": True})
        self.assertEqual(self.cfg["guidance"], original["guidance"])
        self.assertEqual(self.cfg["board_limit_gb"], original["board_limit_gb"])
        measured = self.batches(1)
        measured["batches"] = dict.fromkeys(measured["batches"], 8)
        for arm in queue.make_plan(self.cfg, 1, measured):
            for stage in ("pretrain", "finetune"):
                cfg = queue.make_arm_config(self.cfg, arm, "test_b8", stage, 4)
                self.assertEqual(cfg["TRAINER"]["BATCH_SIZE"], 8)
                self.assertTrue(cfg["TRAINER"]["CHECKPOINT_COARSE"])
        measured["batches"]["fine_windows"] = 7
        with self.assertRaisesRegex(ValueError, "fixed_physical_batch=8"):
            queue.make_plan(self.cfg, 1, measured)

    def test_fixed_batch_oom_records_failure_and_runs_next_arm_at_same_batch(self):
        self.cfg["fixed_physical_batch"] = 8
        measured = self.batches(1)
        measured["batches"] = dict.fromkeys(measured["batches"], 8)
        engine = self.new_queue(1, measured)
        seen = []
        def run(arm, tier, stage, parent=None):
            seen.append((arm["name"], stage, arm["batch"]))
            if arm["name"] == "hard_negative":
                raise queue.TrainingMemoryLimit("CUDA out of memory")
        with patch.object(engine, "stage", side_effect=run):
            engine.run_jobs([("hard_negative", "screen"), ("fine_windows", "screen")])
        self.assertEqual(seen, [("hard_negative", "pretrain", 8), ("fine_windows", "pretrain", 8),
                                ("fine_windows", "finetune", 8)])
        resumed = self.new_queue(1, measured)
        self.assertIn("minimum batch 8", resumed.state["failures"]["hard_negative/screen"])
        self.assertIn("fine_windows/screen", resumed.state["completed"])
        self.assertNotIn("batch_overrides", resumed.state)

    def test_selection_uses_matched_batch_and_only_600_on_both_stages(self):
        arms = [{"name": "A", "batch": 6, "result_name": "A__b6"}, {"name": "B", "batch": 4}]
        for name, metric, holdout in (("control_b6", .9, .9), ("A", .99, .99), ("A__b6", .88, .99),
                                     ("control_b4", .75, .75), ("B", .80, .01)):
            for stage, epoch in self.cfg["screen"].items():
                p = queue.score_path(self.root, name, "screen", stage, epoch)
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_text(json.dumps({"groups": {
                    "expanded_MRSI_dataset/ALL": [600, metric, 100*metric, 500, metric, 1-metric],
                    "proposed_test_dataset/ALL": [290, holdout, 100*holdout, 200, holdout, 1-holdout]}}))
        self.assertEqual(queue.select_winner(self.root, self.cfg, arms), "B")

    def new_queue(self, gpu, calibration=None):
        arms = queue.make_plan(self.cfg, gpu, calibration or self.batches(gpu))
        with patch.object(queue, "archive_digest", return_value="hash"), patch.object(queue, "query_card", return_value="uuid"):
            return queue.Queue(self.root, gpu, {"ablation_test_zip": "archive"}, self.cfg, arms)

    def test_only_fresh_training_oom_or_sampled_watchdog_triggers_batch_reduction(self):
        path = self.root / "train.log"
        path.write_bytes(b"torch.OutOfMemoryError: CUDA out of memory\n")
        start = path.stat().st_size
        with path.open("ab") as file:
            file.write(b"DataLoader timeout")
        failed = subprocess.CalledProcessError(1, "train")
        self.assertIsNone(queue.training_memory_error(failed, path, start))
        self.assertIn("memory", queue.training_memory_error(failed, path, 0))
        self.assertIsNone(queue.training_memory_error(RuntimeError("GPU 1 already at 29 GB"), path, 0))
        self.assertIn("sampled", queue.training_memory_error(RuntimeError("GPU 1 board budget: sampled 28.9"), path, 0))

    def test_evaluation_reserves_full_worker_and_total_board_headroom(self):
        start_free, required_free = inference_headroom(33.6e9, 28.85)
        self.assertAlmostEqual(required_free / 1e9, 4.75)
        self.assertAlmostEqual(start_free / 1e9, 9.75)

    def test_shuffled_oom_restarts_paired_variants_and_keeps_unaffected_results_on_resume(self):
        engine = self.new_queue(1)
        engine.state["completed"] = {f"{n}/screen": {} for n in engine.arms}
        engine.state["winner"] = "hard_negative"
        engine.arms["hard_negative_shuffled"] = {**engine.arms["hard_negative"], "name": "hard_negative_shuffled"}
        old = self.root / "hard_negative" / "old.ckpt"
        old.parent.mkdir()
        old.write_bytes(b"archive")
        with self.assertRaises(queue.QueueReplanned):
            engine.lower_batch("hard_negative_shuffled", "screen", "cuda oom")
        resumed = self.new_queue(1)
        self.assertEqual(old.read_bytes(), b"archive")
        self.assertEqual(resumed.arms["student_only"]["batch"], 5)
        self.assertEqual(queue.result_name(resumed.arms["hard_negative"]), "hard_negative__b5")
        self.assertIn("control_b5", resumed.arms)
        self.assertIn("control_b6/screen", resumed.state["completed"])
        self.assertIn("fine_windows/screen", resumed.state["completed"])
        self.assertNotIn("student_only/screen", resumed.state["completed"])
        self.assertEqual(len(resumed.state["memory_replans"]), 1)
        with patch.object(resumed, "stage", side_effect=AssertionError("completed arm should be skipped")):
            resumed.experiment("fine_windows", "screen")

    def test_deep_control_falls_back_for_winner_keeping_screen_for_other_same_batch_arms(self):
        engine = self.new_queue(0)
        engine.state["completed"] = {f"{n}/screen": {} for n in engine.arms}
        engine.state["winner"] = "inception"
        with self.assertRaises(queue.QueueReplanned):
            engine.lower_batch("control_b6", "deep", "sampled")
        self.assertEqual(engine.arms["inception"]["batch"], 5)
        self.assertEqual(engine.arms["pki"]["batch"], 6)
        self.assertIn("control_b6/screen", engine.state["completed"])
        self.assertIn("control_b6/deep", engine.state["unusable_controls"])
        engine.state["winner"] = "pki"
        with self.assertRaises(queue.QueueReplanned), patch.object(engine, "experiment", side_effect=AssertionError):
            engine.run_jobs([("control_b6", "deep")])
        self.assertEqual(engine.arms["pki"]["batch"], 5)
        with self.assertRaises(queue.QueueReplanned):
            engine.lower_batch("repvit30", "screen", "cuda oom")
        self.assertEqual(engine.arms["repvit14"]["batch"], 5)
        self.assertIn("faster/screen", engine.state["completed"])

    def test_failed_screen_control_replaces_all_arms_at_that_batch_and_floor_is_finite(self):
        measured = self.batches(1)
        measured["batches"] = dict.fromkeys(measured["batches"], 2)
        engine = self.new_queue(1, measured)
        with self.assertRaises(queue.QueueReplanned):
            engine.lower_batch("control_b2", "screen", "sampled")
        self.assertTrue(all(a["batch"] == 1 for a in engine.arms.values()))
        engine.lower_batch("control_b1", "screen", "sampled")
        self.assertIn("minimum batch", engine.state["failures"]["control_b1/screen"])
        self.assertEqual(len(engine.state["memory_replans"]), 1)

    def test_mandatory_jobs_and_shuffled_winner_precede_extensions(self):
        measured = self.batches(1)
        engine = queue.Queue.__new__(queue.Queue)
        engine.settings, engine.gpu, engine.root = self.cfg, 1, self.root
        engine.state = {"completed": {}, "failures": {}}
        engine.arms = {a["name"]: a for a in queue.make_plan(self.cfg, 1, measured)}
        jobs = []
        def record(entries):
            jobs.extend(entries)
            engine.state["completed"].update({f"{n}/{s}": {} for n,s in entries})
        engine.log = lambda _: None
        engine.run_jobs = record
        with patch.object(queue, "select_winner", return_value="fine_windows"):
            engine.run()
        self.assertEqual(jobs, [(n,"screen") for n in ["control_b6", *self.cfg["guidance"],
                                                      "fine_windows_shuffled"]]
                         + [("control_b6","deep"), ("fine_windows","deep")])
        self.assertTrue(engine.arms["fine_windows_shuffled"]["teacher"]["SHUFFLE"])
        self.assertEqual(queue.experiment_name("x","deep","pretrain"), "x")
        self.assertEqual(queue.experiment_name("x","deep","finetune"), "x_deep")

    def test_each_checkpoint_is_scored_once_then_extended_from_correct_stage(self):
        engine = queue.Queue.__new__(queue.Queue)
        engine.root = self.root / "run"
        engine.root.mkdir()
        engine.gpu, engine.settings = 1, {**self.cfg, "screen": {"pretrain": 2, "finetune": 1},
                                          "deep": {"pretrain": 3, "finetune": 1}}
        engine.paths = {"checkpoint_dir": str(self.root/"weights"), "ablation_test_zip": "archive"}
        engine.env, engine.test_hash, engine.log = {}, "hash", lambda _: None
        arm = queue.make_arm_spec(self.cfg, 1, "fine_windows", 5)
        seen = []
        def fake_train(cmd, cwd, env, stream, gpu, limit):
            cfg = queue.read_yaml(cmd[cmd.index("--config")+1])
            name, stage = cfg["TRAINER"]["EXP_NAME"], cfg["TRAINER"]["STAGE"]
            epoch = int(cmd[cmd.index("--stop-after-epoch")+1])
            if epoch > 1:
                self.assertIn(f"epoch={epoch-1:03d}-", cmd[cmd.index("--resume")+1])
            elif stage == "finetune":
                parent_epoch = 3 if name.endswith("_deep") else 2
                self.assertIn(f"epoch={parent_epoch:03d}-", cmd[cmd.index("--pretrained")+1])
            p = self.root / "weights" / name / stage / "run" / f"epoch={epoch:03d}-step={epoch:07d}.ckpt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            seen.append(("train", name, stage, epoch))
            return 27.1
        def fake_score(p, archive, output, sha, gpu, diagnostics, board_limit_gb):
            name, stage = p.parents[2].name, p.parents[1].name
            epoch = int(p.name.split("-")[0].split("=")[1])
            self.assertEqual(gpu, 1)
            self.assertTrue(diagnostics)
            self.assertEqual(board_limit_gb, self.cfg["board_limit_gb"])
            seen.append(("score", name, stage, epoch))
            return dict(physical_gpu=gpu, checkpoint=str(p), checkpoint_mtime_ns=p.stat().st_mtime_ns,
                        zip_sha256=sha, metrics={"pairs": 890, "pre": .8, "ncm": 900.})
        with patch("tools.board_budget.run_limited", side_effect=fake_train), \
                patch.object(queue, "score_one", side_effect=fake_score), \
                patch.object(queue, "publish_epoch_workbook"), \
                patch.object(queue, "epoch_losses", return_value={"loss_match": 1.}):
            for tier in ("screen", "screen", "deep"):
                p = engine.stage(arm, tier, "pretrain")
                engine.stage(arm, tier, "finetune", p)
        self.assertEqual([t[0] for t in seen], ["train", "score"]*5)
        self.assertEqual([(t[1], t[2], t[3]) for t in seen if t[0]=="train"], [
            ("fine_windows","pretrain",1), ("fine_windows","pretrain",2), ("fine_windows","finetune",1),
            ("fine_windows","pretrain",3), ("fine_windows_deep","finetune",1)])


if __name__ == "__main__":
    unittest.main()
