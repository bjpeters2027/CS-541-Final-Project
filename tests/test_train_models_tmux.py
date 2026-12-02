from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from scripts import train_models_tmux as launcher


class TmuxLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.root = Path(self.temp.name)
        self.baseline = self.root / "baseline winner.yaml"
        self.embeddings = self.root / "embedding studies"
        self.logs = self.root / "training logs"
        self.baseline.write_text("{}")
        for name in launcher.MODEL_CHOICES:
            if name != "baseline":
                path = self.embeddings / name / "best_config.yaml"
                path.parent.mkdir(parents=True)
                path.write_text("{}")
        self.args = [
            "--baseline-config", str(self.baseline),
            "--embedding-dir", str(self.embeddings),
            "--prefix", "test-training", "--log-dir", str(self.logs),
        ]

    def run_main(self, extra=(), *, existing=None):
        def tmux(command, **kwargs):
            if command[1] == "has-session":
                code = 0 if command[-1] == f"={existing}" else 1
            else:
                code = 0
            return subprocess.CompletedProcess(command, code, stderr="")

        with (
            patch.object(launcher, "ROOT", self.root),
            patch.object(launcher.shutil, "which", return_value="/usr/bin/tmux"),
            patch.object(launcher, "validate_configs") as validate,
            patch.object(launcher.subprocess, "run", side_effect=tmux) as run,
            redirect_stdout(StringIO()) as output,
        ):
            result = launcher.main([*self.args, *extra])
        return result, run, validate, output.getvalue()

    def test_dry_run_previews_five_models_without_launching(self):
        result, run, validate, output = self.run_main(["--dry-run"])
        self.assertEqual(result, 0)
        run.assert_not_called()
        self.assertEqual(len(validate.call_args.args[0]), 5)
        self.assertIn("Dry run", output)
        self.assertFalse(self.logs.exists())

    def test_launches_five_correctly_quoted_workers(self):
        result, run, _, _ = self.run_main()
        self.assertEqual(result, 0)
        commands = [call.args[0] for call in run.call_args_list]
        sessions = [command for command in commands if command[1] == "new-session"]
        self.assertEqual(len(sessions), 5)
        self.assertEqual(
            {command[command.index("-s") + 1] for command in sessions},
            {f"test-training-{name}" for name in launcher.MODEL_CHOICES},
        )
        for command in sessions:
            worker = shlex.split(command[-1])
            self.assertEqual(worker[0], sys.executable)
            self.assertIn("--worker", worker)
            config = worker[worker.index("--config") + 1]
            self.assertTrue(Path(config).is_file())
            self.assertIn(" ", config)
            self.assertIn("-e", command)
            self.assertEqual(worker[worker.index("--log-dir") + 1], str(self.logs))

    def test_missing_winner_stops_before_validation_or_tmux(self):
        (self.embeddings / "bert_cosine" / "best_config.yaml").unlink()
        with (
            patch.object(launcher, "ROOT", self.root),
            patch.object(launcher.shutil, "which", return_value="/usr/bin/tmux"),
            patch.object(launcher, "validate_configs") as validate,
            patch.object(launcher.subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "bert_cosine"):
                launcher.main(self.args)
        validate.assert_not_called()
        run.assert_not_called()

    def test_invalid_config_stops_before_tmux(self):
        with (
            patch.object(launcher, "ROOT", self.root),
            patch.object(launcher.shutil, "which", return_value="/usr/bin/tmux"),
            patch.object(launcher, "validate_configs", side_effect=ValueError("invalid embeddings")),
            patch.object(launcher.subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(ValueError, "invalid embeddings"):
                launcher.main(self.args)
        run.assert_not_called()

    def test_existing_session_stops_before_any_new_sessions(self):
        commands = []

        def tmux(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stderr="")

        with (
            patch.object(launcher, "ROOT", self.root),
            patch.object(launcher.shutil, "which", return_value="/usr/bin/tmux"),
            patch.object(launcher, "validate_configs"),
            patch.object(launcher.subprocess, "run", side_effect=tmux),
            redirect_stdout(StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "Session already exists"):
                launcher.main(self.args)
        self.assertTrue(all(command[1] == "has-session" for command in commands))

    def test_existing_output_is_not_overwritten(self):
        self.logs.mkdir()
        log = self.logs / "baseline.log"
        log.write_text("existing run")
        with (
            patch.object(launcher, "ROOT", self.root),
            patch.object(launcher.shutil, "which", return_value="/usr/bin/tmux"),
            patch.object(launcher, "validate_configs"),
            patch.object(launcher.subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(FileExistsError, "Outputs already exist"):
                launcher.main(self.args)
        run.assert_not_called()
        self.assertEqual(log.read_text(), "existing run")

    def test_training_commands_cover_all_five_models(self):
        for name, (model, choices) in launcher.MODEL_CHOICES.items():
            with self.subTest(name=name):
                job = launcher.Job(name, self.baseline, "test", self.logs)
                self.assertEqual(
                    job.training_command(),
                    [sys.executable, "-u", "-m", "src.train", f"test_{name}",
                     model, *choices, "--config", str(self.baseline)],
                )

    def test_worker_logs_and_propagates_training_failure(self):
        process = unittest.mock.MagicMock()
        process.__enter__.return_value = process
        process.stdout = ["synthetic training error\n"]
        process.wait.return_value = 7
        job = launcher.Job("baseline", self.baseline, "test", self.logs)
        with (
            patch.object(launcher, "LOCK_FILE", self.root / "gpu.lock"),
            patch.dict(os.environ, {"TMUX_PANE": ""}),
            patch.object(launcher.subprocess, "Popen", return_value=process),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(launcher.run_worker(job), 7)
        text = job.log.read_text()
        self.assertIn("synthetic training error", text)
        self.assertIn("TRAINING FAILED", text)
        self.assertIn("exit status 7", text)

    def test_shared_lock_serializes_workers(self):
        active = 0
        peak = 0
        guard = threading.Lock()

        class FakeProcess:
            stdout = ["synthetic training\n"]

            def __enter__(self):
                nonlocal active, peak
                with guard:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.05)
                return self

            def __exit__(self, *args):
                nonlocal active
                with guard:
                    active -= 1

            def wait(self):
                return 0

        jobs = [
            launcher.Job(name, self.baseline, "test", self.logs)
            for name in ("baseline", "bert_cosine")
        ]
        with (
            patch.object(launcher, "LOCK_FILE", self.root / "gpu.lock"),
            patch.dict(os.environ, {"TMUX_PANE": ""}),
            patch.object(launcher.subprocess, "Popen", side_effect=lambda *a, **k: FakeProcess()),
            redirect_stdout(StringIO()),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            results = list(pool.map(launcher.run_worker, jobs))
        self.assertEqual(results, [0, 0])
        self.assertEqual(peak, 1)
        for job in jobs:
            self.assertIn("Training completed successfully", job.log.read_text())

    @unittest.skipUnless(shutil.which("tmux"), "tmux is not installed")
    def test_real_tmux_worker_retains_finished_pane_and_log(self):
        tmux = shutil.which("tmux")
        if tmux is None:
            raise unittest.SkipTest("tmux is not installed")
        socket = f"cs541-test-{self.root.name}"
        wrapper_dir = self.root / "bin"
        wrapper_dir.mkdir()
        wrapper = wrapper_dir / "tmux"
        wrapper.write_text(
            f"#!/bin/sh\nexec {shlex.quote(tmux)} -L {shlex.quote(socket)} \"$@\"\n"
        )
        wrapper.chmod(0o755)
        code = (
            "from pathlib import Path; from unittest.mock import patch; "
            "from scripts import train_models_tmux as m; "
            f"m.LOCK_FILE = Path({str(self.root / 'gpu.lock')!r}); "
            f"job = m.Job('baseline', Path({str(self.baseline)!r}), "
            f"'test', Path({str(self.logs)!r})); "
            f"command = [{sys.executable!r}, '-c', \"print('synthetic training only')\"]; "
            "context = patch.object(m.Job, 'training_command', return_value=command); "
            "context.start(); raise SystemExit(m.run_worker(job))"
        )
        command = shlex.join([sys.executable, "-c", code])
        try:
            subprocess.run(
                [tmux, "-L", socket, "new-session", "-d", "-s", "synthetic",
                 "-c", str(launcher.ROOT), "-e",
                 f"PATH={wrapper_dir}:{os.environ.get('PATH', '')}", command],
                check=True,
            )
            log = self.logs / "baseline.log"
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if log.is_file() and "Training completed successfully" in log.read_text():
                    break
                time.sleep(0.05)
            self.assertTrue(log.is_file(), "Synthetic worker did not create its log.")
            self.assertIn("synthetic training only", log.read_text())
            self.assertIn("Training completed successfully", log.read_text())
            deadline = time.monotonic() + 5
            pane = ""
            while time.monotonic() < deadline:
                pane = subprocess.run(
                    [tmux, "-L", socket, "display-message", "-p", "-t", "synthetic",
                     "#{pane_dead}:#{pane_dead_status}"],
                    check=True, capture_output=True, text=True,
                ).stdout.strip()
                if pane == "1:0":
                    break
                time.sleep(0.05)
            self.assertEqual(pane, "1:0")
        finally:
            subprocess.run(
                [tmux, "-L", socket, "kill-server"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )


if __name__ == "__main__":
    unittest.main()
