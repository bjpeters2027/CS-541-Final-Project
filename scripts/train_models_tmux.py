"""Train five winning configurations in separate tmux sessions sharing a GPU lock."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_CHOICES = {
    "baseline": ("cnn_noembed", ()),
    "word2vec_cross_entropy": ("cnn_embed", ("1", "1")),
    "word2vec_cosine": ("cnn_embed", ("1", "2")),
    "bert_cross_entropy": ("cnn_embed", ("2", "1")),
    "bert_cosine": ("cnn_embed", ("2", "2")),
}
LOCK_FILE = ROOT / "logs" / "training" / "gpu.lock"


@dataclass(frozen=True)
class Job:
    name: str
    config: Path
    prefix: str
    log_dir: Path

    @property
    def session(self) -> str:
        return f"{self.prefix}-{self.name}"

    @property
    def experiment(self) -> str:
        return f"{self.prefix}_{self.name}"

    @property
    def log(self) -> Path:
        return self.log_dir / f"{self.name}.log"

    def training_command(self) -> list[str]:
        model, choices = MODEL_CHOICES[self.name]
        return [
            sys.executable, "-u", "-m", "src.train", self.experiment,
            model, *choices, "--config", str(self.config),
        ]


def validate_configs(jobs: list[Job]) -> None:
    from src.cnn_embed import load_class_embeddings, normalize_embeddings
    from src.train import initialize_criterion
    from src.utils.enums.embedding_enums import Embedding
    from src.utils.load_config import load_config
    from src.utils.load_data import close_loaders, load_data
    from config import SPLITS_DIR
    import torch

    if not torch.cuda.is_available():
        raise ValueError("CUDA GPU unavailable in the selected Python environment.")
    vocabularies = []
    for job in jobs:
        config = load_config(job.config)
        if config["training_args"]["epochs"] < 1:
            raise ValueError(f"{job.name}: epochs must be positive.")
        split_path = Path(config["data"]["seen_classes"])
        if not split_path.is_absolute() and not split_path.exists():
            split_path = SPLITS_DIR / split_path
        split = json.loads(split_path.read_text())
        classes = split["classes"] if isinstance(split, dict) else split
        vocabularies.append(tuple(entry["wnid"] for entry in classes))
        _, choices = MODEL_CHOICES[job.name]
        initialize_criterion(choices[-1] if choices else "1", config["hyperparameters"])
        if choices:
            embedding = Embedding.WORD2VEC if choices[0] == "1" else Embedding.BERT
            tensor = normalize_embeddings(load_class_embeddings(embedding, config))
            if tensor.shape[0] != len(classes):
                raise ValueError(f"{job.name}: embedding rows do not match seen classes.")
        elif config["model"]["num_classes"] != len(classes):
            raise ValueError("baseline: num_classes does not match seen classes.")
        loaders = load_data(
            config["data"], config["training_args"]["batch_size"], config.get("seed", 541)
        )
        try:
            counts = [len(loader.dataset) for loader in loaders]
            print(f"Validated {job.name}: {len(classes)} classes; train/test/val={counts}")
        finally:
            close_loaders(*loaders)
    if len(set(vocabularies)) > 1:
        print(
            "WARNING: models use different class vocabularies; their accuracies "
            "are not directly comparable. Supply a matched baseline config if needed.",
            file=sys.stderr,
        )


def run_worker(job: Job) -> int:
    pane = os.environ.get("TMUX_PANE")
    if pane:
        subprocess.run(
            ["tmux", "set-option", "-w", "-t", pane, "remain-on-exit", "on"],
            check=True,
        )
    job.log.parent.mkdir(parents=True, exist_ok=True)
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with job.log.open("x", buffering=1) as log, LOCK_FILE.open("a") as lock:
        def report(message: str) -> None:
            print(message, flush=True)
            print(message, file=log, flush=True)

        report(f"Waiting for GPU lock: {LOCK_FILE}")
        fcntl.flock(lock, fcntl.LOCK_EX)
        command = job.training_command()
        report(f"Starting: {shlex.join(command)}")
        with subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        ) as process:
            if process.stdout is None:
                raise RuntimeError("Training output pipe was not created.")
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            result = process.wait()
        report(
            f"Training completed successfully: {job.experiment}"
            if result == 0 else f"TRAINING FAILED: {job.experiment}; exit status {result}"
        )
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", type=Path, default=Path("data/tuning/baseline/best_config.yaml"))
    parser.add_argument("--embedding-dir", type=Path, default=Path("data/tuning/embeddings-covered-accuracy"))
    parser.add_argument("--prefix", default=f"train-{datetime.now():%Y%m%d-%H%M%S}")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", choices=MODEL_CHOICES, help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.prefix):
        parser.error("--prefix must contain only letters, digits, underscores, or hyphens.")
    log_dir = (args.log_dir or ROOT / "logs" / "training" / args.prefix).resolve()
    if args.worker:
        if args.config is None:
            parser.error("--worker requires --config.")
        return run_worker(Job(args.worker, args.config.resolve(), args.prefix, log_dir))

    if shutil.which("tmux") is None:
        raise FileNotFoundError("tmux is not installed or not on PATH.")
    jobs = [
        Job(
            name,
            (args.baseline_config if name == "baseline" else args.embedding_dir / name / "best_config.yaml").resolve(),
            args.prefix, log_dir,
        )
        for name in MODEL_CHOICES
    ]
    missing = [str(job.config) for job in jobs if not job.config.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing winning configurations; no sessions launched:\n" + "\n".join(missing)
        )
    os.environ.setdefault("DATAPREP_RAW_ROOT", str(ROOT / "raw"))
    os.environ.setdefault("DATAPREP_DATA_ROOT", str(ROOT / "data"))
    validate_configs(jobs)
    for job in jobs:
        outputs = [
            job.log,
            ROOT / "src" / "artifacts" / "models" / f"{job.experiment}_model.pt",
            ROOT / "src" / "artifacts" / "results" / f"{job.experiment}_metrics.json",
        ]
        if any(path.exists() for path in outputs):
            raise FileExistsError(f"Outputs already exist for {job.experiment}; use a new --prefix.")
        print(f"{job.session}: {shlex.join(job.training_command())}")
    if args.dry_run:
        print("Dry run: configurations validated; no sessions or training started.")
        return 0

    for job in jobs:
        existing = subprocess.run(
            ["tmux", "has-session", "-t", f"={job.session}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        if existing.returncode == 0:
            raise ValueError(f"Session already exists: {job.session}; use a new --prefix.")
        if existing.returncode != 1:
            raise subprocess.CalledProcessError(
                existing.returncode, existing.args, stderr=existing.stderr
            )
    for job in jobs:
        worker = [
            sys.executable, "-u", str(Path(__file__).resolve()), "--worker", job.name,
            "--config", str(job.config), "--prefix", args.prefix, "--log-dir", str(log_dir),
        ]
        command = ["tmux", "new-session", "-d", "-s", job.session, "-c", str(ROOT)]
        for key in (
            "DATAPREP_RAW_ROOT", "DATAPREP_DATA_ROOT", "DATAPREP_SEED",
            "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        ):
            if key in os.environ:
                command.extend(["-e", f"{key}={os.environ[key]}"])
        command.append(shlex.join(worker))
        subprocess.run(command, check=True)
        print(f"Created {job.session}; log: {job.log}")
    print(
        "Five sessions created; GPU training is serialized by the shared lock. "
        "Existing training/tuning processes do not honor this lock."
    )
    print(f"Attach: tmux attach -t {jobs[0].session}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
