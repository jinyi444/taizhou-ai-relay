"""Gated model-training jobs for the learning service.

This module deliberately stops at a verified candidate artifact. Evaluation and
the private release signature happen on a separate trusted machine. A phone can
only see a model after the existing detached-signature approval succeeds.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from learning import LearningError, LearningStore
from model_release import MAX, digest, payload


def _positive_int(name: str, default: int, maximum: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(1, min(value, maximum))


def settings() -> Dict[str, Any]:
    return {
        "min_clips": _positive_int("LEARNING_TRAIN_MIN_CLIPS", 50, 100000),
        "min_seconds": _positive_int("LEARNING_TRAIN_MIN_SECONDS", 300, 86400),
        "timeout_seconds": _positive_int("LEARNING_TRAIN_TIMEOUT_SECONDS", 7200, 21600),
        "command_configured": bool(os.getenv("LEARNING_TRAIN_COMMAND", "").strip()),
        "auto_train": os.getenv("LEARNING_AUTO_TRAIN") == "1",
        "dry_run_enabled": os.getenv("LEARNING_ALLOW_DRY_RUN") == "1",
    }


def readiness(store: LearningStore) -> Dict[str, Any]:
    config = settings()
    examples = store.training_examples()
    seconds = round(sum(float(row["duration"] or 0) for row in examples), 3)
    reasons = []
    if len(examples) < config["min_clips"]:
        reasons.append("minimum_clips")
    if seconds < config["min_seconds"]:
        reasons.append("minimum_seconds")
    if not config["command_configured"]:
        reasons.append("trainer_not_configured")
    return {
        "ready": not reasons,
        "accepted_clips": len(examples),
        "accepted_seconds": seconds,
        "minimum_clips": config["min_clips"],
        "minimum_seconds": config["min_seconds"],
        "reasons": reasons,
        "command_configured": config["command_configured"],
        "auto_train": config["auto_train"],
        "dry_run_enabled": config["dry_run_enabled"],
    }


def _write_manifest(examples, path: Path) -> None:
    rows = []
    for row in examples:
        rows.append({
            "clip_id": row["id"],
            "audio": row["path"],
            "sha256": row["sha256"],
            "duration": row["duration"],
            "text": row["normalized_text"],
        })
    path.write_text(json.dumps({"format": "taizhou-wu-training-v1", "clips": rows},
                               ensure_ascii=False, indent=2), encoding="utf-8")


def _trainer_environment() -> Dict[str, str]:
    env = os.environ.copy()
    # The trainer receives corpus paths and configuration, never service tokens.
    env.pop("PHONE_TOKEN_SHA256", None)
    env.pop("LEARNING_ADMIN_TOKEN_SHA256", None)
    # Training runs in a temporary data directory. Keep the deployed service
    # modules importable without giving the trainer a shell or broad paths.
    module_root = str(Path(__file__).resolve().parent)
    env["PYTHONPATH"] = module_root + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run_external(command_template: str, manifest: Path, output: Path, version: str,
                  workdir: Path, timeout: int) -> None:
    if not command_template.strip():
        raise LearningError("trainer_not_configured")
    if any(token not in command_template for token in ("{manifest}", "{output}", "{version}")):
        raise LearningError("trainer_command_placeholders_required")
    rendered = (command_template.replace("{manifest}", str(manifest))
                .replace("{output}", str(output))
                .replace("{version}", version))
    try:
        argv = shlex.split(rendered, posix=(os.name != "nt"))
    except ValueError as exc:
        raise LearningError("trainer_command_invalid") from exc
    if not argv:
        raise LearningError("trainer_command_invalid")
    try:
        result = subprocess.run(argv, cwd=workdir, env=_trainer_environment(),
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=timeout, check=False,
                                text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        raise LearningError("trainer_timeout") from exc
    if result.returncode != 0:
        raise LearningError("trainer_failed")
    if not output.is_file() or output.is_symlink():
        raise LearningError("trainer_output_missing")


def run_training(store: LearningStore, version: Optional[str] = None, *, dry_run: bool = False) -> Dict[str, Any]:
    """Run a gated trainer and stage its artifact as a candidate.

    ``dry_run`` is a local integration-test mode. It copies the bundled model
    and is rejected unless ``LEARNING_ALLOW_DRY_RUN=1`` is explicitly set.
    """
    from model_release import payload as release_payload
    config = settings()
    examples = store.training_examples()
    seconds = round(sum(float(row["duration"] or 0) for row in examples), 3)
    version = version or store.next_model_version()
    run = store.start_training(version, len(examples), seconds,
                               "dry-run" if dry_run else "configured")
    try:
        if len(examples) < config["min_clips"] or seconds < config["min_seconds"]:
            raise LearningError("training_insufficient_data")
        if dry_run:
            if not config["dry_run_enabled"]:
                raise LearningError("dry_run_disabled")
        elif not config["command_configured"]:
            raise LearningError("trainer_not_configured")
        with tempfile.TemporaryDirectory(prefix="train-", dir=store.root) as temp:
            workdir = Path(temp)
            manifest = workdir / "manifest.json"
            output = workdir / ("model-" + version + ".onnx")
            _write_manifest(examples, manifest)
            if dry_run:
                source = Path(os.getenv("LEARNING_DRY_RUN_MODEL", ""))
                if not source.is_file():
                    source = Path(__file__).resolve().parents[1] / "android/assets/wu/model.int8.onnx"
                if not source.is_file():
                    raise LearningError("dry_run_model_missing")
                shutil.copyfile(source, output)
            else:
                _run_external(os.environ["LEARNING_TRAIN_COMMAND"], manifest, output, version,
                              workdir, config["timeout_seconds"])
            size = output.stat().st_size
            sha = digest(output)
            try:
                release_payload(version, size, sha)
            except ValueError as exc:
                raise LearningError("invalid_trainer_artifact") from exc
            model = store.stage_model(version, output)
        store.finish_training(run["id"], "staged", artifact_sha256=sha,
                              artifact_bytes=size,
                              details={"dry_run": dry_run, "examples": len(examples)})
        model.pop("path", None)
        return {"training": store.latest_training(), "model": model,
                "readiness": readiness(store)}
    except Exception as exc:
        error = str(exc) if isinstance(exc, LearningError) else "training_failed"
        store.finish_training(run["id"], "blocked" if isinstance(exc, LearningError) else "failed",
                              details={"dry_run": dry_run}, error=error[:120])
        if isinstance(exc, LearningError):
            raise
        raise LearningError("training_failed") from exc
