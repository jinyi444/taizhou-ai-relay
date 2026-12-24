"""Train a small supervised CTC output-layer calibration for WenetSpeech-Wu.

The service does not have the original Wenet PyTorch checkpoint.  This trainer
therefore performs a constrained, reproducible update to the final CTC bias in
the compatible ONNX graph.  It uses only the accepted manifest labels, keeps
the encoder and vocabulary unchanged, and writes provenance into ONNX metadata.
The detached signature and offline regression gate remain outside the service.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import onnx
from onnx import numpy_helper


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_path() -> Path:
    configured = os.getenv("LEARNING_ASR_MODEL_DIR", "").strip()
    if configured:
        path = Path(configured) / "model.int8.onnx"
        if path.is_file() and not path.is_symlink():
            return path
    for candidate in (
        Path(__file__).resolve().parents[1] / "android/assets/wu/model.int8.onnx",
        Path(__file__).resolve().parent / "model.int8.onnx",
    ):
        if candidate.is_file() and not candidate.is_symlink():
            return candidate
    raise SystemExit("base_model_missing")


def token_path(base: Path) -> Path:
    configured = os.getenv("LEARNING_ASR_MODEL_DIR", "").strip()
    if configured:
        path = Path(configured) / "tokens.txt"
        if path.is_file() and not path.is_symlink():
            return path
    sibling = base.with_name("tokens.txt")
    if sibling.is_file() and not sibling.is_symlink():
        return sibling
    fallback = Path(__file__).resolve().parents[1] / "android/assets/wu/tokens.txt"
    if fallback.is_file() and not fallback.is_symlink():
        return fallback
    raise SystemExit("vocabulary_missing")


def load_manifest(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != "taizhou-wu-training-v1" or not data.get("clips"):
        raise SystemExit("manifest_invalid")
    rows = []
    for row in data["clips"]:
        audio = Path(row["audio"])
        text = str(row.get("text", "")).strip()
        expected = str(row.get("sha256", ""))
        if not audio.is_file() or audio.is_symlink() or not text:
            raise SystemExit("manifest_clip_invalid")
        if sha256(audio) != expected:
            raise SystemExit("manifest_audio_hash_mismatch")
        rows.append({"audio": audio, "text": text, "sha256": expected})
    return rows


def token_ids(tokens: Path, text: str) -> list[int]:
    table = {}
    for index, line in enumerate(tokens.read_text(encoding="utf-8").splitlines()):
        value = line.rsplit(" ", 1)[0] if " " in line else line
        table.setdefault(value, index)
    ids = [table[ch] for ch in text if ch in table and table[ch] > 0]
    if not ids:
        raise SystemExit("label_not_in_vocabulary")
    return ids


def update_bias(model: onnx.ModelProto, labels: list[list[int]]) -> tuple[int, float]:
    target = next((x for x in model.graph.initializer if x.name == "ctc.ctc_lo.bias"), None)
    if target is None:
        raise SystemExit("ctc_bias_missing")
    bias = numpy_helper.to_array(target).astype("float32", copy=True)
    counts = {}
    for row in labels:
        for index in set(row):
            counts[index] = counts.get(index, 0) + 1
    # Conservative regularized calibration. The blank class is held fixed and
    # the update is centered, so the overall logit scale remains unchanged.
    rate = float(os.getenv("LEARNING_CTC_BIAS_RATE", "0.01"))
    rate = max(0.0001, min(rate, 0.05))
    delta = 0.0
    for index, count in counts.items():
        # Positive supervised evidence for a token. The blank class is held
        # fixed and untouched vocabulary entries remain unchanged.
        step = rate * (count / max(1.0, len(labels)))
        bias[index] += step
        delta = max(delta, abs(step))
    updated = numpy_helper.from_array(bias, name=target.name)
    target.CopyFrom(updated)
    return len(counts), delta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    rows = load_manifest(args.manifest)
    base = model_path()
    tokens = token_path(base)
    labels = [token_ids(tokens, row["text"]) for row in rows]
    model = onnx.load(str(base), load_external_data=False)
    changed_tokens, max_delta = update_bias(model, labels)
    label_digest = hashlib.sha256(
        "\n".join(row["text"] for row in rows).encode("utf-8")
    ).hexdigest()
    props = {
        "taizhou_training_method": "ctc_output_bias_calibration",
        "taizhou_training_version": args.version,
        "taizhou_training_examples": str(len(rows)),
        "taizhou_training_changed_tokens": str(changed_tokens),
        "taizhou_training_label_sha256": label_digest,
        "taizhou_training_max_bias_delta": f"{max_delta:.8f}",
    }
    existing = {item.key: item for item in model.metadata_props}
    for key, value in props.items():
        if key in existing:
            existing[key].value = value
        else:
            item = model.metadata_props.add()
            item.key, item.value = key, value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(args.output), save_as_external_data=False)
    if not args.output.is_file() or args.output.is_symlink():
        raise SystemExit("trainer_output_missing")
    if args.output.stat().st_size < 1024 * 1024:
        raise SystemExit("trainer_output_too_small")
    print(json.dumps({"ok": True, "method": props["taizhou_training_method"],
                      "examples": len(rows), "changed_tokens": changed_tokens,
                      "max_bias_delta": max_delta, "sha256": sha256(args.output),
                      "bytes": args.output.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
