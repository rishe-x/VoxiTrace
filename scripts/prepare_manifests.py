"""Parse ASVspoof protocol files into JSONL manifests and enforce speaker-disjoint splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

LABEL_MAP = {"bonafide": 0, "spoof": 1}


def parse_asvspoof_protocol(
    protocol_path: Path,
    audio_dir: Path,
    ext: str = ".flac",
) -> list[dict]:
    """Parse an ASVspoof LA protocol file into structured manifest records.

    Standard ASVspoof LA protocol columns:
        <SPEAKER_ID> <AUDIO_FILE_NAME> - <SYSTEM_ID> <KEY>
    Uses 0 = bonafide, 1 = spoof consistently across the codebase.
    """
    records: list[dict] = []
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            speaker_id, utt_id, _, attack_id, key = parts[:5]
            if key not in LABEL_MAP:
                raise ValueError(f"Unexpected label '{key}' in {protocol_path}")
            records.append(
                {
                    "utt_id": utt_id,
                    "speaker_id": speaker_id,
                    "audio_path": str((audio_dir / f"{utt_id}{ext}").resolve()),
                    "attack_id": attack_id,
                    "label": LABEL_MAP[key],
                }
            )
    return records


def assert_speaker_disjoint(
    train_records: Iterable[dict],
    val_records: Iterable[dict],
    eval_records: Iterable[dict] | None = None,
) -> None:
    """Enforce zero speaker overlap so models cannot memorize speaker voiceprints."""
    train_spk = {r["speaker_id"] for r in train_records}
    val_spk = {r["speaker_id"] for r in val_records}

    overlap_val = train_spk & val_spk
    assert len(overlap_val) == 0, f"Speaker leakage between train and val: {overlap_val}"

    if eval_records is not None:
        eval_spk = {r["speaker_id"] for r in eval_records}
        overlap_eval = train_spk & eval_spk
        assert len(overlap_eval) == 0, f"Speaker leakage between train and eval: {overlap_eval}"


def write_jsonl(records: list[dict], out_path: Path) -> None:
    """Write manifest records to a JSONL file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def prepare_kaggle_folder_dataset(
    dataset_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Build speaker- and generator-disjoint manifests from folder-structured audio.

    Expects `real_samples/` (label=0) and one subfolder per TTS generator (label=1).
    Holds out unseen spoof generators in val so evaluation tests generalization.
    """
    import random

    rng = random.Random(seed)
    real_dir = dataset_dir / "real_samples"
    if not real_dir.exists():
        raise FileNotFoundError(f"Expected 'real_samples' folder in {dataset_dir}")

    # Group real LibriTTS-style files (<speaker>_<chapter>_...) by speaker ID.
    spk_to_files: dict[str, list[Path]] = {}
    for wav in sorted(real_dir.glob("*.wav")):
        spk = wav.stem.split("_")[0]
        spk_to_files.setdefault(f"real_{spk}", []).append(wav)

    speakers = sorted(spk_to_files.keys())
    rng.shuffle(speakers)
    n_val_spk = max(1, int(len(speakers) * val_ratio))
    val_spks = set(speakers[:n_val_spk])

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    for spk, files in spk_to_files.items():
        target = val_recs if spk in val_spks else train_recs
        for wav in files:
            target.append(
                {
                    "utt_id": f"real_{wav.stem}",
                    "speaker_id": spk,
                    "audio_path": str(wav.resolve()),
                    "attack_id": "bonafide",
                    "label": 0,
                }
            )

    # Hold out unseen TTS generators for validation.
    val_generators = {"FlashSpeech", "NaturalSpeech3", "PromptTTS2", "VALLE"}
    for gen_dir in sorted(d for d in dataset_dir.iterdir() if d.is_dir() and d.name != "real_samples"):
        target = val_recs if gen_dir.name in val_generators else train_recs
        for wav in sorted(gen_dir.glob("*.wav")):
            target.append(
                {
                    "utt_id": f"{gen_dir.name}_{wav.stem}",
                    "speaker_id": f"gen_{gen_dir.name}",
                    "audio_path": str(wav.resolve()),
                    "attack_id": gen_dir.name,
                    "label": 1,
                }
            )

    return train_recs, val_recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare speaker-disjoint audio deepfake manifests.")
    parser.add_argument("--kaggle-dir", type=Path, default=None, help="Path to folder-structured Kaggle dataset.")
    parser.add_argument("--train-proto", type=Path, default=None)
    parser.add_argument("--train-audio", type=Path, default=None)
    parser.add_argument("--val-proto", type=Path, default=None)
    parser.add_argument("--val-audio", type=Path, default=None)
    parser.add_argument("--eval-proto", type=Path, default=None)
    parser.add_argument("--eval-audio", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--ext", type=str, default=".flac")
    args = parser.parse_args()

    if args.kaggle_dir is not None:
        train_recs, val_recs = prepare_kaggle_folder_dataset(args.kaggle_dir)
        eval_recs = None
    else:
        if not (args.train_proto and args.train_audio and args.val_proto and args.val_audio):
            raise ValueError("Provide --kaggle-dir or --train-proto/--train-audio/--val-proto/--val-audio.")
        train_recs = parse_asvspoof_protocol(args.train_proto, args.train_audio, args.ext)
        val_recs = parse_asvspoof_protocol(args.val_proto, args.val_audio, args.ext)
        eval_recs = (
            parse_asvspoof_protocol(args.eval_proto, args.eval_audio, args.ext)
            if args.eval_proto and args.eval_audio
            else None
        )

    assert_speaker_disjoint(train_recs, val_recs, eval_recs)

    write_jsonl(train_recs, args.out_dir / "train.jsonl")
    write_jsonl(val_recs, args.out_dir / "val.jsonl")
    if eval_recs is not None:
        write_jsonl(eval_recs, args.out_dir / "eval.jsonl")
    print(f"Saved manifests to {args.out_dir} (train={len(train_recs)}, val={len(val_recs)})")


if __name__ == "__main__":
    main()
