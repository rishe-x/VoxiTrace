"""Minimal Gradio demo for VoxiTrace Audio Deepfake Detection & Forensics."""

from __future__ import annotations

from pathlib import Path

from src.inference import DeepfakePredictor
from src.models.sonexa import SonexaModel


def load_predictor() -> DeepfakePredictor:
    ckpt = Path("checkpoints/best_model.pt")
    if ckpt.exists():
        return DeepfakePredictor.from_checkpoint(ckpt, device="cpu")
    # Fallback untrained lightweight model for UI smoke demos.
    return DeepfakePredictor(SonexaModel(backend="aasist", frontend="lightweight"), device="cpu")


def analyze_audio(audio_path: str):
    if not audio_path:
        return "No audio provided.", {}, None
    predictor = load_predictor()
    result = predictor.predict(audio_path)
    summary = (
        f"Verdict: {result['verdict']} | "
        f"Spoof Prob: {result['spoof_probability']:.2%} | "
        f"Log-Odds: {result['log_odds']:+.2f}"
    )
    return summary, result["spectral_forensics"], result["gradcam_figure"]


def main() -> None:
    import gradio as gr

    demo = gr.Interface(
        fn=analyze_audio,
        inputs=gr.Audio(type="filepath", label="Upload Audio (WAV/FLAC/MP3)"),
        outputs=[
            gr.Textbox(label="Detection Verdict"),
            gr.JSON(label="Spectral Forensic Rules"),
            gr.Plot(label="Grad-CAM Mel-Spectrogram Overlay"),
        ],
        title="VoxiTrace — Audio Deepfake Detection & Forensics",
        description="Upload an audio clip to inspect spoof probability, spectral artifacts, and Grad-CAM heatmaps.",
    )
    demo.launch()


if __name__ == "__main__":
    main()
