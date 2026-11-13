"""Throwaway diagnostic: does explicitly reset()-ing Silero's state after a long
silence gap actually change its classification of the next utterance, compared
to just letting it process the silence naturally? Not part of the app, delete
after checking.
"""

import numpy as np
import torch
from silero_vad import load_silero_vad

from restaurant_voice_agent.text_to_speech import TTSPiper

CHUNK = 512  # samples, required by Silero at 16kHz
SAMPLE_RATE = 16000
SILENCE_SECONDS = 0.7


def to_chunks(samples: np.ndarray) -> list[np.ndarray]:
    return [samples[i : i + CHUNK] for i in range(0, len(samples) - CHUNK + 1, CHUNK)]


def pcm_bytes_to_float32(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def run_pass(frames: list[np.ndarray], reset_at: int | None) -> list[float]:
    model = load_silero_vad(onnx=True, opset_version=16)
    probs = []
    for i, chunk in enumerate(frames):
        if reset_at is not None and i == reset_at:
            model.reset_states()
        probs.append(model(torch.from_numpy(chunk), SAMPLE_RATE).item())
    return probs


def run_pass_reset_every_frame(frames: list[np.ndarray]) -> list[float]:
    model = load_silero_vad(onnx=True, opset_version=16)
    probs = []
    for chunk in frames:
        model.reset_states()
        probs.append(model(torch.from_numpy(chunk), SAMPLE_RATE).item())
    return probs


def main() -> None:
    tts = TTSPiper()
    utterance1 = pcm_bytes_to_float32(tts.synthesize("Olá, boa tarde."))
    utterance2 = pcm_bytes_to_float32(tts.synthesize("Olá, boa tarde."))
    silence = np.zeros(int(SAMPLE_RATE * SILENCE_SECONDS), dtype=np.float32)

    full = np.concatenate([utterance1, silence, utterance2])
    frames = to_chunks(full)

    utterance2_start_frame = len(to_chunks(np.concatenate([utterance1, silence])))

    no_reset = run_pass(frames, reset_at=None)
    with_reset = run_pass_reset_every_frame(frames)

    u2_no_reset = no_reset[utterance2_start_frame:]
    u2_with_reset = with_reset[utterance2_start_frame:]

    print(f"utterance 2 has {len(u2_no_reset)} frames")
    print("  no reset:            ", [round(p, 3) for p in u2_no_reset])
    print("  reset every frame:   ", [round(p, 3) for p in u2_with_reset])

    diffs = [abs(a - b) for a, b in zip(u2_no_reset, u2_with_reset)]
    print("  max abs diff over whole utterance:", round(max(diffs), 5))
    print("  mean abs diff over whole utterance:", round(sum(diffs) / len(diffs), 5))

    # how many frames would actually flip across a 0.5 threshold between the two passes
    flips = sum((a > 0.5) != (b > 0.5) for a, b in zip(u2_no_reset, u2_with_reset))
    print(f"  frames whose speech/silence classification flips at threshold 0.5: {flips}/{len(u2_no_reset)}")

    # Would UtteranceTranscriber's own consecutive-silence counter ever actually
    # declare a (false) turnover in the middle of this utterance, in either pass?
    # 512 samples / 16000 Hz = 32ms per frame.
    frame_ms = CHUNK / SAMPLE_RATE * 1000
    turnover_ms = 700
    turnover_frames = round(turnover_ms / frame_ms)
    print(f"  ({frame_ms:.1f}ms/frame, {turnover_frames} consecutive silent frames = {turnover_ms}ms threshold)")

    for label, probs in [("no reset", u2_no_reset), ("reset every frame", u2_with_reset)]:
        in_utterance = False  # only counts silence toward turnover once speech has started
        consecutive_silence = 0
        max_run_after_speech_started = 0
        false_turnover_at = None
        for i, p in enumerate(probs):
            if p >= 0.5:
                in_utterance = True
                consecutive_silence = 0
            elif in_utterance:
                consecutive_silence += 1
                max_run_after_speech_started = max(max_run_after_speech_started, consecutive_silence)
                if consecutive_silence >= turnover_frames and false_turnover_at is None:
                    false_turnover_at = i
        print(f"  [{label}] longest in-utterance silence run: {max_run_after_speech_started} "
              f"(needed {turnover_frames} to falsely end the turn mid-sentence) -> "
              f"{'FALSE TURNOVER at frame ' + str(false_turnover_at) if false_turnover_at else 'no false turnover'}")


if __name__ == "__main__":
    main()
