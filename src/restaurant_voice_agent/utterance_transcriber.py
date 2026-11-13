from collections import deque
from collections.abc import Iterator

from restaurant_voice_agent.constants import CANONICAL_SAMPLE_RATE
from restaurant_voice_agent.speech_to_text import STTAdapter
from restaurant_voice_agent.voice_activy_detection import VADAdapter


def _ms_to_frames(ms: int, chunk_size: int) -> int:
    return int(round(ms * CANONICAL_SAMPLE_RATE) / (1000 * chunk_size))

class UtteranceTranscriber:
    def __init__(
        self,
        vad: VADAdapter,
        stt: STTAdapter,
        language: str,
        silence_threshold_ms: int,
        speech_threshold_ms: int,
        preroll_ms: int,
    ):
        self.vad: VADAdapter = vad
        self.stt: STTAdapter = stt
        self.language: str = language
        # derived from silence_threshold_ms, vad.chunk_size, sample rate
        self.silence_threshold_frames: int = _ms_to_frames(silence_threshold_ms, self.vad.chunk_size)
        # derived from speech_threshold_ms, same way; debounce for utterance onset
        self.speech_threshold_frames: int = _ms_to_frames(speech_threshold_ms, self.vad.chunk_size)
        # derived from preroll_ms, same way; how many pre-speech frames to keep
        self.preroll_frames: int = _ms_to_frames(preroll_ms, self.vad.chunk_size)

        self.in_utterance: bool = False
        self.consecutive_silence: int = 0
        self.consecutive_speech: int = 0
        self.buffer: bytearray = bytearray()
        self.preroll: deque[bytes] = deque(maxlen=self.preroll_frames)

    def run(self, frames: Iterator[bytes]) -> Iterator[str]:
        ...
