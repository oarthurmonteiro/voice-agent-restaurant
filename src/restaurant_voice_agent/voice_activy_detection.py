from abc import ABC, abstractmethod

from silero_vad import VADIterator, load_silero_vad

from restaurant_voice_agent.audio import pcm_to_float32
from restaurant_voice_agent.constants import CANONICAL_SAMPLE_RATE


class VADAdapter(ABC):
    chunk_size: int

    @abstractmethod
    def is_speech(self, frame: bytes) -> bool:
        ...

class VADSilero(VADAdapter):
    chunk_size = 512

    def __init__(self):
        self.model = VADIterator(
            load_silero_vad(onnx=True, opset_version=16),
            sampling_rate=CANONICAL_SAMPLE_RATE
        )

    def is_speech(self, frame: bytes) -> bool:
        samples = pcm_to_float32(frame)
        self.model(samples, return_seconds=True)
        return self.model.triggered
