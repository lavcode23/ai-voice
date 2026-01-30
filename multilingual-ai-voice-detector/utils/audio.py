import base64
import io
from pydub import AudioSegment
import librosa
import numpy as np

def decode_base64_mp3_to_wav(base64_audio: str) -> tuple[np.ndarray, int]:
    """
    Decode Base64-encoded MP3 audio to WAV numpy array and sample rate.
    """
    audio_data = base64.b64decode(base64_audio)
    audio = AudioSegment.from_mp3(io.BytesIO(audio_data))
    wav_buffer = io.BytesIO()
    audio.export(wav_buffer, format="wav")
    wav_buffer.seek(0)
    y, sr = librosa.load(wav_buffer, sr=16000)
    return y, sr