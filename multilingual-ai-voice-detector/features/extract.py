import torch
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model

processor = None
wav2vec_model = None

def load_wav2vec():
    global processor, wav2vec_model
    if processor is None:
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        wav2vec_model.eval()

def extract_features(y: np.ndarray, sr: int) -> torch.Tensor:
    """
    Extract features: wav2vec2 embeddings, MFCC, spectral centroid, spectral flatness, pitch variance.
    """
    load_wav2vec()
    
    # wav2vec2 embeddings
    inputs = processor(y, sampling_rate=sr, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = wav2vec_model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze()
    
    # MFCC (13 coefficients, mean)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1)
    
    # Spectral centroid (mean)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    
    # Spectral flatness (mean)
    flatness = librosa.feature.spectral_flatness(y=y).mean()
    
    # Pitch variance
    pitches, _ = librosa.piptrack(y=y, sr=sr)
    pitch_var = np.var(pitches[pitches > 0]) if np.any(pitches > 0) else 0.0
    
    # Concatenate all features
    features = torch.cat([
        embeddings,
        torch.tensor(mfcc, dtype=torch.float32),
        torch.tensor([centroid, flatness, pitch_var], dtype=torch.float32)
    ])
    
    return features