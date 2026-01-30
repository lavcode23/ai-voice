import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from datasets import load_dataset
from TTS.api import TTS
from sklearn.model_selection import train_test_split
from model.classifier import VoiceClassifier
from features.extract import extract_features
from utils.audio import decode_base64_mp3_to_wav
import base64

LANGUAGES = ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]
TTS_MODELS = {
    "English": "tts_models/en/ljspeech/tacotron2-DDC_ph",
    "Tamil": "tts_models/multilingual/multi-dataset/your_tts",  # Placeholder, adjust as needed
    "Hindi": "tts_models/multilingual/multi-dataset/your_tts",
    "Malayalam": "tts_models/multilingual/multi-dataset/your_tts",
    "Telugu": "tts_models/multilingual/multi-dataset/your_tts"
}

def load_human_data():
    features = []
    labels = []
    for lang in LANGUAGES:
        dataset = load_dataset("mozilla-foundation/common_voice_11_0", lang.lower(), split="train[:100]")  # Small subset
        for sample in dataset:
            if sample["audio"]["array"] is not None:
                y = sample["audio"]["array"]
                sr = sample["audio"]["sampling_rate"]
                feat = extract_features(y, sr)
                features.append(feat)
                labels.append(0)  # HUMAN
    return features, labels

def generate_ai_data():
    features = []
    labels = []
    tts_instances = {lang: TTS(model) for lang, model in TTS_MODELS.items()}
    texts = ["Hello world", "This is a test", "AI generated voice"]  # Sample texts
    for lang in LANGUAGES:
        tts = tts_instances[lang]
        for text in texts:
            tts.tts_to_file(text=text, file_path="temp.wav")
            y, sr = librosa.load("temp.wav", sr=16000)
            feat = extract_features(y, sr)
            features.append(feat)
            labels.append(1)  # AI_GENERATED
    return features, labels

def train_model():
    # Load data
    human_features, human_labels = load_human_data()
    ai_features, ai_labels = generate_ai_data()
    all_features = human_features + ai_features
    all_labels = human_labels + ai_labels
    
    X = torch.stack(all_features)
    y = torch.tensor(all_labels, dtype=torch.long)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    model = VoiceClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(10):
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")
    
    torch.save(model.state_dict(), "model/model.pt")
    print("Model saved to model/model.pt")

if __name__ == "__main__":
    train_model()