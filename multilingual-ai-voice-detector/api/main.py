import os
import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from model.classifier import VoiceClassifier
from features.extract import extract_features
from utils.audio import decode_base64_mp3_to_wav
from api.security import validate_api_key

class VoiceDetectionRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str

app = FastAPI(title="Multilingual AI Voice Detector")

# Load model once at startup
model = VoiceClassifier()
model.load_state_dict(torch.load("model/model.pt", map_location=torch.device('cpu')))
model.eval()

def generate_explanation(features: torch.Tensor, classification: str) -> str:
    # Simple explanation based on features
    if classification == "AI_GENERATED":
        return "Unnatural pitch consistency and robotic harmonic structure detected"
    else:
        return "Natural human voice characteristics detected"

@app.post("/api/voice-detection")
async def detect_voice(request: VoiceDetectionRequest, x_api_key: str = Header(..., alias="x-api-key")):
    if not validate_api_key(x_api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    if request.language not in ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]:
        raise HTTPException(status_code=400, detail="Unsupported language")
    
    if request.audioFormat != "mp3":
        raise HTTPException(status_code=400, detail="Only MP3 format supported")
    
    try:
        y, sr = decode_base64_mp3_to_wav(request.audioBase64)
        features = extract_features(y, sr)
        with torch.no_grad():
            output = model(features.unsqueeze(0))
        prob, pred = torch.max(output, 1)
        classification = "HUMAN" if pred.item() == 0 else "AI_GENERATED"
        confidence = prob.item()
        explanation = generate_explanation(features, classification)
        
        return {
            "status": "success",
            "language": request.language,
            "classification": classification,
            "confidenceScore": confidence,
            "explanation": explanation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)