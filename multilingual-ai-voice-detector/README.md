# Multilingual AI Voice Detector

## Overview
A production-ready REST API for detecting AI-generated voices in Tamil, English, Hindi, Malayalam, and Telugu using machine learning.

## Architecture Diagram
```
[Client] --> [FastAPI] --> [Feature Extraction] --> [MLP Classifier] --> [Response]
              |                |                        |
              |                | wav2vec2, MFCC, etc.   |
              |                v                        v
              |           [Audio Processing]       [Softmax Output]
              v
         [Base64 MP3 Input]
```

## Setup
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Train the model: `python model/train.py`
4. Run the API: `python api/main.py`

## Training
Run `python model/train.py` to:
- Load human samples from Mozilla Common Voice
- Generate AI voices using TTS
- Train the MLP classifier
- Save model to `model/model.pt`

## API Usage
POST /api/voice-detection

Headers:
- Content-Type: application/json
- x-api-key: SECRET_KEY

Request Body:
```json
{
  "language": "English",
  "audioFormat": "mp3",
  "audioBase64": "BASE64_MP3_DATA"
}
```

Response:
```json
{
  "status": "success",
  "language": "English",
  "classification": "AI_GENERATED",
  "confidenceScore": 0.95,
  "explanation": "Unnatural pitch consistency and robotic harmonic structure detected"
}
```

## Curl Example
```bash
curl -X POST "http://localhost:8000/api/voice-detection" \
-H "Content-Type: application/json" \
-H "x-api-key: SECRET_KEY" \
-d '{
  "language": "English",
  "audioFormat": "mp3",
  "audioBase64": "BASE64_ENCODED_MP3"
}'
```

## Docker Deployment
1. Build: `docker build -t voice-detector .`
2. Run: `docker run -p 8000:8000 voice-detector`

## Dataset Instructions
- Human data: Automatically loaded from Mozilla Common Voice
- AI data: Generated using TTS models
- Run training script to prepare data

## Evaluation
- Model accuracy on test set
- Response time < 1 second
- Supports 5 languages