import torch
import torch.nn as nn
import torch.nn.functional as F

class VoiceClassifier(nn.Module):
    def __init__(self, input_dim: int = 768 + 13 + 3):  # wav2vec 768, mfcc 13, others 3
        super(VoiceClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 2)  # HUMAN, AI_GENERATED
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return F.softmax(x, dim=1)