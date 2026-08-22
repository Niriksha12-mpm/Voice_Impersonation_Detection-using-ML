import os
import numpy as np
import torch
from src.preprocessing.audio import load_audio, trim_silence
from src.features.extract import extract_mel_spectrogram, extract_mfcc, extract_basic_features
from src.models.cnn_model import SimpleCNN
from src.models.lstm_model import SimpleLSTM
from src.models.wav2vec2_wrapper import Wav2Vec2Wrapper
import config
import json

class Predictor:
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # instantiate models (untrained) for smoke-test
        self.cnn = SimpleCNN().to(self.device)
        self.lstm = SimpleLSTM().to(self.device)
        # wav2vec wrapper
        try:
            self.wav2vec = Wav2Vec2Wrapper(device=self.device)
        except Exception:
            self.wav2vec = None
        # try loading checkpoints if available
        cnn_path = os.path.join('models','cnn','cnn_smoke.pth')
        lstm_path = os.path.join('models','lstm','lstm_smoke.pth')
        if os.path.exists(cnn_path):
            try:
                self.cnn.load_state_dict(torch.load(cnn_path, map_location=self.device))
            except Exception:
                pass
        if os.path.exists(lstm_path):
            try:
                self.lstm.load_state_dict(torch.load(lstm_path, map_location=self.device))
            except Exception:
                pass

    def available_models(self):
        return ['cnn','lstm','wav2vec2']

    def predict_file(self, path, model_name='cnn'):
        y, sr = load_audio(path)
        y = trim_silence(y)
        info = {'duration_seconds': float(len(y)/sr)}
        if model_name=='cnn':
            S = extract_mel_spectrogram(y, sr=sr)
            # prepare tensor: batch x channel x H x W
            S_norm = (S - S.min())/(S.max()-S.min()+1e-6)
            import torch
            t = torch.tensor(S_norm).unsqueeze(0).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                out = self.cnn(t)
                score = float(out.sigmoid().cpu().item()) if hasattr(out, 'sigmoid') else float(out.cpu().item())
            pred = 'fake' if score>0.5 else 'real'
            return pred, round(score,4), info
        elif model_name=='lstm':
            mfcc = extract_mfcc(y, sr=sr)
            import torch
            t = torch.tensor(mfcc).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                out = self.lstm(t)
                # if model outputs sigmoid already
                try:
                    score = float(out.cpu().item())
                except Exception:
                    score = float(torch.sigmoid(out).cpu().item())
            pred = 'fake' if score>0.5 else 'real'
            return pred, round(score,4), info
        elif model_name=='wav2vec2':
            if self.wav2vec is None or self.wav2vec.model is None:
                raise RuntimeError('Wav2Vec2 model not available in this environment')
            score = self.wav2vec.predict(y, sr=sr)
            pred = 'fake' if score>0.5 else 'real'
            return pred, round(score,4), info
        else:
            raise ValueError('unknown model')
