import os
import numpy as np
import librosa
import soundfile as sf
import config

def load_audio(path, sr=config.SAMPLE_RATE, mono=True):
    try:
        data, rate = sf.read(path, dtype='float32')
        if data.ndim > 1 and mono:
            data = np.mean(data, axis=1)
        if rate != sr:
            data = librosa.resample(data, orig_sr=rate, target_sr=sr)
        # normalize
        if np.max(np.abs(data)) > 0:
            data = data / np.max(np.abs(data))
        return data, sr
    except Exception:
        # fallback to librosa
        data, rate = librosa.load(path, sr=sr, mono=mono)
        if np.max(np.abs(data)) > 0:
            data = data / np.max(np.abs(data))
        return data, sr

def trim_silence(y, top_db=20):
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt
