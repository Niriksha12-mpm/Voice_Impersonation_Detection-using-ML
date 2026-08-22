import numpy as np
import librosa
import config

def extract_mfcc(y, sr=config.SAMPLE_RATE, n_mfcc=13, hop_length=512, n_fft=2048):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length, n_fft=n_fft)
    return mfcc.T  # time x coeff

def extract_mel_spectrogram(y, sr=config.SAMPLE_RATE, n_mels=128, hop_length=512, n_fft=2048):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length, n_fft=n_fft)
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db  # mel x time

def extract_basic_features(y, sr=config.SAMPLE_RATE):
    zcr = librosa.feature.zero_crossing_rate(y)
    pitch = librosa.yin(y, fmin=50, fmax=sr/2)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    return {'zcr': zcr.mean(), 'pitch_mean': pitch.mean(), 'chroma_mean': chroma.mean()}
