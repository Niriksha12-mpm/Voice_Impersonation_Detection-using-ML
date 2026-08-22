from scripts.prepare_dataset import make_smoke_dataset
from src.preprocessing.audio import load_audio, trim_silence

def test_prepare_dataset(tmp_path):
    make_smoke_dataset(2)
    # expect files
    import os
    assert os.path.exists('data/raw/real/real_0.wav')

def test_load_and_trim():
    y, sr = load_audio('data/raw/real/real_0.wav')
    assert sr == 16000
    y2 = trim_silence(y)
    assert len(y2) <= len(y)
