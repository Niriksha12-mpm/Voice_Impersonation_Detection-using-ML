from src.features.extract import extract_mfcc, extract_mel_spectrogram

def test_mfcc_shape():
    import numpy as np
    y = np.random.randn(16000)
    mfcc = extract_mfcc(y)
    assert mfcc.ndim == 2

def test_mel_spec_shape():
    import numpy as np
    y = np.random.randn(16000)
    S = extract_mel_spectrogram(y)
    assert S.ndim == 2
