# Lightweight script that attempts to instantiate the wav2vec2 wrapper for smoke testing
from src.models.wav2vec2_wrapper import Wav2Vec2Wrapper

if __name__=='__main__':
    try:
        w = Wav2Vec2Wrapper()
        print('wav2vec2 ready')
    except Exception as e:
        print('wav2vec2 not available:', e)
