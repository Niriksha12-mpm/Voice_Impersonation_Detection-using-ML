import os
import sys
import numpy as np
import soundfile as sf
# ensure project root is importable when running this script directly
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import config

os.makedirs(os.path.join('data','raw','real'), exist_ok=True)
os.makedirs(os.path.join('data','raw','fake'), exist_ok=True)

SR = config.SAMPLE_RATE

def save_wav(path, data):
    sf.write(path, data, SR)

def gen_tone(freq, duration=1.0, sr=SR):
    t = np.linspace(0, duration, int(sr*duration), endpoint=False)
    return 0.5*np.sin(2*np.pi*freq*t)

def make_smoke_dataset(n_per=5):
    for i in range(n_per):
        real = gen_tone(220 + i*10, duration=1.5)
        real += 0.01*np.random.randn(len(real))
        save_wav(os.path.join('data','raw','real', f'real_{i}.wav'), real)

        fake = gen_tone(220 + i*10, duration=1.5)
        # create synthetic artifact: time-stretch + amplitude modulation
        fake = np.interp(np.linspace(0,len(fake), int(len(fake)*0.9)), np.arange(len(fake)), fake)
        fake = fake * (0.8 + 0.2*np.sin(np.linspace(0,10,len(fake))))
        save_wav(os.path.join('data','raw','fake', f'fake_{i}.wav'), fake)

if __name__=='__main__':
    make_smoke_dataset(8)
    print('Smoke dataset created under data/raw/')
