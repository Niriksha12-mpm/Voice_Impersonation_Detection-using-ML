import os

ROOT = os.path.dirname(__file__)
DATA_DIR = os.path.join(ROOT, 'data')
MODELS_DIR = os.path.join(ROOT, 'models')
RESULTS_DIR = os.path.join(ROOT, 'results')
DB_PATH = os.path.join(ROOT, 'instance', 'predictions.db')

SAMPLE_RATE = 16000
ALLOWED_EXTENSIONS = {'.wav', '.mp3', '.flac'}
MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB

SEED = 42