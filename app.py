import os
import time
import sqlite3
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from src.inference.predict import Predictor
import config

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH

os.makedirs('instance', exist_ok=True)

def init_db():
    conn = sqlite3.connect(config.DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, filename TEXT, model TEXT, prediction TEXT, confidence REAL, processing_time REAL, timestamp TEXT)''')
    conn.commit()
    conn.close()

init_db()

predictor = Predictor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health')
def health():
    return jsonify({'status':'ok'})

@app.route('/models')
def models():
    return jsonify({'models': predictor.available_models()})


@app.route('/metrics')
def metrics():
    try:
        import json
        p = 'results/model_comparison/metrics.json'
        if not os.path.exists(p):
            return jsonify({'error':'metrics not found'}), 404
        with open(p,'r') as f:
            j = json.load(f)
        return jsonify(j)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/history')
def history():
    conn = sqlite3.connect(config.DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, filename, model, prediction, confidence, processing_time, timestamp FROM predictions ORDER BY id DESC LIMIT 100')
    rows = c.fetchall()
    conn.close()
    return render_template('history.html', rows=rows)


@app.route('/comparison')
def comparison():
    # ensure static copies exist
    os.makedirs('static/plots', exist_ok=True)
    # copy generated plots into static if present
    import shutil
    src_cmp = 'results/model_comparison/comparison.png'
    if os.path.exists(src_cmp):
        shutil.copy(src_cmp, 'static/plots/comparison.png')
    for m in ['cnn','lstm','wav2vec2']:
        src = f'results/confusion_matrix/cm_{m}.png'
        if os.path.exists(src):
            shutil.copy(src, f'static/plots/cm_{m}.png')
    return render_template('comparison.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error':'no file uploaded'}), 400
    f = request.files['file']
    filename = secure_filename(f.filename)
    if filename == '':
        return jsonify({'error':'invalid filename'}), 400
    tmp_path = os.path.join('instance', filename)
    f.save(tmp_path)
    model_name = request.form.get('model', 'cnn')
    start = time.time()
    try:
        pred, conf, info = predictor.predict_file(tmp_path, model_name)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    duration = time.time() - start
    # save to db
    conn = sqlite3.connect(config.DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO predictions (filename, model, prediction, confidence, processing_time, timestamp) VALUES (?, ?, ?, ?, ?, datetime("now"))', (filename, model_name, pred, float(conf), duration))
    conn.commit()
    conn.close()
    os.remove(tmp_path)
    return jsonify({'prediction': pred, 'confidence': conf, 'model': model_name, 'processing_time': duration, 'info': info})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
