import os
import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from src.inference.predict import Predictor

def gather_files():
    real = [os.path.join('data','raw','real',f) for f in os.listdir(os.path.join('data','raw','real'))]
    fake = [os.path.join('data','raw','fake',f) for f in os.listdir(os.path.join('data','raw','fake'))]
    files = real + fake
    labels = [0]*len(real) + [1]*len(fake)
    # simple deterministic split: first 80% train, last 20% test
    combined = list(zip(files, labels))
    combined.sort()
    n = len(combined)
    split = int(0.8*n)
    train = combined[:split]
    test = combined[split:]
    return train, test

def evaluate():
    os.makedirs('results/confusion_matrix', exist_ok=True)
    os.makedirs('results/model_comparison', exist_ok=True)
    pred = Predictor()
    train, test = gather_files()
    models = ['cnn','lstm']
    # include wav2vec2 if available
    try:
        if pred.wav2vec is not None and pred.wav2vec.model is not None:
            models.append('wav2vec2')
    except Exception:
        pass
    metrics = {}
    for m in models:
        y_true = []
        y_pred = []
        for path,label in test:
            try:
                p,score,info = pred.predict_file(path, model_name=m)
                y_true.append(label)
                y_pred.append(1 if p=='fake' else 0)
            except Exception as e:
                print('skip', path, e)
        if len(y_true)==0:
            continue
        acc = accuracy_score(y_true, y_pred)
        prec,rec,f1,_ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        cm = confusion_matrix(y_true, y_pred)
        metrics[m] = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'n_test': len(y_true)}
        # plot confusion matrix
        plt.figure(figsize=(4,3))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('pred')
        plt.ylabel('true')
        plt.title(f'Confusion Matrix - {m}')
        plt.savefig(f'results/confusion_matrix/cm_{m}.png')
        plt.close()

    # create comparison bar charts
    if metrics:
        names = list(metrics.keys())
        accs = [metrics[n]['accuracy'] for n in names]
        precs = [metrics[n]['precision'] for n in names]
        recs = [metrics[n]['recall'] for n in names]
        f1s = [metrics[n]['f1'] for n in names]
        plt.figure(figsize=(6,4))
        x = range(len(names))
        plt.bar(x, accs, width=0.2, label='accuracy')
        plt.bar([i+0.2 for i in x], precs, width=0.2, label='precision')
        plt.bar([i+0.4 for i in x], recs, width=0.2, label='recall')
        plt.bar([i+0.6 for i in x], f1s, width=0.2, label='f1')
        plt.xticks([i+0.3 for i in x], names)
        plt.legend()
        plt.title('Model comparison')
        plt.savefig('results/model_comparison/comparison.png')
        plt.close()

    # save metrics JSON
    with open('results/model_comparison/metrics.json','w') as f:
        json.dump(metrics, f, indent=2)
    print('Evaluation complete. Metrics saved to results/model_comparison/metrics.json')

if __name__=='__main__':
    evaluate()
