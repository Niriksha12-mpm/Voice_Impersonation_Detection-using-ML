import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import soundfile as sf
from src.models.lstm_model import SimpleLSTM
from src.features.extract import extract_mfcc

class MFCCDataset(Dataset):
    def __init__(self, files, labels):
        self.files = files
        self.labels = labels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        y, sr = sf.read(self.files[idx])
        if y.ndim>1:
            y = np.mean(y, axis=1)
        mfcc = extract_mfcc(y, sr=sr)
        # pad/truncate to fixed length
        maxlen = 100
        if mfcc.shape[0] < maxlen:
            pad = np.zeros((maxlen-mfcc.shape[0], mfcc.shape[1]))
            mfcc = np.vstack([mfcc, pad])
        else:
            mfcc = mfcc[:maxlen]
        return mfcc.astype('float32'), np.array([self.labels[idx]], dtype='float32')

def gather_data():
    real_dir = os.path.join('data','raw','real')
    fake_dir = os.path.join('data','raw','fake')
    files=[]; labels=[]
    for f in os.listdir(real_dir):
        files.append(os.path.join(real_dir,f)); labels.append(0.0)
    for f in os.listdir(fake_dir):
        files.append(os.path.join(fake_dir,f)); labels.append(1.0)
    return files, labels

def train(epochs=3):
    files, labels = gather_data()
    ds = MFCCDataset(files, labels)
    dl = DataLoader(ds, batch_size=4, shuffle=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SimpleLSTM().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss()
    for epoch in range(epochs):
        for X,y in dl:
            X = torch.tensor(X).to(device)
            y = torch.tensor(y).to(device)
            out = model(X)
            out = torch.sigmoid(out)
            loss = loss_fn(out, y.squeeze(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        print(f'epoch {epoch} loss {loss.item():.4f}')
    os.makedirs('models/lstm', exist_ok=True)
    torch.save(model.state_dict(), 'models/lstm/lstm_smoke.pth')

if __name__=='__main__':
    train()
