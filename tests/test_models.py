import torch
from src.models.cnn_model import SimpleCNN
from src.models.lstm_model import SimpleLSTM

def test_cnn_forward():
    model = SimpleCNN()
    x = torch.randn(2,1,128,128)
    out = model(x)
    assert out.shape[0]==2

def test_lstm_forward():
    model = SimpleLSTM()
    x = torch.randn(2,100,13)
    out = model(x)
    assert out.shape[0]==2
