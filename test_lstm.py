import torch
import torch.nn as nn
import sys

class LSTMModel(nn.Module):
    def __init__(self):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size=9, hidden_size=100, batch_first=True)
        self.fc = nn.Linear(100, 6)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

if __name__ == "__main__":
    print("Initializing model..."); sys.stdout.flush()
    model = LSTMModel()
    print("Generating random input..."); sys.stdout.flush()
    x = torch.randn(64, 128, 9)
    print("Running forward pass..."); sys.stdout.flush()
    y = model(x)
    print("Output shape:", y.shape); sys.stdout.flush()
    print("Success")
