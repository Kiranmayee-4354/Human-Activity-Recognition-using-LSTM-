import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, classification_report
import os
import sys

# Set paths
DATASET_PATH = r"c:\Users\ganym\Downloads\uci\UCI-HAR Dataset"

SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z"
]

def load_signals(subset):
    print(f"Loading {subset} signals..."); sys.stdout.flush()
    signals_data = []
    for i, signal in enumerate(SIGNALS):
        filename = f"{DATASET_PATH}/{subset}/Inertial Signals/{signal}_{subset}.txt"
        print(f"  [{i+1}/{len(SIGNALS)}] Loading {signal}..."); sys.stdout.flush()
        df = pd.read_csv(filename, header=None, sep=r'\s+', engine='python')
        signals_data.append(df.values)
    
    # Transpose and stack to (samples, 128, 9)
    print(f"  Stacking signals for {subset}..."); sys.stdout.flush()
    return np.transpose(np.array(signals_data), (1, 2, 0))

def load_y(subset):
    filename = f"{DATASET_PATH}/{subset}/y_{subset}.txt"
    y = pd.read_csv(filename, header=None, sep=r'\s+', engine='python')
    return y.values.flatten() - 1  # 0-indexed labels

class LSTMModel(nn.Module):
    def __init__(self):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size=9, hidden_size=100, batch_first=True)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(100, 50)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(50, 6)

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, (hn, cn) = self.lstm(x)
        # out: (batch, seq_len, hidden)
        # Use final time step hidden state
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

def main():
    print("Loading data..."); sys.stdout.flush()
    X_train = load_signals("train")
    X_test = load_signals("test")
    y_train = load_y("train")
    y_test = load_y("test")

    print(f"X_train shape: {X_train.shape}"); sys.stdout.flush()
    print(f"X_test shape: {X_test.shape}"); sys.stdout.flush()

    # Convert to torch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print("Building model..."); sys.stdout.flush()
    model = LSTMModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(model); sys.stdout.flush()

    print("Training model..."); sys.stdout.flush()
    epochs = 20
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}, Accuracy: {100*correct/total:.2f}%"); sys.stdout.flush()

    import numpy as np
    print("Evaluating model..."); sys.stdout.flush()
    model.eval()
    all_preds = []
    with torch.no_grad():
        correct = 0
        total = 0
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
    
    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%"); sys.stdout.flush()

    # Metrics
    cm = confusion_matrix(y_test.numpy(), np.array(all_preds))
    print("\nConfusion Matrix:"); sys.stdout.flush()
    print(cm); sys.stdout.flush()

    target_names = ['Walking', 'Walking Upstairs', 'Walking Downstairs', 'Sitting', 'Standing', 'Laying']
    print("\nClassification Report:"); sys.stdout.flush()
    report = classification_report(y_test.numpy(), np.array(all_preds), target_names=target_names)
    print(report); sys.stdout.flush()

    # Save results
    with open("results.txt", "w") as f:
        f.write(f"Test Accuracy: {accuracy:.2f}%\n")
        f.write("\nConfusion Matrix:\n")
        f.write(np.array2string(cm) + "\n")
        f.write("\nClassification Report:\n")
        f.write(report)

if __name__ == "__main__":
    main()
