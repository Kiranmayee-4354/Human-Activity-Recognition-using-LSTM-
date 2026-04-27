import pandas as pd
import numpy as np
import torch
import os

print("Imports successful")

# Set paths
DATASET_PATH = r"c:\Users\ganym\Downloads\uci\UCI-HAR Dataset"

SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z"
]

def load_signals(subset):
    print(f"Loading {subset} signals...")
    signals_data = []
    for signal in SIGNALS:
        filename = f"{DATASET_PATH}/{subset}/Inertial Signals/{signal}_{subset}.txt"
        df = pd.read_csv(filename, header=None, sep=r'\s+', engine='python')
        signals_data.append(df.values)
    return np.transpose(np.array(signals_data), (1, 2, 0))

if __name__ == "__main__":
    X_train = load_signals("train")
    print(f"X_train shape: {X_train.shape}")
    print("Done")
