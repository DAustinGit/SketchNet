import sketchnet.Sketchnet.Models as Models 
from sketchnet.Sketchnet.Layers import Dense, Attention, Flatten
from sketchnet.Sketchnet.Activation_functions import relu, linear
from sketchnet.Sketchnet.Loss_functions import mean_squared, multiclass_cross_entropy
from sketchnet.Sketchnet.Optemisers import Adam
from Metrics import MSE
import pandas as pd
import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from pathlib import Path
import time
from dump_model import Dump
#import regularisation_mod as reg
import joblib
import numpy as np
import cupy as cp

d = np.genfromtxt("attention_mean_task.csv", delimiter=",", skip_header=1)
x = cp.asarray(d[:, 2:10].reshape(256, 6, 8), dtype=cp.float32)
y = cp.asarray(d[:, 10:18].reshape(256, 6, 8), dtype=cp.float32)
print (f"{x.shape}")


def get_scale_params(train_array):
    """Calculates mean and std from training data only."""
    train_array = np.array(train_array)
    mean = np.mean(train_array, axis=0, keepdims=True)
    std = np.std(train_array, axis=0, keepdims=True, ddof=0)
    std = np.where(std == 0, 1.0, std)
    return mean, std

def apply_scale(array, mean, std):
    """Applies pre-calculated training mean and std to any dataset."""
    return (np.array(array) - mean) / std

target_cols = [
    "NumRotatableBonds",
    "MolWt", "MolLogP", "MolMR", "HeavyAtomCount", "NumHeteroatoms", "NumValenceElectrons",
    "NumAromaticRings", "NumAliphaticRings", "RingCount", "H_Bond_density", "polarity_ratio"
]



model = Models.sequential(input_features=4, output_features=1)

model.add(Attention(n_heads=1,batch_size=256, m=8, n_tokens=6, optemiser=Adam))
#model.add(Flatten())
model.add(Dense((8, 8), activation=linear, optemiser=Adam))

data_path = "curated-solubility-dataset"
model.compile_model(loss_function=mean_squared)
print("training model...")
s = time.process_time()
error = model.fit_with_batcher(x_data=x, y_data=y, epochs=10000, learning_rate=0.001, batch_size=256, axis=0)
p = time.process_time()



fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 20))
axes[0].plot(error, marker='o', color='purple')
#axes[0].set_yscale('log')
axes[0].set_title("MSE")
axes[0].set_xlabel("batches")
axes[0].set_ylabel("MSE")
axes[0].grid(True)

plt.show()