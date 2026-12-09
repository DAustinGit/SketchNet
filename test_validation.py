import Sketchnet.Models as Models 
from Sketchnet.Layers import Dense, Dropout
from Sketchnet.Activation_functions import relu, linear
from Sketchnet.Loss_functions import mean_squared
from Sketchnet.Optemisers import Adam, gradientDescent
from Metrics import MSE
import pandas as pd
import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from pathlib import Path
import time
from Sketchnet.batcher import ndim_batcher
from Metrics import MSE, R2Score
from Sketchnet.regularisation_mod import L1, L2
import joblib
import matplotlib.pyplot as plt
from Sketchnet.connections import skip
data_path = "curated-solubility-dataset"
#params = pd.DataFrame(data)
X_train = pd.read_csv("data//"+data_path+"_x_train.csv")
Y_train = pd.read_csv("data//"+data_path+"_y_train.csv")
X_test = pd.read_csv("data//"+data_path+"_x_test.csv")
Y_test = pd.read_csv("data//"+data_path+"_y_test.csv")
print (X_train.head())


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

X_train_numeric = X_train[target_cols].to_numpy()
X_mean, X_std = get_scale_params(X_train_numeric)
Y_mean, Y_std = get_scale_params(Y_train)
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[target_cols] = apply_scale(X_train[target_cols], X_mean, X_std)
Y_train_scaled= apply_scale(Y_train, Y_mean, Y_std)
X_test_scaled[target_cols] = apply_scale(X_test[target_cols], X_mean, X_std)
Y_test_scaled= apply_scale(Y_test, Y_mean, Y_std)


model = Models.sequential(input_features=4, output_features=1)


model.add(Dense((13,120), activation=relu, optemiser=Adam, regularisation=L2(lam=1e-4)))
model.add(Dropout(dropout=0.1))
model.add(Dense((120,30), activation=relu, optemiser=Adam, regularisation=L2(lam=1e-4)))
model.add(Dropout(dropout=0.1))
model.add(Dense((30,1), activation=linear, optemiser=Adam))

data_path = "curated-solubility-dataset"
model.compile_model(loss_function=mean_squared)
Y_train_scaled = Y_train_scaled.reshape(-1, 1)
Y_test_scaled = Y_test_scaled.reshape(-1, 1)
print("training model...")
#batcher = ndim_batcher(x_data=X_train_scaled.to_numpy(), y_data=Y_train_scaled, batch_size=32)
s = time.process_time()
batch,_ = Y_train_scaled.shape
error = model.fit_with_batcher(x_data=X_train_scaled.to_numpy(), y_data=Y_train_scaled, batch_size=batch, epochs=20000, learning_rate=1e-3, axis=0)
p = time.process_time()
print (f"{p-s} seconds")


def predict(model, data):
    print ("predicting model....")
    s = time.process_time()
    predictions = model.predict (data)
    p = time.process_time()
    print (f"{p-s} seconds")
    return predictions.get()

train_predictions = predict(model, X_train_scaled)
test_predictions = predict(model, X_test_scaled)

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(20, 20))
axes[0].plot(error, marker='o', color='purple')
#axes[0].set_yscale('log')
axes[0].set_title("MSE")
axes[0].set_xlabel("batches")
axes[0].set_ylabel("MSE")
axes[0].grid(True)


x_cpu = Y_test_scaled.ravel()

axes[1].scatter(Y_train_scaled, train_predictions, marker='o', color='purple')
axes[1].set_title("train set Experimental logS vs Predicted logS")
axes[1].set_xlabel("Experimental LogS")
axes[1].set_ylabel("Predicted logS")
axes[1].grid(True)

axes[2].scatter(Y_test_scaled, test_predictions, marker='o', color='purple')
axes[2].set_title("test set Experimental logS vs Predicted logS")
axes[2].set_xlabel("Experimental LogS")
axes[2].set_ylabel("Predicted logS")
axes[2].grid(True)
metrics = R2Score()
train_R2 = metrics(train_predictions, Y_train_scaled)
test_R2 = metrics(test_predictions, Y_test_scaled)

print (f'{train_R2=}, {test_R2=}')
print (f'{train_R2-test_R2=}')
plt.show()