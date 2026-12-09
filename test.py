import Models 
from Layers import Dense
from Activation_functions import relu, linear
from Loss_functions import mean_squared
from Optemisers import Adam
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

model.add(Dense((13,26), activation=relu, optemiser=Adam))
model.add(Dense((26,26), activation=relu, optemiser=Adam))
model.add(Dense((26,26), activation=relu, optemiser=Adam))
model.add(Dense((26,1), activation=linear, optemiser=Adam))

data_path = "curated-solubility-dataset"
model.compile_model(loss_function=mean_squared)
Y_train_scaled = Y_train_scaled.reshape(-1, 1)
Y_test_scaled = Y_test_scaled.reshape(-1, 1)
print("training model...")
s = time.process_time()
model.fit(x=X_train_scaled, y=Y_train_scaled, epochs=30, learning_rate=0.001, batch_size=32, metric=MSE, validation_y=Y_test_scaled, validation_x=X_test_scaled)
p = time.process_time()
print (f"{p-s} seconds")
#Dump(model)
#joblib.dump(model, 'model')
#loaded_model=joblib.load('model')
print("training loaded_model...")
#loaded_model.fit(x=X_train_scaled, y=Y_train_scaled, epochs=1, learning_rate=0.001, batch_size=1)
print ("predicting model....")
#loaded_model.predict
rows_test,_=X_test_scaled.shape
rows_train,_=X_train_scaled.shape
print(f'{rows_train=}')
train_prediction=[]
for i in range (rows_train):
  train_pred = model.predict (X_train_scaled[i:i+1])
  #print(f'{train_pred=}')
  #print (f" predicted train y: {train_pred} label: {Y_train[i]}")
  train_prediction.append(train_pred)
  #print(f'{Y_train_scaled[i:i+1]=} {train_pred=}')

