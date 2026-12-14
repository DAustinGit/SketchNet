  
import pandas as pd
import cupy as cp
from sketchnet.Sketchnet.Layers import *
import re
def Dump(model, analytics=None, filepath="model.npz"):
    try:
      save_dict ={}
      dict = model.model
      df = pd.DataFrame(dict)
     # df_analysis = pd.DataFrame(analytics)
      df = df.drop(columns=["layer_obj"], errors='ignore')
      df.to_csv('model.csv', index_label='index')
     # df_analysis.to_csv('analytics.csv', index=False)
      for i in range (len(dict)):
        save_dict[f'w_{i}'] = dict[i]["layer_obj"].weights
        save_dict[f'b_{i}'] = dict[i]["layer_obj"].biases
        save_dict[f'layer_params_{i}'] = dict[i]["layer_obj"].params
      cp.savez_compressed(filepath, **save_dict)
    except Exception as e:
      print (e) 

def Load (filepath="model.npz")->list:
    try:
      df = pd.read_csv('model.csv', index_col='index')
      params = {int(k): v for k, v in df.to_dict(orient='index').items()}
      print (f"params  {params}")
      data = cp.load(filepath)
      model=[]
      for i in range (len(params)):
        layer_type = params[i]['type']
        model[i]["layer_obj"] = layer_type(weights=data[f'w_{i}'], biases=data[f'b_{i}'],activation_function=params[i]["activation_function"], stage = params[i]["type"]) 
      return params
    except Exception as e:
          print (e)  
