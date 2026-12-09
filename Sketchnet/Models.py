import cupy as cp
import numpy as np
from .Loss_functions import *
from collections.abc import Callable
from Metrics import *
from .batcher import *
from functools import partial
__all__=['L1','L2','NoReg']


class sequential:
  def __init__(self, input_features:int, output_features:int, model:list=None):
    self.input_features = input_features
    self.output_features = output_features
    if model is not None:
      self.model = model
    else: self.model = []
    
  def compile_model (self,
                loss_function:function,
                learning_rate:float=1e-4,
                learning_rate_schedualing:str = False, 
                ):
    self.n_layers = len(self.model)
    self.loss_function = loss_function
    self.global_learning_rate = learning_rate
    self.learning_rate = learning_rate
    self.learning_rate_schedual= learning_rate_schedualing
    self.analytics={}
    self.analytics["batch error"]=[]
    self.analytics["total_weights"]=[]
    self.analytics["layer_gradients"]={}
  def add (self, layer):
    self.model.append({"layer_obj": layer, "type":type(layer).__name__})
    print (f"model: {self.model}")

  def forward_pass(self, input):
    #print('inside forward pass')
    output = input
    for i in range(self.n_layers):
      layer = self.model[i]["layer_obj"]
      output = layer.forward(output)
    return output

  def back_pass(self, gradient:cp.ndarray, learning_rate):
    gradient
    for i in range (self.n_layers-1,-1,-1):
      #print(f"{i=}")
      gradient = self.model[i]["layer_obj"].backward(learning_rate=learning_rate, upstream_gradient=gradient)

    return gradient

  def fit (self, x:cp.array, y:cp.array, epochs:float, learning_rate:float,metric:Callable[[cp.ndarray, cp.ndarray],cp.ndarray]=None, batch_size:int=1, validation_x=None, validation_y=None):
    use_validation = metric is not None and validation_x is not None and validation_y is not None
    print (f"{metric=}")
    print (f'{use_validation=}')
    if use_validation: 
      validation_metric = metric()
      validation_y = cp.asarray(validation_y,dtype=cp.float32)
      validation_x = cp.asarray(validation_x,dtype=cp.float32)
      val_rows,_ = validation_y.shape
      print(f"{val_rows=}")
    rows,_=x.shape
    self.learning_rate = learning_rate
    x = cp.asarray(x,dtype=cp.float32)
    y = cp.asarray(y,dtype=cp.float32)
    for epoch in range (epochs):
      self.sum_abselute_error = 0
      print (f'{epoch=}')
      for i in range(0, rows, batch_size):
        y_pred = self.forward_pass(input=x[i:i+(batch_size)])
        #print (f'{y_pred.shape=}')
        loss,mean_error = self.loss_function(y=y[i:i+(batch_size)], y_pred=y_pred)
        self.back_pass(learning_rate=self.learning_rate, loss_gradient=loss)
      self.analytics["batch error"].append(float(mean_error))
      
      if use_validation:
        error = []
        for i in range(0, val_rows, batch_size):
          validation_prediction=self.predict(validation_x[i:i+(batch_size)])
          error.append(float(validation_metric(validation_prediction, validation_y[i:i+(batch_size)])))
        print (f'{epoch=}, metric={sum(error)/len(error)}, {mean_error=}')
      #self.learning(current_epoch=epoch, total_epochs=epochs)

  def fit_with_batcher(self, x_data, y_data, learning_rate:float, epochs:int, batch_size:int, axis:int):
    make_batcher = partial(ndim_batcher, x_data, y_data, shuffle=True, batch_size=batch_size, axis=axis)
    self.learning_rate = learning_rate
    error=[]
    for epoch in range (epochs):
      for batch_x, batch_y in make_batcher():
        y_pred = self.forward_pass(input=batch_x)
        loss,batch_error = self.loss_function(y=batch_y, y_pred=y_pred)
        self.back_pass(learning_rate=self.learning_rate, gradient=loss)
        error.append(float(cp.mean(batch_error)))
        if epoch%(epochs/10) == 0:
          print (epoch)
    return error




  def predict(self, x, output_activation:str = None):
    x = cp.asarray(x,dtype=cp.float32)
    return self.forward_pass(x)

  '''def predict(self, x, output_activation:str = None):
    x = cp.asarray(x,dtype=cp.float32)
    feed = [x]
    for i in range(self.n_layers):
      #rint('inside forward pass loop')
      layer = self.model[i]["layer_obj"]
      
      feed.append(layer.forward(feed[-1]))
      #print (f'forward pass: {feed[i]}')
    return feed [-1] 
  
      
      feed = cp.asarray(x)
      feed_out = []
      for i in range(self.n_layers):
        feed = self.model[i]["layer_obj"].forward(feed_out)
        feed_out.append(float(feed[0,0]))
     if output_activation == "sigmoid":
        return sigmoid_forwards(feed_out[-1])
      else:
        return feed_out[-1]''' 


