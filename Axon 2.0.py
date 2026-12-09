
#import numpy as np
import cupy as cp
import copy
from AxonCV import image_processing
rng = cp.random.default_rng()
max_itterations = 400
class relu:
  def forwards(Z)->cp.ndarray:
    A = cp.maximum(0, Z)
    return  A
  def backwards(Z)->cp.ndarray:
    return (Z > 0).astype(cp.float32)
    #return cp.where(Z > 0, 1, 0)
class tanh:
  def forwards(Z)->cp.ndarray:
    return cp.tanh(Z)
  def barckwards(Z)->cp.ndarray:
    return  1 - cp.tanh(Z)**2
class linear:
  def forwards(Z)->cp.ndarray:
    return Z
  def backwards(Z)->cp.ndarray:
    return  cp.ones_like(Z)
class gelu:
  def forwards(Z)->cp.ndarray:
    u = cp.sqrt(2/cp.pi)*(Z+0.044715*(Z**3))
    u = cp.clip(u, -10.0, 10.0)
    return 0.5*Z*(1+cp.tanh(u))
  def backwards(Z):
    u = cp.sqrt(2/cp.pi)*(Z+0.044715*(Z**3))
    dudx = cp.sqrt(2/cp.pi)*(1+0.134145*Z**2)
    return 0.5*(1+cp.tanh(u))+(0.5*Z)*((1-cp.tanh(u)**2)*dudx)
class soft_max:  
  def forwards(Z):
    ex = cp.exp(Z-cp.max(Z,axis=1, keepdims=True))
    return ex/cp.sum(ex,axis=1, keepdims=True)

def sigmoid_forwards(Z):
  a = cp.where(
  Z >= 0,
  1 / (1 + cp.exp(-Z)),
  cp.exp(Z) / (1 + cp.exp(Z))
  )
  return a
def sigmoid_backpropergation(Z):
  return Z*(1-Z)


class optemiser:
  def __init__(self, beta1:float, beta2:float, epsilon:float):
    self.beta1 = beta1
    self.beta2 = beta2
    self.epsilon = epsilon
  def gradient_descent(self, weights:cp.ndarray, biases:cp.ndarray, dw:cp.ndarray, error_deriv:cp.ndarray):
    weights -= self.parent_model.learning_rate*dw
    biases -= self.parent_model.learning_rate*cp.sum(error_deriv, axis=0, keepdims=True)   
  def adam (self, weights:cp.ndarray, biases:cp.ndarray, dw:cp.ndarray, error_deriv:cp.ndarray):
    self.first_moment_w = self.first_moment_w*self.beta1 + (1-self.beta1)*dw
    self.second_moment_w = self.first_moment_w*self.beta2 +(1-self.beta2)*dw**2
    mt_hat = self.first_moment_w/(1-self.beta1**self.t)
    vt_hat = self.second_moment_w/(1-self.beta2**self.t)
    gb = cp.sum(error_deriv, axis=0, keepdims=True)
    self.first_moment_b = self.first_moment_b*self.beta1 + (1-self.beta1)*gb
    self.second_moment_b = self.first_moment_b*self.beta2 +(1-self.beta2)*gb**2
    mb_hat = self.first_moment_b/(1-self.beta1**self.t)
    vb_hat = self.second_moment_b/(1-self.beta2**self.t)
    weights -= self.learning_rate*(mt_hat/(cp.sqrt(vt_hat)+self.epsilon))
    biases -= (self.learning_rate*mb_hat/(cp.sqrt(vb_hat)+self.epsilon))
    self.t += 1

class denseLayer:
  def __init__(self, parent_instance, m:int, n:int, activation:str = "ReLu", stage:str="hidden"):
    self.parent_model = parent_instance 
    rng = cp.random.default_rng()
    self.m = m
    self.n = n
    self.stage = stage
    if stage == "output":
          self.biases=cp.zeros((1, self.parent_model.output_features))
    else:
      self.biases_n = self.n
      if self.parent_model.biases_init == "rand":
        self.biases=rng.uniform(-0.2,0.2, size =(1, self.biases_n), dtype=cp.float32)
      elif self.parent_model.biases_init == "fill":
        self.biases=cp.full((1, self.biases_n), self.parent_model.Bvals, dtype=cp.float32)

    try:  
      if self.parent_model.weights_init == "He":
        self.weights=rng.standard_normal(size=(self.m, self.n), dtype=cp.float32) * cp.sqrt(2.0 / self.m)
      elif self.parent_model.weights_init == "Xavier":
        self.weights=rng.standard_normal(size=(self.m, self.n), dtype=cp.float32) * cp.sqrt(2.0 / (self.m+self.n))
      elif self.parent_model.weights_init =="fill":
        self.weights = cp.full((self.m, self.n), self.parent_model.Wvals, dtype=cp.float32)
    except Exception as e:
      print ("weights_init must be one of He, Xavier or fill")      

    self.output = cp.array([[]])
    self.input = cp.array([[]])
    self.activation = activation
    self.activation_functions = {
      "ReLU":{"forwards": reLu_forwards, "back_propergation":relu_backpropergation},
      "tanh":{"forwards":tanh_forwards, "back_propergation": tanh_backpropergation},
      "linear":{"forwards":linear_forwards, "back_propergation":linear_backpropergation},
      "GELU":{"forwards":GELU_forwards, "back_propergation":GELU_backpropergation},
      "Softmax":{"forwards":soft_max, "back_propergation":linear_backpropergation},
      "sigmoid":{"forwards":sigmoid_forwards, "back_propergation":linear_backpropergation}

    }
    
    self.activation_func = self.activation_functions[self.activation]["forwards"]
    self.activation_deriv = self.activation_functions[self.activation]["back_propergation"]
    if self.parent_model.regularisation == "L1":
      self.L = 1
      self.regularisation_backwards = self.L1_back_prop
    elif self.parent_model.regularisation =="L2":
      self.L = 2
      self.regularisation_backwards = self.L2_back_prop
    else:
      self.L = 0
      self.regularisation_backwards = self.std_back_prop
 
  def forward (self, input):
    self.input = input
    #self.input = cp.array(input, dtype=cp.float32)
    #print(f"self.input shape: {self.input.shape}, weights shape: {self.weights.shape} ")
    self.linear_output = cp.dot(self.input, self.weights) + self.biases
    #self.weights_sum = cp.sum(cp.abs(self.weights))                                              
    return self.activation_func(self.linear_output)
  
  def L2_back_prop(self,dW_base):
    return dW_base + 2*(self.parent_model.lambda_param*self.weights)
  def L1_back_prop(self,dW_base):
    return dW_base + self.parent_model.lambda_param*cp.sign(self.weights)
  def std_back_prop(self, dW_base):
    return dW_base
  
  def back_propergation (self, upstream_gradient:cp.ndarray)->cp.ndarray:
    deriv = self.activation_deriv(self.linear_output)
    delta = upstream_gradient * deriv 
    dW_base = cp.dot(self.input.T, delta)
    dW_total = self.regularisation_backwards(dW_base)
    down_streem_gradient = cp.dot(delta, self.weights.T)
    self.weights = self.weights-(self.parent_model.learning_rate*dW_total)
    self.biases = self.biases-(self.parent_model.learning_rate*cp.sum(delta, axis=0, keepdims=True))      
    return down_streem_gradient

class convelutionLayer:
  def __init__(self,parent_instance, kernel_size:int, num_kernels:int, H:int ,W:int ,C:int ,flatening=True)->cp.ndarray:
    self.parent_model = parent_instance 
    self.kernel_size = kernel_size
    self.num_kernels = num_kernels
    self.H = H
    self.W = W
    self.C = C
    self.m_out = (self.kernel_size**2)*self.C
    self.weights=rng.standard_normal(size=(self.num_kernels, self.m_out)) * cp.sqrt(2.0 / self.m_out)
    self.biases=rng.uniform(-0.2,0.2, size =(1, self.num_kernels))
  def forwards (self, img_tensor:cp.ndarray)->cp.ndarray:
    self.output_tensor = cp.dot(self.weights, img_tensor)+self.biases.T
    return cp.maximum(0, self.output_tensor)

  def back_propropergation (self, upstream_gradient:cp.ndarray)->cp.ndarray:
    self.activation_deriv = cp.where(self.output_tensor > 0, 1, 0)
    self.error_deriv = upstream_gradient * self.activation_deriv
    self.weights_deriv = cp.dot(self.input.T, self.error_deriv)
    down_streem_gradient = cp.dot(self.error_deriv, self.weights.T)
    self.weights -= (self.parent_model.learning_rate*self.weights_deriv)
    self.biases -= (self.parent_model.learning_rate*cp.sum(self.error_deriv, axis=0, keepdims=True))
    return down_streem_gradient  

class attention:
  def __init__ (self, n_heads:cp.ndarray, batch_size, m:int):
    rng = cp.random.default_rng()
    self.batch_size = batch_size
    self.m = m
    self.d_head = m//n_heads 
    self.n_heads = n_heads
    self.Qw = rng.standard_normal(size=(n_heads, m, self.d_head), dtype=cp.float32) * cp.sqrt(2.0 / self.m)
    self.Vw = rng.standard_normal(size=(n_heads, m, self.d_head), dtype=cp.float32) * cp.sqrt(2.0 / self.m)
    self.Kw = rng.standard_normal(size=(n_heads, m, self.d_head), dtype=cp.float32) * cp.sqrt(2.0 / self.m)
    self.Aw = rng.standard_normal(size=(m, m), dtype=cp.float32) * cp.sqrt(2.0 / self.m)
    

  def forwards(self,input_tensor:cp.ndarray):
    self.dk = self.Kw.shape[-1]
    self.input_tensor=input_tensor
    _,n_tokens,m = input_tensor.shape
    input_tensor = cp.reshape (input_tensor, (self.batch_size, 1, n_tokens, m))
    self.Q = input_tensor @ self.Qw
    self.V = input_tensor @ self.Vw
    self.K = input_tensor @ self.Kw
    Kt = cp.swapaxes(self.K,-1,-2)
    self.dksqt = cp.sqrt(dk)
    Z = ((self.Q @ Kt))/self.dksqt
    self.S = soft_max(Z)
    A = (self.S @ self.V) 
    self.At = cp.swapaxes(A, -2, -3)
    self.At = cp.reshape(self.At, (self.batch_size, self.n_tokens, self.m))
    A = self.At@self.Aw
    return A

  def backwards(self, upstream_gradient:cp.ndarray, ):
    batch, n_tokens, m = upstream_gradient.shape
     
    dAw = cp.sum(cp.swapaxes(self.At, -1,-2))
    dAt = upstream_gradient @ self.Aw.T 
    dA = cp.reshape(dAt, (batch, n_tokens, m, self.num_heads, self.dk))
    dA = cp.swapaxes(dA, -2, -3)
    dV = cp.swapaxes(self.S, -1, -2) @ dA
    dS = dA @ cp.swapaxes(self.V, -1, -2)

    row_sum = cp.sum(self.A, axis =-1, keepdims = True)
    dZ = self.S *(dA-row_sum)
    
    dQ = (dS@self.K)/self.dksqt
    dK = (dS.T @ self.Q)/self.dksqt
    inp_t = cp.swapaxes(self.input_tensor, -1, -2)
    dQw = cp.sum(inp_t @ dQ, axis=0)
    dKw = cp.sum(inp_t @ dK, axis=0)
    dVw = cp.sum(inp_t @ dV, axis=0)
    d_inp = cp.sum(
    dQ @ cp.swapaxes(self.Qw, -1, -2)
    + dK @ cp.swapaxes(self.Kw, -1, -2)
    + dV @ cp.swapaxes(self.Vw, -1, -2),
    axis=1,
    
  ) 
    self.Qw -= (self.parent_model.learning_rate*dQw)
    
def mean_squared(self, y:cp.ndarray, y_pred:cp.ndarray):
  y = cp.asarray(y)
  m,_ = y.shape
  loss_gradient = 2*(y_pred-y)/m
  error = cp.sum((y_pred-y)**2)/m
  return loss_gradient, error

def binary_cross_entropy(self, y:cp.ndarray, y_pred:cp.ndarray):
  m,_ = y.shape
  epsilon = 1e-7
  y_pred = cp.clip(y_pred, epsilon, 1.0 - epsilon)
  error = -(y* cp.log(y_pred)+(1-y)*cp.log(1-y_pred))
  return ((y_pred - y) / m), cp.mean(error) #derivative sent back to output layer

def BCE_withlogits(self, y:cp.ndarray, y_pred:cp.ndarray):
  m,_ = y.shape
  probs = sigmoid_forwards(y_pred)
  error = cp.maximum(y_pred,0)-y_pred*y+cp.log1p(cp.exp(-cp.abs(y_pred)))
  loss_gradient = (probs-y)/m
  return loss_gradient, cp.mean(error)
                                              

def multiclass_cross_entropy (self, y:cp.ndarray, y_pred:cp.ndarray):
  m,_ = y.shape
  epsilon = cp.float32(1e-7)
  y_pred = cp.clip(y_pred, epsilon, cp.float32(1.0) - epsilon)
  error = -(cp.sum(y*cp.log(y_pred), axis=1))
  return (y_pred - y)/m, cp.mean(error) #derivative sent back to output layer
  

class network:
  def __init__(self, parent_instance):
    self.parent_model = parent_instance
  

  
  def forward_pass(self,input) ->cp.ndarray:
    feed = [input]
    layer_weights_sum = []
    for i in range(self.parent_model.n_layers):
      layer = self.parent_model.model[i]["layer_obj"]
      feed.append(layer.forward(feed[-1]))
    return feed [-1]

  def back_pass(self, loss_gradient:cp.ndarray):
    for i in range (self.parent_model.n_layers-1,-1,-1):
      #print (f"loss grad type{type(loss_gradient)}")
      loss_gradient = self.parent_model.model[i]["layer_obj"].back_propergation(upstream_gradient=loss_gradient)
      #cp.append(self.parent_model.analytics["layer_gradients"][i],cp.sum(loss_gradient))
    return loss_gradient

class sequential:
  def compile_model (self,
                input_features:int,
                loss_type=function,
                learning_rate:float=1e-4,
                output_features:int = 1, 
                regularisation:str=None, 
                learning_rate_schedualing:str = False, 
                biases_init:str="rand", Bvals:int=1, 
                Wvals:int=1,
                weights_init:str="rand",  
                lambda_param:float = 0.00001,
                batch_size:int = 1
                ):
    self.loss_function = loss_type
    self.batch_size= batch_size
    self.global_learning_rate = learning_rate
    self.input_features = input_features
    self.learning_rate = learning_rate
    self.output_features = output_features
    self.regularisation = regularisation
    self.learning_rate_schedual= learning_rate_schedualing
    self.biases_init = biases_init
    self.weights_init = weights_init
    self.Wvals = Wvals
    self.Bvals =Bvals
    self.weights_init = weights_init
    self.lambda_param = cp.array(lambda_param)
    self.batch_size = batch_size
    self.n_layers = len(self.model)
    self.analytics={}
    self.analytics["batch error"]=[]
    self.analytics["total_weights"]=[]
    self.analytics["layer_gradients"]={}
    self.model = []


    def add (self): 
      def layer(self):
        layer = {}
    
        def dense (self, stage:str, hidden_features:int, optemiser):
              layer["hidden_features"]=hidden_features
              i = len(self.model)
              if stage == "input": 
                layer_n = hidden_features
                layer_m = input_features  
              elif stage == "output":
                layer_m = self.model[i-1]["hidden_features"]
                layer_n = output_features
                stage = "output"
              elif stage == "hidden":          
                layer_n = hidden_features
                layer_m = self.model[i-1]["hidden_features"]
                stage = "hidden"
              self.model = self.model.append({"layer_obj": denseLayer (self,m=layer_m, n=layer_n,activation=layer["dense"], optemiser=optemiser)})
        def attention (self, n_heads:int, batch_size:int, embedding_size:int):
          layer = {}
          layer["hidden_features"]=embedding_size
          layer["layer_obj"] = attention(n_heads, batch_size, embedding_size)
          self.model = self.model.append(layer)

        def conv2d (self,kernel_size:int, num_kerenels:int, stride, flatening:bool=True):
          self.model = self.model.append({convelutionLayer(self,kernel_size, num_kerenels,flatening,stride)}) 
      def transform(self):
        def flatten(self):
          self.model.append({"layer object": flatten()})
        def reshape(self, input_shape:tuple, output_shape:tuple):
          self.model.append({"layer object": reshape(input_shape, output_shape)})
        def im2col(self, stride=1, kernel_size=4):
          self.model.append({"layer object": im2col(stride, kernel_size)})
        def col2im(self, stride=1, kernel_size=4):
          self.model.append({"layer object": col2im(stride, kernel_size)})



    for i in range(self.n_layers):
      self.analytics["layer_gradients"][i]=cp.array([],dtype=cp.float32)


    
    for i, layer in enumerate (self.model):
      if "dense" in layer:
        if i == 0:
          print ("input layer")  

          stage = "input"


            #if self.loss_type == "BCEwithlogits":
              #layer["activation_function"] = "linear"
        else:
        

        layer["layer_obj"] = denseLayer (self,
                                    m=layer_m, n=layer_n, 
                                    activation=layer["dense"], 
                                    stage=stage
                                    )
      elif "conv" in layer:
        layer["layer_obj"] = convelutionLayer(self,kernel_size=layer["kernel size"], num_kerenels=layer["num kernels"],flatening=["flatening"],stride=["stride"]) 
      elif "n_attention" in layer:
       
                                              


    self.loss_function = loss_function(self)
    self.network = network(self)
    print (f"model: {self.model}")

    if self.learning_rate_schedual == "decay": 
      self.learning = self.decay
    elif self.learning_rate_schedual == "inverse_decay":
      self.learning = self.inverse_decay
    else:
      self.learning = self.std

         
    if loss_type == "MSE":
      self.loss = self.loss_function.mean_squared
    elif loss_type == "BCE":
      self.loss =  self.loss_function.binary_cross_entropy
    elif loss_type == "MCE":
      self.loss =  self.loss_function.multiclass_cross_entropy
    elif loss_type == "BCEwithlogits":
      self.loss =  self.loss_function.BCE_withlogits




    
  def decay(self, current_epoch:int, total_epochs:int):
      if self.learning_rate > self.global_learning_rate/10:
        percentage_remaining = 1-(current_epoch/total_epochs)
        self.learning_rate = (self.global_learning_rate*percentage_remaining)+(self.global_learning_rate/100)
        #print (f"learning rate = {self.learning_rate}")
        #print(f"decay {self.learning_rate}")
  def inverse_decay(self, current_epoch:int, total_epochs:int):
      if self.learning_rate < 4e-5:
        percentage_remaining = 1-(current_epoch/total_epochs)
        self.learning_rate = (self.global_learning_rate/percentage_remaining)
        #print(f"inverse {self.learning_rate}")
  def std (self, current_epoch:int, total_epochs:int)->None:
    return
  
  def train (self, x:cp.array, y:cp.array, epochs):
    rows,_=x.shape
    x = cp.asarray(x,dtype=cp.float32)
    y = cp.asarray(y,dtype=cp.float32)
    for epoch in range (epochs):
      self.sum_abselute_error = 0
      for i in range(0, rows, self.batch_size):
        y_pred = self.network.forward_pass(input=x[i:i+(self.batch_size)])
        loss,mean_error = self.loss(y=y[i:i+(self.batch_size)], y_pred=y_pred)
        self.network.back_pass (loss_gradient=loss)
      self.analytics["batch error"].append(float(mean_error))
      self.learning(current_epoch=epoch, total_epochs=epochs)
 
  def predict(self, x, output_activation:str = None):
    feed_out = cp.asarray(x)
    for i in range(self.n_layers):
      feed_out = self.model[i]["layer_obj"].forward(feed_out)
    if output_activation == "sigmoid":
      return sigmoid_forwards(feed_out[-1])
    else:
      return feed_out[-1] 
  def total_weights (self):
    return (self.analytics["total_weights"])

  def training_error (self):
    return (self.analytics["batch error"])
  def gradients (self):
    return (self.analytics["layer_gradients"])
  def model_analytics (self):
    return (self.analytics)

class convolutionalNetwork(model):
  def __init__ (self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.conv =  convelutionLayer(self,kernel_size=4, num_kernels=16, flatening=True,H=220,W=220,C=3)
    network(self)
  def train_image(self, img:cp.ndarray, epochs:int):
    strided_img,idx = image_processing.im2col(img=img,stride=1, kernel_size=4)
    for i in range(epochs):
      output = self.conv.forwards(img_tensor=strided_img)
      network.forward_pass(output)
      #loss_gradient = backpass()
   

  

    














  

