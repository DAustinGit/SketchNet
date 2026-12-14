import cupy as cp
from .Activation_functions import *
from .initialisation import *
from  .Optemisers import *                                                                                                                                                                                                          
from .regularisation_mod import *
import math
__all__ = ['L1', 'L2', 'NoReg']
class Dense:
  def __init__(self, shape:tuple,
                activation:object,
                stage:str="hidden", 
                biases_init_type:str="Fill", 
                biases_val:float=0, 
                weights_init_type:str="He", 
                regularisation:object=None,
                n_dimension=2, 
                optemiser:object=gradientDescent, 
                frozen:bool=False)->cp.ndarray:
  #def __init__(self, shape:tuple, activation:type[Any], stage:str="hidden", biases_init:str="Fill", biases_val:float=0, weights_init:str="He", regularisation:object=None, ):  
    #print(f"{shape=}")
    n = shape[-1]
    biases_shape = (1,n)
    #print(f"{biases_shape=}")
    self.biases = biases_init(biases_shape, biases_init_type)
    self.weights = weights_init(shape, weights_init_type)
    self.activation_function = activation()
    self.regularisation = regularisation if regularisation is not None else NoReg()
    self.params = {"regularisation":type(regularisation).__name__, "activation":type(activation).__name__}
    #print (f'{type(self.activation_function).__name__=},{type(self.optemiser).__name__=}, {type(self.regularisation).__name__=}')
    #print (f'{self.weights.shape=}')
    #print (f'{self.biases.shape=}')
    self.optemiser=optemiser()
    self.frozen=frozen
    print (f"Dense, {activation=},{optemiser=}, {frozen=}")

  def forward (self, input, needs_grad=True)->cp.ndarray:
    
    #print (f'{self.input.shape=}@{self.weights.shape=}+{self.biases.shape=}')
    linear_output = (input@self.weights) + self.biases
    #print (f"{self.linear_output.shape=}")
    activation = self.activation_function.forwards(linear_output)
    if needs_grad:
      self.input = input
      self.activation = activation
      self.linear_output = linear_output
    return activation
  
  def backward (self,learning_rate:float, upstream_gradient:cp.ndarray)->cp.ndarray:
    deriv = self.activation_function.backwards(self.linear_output)
    delta = upstream_gradient * deriv 
    if cp.ndim(self.input) > 2:
      dW_base = cp.sum(cp.swapaxes(self.input, -1, -2)@ delta, axis = 0)
    else:
      dW_base = cp.swapaxes(self.input, -1, -2)@ delta
    down_streem_gradient = delta@cp.swapaxes(self.weights, -1, -2)
    if not self.frozen:
      dW = dW_base +self.regularisation.grad(self.weights)
      self.weights, self.biases = self.optemiser.optemise(weights=self.weights, biases=self.biases, dw=dW, error_deriv=delta, learning_rate=learning_rate)     
    return down_streem_gradient

class Attention:
  def __init__ (self, n_heads:cp.ndarray, batch_size, m:int, n_tokens:int, optemiser:object=Adam, ):
    print (f"Attention, {n_heads=},{optemiser=}, {batch_size=}")
    rng = cp.random.default_rng()
    self.batch_size = batch_size
    self.m = m
    self.d_head = m//n_heads 
    self.n_heads = n_heads
    self.n_tokens = n_tokens
    head_size = (n_heads, m, self.d_head)
    self.Qw = weights_init(head_size, "He")
    self.Vw = weights_init(head_size, "He")
    self.Kw = weights_init(head_size, "He")
    self.opt_q, self.opt_k, self.opt_v, self.opt_a = optemiser(), optemiser(), optemiser(), optemiser()
    self.Aw = rng.standard_normal(size=(m, m), dtype=cp.float32) * cp.sqrt(2.0 / self.m)
    self.activation = soft_max()
  def forward(self,input_tensor:cp.ndarray):
    self.dk = self.Kw.shape[-1]
    self.input_tensor=input_tensor
    
    _,n_tokens,m = input_tensor.shape
    input_tensor = cp.reshape (input_tensor, (self.batch_size, 1, n_tokens, m))
    #print(f"{input_tensor.shape=}")
    #print(f"{self.Qw.shape=}")
    self.Q = input_tensor @ self.Qw
    #print(f"{input_tensor.shape=}@{self.Qw.shape=}={self.Q.shape=}")
    self.V = input_tensor @ self.Vw
    self.K = input_tensor @ self.Kw
    Kt = cp.swapaxes(self.K,-1,-2)
    self.dksqt = math.sqrt(self.dk)
    Z = ((self.Q @ Kt))/self.dksqt
    self.S = self.activation.forwards(Z)
    #print(f"{Z.shape=}")
    #print(f"{self.S.shape=}")
    A = (self.S @ self.V) 
    #print (f'{A.shape=}')
    self.At = cp.swapaxes(A, -2, -3)
    self.At = cp.reshape(self.At, (self.batch_size, self.n_tokens, self.m))
    #print (f'{self.At.shape=}')
    A = self.At@self.Aw
    #print (f'{A.shape=}')
    return A

  def backward(self, learning_rate:float, upstream_gradient:cp.ndarray):
    batch, n_tokens, m = upstream_gradient.shape
    h, k_head = self.n_heads, self.dk
    dAw = cp.sum(cp.swapaxes(self.At, -1,-2)@ upstream_gradient)
    dAt = upstream_gradient @ self.Aw.T 
    dA = cp.reshape(dAt, (batch, n_tokens, h, k_head))
    dA = cp.swapaxes(dA, -2, -3)
    dV = cp.swapaxes(self.S, -1, -2) @ dA
    dS = dA @ cp.swapaxes(self.V, -1, -2)
    #print(f'{dA.shape=}{self.S.shape=}')

    row_sum = cp.sum(dS*self.S, axis =-1, keepdims = True)
    dZ = self.S *(dS-row_sum)
    #print(f'{dZ.shape=}{self.K.shape=}')
    dQ = (dZ@self.K)/self.dksqt
    dK = (cp.swapaxes(dZ, -1, -2)@self.Q)/self.dksqt               ### wrong shape 4,1,6,6
    xt = cp.swapaxes(self.input_tensor[:, None], -1, -2)                     
    dQw = cp.sum(xt @ dQ, axis=0)                                            
    dKw = cp.sum(xt @ dK, axis=0)
    dVw = cp.sum(xt @ dV, axis=0)
    #print(f'{dKw.shape=}{xt.shape=}@{dK.shape=}={dKw.shape=}')
    #print(f'{dQ.shape=}{self.Qw.shape=}')
    #print(f'{dK.shape=}{self.Kw.shape=}')
    #print(f'{dV.shape=}{self.Vw.shape=}')

    d_inp = dQ @ cp.swapaxes(self.Qw, -1, -2) + dK @ cp.swapaxes(self.Kw, -1, -2)+ dV @ cp.swapaxes(self.Vw, -1, -2),

    self.Qw = self.opt_q.optemise (weights=self.Qw, dw=dQw, learning_rate=learning_rate)
    self.Vw = self.opt_v.optemise (weights=self.Vw, dw=dVw, learning_rate=learning_rate)
    self.Kw = self.opt_k.optemise (weights=self.Kw, dw=dKw, learning_rate=learning_rate)
    self.Aw = self.opt_a.optemise (weights=self.Aw, dw=dAw, learning_rate=learning_rate)
    return d_inp

class Flatten:
  def __init__(self):
    print ("flatten")
  def forward(self,input_tensor:cp.ndarray):
    print ("inside_flatten")
    self.shape:tuple = input_tensor.shape
    return input_tensor.flatten()

  def backward(self, upstream_gradient:cp.ndarray, learning_rate:float):
    return upstream_gradient.reshape(self.shape)

class Dropout:
  def __init__(self, dropout, static:bool=False):
    self.static = static
    self.dropout = dropout
    self.rng = cp.random.default_rng()
  def forward(self, input, needs_grad=True):
    if needs_grad:
      self.mask = (self.rng.random(input.shape) >= self.dropout).astype(input.dtype) / (1 - self.dropout)
      return input * self.mask

  def backward(self, learning_rate:float, upstream_gradient:cp.ndarray):
    return upstream_gradient*self.mask