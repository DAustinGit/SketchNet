import cupy as cp
class gradientDescent:
  def optemise(self, weights:cp.ndarray, biases:cp.ndarray, dw:cp.ndarray, error_deriv:cp.ndarray, learning_rate:float):
    weights -= learning_rate*dw
    biases -= learning_rate*cp.sum(error_deriv, axis=0, keepdims=True)  
    return weights, biases

class Adam:
  def __init__(self, beta1:float=0.9, beta2:float=0.999, epsilon:float=1e-8):
    self.beta1 = beta1
    self.beta2 = beta2
    self.epsilon = epsilon 
    self.first_moment_b = 0
    self.first_moment_w = 0
    self.second_moment_b = 0
    self.second_moment_w = 0
    self.t = 0
  def optemise (self,dw:cp.ndarray, weights:cp.ndarray,learning_rate:float,  biases:cp.ndarray=None,  error_deriv:cp.ndarray=None, ):
    self.t += 1
    self.first_moment_w = self.first_moment_w*self.beta1 + (1-self.beta1)*dw
    self.second_moment_w = self.second_moment_w*self.beta2 +(1-self.beta2)*dw**2
    mt_hat = self.first_moment_w/(1-self.beta1**self.t)
    vt_hat = self.second_moment_w/(1-self.beta2**self.t)
    weights -= learning_rate*(mt_hat/(cp.sqrt(vt_hat)+self.epsilon))
    if biases is None:
      return weights
    axes_to_sum = tuple(range(error_deriv.ndim - 1))                                #dynamicall select dims to sum across 0+1 for 3d and 0 for 2d
    gb = cp.sum(error_deriv, axis=axes_to_sum)

    self.first_moment_b = self.first_moment_b*self.beta1 + (1-self.beta1)*gb
    self.second_moment_b = self.second_moment_b*self.beta2 +(1-self.beta2)*gb**2
    mb_hat = self.first_moment_b/(1-self.beta1**self.t)
    vb_hat = self.second_moment_b/(1-self.beta2**self.t)
    biases -= (learning_rate*mb_hat/(cp.sqrt(vb_hat)+self.epsilon))
    return weights, biases

  def reset(self):
    self.t = 0
    self.first_moment_b = 0
    self.first_moment_w = 0
    self.second_moment_b = 0
    self.second_moment_w = 0
   
    
    
    
