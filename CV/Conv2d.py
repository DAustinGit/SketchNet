import cupy as cp
import image_strides as Is
class convelutionLayer:
  def __init__(self,kernel_size:int, strides:int, num_kernels:int, shape:tuple)->cp.ndarray: 
    self.kernel_size = kernel_size
    self.num_kernels = num_kernels
    self.H, self.W,self.C = shape
    self.m_out = (self.kernel_size**2)*self.C
    self.weights=rng.standard_normal(size=(self.num_kernels, self.m_out)) * cp.sqrt(2.0 / self.m_out)
    self.biases=rng.uniform(-0.2,0.2, size =(1, self.num_kernels))
  def forwards (self, img_tensor:cp.ndarray)->cp.ndarray:
    self.img_strided, self.idx = Is.im2col(img_tensor, self.kernel_size)
    self.output_tensor = (self.weights@self.img_strided)+self.biases.T
    return cp.maximum(0, self.output_tensor)

  def back_propropergation (self, upstream_gradient:cp.ndarray)->cp.ndarray:  
    self.activation_deriv = cp.where(self.output_tensor > 0, 1, 0)
    self.error_deriv = upstream_gradient * self.activation_deriv
    self.weights_deriv = cp.sum(self.input.swapaxes(-1, -2) @ self.error_deriv, axis=0)
    down_streem_gradient = IS.col2im(self.error_deriv @ self.weights.T, self.idx)
    self.weights -= (self.parent_model.learning_rate*self.weights_deriv)
    self.biases -= (self.parent_model.learning_rate*cp.sum(self.error_deriv, axis=0, keepdims=True))
    return down_streem_gradient  
