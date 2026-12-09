import cupy as cp


class relu:
  def forwards(self, Z)->cp.ndarray:
    A = cp.maximum(0, Z)
    return  A
  def backwards(self, Z)->cp.ndarray:
    return (Z > 0).astype(cp.float32)
    #return cp.where(Z > 0, 1, 0)
class tanh:
  def forwards(self, Z)->cp.ndarray:
    return cp.tanh(Z)
  def barckwards(self, Z)->cp.ndarray:
    return  1 - cp.tanh(Z)**2
class linear:
  def forwards(self, Z)->cp.ndarray:
    return Z
  def backwards(self, Z)->cp.ndarray:
    return  cp.ones_like(Z)
class gelu:
  def forwards(self, Z)->cp.ndarray:
    u = cp.sqrt(2/cp.pi)*(Z+0.044715*(Z**3))
    u = cp.clip(u, -10.0, 10.0)
    return 0.5*Z*(1+cp.tanh(u))
  def backwards(self, Z):
    u = cp.sqrt(2/cp.pi)*(Z+0.044715*(Z**3))
    dudx = cp.sqrt(2/cp.pi)*(1+0.134145*Z**2)
    return 0.5*(1+cp.tanh(u))+(0.5*Z)*((1-cp.tanh(u)**2)*dudx)
class soft_max:  
  def forwards(self, Z):
    ex = cp.exp(Z-cp.max(Z,axis=1, keepdims=True))
    return ex/cp.sum(ex,axis=1, keepdims=True)
class sigmoid: 
  def sigmoid_forwards(self, Z):
    a = cp.where(
    Z >= 0,
    1 / (1 + cp.exp(-Z)),
    cp.exp(Z) / (1 + cp.exp(Z))
    )
    
  def sigmoid_backpropergation(Z):
    return Z*(1-Z)