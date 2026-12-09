import cupy as cp
def mean_squared(y:cp.ndarray, y_pred:cp.ndarray):
  y = cp.asarray(y)
  m = y.shape[0]
  loss_gradient = 2*(y_pred-y)/m
  error = cp.mean((y_pred-y)**2)
  return loss_gradient, error

def binary_cross_entropy(y:cp.ndarray, y_pred:cp.ndarray):
  m,_ = y.shape
  epsilon = 1e-7
  y_pred = cp.clip(y_pred, epsilon, 1.0 - epsilon)
  error = -(y* cp.log(y_pred)+(1-y)*cp.log(1-y_pred))
  return ((y_pred - y) / m), cp.mean(error) #derivative sent back to output layer

def BCE_withlogits(y:cp.ndarray, y_pred:cp.ndarray):
  m,_,_ = y.shape
  probs = cp.where(
  y_pred >= 0,
  1 / (1 + cp.exp(-y_pred)),
  cp.exp(y_pred) / (1 + cp.exp(y_pred))
  )
  error = cp.maximum(y_pred,0)-y_pred*y+cp.log1p(cp.exp(-cp.abs(y_pred)))
  loss_gradient = (probs-y)/m
  return loss_gradient, cp.mean(error)
                                              

def multiclass_cross_entropy (y:cp.ndarray, y_pred:cp.ndarray):
  m = y.shape[0]
  epsilon = cp.float32(1e-7)
  y_pred = cp.clip(y_pred, epsilon, cp.float32(1.0) - epsilon)
  error = -(cp.sum(y*cp.log(y_pred), axis=1))
  loss = (y_pred - y)/m
  print (f'{loss.shape=}{y.shape=}{y_pred.shape=}')
  return (y_pred - y)/m, cp.mean(error) #derivative sent back to output layer 