
import numpy as np
import cupy as cp
def ndim_batcher(x_data:np.ndarray, y_data, batch_size:int=1, axis:int=0, shuffle:bool=False):
    n_samples = x_data.shape[axis]
    #print(f'{batch_size=}')
    indices= np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)
        
    for i in range(0, n_samples, batch_size):
        
        batch_idx = indices[i : i + batch_size]
        idx = [slice(None)] * x_data.ndim
        idx[axis] = batch_idx 
        x_batch = x_data[tuple(idx)]
        y_batch = y_data[tuple(idx)]
        #print (f'num samples{x_batch.shape}')
        yield cp.asarray(x_batch, cp.float32), cp.asarray(y_batch, cp.float32)

