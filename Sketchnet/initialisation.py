import cupy as cp
import math
def biases_init(shape:tuple, init_type:str, val:int=0):
    rng = cp.random.default_rng()
    if init_type == "Fill":
        return cp.full(shape, val, dtype=cp.float32)
    elif init_type == "uniform":
        return rng.uniform(-val,val, size=shape, dtype=cp.float32)
    elif init_type == "normal":
        return rng.standard_normal(size=shape, dtype=cp.float32)
    else:
        raise Exception ("biases init must be one of Fill, uniform or normal")
def weights_init(shape:tuple, init_type:str, val:int=0):
    rng = cp.random.default_rng()
    n,m=shape[-2:]
    if init_type == "He":
       return rng.standard_normal(size=shape, dtype=cp.float32) * math.sqrt(2.0 / n)
    elif init_type == "Xavier":
       return rng.standard_normal(size=shape, dtype=cp.float32) * math.sqrt(2.0 / (m+n))
    else:
        raise Exception ("weights init must be He or Xavier")
    
   
       


   