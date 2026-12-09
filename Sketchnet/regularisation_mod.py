import cupy as cp
from abc import ABC, abstractmethod

class Regulariser(ABC):
    def __init__(self, lam=0.0):
        self.lam = lam

    @abstractmethod
    def penalty(self, W):
        pass


    @abstractmethod
    def grad(self, W):
        pass



class NoReg(Regulariser):
    def penalty(self, W): return 0.0
    def grad(self, W):    return 0.0


class L1(Regulariser):
    def penalty(self, W): return self.lam * cp.sum(cp.abs(W))
    def grad(self, W):    return self.lam * cp.sign(W)


class L2(Regulariser):
    def penalty(self, W): return self.lam * cp.sum(W ** 2)
    def grad(self, W):    return 2 * self.lam * W
    
          
          

