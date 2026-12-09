import cupy as cp

class z_score_Scalar:
    def __init__(self, data_to_fit:cp.ndarray)->None:
        train_array = cp.array(train_array)
        self.mean = cp.mean(train_array, axis=0, keepdims=True)
        self.std = cp.std(train_array, axis=0, keepdims=True, ddof=0)
        self.std = cp.where(self.std == 0, 1.0, self.std)

    def Apply(self, data):
        return (cp.array(data, dtype=cp.float32) - self.mean) / self.std
    def de_apply(self, data):
        return cp.array(data, dtype=cp.float32*self.std)+self.mean

class min_max_Scalar:
    def __init__(self, data_to_fit:cp.ndarray)->None:
        self.min = data_to_fit.min()
        self.max = data_to_fit.max()


    def Apply(self, data):
        return (cp.array(data, dtype=cp.float32) - self.min) / (self.max-self.min)
    def de_apply(self, data):
        return (cp.array(data, dtype=cp.float32*self.max-self.min))+self.min