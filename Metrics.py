import cupy as cp
class MSE:
    def __init__ (self):
        self.MSE_log = []
    def __call__ (self,prediction, y_validation)->cp.ndarray:
        error = cp.mean((prediction-y_validation)**2)
        self.MSE_log.append(error)
        return error


class RMSE:
    def __init__ (self):
       self.RMSE_log = []
    def __call__ (self,prediction, y_validation)->cp.ndarray:
        m,_ = prediction.shape
        error = cp.mean(cp.sum((prediction-y_validation)**2))
        self.RMSE_log.append(error)
        return error

class R2Score:
    def __call__ (self,prediction, y_validation)->cp.ndarray:   
        predY = cp.array(prediction).ravel()
        expY = cp.array(y_validation).ravel()
        sum_of_squares = cp.sum((expY - cp.mean(expY))**2)
        sum_of_squared_residuals = cp.sum((expY - predY)**2)
        R2 = 1 - (sum_of_squared_residuals / sum_of_squares)
        return R2

