import cupy as cp
class skip:
    def __init__(self, layers):
          self.model = layers.model
          self.n_layers = len(self.model)

          
    def forward(self, input):
        output = input
        for i in range(self.n_layers):
            layer = self.model[i]["layer_obj"]
            output = layer.forward(output)
        return output+input

    def backward(self, learning_rate:float, upstream_gradient:cp.ndarray):
        gradient = upstream_gradient
        for i in range (self.n_layers-1,-1,-1):
          gradient = self.model[i]["layer_obj"].backward(learning_rate=learning_rate, upstream_gradient=gradient)
        return gradient + upstream_gradient