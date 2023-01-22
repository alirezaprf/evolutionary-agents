import numpy as np


class Layer:
    def __init__(self, w: np.ndarray, b: float) -> None:
        self.weights = w
        self.bias = b


class NeuralNetwork():

    def __init__(self, layer_sizes):
        # layer_sizes example: [4, 10, 2]
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            c = layer_sizes[i]
            n = layer_sizes[i + 1]
            self.layers.append(
                Layer(np.random.random((n, c)) - 0.5 , np.random.randn() - 0.5)
            )

    def activation(self, x):
        # sigmoid
        return 1/(1 + np.exp(-x))

    def forward(self, x):
        # x example: np.array([[0.1], [0.2], [0.3]])
        y = x
        for i , layer in enumerate(self.layers):
            layer: Layer
            y = layer.weights @ y + layer.bias
            # if i < len(self.layers) - 1:
            y = self.activation(y) 

        return y
