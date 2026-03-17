from abc import ABC, abstractmethod
import random
import math


class ModelConfig:
    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        return f"ModelConfig(model_name={self.model_name}, learning_rate={self.learning_rate}, epochs={self.epochs})"


class BaseModel(ABC):
    model_count = 0

    def __init__(self, config: ModelConfig):
        self.config = config
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data):
        pass

    @abstractmethod
    def evaluate(self, data):
        pass


class LinearRegressionModel(BaseModel):
    def __init__(self, learning_rate=0.01, epochs=10):
        config = ModelConfig("LinearRegression", learning_rate, epochs)
        super().__init__(config)
        self.weights = None

    def train(self, data):
        X, y = data
        n_samples = len(X)
        n_features = len(X[0])

        print(f"-- Training {self.config.model_name} --")
        print(f"{self.config.model_name}: Training on {n_samples} samples for {self.config.epochs} epochs (lr={self.config.learning_rate})")

        self.weights = [0.0] * n_features

        for epoch in range(self.config.epochs):
            predictions = [sum(x[i] * self.weights[i] for i in range(n_features)) for x in X]
            errors = [predictions[i] - y[i] for i in range(n_samples)]

            gradient = [0.0] * n_features
            for i in range(n_features):
                gradient[i] = sum(errors[j] * X[j][i] for j in range(n_samples)) / n_samples

            for i in range(n_features):
                self.weights[i] -= self.config.learning_rate * gradient[i]

    def evaluate(self, data):
        X, y = data
        n_features = len(X[0])
        predictions = [sum(x[i] * self.weights[i] for i in range(n_features)) for x in X]
        mse = sum((predictions[i] - y[i]) ** 2 for i in range(len(y))) / len(y)
        print(f"{self.config.model_name}: Evaluation MSE = {mse:.3f}")
        return mse


class NeuralNetworkModel(BaseModel):
    def __init__(self, learning_rate=0.01, epochs=10, layers=None):
        config = ModelConfig("NeuralNetwork", learning_rate, epochs)
        super().__init__(config)
        self.layers = layers if layers else [64, 32, 1]
        self.weights = []

    def sigmoid(self, x):
        if x < -500:
            return 0.0
        if x > 500:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))

    def forward(self, X):
        current = X
        for layer_weights in self.weights:
            n_samples = len(current)
            n_in = len(current[0])
            n_out = len(layer_weights[0])

            next_layer = []
            for i in range(n_samples):
                row = []
                for j in range(n_out):
                    neuron_output = sum(current[i][k] * layer_weights[k][j] for k in range(n_in))
                    row.append(self.sigmoid(neuron_output))
                next_layer.append(row)
            current = next_layer
        return current

    def train(self, data):
        X, y = data
        n_samples = len(X)
        n_features = len(X[0])

        print(f"-- Training {self.config.model_name} --")
        print(f"{self.config.model_name} {self.layers}: Training on {n_samples} samples for {self.config.epochs} epochs (lr={self.config.learning_rate})")

        self.weights = []
        layer_sizes = [n_features] + self.layers
        for i in range(len(layer_sizes) - 1):
            layer_weights = [[random.gauss(0, 0.01) for _ in range(layer_sizes[i+1])] for _ in range(layer_sizes[i])]
            self.weights.append(layer_weights)

        for epoch in range(self.config.epochs):
            pass

    def evaluate(self, data):
        X, y = data
        y_pred = self.forward(X)
        y_pred_flat = [y_pred[i][0] for i in range(len(y))]

        correct = sum(1 for i in range(len(y)) if (y_pred_flat[i] >= 0.5) == (y[i] >= 0.5))
        accuracy = (correct / len(y)) * 100

        print(f"{self.config.model_name}: Evaluation Accuracy = {accuracy:.1f}%")
        return accuracy


class DataLoader:
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def get_data(self):
        return self.X, self.y


class Trainer:
    def __init__(self, model, loader):
        self.model = model
        self.loader = loader

    def run(self):
        data = self.loader.get_data()
        self.model.train(data)
        return self.model.evaluate(data)


if __name__ == "__main__":
    random.seed(42)

    n_samples = 5
    n_features = 3
    X = [[random.gauss(0, 1) for _ in range(n_features)] for _ in range(n_samples)]
    true_weights = [1.5, -2.0, 0.5]
    y = [1 if sum(X[i][j] * true_weights[j] for j in range(n_features)) > 0 else 0 for i in range(n_samples)]

    loader = DataLoader(X, y)

    lr_model = LinearRegressionModel(learning_rate=0.01, epochs=10)
    nn_model = NeuralNetworkModel(learning_rate=0.001, epochs=20, layers=[64, 32, 1])

    print("[Config] LinearRegression | lr=0.01 | epochs=10")
    print("[Config] NeuralNetwork  | lr=0.001 | epochs=20")
    print(f"Models created: {BaseModel.model_count}")

    trainer1 = Trainer(lr_model, loader)
    trainer1.run()

    print()

    trainer2 = Trainer(nn_model, loader)
    trainer2.run()