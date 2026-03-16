from abc import ABC, abstractmethod
import random
import math


class ModelConfig:
    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        # Store instance attributes
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        # Return formatted config string
        return f"ModelConfig(model_name={self.model_name}, learning_rate={self.learning_rate}, epochs={self.epochs})"


class BaseModel(ABC):
    model_count = 0  # Class attribute

    def __init__(self, config: ModelConfig):
        # Store config (composition) & increment count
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
        # Create config, call super().__init__
        config = ModelConfig("LinearRegression", learning_rate, epochs)
        super().__init__(config)
        self.weights = None

    def train(self, data):
        # Print training info
        X, y = data
        n_samples = len(X)
        n_features = len(X[0])

        print(f"Training {self.config.model_name}")
        print(f"Learning rate: {self.config.learning_rate}, Epochs: {self.config.epochs}")
        print(f"Dataset size: {n_samples} samples, {n_features} features")

        # Initialize weights
        self.weights = [0.0] * n_features

        # Simple gradient descent
        for epoch in range(self.config.epochs):
            predictions = [sum(x[i] * self.weights[i] for i in range(n_features)) for x in X]
            errors = [predictions[i] - y[i] for i in range(n_samples)]

            # Compute gradient
            gradient = [0.0] * n_features
            for i in range(n_features):
                gradient[i] = sum(errors[j] * X[j][i] for j in range(n_samples)) / n_samples

            # Update weights
            for i in range(n_features):
                self.weights[i] -= self.config.learning_rate * gradient[i]

            if (epoch + 1) % 5 == 0:
                mse = sum(e ** 2 for e in errors) / n_samples
                print(f"Epoch {epoch + 1}/{self.config.epochs}, MSE: {mse:.4f}")

        print("Training completed!\n")

    def evaluate(self, data):
        # Print evaluation metric (MSE)
        X, y = data
        n_features = len(X[0])
        predictions = [sum(x[i] * self.weights[i] for i in range(n_features)) for x in X]
        mse = sum((predictions[i] - y[i]) ** 2 for i in range(len(y))) / len(y)
        print(f"{self.config.model_name} Evaluation - MSE: {mse:.4f}")
        return mse


class NeuralNetworkModel(BaseModel):
    # Similar to above, add layers attribute
    def __init__(self, learning_rate=0.01, epochs=10, layers=None):
        config = ModelConfig("NeuralNetwork", learning_rate, epochs)
        super().__init__(config)
        self.layers = layers if layers else [64, 32, 1]
        self.weights = []

    def sigmoid(self, x):
        # Sigmoid activation
        if x < -500:
            return 0.0
        if x > 500:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))

    def forward(self, X):
        # Forward pass through all layers
        current = X
        for layer_weights in self.weights:
            # Matrix multiplication: current (n_samples, n_in) @ weights (n_in, n_out)
            n_samples = len(current)
            n_in = len(current[0])
            n_out = len(layer_weights[0])

            # Result: (n_samples, n_out)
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
        # Print training info
        X, y = data
        n_samples = len(X)
        n_features = len(X[0])

        print(f"Training {self.config.model_name}")
        print(f"Learning rate: {self.config.learning_rate}, Epochs: {self.config.epochs}")
        print(f"Dataset size: {n_samples} samples, {n_features} features")
        print(f"Network architecture: {n_features} -> {' -> '.join(map(str, self.layers))}")

        # Initialize weights for each layer
        self.weights = []
        layer_sizes = [n_features] + self.layers
        for i in range(len(layer_sizes) - 1):
            layer_weights = [[random.gauss(0, 0.01) for _ in range(layer_sizes[i+1])] for _ in range(layer_sizes[i])]
            self.weights.append(layer_weights)

        # Simple training simulation
        for epoch in range(self.config.epochs):
            # Forward pass
            y_pred = self.forward(X)
            y_pred_flat = [y_pred[i][0] for i in range(n_samples)]

            # Calculate loss (MSE)
            loss = sum((y_pred_flat[i] - y[i]) ** 2 for i in range(n_samples)) / n_samples

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}/{self.config.epochs}, Loss: {loss:.4f}")

        print("Training completed!\n")

    def evaluate(self, data):
        # Print evaluation metric (MSE)
        X, y = data
        y_pred = self.forward(X)
        y_pred_flat = [y_pred[i][0] for i in range(len(y))]
        mse = sum((y_pred_flat[i] - y[i]) ** 2 for i in range(len(y))) / len(y)
        print(f"{self.config.model_name} Evaluation - MSE: {mse:.4f}")
        return mse


class DataLoader:
    # Store dataset, provide get_data()
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def get_data(self):
        return self.X, self.y


class Trainer:
    # Accept model + loader, implement run()
    def __init__(self, model, loader):
        self.model = model
        self.loader = loader

    def run(self):
        print(f"=" * 50)
        print(f"Starting training for {self.model.config.model_name}")
        print(f"=" * 50)

        data = self.loader.get_data()
        self.model.train(data)
        mse = self.model.evaluate(data)

        print(f"=" * 50)
        print(f"Training finished!")
        print(f"=" * 50)
        return mse


if __name__ == "__main__":
    # Create models, loader, run training
    random.seed(42)

    # Generate sample data
    n_samples = 100
    n_features = 5
    X = [[random.gauss(0, 1) for _ in range(n_features)] for _ in range(n_samples)]
    true_weights = [random.gauss(0, 1) for _ in range(n_features)]
    y = [sum(X[i][j] * true_weights[j] for j in range(n_features)) + random.gauss(0, 0.1) for i in range(n_samples)]

    # Create data loader
    loader = DataLoader(X, y)

    # Create and train Linear Regression model
    print("\n" + "=" * 50)
    print("LINEAR REGRESSION MODEL")
    print("=" * 50)
    lr_model = LinearRegressionModel(learning_rate=0.1, epochs=20)
    trainer1 = Trainer(lr_model, loader)
    trainer1.run()

    # Create and train Neural Network model
    print("\n" + "=" * 50)
    print("NEURAL NETWORK MODEL")
    print("=" * 50)
    nn_model = NeuralNetworkModel(learning_rate=0.1, epochs=20, layers=[32, 16, 1])
    trainer2 = Trainer(nn_model, loader)
    trainer2.run()

    # Print model count
    print(f"\nTotal models created: {BaseModel.model_count}")