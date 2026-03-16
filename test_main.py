import unittest
import random
import math
from main import (
    ModelConfig,
    BaseModel,
    LinearRegressionModel,
    NeuralNetworkModel,
    DataLoader,
    Trainer,
)


class TestModelConfig(unittest.TestCase):
    def test_init(self):
        config = ModelConfig("TestModel", 0.001, 100)
        self.assertEqual(config.model_name, "TestModel")
        self.assertEqual(config.learning_rate, 0.001)
        self.assertEqual(config.epochs, 100)

    def test_default_values(self):
        config = ModelConfig("DefaultModel")
        self.assertEqual(config.learning_rate, 0.01)
        self.assertEqual(config.epochs, 10)

    def test_repr(self):
        config = ModelConfig("TestModel", 0.5, 20)
        repr_str = repr(config)
        self.assertIn("TestModel", repr_str)
        self.assertIn("0.5", repr_str)
        self.assertIn("20", repr_str)


class TestBaseModel(unittest.TestCase):
    def setUp(self):
        # Reset model count before each test
        BaseModel.model_count = 0

    def test_model_count_initial(self):
        self.assertEqual(BaseModel.model_count, 0)

    def test_model_count_increments(self):
        config = ModelConfig("Test", 0.01, 10)

        class TestModel(BaseModel):
            def train(self, data):
                pass

            def evaluate(self, data):
                pass

        model1 = TestModel(config)
        self.assertEqual(BaseModel.model_count, 1)

        model2 = TestModel(config)
        self.assertEqual(BaseModel.model_count, 2)

    def test_abstract_methods(self):
        with self.assertRaises(TypeError):
            # Cannot instantiate BaseModel directly
            BaseModel(ModelConfig("Test"))


class TestLinearRegressionModel(unittest.TestCase):
    def setUp(self):
        BaseModel.model_count = 0
        random.seed(42)

        # Create simple test data
        self.n_samples = 20
        self.n_features = 3
        self.X = [[random.gauss(0, 1) for _ in range(self.n_features)] for _ in range(self.n_samples)]
        self.true_weights = [1.5, -2.0, 0.5]
        self.y = [
            sum(self.X[i][j] * self.true_weights[j] for j in range(self.n_features))
            for i in range(self.n_samples)
        ]

    def test_init(self):
        model = LinearRegressionModel(learning_rate=0.1, epochs=50)
        self.assertEqual(model.config.model_name, "LinearRegression")
        self.assertEqual(model.config.learning_rate, 0.1)
        self.assertEqual(model.config.epochs, 50)

    def test_train(self):
        model = LinearRegressionModel(learning_rate=0.1, epochs=10)
        model.train((self.X, self.y))
        self.assertIsNotNone(model.weights)
        self.assertEqual(len(model.weights), self.n_features)

    def test_evaluate(self):
        model = LinearRegressionModel(learning_rate=0.1, epochs=10)
        model.train((self.X, self.y))
        mse = model.evaluate((self.X, self.y))
        self.assertIsInstance(mse, float)
        self.assertGreaterEqual(mse, 0)


class TestNeuralNetworkModel(unittest.TestCase):
    def setUp(self):
        BaseModel.model_count = 0
        random.seed(42)

        # Create simple test data
        self.n_samples = 20
        self.n_features = 3
        self.X = [[random.gauss(0, 1) for _ in range(self.n_features)] for _ in range(self.n_samples)]
        self.true_weights = [1.5, -2.0, 0.5]
        self.y = [
            sum(self.X[i][j] * self.true_weights[j] for j in range(self.n_features))
            for i in range(self.n_samples)
        ]

    def test_init(self):
        model = NeuralNetworkModel(learning_rate=0.1, epochs=50, layers=[10, 5, 1])
        self.assertEqual(model.config.model_name, "NeuralNetwork")
        self.assertEqual(model.config.learning_rate, 0.1)
        self.assertEqual(model.config.epochs, 50)
        self.assertEqual(model.layers, [10, 5, 1])

    def test_default_layers(self):
        model = NeuralNetworkModel()
        self.assertEqual(model.layers, [64, 32, 1])

    def test_train(self):
        model = NeuralNetworkModel(learning_rate=0.1, epochs=10, layers=[8, 4, 1])
        model.train((self.X, self.y))
        self.assertIsNotNone(model.weights)
        self.assertEqual(len(model.weights), 3)  # 3 layers

    def test_evaluate(self):
        model = NeuralNetworkModel(learning_rate=0.1, epochs=10, layers=[8, 4, 1])
        model.train((self.X, self.y))
        mse = model.evaluate((self.X, self.y))
        self.assertIsInstance(mse, float)
        self.assertGreaterEqual(mse, 0)

    def test_sigmoid(self):
        model = NeuralNetworkModel()
        self.assertAlmostEqual(model.sigmoid(0), 0.5)
        self.assertAlmostEqual(model.sigmoid(10), 1.0, places=2)
        self.assertAlmostEqual(model.sigmoid(-10), 0.0, places=2)


class TestDataLoader(unittest.TestCase):
    def test_init(self):
        X = [[1, 2], [3, 4], [5, 6]]
        y = [1, 2, 3]
        loader = DataLoader(X, y)
        self.assertEqual(loader.X, X)
        self.assertEqual(loader.y, y)

    def test_get_data(self):
        X = [[1, 2], [3, 4]]
        y = [1, 2]
        loader = DataLoader(X, y)
        returned_X, returned_y = loader.get_data()
        self.assertEqual(returned_X, X)
        self.assertEqual(returned_y, y)


class TestTrainer(unittest.TestCase):
    def setUp(self):
        BaseModel.model_count = 0
        random.seed(42)

        # Create test data
        self.n_samples = 20
        self.n_features = 3
        self.X = [[random.gauss(0, 1) for _ in range(self.n_features)] for _ in range(self.n_samples)]
        self.true_weights = [1.5, -2.0, 0.5]
        self.y = [
            sum(self.X[i][j] * self.true_weights[j] for j in range(self.n_features))
            for i in range(self.n_samples)
        ]

    def test_init(self):
        model = LinearRegressionModel()
        loader = DataLoader(self.X, self.y)
        trainer = Trainer(model, loader)
        self.assertEqual(trainer.model, model)
        self.assertEqual(trainer.loader, loader)

    def test_run(self):
        model = LinearRegressionModel(learning_rate=0.1, epochs=5)
        loader = DataLoader(self.X, self.y)
        trainer = Trainer(model, loader)
        mse = trainer.run()
        self.assertIsInstance(mse, float)
        self.assertGreaterEqual(mse, 0)


class TestModelInheritance(unittest.TestCase):
    def setUp(self):
        BaseModel.model_count = 0

    def test_linear_regression_inherits_base(self):
        model = LinearRegressionModel()
        self.assertIsInstance(model, BaseModel)

    def test_neural_network_inherits_base(self):
        model = NeuralNetworkModel()
        self.assertIsInstance(model, BaseModel)


if __name__ == "__main__":
    unittest.main()