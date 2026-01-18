import numpy as np


class Neuron:
    def __init__(self):
        self.a = 1.0
        self.b = 1.0

    def forward(self, x):
        return self.a * x + self.b

    def train(self, x, y, learning_rate=1e-5, epochs=3e6):
        n = len(x)
        for epoch in range(int(epochs) + 1):
            y_pred = self.forward(x)
            error = y_pred - y

            # Correct gradient formulas (batch)
            da = np.dot(error, x) / n
            db = np.sum(error) / n

            # Gradient descent update
            self.a -= learning_rate * da
            self.b -= learning_rate * db

            if epoch % 10000 == 0:
                loss = np.mean(error**2) / 2
                print(f"Epoch {epoch}: a={self.a:.4f}, b={self.b:.4f}, loss={loss:.6f}")


def main():
    x = np.arange(1, 100, 0.5)
    y = 2 * x + 3

    neuron = Neuron()
    print("Before training:")
    print(f"a={neuron.a}, b={neuron.b}")

    neuron.train(x, y)

    print("\nAfter training:")
    print(f"a={neuron.a:.4f}, b={neuron.b:.4f}")


if __name__ == "__main__":
    main()
