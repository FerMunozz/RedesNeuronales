import numpy as np

class Node:
    def __call__(self, x):
        return self.forward(x)

    def __str__(self):
        return str(self.out)

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

class PreActivation(Node):
    def __init__(self, input_dim):
        # Inicializamos pesos y bias
        self.W = np.random.randn(input_dim) * 0.01
        self.b = 0.0

    def forward(self, x):
        self.x = x
        self.out = np.dot(x, self.W) + self.b
        return self.out

    def backward(self, grad, lr=0.1):
        # Gradientes respecto a los parámetros
        dW = np.dot(self.x.T, grad)
        db = np.sum(grad)
        dx = grad * self.W  # retropropagación hacia x

        # Actualización de parámetros
        self.W -= lr * dW
        self.b -= lr * db

        return dx
    
    # Nodo de activación Sigmoide
    class Sigmoid(Node):
        def forward(self, x):
            self.out = 1 / (1 + np.exp(-x))
            return self.out

        def backward(self, grad):
            # gradiente de la sigmoide: s * (1 - s)
            return grad * (self.out * (1 - self.out))
    
    class BinaryCrossEntropy(Node):
        def forward(self, y_true, y_pred):
        # Evitar log(0)
            eps = 1e-15
            y_pred = np.clip(y_pred, eps, 1 - eps)
            self.y_true = y_true
            self.y_pred = y_pred
            self.out = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
            return self.out

        def backward(self):
        # Derivada de BCE respecto a la salida sigmoide
            eps = 1e-15
            return (-(self.y_true / (self.y_pred + eps)) +
                 (1 - self.y_true) / (1 - self.y_pred + eps)) / len(self.y_true)



def main():

    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

# Generamos dataset
    x, y = make_classification(n_samples=1000, n_features=2, n_redundant=0, n_informative=2, random_state=10)
    x_train, x_eval, y_train, y_eval = train_test_split(x, y, test_size=0.3)

# Inicializamos nodos
    preact = PreActivation(input_dim=2)
    sigmoid = Sigmoid()
    loss_fn = BinaryCrossEntropy()

# Entrenamiento
    epochs = 100
    lr = 0.1
    for epoch in range(epochs):
    # Forward
        z = preact.forward(x_train)
        y_pred = sigmoid.forward(z)
        loss = loss_fn.forward(y_train, y_pred)

    # Backward
        grad_loss = loss_fn.backward()
        grad_sigmoid = sigmoid.backward(grad_loss)
        preact.backward(grad_sigmoid, lr=lr)

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

if __name__ == "__main__":
    main()