import numpy as np

class NeuralNetwork:
    """
    A neural network implementation from scratch using only NumPy.
    Supports multiple hidden layers with customizable activation functions.
    """
    
    def __init__(self, layer_sizes, learning_rate=0.01):
        """
        Initialize the neural network.
        
        Args:
            layer_sizes: List of integers representing neurons in each layer
                        e.g., [2, 4, 3, 1] means 2 inputs, 2 hidden layers (4 and 3 neurons), 1 output
            learning_rate: Learning rate for gradient descent
        """
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.num_layers = len(layer_sizes)
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        
        # He initialization for weights
        for i in range(self.num_layers - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    # Activation functions
    def sigmoid(self, z):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    
    def sigmoid_derivative(self, z):
        """Derivative of sigmoid function"""
        s = self.sigmoid(z)
        return s * (1 - s)
    
    def relu(self, z):
        """ReLU activation function"""
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        """Derivative of ReLU function"""
        return (z > 0).astype(float)
    
    def tanh(self, z):
        """Tanh activation function"""
        return np.tanh(z)
    
    def tanh_derivative(self, z):
        """Derivative of tanh function"""
        return 1 - np.tanh(z) ** 2
    
    def softmax(self, z):
        """Softmax activation function for output layer"""
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def forward_propagation(self, X, activation='relu'):
        """
        Perform forward propagation through the network.
        
        Args:
            X: Input data of shape (batch_size, input_features)
            activation: Activation function to use ('relu', 'sigmoid', 'tanh')
        
        Returns:
            Output of the network
        """
        self.activations = [X]
        self.z_values = []
        
        A = X
        
        # Forward pass through all layers except the last
        for i in range(self.num_layers - 2):
            Z = np.dot(A, self.weights[i]) + self.biases[i]
            self.z_values.append(Z)
            
            if activation == 'relu':
                A = self.relu(Z)
            elif activation == 'sigmoid':
                A = self.sigmoid(Z)
            elif activation == 'tanh':
                A = self.tanh(Z)
            
            self.activations.append(A)
        
        # Output layer (sigmoid for binary, linear for regression)
        Z = np.dot(A, self.weights[-1]) + self.biases[-1]
        self.z_values.append(Z)
        A = self.sigmoid(Z)  # Use sigmoid for binary classification
        self.activations.append(A)
        
        return A
    
    def backward_propagation(self, X, y, activation='relu'):
        """
        Perform backpropagation to compute gradients.
        
        Args:
            X: Input data
            y: True labels
            activation: Activation function used in forward pass
        """
        m = X.shape[0]
        
        # Initialize gradient storage
        dW = [None] * (self.num_layers - 1)
        db = [None] * (self.num_layers - 1)
        
        # Output layer gradient
        dZ = self.activations[-1] - y
        dW[-1] = np.dot(self.activations[-2].T, dZ) / m
        db[-1] = np.sum(dZ, axis=0, keepdims=True) / m
        
        # Backpropagate through hidden layers
        for i in range(self.num_layers - 3, -1, -1):
            dA = np.dot(dZ, self.weights[i+1].T)
            
            if activation == 'relu':
                dZ = dA * self.relu_derivative(self.z_values[i])
            elif activation == 'sigmoid':
                dZ = dA * self.sigmoid_derivative(self.z_values[i])
            elif activation == 'tanh':
                dZ = dA * self.tanh_derivative(self.z_values[i])
            
            dW[i] = np.dot(self.activations[i].T, dZ) / m
            db[i] = np.sum(dZ, axis=0, keepdims=True) / m
        
        # Update weights and biases
        for i in range(self.num_layers - 1):
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * db[i]
    
    def compute_loss(self, y_true, y_pred):
        """
        Compute binary cross-entropy loss.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Loss value
        """
        m = y_true.shape[0]
        # Clip predictions to avoid log(0)
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        loss = -np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) / m
        return loss
    
    def train(self, X, y, epochs=1000, activation='relu', verbose=True):
        """
        Train the neural network.
        
        Args:
            X: Training data
            y: Training labels
            epochs: Number of training iterations
            activation: Activation function to use
            verbose: Whether to print training progress
        """
        losses = []
        
        for epoch in range(epochs):
            # Forward propagation
            y_pred = self.forward_propagation(X, activation)
            
            # Compute loss
            loss = self.compute_loss(y, y_pred)
            losses.append(loss)
            
            # Backward propagation
            self.backward_propagation(X, y, activation)
            
            # Print progress
            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch}/{epochs} - Loss: {loss:.6f}")
        
        return losses
    
    def predict(self, X, activation='relu', threshold=0.5):
        """
        Make predictions on new data.
        
        Args:
            X: Input data
            activation: Activation function to use
            threshold: Decision threshold for binary classification
        
        Returns:
            Binary predictions
        """
        y_pred = self.forward_propagation(X, activation)
        return (y_pred >= threshold).astype(int)
    
    def predict_proba(self, X, activation='relu'):
        """
        Get probability predictions.
        
        Args:
            X: Input data
            activation: Activation function to use
        
        Returns:
            Probability predictions
        """
        return self.forward_propagation(X, activation)


# Example usage: XOR problem
if __name__ == "__main__":
    print("="*50)
    print("Neural Network from Scratch - XOR Problem")
    print("="*50)
    
    # XOR dataset
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    
    y = np.array([[0],
                  [1],
                  [1],
                  [0]])
    
    # Create neural network: 2 inputs -> 4 hidden -> 1 output
    nn = NeuralNetwork(layer_sizes=[2, 4, 1], learning_rate=0.5)
    
    # Train the network
    print("\nTraining...")
    losses = nn.train(X, y, epochs=5000, activation='relu', verbose=True)
    
    # Test predictions
    print("\n" + "="*50)
    print("Testing on training data:")
    print("="*50)
    predictions = nn.predict(X, activation='relu')
    probabilities = nn.predict_proba(X, activation='relu')
    
    for i in range(len(X)):
        print(f"Input: {X[i]} -> Predicted: {predictions[i][0]}, "
              f"Probability: {probabilities[i][0]:.4f}, True: {y[i][0]}")
    
    # Calculate accuracy
    accuracy = np.mean(predictions == y)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")