import numpy as np
import requests
import json
from datetime import datetime, timedelta

class StockPredictor:
    """
    Stock price prediction using neural network from scratch.
    Uses historical price data to predict future prices.
    """
    
    def __init__(self, layer_sizes, learning_rate=0.001):
        """
        Initialize the stock predictor neural network.
        
        Args:
            layer_sizes: List of neurons per layer (e.g., [10, 20, 10, 1])
            learning_rate: Learning rate for training
        """
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.num_layers = len(layer_sizes)
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        
        for i in range(self.num_layers - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def relu(self, z):
        """ReLU activation"""
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        """ReLU derivative"""
        return (z > 0).astype(float)
    
    def linear(self, z):
        """Linear activation for output layer"""
        return z
    
    def forward_propagation(self, X):
        """Forward pass through network"""
        self.activations = [X]
        self.z_values = []
        
        A = X
        
        # Hidden layers with ReLU
        for i in range(self.num_layers - 2):
            Z = np.dot(A, self.weights[i]) + self.biases[i]
            self.z_values.append(Z)
            A = self.relu(Z)
            self.activations.append(A)
        
        # Output layer (linear for regression)
        Z = np.dot(A, self.weights[-1]) + self.biases[-1]
        self.z_values.append(Z)
        A = self.linear(Z)
        self.activations.append(A)
        
        return A
    
    def backward_propagation(self, X, y):
        """Backpropagation to compute gradients"""
        m = X.shape[0]
        
        dW = [None] * (self.num_layers - 1)
        db = [None] * (self.num_layers - 1)
        
        # Output layer gradient (MSE derivative)
        dZ = (self.activations[-1] - y) / m
        dW[-1] = np.dot(self.activations[-2].T, dZ)
        db[-1] = np.sum(dZ, axis=0, keepdims=True)
        
        # Hidden layers
        for i in range(self.num_layers - 3, -1, -1):
            dA = np.dot(dZ, self.weights[i+1].T)
            dZ = dA * self.relu_derivative(self.z_values[i])
            dW[i] = np.dot(self.activations[i].T, dZ)
            db[i] = np.sum(dZ, axis=0, keepdims=True)
        
        # Update weights with gradient clipping
        for i in range(self.num_layers - 1):
            dW[i] = np.clip(dW[i], -1, 1)
            db[i] = np.clip(db[i], -1, 1)
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * db[i]
    
    def compute_loss(self, y_true, y_pred):
        """Mean Squared Error loss"""
        return np.mean((y_true - y_pred) ** 2)
    
    def train(self, X, y, epochs=1000, verbose=True):
        """Train the network"""
        losses = []
        
        for epoch in range(epochs):
            y_pred = self.forward_propagation(X)
            loss = self.compute_loss(y, y_pred)
            losses.append(loss)
            
            self.backward_propagation(X, y)
            
            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch}/{epochs} - Loss (MSE): {loss:.6f}")
        
        return losses
    
    def predict(self, X):
        """Make predictions"""
        return self.forward_propagation(X)


class StockDataProcessor:
    """
    Handles stock data fetching and preprocessing.
    """
    
    def __init__(self, symbol="AAPL"):
        self.symbol = symbol
        self.data = None
        self.scaler_params = {}
    
    def fetch_stock_data(self, days=365):
        """
        Fetch historical stock data.
        Uses Alpha Vantage free API (requires API key) or generates synthetic data.
        
        For real data, get free API key from: https://www.alphavantage.co/support/#api-key
        """
        print(f"Fetching data for {self.symbol}...")
        
        # For demo purposes, generate synthetic stock data
        # In production, replace this with real API calls
        np.random.seed(42)
        
        dates = []
        prices = []
        
        base_price = 150.0
        trend = 0.001  # Slight upward trend
        
        for i in range(days):
            date = datetime.now() - timedelta(days=days-i)
            dates.append(date.strftime('%Y-%m-%d'))
            
            # Simulate stock movement: trend + random walk + noise
            base_price += np.random.randn() * 2 + trend * base_price
            base_price = max(10, base_price)  # Prevent negative prices
            
            prices.append(base_price)
        
        self.data = {
            'dates': dates,
            'prices': prices
        }
        
        print(f"Fetched {len(prices)} days of data")
        return self.data
    
    def normalize_data(self, data):
        """Normalize data to [0, 1] range"""
        min_val = np.min(data)
        max_val = np.max(data)
        self.scaler_params = {'min': min_val, 'max': max_val}
        return (data - min_val) / (max_val - min_val)
    
    def denormalize_data(self, normalized_data):
        """Convert normalized data back to original scale"""
        min_val = self.scaler_params['min']
        max_val = self.scaler_params['max']
        return normalized_data * (max_val - min_val) + min_val
    
    def create_sequences(self, data, lookback=10):
        """
        Create input-output sequences for training.
        
        Args:
            data: Price data
            lookback: Number of previous days to use for prediction
        
        Returns:
            X: Input sequences (past prices)
            y: Output values (next day price)
        """
        X, y = [], []
        
        for i in range(len(data) - lookback):
            X.append(data[i:i+lookback])
            y.append(data[i+lookback])
        
        return np.array(X), np.array(y).reshape(-1, 1)
    
    def prepare_data(self, lookback=10, train_split=0.8):
        """
        Prepare data for training.
        
        Args:
            lookback: Number of days to look back
            train_split: Fraction of data for training
        
        Returns:
            X_train, y_train, X_test, y_test
        """
        if self.data is None:
            self.fetch_stock_data()
        
        prices = np.array(self.data['prices'])
        
        # Normalize prices
        normalized_prices = self.normalize_data(prices)
        
        # Create sequences
        X, y = self.create_sequences(normalized_prices, lookback)
        
        # Split into train and test
        split_idx = int(len(X) * train_split)
        
        X_train = X[:split_idx]
        y_train = y[:split_idx]
        X_test = X[split_idx:]
        y_test = y[split_idx:]
        
        print(f"\nData prepared:")
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        print(f"Lookback window: {lookback} days")
        
        return X_train, y_train, X_test, y_test


def calculate_metrics(y_true, y_pred):
    """Calculate prediction metrics"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Stock Price Predictor - Neural Network from Scratch")
    print("=" * 60)
    
    # Configuration
    SYMBOL = "AAPL"
    LOOKBACK = 10  # Use 10 days to predict next day
    EPOCHS = 1000
    LEARNING_RATE = 0.001
    
    # Step 1: Prepare data
    print("\n[Step 1] Preparing data...")
    processor = StockDataProcessor(SYMBOL)
    X_train, y_train, X_test, y_test = processor.prepare_data(
        lookback=LOOKBACK, 
        train_split=0.8
    )
    
    # Step 2: Create and train model
    print("\n[Step 2] Creating neural network...")
    layer_sizes = [LOOKBACK, 20, 10, 1]  # Input -> Hidden layers -> Output
    model = StockPredictor(layer_sizes, learning_rate=LEARNING_RATE)
    
    print("\n[Step 3] Training model...")
    losses = model.train(X_train, y_train, epochs=EPOCHS, verbose=True)
    
    # Step 3: Evaluate on test set
    print("\n[Step 4] Evaluating on test set...")
    y_pred_test = model.predict(X_test)
    
    # Denormalize predictions for actual prices
    y_test_actual = processor.denormalize_data(y_test)
    y_pred_actual = processor.denormalize_data(y_pred_test)
    
    metrics = calculate_metrics(y_test_actual, y_pred_actual)
    
    print("\n" + "=" * 60)
    print("Test Set Performance:")
    print("=" * 60)
    print(f"Root Mean Squared Error: ${metrics['RMSE']:.2f}")
    print(f"Mean Absolute Error: ${metrics['MAE']:.2f}")
    print(f"Mean Absolute Percentage Error: {metrics['MAPE']:.2f}%")
    
    # Show some predictions
    print("\n" + "=" * 60)
    print("Sample Predictions (Last 5 days):")
    print("=" * 60)
    print(f"{'Actual Price':<15} {'Predicted Price':<15} {'Difference':<15}")
    print("-" * 60)
    
    for i in range(max(0, len(y_test_actual) - 5), len(y_test_actual)):
        actual = y_test_actual[i][0]
        predicted = y_pred_actual[i][0]
        diff = actual - predicted
        print(f"${actual:<14.2f} ${predicted:<14.2f} ${diff:<14.2f}")
    
    # Predict next day
    print("\n" + "=" * 60)
    print("Future Prediction:")
    print("=" * 60)
    
    # Use last 10 days from all data to predict tomorrow
    last_sequence = processor.normalize_data(
        np.array(processor.data['prices'][-LOOKBACK:])
    ).reshape(1, -1)
    
    next_day_normalized = model.predict(last_sequence)
    next_day_price = processor.denormalize_data(next_day_normalized)[0][0]
    
    current_price = processor.data['prices'][-1]
    price_change = next_day_price - current_price
    percent_change = (price_change / current_price) * 100
    
    print(f"Current Price: ${current_price:.2f}")
    print(f"Predicted Next Day: ${next_day_price:.2f}")
    print(f"Expected Change: ${price_change:.2f} ({percent_change:+.2f}%)")
    
    print("\n" + "=" * 60)
    print("Note: This uses synthetic data for demonstration.")
    print("For real trading, use actual market data from APIs like:")
    print("- Alpha Vantage (https://www.alphavantage.co)")
    print("- Yahoo Finance")
    print("- Financial data providers")
    print("=" * 60)