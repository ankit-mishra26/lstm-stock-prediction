import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
import os
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

class StockLSTMPredictor:
    """
    A class to build and train LSTM models for stock price prediction.
    """
    
    def __init__(self, ticker, lookback_days=60):
        """
        Initialize the predictor with stock ticker and lookback period.
        
        Args:
            ticker (str): Stock ticker symbol (e.g., 'AAPL', 'GOOGL')
            lookback_days (int): Number of previous days to use for prediction
        """
        self.ticker = ticker.upper()
        self.lookback_days = lookback_days
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.data = None
        self.scaled_data = None
        
    def download_data(self, start_date=None, end_date=None):
        """
        Download historical stock data using yfinance.
        
        Args:
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
        """
        try:
            if start_date is None:
                # Default to 5 years of data
                start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
            if end_date is None:
                end_date = datetime.now().strftime('%Y-%m-%d')
            
            print(f"Downloading {self.ticker} data from {start_date} to {end_date}...")
            
            # Download data
            stock = yf.Ticker(self.ticker)
            self.data = stock.history(start=start_date, end=end_date)
            
            if self.data.empty:
                raise ValueError(f"No data found for ticker {self.ticker}")
            
            print(f"Downloaded {len(self.data)} days of data")
            print(f"Date range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
            
            return self.data
            
        except Exception as e:
            print(f"Error downloading data: {e}")
            return None
    
    def preprocess_data(self, test_split=0.2):
        """
        Preprocess the data for LSTM training.
        
        Args:
            test_split (float): Proportion of data to use for testing (0.2 = 20%)
        """
        if self.data is None:
            raise ValueError("No data available. Please download data first.")
        
        print("Preprocessing data...")
        
        # Focus on Close prices
        close_prices = self.data['Close'].values.reshape(-1, 1)
        
        # Normalize the data
        self.scaled_data = self.scaler.fit_transform(close_prices)
        
        # Calculate split index
        split_index = int(len(self.scaled_data) * (1 - test_split))
        
        # Create training and testing datasets
        train_data = self.scaled_data[:split_index]
        test_data = self.scaled_data[split_index:]
        
        print(f"Training data: {len(train_data)} samples")
        print(f"Testing data: {len(test_data)} samples")
        
        # Create sequences for training
        X_train, y_train = self._create_sequences(train_data)
        X_test, y_test = self._create_sequences(test_data)
        
        print(f"Training sequences: {X_train.shape}")
        print(f"Testing sequences: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def _create_sequences(self, data):
        """
        Create sequences of data for LSTM training.
        
        Args:
            data (numpy.array): Scaled price data
            
        Returns:
            X, y: Input sequences and target values
        """
        X, y = [], []
        
        for i in range(self.lookback_days, len(data)):
            X.append(data[i-self.lookback_days:i, 0])
            y.append(data[i, 0])
        
        return np.array(X), np.array(y)
    
    def build_model(self, lstm_units=[50, 50], dropout_rate=0.2):
        """
        Build the LSTM model architecture.
        
        Args:
            lstm_units (list): List of units for each LSTM layer
            dropout_rate (float): Dropout rate for regularization
        """
        print("Building LSTM model...")
        
        self.model = Sequential()
        
        # First LSTM layer
        self.model.add(LSTM(units=lstm_units[0], 
                           return_sequences=True, 
                           input_shape=(self.lookback_days, 1)))
        self.model.add(Dropout(dropout_rate))
        
        # Additional LSTM layers
        for i in range(1, len(lstm_units)):
            return_seq = i < len(lstm_units) - 1  # Return sequences except for last layer
            self.model.add(LSTM(units=lstm_units[i], return_sequences=return_seq))
            self.model.add(Dropout(dropout_rate))
        
        # Dense output layer
        self.model.add(Dense(units=1))
        
        # Compile the model
        self.model.compile(optimizer='adam', loss='mean_squared_error')
        
        print("Model architecture:")
        self.model.summary()
        
        return self.model
    
    def train_model(self, X_train, y_train, X_val=None, y_val=None, 
                    epochs=50, batch_size=32, patience=10):
        """
        Train the LSTM model.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data (optional)
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            patience (int): Early stopping patience
        """
        if self.model is None:
            raise ValueError("Model not built. Please build the model first.")
        
        print(f"Training model for up to {epochs} epochs...")
        
        # Reshape data for LSTM
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        if X_val is not None:
            X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
        
        # Setup callbacks
        callbacks = []
        if X_val is not None and y_val is not None:
            early_stopping = EarlyStopping(monitor='val_loss', patience=patience, 
                                         restore_best_weights=True)
            callbacks.append(early_stopping)
        
        # Train the model
        if X_val is not None and y_val is not None:
            history = self.model.fit(X_train, y_train, 
                                   validation_data=(X_val, y_val),
                                   epochs=epochs, 
                                   batch_size=batch_size,
                                   callbacks=callbacks,
                                   verbose=1)
        else:
            history = self.model.fit(X_train, y_train, 
                                   epochs=epochs, 
                                   batch_size=batch_size,
                                   verbose=1)
        
        print("Training completed!")
        return history
    
    def predict(self, X_test):
        """
        Make predictions using the trained model.
        
        Args:
            X_test: Test data
            
        Returns:
            predictions: Predicted prices (inverse transformed)
        """
        if self.model is None:
            raise ValueError("Model not trained. Please train the model first.")
        
        # Reshape data for prediction
        X_test_reshaped = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
        
        # Make predictions
        scaled_predictions = self.model.predict(X_test_reshaped, verbose=0)
        
        # Inverse transform to get actual prices
        predictions = self.scaler.inverse_transform(scaled_predictions)
        
        return predictions.flatten()
    
    def evaluate_model(self, y_true, y_pred):
        """
        Evaluate model performance.
        
        Args:
            y_true: Actual prices
            y_pred: Predicted prices
        """
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        # Calculate percentage error
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        print("\nModel Evaluation Metrics:")
        print(f"Mean Squared Error (MSE): {mse:.4f}")
        print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
        print(f"Mean Absolute Error (MAE): {mae:.4f}")
        print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
        
        return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape}
    
    def plot_predictions(self, y_true, y_pred, title=None):
        """
        Plot actual vs predicted prices.
        
        Args:
            y_true: Actual prices
            y_pred: Predicted prices
            title: Plot title
        """
        plt.figure(figsize=(12, 6))
        plt.plot(y_true, label='Actual Prices', color='blue', alpha=0.7)
        plt.plot(y_pred, label='Predicted Prices', color='red', alpha=0.7)
        plt.title(title or f'{self.ticker} Stock Price Prediction')
        plt.xlabel('Days')
        plt.ylabel('Stock Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath='stock_lstm_model.h5'):
        """
        Save the trained model.
        
        Args:
            filepath (str): Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Please train the model first.")
        
        self.model.save(filepath)
        print(f"Model saved as {filepath}")
    
    def load_model(self, filepath='stock_lstm_model.h5'):
        """
        Load a saved model.
        
        Args:
            filepath (str): Path to the saved model
        """
        if os.path.exists(filepath):
            self.model = tf.keras.models.load_model(filepath)
            print(f"Model loaded from {filepath}")
        else:
            print(f"Model file {filepath} not found.")

def get_user_input():
    """
    Get user input for stock ticker and date range.
    """
    print("=== LSTM Stock Price Prediction ===\n")
    
    # Get stock ticker
    ticker = input("Enter stock ticker symbol (e.g., AAPL, GOOGL, TSLA): ").strip().upper()
    if not ticker:
        ticker = "AAPL"  # Default
        print(f"Using default ticker: {ticker}")
    
    # Get date range
    print("\nEnter prediction date range (press Enter for defaults):")
    start_date = input("Start date (YYYY-MM-DD) [5 years ago]: ").strip()
    end_date = input("End date (YYYY-MM-DD) [today]: ").strip()
    
    if not start_date:
        start_date = None
    if not end_date:
        end_date = None
    
    return ticker, start_date, end_date

def run_quick_test():
    """
    Quick test function without user input
    """
    print("Running quick test with AAPL...")
    
    # Initialize predictor
    predictor = StockLSTMPredictor("AAPL", lookback_days=60)
    
    # Download data
    data = predictor.download_data(start_date="2022-01-01")
    if data is None:
        return
    
    # Preprocess data
    X_train, X_test, y_train, y_test = predictor.preprocess_data(test_split=0.2)
    
    # Build model
    model = predictor.build_model(lstm_units=[25, 25], dropout_rate=0.2)
    
    # Train model (fewer epochs for testing)
    history = predictor.train_model(X_train, y_train, epochs=10, batch_size=16)
    
    # Make predictions
    predictions = predictor.predict(X_test)
    
    # Get actual prices
    actual_test_data = predictor.scaled_data[len(predictor.scaled_data) - len(X_test):]
    actual_prices = predictor.scaler.inverse_transform(actual_test_data.reshape(-1, 1)).flatten()
    
    # Evaluate
    metrics = predictor.evaluate_model(actual_prices, predictions)
    
    # Plot results
    predictor.plot_predictions(actual_prices, predictions, 'AAPL Quick Test')
    
    # Save model
    predictor.save_model('AAPL_test_model.h5')
    
    print("\nQuick test completed!")

def main():
    """
    Main function to run the stock prediction pipeline.
    """
    try:
        print("Choose mode:")
        print("1. Quick test (AAPL, 10 epochs)")
        print("2. Full prediction (custom input)")
        
        choice = input("Enter choice (1 or 2): ").strip()
        
        if choice == "1":
            run_quick_test()
            return
        
        # Get user input
        ticker, start_date, end_date = get_user_input()
        
        # Initialize predictor
        predictor = StockLSTMPredictor(ticker, lookback_days=60)
        
        # Download data
        data = predictor.download_data(start_date, end_date)
        if data is None:
            return
        
        # Preprocess data
        X_train, X_test, y_train, y_test = predictor.preprocess_data(test_split=0.2)
        
        # Build model
        model = predictor.build_model(lstm_units=[50, 50], dropout_rate=0.2)
        
        # Train model
        print(f"\nStarting training...")
        history = predictor.train_model(X_train, y_train, 
                                      epochs=50, batch_size=32)
        
        # Make predictions
        print("\nMaking predictions...")
        predictions = predictor.predict(X_test)
        
        # Get actual test prices (inverse transform)
        actual_test_data = predictor.scaled_data[len(predictor.scaled_data) - len(X_test):]
        actual_prices = predictor.scaler.inverse_transform(
            actual_test_data.reshape(-1, 1)
        ).flatten()
        
        # Evaluate model
        metrics = predictor.evaluate_model(actual_prices, predictions)
        
        # Plot results
        predictor.plot_predictions(actual_prices, predictions, 
                                 f'{ticker} Stock Price Prediction - Test Set')
        
        # Save model
        predictor.save_model('stock_lstm_model.h5')
        
        print(f"\nPrediction completed successfully!")
        print(f"Model saved as 'stock_lstm_model.h5'")
        
        # Show recent predictions
        print(f"\nLast 5 predictions vs actual:")
        for i in range(max(0, len(predictions)-5), len(predictions)):
            print(f"Day {i+1}: Actual=${actual_prices[i]:.2f}, "
                  f"Predicted=${predictions[i]:.2f}, "
                  f"Diff=${abs(actual_prices[i]-predictions[i]):.2f}")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        print("Please check your input and try again.")

if __name__ == "__main__":
    main()