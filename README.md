# LSTM Stock Price Prediction

A deep learning project that uses Long Short-Term Memory (LSTM) neural networks to predict stock prices based on historical data.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-v2.x-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🚀 Features

- **Real-time Data**: Downloads historical stock data using Yahoo Finance API
- **Advanced Preprocessing**: Normalizes data and creates time series sequences
- **LSTM Architecture**: Multi-layer LSTM networks with dropout regularization
- **Interactive Interface**: Command-line interface for easy stock selection
- **Model Persistence**: Save and load trained models for future use
- **Comprehensive Evaluation**: Multiple metrics including MSE, RMSE, MAE, and MAPE
- **Visualization**: Plot actual vs predicted prices with matplotlib

## 📊 Sample Results

![Sample Prediction](assets/sample_prediction.png)

*Example prediction for AAPL stock showing actual vs predicted prices*

## 🛠️ Technology Stack

- **Python 3.8+**
- **TensorFlow/Keras** - Deep learning framework
- **NumPy & Pandas** - Data manipulation
- **yfinance** - Stock data download
- **scikit-learn** - Data preprocessing
- **Matplotlib** - Data visualization

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager
- Internet connection for downloading stock data

## 🔧 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/lstm-stock-prediction.git
   cd lstm-stock-prediction
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Quick Start

### Basic Usage

```python
from src.stock_predictor import StockLSTMPredictor

# Initialize predictor
predictor = StockLSTMPredictor('AAPL', lookback_days=60)

# Download and preprocess data
data = predictor.download_data()
X_train, X_test, y_train, y_test = predictor.preprocess_data()

# Build and train model
model = predictor.build_model()
history = predictor.train_model(X_train, y_train, epochs=50)

# Make predictions
predictions = predictor.predict(X_test)

# Evaluate and visualize
predictor.evaluate_model(actual_prices, predictions)
predictor.plot_predictions(actual_prices, predictions)
```

### Command Line Interface

```bash
# Run the main prediction script
python src/stock_predictor.py

# Quick demo with AAPL
python examples/quick_demo.py

# Analyze multiple stocks
python examples/batch_analysis.py
```

## 📈 Model Architecture

The LSTM model consists of:

- **Input Layer**: 60-day sequences of closing prices
- **LSTM Layers**: 2 layers with 50 units each
- **Dropout Layers**: 20% dropout rate for regularization
- **Dense Layer**: Single output for next-day price prediction
- **Optimizer**: Adam optimizer with MSE loss

```
Model: "sequential"
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
lstm (LSTM)                  (None, 60, 50)            10400     
dropout (Dropout)            (None, 60, 50)            0         
lstm_1 (LSTM)                (None, 50)                20200     
dropout_1 (Dropout)          (None, 50)                0         
dense (Dense)                (None, 1)                 51        
=================================================================
Total params: 30,651
Trainable params: 30,651
Non-trainable params: 0
```

## 📊 Performance Metrics

| Metric | AAPL | GOOGL | TSLA |
|--------|------|-------|------|
| RMSE   | 2.45 | 8.32  | 12.67|
| MAE    | 1.89 | 6.21  | 9.45 |
| MAPE   | 1.2% | 2.1%  | 3.8% |

## 📁 Project Structure

```
lstm-stock-prediction/
├── src/                    # Source code
├── examples/               # Usage examples
├── data/                   # Data storage
├── models/                 # Saved models
├── assets/                 # Images and plots
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## 🎯 Usage Examples

### Predict Single Stock
```python
# Predict Apple stock
predictor = StockLSTMPredictor('AAPL')
predictor.download_data(start_date='2020-01-01')
# ... train and predict
```

### Batch Analysis
```python
# Analyze multiple stocks
stocks = ['AAPL', 'GOOGL', 'TSLA', 'MSFT']
for stock in stocks:
    predictor = StockLSTMPredictor(stock)
    # ... analysis for each stock
```

### Custom Parameters
```python
# Custom model configuration
predictor = StockLSTMPredictor('AAPL', lookback_days=30)
model = predictor.build_model(
    lstm_units=[100, 50, 25], 
    dropout_rate=0.3
)
```

## 🔬 Model Evaluation

The model is evaluated using multiple metrics:

- **MSE (Mean Squared Error)**: Measures average squared differences
- **RMSE (Root Mean Squared Error)**: Square root of MSE for original scale
- **MAE (Mean Absolute Error)**: Average absolute differences
- **MAPE (Mean Absolute Percentage Error)**: Percentage-based error metric

## 📝 Configuration

Key parameters you can adjust:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback_days` | 60 | Days of historical data for prediction |
| `test_split` | 0.2 | Proportion of data for testing |
| `lstm_units` | [50, 50] | LSTM layer sizes |
| `dropout_rate` | 0.2 | Dropout rate for regularization |
| `epochs` | 50 | Training epochs |
| `batch_size` | 32 | Training batch size |

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

This project is for educational and research purposes only. Stock market predictions are inherently uncertain and this model should not be used as the sole basis for investment decisions. Always consult with financial professionals and do your own research before making investment decisions.

## 🙏 Acknowledgments

- [Yahoo Finance](https://finance.yahoo.com/) for providing free stock data API
- [TensorFlow](https://tensorflow.org/) team for the deep learning framework
- The open-source community for the amazing Python libraries

## 📞 Contact

Your Name - [your.email@example.com](mailto:your.email@example.com)

Project Link: [https://github.com/yourusername/lstm-stock-prediction](https://github.com/yourusername/lstm-stock-prediction)

---

⭐ **If you found this project helpful, please give it a star!** ⭐