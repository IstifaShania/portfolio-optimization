# Portfolio Optimization

Project portofolio optimization menggunakan Deep Supervised Learning (DSL) dengan struktur yang terorganisir dan bersih.

## Struktur Project

```
portofolio-optimization/
├── src/                ← Source code terorganisir
│   ├── dsl_model.py    ← Model implementation
│   ├── optimizer.py    ← Portfolio optimization
│   ├── utils.py        ← Utilities
│   └── __init__.py     ← Package marker
├── tests/              ← Unit tests
│   ├── test_optimizer.py
│   └── __init__.py
├── data/               ← Data storage
│   └── stock_prices.csv
├── run_testing.py      ← Testing script
├── requirements.txt    ← Dependencies
├── setup.py           ← Package setup
├── pyproject.toml     ← Modern Python packaging
├── MANIFEST.in        ← Package manifest
├── Makefile           ← Build automation
├── CONTRIBUTING.md    ← Contribution guidelines
└── README.md          ← Documentation
```

## Deskripsi Komponen

### `src/` - Source Code
- **`dsl_model.py`**: Implementasi model Deep Supervised Learning untuk prediksi portofolio
- **`optimizer.py`**: Algoritma optimisasi portofolio (Max Sharpe, Min Variance, dll.)
- **`utils.py`**: Fungsi-fungsi utilitas untuk preprocessing data dan visualisasi
- **`__init__.py`**: Package marker untuk modul Python

### `tests/` - Unit Tests
- **`test_optimizer.py`**: Unit tests untuk optimizer
- **`__init__.py`**: Package marker untuk tests

### `data/` - Data Storage
- **`stock_prices.csv`**: Data harga saham untuk analisis

### `run_testing.py` - Testing Script
Script untuk menjalankan testing dan validasi model.

## Instalasi

1. **Clone repository**
   ```bash
   git clone <repository-url>
   cd portofolio-optimization
   ```

2. **Buat virtual environment**
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   
   # Linux/Mac
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install package dalam development mode**
   ```bash
   pip install -e .
   ```

## Penggunaan

### Menjalankan Tests
```bash
python run_testing.py
```


### Contoh Penggunaan dalam Code
```python
from src.dsl_model import create_dsl_model
from src.optimizer import PortfolioOptimizer
from src.utils import download_stock_data, calculate_returns

# Download data
symbols = ['AAPL', 'GOOGL', 'MSFT', 'AMZN']
data = download_stock_data(symbols, start_date='2020-01-01')

# Calculate returns
returns = calculate_returns(data['Close'])

# Create model
model = create_dsl_model(input_dim=returns.shape[1])

# Optimize portfolio
optimizer = PortfolioOptimizer(method='max_sharpe')
result = optimizer.optimize(returns)
```

## Fitur

- **Deep Supervised Learning Model**: Model neural network dengan LSTM dan attention mechanism
- **Multiple Optimization Methods**: 
  - Maximum Sharpe Ratio
  - Minimum Variance
  - Equal Weight
  - Maximum Sortino Ratio
- **Data Preprocessing**: Normalisasi, feature engineering, dan data cleaning
- **Visualization**: Plot performa portofolio dan correlation matrix
- **Backtesting**: Evaluasi performa strategi investasi

## Dependencies

Lihat `requirements.txt` untuk daftar lengkap dependencies, termasuk:
- PyTorch
- Pandas
- NumPy
- CVXPY
- yfinance
- matplotlib
- seaborn
- pytest
