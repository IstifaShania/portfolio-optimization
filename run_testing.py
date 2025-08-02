"""
Script untuk menjalankan Portfolio Optimization dengan konfigurasi testing/development
- 10-15 saham populer dari berbagai sektor
- 1-2 tahun data historis
- Sektor yang beragam
"""

import sys
import os
from datetime import datetime, timedelta

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from main_clean import PortfolioOptimizationPipeline

def main():
    """
    Main function untuk menjalankan testing/development
    """
    print("🚀 Menjalankan Portfolio Optimization - Testing/Development Mode")
    print("=" * 60)
    
    # Konfigurasi saham populer dari berbagai sektor (15 saham)
    symbols = [
        # Technology
        'AAPL',    # Apple Inc.
        'MSFT',    # Microsoft Corporation
        'GOOGL',   # Alphabet Inc.
        'AMZN',    # Amazon.com Inc.
        'NVDA',    # NVIDIA Corporation
        
        # Financial
        'JPM',     # JPMorgan Chase & Co.
        'BAC',     # Bank of America Corp.
        'WFC',     # Wells Fargo & Company
        
        # Healthcare
        'JNJ',     # Johnson & Johnson
        'PFE',     # Pfizer Inc.
        
        # Consumer
        'KO',      # The Coca-Cola Company
        'PG',      # Procter & Gamble Co.
        
        # Energy
        'XOM',     # Exxon Mobil Corporation
        
        # Industrial
        'CAT',     # Caterpillar Inc.
        
        # Communication
        'META'     # Meta Platforms Inc.
    ]
    
    # Konfigurasi periode data (2 tahun)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=2*365)).strftime('%Y-%m-%d')
    
    print(f"📊 Saham yang akan dianalisis ({len(symbols)} saham):")
    for i, symbol in enumerate(symbols, 1):
        print(f"   {i:2d}. {symbol}")
    
    print(f"\n📅 Periode data: {start_date} hingga {end_date}")
    print(f"⏱️  Total periode: ~2 tahun")
    
    print("\n🏭 Sektor yang tercakup:")
    sectors = {
        'Technology': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA'],
        'Financial': ['JPM', 'BAC', 'WFC'],
        'Healthcare': ['JNJ', 'PFE'],
        'Consumer': ['KO', 'PG'],
        'Energy': ['XOM'],
        'Industrial': ['CAT'],
        'Communication': ['META']
    }
    
    for sector, stocks in sectors.items():
        print(f"   • {sector}: {', '.join(stocks)}")
    
    print("\n" + "=" * 60)
    print("🔄 Memulai pipeline optimisasi...")
    
    try:
        # Buat dan jalankan pipeline
        pipeline = PortfolioOptimizationPipeline(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            lookback_window=21,  # 21 hari sesuai spesifikasi DSL
            train_split=0.8,     # 80% training, 20% testing
            model_type='single', # Model tunggal untuk testing
            optimization_method='max_sharpe'  # Ganti ke max_sharpe
        )
        
        # Jalankan pipeline dengan parameter yang sesuai untuk testing
        results = pipeline.run_pipeline(
            hidden_dim=128,      # Lebih besar untuk kapasitas lebih
            num_layers=3,        # Lebih dalam untuk learning yang lebih baik
            learning_rate=0.002, # Learning rate lebih tinggi
            batch_size=32,       # Batch size optimal
            epochs=80            # Epochs untuk testing yang lebih cepat
        )
        
        print("\n✅ Pipeline berhasil diselesaikan!")
        print("\n📈 Hasil Analisis:")
        print("-" * 30)
        
        # Tampilkan hasil optimisasi
        opt_result = results['optimization_result']
        print(f"Metode Optimisasi: {opt_result['method'].replace('_', ' ').title()}")
        print(f"Expected Return: {opt_result['expected_return']:.4f}")
        print(f"Volatility: {opt_result['volatility']:.4f}")
        if 'sharpe_ratio' in opt_result:
            print(f"Sharpe Ratio: {opt_result['sharpe_ratio']:.4f}")
        else:
            print("Sharpe Ratio: N/A (not calculated for this method)")
        
        # Tampilkan weights
        print(f"\n📊 Portfolio Weights:")
        weights = opt_result['weights']
        for i, (symbol, weight) in enumerate(zip(symbols, weights)):
            print(f"   {symbol}: {weight:.4f} ({weight*100:.2f}%)")
        
        # Tampilkan performance metrics
        perf_metrics = results['performance_metrics']
        print(f"\n📊 Performance Metrics:")
        print(f"   Expected Return: {perf_metrics['expected_return']:.4f}")
        print(f"   Volatility: {perf_metrics['volatility']:.4f}")
        print(f"   Sharpe Ratio: {perf_metrics['sharpe_ratio']:.4f}")
        print(f"   Max Drawdown: {perf_metrics['max_drawdown']:.4f}")
        
        print("\n📈 Portfolio Comparison:")
        print("   - DSL Model: Deep Supervised Learning approach")
        print("   - Optimization: Traditional optimization method")
        print("   - Equally Weighted: Simple equal allocation strategy")
        print("   - Max Sharpe: Maximum Sharpe ratio optimization")
        print("   - Check the generated PNG files for detailed comparison charts")
        
        print("\n🎉 Testing/Development selesai! Visualisasi telah disimpan.")
        
    except Exception as e:
        print(f"\n❌ Error terjadi: {str(e)}")
        print("Silakan periksa log error di atas untuk detail lebih lanjut.")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ Testing/Development berhasil diselesaikan!")
    else:
        print("\n❌ Testing/Development gagal. Silakan periksa error di atas.") 