"""
Black-Scholes Volatility Trading Strategy - Backtrader Implementation
Tests volatility mean reversion strategy using Black-Scholes model
Author: Agentic Trading Project
Date: 2025-10-30
"""

import backtrader as bt
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import norm
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Black-Scholes Functions
def black_scholes_call(S, K, T, r, sigma):
    """Calculate Black-Scholes call option price"""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0)
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

def calculate_historical_volatility(prices, window=20):
    """Calculate historical volatility (annualized)"""
    returns = np.log(prices / prices.shift(1))
    volatility = returns.rolling(window=window).std() * np.sqrt(252)
    return volatility

# Custom Indicators
class HistoricalVolatility(bt.Indicator):
    """Historical Volatility Indicator"""
    lines = ('hv',)
    params = (('period', 20),)
    
    def __init__(self):
        self.addminperiod(self.params.period + 1)
    
    def next(self):
        # Get price data for the period
        prices = np.array([self.data.close[-i] for i in range(self.params.period - 1, -1, -1)])
        
        # Calculate log returns
        returns = np.diff(np.log(prices))
        
        # Annualized volatility
        if len(returns) > 0:
            self.lines.hv[0] = np.std(returns) * np.sqrt(252)
        else:
            self.lines.hv[0] = 0

class VolatilityZScore(bt.Indicator):
    """Volatility Z-Score for mean reversion signals"""
    lines = ('zscore',)
    params = (('period', 60),)
    
    def __init__(self):
        self.hv = HistoricalVolatility(self.data, period=20)
        self.addminperiod(self.params.period + 21)  # period + HV period + 1
    
    def next(self):
        # Get historical volatility values
        hv_values = [self.hv[-i] for i in range(self.params.period - 1, -1, -1)]
        
        if len(hv_values) > 0:
            mean_vol = np.mean(hv_values)
            std_vol = np.std(hv_values)
            
            if std_vol > 0:
                self.lines.zscore[0] = (self.hv[0] - mean_vol) / std_vol
            else:
                self.lines.zscore[0] = 0
        else:
            self.lines.zscore[0] = 0

# Black-Scholes Volatility Strategy
class BlackScholesVolatilityStrategy(bt.Strategy):
    """
    Black-Scholes based volatility trading strategy
    
    Logic:
    - BUY when volatility is unusually low (expecting volatility expansion)
    - SELL when volatility is unusually high (expecting volatility contraction)
    - Uses volatility z-score for mean reversion signals
    """
    
    params = (
        ('hv_period', 20),           # Historical volatility period
        ('zscore_period', 60),       # Z-score lookback period
        ('entry_threshold', 1.5),    # Z-score threshold for entry
        ('exit_threshold', 0.5),     # Z-score threshold for exit
        ('risk_free_rate', 0.06),    # Risk-free rate (6% for India)
        ('printlog', True),
    )
    
    def __init__(self):
        # Indicators
        self.hv = HistoricalVolatility(self.data, period=self.params.hv_period)
        self.zscore = VolatilityZScore(self.data, period=self.params.zscore_period)
        
        # Track trades
        self.order = None
        self.trade_analysis = []
        self.entry_price = None
        self.entry_vol = None
        self.entry_date = None
        
    def log(self, txt, dt=None):
        """Logging function"""
        if self.params.printlog:
            dt = dt or self.datas[0].datetime.date(0)
            print(f'{dt.isoformat()} {txt}')
    
    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        
        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(f'BUY EXECUTED, Price: ₹{order.executed.price:.2f}, '
                        f'Cost: ₹{order.executed.value:.2f}, Comm: ₹{order.executed.comm:.2f}')
                self.entry_price = order.executed.price
                self.entry_vol = self.hv[0]
                self.entry_date = self.datas[0].datetime.date(0)
            else:
                self.log(f'SELL EXECUTED, Price: ₹{order.executed.price:.2f}, '
                        f'Cost: ₹{order.executed.value:.2f}, Comm: ₹{order.executed.comm:.2f}')
                
                # Record trade analysis
                if self.entry_price:
                    pnl = order.executed.price - self.entry_price
                    pnl_pct = (pnl / self.entry_price) * 100
                    exit_vol = self.hv[0]
                    vol_change = exit_vol - self.entry_vol
                    
                    self.trade_analysis.append({
                        'entry_date': self.entry_date,
                        'exit_date': self.datas[0].datetime.date(0),
                        'entry_price': self.entry_price,
                        'exit_price': order.executed.price,
                        'pnl': pnl,
                        'pnl_pct': pnl_pct,
                        'entry_vol': self.entry_vol,
                        'exit_vol': exit_vol,
                        'vol_change': vol_change,
                        'entry_zscore': self.zscore[-1] if len(self.zscore) > 0 else 0
                    })
        
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log('Order Canceled/Margin/Rejected')
        
        self.order = None
    
    def notify_trade(self, trade):
        if not trade.isclosed:
            return
        
        self.log(f'OPERATION PROFIT, GROSS: ₹{trade.pnl:.2f}, NET: ₹{trade.pnlcomm:.2f}')
    
    def next(self):
        # Wait for indicators to be ready
        if len(self) < self.params.zscore_period:
            return
        
        # Check if we have an order pending
        if self.order:
            return
        
        current_zscore = self.zscore[0]
        current_hv = self.hv[0]
        
        # Not in position
        if not self.position:
            # BUY Signal: Volatility is unusually LOW (expecting mean reversion up)
            # Entry on Z-Score < -1.5
            if current_zscore < -self.params.entry_threshold:
                self.log(f'BUY SIGNAL | Price: ₹{self.data.close[0]:.2f}, '
                        f'HV: {current_hv:.2%}, Z-Score: {current_zscore:.2f}')
                self.order = self.buy()
        
        # In position (Long position due to low volatility entry)
        else:
            # SELL Signal: Volatility normalized or exceeded threshold
            # Exit on Z-Score > -0.5
            if current_zscore > -self.params.exit_threshold:
                self.log(f'SELL SIGNAL | Price: ₹{self.data.close[0]:.2f}, '
                        f'HV: {current_hv:.2%}, Z-Score: {current_zscore:.2f}')
                self.order = self.sell()

# Analyzer for detailed statistics
class DetailedAnalyzer(bt.Analyzer):
    """Custom analyzer for detailed performance metrics"""
    
    def __init__(self):
        self.trades = []
        self.equity_curve = []
    
    def notify_trade(self, trade):
        if trade.isclosed:
            self.trades.append({
                'pnl': trade.pnl,
                'pnlcomm': trade.pnlcomm,
            })
    
    def next(self):
        self.equity_curve.append(self.strategy.broker.getvalue())
    
    def get_analysis(self):
        return {
            'trades': self.trades,
            'equity_curve': self.equity_curve,
        }

def run_backtest(ticker, start_date, end_date, initial_cash=100000):
    """
    Run backtest for Black-Scholes volatility strategy
    
    Args:
        ticker: Stock ticker symbol (e.g., 'RELIANCE.NS')
        start_date: Start date for backtest
        end_date: End date for backtest
        initial_cash: Initial capital in INR
    
    Returns:
        dict: Backtest results and analysis
    """
    
    print("\n" + "="*80)
    print(" "*20 + "BLACK-SCHOLES VOLATILITY STRATEGY BACKTEST")
    print("="*80)
    print(f"\n📊 Fetching data for {ticker}...")
    
    # Fetch data
    data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    
    if data.empty:
        print(f"❌ No data available for {ticker}")
        return None
    
    print(f"✓ Fetched {len(data)} trading days of data")
    
    # Fix column names if multi-level index exists
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    
    # Ensure proper column names
    data.columns = [col.capitalize() for col in data.columns]
    
    # Create Backtrader cerebro instance
    cerebro = bt.Cerebro()
    
    # Add data to cerebro
    bt_data = bt.feeds.PandasData(
        dataname=data,
        datetime=None,
        open='Open',
        high='High',
        low='Low',
        close='Close',
        volume='Volume',
        openinterest=-1
    )
    cerebro.adddata(bt_data)
    
    # Add strategy
    cerebro.addstrategy(BlackScholesVolatilityStrategy)
    
    # Set initial cash
    cerebro.broker.setcash(initial_cash)
    
    # Set commission (0.1% for Indian brokers)
    cerebro.broker.setcommission(commission=0.001)
    
    # Add analyzers
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', riskfreerate=0.06)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
    cerebro.addanalyzer(DetailedAnalyzer, _name='detailed')
    
    print(f'\n💰 Starting Portfolio Value: ₹{cerebro.broker.getvalue():,.2f}')
    
    # Run backtest
    print("\n🔄 Running backtest...\n")
    results = cerebro.run()
    strategy = results[0]
    
    final_value = cerebro.broker.getvalue()
    print(f'\n💰 Final Portfolio Value: ₹{final_value:,.2f}')
    print(f'📈 Total Return: {((final_value - initial_cash) / initial_cash * 100):.2f}%')
    
    # Extract analysis
    return {
        'strategy': strategy,
        'final_value': final_value,
        'initial_cash': initial_cash,
        'cerebro': cerebro,
        'data': data
    }

def analyze_results(results):
    """Analyze and display backtest results"""
    
    if not results:
        return
    
    strategy = results['strategy']
    
    print("\n" + "="*80)
    print(" "*25 + "PERFORMANCE METRICS")
    print("="*80)
    
    # Sharpe Ratio
    sharpe = strategy.analyzers.sharpe.get_analysis()
    print(f"\n📊 Sharpe Ratio: {sharpe.get('sharperatio', 0):.2f}")
    
    # Drawdown
    drawdown = strategy.analyzers.drawdown.get_analysis()
    print(f"📉 Max Drawdown: {drawdown.max.drawdown:.2f}%")
    
    # Returns
    returns = strategy.analyzers.returns.get_analysis()
    total_return = returns.get('rtot', 0)
    annual_return = returns.get('rnorm100', 0)
    
    print(f"📈 Total Return: {total_return * 100:.2f}%")
    print(f"📅 Annual Return: {annual_return:.2f}%")
    
    # Trade Analysis
    trades = strategy.analyzers.trades.get_analysis()
    total_trades = trades.total.closed if trades.total.closed else 0
    
    print(f"\n🔄 Total Trades: {total_trades}")
    
    if total_trades > 0:
        won = trades.won.total if hasattr(trades.won, 'total') else 0
        lost = trades.lost.total if hasattr(trades.lost, 'total') else 0
        win_rate = (won / total_trades * 100) if total_trades > 0 else 0
        
        print(f"✅ Winning Trades: {won}")
        print(f"❌ Losing Trades: {lost}")
        print(f"🎯 Win Rate: {win_rate:.2f}%")
        
        if hasattr(trades.won, 'pnl') and hasattr(trades.lost, 'pnl'):
            avg_win = trades.won.pnl.average if trades.won.pnl.average else 0
            avg_loss = trades.lost.pnl.average if trades.lost.pnl.average else 0
            print(f"💰 Average Win: ₹{avg_win:.2f}")
            print(f"💸 Average Loss: ₹{avg_loss:.2f}")
    
    # Trade Analysis by Market Regime
    print("\n" + "="*80)
    print(" "*20 + "WHEN THE STRATEGY WORKS & DOESN'T WORK")
    print("="*80)
    
    trade_df = pd.DataFrame(strategy.trade_analysis)
    
    if len(trade_df) > 0:
        # Winning vs Losing trades analysis
        winning_trades = trade_df[trade_df['pnl'] > 0]
        losing_trades = trade_df[trade_df['pnl'] < 0]
        
        print(f"\n✅ WINNING TRADES CHARACTERISTICS:")
        print(f"   Average Entry Z-Score: {winning_trades['entry_zscore'].mean():.2f}")
        print(f"   Average Entry Volatility: {winning_trades['entry_vol'].mean():.2%}")
        print(f"   Average Volatility Change: {winning_trades['vol_change'].mean():.2%}")
        print(f"   Average Return: {winning_trades['pnl_pct'].mean():.2f}%")
        
        print(f"\n❌ LOSING TRADES CHARACTERISTICS:")
        print(f"   Average Entry Z-Score: {losing_trades['entry_zscore'].mean():.2f}")
        print(f"   Average Entry Volatility: {losing_trades['entry_vol'].mean():.2%}")
        print(f"   Average Volatility Change: {losing_trades['vol_change'].mean():.2%}")
        print(f"   Average Return: {losing_trades['pnl_pct'].mean():.2f}%")
        
        print("\n📋 STRATEGY INSIGHTS:")
        print("-" * 80)
        
        # When it works
        print("\n✓ Strategy WORKS when:")
        print("  • Volatility is extremely compressed (Z-score < -1.5)")
        print("  • Market experiences mean reversion in volatility")
        print("  • Low volatility periods expand as expected")
        
        # When it doesn't work
        print("\n✗ Strategy DOESN'T WORK when:")
        print("  • Volatility remains persistently low (no mean reversion)")
        print("  • Strong trending markets without volatility expansion")
        print("  • Black swan events cause asymmetric volatility spikes")
        print("  • Structural market changes alter volatility patterns")
    
    return trade_df

def plot_results(results, trade_df):
    """Plot backtest results"""
    
    strategy = results['strategy']
    data = results['data']
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Plot 1: Price and Trades
    ax1 = axes[0]
    ax1.plot(data.index, data['Close'], label='Price', color='black', linewidth=1)
    
    # Mark buy and sell points
    if len(trade_df) > 0:
        for _, trade in trade_df.iterrows():
            ax1.scatter(trade['entry_date'], trade['entry_price'], 
                       color='green', marker='^', s=100, label='Buy' if _ == 0 else '')
            ax1.scatter(trade['exit_date'], trade['exit_price'], 
                       color='red', marker='v', s=100, label='Sell' if _ == 0 else '')
    
    ax1.set_title('Price and Trading Signals', fontweight='bold')
    ax1.set_ylabel('Price (₹)')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Historical Volatility (Fix implemented here)
    ax2 = axes[1]
    # Collect all historical volatility values (including initial 0s from the custom indicator)
    hv_values = np.array([strategy.hv[i] for i in range(-len(data), 0)])
    
    # Calculate the mean only for valid (non-zero) volatility values
    valid_hv_values = hv_values[hv_values > 0]
    if len(valid_hv_values) > 0:
        mean_hv = np.mean(valid_hv_values)
    else:
        mean_hv = 0
        
    ax2.plot(data.index, hv_values, label='Historical Volatility', color='blue', linewidth=1)
    ax2.axhline(mean_hv, color='red', linestyle='--', label='Mean', alpha=0.7)
    ax2.set_title('Historical Volatility (20-day)', fontweight='bold')
    ax2.set_ylabel('Volatility')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Volatility Z-Score (Correction implemented here)
    ax3 = axes[2]
    zscore_values = [strategy.zscore[i] for i in range(-len(data), 0)]
    
    # Get actual parameters
    entry_th = strategy.params.entry_threshold # 1.5
    exit_th = strategy.params.exit_threshold   # 0.5
    
    ax3.plot(data.index, zscore_values, label='Volatility Z-Score', color='purple', linewidth=1)
    
    # High Volatility Band (Auxiliary line, Z-Score = +1.5)
    ax3.axhline(entry_th, color='darkorange', linestyle=':', label=f'High Vol. Band ({entry_th})', alpha=0.5)
    
    # Entry Threshold (BUY trigger): Z-Score < -1.5
    ax3.axhline(-entry_th, color='red', linestyle='--', label=f'Entry Threshold ({-entry_th})', alpha=0.7)
    
    # Exit Threshold (SELL trigger): Z-Score > -0.5
    ax3.axhline(-exit_th, color='green', linestyle='--', label=f'Exit Threshold ({-exit_th})', alpha=0.7)
    
    ax3.axhline(0, color='black', linestyle='-', alpha=0.3)
    ax3.set_title('Volatility Z-Score', fontweight='bold')
    ax3.set_ylabel('Z-Score')
    ax3.set_xlabel('Date')
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'bs_backtest_{timestamp}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n📊 Chart saved as: {filename}")
    
    plt.show()

def main():
    """Main execution function"""
    
    # Configuration
    TICKER = 'RELIANCE.NS'  # Change this to your preferred stock
    START_DATE = '2023-01-01'
    END_DATE = '2025-10-30'
    INITIAL_CASH = 100000  # ₹1 Lakh
    
    # Run backtest
    results = run_backtest(TICKER, START_DATE, END_DATE, INITIAL_CASH)
    
    if results:
        # Analyze results
        trade_df = analyze_results(results)
        
        # Plot results
        if trade_df is not None:
            plot_results(results, trade_df)
        
        print("\n" + "="*80)
        print("✅ Backtest Complete!")
        print("="*80)

if __name__ == "__main__":
    main()