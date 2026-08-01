import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from hmmlearn import hmm

#strategy parameters
vol_window = 3
start_date = '2020-01-01'
end_date = '2026-01-01'
split_date = '2023-01-01'
annual_rf_rate = 0.02
transaction_cost_bps = 1.0
transaction_cost_rate = transaction_cost_bps / 10_000
retraining_days = 63
entry_threshold = 0.60
exit_threshold = 0.40
high_vol_exposure = 0.25

#volatility-targeted benchmark parameters
benchmark_vol_window = 21
benchmark_target_vol = 0.10

#helpful functions

def causal_regime_probabilities(model, observations):
    probabilities = []
    for i in range(1, len(observations) + 1):
        probabilities.append(model.predict_proba(observations[:i])[-1])
    return np.asarray(probabilities)


def portfolio_returns(position, asset_return, cash_return, cost):
    return position * asset_return + (1 - position) * cash_return - cost


def format_percent(value):
    return str(round(value * 100, 2)) + '%'


#setting up the model to be tested
daily_rf_rate = (1 + annual_rf_rate) ** (1 / 252) - 1
df = yf.download("SPY", start= start_date, end= end_date, interval="1d")
df.columns = df.columns.droplevel('Ticker')
df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
df['volatility'] = df['log_return'].rolling(window=vol_window).std() * np.sqrt(252)
df = df.dropna()
df['benchmark_volatility'] = df['log_return'].rolling(window=benchmark_vol_window).std() * np.sqrt(252)
features = np.column_stack((df['log_return'].values * 100, df['volatility'].values * 100))
walk_forward_start = df.index.searchsorted(pd.Timestamp(split_date))
low_vol_probability = np.full(len(df), np.nan)

#loop to avoid any look ahead bias, retraining the model every quarter
for block_start in range(walk_forward_start, len(df), retraining_days):
    block_end = min(block_start + retraining_days, len(df))
    training_features = features[:block_start]
    model = hmm.GaussianHMM(n_components=2, covariance_type="full", n_iter=1000, random_state=42)
    model.fit(training_features)
    low_vol_state = np.argmin(model.means_[:,1])
    low_vol_probability[block_start:block_end] = causal_regime_probabilities(model, features[:block_end])[block_start:block_end, low_vol_state]
df['low_vol_probability'] = low_vol_probability

#setting up hysteresis
target_positions = np.full(len(df), high_vol_exposure)
for i, probability in enumerate(df['low_vol_probability']):
    if probability >= entry_threshold:
        target_positions[i] = 1
    elif probability > exit_threshold and i > 0:
        target_positions[i] = target_positions[i - 1]
    else:
        target_positions[i] = high_vol_exposure

#now calculating returns, positions, turnover, etc.
df['target_position'] = target_positions
df['position'] = df['target_position'].shift(1).fillna(0.0)
df['spy_return'] = np.exp(df['log_return']) - 1
df['benchmark_target_position'] = (benchmark_target_vol / df['benchmark_volatility']).clip(0.0, 1.0)
df['benchmark_position'] = df['benchmark_target_position'].shift(1).fillna(0.0)
df['benchmark_turnover'] = df['benchmark_position'].diff().abs().fillna(0.0)
df['benchmark_cost'] = df['benchmark_turnover'] * transaction_cost_rate
df['benchmark_return'] = portfolio_returns(df['benchmark_position'], df['spy_return'], daily_rf_rate, df['benchmark_cost'])
df['turnover'] = df['position'].diff().abs()
df['turnover'] = df['turnover'].fillna(df['position'].abs())
df['transaction_cost'] = df['turnover'] * transaction_cost_rate
df['strategy_return'] = portfolio_returns(df['position'], df['spy_return'], daily_rf_rate, df['transaction_cost'])
test_df = df[df.index >= split_date].copy()
test_df['cumulative_spy'] = (1 + test_df['spy_return']).cumprod()
test_df['cumulative_strategy'] = (1 + test_df['strategy_return']).cumprod()
test_df['cumulative_benchmark'] = (1 + test_df['benchmark_return']).cumprod()
strategy_excess_returns = (test_df['strategy_return'] - daily_rf_rate)
spy_excess_returns = (test_df['spy_return'] - daily_rf_rate)
benchmark_excess_returns = (test_df['benchmark_return'] - daily_rf_rate)
strategy_sharpe = (np.sqrt(252)* strategy_excess_returns.mean()/ strategy_excess_returns.std())
spy_sharpe = (np.sqrt(252)* spy_excess_returns.mean()/ spy_excess_returns.std())
benchmark_sharpe = (np.sqrt(252)* benchmark_excess_returns.mean()/ benchmark_excess_returns.std())
benchmark_realized_volatility = (test_df['benchmark_return'].std() * np.sqrt(252))
strategy_realized_volatility = (test_df['strategy_return'].std() * np.sqrt(252))
spy_realized_volatility = (test_df['spy_return'].std() * np.sqrt(252))
benchmark_max_drawdown = ((test_df['cumulative_benchmark'] - test_df['cumulative_benchmark'].cummax()) / test_df['cumulative_benchmark'].cummax()).min()
spy_max_drawdown = ((test_df['cumulative_spy'] - test_df['cumulative_spy'].cummax()) / test_df['cumulative_spy'].cummax()).min()
strategy_max_drawdown = ((test_df['cumulative_strategy'] - test_df['cumulative_strategy'].cummax()) / test_df['cumulative_strategy'].cummax()).min()
benchmark_net_return = test_df['cumulative_benchmark'].iloc[-1] - 1
strategy_net_return = test_df['cumulative_strategy'].iloc[-1] - 1
spy_net_return = test_df['cumulative_spy'].iloc[-1] - 1

# results
print()
print('volatility-targeted benchmark')
print('realized volatility:', format_percent(benchmark_realized_volatility))
print('net return:', format_percent(benchmark_net_return))
print('sharpe:', round(benchmark_sharpe, 2))
print('max drawdown:', format_percent(benchmark_max_drawdown))
print('average exposure:', format_percent(test_df['benchmark_position'].mean()))
print('turnover:', round(test_df['benchmark_turnover'].sum(), 2))
print('cost drag:', format_percent(test_df['benchmark_cost'].sum()))

print()
print('hmm strategy')
print('realized volatility:', format_percent(strategy_realized_volatility))
print('net return:', format_percent(strategy_net_return))
print('sharpe:', round(strategy_sharpe, 2))
print('max drawdown:', format_percent(strategy_max_drawdown))
print('average exposure:', format_percent(test_df['position'].mean()))
print('position changes:', int((test_df['turnover'] > 0).sum()))
print('turnover:', round(test_df['turnover'].sum(), 2))
print('cost drag:', format_percent(test_df['transaction_cost'].sum()))

print()
print('spy')
print('realized volatility:', format_percent(spy_realized_volatility))
print('net return:', format_percent(spy_net_return))
print('sharpe:', round(spy_sharpe, 2))
print('max drawdown:', format_percent(spy_max_drawdown))


'''
PLOTTING
'''


fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    test_df.index,
    test_df["cumulative_spy"],
    label="Buy and Hold (SPY)",
    color="0.65",
    linewidth=1.8,
)

ax.plot(
    test_df.index,
    test_df["cumulative_benchmark"],
    label="volatility-Targeted SPY",
    color="tab:blue",
    linewidth=1.8,
)

ax.plot(
    test_df.index,
    test_df["cumulative_strategy"],
    label="Walk-Forward HMM Strategy",
    color="black",
    linewidth=2.2,
)

ax.set_title("Out-of-Sample Cumulative Performance")
ax.set_xlabel("Date")
ax.set_ylabel("Growth of $1")
ax.grid(alpha=0.25)
ax.legend(frameon=False)
ax.margins(x=0)

fig.tight_layout()
fig.savefig('results/cumulative_performance.png', dpi=200, bbox_inches='tight')
plt.show()

'''
ending notes:

inspired by this paper

www.mdpi.com/1911-8074/13/12/311
'''
