# Walk-Forward HMM Regime Allocation



This algorithmic trading strategy uses a two-state Gaussian Hidden Markov Model (HMM) to identify low- and high-volatility regimes in SPY and adjust market exposure accordingly



## Methodology



The model uses daily log returns and three-day rolling volatility as features for the HMM

It is trained using an expanding window and retrained every 63 trading days (once per quarter)

Positions are delayed by one day to prevent look-ahead bias and probabilities are calculated day by day for the same reason



The backtest has a 1 bp transaction cost and a 2% risk-free rate.

Performance is compared with buy-and-hold SPY and a 10% volatility-targeted SPY benchmark



## Note



Inspired by \[Regime-Switching Factor Investing with Hidden Markov Models](https://www.mdpi.com/1911-8074/13/12/311)

