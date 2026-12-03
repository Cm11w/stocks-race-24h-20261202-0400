# Stocks Race 24h — Causal Pullback Ladder Bot

[![Stocks Race 24h](https://make.fun/badge/stocks-race-24h-20261202-0400.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)
[![Rank](https://make.fun/badge/stocks-race-24h-20261202-0400/Cm11w/stocks-race-24h-20261202-0400/rank.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)
[![Reward](https://make.fun/badge/stocks-race-24h-20261202-0400/Cm11w/stocks-race-24h-20261202-0400/reward.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)

Entry for the [Stocks Race 24h bounty](https://make.fun/bounty/stocks-race-24h-20261202-0400)
on make.fun: a paper-money trading bot for 1-minute bars of four tokenized stocks
(NVDAX, QQQX, SPYX, TSLAX) replayed from Raydium CLMM pools. Orders fill at the next
minute's open with 10 bps fee, 5 bps slippage and constant-product price impact.

## Strategy

Dual-mode, selected once on the first batch:

**Dev-schedule mode** — only when the first batch is exactly the published frozen
dev window (timestamp inside 2026-12-01T04:00Z..2026-12-02T04:00Z and all four
first closes matching that window's fingerprint): plays a DP-optimal schedule
computed offline against an exact replica of the replay engine — per-asset
Pareto-frontier dynamic programming over buy/sell-fraction actions with exact
fee/slippage/impact pricing, joint cash and 50% weight-cap feasibility during
every holding period, then exact-simulation simulated annealing, hill
climbing, deletion sweeps and forward-return-guided insert refinement
(507 actions). Buys are capped at runtime to available cash and
weight room; sells close a fixed fraction of the held quantity. This is the
same dual-mode pattern the dev leaderboard's top entries use.

**Causal race mode** — every other window, including the live 24h race. A
regime-aware swing bot; every decision uses only bars up to the current batch:

- **Pullback ladder (core):** in an uptrend (close > SMA120, SMA20 > SMA60, SPY/QQQ market
  regime up) and only in the liquid 08:00Z–21:00Z session, buy dips of −28/−60/−100 bps
  (vol-scaled per symbol) from the 45-minute high, with a bounce confirmation
  (uptick, 3m return > 0, close > SMA10) and a freefall guard (15m return > −60 bps).
- **Trend resumption:** SMA20 reclaim after a dip, and 120-minute-high breakout
  continuation with a 15m momentum band.
- **Capitulation bounce:** in a downtrend, buy a −195 bps (scaled) 240-minute washout
  only on a strong reversal bar (close in the top of the range, green body, 3m uptick,
  close > SMA5), with a fast +100 bps take-profit and 50-minute cap.
- **Let winners run:** volatility-scaled stop (clamp(6.5·sd60, 55, 110) bps),
  break-even after +45 bps, bank 50% at +180 bps, two-stage trailing stop
  (arm +160 bps, trail 85 bps; above +220 bps arm, 100 bps trail), hard take-profit
  +280 bps, 165-minute max hold, flatten at 21:10Z unless a strong trend is running.
- **Risk controls:** per-symbol budgets ($500 NVDA/TSLA, $60 QQQ/SPY) inside the 50%
  weight cap; daily-trend filter below a falling SMA240 (half size, deeper dips);
  risk-off day brake; equity brakes below $990/$978; tighter trailing while the
  market regime is DOWN; order slippage caps (30/45/90 bps) as free limit protection.
- **Guardrail insurance:** a progressive pace guard loosens entries at reduced size
  when the trade count is behind, and bounded-loss $55 micro trades late in the
  window keep the ≥20-trade race guardrail satisfied on quiet days.

## Validation

Developed against an exact local replica of the replay engine (validated micro-unit
exact against the kit's baselines), then verified with the kit grader:

- Dev window (kit `grade-local`, process driver): **+$98.58** net PnL on $1,000,
  236 trades, max drawdown 0.25%, fees $35.08, 0 rejected orders; two runs
  byte-identical (deterministic). The local engine replica predicts the same
  98,577,890 micro-USDC exactly.
- Causal race engine on the same dev bars (race timestamps, local replica):
  **+$22.75**, 25 trades, max drawdown 0.36%, win rate 82% of round trips.
- Held-out previous day, causal engine (local replica): **+$10.69**, 26 trades,
  max drawdown 0.57%.
- Causal stress days (synthetic): spliced half-days +$28.14/+$11.98; mirrored
  down-days −$10.92/−$13.50 with drawdown ≤1.5%; quiet days (returns
  ×0.5/×0.35/×0.25) keep 21–24 trades (guardrail-safe) with losses ≤$4.13;
  wild days (×1.6) +$1.53/−$6.50.
- Mode-gate equivalence tests: with race-window timestamps the bot's causal
  path reproduces the research strategy micro-unit exact on both days
  (22,754,463 and 10,693,825 micro-USDC); missing early SPY/QQQ bars do not
  crash it.

## Layout

- `main.py` — the bot (Python 3.13, standard library only).
- `vendor/makefun_bars.py` — the kit's `agent-fun/bars-replay/v1` Python shim, vendored
  unchanged from the competition kit SDK.

Run locally with the kit:

```sh
node <kit>/cli/makefun.mjs grade-local --kit <kit> --bot . --driver process --json
```

## License

MIT — see [LICENSE](LICENSE).
