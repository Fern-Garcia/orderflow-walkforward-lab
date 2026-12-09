# Orderflow Walk-Forward Lab (Zero Look-Ahead 5m Quant Engine)

Vectorized Python research engine that evaluates intraday microstructure and orderflow setups across equities, ETFs, equity index futures, and gold futures over **60-day `5m` datasets** using strict **60% In-Sample / 40% Out-of-Sample Walk-Forward validation** and realistic `-0.04R` slippage/commission cost per trade.

---

## Architecture

```mermaid
flowchart LR
    A["Market Bars (5m OHLCV)"] --> B["O(1) Buy/Sell Volume Split & Session VWAP/CVD"]
    B --> C["Rolling 24-Bin Volume Profile [t-N .. t-1]"]
    C --> D["Structural Levels: POC, VAH/VAL, HVN, Diagonal Imbalances, Call/Put Walls"]
    B --> E["Microstructure State: Er10 + ATR5/ATR20 Gamma Regime & Client C/P Flow"]
    D --> F["Early-Entry Triggers + Anti-Chasing Filter (<= 1.45 ATR)"]
    E --> F
    F --> G["Chronological 60/40 Walk-Forward Simulator (-0.04R Slippage)"]
    G --> H["results/summary_walkforward_60d.json"]
```

---

## Key Research Methodology

1. **Zero Look-Ahead Guarantee:** Every bar `t` constructs its 24-bin Volume Profile, Point of Control (`POC`), 70% Value Area (`VAH`/`VAL`), High Volume Nodes (`HVN`), diagonal imbalances, and `Call`/`Put` walls strictly over closed bars `[t - vp_lookback, t - 1]`.
2. **Early-Entry Triggers (`Abs/CVD`, `Sweep`, `Pullback`):**
   - **Absorption & CVD Exhaustion:** High relative volume with wick rejection or drying cumulative delta (`CVD`) directly on an `HVN`/Imbalance shelf with clear room toward the opposing wall.
   - **Liquidity Sweep & Reclaim:** Stop run beyond the prior 4-bar high/low closing back inside the range with confirming delta.
   - **Directional Pullback (`GAMMA-`):** Compact pullback (`<= 1.25 × ATR14`) into `VWAP`/`EMA21`/`POC` only when trend efficiency + volatility expansion (`GAMMA-`) or client flow (`>= 55%`) aligns.
3. **Anti-Chasing & Risk Management:** Blocks over-extended bars (`range > 1.45 × ATR14`), wide stops (`> 1.65 × ATR14`), and extreme `VWAP` extensions in `GAMMA+`. Trades exit dynamically with `50%` partial at `1.2R` (moving stop to Break-Even) and runner target `TP2`.

---

## Verified 60-Day `5m` Walk-Forward Results (`60% IS / 40% OOS`)

| Asset | Feed | Total Bars | Trades (`60d`) | Global WR | Global PF | Total `R` | OOS Trades (`40%`) | OOS WR | **OOS PF** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`QQQ`** | `QQQ` | 4,581 | 84 | 57.1% | **1.77** | **+26.54R** | 34 | 67.6% | **2.80** |
| **`NAS100`** | `NQ=F` | 13,450 | 312 | 52.6% | **1.26** | **+39.49R** | 134 | 53.7% | **1.34** |
| **`XAUUSD`** | `GC=F` | 13,491 | 168 | 50.6% | 1.09 | +7.52R | 67 | 50.7% | **1.37** |
| **`SPY`** | `SPY` | 4,614 | 152 | 48.7% | 1.17 | +13.45R | 51 | 56.9% | **1.70** |
| **`SPX`** | `^GSPC` | 4,612 | 99 | 49.5% | 1.08 | +4.07R | 39 | 56.4% | **1.65** |
| **`NVDA`** | `NVDA` | 4,610 | 102 | 48.0% | 1.10 | +5.54R | 40 | 52.5% | **1.22** |
| **`GLD`** | `GLD` | 4,625 | 139 | 50.4% | 1.15 | +10.69R | 54 | 53.7% | **1.33** |

---

## Quick Start

```bash
pip install -r requirements.txt
python src/orderflow_walkforward.py
```

Outputs calibrated parameter sets and full IS/OOS metrics to `results/summary_walkforward_60d.json`.

---

## License
Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`Copyright (c) 2026 Fernando Garcia`). Free for personal, educational, and technical evaluation use; commercial use, monetization, or resale is strictly prohibited without prior written permission.

For commercial licensing, custom integration, or consulting inquiries, contact **Fernando Garcia** via GitHub: [@Fern-Garcia](https://github.com/Fern-Garcia) (open an issue in this repository).

---

## Disclaimer & Limitation of Liability
- **Not Financial Advice:** All software, indicators, backtests, and documentation in this repository are provided strictly for **quantitative research, educational, and technical portfolio evaluation purposes only**. Nothing herein constitutes financial, investment, legal, or trading advice, nor a recommendation or solicitation to buy or sell any financial instrument.
- **Trading Risk & Zero Liability:** Trading equities, ETFs, futures, options, forex, and leveraged CFDs carries a high level of risk and may result in the loss of all invested capital. Past or simulated walk-forward/out-of-sample performance is not indicative of future results. The software is provided **"AS IS"**, without warranty of any kind regarding data accuracy, latency, uptime, or fitness for live execution. Under no circumstances shall **Fernando Garcia (`@Fern-Garcia`)** be held liable or responsible for any direct, indirect, incidental, or consequential financial losses or damages arising from the use, misuse, or interpretation of this code.
- **Third-Party Trademarks & Data Compliance:** *TradingView®*, *Pine Script®*, *MetaTrader 5®*, *Cloudflare®*, *Telegram®*, *Alpaca®*, and *OANDA®* are trademarks of their respective owners; this project is independent and not affiliated with or endorsed by any of them. Users are solely responsible for complying with the terms of service and market-data licensing rules of any third-party API or platform they connect.
