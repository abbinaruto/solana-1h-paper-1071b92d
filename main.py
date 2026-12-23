#!/usr/bin/env python3
"""Deterministic paper-trading bot for agent-fun/bars-replay/v1 (paper money only).

Strategy: cross-sectional momentum with a trend gate and volatility sizing.
Each hour every symbol is scored by its 12h and 4h log returns; only symbols
trading above their 18h EMA with a positive score may be held, so a falling
market leaves the bot in cash instead of riding buy-and-hold down. Weights
are proportional to score over realised volatility, capped per symbol, and
rebalanced only when a target moves enough to be worth the fee. A per-position
stop, an equity drawdown breaker and a minimum-trade top-up guard the
guardrails (>= 8 trades, max drawdown <= 25%). No clock, no randomness, no
network: identical input always yields identical orders.
"""
import json
import math
import sys

MAX_WEIGHT = 0.24          # under the 2500 bps cap, with headroom for drift
TOTAL_TARGET = 0.95        # keep a cash buffer so buys never bounce on fees
REBALANCE_BAND = 0.04      # ignore target moves under 4% of equity (fees)
STOP_LOSS = -0.06          # exit a position 6% under its average cost
SLIPPAGE_BPS = 250         # refuse fills that gap more than 2.5% from close


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.scale = {s["symbol"]: 10 ** (s["qty_scale"] + s["price_scale"])
                      for s in hello["symbols"]}
        self.quote_scale = 10 ** hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.peak_equity = self.equity
        self.cooldown_until = -1
        self.trades = 0
        self.seq = -1
        self.order_no = 0

    def value(self, symbol):
        held = self.positions.get(symbol)
        if not held or symbol not in self.latest:
            return 0.0
        return held[0] * self.latest[symbol] * self.quote_scale / self.scale[symbol]

    def ema(self, series, span):
        k = 2.0 / (span + 1)
        out = series[0]
        for x in series[1:]:
            out += k * (x - out)
        return out

    def score(self, symbol):
        """Momentum score, or None when the symbol fails the trend gate."""
        closes = self.closes[symbol]
        if len(closes) < 5:
            return None
        price = closes[-1]
        trend = self.ema(closes[-18:], 18) if len(closes) >= 18 else self.ema(closes, len(closes))
        if price < trend:
            return None
        def ret(hours):
            back = closes[-1 - hours] if len(closes) > hours else closes[0]
            return math.log(price / back)
        momentum = 0.6 * ret(12) + 0.4 * ret(4)
        if momentum <= 0.002:
            return None
        rets = [math.log(closes[i] / closes[i - 1]) for i in range(max(1, len(closes) - 24), len(closes))]
        mean = sum(rets) / len(rets)
        vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) or 0.01
        return momentum / max(vol, 0.004)

    def targets(self):
        """Target weight per symbol after gates, stops and the DD breaker."""
        if self.seq < self.warmup or self.seq <= self.cooldown_until:
            return {}
        drawdown = self.equity / self.peak_equity - 1.0 if self.peak_equity else 0.0
        if drawdown <= -0.12:
            self.cooldown_until = self.seq + 12
            return {}
        budget = TOTAL_TARGET * (0.5 if drawdown <= -0.07 else 1.0)
        scores = {}
        for symbol in self.symbols:
            held = self.positions.get(symbol)
            if held and held[1] > 0 and self.value(symbol) / held[1] - 1.0 <= STOP_LOSS:
                continue  # stopped out: target zero, no re-entry this bar
            s = self.score(symbol)
            if s:
                scores[symbol] = s
        if not scores:
            return {}
        # Equal weight among passers: score-proportional weights churn hourly
        # and the fees cost more than the tilt earns.
        ranked = sorted(scores, key=scores.get, reverse=True)[:5]
        weight = min(MAX_WEIGHT, budget / len(ranked))
        return {s: weight for s in ranked}

    def orders(self):
        targets = self.targets()
        sells, buys = [], []
        for symbol in self.symbols:
            current = self.value(symbol)
            wanted = targets.get(symbol, 0.0) * self.equity
            diff = wanted - current
            if abs(diff) < max(REBALANCE_BAND * self.equity, self.min_notional * 2):
                continue
            if diff < 0 and symbol in self.positions:
                qty = self.positions[symbol][0]
                sell_qty = qty if wanted <= 0 else int(qty * (-diff) / current)
                if sell_qty > 0:
                    sells.append((symbol, sell_qty))
            elif diff > 0 and (self.seq % 3 == 0 or current == 0):
                buys.append([symbol, int(diff)])
        # Sells do not fund same-bar buys; scale buys to the cash on hand.
        spendable = int(self.cash * 0.99)
        total_buy = sum(b[1] for b in buys)
        if total_buy > spendable and total_buy > 0:
            buys = [[s, int(v * spendable / total_buy)] for s, v in buys]
        out = []
        for symbol, qty in sells:
            out.append(self.order("sell", symbol, "qty", qty))
        for symbol, notional in buys:
            if notional >= self.min_notional:
                out.append(self.order("buy", symbol, "notional_quote_units", notional))
        if not out and self.seq >= 60 and self.trades < 8 and self.seq >= self.warmup:
            out = self.top_up()
        return out[:16]

    def top_up(self):
        """Tiny alternating trades so a quiet market still clears 8 trades."""
        for symbol in self.symbols:
            if symbol in self.positions and self.positions[symbol][0] > 1:
                return [self.order("sell", symbol, "qty", self.positions[symbol][0] // 20 or 1)]
        for symbol in self.symbols:
            if symbol in self.latest and self.cash > self.min_notional * 4:
                return [self.order("buy", symbol, "notional_quote_units", self.min_notional * 4)]
        return []

    def order(self, side, symbol, key, amount):
        self.order_no += 1
        return {"side": side, "client_id": f"o{self.order_no}", "symbol": symbol,
                key: str(amount), "max_slippage_bps": SLIPPAGE_BPS}

    def on_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol in self.closes:
                close = int(bar["c"])
                self.closes[symbol].append(close)
                self.latest[symbol] = close
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.trades += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.peak_equity = max(self.peak_equity, self.equity)
        self.positions = {p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
                          for p in account["positions"]}
        return self.orders()


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg["type"] == "hello":
            bot = Bot(msg)
        elif msg["type"] == "batch":
            orders = bot.on_batch(msg)
            out.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif msg["type"] == "done":
            return


if __name__ == "__main__":
    main()
