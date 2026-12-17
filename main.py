"""Early-quality sniper with guardrail probes for pumpfun-replay/v2.

Two tiers share the five position slots:

Core (up to 3 at once): buy a coin once, soon after creation, when it first
shows real demand without the usual rug tells -- real reserves at least
3 SOL, age at most 900 slots, price at most 1.8x the creation price, at
least 5 trades from 3 distinct users, the creator has not sold, the creator
bought at most 0.5 SOL in total, and no single buy makes up more than 40%
of all buy volume. Stake is the order cap (1% of real reserves) up to
0.12 SOL. One add-on buy is allowed later if reserves reach 8 SOL with the
price at least 30% above entry and the creator still has not sold.
Exits: sell half at 1.8x average cost, sell everything on a 55% fall from
the peak price seen while holding, on a 55% loss versus cost, when the
creator sells, or after 45,000 slots without a 20% gain.

Probes: the guardrail needs a round trip of at least 0.01 SOL on at least
20 coins in a 6-hour window, which selective core entries alone will not
reach. Small 0.012 SOL probes on young coins with no creator sell fill the
remaining slots at a pace that keeps the round-trip count on schedule;
they exit after 2,500 slots or on a +35% / -25% move, whichever is first.

Deterministic: no clock, no randomness, no environment reads. Iteration is
over the batch's own event order and insertion-ordered dicts only.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# Core entry filters
CORE_MIN_REAL = 3 * SOL
CORE_MAX_AGE = 900
CORE_MAX_EXT = 1.8
CORE_MIN_TRADES = 5
CORE_MIN_USERS = 3
CORE_MAX_CREATOR_BUY = SOL // 2
CORE_MAX_BUY_SHARE = 0.40
CORE_STAKE = 12 * SOL // 100
CORE_MAX_OPEN = 3
ADD_MIN_REAL = 8 * SOL
ADD_MIN_GAIN = 1.30
ADD_STAKE = 7 * SOL // 100

# Core exits
TP_HALF = 1.8
TRAIL = 0.55
STOP = 0.55
TIME_STOP = 45_000
TIME_STOP_MIN_GAIN = 1.20

# Probes
PROBE_STAKE = 12 * SOL // 1000
PROBE_MIN_REAL = 15 * SOL // 10
PROBE_MAX_AGE = 3_000
PROBE_HOLD = 2_500
PROBE_TP = 1.35
PROBE_STOP = 0.75
ROUND_TRIP_TARGET = 22
WINDOW_SLOTS = 100_000

SLIPPAGE_BPS = 3_000


class Coin:
    __slots__ = ("created", "creator", "first_price", "trades", "users",
                 "creator_buy", "creator_sell", "buy_sol", "max_buy")

    def __init__(self, slot):
        self.created = slot
        self.creator = None
        self.first_price = None
        self.trades = 0
        self.users = set()
        self.creator_buy = 0
        self.creator_sell = 0
        self.buy_sol = 0
        self.max_buy = 0


coins = {}
held = {}          # mint -> {"kind", "entry_slot", "peak", "added", "sold_half", "cost"}
bought_once = set()
closed_round_trips = set()
start_slot = None


def price_of(curve):
    if curve is None or not curve.virtual_token_reserves:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def track_events(state, batch):
    for e in batch["events"]:
        mint = e["mint"]
        coin = coins.get(mint)
        if coin is None:
            coin = coins[mint] = Coin(batch["slot"])
        kind = e["event"]
        if kind == "CreateEvent":
            coin.created = e["slot"]
            coin.creator = e.get("creator")
            vt = int(e["virtual_token_reserves"])
            vq = int(e["virtual_quote_reserves"])
            if vt:
                coin.first_price = vq / vt
        elif kind == "TradeEvent":
            coin.trades += 1
            coin.users.add(e["user"])
            amount = int(e["quote_amount"])
            if e["is_buy"]:
                coin.buy_sol += amount
                if amount > coin.max_buy:
                    coin.max_buy = amount
                if e["user"] == coin.creator:
                    coin.creator_buy += amount
            elif e["user"] == coin.creator:
                coin.creator_sell += amount
            if coin.first_price is None:
                coin.first_price = price_of(state.curves.get(mint)) or None


def core_candidate(state, mint, slot):
    coin = coins[mint]
    curve = state.curves.get(mint)
    if curve is None or curve.complete:
        return False
    if curve.real_quote_reserves < CORE_MIN_REAL:
        return False
    if slot - coin.created > CORE_MAX_AGE:
        return False
    if coin.trades < CORE_MIN_TRADES or len(coin.users) < CORE_MIN_USERS:
        return False
    if coin.creator_sell > 0 or coin.creator_buy > CORE_MAX_CREATOR_BUY:
        return False
    if coin.buy_sol and coin.max_buy > CORE_MAX_BUY_SHARE * coin.buy_sol:
        return False
    price = price_of(curve)
    if not price or not coin.first_price:
        return False
    if price > CORE_MAX_EXT * coin.first_price:
        return False
    return True


def probe_candidate(state, mint, slot):
    coin = coins[mint]
    curve = state.curves.get(mint)
    if curve is None or curve.complete:
        return False
    if curve.real_quote_reserves < PROBE_MIN_REAL:
        return False
    if slot - coin.created > PROBE_MAX_AGE:
        return False
    if coin.creator_sell > 0:
        return False
    return True


def on_batch(state, batch):
    global start_slot
    slot = batch["slot"]
    if start_slot is None:
        start_slot = slot
    track_events(state, batch)

    caps = state.hello["caps"]
    tx = state.tx_fee_lamports()
    free = state.free_cash_lamports()
    orders = []

    # Reconcile held bookkeeping with reported positions.
    for mint in list(held):
        if mint not in state.positions and not any(
                p.order["side"] == "buy" and p.order["mint"] == mint
                for p in state.pending.values()):
            del held[mint]

    def send(order):
        nonlocal free
        if len(orders) >= caps["max_orders_per_batch"]:
            return False
        orders.append(order)
        free -= tx
        if order["side"] == "buy":
            free -= order["quote_lamports"]
        return True

    # ---- exits ----
    for mint, info in list(held.items()):
        position = state.positions.get(mint)
        if position is None or position.token_amount <= 0:
            continue
        if any(p.order["side"] == "sell" and p.order["mint"] == mint
               for p in state.pending.values()):
            continue
        curve = state.curves.get(mint)
        price = price_of(curve)
        if not price:
            continue
        if price > info["peak"]:
            info["peak"] = price
        avg_cost = position.cost_lamports / position.token_amount
        ratio = price / avg_cost if avg_cost else 1.0
        age = slot - info["entry_slot"]
        coin = coins.get(mint)
        sell_all = False
        sell_half = False
        if info["kind"] == "probe":
            if age >= PROBE_HOLD or ratio >= PROBE_TP or ratio <= PROBE_STOP:
                sell_all = True
        else:
            if coin is not None and coin.creator_sell > 0:
                sell_all = True
            elif ratio >= TP_HALF and not info["sold_half"]:
                sell_half = True
            elif price < info["peak"] * (1 - TRAIL):
                sell_all = True
            elif ratio < 1 - STOP:
                sell_all = True
            elif age >= TIME_STOP and ratio < TIME_STOP_MIN_GAIN:
                sell_all = True
        if sell_half:
            amount = position.token_amount // 2
            if amount > 0 and send({"side": "sell", "mint": mint,
                                    "token_amount": amount,
                                    "max_slippage_bps": SLIPPAGE_BPS}):
                info["sold_half"] = True
        elif sell_all:
            if send({"side": "sell", "mint": mint,
                     "token_amount": position.token_amount,
                     "max_slippage_bps": SLIPPAGE_BPS}):
                if info["cost"] >= SOL // 100:
                    closed_round_trips.add(mint)
                del held[mint]

    # ---- entries ----
    committed = state.committed_position_count()
    core_open = sum(1 for i in held.values() if i["kind"] == "core")
    elapsed = slot - start_slot
    pace_needed = ROUND_TRIP_TARGET * min(elapsed, WINDOW_SLOTS) / WINDOW_SLOTS
    probes_behind = len(closed_round_trips) + len(held) < pace_needed

    seen = []
    for e in batch["events"]:
        if e["mint"] not in seen:
            seen.append(e["mint"])

    # Core add-ons first: confirmed winners only.
    for mint in seen:
        info = held.get(mint)
        if info is None or info["kind"] != "core" or info["added"]:
            continue
        position = state.positions.get(mint)
        curve = state.curves.get(mint)
        coin = coins.get(mint)
        if position is None or curve is None or curve.complete or coin is None:
            continue
        if coin.creator_sell > 0 or curve.real_quote_reserves < ADD_MIN_REAL:
            continue
        price = price_of(curve)
        avg_cost = position.cost_lamports / position.token_amount
        if not price or not avg_cost or price < ADD_MIN_GAIN * avg_cost:
            continue
        amount = min(state.max_buy_lamports(mint), ADD_STAKE)
        if amount < SOL // 100 or free < amount + tx:
            continue
        if send({"side": "buy", "mint": mint, "quote_lamports": amount,
                 "max_slippage_bps": SLIPPAGE_BPS}):
            info["added"] = True
            info["cost"] += amount

    for mint in seen:
        if committed >= caps["max_open_positions"]:
            break
        if mint in bought_once or mint in held:
            continue
        if any(p.order["mint"] == mint for p in state.pending.values()):
            continue
        kind = None
        amount = 0
        if core_open < CORE_MAX_OPEN and core_candidate(state, mint, slot):
            kind = "core"
            amount = min(state.max_buy_lamports(mint), CORE_STAKE)
        elif probes_behind and probe_candidate(state, mint, slot):
            kind = "probe"
            amount = min(state.max_buy_lamports(mint), PROBE_STAKE)
        if kind is None or amount < SOL // 100 or free < amount + tx:
            continue
        if send({"side": "buy", "mint": mint, "quote_lamports": amount,
                 "max_slippage_bps": SLIPPAGE_BPS}):
            bought_once.add(mint)
            held[mint] = {"kind": kind, "entry_slot": slot,
                          "peak": price_of(state.curves.get(mint)),
                          "added": False, "sold_half": False, "cost": amount}
            committed += 1
            if kind == "core":
                core_open += 1

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
