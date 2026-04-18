"""
pt_futures.py — PowerTrader Binance Edition
Futures short accumulation engine.

Mirror of pt_trader.py for SHORT positions:

  Spot:    Buy the crash  → hold → sell recovery    (LONG)
  Futures: Short the peak → hold → cover the crash  (SHORT)

Entry conditions (inverted from spot):
  • SHORT signal ≥ trade_start_level on any timeframe
  • LONG  signal = 0  (no bullish signal present)
  • RSI   > 65        (overbought — mirror of RSI < 55 for longs)
  • Signal persistent for 2 consecutive polls
  • Funding rate ≥ MAX_NEGATIVE_FUNDING (not shorting into heavy short-side cost)
  • Available margin > reserve floor (40%)
  • Positions < max concurrent

Pyramid DCA INTO shorts when price pumps against position:
  Entry   1× base
  DCA #1  1× at +2.5%
  DCA #2  2× at +5%
  DCA #3  3× at +10%
  DCA #4  4× at +20%  ← deep warning
  DCA #5  6× at +30%
  DCA #6  8× at +40%
  DCA #7  10× at +50%

Cover when:
  • Price drops to avg_entry × (1 - cover_target)
  • LONG signal = 0 (confirm downtrend, not reversal)

Safety:
  • Max leverage 3× hardcoded in BinanceFuturesClient
  • Liquidation distance checked before every DCA
  • Isolated margin — positions can't cascade
  • Funding rate checked on entry
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Bootstrap
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.constants import (
    BASE_DIR,
    DCA_ALLOC_MULTIPLIERS,
    FUTURES_DEFAULT_LEVERAGE,
    FUTURES_COVER_TARGET_PCT,
    FUTURES_MAX_FUNDING_RATE,
    FUTURES_LIQ_WARNING_PCT,
    FUTURES_POLL_SECONDS,
)
from core.settings import load_settings, coin_list
from core.ipc import (
    read_signals, read_runner_ready,
    load_futures_state, save_futures_state,
    load_futures_portfolio, save_futures_portfolio,
    append_futures_history, total_deployed,
)

# ── Elite v2 engines (graceful fallback) ─────────────────────────────────────
try:
    import pt_performance_engine as _perf_engine
    import pt_risk_engine        as _risk_engine
    _ELITE = True
except ImportError:
    _perf_engine = None
    _risk_engine = None
    _ELITE = False

try:
    import pt_console as _con
    _CON = True
except ImportError:
    _con = None
    _CON = False

# UTF-8 stdout (Windows fix)
import sys as _sys
if hasattr(_sys.stdout, "reconfigure"):
    try: _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass


# ---------------------------------------------------------------------------
# DCA constants (futures-specific — pumps not drops)
# ---------------------------------------------------------------------------
# Price rises THIS MUCH above avg_entry → add to short
_DCA_LEVELS_DEFAULT = [2.5, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0]

# Cover targets per DCA depth (deeper = wider target drop needed)
_COVER_TARGETS = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]


# ---------------------------------------------------------------------------
# Cached balance helper — survives transient API errors
# ---------------------------------------------------------------------------
_cached_balance: float = 0.0


def _get_balance_safe(client) -> float:
    global _cached_balance
    try:
        bal = client.get_usdt_balance()
        _cached_balance = bal
        return bal
    except Exception as exc:
        print(f"[Futures] Balance error (using cached ${_cached_balance:.2f}): {exc}")
        return _cached_balance


# ---------------------------------------------------------------------------
# Per-coin short manager
# ---------------------------------------------------------------------------

class CoinShortTrader:
    """
    Manages a single coin's SHORT accumulation lifecycle.

    Philosophy: Short the peak, add on pumps, cover on the crash.
    No forced stop — only cover when price has fallen to profit target
    AND signal confirms the downtrend is continuing.
    """

    def __init__(self, coin: str, client):
        self.coin   = coin
        self.client = client
        self._reset()

    def _reset(self) -> None:
        self.in_trade:      bool        = False
        self.entry_price:   float       = 0.0
        self.avg_entry:     float       = 0.0
        self.total_margin:  float       = 0.0
        self.leverage:      int         = 1
        self.dca_index:     int         = 0
        self.dca_add_times:    List[float] = []
        self.trail_low:        float       = 0.0
        self.has_dca:          bool        = False
        self._last_smc_score:  int         = 0
        self._last_smc_quality:str         = "?"
        self._last_regime:     str         = "?"
        self._smc_cover_pct:   float       = 0.0   # SMC-derived cover target

    @property
    def cover_target(self) -> float:
        """Dynamic cover target: SMC-derived if available, else DCA-depth default."""
        if self._smc_cover_pct > 0:
            return self._smc_cover_pct
        idx = min(self.dca_index, len(_COVER_TARGETS) - 1)
        return _COVER_TARGETS[idx]

    @cover_target.setter
    def cover_target(self, value: float):
        self._smc_cover_pct = value

    # ------------------------------------------------------------------
    # SMC Cover Target (mirror of spot _compute_smc_tp but for SHORTS)
    # ------------------------------------------------------------------

    def _compute_smc_cover(self) -> tuple:
        """
        Compute the optimal COVER price using Smart Money SUPPORT levels.
        This is the mirror of spot's _compute_smc_tp.

        For shorts we want to cover (buy back) at the nearest BULLISH support
        below our entry — where institutions are likely to buy and reverse price.

        Priority:
          1. Nearest unfilled Bullish FVG below entry    → conf=3 (strongest)
          2. Nearest Bullish Order Block below entry      → conf=2
          3. Equal Lows (EQL) below entry                 → conf=2 (liquidity pool)
          4. Major swing low below entry                  → conf=1
          5. Fallback: avg_entry × (1 - cover_target)    → fixed %

        Returns (cover_price, reason_string)
        """
        entry    = self.avg_entry or self.entry_price
        min_pct  = self.cover_target   # minimum % drop needed
        max_cover = entry * (1 - min_pct)  # floor — never cover for less profit

        try:
            klines = self.client.get_klines(self.coin, "4h", limit=100)
            if not klines or len(klines) < 10:
                return max_cover, "fallback(no_data)"

            highs  = [float(k[2]) for k in klines]
            lows   = [float(k[3]) for k in klines]
            opens  = [float(k[1]) for k in klines]
            closes = [float(k[4]) for k in klines]
            price  = closes[-1]

            candidates = []   # (cover_price, reason, confidence)

            # ── 1. Bullish FVGs BELOW entry ──────────────────────────────
            for i in range(2, len(klines)):
                c1_hi = highs[i-2]; c3_lo = lows[i]
                if c1_hi < c3_lo:   # bullish FVG
                    gap_mid = (c1_hi + c3_lo) / 2
                    if gap_mid < max_cover:   # must be below floor
                        filled = any(lows[j] <= c1_hi for j in range(i+1, len(klines)))
                        if not filled:
                            candidates.append((gap_mid, f"BULL_FVG@{gap_mid:,.2f}", 3))

            # ── 2. Bullish Order Blocks BELOW entry ───────────────────────
            for i in range(1, len(klines)-1):
                if closes[i] < opens[i]:   # red candle
                    next_impulse = (closes[i+1] - opens[i+1]) / opens[i+1]
                    if next_impulse >= 0.003:   # followed by strong green
                        ob_mid = (highs[i] + lows[i]) / 2
                        if ob_mid < max_cover:
                            candidates.append((ob_mid, f"BULL_OB@{ob_mid:,.2f}", 2))

            # ── 3. Equal Lows (liquidity cluster) ─────────────────────────
            seen = {}
            for i in range(len(lows)):
                lo = lows[i]
                matched = False
                for pl, (pi, cnt) in list(seen.items()):
                    if abs(lo - pl) / pl < 0.0025:
                        seen[pl] = (i, cnt + 1)
                        if cnt + 1 == 2 and pl < max_cover:
                            candidates.append((pl, f"EQL@{pl:,.2f}", 2))
                        matched = True; break
                if not matched:
                    seen[lo] = (i, 1)

            # ── 4. Major swing lows ────────────────────────────────────────
            lb = 5
            for i in range(lb, len(lows) - lb):
                if lows[i] == min(lows[max(0,i-lb):i+lb+1]):
                    sl = lows[i]
                    if sl < max_cover:
                        move = abs(sl - closes[max(0,i-lb)]) / closes[max(0,i-lb)]
                        if move >= 0.003:
                            candidates.append((sl, f"SWING_LO@{sl:,.2f}", 1))

            if not candidates:
                return max_cover, f"fallback(fixed_{min_pct*100:.0f}pct)"

            # Filter: only BELOW current price and BELOW max_cover
            valid = [(cp, r, c) for cp, r, c in candidates
                     if cp < max_cover and cp < price * 1.005]
            if not valid:
                return max_cover, "fallback(no_valid_below_max)"

            # Sort: highest confidence first, then closest to current price
            valid.sort(key=lambda x: (-x[2], -x[0]))
            best_cp, best_reason, best_conf = valid[0]

            # Add 0.2% buffer above support (cover just before full bounce)
            best_cp_adjusted = best_cp * 1.002

            # Never above max_cover floor
            final_cp = min(best_cp_adjusted, max_cover)

            print(
                f"[Futures/{self.coin}] SMC Cover: ${final_cp:,.4f}"
                f"  reason={best_reason}  conf={best_conf}"
                f"  max_cover=${max_cover:,.4f}"
            )
            return final_cp, best_reason

        except Exception as exc:
            print(f"[Futures/{self.coin}] SMC Cover calc failed: {exc}")
            return max_cover, "fallback(error)"

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------

    def tick(self, signals: dict, portfolio: dict, settings: dict) -> dict:
        trade_start  = int(settings.get("trade_start_level", 3))
        base_alloc   = float(settings.get("start_allocation_pct", 0.005))
        max_dca_24h  = int(settings.get("max_dca_buys_per_24h", 2))
        max_pos      = int(settings.get("max_concurrent_trades", 5))
        reserve_pct  = float(settings.get("usdt_reserve_pct", 0.40))
        max_coin_pct = float(settings.get("max_coin_exposure_pct", 0.40))
        leverage     = max(1, min(
            int(settings.get("futures_leverage", FUTURES_DEFAULT_LEVERAGE)),
            self.client.MAX_LEVERAGE,
        ))
        dca_levels = settings.get("futures_dca_levels", _DCA_LEVELS_DEFAULT)
        if not isinstance(dca_levels, list) or not dca_levels:
            dca_levels = _DCA_LEVELS_DEFAULT
        dca_levels = [float(x) for x in dca_levels]

        # Get mark price
        try:
            price = self.client.get_mark_price(self.coin)
        except Exception as exc:
            print(f"[Futures/{self.coin}] Price error: {exc}")
            return portfolio

        # Parse signals
        coin_sigs = signals.get(self.coin, {})
        long_lvl  = max(
            (v[0] for k, v in coin_sigs.items()
             if not k.startswith("_") and isinstance(v, (list, tuple))),
            default=0,
        )
        short_lvl = max(
            (v[1] for k, v in coin_sigs.items()
             if not k.startswith("_") and isinstance(v, (list, tuple))),
            default=0,
        )
        ind        = coin_sigs.get("_indicators", {})
        rsi_val    = ind.get("rsi", 50.0)
        above_ema  = ind.get("above_ema", True)
        vol_ratio  = ind.get("volume_ratio", 1.0)
        persistent = ind.get("signal_persistent", False)

        # ── Elite v2: read SMC + Regime from shared thinker indicators ─
        smc_score   = int(ind.get("smc_score",    0))
        smc_quality = str(ind.get("smc_quality",  "?"))
        smc_trend   = str(ind.get("smc_trend",    "?"))
        regime_4h   = str(ind.get("regime_4h",    "?"))
        regime_1d   = str(ind.get("regime_1d",    "?"))
        htf_bias    = str(ind.get("htf_bias",     "neutral"))
        stab_mult   = float(ind.get("stab_mult",  1.0))

        # Feed real-time data to dashboard
        if _CON:
            try:
                _con.update_signal(self.coin, long_lvl, short_lvl,
                                   rsi_val, smc_score, smc_quality, smc_trend)
                _con.update_regime(self.coin, regime_4h, htf_bias)
            except Exception:
                pass

        # Institutional diagnostic log
        smc_bar = "[" + "X"*min(smc_score,9) + "."*max(0,9-smc_score) + "]"
        if not self.in_trade:
            print(
                f"[Futures/{self.coin}]"
                f"  S={short_lvl} L={long_lvl}"
                f"  RSI={rsi_val:.1f}"
                f"  SMC={smc_score}/9{smc_bar}Q={smc_quality}"
                f"  1D={regime_1d} 4H={regime_4h} bias={htf_bias}"
                f"  {'PERSIST' if persistent else 'wait'}"
                f"  ${price:,.2f}"
            )
        else:
            pnl = (self.avg_entry - price) / self.avg_entry * 100
            cover_price = self.avg_entry * (1 - self.cover_target)
            print(
                f"[Futures/{self.coin}]"
                f"  IN SHORT  avg=${self.avg_entry:.2f}"
                f"  cur=${price:.2f}  pnl={pnl:+.2f}%"
                f"  DCA#{self.dca_index}  cover=${cover_price:.2f}"
                f"  {self.leverage}x"
            )

        # ── IDLE: entry logic ─────────────────────────────────────────
        if not self.in_trade:
            signal_ok = short_lvl >= trade_start and long_lvl == 0
            rsi_ok    = rsi_val > 65.0   # overbought entry gate

            # Count other open futures positions
            fut_state  = load_futures_state()
            open_count = sum(
                1 for c, s in fut_state.items()
                if s.get("in_trade") and c != self.coin
            )

            # Balance / reserve check
            total_bal = _get_balance_safe(self.client)
            deployed  = total_deployed(portfolio)
            if portfolio.get("total_start_balance", 0) == 0:
                portfolio["total_start_balance"] = total_bal + deployed
            avail_pct  = total_bal / max(total_bal + deployed, 1.0)
            reserve_ok = avail_pct > reserve_pct

            # Funding rate check — skip entry if paying too much as short
            funding    = self.client.get_funding_rate(self.coin)
            funding_ok = funding >= -abs(FUTURES_MAX_FUNDING_RATE)
            if not funding_ok:
                try:
                    import pt_telegram as tg
                    tg.notify_funding_warning(self.coin, funding)
                except Exception:
                    pass
                print(
                    f"[Futures/{self.coin}] Funding {funding*100:.4f}%"
                    f" too negative — entry skipped."
                )
                return portfolio

            if not reserve_ok:
                msg = f"Reserve floor hit ({avail_pct*100:.0f}% avail < {reserve_pct*100:.0f}% required)"
                if _CON: _con.log_oc_warning(self.coin, msg)
                else: print(f"[Futures/{self.coin}] {msg}")
                return portfolio

            # ── Elite v2: SMC + Regime + Risk gates ──────────────────
            regime_ok  = True
            smc_ok     = True
            risk_ok    = True
            blockers   = []

            if _ELITE:
                # Regime: TREND_BULL blocks shorts (counter-trend)
                if htf_bias == "bullish" and regime_1d == "TREND_BULL":
                    regime_ok = False
                    blockers.append("HTF_BULLISH")
                # SMC: need minimum bearish structure
                smc_ok = smc_score >= 2 or not ind
                if not smc_ok:
                    blockers.append(f"SMC={smc_score}<2")
                if smc_quality == "C" and smc_score < 4:
                    smc_ok = False
                    blockers.append("QUALITY=C")
                # Risk circuit breakers
                try:
                    rs = _risk_engine.get_risk_status()
                    if rs.get("paused"):
                        risk_ok = False
                        blockers.append("RISK_PAUSED")
                except Exception:
                    pass

            mandatory_ok  = signal_ok and long_lvl == 0 and risk_ok
            optional_score = sum([rsi_ok, persistent, regime_ok, smc_ok,
                                   open_count < max_pos])
            optional_ok   = optional_score >= 4

            if blockers:
                print(f"[Futures/{self.coin}] blocked: {', '.join(blockers)}"
                      f"  optional={optional_score}/5")

            if not (mandatory_ok and optional_ok):
                return portfolio

            # ── Elite v2: Dynamic risk sizing (leverage-adjusted) ─────
            coin_dep = portfolio.get("deployed", {}).get(self.coin, 0.0)
            max_usdt = (total_bal + deployed) * max_coin_pct
            base_usdt = total_bal * base_alloc

            if _ELITE:
                try:
                    is_ideal = (htf_bias == "bearish" and regime_4h in ("TREND_BEAR","RANGE"))
                    fut_regime = "IDEAL_SHORT" if is_ideal else (
                        "SHORT_RANGE" if "RANGE" in regime_4h else "UNKNOWN")
                    confidence = min(smc_score / 9.0, 1.0)
                    risk_result = _risk_engine.compute_position_size(
                        balance=total_bal,
                        entry_price=price,
                        stop_price=price * 1.05,
                        confidence=confidence,
                        regime=fut_regime,
                        coin=self.coin,
                    )
                    if risk_result.get("blocked"):
                        print(f"[Futures/{self.coin}] Risk: {risk_result['reason']}")
                        return portfolio
                    # Divide by leverage — we deploy margin not notional
                    usdt = max(5.0, min(
                        risk_result["usdt_size"] / max(leverage, 1),
                        max_usdt - coin_dep))
                except Exception as _re:
                    print(f"[Futures/{self.coin}] Risk sizing error: {_re}")
                    usdt = min(base_usdt, max_usdt - coin_dep)
            else:
                usdt = min(base_usdt, max_usdt - coin_dep)

            if coin_dep >= max_usdt:
                print(f"[Futures/{self.coin}] Exposure cap — skip.")
                return portfolio

            if usdt < 1.0:
                print(f"[Futures/{self.coin}] Size too small (${usdt:.2f}) — skip.")
                return portfolio

            # Compute SMC cover target before opening
            smc_cover, smc_cover_reason = self._compute_smc_cover()

            # Open short
            _entry_msg = (f"SHORT {self.coin} @ ${price:,.2f}"
                          f"  S={short_lvl} RSI={rsi_val:.1f}"
                          f"  SMC={smc_score}/9 Q={smc_quality}"
                          f"  ${usdt:.2f}x{leverage}"
                          f"  cover=${smc_cover:,.2f}")
            print(f"[Futures/{self.coin}] {_entry_msg}")
            if _CON: _con.log_entry(_entry_msg)
            try:
                self.client.open_short(self.coin, usdt, leverage)
            except Exception as exc:
                print(f"[Futures/{self.coin}] SHORT ENTRY failed: {exc}")
                return portfolio

            # Pull actual entry price from position
            pos = self.client.get_position(self.coin)
            actual_entry = pos["entry_price"] if pos else price

            self.in_trade      = True
            self.entry_price   = actual_entry
            self.avg_entry     = actual_entry
            self.total_margin  = usdt
            self.leverage      = leverage
            self.trail_low     = price
            self._last_smc_score   = smc_score
            self._last_smc_quality = smc_quality
            self._last_regime      = regime_4h
            # Override cover target with SMC-derived level
            if smc_cover < actual_entry:
                smc_pct = (actual_entry - smc_cover) / actual_entry
                if smc_pct > self.cover_target:
                    self.cover_target = smc_pct
                    print(f"[Futures/{self.coin}] SMC cover: "
                          f"{smc_pct*100:.2f}% ({smc_cover_reason})")

            portfolio.setdefault("deployed", {})[self.coin] = (
                portfolio["deployed"].get(self.coin, 0.0) + usdt
            )

            append_futures_history({
                "ts": time.time(), "coin": self.coin,
                "action": "SHORT", "tag": "ENTRY",
                "price": actual_entry, "usdt": usdt,
                "short_lvl": short_lvl, "rsi": rsi_val,
                "leverage": leverage,
            })
            try:
                import pt_telegram as tg
                tg.notify_short_entry(
                    self.coin, actual_entry, usdt,
                    short_lvl, rsi_val,
                    _get_balance_safe(self.client),
                    leverage,
                )
            except Exception:
                pass
            return portfolio

        # ── IN TRADE ─────────────────────────────────────────────────

        # P&L: positive when price has dropped below avg_entry
        pct_profit  = (self.avg_entry - price) / self.avg_entry * 100
        # How much price has pumped against our short
        pct_against = (price - self.avg_entry) / self.avg_entry * 100

        # 1. DCA: add to short when price pumps against us
        if self.dca_index < len(dca_levels):
            threshold = float(dca_levels[self.dca_index])
            cutoff    = time.time() - 86_400
            self.dca_add_times = [t for t in self.dca_add_times if t > cutoff]

            if pct_against >= threshold and len(self.dca_add_times) < max_dca_24h:
                # Safety: liquidation distance check before adding
                if not self.client.is_safe_to_add(self.coin, FUTURES_LIQ_WARNING_PCT):
                    pos = self.client.get_position(self.coin)
                    liq_price = pos["liquidation_price"] if pos else 0
                    dist = self.client.compute_liquidation_distance(self.coin) or 0
                    try:
                        import pt_telegram as tg
                        tg.notify_liquidation_warning(self.coin, dist, liq_price)
                    except Exception:
                        pass
                    print(
                        f"[Futures/{self.coin}] Liquidation too close"
                        f" ({dist:.1f}%) — DCA blocked."
                    )
                    return portfolio

                multiplier  = DCA_ALLOC_MULTIPLIERS[
                    min(self.dca_index + 1, len(DCA_ALLOC_MULTIPLIERS) - 1)
                ]
                total_bal   = _get_balance_safe(self.client)
                usdt        = total_bal * float(settings.get("start_allocation_pct", 0.005)) * multiplier

                coin_dep = portfolio.get("deployed", {}).get(self.coin, 0.0)
                max_usdt = (total_bal + total_deployed(portfolio)) * max_coin_pct
                if coin_dep + usdt > max_usdt:
                    usdt = max(0.0, max_usdt - coin_dep)

                if usdt >= 1.0:
                    _dca_msg = (f"SHORT DCA#{self.dca_index+1}"
                              f"  pumped={pct_against:.2f}%  x{multiplier}  ${usdt:.2f}")
                    if _CON: _con.log(_dca_msg, "warn")
                    else: print(f"[Futures/{self.coin}] {_dca_msg}")
                    try:
                        self.client.add_short(self.coin, usdt, self.leverage)
                        self.dca_add_times.append(time.time())
                        self.dca_index    += 1
                        self.has_dca       = True
                        self.total_margin += usdt

                        portfolio.setdefault("deployed", {})[self.coin] = (
                            portfolio["deployed"].get(self.coin, 0.0) + usdt
                        )

                        # Update avg_entry from actual position
                        pos = self.client.get_position(self.coin)
                        if pos:
                            self.avg_entry = pos["entry_price"]

                        append_futures_history({
                            "ts": time.time(), "coin": self.coin,
                            "action": "SHORT", "tag": "DCA",
                            "price": price, "avg_entry": self.avg_entry,
                            "usdt": usdt, "dca_index": self.dca_index,
                            "pnl_pct": pct_profit, "multiplier": multiplier,
                        })
                        try:
                            import pt_telegram as tg
                            tg.notify_short_dca(
                                self.coin, self.dca_index, price, usdt,
                                self.avg_entry, pct_against,
                                _get_balance_safe(self.client),
                                portfolio["deployed"].get(self.coin, 0.0),
                                self.leverage,
                            )
                        except Exception:
                            pass
                    except Exception as exc:
                        print(f"[Futures/{self.coin}] SHORT DCA failed: {exc}")

        # 1b. SMC cover realignment (80% of way to target = recompute)
        if self.in_trade:
            cur_cover = self.avg_entry * (1 - self.cover_target)
            progress  = (self.avg_entry - price) / max(self.avg_entry - cur_cover, 0.001)
            if progress >= 0.80:
                new_cp, new_reason = self._compute_smc_cover()
                if new_cp > cur_cover * 1.005 and new_cp < self.avg_entry:
                    new_pct = (self.avg_entry - new_cp) / self.avg_entry
                    if new_pct < self.cover_target:
                        print(f"[Futures/{self.coin}] COVER TIGHTEN: "
                              f"{self.cover_target*100:.2f}% -> {new_pct*100:.2f}%"
                              f"  ({new_reason})")
                        self.cover_target = new_pct

        # 2. Cover check: price has fallen to target
        cover_price = self.avg_entry * (1 - self.cover_target)
        if price <= cover_price:
            # Only cover when no bullish reversal signal
            if long_lvl > 0:
                print(
                    f"[Futures/{self.coin}] Price below cover but"
                    f" LONG={long_lvl} signal — holding, possible reversal."
                )
                return portfolio

            # Execute cover (close short)
            profit_usdt = self.total_margin * (pct_profit / 100) * self.leverage
            _cover_msg  = (f"COVER {self.coin} @ ${price:,.2f}"
                           f"  pnl={pct_profit:.2f}%  profit=${profit_usdt:.2f}")
            print(f"[Futures/{self.coin}] {_cover_msg}")
            if _CON: _con.log_trade(_cover_msg)
            try:
                self.client.close_short(self.coin)
            except Exception as exc:
                print(f"[Futures/{self.coin}] Cover order failed: {exc}")
                return portfolio

            append_futures_history({
                "ts": time.time(), "coin": self.coin,
                "action": "COVER", "tag": "TARGET",
                "price": price, "avg_entry": self.avg_entry,
                "usdt": self.total_margin, "dca_index": self.dca_index,
                "pnl_pct": pct_profit, "profit_usdt": profit_usdt,
                "leverage": self.leverage,
            })
            try:
                import pt_telegram as tg
                tg.notify_short_cover(
                    self.coin, price, self.avg_entry,
                    pct_profit, profit_usdt, self.dca_index,
                )
            except Exception:
                pass

            portfolio.setdefault("deployed", {})[self.coin] = 0.0

            # ── Elite v2: record in performance + risk engines ────────
            if _ELITE:
                try:
                    won = profit_usdt > 0
                    regime_tag = getattr(self, "_last_regime", "?")[:2]
                    qual_tag   = getattr(self, "_last_smc_quality", "?")
                    setup_tags = [f"R:{regime_tag}", f"Q:{qual_tag}", "short"]
                    _perf_engine.record_outcome(
                        setup_tags=setup_tags, won=won,
                        smc_score=float(getattr(self, "_last_smc_score", 0)),
                        coin=self.coin,
                    )
                    _risk_engine.record_trade_result(
                        coin=self.coin, setup_tags=setup_tags,
                        smc_score=getattr(self, "_last_smc_score", 0),
                        entry=self.avg_entry, exit_price=price,
                        usdt_spent=self.total_margin, won=won,
                    )
                    if _CON:
                        _con.add_pnl(profit_usdt)
                        _con.log_trade(
                            f"COVER {self.coin} @ ${price:,.2f}"
                            f"  pnl={pct_profit:.2f}%  ${profit_usdt:+.2f}")
                except Exception as _pe:
                    print(f"[Futures/{self.coin}] Elite record: {_pe}")

            self._reset()

        return portfolio

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "in_trade":     self.in_trade,
            "entry_price":  self.entry_price,
            "avg_entry":    self.avg_entry,
            "total_margin": self.total_margin,
            "leverage":     self.leverage,
            "dca_index":    self.dca_index,
            "dca_add_times": self.dca_add_times,
            "trail_low":    self.trail_low,
            "has_dca":      self.has_dca,
        }

    def from_dict(self, d: dict) -> None:
        self.in_trade     = d.get("in_trade",     False)
        self.entry_price  = d.get("entry_price",  0.0)
        self.avg_entry    = d.get("avg_entry",     0.0)
        self.total_margin = d.get("total_margin",  0.0)
        self.leverage     = d.get("leverage",      1)
        self.dca_index    = d.get("dca_index",     0)
        self.dca_add_times = d.get("dca_add_times", [])
        self.trail_low    = d.get("trail_low",     0.0)
        self.has_dca      = d.get("has_dca",       False)


# ---------------------------------------------------------------------------
# Wait for thinker
# ---------------------------------------------------------------------------

def _wait_for_thinker(timeout: int = 300) -> bool:
    print("[Futures] Waiting for pt_thinker ...")
    if _CON: _con.set_engine_status("WAITING")
    deadline = time.time() + timeout
    while time.time() < deadline:
        if read_runner_ready().get("ready"):
            print("[Futures] Thinker ready - starting futures loop.")
            if _CON: _con.set_thinker_ready(True)
            return True
        time.sleep(3)
    print("[Futures] Thinker timeout - starting anyway.")
    return False


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(client) -> None:
    _wait_for_thinker()

    settings  = load_settings()
    coins     = coin_list(settings)
    traders:  Dict[str, CoinShortTrader] = {c: CoinShortTrader(c, client) for c in coins}
    portfolio = load_futures_portfolio()

    # Restore saved state
    saved = load_futures_state()
    for coin, t in traders.items():
        if coin in saved:
            t.from_dict(saved[coin])
            if t.in_trade:
                print(
                    f"[Futures/{coin}] Resumed"
                    f"  avg=${t.avg_entry:.4f}"
                    f"  DCA#{t.dca_index}"
                    f"  cover={t.cover_target*100:.1f}%"
                )

    print(f"[Futures] Live. Monitoring: {', '.join(coins)}")
    if _CON:
        _con.update_coins(coins)
        _con.set_thinker_ready(True)
        _con.set_engine_status("RUNNING")
        _con.log(f"Futures live. Monitoring: {', '.join(coins)}", "ok")
        _con.start_dashboard()

    try:
        import pt_telegram as tg
        tg.send(
            f"📉 <b>PowerTrader FUTURES started</b>\n"
            f"Monitoring: {', '.join(coins)}\n"
            f"Strategy: Short accumulation"
        )
    except Exception:
        pass

    while True:
        signals  = read_signals()
        settings = load_settings()
        coins    = coin_list(settings)

        for coin in coins:
            if coin not in traders:
                traders[coin] = CoinShortTrader(coin, client)

        for coin in coins:
            portfolio = traders[coin].tick(signals, portfolio, settings)

        # Update dashboard
        if _CON:
            try:
                dep = sum(v for v in portfolio.get("deployed", {}).values() if v > 0)
                try:  free = next(iter(traders.values())).client.get_usdt_balance()
                except Exception: free = 0.0
                _con.update_balance(free, dep)
                _con.update_coins(coins)
                for c, t in traders.items():
                    if t.in_trade and t.avg_entry > 0:
                        try: px = t.client.get_mark_price(c)
                        except Exception: px = t.avg_entry
                        pnl = (t.avg_entry - px) / t.avg_entry * 100  # shorts: profit when price drops
                        _con.update_position(c, True, t.avg_entry, pnl, t.dca_index)
                    else:
                        _con.update_position(c, False)
            except Exception:
                pass

        save_futures_state({c: traders[c].to_dict() for c in traders})
        save_futures_portfolio(portfolio)
        time.sleep(FUTURES_POLL_SECONDS)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _slot    = os.environ.get("PT_CRED_SLOT", None)
    _testnet = os.environ.get("PT_TESTNET", "0") == "1"

    _api_key    = os.environ.get("PT_BINANCE_API_KEY",    "")
    _api_secret = os.environ.get("PT_BINANCE_API_SECRET", "")

    if not _api_key or not _api_secret:
        from pt_credentials import load_credentials
        # Try the exact slot first, then fall back through all known slots
        _loaded = False
        _slots_to_try = [_slot] if _slot else []
        _slots_to_try += ["futures_demo", "futures_live", "spot_live", "spot_demo", None]
        for _try in _slots_to_try:
            try:
                _api_key, _api_secret = load_credentials(BASE_DIR, slot=_try)
                if _api_key and _api_secret:
                    if _try != _slot:
                        print(f"[Futures] Loaded credentials from fallback slot [{_try}]")
                    _loaded = True
                    break
            except RuntimeError:
                continue
        if not _loaded:
            print("[Futures] ERROR: No credentials found in any slot.")
            print("[Futures] Open pt_hub.py → Settings → API Setup")
            raise SystemExit(1)

    from pt_binance_futures import BinanceFuturesClient
    _client = BinanceFuturesClient(_api_key, _api_secret, testnet=_testnet)
    del _api_key, _api_secret
    print(f"[Futures] slot={_slot}  testnet={_testnet}")
    run(_client)
