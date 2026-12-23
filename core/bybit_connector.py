"""
Bybit Connector - використовує офіційну бібліотеку pybit
"""

import os
import time
from typing import Optional, Dict, Any, List
from pybit.unified_trading import HTTP
from pybit.exceptions import InvalidRequestError

from config.bot_settings import BYBIT_API_KEY, BYBIT_API_SECRET, BYBIT_CONFIG


class BybitConnector:
    """Клієнт для роботи з Bybit API через pybit"""
    
    def __init__(self):
        self.api_key = BYBIT_API_KEY
        self.api_secret = BYBIT_API_SECRET
        self.testnet = BYBIT_CONFIG.get('testnet', False)
        self.recv_window = BYBIT_CONFIG.get('recv_window', 20000)
        
        # Створити сесію
        self.session = self._create_session()
        
        # Cache for the list of available USDT-perp symbols on Bybit Futures.
        # Used by the Top-100 OB radar to filter out coins that aren't
        # tradeable here (since the Binance-side scan returns symbols that
        # may not exist on Bybit). The list changes only when new perps are
        # listed/delisted (rare — maybe once per day at most), so we cache
        # for 5 minutes to avoid hammering the API on every UI poll.
        self._perp_symbols_cache: Optional[set] = None
        self._perp_symbols_cached_at: float = 0.0

        # Last order-placement error (retCode/retMsg or exception text). Set by
        # place_order on failure, read by callers so the UI can show the REAL
        # exchange reason ("Qty invalid", "insufficient balance", ...) instead
        # of a generic "order failed". Cleared on the next successful order.
        self._last_order_error: Optional[str] = None
    
    @classmethod
    def for_keys(cls, api_key: str, api_secret: str) -> 'BybitConnector':
        """🔐 Окремий конектор на ключах КОНКРЕТНОГО КОРИСТУВАЧА (вимога 24.11:
        ключі адміністратора = ключі бота, ключі користувача — лише для нього).
        Не синглтон, не читає ключів бота і ніколи їх не перечитує
        (`reload_keys` на такому екземплярі нічого не робить)."""
        obj = cls.__new__(cls)
        obj.api_key = (api_key or '').strip()
        obj.api_secret = (api_secret or '').strip()
        obj.testnet = BYBIT_CONFIG.get('testnet', False)
        obj.recv_window = BYBIT_CONFIG.get('recv_window', 20000)
        obj._owner = 'user'
        obj.session = obj._create_session()
        obj._perp_symbols_cache = None
        obj._perp_symbols_cached_at = 0.0
        obj._last_order_error = None
        return obj

    def reload_keys(self) -> bool:
        """Re-read API keys from config (after UI save) and rebuild HTTP session.
        
        Called from `/api/credentials/save` and related endpoints when the
        user updates keys via the UI. Avoids a full service restart —
        the new session is wired up immediately, all subsequent private
        API calls use the new credentials.
        
        Returns True if keys were loaded (have non-empty values), False
        if the resolver returned empty (public-only mode). The caller
        decides whether to surface that as an error in the UI response.
        """
        if getattr(self, '_owner', 'bot') == 'user':
            # 🔐 конектор користувача НІКОЛИ не підхоплює ключі бота
            return bool(self.api_key and self.api_secret)
        from config.bot_settings import get_bybit_keys, reload_bybit_keys
        # Refresh module-level constants too (in case other code reads them)
        reload_bybit_keys()
        k, s = get_bybit_keys()
        self.api_key = k
        self.api_secret = s
        # Rebuild session with new keys (or as public-only if cleared)
        self.session = self._create_session()
        # Invalidate any cached state that depended on auth (Bybit's
        # perpetual symbols list is public, so it survives a key change.)
        return bool(self.api_key and self.api_secret)
    
    def _create_session(self) -> HTTP:
        """Створити HTTP сесію pybit"""
        if self.api_key and self.api_secret:
            return HTTP(
                testnet=self.testnet,
                api_key=self.api_key,
                api_secret=self.api_secret,
                recv_window=self.recv_window
            )
        else:
            # Public API only (без ключів)
            return HTTP(testnet=self.testnet)
    
    def _safe_float(self, value, default: float = 0.0) -> float:
        """Безпечне перетворення в float"""
        try:
            return float(value) if value else default
        except (ValueError, TypeError):
            return default
    
    @staticmethod
    def _opt_float(value):
        """float або None, якщо поля немає / порожнє (на відміну від _safe_float,
        який підставляє 0 і так ховає «біржа не віддала»)."""
        if value is None or value == '':
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    def _handle_response(self, response: Dict) -> Optional[Dict]:
        """Обробка відповіді API"""
        if response.get('retCode') == 0:
            return response.get('result')
        else:
            print(f"[BYBIT ERROR] Code: {response.get('retCode')}, Msg: {response.get('retMsg')}")
            return None
    
    # ===== PUBLIC API =====
    
    def get_tickers(self, category: str = "linear") -> List[Dict]:
        """Отримати всі тікери"""
        try:
            print(f"[BYBIT] Calling get_tickers(category={category})...")
            response = self.session.get_tickers(category=category)
            result = self._handle_response(response)
            tickers = result.get('list', []) if result else []
            print(f"[BYBIT] get_tickers returned {len(tickers)} tickers")
            return tickers
        except Exception as e:
            print(f"[BYBIT] get_tickers error: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def get_perpetual_symbols(self, force_refresh: bool = False) -> set:
        """Get the set of available USDT-perpetual symbols on Bybit Futures.
        
        Returns a set of symbol strings (e.g. {'BTCUSDT', 'ETHUSDT', ...}).
        Cached for 5 minutes — perpetual listings change rarely (a handful
        of new symbols per day at most) and the Top-100 radar polls this
        on every UI render. Without caching we'd hit the Bybit ticker API
        many times per minute.
        
        Filters: only USDT-margined perps. Returns ONLY the symbol field;
        other ticker data (price, volume) isn't relevant for the
        availability check.
        
        force_refresh=True bypasses the cache, useful when the user
        explicitly hits a "refresh symbol list" button. Default cached
        path is what the per-render filter calls.
        
        On API failure, returns the last cached set (even if stale) — and
        if there's no cache yet, returns an empty set. The empty set
        causes the UI filter to gracefully NOT filter (treat all symbols
        as available) rather than blank the table.
        """
        now = time.time()
        cache_age = now - self._perp_symbols_cached_at
        if (not force_refresh
                and self._perp_symbols_cache is not None
                and cache_age < 300):  # 5-minute cache
            return self._perp_symbols_cache
        try:
            tickers = self.get_tickers(category='linear')
            # Filter to USDT-perps and dedupe via set comprehension. We
            # check both .endswith('USDT') AND the contract type isn't
            # "InverseFutures" — but Bybit's `linear` category by name
            # only returns USDT/USDC perps, so endswith is sufficient.
            symbols = {t.get('symbol', '') for t in tickers
                       if t.get('symbol', '').endswith('USDT')}
            symbols.discard('')  # remove empty if any malformed entries
            if symbols:
                self._perp_symbols_cache = symbols
                self._perp_symbols_cached_at = now
                return symbols
            # Empty result — keep stale cache if we have one
            return self._perp_symbols_cache or set()
        except Exception as e:
            print(f"[BYBIT] get_perpetual_symbols error: {e}")
            return self._perp_symbols_cache or set()
    
    def get_ticker(self, symbol: str, category: str = "linear") -> Optional[Dict]:
        """Отримати тікер для одного символу"""
        try:
            response = self.session.get_tickers(category=category, symbol=symbol)
            result = self._handle_response(response)
            if result and result.get('list'):
                return result['list'][0]
            return None
        except Exception as e:
            print(f"[BYBIT] get_ticker error: {e}")
            return None
    
    def get_price(self, symbol: str) -> float:
        """Отримати поточну ціну"""
        ticker = self.get_ticker(symbol)
        if ticker:
            return self._safe_float(ticker.get('lastPrice'))
        return 0.0
    
    def get_klines(self, symbol: str, interval: str = "60", limit: int = 1000) -> List[Dict]:
        """
        Отримати свічки (klines)
        interval: 1, 3, 5, 15, 30, 60, 120, 240, 360, 720, D, W, M
        """
        try:
            response = self.session.get_kline(
                category="linear",
                symbol=symbol,
                interval=interval,
                limit=limit
            )
            result = self._handle_response(response)
            if result and result.get('list'):
                # Bybit повертає у зворотному порядку, конвертуємо
                klines = []
                for k in reversed(result['list']):
                    klines.append({
                        'timestamp': int(k[0]),
                        'open': self._safe_float(k[1]),
                        'high': self._safe_float(k[2]),
                        'low': self._safe_float(k[3]),
                        'close': self._safe_float(k[4]),
                        'volume': self._safe_float(k[5]),
                        'turnover': self._safe_float(k[6]) if len(k) > 6 else 0
                    })
                return klines
            return []
        except Exception as e:
            print(f"[BYBIT] get_klines error for {symbol}: {e}")
            return []
    
    def get_orderbook(self, symbol: str, limit: int = 25) -> Optional[Dict]:
        """Отримати orderbook"""
        try:
            response = self.session.get_orderbook(
                category="linear",
                symbol=symbol,
                limit=limit
            )
            result = self._handle_response(response)
            return result
        except Exception as e:
            print(f"[BYBIT] get_orderbook error: {e}")
            return None
    
    def get_instrument_info(self, symbol: str) -> Optional[Dict]:
        """Отримати інформацію про інструмент"""
        try:
            response = self.session.get_instruments_info(
                category="linear",
                symbol=symbol
            )
            result = self._handle_response(response)
            if result and result.get('list'):
                return result['list'][0]
            return None
        except Exception as e:
            print(f"[BYBIT] get_instrument_info error: {e}")
            return None
    
    def get_lot_size(self, symbol: str) -> Optional[Dict]:
        """Return the lot-size constraints for a symbol so order qty can be
        rounded to a valid value before placing an order. Without this,
        symbols with coarse qtyStep (e.g. ENAUSDT requires integer qty)
        reject orders with 'Qty invalid' (ErrCode 10001).
        
        Returns dict { qty_step, min_qty, max_qty } as floats, or None.
        
        Cached per-symbol — instrument specs don't change intraday, so we
        avoid an API round-trip on every order.
        """
        if not hasattr(self, '_lot_size_cache'):
            self._lot_size_cache = {}
        if symbol in self._lot_size_cache:
            return self._lot_size_cache[symbol]
        
        info = self.get_instrument_info(symbol)
        if not info:
            return None
        lsf = info.get('lotSizeFilter') or {}
        try:
            lot = {
                'qty_step': float(lsf.get('qtyStep', 0) or 0),
                'min_qty': float(lsf.get('minOrderQty', 0) or 0),
                'max_qty': float(lsf.get('maxOrderQty', 0) or 0),
                # 14.12: мінімальна вартість ордера (Bybit linear — 5 USDT)
                'min_notional': float(lsf.get('minNotionalValue', 0) or 0),
            }
        except (TypeError, ValueError):
            return None
        # Only cache valid results
        if lot['qty_step'] > 0:
            self._lot_size_cache[symbol] = lot
        return lot
    
    def get_funding_rate(self, symbol: str) -> Optional[Dict]:
        """Отримати funding rate"""
        try:
            response = self.session.get_tickers(
                category="linear",
                symbol=symbol
            )
            result = self._handle_response(response)
            if result and result.get('list'):
                ticker = result['list'][0]
                return {
                    'symbol': symbol,
                    'funding_rate': self._safe_float(ticker.get('fundingRate')),
                    'next_funding_time': ticker.get('nextFundingTime')
                }
            return None
        except Exception as e:
            print(f"[BYBIT] get_funding_rate error: {e}")
            return None
    
    def get_open_interest(self, symbol: str, interval: str = "1h", limit: int = 50) -> List[Dict]:
        """Отримати історію open interest"""
        try:
            response = self.session.get_open_interest(
                category="linear",
                symbol=symbol,
                intervalTime=interval,
                limit=limit
            )
            result = self._handle_response(response)
            if result and result.get('list'):
                return [
                    {
                        'timestamp': int(item['timestamp']),
                        'open_interest': self._safe_float(item['openInterest'])
                    }
                    for item in result['list']
                ]
            return []
        except Exception as e:
            print(f"[BYBIT] get_open_interest error: {e}")
            return []
    
    # ===== PRIVATE API =====
    
    def get_wallet_balance(self) -> float:
        """Отримати баланс USDT"""
        if not self.api_key:
            return 0.0
        
        try:
            response = self.session.get_wallet_balance(accountType="UNIFIED")
            result = self._handle_response(response)
            if result and result.get('list'):
                for acc in result['list']:
                    for coin in acc.get('coin', []):
                        if coin['coin'] == 'USDT':
                            return self._safe_float(coin.get('walletBalance'))
            return 0.0
        except Exception as e:
            print(f"[BYBIT] get_wallet_balance error: {e}")
            return 0.0
    
    def get_wallet_info(self) -> Optional[Dict]:
        """💰 Баланс USDT на UNIFIED-рахунку: walletBalance (реалізований),
        equity (з нереалізованим PnL), unrealisedPnl, доступно до виводу.
        None — ключа немає або біржа не відповіла (НЕ нуль: «не знаємо» ≠ «$0»)."""
        if not self.api_key:
            return None
        try:
            response = self.session.get_wallet_balance(accountType="UNIFIED")
            result = self._handle_response(response)
            for acc in (result or {}).get('list') or []:
                for coin in acc.get('coin', []):
                    if coin.get('coin') == 'USDT':
                        f = self._safe_float
                        return {
                            'wallet': f(coin.get('walletBalance')),
                            'equity': f(coin.get('equity')),
                            'upnl': f(coin.get('unrealisedPnl')),
                            'available': f(coin.get('availableToWithdraw')),
                            # 📈 23.12: ДОСТУПНО ДЛЯ НОВИХ УГОД — рівень акаунта UTA
                            # (уже за вирахуванням маржі відкритих позицій і заявок);
                            # 'available' (до виводу) для торгової панелі не годиться.
                            'avail_margin': (f(acc.get('totalAvailableBalance'))
                                             if acc.get('totalAvailableBalance') not in (None, '') else None),
                            'im_used': (f(acc.get('totalInitialMargin'))
                                        if acc.get('totalInitialMargin') not in (None, '') else None),
                        }
            return None
        except Exception as e:
            print(f"[BYBIT] get_wallet_info error: {e}")
            return None

    def get_positions(self, symbol: str = None) -> List[Dict]:
        """Безпечний варіант: повертає список або [] при будь-якій помилці.
        Зберігає старий контракт для всіх існуючих викликачів."""
        try:
            positions, _ok = self.get_positions_checked(symbol)
            return positions
        except Exception:
            return []

    def get_positions_checked(self, symbol: str = None):
        """Отримати ВСІ відкриті позиції (з пагінацією) + прапор успіху.

        Повертає (positions, ok). ok=False означає, що відповідь біржі
        була помилковою/частковою — у цьому випадку reconcile НЕ має
        нічого закривати (інакше фантомні external_close).

        Bybit V5 /position/list з settleCoin=USDT повертає максимум ~20
        позицій на сторінку без явного limit, і до 200 з limit=200; якщо
        позицій більше — їх треба добирати по nextPageCursor. Без
        пагінації reconcile бачив лише першу сторінку і вважав решту
        живих позицій "закритими ззовні".
        """
        if not self.api_key:
            return [], True  # порожньо, але це не помилка

        all_positions = []
        cursor = None
        pages = 0
        MAX_PAGES = 10  # 10 × 200 = 2000 позицій — з величезним запасом
        while pages < MAX_PAGES:
            params = {"category": "linear", "settleCoin": "USDT",
                      "limit": 200}
            if symbol:
                params["symbol"] = symbol
            if cursor:
                params["cursor"] = cursor

            response = self.session.get_positions(**params)
            result = self._handle_response(response)
            if result is None:
                # API error already logged by _handle_response.
                return all_positions, False

            for pos in (result.get('list') or []):
                size = self._safe_float(pos.get('size'))
                if size > 0:
                    all_positions.append({
                        'symbol': pos.get('symbol'),
                        'side': pos.get('side'),
                        'size': size,
                        'entry_price': self._safe_float(pos.get('avgPrice')),
                        'mark_price': self._safe_float(pos.get('markPrice')),
                        'unrealized_pnl': self._safe_float(pos.get('unrealisedPnl')),
                        'leverage': self._safe_float(pos.get('leverage')),
                        'position_value': self._safe_float(pos.get('positionValue')),
                        'liq_price': self._safe_float(pos.get('liqPrice')),
                        'take_profit': self._safe_float(pos.get('takeProfit')),
                        'stop_loss': self._safe_float(pos.get('stopLoss'))
                    })

            cursor = result.get('nextPageCursor') or ''
            pages += 1
            if not cursor:
                break
        return all_positions, True
    
    def place_order(
        self,
        symbol: str,
        side: str,  # "Buy" or "Sell"
        qty: float,
        order_type: str = "Market",
        price: float = None,
        stop_loss: float = None,
        take_profit: float = None,
        reduce_only: bool = False
    ) -> Optional[Dict]:
        """Розмістити ордер"""
        if not self.api_key:
            print("[BYBIT] No API key - cannot place order")
            return None
        
        try:
            params = {
                "category": "linear",
                "symbol": symbol,
                "side": side,
                "orderType": order_type,
                "qty": str(qty),
                "reduceOnly": reduce_only
            }
            
            if order_type == "Limit" and price:
                params["price"] = str(price)
            
            if stop_loss:
                params["stopLoss"] = str(stop_loss)
            
            if take_profit:
                params["takeProfit"] = str(take_profit)
            
            response = self.session.place_order(**params)
            ret_code = response.get('retCode')
            if ret_code == 0:
                result = response.get('result') or {}
                self._last_order_error = None
                return {
                    'order_id': result.get('orderId'),
                    'symbol': symbol,
                    'side': side,
                    'qty': qty,
                    'order_type': order_type
                }
            # Capture the exchange's real rejection reason so the caller can
            # show it to the user instead of a generic failure.
            msg = f"Bybit {ret_code}: {response.get('retMsg')}"
            print(f"[BYBIT ERROR] place_order rejected — {msg}")
            self._last_order_error = msg
            return None
        except InvalidRequestError as e:
            print(f"[BYBIT] Invalid request: {e}")
            self._last_order_error = f"Invalid request: {e}"
            return None
        except Exception as e:
            print(f"[BYBIT] place_order error: {e}")
            self._last_order_error = str(e)
            return None
    
    def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Скасувати ордер"""
        if not self.api_key:
            return False
        
        try:
            response = self.session.cancel_order(
                category="linear",
                symbol=symbol,
                orderId=order_id
            )
            return response.get('retCode') == 0
        except Exception as e:
            print(f"[BYBIT] cancel_order error: {e}")
            return False
    
    def set_leverage(self, symbol: str, leverage: int) -> bool:
        """Встановити leverage"""
        if not self.api_key:
            return False
        
        try:
            response = self.session.set_leverage(
                category="linear",
                symbol=symbol,
                buyLeverage=str(leverage),
                sellLeverage=str(leverage)
            )
            # 110043 = leverage not modified (вже такий)
            return response.get('retCode') in [0, 110043]
        except Exception as e:
            print(f"[BYBIT] set_leverage error: {e}")
            return False
    
    def set_trading_stop(
        self,
        symbol: str,
        stop_loss: float = None,
        take_profit: float = None,
        trailing_stop: float = None,
        position_idx: int = 0
    ) -> bool:
        """Встановити SL/TP/Trailing"""
        if not self.api_key:
            return False
        
        try:
            params = {
                "category": "linear",
                "symbol": symbol,
                "positionIdx": position_idx
            }
            
            # ⚠️ SL: нуль — теж змістовне значення («скасувати стоп» на Bybit),
            # тому `is not None`, як і для TP нижче.
            if stop_loss is not None:
                params["stopLoss"] = str(stop_loss)
            # ⚠️ TP: НУЛЬ — ЗМІСТОВНЕ значення. Bybit трактує `takeProfit="0"`
            # як СКАСУВАТИ тейк-профіт, тож перевірка мусить бути `is not None`.
            # Раніше стояло `if take_profit:` — нуль мовчки ковтався, і
            # скасувати біржовий TP було ФІЗИЧНО НЕМОЖЛИВО: той, що поставлено
            # при відкритті, лишався на біржі назавжди, хоч би що робив
            # оператор у боті. Виклики з `take_profit=None` (усі наявні)
            # поводяться РІВНО як раніше.
            if take_profit is not None:
                params["takeProfit"] = str(take_profit)
            if trailing_stop:
                params["trailingStop"] = str(trailing_stop)
            
            response = self.session.set_trading_stop(**params)
            return response.get('retCode') == 0
        except Exception as e:
            print(f"[BYBIT] set_trading_stop error: {e}")
            return False
    
    def close_position(self, symbol: str, side: str, qty: float) -> Optional[Dict]:
        """Закрити позицію"""
        # Для закриття позиції потрібно виставити протилежний ордер
        close_side = "Sell" if side == "Buy" else "Buy"
        return self.place_order(
            symbol=symbol,
            side=close_side,
            qty=qty,
            order_type="Market",
            reduce_only=True
        )

    def get_closed_pnl(self, symbol: str, limit: int = 5) -> List[Dict]:
        """Отримати реальні записи закритого PnL із Bybit (/v5/position/closed-pnl).

        Повертає фактичні дані біржі по щойно закритих позиціях: середню ціну
        входу/виходу, realized PnL (вже з урахуванням комісій), кількість.
        Найновіший запис — перший у списку. Використовується після закриття,
        щоб переписати наш приблизний розрахунок справжніми цифрами біржі.

        Кожен елемент:
          {'symbol', 'side', 'qty', 'avg_entry_price', 'avg_exit_price',
           'closed_pnl', 'order_id', 'created_time' (ms), 'updated_time' (ms)}

        Повертає [] при відсутності ключа/помилці — викликач має зберегти
        власний розрахунок як фолбек, а не показувати порожнечу.
        """
        if not self.api_key:
            return []
        try:
            response = self.session.get_closed_pnl(
                category="linear", symbol=symbol, limit=max(1, min(100, int(limit))))
            result = self._handle_response(response)
            if result is None:
                return []
            return [self._closed_rec(r) for r in (result.get('list') or [])]
        except Exception as e:
            print(f"[BYBIT] get_closed_pnl error for {symbol}: {e}")
            return []

    def _closed_rec(self, r: Dict) -> Dict:
        """Один запис Bybit closed-pnl → наш словник (ЄДИНЕ місце розбору)."""
        return {
            'symbol': r.get('symbol'),
            # Bybit side тут — напрямок ОРДЕРА ЗАКРИТТЯ (протилежний
            # до напрямку позиції): Buy = закриття SHORT, Sell = закриття LONG.
            'side': r.get('side'),
            'qty': self._safe_float(r.get('qty')),
            'avg_entry_price': self._safe_float(r.get('avgEntryPrice')),
            'avg_exit_price': self._safe_float(r.get('avgExitPrice')),
            'closed_pnl': self._safe_float(r.get('closedPnl')),
            # Факт біржі: вартість входу/виходу, комісії, плече.
            # Поля, яких біржа не віддала, лишаються None (не 0) —
            # «невідомо» не можна показувати як «нуль комісії».
            'cum_entry_value': self._opt_float(r.get('cumEntryValue')),
            'cum_exit_value': self._opt_float(r.get('cumExitValue')),
            'open_fee': self._opt_float(r.get('openFee')),
            'close_fee': self._opt_float(r.get('closeFee')),
            'leverage': self._opt_float(r.get('leverage')),
            'fill_count': self._opt_float(r.get('fillCount')),
            'order_id': r.get('orderId'),
            'created_time': int(r.get('createdTime') or 0),
            'updated_time': int(r.get('updatedTime') or 0),
        }

    CLOSED_RANGE_WINDOW_SEC = 7 * 86400   # ліміт Bybit на одне вікно startTime..endTime
    CLOSED_RANGE_MAX_PAGES = 10           # ×100 записів на вікно

    def get_closed_pnl_range(self, start_s: float, end_s: float):
        """🏦 УСІ записи closed-pnl рахунку (усі монети) за [start_s, end_s).
        Вікна по 7 діб (ліміт Bybit) × сторінки по 100 (cursor).
        → (записи, None) або ([], причина). Без ключа / помилка — причина."""
        if not self.api_key:
            return [], 'немає API-ключа'
        out, seen = [], set()
        try:
            t = float(start_s)
            end = float(end_s)
            while t < end:
                w_end = min(end, t + self.CLOSED_RANGE_WINDOW_SEC)
                cursor = None
                for _ in range(self.CLOSED_RANGE_MAX_PAGES):
                    kw = dict(category='linear', startTime=int(t * 1000),
                              endTime=int(w_end * 1000) - 1, limit=100)
                    if cursor:
                        kw['cursor'] = cursor
                    result = self._handle_response(self.session.get_closed_pnl(**kw))
                    if result is None:
                        return [], 'біржа не віддала closed-pnl'
                    for r in (result.get('list') or []):
                        rec = self._closed_rec(r)
                        k = (rec['order_id'], rec['updated_time'], rec['symbol'])
                        if k not in seen:
                            seen.add(k)
                            out.append(rec)
                    cursor = result.get('nextPageCursor') or None
                    if not cursor or not (result.get('list') or []):
                        break
                t = w_end
            return out, None
        except Exception as e:
            return [], f'помилка closed-pnl: {e}'[:160]


# ===== Singleton =====
_connector: Optional[BybitConnector] = None

def get_connector() -> BybitConnector:
    """Отримати singleton instance"""
    global _connector
    if _connector is None:
        _connector = BybitConnector()
    return _connector
