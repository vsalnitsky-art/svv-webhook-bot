"""
Flask Web Application - Sleeper OB Bot Dashboard
Main web server with routes and templates
"""

import os
from datetime import datetime, timedelta
from flask import Flask, render_template, jsonify, request, redirect, url_for, Response
from functools import wraps

# Add parent to path for imports
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.bot_settings import DEFAULT_SETTINGS, ExecutionMode
from storage.db_operations import get_db
from storage.db_models import init_db


# ── СЛУЖБОВІ таблиці (логи / снапшоти / liquidation & heatmap кеші) — те, що
# роздуває БД. (col, kind): 'dt' DateTime | 'sec' epoch-сек | 'ms' epoch-мс.
# СЛУЖБОВІ (append-growing, derived/logs/snapshots) tables pruned by age. Every
# table here has a time column (col, kind): kind 'dt'=DateTime, 'sec'=epoch s,
# 'ms'=epoch ms. Strategy DATA tables (trades / trade_archive) are NEVER here.
_SERVICE_TABLES_TIME = {
    'sob_event_logs': ('timestamp', 'dt'),
    # 🎯 «Готовність» per-decision log — append-grows per engine tick; a service
    # log, safe to prune. Included so both manual «Службові» cleanup AND the
    # DB-autoclean loop keep it bounded automatically (keep_days).
    'sob_readiness_log': ('timestamp', 'dt'),
    'sob_liquidation_buckets': ('last_updated_ts', 'sec'),
    'sob_liquidation_oi_snapshots': ('ts', 'sec'),
    'sob_liquidation_events': ('ts', 'sec'),
    'sob_liq_heatmap_profiles': ('ts', 'dt'),
    'sob_top100_ob_snapshots': ('created_at_t', 'ms'),
    'sob_top100_ob_history': ('created_at', 'dt'),
    'volumized_radar_snapshots': ('scan_time', 'dt'),
    # ➕ detected Order Blocks — append-grows per scan (created_at). The scheduler
    # deletes >7d, but include it here so DB-autoclean prunes it too (keep_days).
    'sob_order_blocks': ('created_at', 'dt'),
}


# 🔬 ДОСЛІДЖЕННЯ (датасет для навчання бота) — НЕ службові: автоочистка їх НЕ
# чіпає, чистити лише вручну на «🗄️ Database Administration» (16.11).
_RESEARCH_TABLES_TIME = {
    'sob_vol_anomaly': ('ts', 'sec'),
    'sob_trade_research': ('closed_at', 'sec'),
    'sob_ai_episode': ('ended_at', 'sec'),
    'sob_ai_memory': ('t', 'sec'),
}

# Людські назви таблиць для сторінки адміністрування (одне джерело).
_DB_TABLE_LABELS = {
    'sob_event_logs': 'Лог подій', 'sob_readiness_log': 'Лог «Готовності» (Черга-3)',
    'sob_liquidation_buckets': 'Liquidation-map: кошики', 'sob_liquidation_oi_snapshots': 'Liquidation-map: OI',
    'sob_liquidation_events': 'Liquidation-map: події', 'sob_liq_heatmap_profiles': 'Heatmap профілі',
    'sob_top100_ob_snapshots': 'Top-100 OB знімки', 'sob_top100_ob_history': 'Top-100 OB історія',
    'volumized_radar_snapshots': 'Vol Radar знімки', 'sob_order_blocks': 'Order Blocks (кеш)',
    'sob_vol_anomaly': '⚠ Аномалії обсягу', 'sob_trade_research': '🔬 Дослідження угод',
    'sob_ai_episode': '🤖 Епізоди «Пружини» (ШІ)', 'sob_ai_memory': '🧠 Супер мозок ШІ (пам\'ять)', 'sob_trade_archive': 'Архів угод',
    'sob_trades': 'Угоди', 'sob_bot_settings': 'Налаштування і стан', 'sob_users': 'Користувачі',
    'sob_smc_ob_state': 'Стан OB (SMC)', 'sob_symbol_blacklist': 'Чорний список',
    'sob_sleeper_candidates': 'Sleeper кандидати', 'sob_performance_stats': 'Статистика',
    'volumized_radar_metadata': 'Vol Radar метадані', 'volumized_radar_stats': 'Vol Radar статистика',
}


def _db_table_kind(name):
    """'service' / 'research' / 'data' — ЄДИНЕ правило і для сторінки, і для
    очистки (раніше сторінка вгадувала за підрядком назви й показувала
    `sob_order_blocks` / `sob_readiness_log` «даними», а чистились вони як
    службові)."""
    if name in _SERVICE_TABLES_TIME:
        return 'service'
    if name in _RESEARCH_TABLES_TIME:
        return 'research'
    if any(h in name for h in ('event_log', 'liquidation', 'heatmap', 'snapshot', 'history')):
        return 'service'
    return 'data'


def _db_prune_sql(tbl, col, kind, keep_days, wipe_all=False):
    """SQL видалення рядків, старших за keep_days (або всіх). None — невідомий тип."""
    if wipe_all:
        return f"DELETE FROM {tbl}"
    kd = max(0, min(3650, int(keep_days)))
    if kind == 'dt':
        return f"DELETE FROM {tbl} WHERE {col} < NOW() - INTERVAL '{kd} days'"
    if kind == 'sec':
        return f"DELETE FROM {tbl} WHERE {col} < EXTRACT(EPOCH FROM NOW()) - {kd}*86400"
    if kind == 'ms':
        return f"DELETE FROM {tbl} WHERE {col} < (EXTRACT(EPOCH FROM NOW()) - {kd}*86400)*1000"
    return None


def _db_prune_table(tbl, keep_days=None, wipe_all=False):
    """Почистити ОДНУ таблицю з білого списку (службові + дослідження) у ВЛАСНІЙ
    транзакції. → видалено рядків. Таблиця поза списком → ValueError."""
    spec = _SERVICE_TABLES_TIME.get(tbl) or _RESEARCH_TABLES_TIME.get(tbl)
    if not spec:
        raise ValueError(f'таблицю {tbl} чистити не можна')
    sql = _db_prune_sql(tbl, spec[0], spec[1], 3 if keep_days is None else keep_days, wipe_all)
    if not sql:
        return 0
    from storage.db_models import engine
    from sqlalchemy import text
    with engine.begin() as conn:
        r = conn.execute(text(sql))
        return r.rowcount or 0


def _db_service_cleanup(keep_days=None, wipe_all=False):
    """Delete СЛУЖБОВІ rows older than keep_days (or ALL if wipe_all).
    Returns number of deleted rows. Never touches strategy DATA tables
    (і таблиці ДОСЛІДЖЕННЯ теж — їх чистять лише вручну)."""
    deleted = 0
    try:
        kd = max(0, min(365, int(keep_days if keep_days is not None else 3)))
    except (TypeError, ValueError):
        kd = 3
    # ⚠️ КОЖНА ТАБЛИЦЯ — У СВОЇЙ ТРАНЗАКЦІЇ. Раніше всі DELETE йшли в ОДНІЙ:
    # у Postgres перша ж помилка (таблиці немає / таймаут) переводить
    # транзакцію в «aborted», усі наступні DELETE мовчки падають, а фінальний
    # commit відкочує й те, що встигло видалитись, — тобто одна проблемна
    # таблиця тихо вимикала ВСЮ автоочистку.
    for tbl in _SERVICE_TABLES_TIME:
        try:
            deleted += _db_prune_table(tbl, kd, wipe_all)
        except Exception as _e:
            print(f"[DB cleanup] {tbl} skip: {_e}")
    return deleted


def _db_vacuum_full():
    """Reclaim disk to the OS — PER TABLE, not whole-DB.

    A whole-DB `VACUUM FULL` rewrites every table at once and needs peak free
    space ≈ total live size — which FAILS on a nearly-full disk (DiskFull) even
    when usage is «only» ~60%, because the rewrite copy doesn't fit. Doing it
    table-by-table needs only ONE table's size free at a time, so the big
    СЛУЖБОВІ tables get reclaimed even with tight headroom. A table that still
    can't fit is skipped (logged) instead of aborting the whole run."""
    from storage.db_models import engine
    from sqlalchemy import create_engine, text
    # Biggest space consumers first: the service tables (+ the OB-state cache).
    # ⚠️ `sob_bot_settings`: рядків там мало, але стан FF (щотакту) і знімки
    # VSV-книг (щохвилини) ПЕРЕЗАПИСУЮТЬ великі JSON-блоби — кожен UPDATE лишає
    # мертву версію рядка (TOAST), і без VACUUM таблиця роздувається.
    tables = (list(_SERVICE_TABLES_TIME.keys()) + ['sob_smc_ob_state', 'sob_bot_settings']
              # ⚠ аномалії: наслідки дописуються UPDATE-ами → мертві версії рядків
              + ['sob_vol_anomaly'])
    ve = create_engine(engine.url, isolation_level='AUTOCOMMIT')
    ok, failed = 0, 0
    try:
        with ve.connect() as c:
            for tbl in tables:
                try:
                    c.execute(text(f"VACUUM FULL ANALYZE {tbl}"))
                    ok += 1
                except Exception as _e:
                    failed += 1
                    print(f"[DB vacuum] {tbl} skip (no room / error): {_e}")
            # Refresh planner stats even for tables we couldn't rewrite (cheap).
            try:
                c.execute(text("ANALYZE"))
            except Exception:
                pass
    finally:
        ve.dispose()
    print(f"[DB vacuum] per-table VACUUM FULL done: {ok} reclaimed, {failed} skipped")


def _db_autoclean_loop():
    """Periodic auto-cleanup of СЛУЖБОВІ data + optional VACUUM FULL, gated by
    DB settings. Checks hourly; runs when interval elapsed since last run."""
    import time as _t
    _t.sleep(150)   # let the app finish booting
    while True:
        try:
            db = get_db()
            enabled = str(db.get_setting('db_autoclean_enabled', 'true')).lower() in ('true', '1')
            if enabled:
                interval_days = float(db.get_setting('db_autoclean_interval_days', 1) or 1)
                keep_days = int(db.get_setting('db_autoclean_keep_days', 3) or 3)
                do_vac = str(db.get_setting('db_autoclean_vacuum', 'true')).lower() in ('true', '1')
                last = float(db.get_setting('db_autoclean_last_ts', 0) or 0)
                now = _t.time()
                if (now - last) >= interval_days * 86400:
                    n = _db_service_cleanup(keep_days=keep_days)
                    print(f"[DB autoclean] removed {n} service rows (keep {keep_days}d)")
                    if do_vac:
                        try:
                            _db_vacuum_full()
                            print("[DB autoclean] VACUUM FULL done")
                        except Exception as _e:
                            print(f"[DB autoclean] vacuum error: {_e}")
                    db.set_setting('db_autoclean_last_ts', str(now))
        except Exception as e:
            print(f"[DB autoclean] loop error: {e}")
        _t.sleep(3600)   # re-check hourly


def create_app():
    """Create and configure Flask application"""
    # 🧠 02.01.2027: версія алгоритму ШІ ставиться ДО будь-якого імпорту ШІ —
    # «Алгоритм 1.0» = заморожені модулі detection/ai_v1/ під звичайними іменами.
    try:
        from detection import ai_algo as _aia
        try:
            _aia_db = get_db()
        except Exception:
            _aia_db = None             # БД ще немає → дефолт «1.0»
        _aia_act, _aia_note = _aia.install(_aia.read(_aia_db))
        print(f"[APP] 🧠 ШІ: {_aia.LABELS.get(_aia_act, _aia_act)}" + (f" ({_aia_note})" if _aia_note else ''))
        if _aia_act == '1.0':
            try:                       # 02.01: методи ШІ Trade Manager — теж «1.0»
                import detection.trade_manager as _aia_tm
                print(f"[APP] 🧠 ШІ 1.0: методів Trade Manager заморожено — {_aia.patch_tm(_aia_tm)}")
            except Exception as _aia_e:
                print(f"[APP] ⚠️ ШІ 1.0: методи Trade Manager не заморожено: {_aia_e}")
    except Exception as e:
        print(f"[APP] ai_algo install failed: {e}")
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'templates'),
        static_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static')
    )
    
    app.secret_key = os.getenv('FLASK_SECRET_KEY', 'sleeper-ob-bot-secret-key-change-me')

    # Публічна версія клієнта + заборона кешування HTML. Реєструється до auth-gate.
    from web.versioning import register_versioning
    register_versioning(app)

    # ── CORS for the read-only info site ──────────────────────────────────
    # The separate informational dashboard (infosite/) lives on another origin
    # and only ever READS data via GET /api/*. Allow cross-origin reads for the
    # API namespace so the browser doesn't block those fetches. This adds
    # response headers only — it does NOT change any bot logic, and we keep it
    # to safe methods (GET/HEAD/OPTIONS) so it can't enable cross-site writes.
    @app.after_request
    def _add_cors_headers(resp):
        try:
            from web.http_common import apply_cors_headers
            apply_cors_headers(resp, request.path, request.method)
        except Exception:
            pass
        return resp

    # Answer CORS preflight (OPTIONS) for the API so cross-origin reads with a
    # custom X-API-Key header aren't blocked by the browser.
    @app.route('/api/<path:_any>', methods=['OPTIONS'])
    def _api_cors_preflight(_any):
        return ('', 204)

    # Context processor for templates
    @app.context_processor
    def inject_now():
        return {'now': datetime.utcnow()}
    
    # Initialize database
    init_db()
    
    # Register routes
    register_routes(app)
    # 👤 Інфосайт: особистий watchlist користувача + легкі дані з памʼяті сканера.
    try:
        from web.info_portal import register_info_portal
        register_info_portal(app)
    except Exception as _e:
        print(f"[INFO] info portal routes not registered: {_e}")
    # 🤖 Торгівля з особистого кабінету + ключі біржі (24.11, лише адмін).
    try:
        from web.user_trading import register_user_trading
        register_user_trading(app)
    except Exception as _e:
        print(f"[INFO] user trading routes not registered: {_e}")

    # ── Authentication & access control ──────────────────────────────────
    # Gate the ENTIRE app behind login (nothing reachable unauthenticated);
    # new accounts need email confirmation AND admin approval; non-admins are
    # read-only; first admin from ADMIN_EMAIL env. Must be installed AFTER the
    # routes so its before_request gate covers them.
    try:
        from web.auth import init_auth
        init_auth(app)
        print("[APP] 🔐 Auth & access control installed.")
    except Exception as e:
        print(f"[APP] ⚠ Auth install FAILED: {e}")
        raise

    # Register diagnostic blueprint
    from web.diagnostic import diagnostic_bp
    app.register_blueprint(diagnostic_bp)
    
    # Binance connectivity test SKIPPED on startup. The deploy IP is routinely
    # rate-limited/banned by Binance (HTTP 418 / code -1003), and this blocking
    # test (test_connection + get_tickers) only delayed boot for no benefit —
    # the app uses Bybit as the live data source. The Binance connector still
    # works on-demand elsewhere if/when Binance becomes reachable.
    print("[APP] Binance startup connectivity test skipped (Bybit is the live source)")
    
    # Test Bybit API connectivity on startup (для торгівлі)
    try:
        print("[APP] Testing Bybit API connectivity...")
        from core.bybit_connector import get_connector
        connector = get_connector()
        tickers = connector.get_tickers()
        if tickers:
            print(f"[APP] ✓ Bybit Public API working: {len(tickers)} tickers available")
        else:
            print("[APP] ⚠ Bybit API returned empty tickers list")
        
        # Private API check happens in CTR Trade Executor init
        # (it calls session directly to properly detect 401)
        if connector.api_key:
            print(f"[APP]   Bybit API key configured — auth will be tested by Trade Executor")
        else:
            print(f"[APP] ⚠ Bybit API keys not configured — trading disabled")
    except Exception as e:
        print(f"[APP] ✗ Bybit API test failed: {e}")
    
    # Start background scheduler (if enabled)
    enable_scheduler = os.getenv('ENABLE_SCHEDULER', 'true').lower() in ('true', '1', 'yes')
    if enable_scheduler:
        try:
            from scheduler.background_jobs import get_scheduler
            scheduler = get_scheduler()
            if not scheduler.is_running:
                scheduler.start()
                print("[APP] Background scheduler started automatically")
        except Exception as e:
            print(f"[APP] Failed to start scheduler: {e}")
    
    # Auto-start CTR Scanner + Liquidity Map. Runs in a BACKGROUND THREAD kicked
    # off on the first request (see _kick_bootstrap below) — NOT inline — so the
    # worker answers immediately and Render's port probe never blocks on the
    # ~12 daemons booting.
    _auto_started = {'ctr': False, 'liq': False, 'funding': False, 'volflow': False, 'coinflow': False, 'exitmon': False, 'whales': False, 'smc': False, 'tm': False, 'top100ob': False, 'liqmap': False, 'apihealth': False, 'dbautoclean': False}

    def _bootstrap_daemons():
        # 🪶 LEAN_MODE (за замовч. УВІМКНЕНО): пропускаємо СТАРІ демони, які НЕ
        # потрібні для FF/Smart Money і лише їдять RAM у воркері (перевірено —
        # fuel_filter/trade_manager/smc_scanner їх не викликають). Живлять старі
        # сторінки (Dashboard/Tickr/старий сигнальний рушій). Повернути будь-який
        # — env LEAN_MODE=0. Позначаємо як «вже стартовані», тож блоки нижче
        # просто пропускаються.
        _lean = os.getenv('LEAN_MODE', '1').lower() not in ('0', 'false', 'no', 'off')
        if _lean:
            for _k in ('exitmon', 'coinflow', 'orderbook', 'apihealth', 'tickr_opp', 'liqsig'):
                _auto_started[_k] = True
            print("[APP] 🪶 LEAN_MODE=on: пропущено старі демони — exit_monitor, "
                  "coin_flow, orderbook, api_health, tickr_opp, liqmap_signal "
                  "(повернути: LEAN_MODE=0)")

        # Volume Flow — always start
        if not _auto_started['volflow']:
            _auto_started['volflow'] = True
            try:
                from detection.volume_flow import init_volume_flow
                vf_tg = None
                try:
                    from alerts.telegram_notifier import get_notifier
                    vf_tg = get_notifier()
                except:
                    pass
                vf = init_volume_flow(db=get_db(), notifier=vf_tg)
                vf.start()
            except Exception as e:
                print(f"[APP] Failed to start Volume Flow: {e}")
        
        # API Health monitor — always start (lightweight, 6 checks / 2 min)
        if not _auto_started['apihealth']:
            _auto_started['apihealth'] = True
            try:
                from detection.api_health import init_api_health_monitor
                init_api_health_monitor().start()
            except Exception as e:
                print(f"[APP] Failed to start API Health monitor: {e}")

        # DB auto-clean loop — always start (no-op unless enabled in settings)
        if not _auto_started['dbautoclean']:
            _auto_started['dbautoclean'] = True
            try:
                import threading as _th
                _th.Thread(target=_db_autoclean_loop, daemon=True,
                           name='db-autoclean').start()
                print("[APP] DB auto-clean loop started")
            except Exception as e:
                print(f"[APP] Failed to start DB auto-clean loop: {e}")
        
        # Liquidity Map
        if not _auto_started['liq']:
            _auto_started['liq'] = True
            try:
                from detection.liquidity_map import init_liquidity_map
                liq = init_liquidity_map(db=get_db())
                liq.start()
            except Exception as e:
                print(f"[APP] Failed to start Liquidity Map: {e}")
        
        # === DEPRECATED — REST-based HeatmapCollector ===
        # Replaced by WebSocket-based OrderBookCollector below. The REST
        # collector was hitting Binance HTTP 418 (datacenter IP blocked)
        # constantly — see logs like "[HEATMAP] BTCUSDT: HTTP 418" — so
        # it was useless. We leave the DB table and its endpoints alone
        # for now (no code depends on them); the worker just stays off.
        # Re-enable here only if Binance unblocks Render IPs OR a proxy
        # is introduced.
        # if not _auto_started.get('heatmap'):
        #     _auto_started['heatmap'] = True
        #     try:
        #         from detection.heatmap_collector import init_heatmap_collector
        #         hm = init_heatmap_collector(db=get_db())
        #         hm.start()
        #     except Exception as e:
        #         print(f"[APP] Failed to start Heatmap Collector: {e}")
        
        # OrderBook Collector — WebSocket-based per-symbol depth20 stream.
        # Lazy: only opens WS connections when the UI requests a symbol.
        # We start the manager itself at boot so the cleanup thread runs;
        # actual subscriptions are demand-driven.
        if not _auto_started.get('orderbook'):
            _auto_started['orderbook'] = True
            try:
                from detection.orderbook_collector import get_orderbook_collector
                obc = get_orderbook_collector()
                obc.start()
            except Exception as e:
                print(f"[APP] Failed to start OrderBook Collector: {e}")
        
        # Funding Rate Monitor
        if not _auto_started['funding']:
            _auto_started['funding'] = True
            try:
                from detection.funding_monitor import init_funding_monitor
                from core.bybit_connector import get_connector
                bybit = get_connector()
                tg = None
                try:
                    from alerts.telegram_notifier import get_notifier
                    tg = get_notifier()
                except:
                    pass
                fm = init_funding_monitor(bybit_connector=bybit, db=get_db(), notifier=tg)
                fm.start()
            except Exception as e:
                print(f"[APP] Failed to start Funding Monitor: {e}")
        
        # Coin Flow Scanner (depends on Funding Monitor)
        if not _auto_started['coinflow']:
            _auto_started['coinflow'] = True
            try:
                from detection.funding_monitor import get_funding_monitor
                from detection.coin_flow import init_coin_flow
                from detection.signal_validator import init_validator
                fm = get_funding_monitor()
                cf_tg = None
                try:
                    from alerts.telegram_notifier import get_notifier
                    cf_tg = get_notifier()
                except:
                    pass
                cf = init_coin_flow(funding_monitor=fm, notifier=cf_tg)
                cf.start()
                # Signal Validator (no thread, on-demand)
                init_validator(db=get_db(), notifier=cf_tg)
            except Exception as e:
                print(f"[APP] Failed to start Coin Flow: {e}")
        
        # Position Exit Monitor
        if not _auto_started['exitmon']:
            _auto_started['exitmon'] = True
            try:
                from detection.exit_monitor import init_exit_monitor
                from core.bybit_connector import get_connector
                em_tg = None
                try:
                    from alerts.telegram_notifier import get_notifier
                    em_tg = get_notifier()
                except:
                    pass
                bybit = get_connector()
                em = init_exit_monitor(db=get_db(), notifier=em_tg, bybit_connector=bybit)
                em.start()
            except Exception as e:
                print(f"[APP] Failed to start Exit Monitor: {e}")
        
        # Whale Tape — DISABLED (Full Analytics suspended)
        # Market Analytics (Heatmap + Volume Profile + Whale Tape) is stopped.
        # To re-enable, uncomment the block below.
        # if not _auto_started['whales']:
        #     _auto_started['whales'] = True
        #     try:
        #         from detection.whale_tape import init_whale_tape
        #         wt = init_whale_tape(db=get_db())
        #         wt.start()
        #     except Exception as e:
        #         print(f"[APP] Failed to start Whale Tape: {e}")
        _auto_started['whales'] = True  # mark as handled so block is skipped
        
        # Smart Money Scanner
        if not _auto_started['smc']:
            _auto_started['smc'] = True
            try:
                # Initialize forecast engine first — SMC scanner uses it during scans
                from detection.forecast_engine import init_forecast_engine
                init_forecast_engine()
                
                # Momentum Strength module — feeds the Pine-equivalent
                # momStrengthRaw filter into CTR signal evaluation. Without
                # this, calc_ctr falls back to raw STC crossovers and shows
                # signals that wouldn't fire in TradingView.
                try:
                    from detection.market_data import get_market_data
                    from detection.momentum_strength import init_momentum_strength
                    init_momentum_strength(get_market_data())
                except Exception as ms_err:
                    print(f"[APP] MomentumStrength init warning: {ms_err}")
                
                from detection.smc_scanner import init_smc_scanner
                smc_tg = None
                try:
                    from alerts.telegram_notifier import get_notifier
                    smc_tg = get_notifier()
                except:
                    pass
                smc = init_smc_scanner(db=get_db(), notifier=smc_tg)
                smc.start()
            except Exception as e:
                print(f"[APP] Failed to start SMC Scanner: {e}")
        
        # Trade Manager (manages real Bybit positions from SMC signals)
        # Always init so settings/state can be read; actual trading gated by
        # the settings.enabled toggle (default OFF for safety).
        if not _auto_started['tm']:
            _auto_started['tm'] = True
            try:
                from detection.trade_manager import init_trade_manager
                from detection.smc_scanner import get_smc_scanner
                from core.bybit_connector import get_connector
                tm_tg = None
                try:
                    from alerts.telegram_notifier import get_notifier
                    tm_tg = get_notifier()
                except:
                    pass
                tm = init_trade_manager(
                    db=get_db(),
                    notifier=tm_tg,
                    bybit=get_connector(),
                    scanner=get_smc_scanner(),
                )
                tm.start()
            except Exception as e:
                print(f"[APP] Failed to start Trade Manager: {e}")
        
        if not _auto_started.get('autogate'):
            _auto_started['autogate'] = True
            try:
                from detection.auto_gate import init_auto_gate
                from detection.trade_manager import get_trade_manager
                # compute_bias is a module-level fn in this file; bind db at call
                init_auto_gate(
                    db=get_db(),
                    compute_bias=lambda sym, wl: compute_bias(get_db(), sym, wl),
                    get_trade_manager=get_trade_manager,
                )
            except Exception as e:
                print(f"[APP] Failed to start Auto-gate: {e}")

        if not _auto_started.get('dir_alert'):
            _auto_started['dir_alert'] = True
            try:
                from detection.dir_alert import init_dir_alert
                init_dir_alert(db=get_db())
            except Exception as e:
                print(f"[APP] Failed to start Dir-alert: {e}")

        if not _auto_started.get('fuel_filter'):
            _auto_started['fuel_filter'] = True
            try:
                from detection.fuel_filter import init_fuel_filter
                from detection.trade_manager import get_trade_manager
                def _fuel_watchlist():
                    # Use SMC watchlist (main watchlist), not legacy ctr_watchlist
                    from detection.smc_scanner import get_smc_scanner
                    smc = get_smc_scanner()
                    if smc:
                        return [s.upper() for s in smc.get_watchlist()]
                    return []
                init_fuel_filter(
                    db=get_db(),
                    get_trade_manager=get_trade_manager,
                    get_watchlist=_fuel_watchlist,
                )
            except Exception as e:
                print(f"[APP] Failed to start Fuel Filter: {e}")

        if not _auto_started.get('poc_setup'):
            _auto_started['poc_setup'] = True
            try:
                from detection.poc_setup import init_poc_setup
                from detection.trade_manager import get_trade_manager
                def _poc_watchlist():
                    from detection.smc_scanner import get_smc_scanner
                    smc = get_smc_scanner()
                    if smc:
                        return [s.upper() for s in smc.get_watchlist()]
                    return []
                init_poc_setup(
                    db=get_db(),
                    get_watchlist=_poc_watchlist,
                    get_trade_manager=get_trade_manager,
                )
            except Exception as e:
                print(f"[APP] Failed to start POC-setup: {e}")

        if not _auto_started.get('liq_hunter'):
            _auto_started['liq_hunter'] = True
            try:
                # 💧 Сканер ліквідності — власний рушій під банером
                # 🧮 VSV-монітора. Дефолт OFF, тож піднімається лише коли
                # користувач сам його увімкнув (стан читається з БД).
                from detection.liq_hunter import init_liq_hunter
                def _lh_watchlist():
                    from detection.smc_scanner import get_smc_scanner
                    smc = get_smc_scanner()
                    return [s.upper() for s in smc.get_watchlist()] if smc else []
                init_liq_hunter(db=get_db(), get_watchlist=_lh_watchlist)
            except Exception as e:
                print(f"[APP] Failed to start Liquidity hunter: {e}")

        if not _auto_started.get('sbr'):
            _auto_started['sbr'] = True
            try:
                # 🔔 Рушій сигналів Session Band Reversal 1H/4H (вимога 29.10):
                # свій потік, бари тягне одразу після закриття бару, шле в тему
                # «🔔 Сигнали» монети, відмічені кнопкою 🔔 у WATCHLIST.
                from detection.sbr_signals import init_sbr_engine
                def _sbr_watchlist():
                    from detection.smc_scanner import get_smc_scanner
                    smc = get_smc_scanner()
                    return [s.upper() for s in smc.get_watchlist()] if smc else []
                init_sbr_engine(db=get_db(), get_watchlist=_sbr_watchlist)
            except Exception as e:
                print(f"[APP] Failed to start SBR engine: {e}")

        if not _auto_started.get('vol_anomaly'):
            _auto_started['vol_anomaly'] = True
            try:
                # ⚠ Аномалії обсягу (16.11): закриття 15m / 1h, монети «🌀 заряджені» обох Пружин +
                # відкритих угод → таблиця sob_vol_anomaly з наслідками (датасет).
                from detection.vol_anomaly import init_vol_anomaly
                init_vol_anomaly(db=get_db())
            except Exception as e:
                print(f"[APP] Failed to start Volume anomaly monitor: {e}")

        if not _auto_started.get('quasimodo'):
            _auto_started['quasimodo'] = True
            try:
                # 🔱 Quasimodo (07.12): QM-патерн на монетах WATCHLIST + обох Пружин,
                # етапи зародження → сигнал, тіньова статистика, пам'ять супер мозку.
                from detection.quasimodo import init_qm_engine
                init_qm_engine(db=get_db())
            except Exception as e:
                print(f"[APP] Failed to start Quasimodo engine: {e}")

        if not _auto_started.get('ai_engine'):
            _auto_started['ai_engine'] = True
            try:
                # 🤖 ШІ (17.11): епізоди заряджених монет обох «Пружин» + «Сигнали
                # ШІ» (тумблер сканера ai_signal_enabled, деф. ВИМК).
                from detection.ai_signals import init_ai_engine
                init_ai_engine(db=get_db())
            except Exception as e:
                print(f"[APP] Failed to start AI engine: {e}")

        if not _auto_started.get('funding_watch'):
            _auto_started['funding_watch'] = True
            try:
                # 💰 «Funding — Моніторинг дисбалансу» (22.12, ЗАМІЩУЄ «Funding —
                # Пружина»): монети 💰 Funding Rate Scanner ведемо до завершення
                # сценарію (WATCH → НАКОПИЧЕННЯ → ПЕРЕД-СИГНАЛ → ВХІД → ВИХІД).
                from detection.funding_watch import init_funding_watch
                init_funding_watch(db=get_db())
            except Exception as e:
                print(f"[APP] Failed to start Funding Watch: {e}")

        if not _auto_started.get('pump_radar'):
            _auto_started['pump_radar'] = True
            try:
                # 🎢 Фаза імпульсу (23.12): етапи перед пампом → старт → памп → виснаження → розворот
                from detection.pump_phase import init_pump_radar
                init_pump_radar(db=get_db())
            except Exception as e:
                print(f"[APP] Failed to start Pump Radar: {e}")

        if not _auto_started.get('hist_collect'):
            _auto_started['hist_collect'] = True
            try:
                # 📥 Історичний збір (29.12): незавершений збір продовжується сам.
                from detection.hist_collect import init_hist_collector
                init_hist_collector()
            except Exception as e:
                print(f"[APP] Failed to start hist collector: {e}")

        if not _auto_started.get('spring_scan'):
            _auto_started['spring_scan'] = True
            try:
                # 🔭 Пружина — скан біржі (09.11): автоскан + перерахунок заряду
                # монет таблиці на закритті 1h-бару + попередження TG по SBR.
                from detection.spring_scan import init_spring_scan, init_spring_wl_scan
                init_spring_scan(db=get_db(), start_loop=True)
                # 🌀 Пружина WATCHLIST — ручний скан + автоскан (11.11).
                init_spring_wl_scan(db=get_db(), start_loop=True)
            except Exception as e:
                print(f"[APP] Failed to start Spring Scan: {e}")

        if not _auto_started.get('spring_break'):
            _auto_started['spring_break'] = True
            try:
                # 🚀 Пробій із накопичення (29.12): тестові угоди на монетах Пружин.
                from detection.spring_break import init_spring_break
                init_spring_break(db=get_db(), start_loop=True)
            except Exception as e:
                print(f"[APP] Failed to start Spring Break: {e}")

        if not _auto_started.get('user_tm'):
            _auto_started['user_tm'] = True
            try:
                # 👤 Особисті Trade Manager користувачів (24.11) — дзеркало бота,
                # кожен зі своїми ключами, угодами й логом.
                from detection import user_tm
                user_tm.boot()
            except Exception as e:
                print(f"[APP] Failed to start user Trade Managers: {e}")

        if not _auto_started.get('tickr_opp'):
            _auto_started['tickr_opp'] = True
            try:
                from detection.tickr_opportunity_daemon import init_opp_daemon
                from detection import tickr_core
                from detection.smc_scanner import get_smc_scanner
                raw_base = get_db().get_setting('tickr_opp_oi_baseline', '')
                init_opp_daemon(
                    db=get_db(),
                    scan_fn=lambda params, oi: tickr_core.opportunity_scan(
                        'bybit', params=params, oi_baseline=oi),
                    oi_snapshot_fn=lambda: tickr_core.opportunity_oi_snapshot('bybit'),
                    get_scanner=get_smc_scanner,
                )
            except Exception as e:
                print(f"[APP] Failed to start Opportunity daemon: {e}")
        
        # Liquidation Map daemon — tracks estimated liquidation clusters
        # for BTC + ETH (background) plus any on-demand symbol requested
        # via the dashboard. Tier 2 architecture: Binance/Bybit aggregated
        # OI estimation + Hyperliquid real position overlay.
        #
        # Always auto-starts on boot. User can toggle off at runtime via UI
        # to STOP the daemon, but next deploy/restart it comes back on. This
        # is intentional — the module accumulates data continuously and
        # needs to run unless explicitly disabled in this session.
        if not _auto_started['liqmap']:
            _auto_started['liqmap'] = True
            try:
                db = get_db()
                # Force setting to '1' so UI reflects enabled state too.
                # Daemon is always started regardless of previous setting.
                db.set_setting('liquidation_map_enabled', '1')
                from detection.liquidation_map import init_liquidation_map
                from detection.market_data import get_market_data
                lm = init_liquidation_map(
                    db=db,
                    market_data=get_market_data(),
                )
                lm.start()
                print("[APP] Liquidation Map auto-started (default ON)")
            except Exception as e:
                print(f"[APP] Failed to start Liquidation Map: {e}")
        
        # Liquidity Map Signal Scanner — watchlist-wide composite scoring
        # (forecast + imbalance + liq fuel + squeeze + manipulation) with
        # Telegram alerts. The daemon thread always runs; whether it
        # actually scans is gated by the liqmap_signal_enabled DB setting
        # (default OFF — operator opts in from the dashboard).
        if not _auto_started.get('liqsig'):
            _auto_started['liqsig'] = True
            try:
                from detection.liqmap_signal_scanner import init_liqmap_signal_scanner
                from alerts.telegram_notifier import get_notifier
                init_liqmap_signal_scanner(db=get_db(), notifier=get_notifier())
                print("[APP] Liqmap Signal Scanner thread started "
                      "(scanning gated by liqmap_signal_enabled)")
            except Exception as e:
                print(f"[APP] Failed to start Liqmap Signal Scanner: {e}")
        
        # CTR Scanner — only if auto-start enabled
        if not _auto_started['ctr']:
            _auto_started['ctr'] = True
            try:
                db = get_db()
                if db.get_setting('ctr_auto_start', '0') == '1':
                    import threading
                    def _do_start():
                        import time
                        time.sleep(5)
                        try:
                            from scheduler.ctr_job import start_ctr_job
                            job = start_ctr_job(get_db())
                            if job.is_running():
                                print("[CTR Job] ✅ Auto-started after server restart")
                            else:
                                print("[CTR Job] ⚠️ Auto-start failed — scanner not running")
                        except Exception as e:
                            print(f"[CTR Job] ❌ Auto-start error: {e}")
                            import traceback
                            traceback.print_exc()
                    threading.Thread(target=_do_start, daemon=True).start()
                    print("[APP] CTR Scanner auto-start scheduled (worker process)")
            except Exception as e:
                print(f"[APP] CTR auto-start check failed: {e}")
        
        # TOP-100 4H OB Scanner — Variant B (scheduled scan, informational)
        # Always init the scanner so settings can be read via API. Whether
        # the scheduler thread actually starts is controlled by the
        # `top100_ob_enabled` setting (default OFF — user opts in).
        if not _auto_started['top100ob']:
            _auto_started['top100ob'] = True
            try:
                from detection.top100_ob_scanner import get_top100_ob_scanner
                top100_tg = None
                try:
                    from alerts.telegram_notifier import get_notifier
                    top100_tg = get_notifier()
                except Exception:
                    pass
                scanner = get_top100_ob_scanner(telegram_notifier=top100_tg)
                # Restore persisted settings from DB so user's choices
                # survive worker restart on Render. We mirror only the
                # toggleable bits — schedule/throttle/timeframe stay code
                # constants since they don't need to be user-tunable yet.
                try:
                    db = get_db()
                    enabled = db.get_setting('top100_ob_enabled', '0') == '1'
                    tg_alerts = db.get_setting('top100_ob_telegram', '1') == '1'
                    include_bos = db.get_setting('top100_ob_include_bos', '0') == '1'
                    min_vol_str = db.get_setting('top100_ob_min_vol_usd', '100000000')
                    try:
                        min_vol = float(min_vol_str)
                    except (TypeError, ValueError):
                        min_vol = 100_000_000
                    # New tunables: TF, scan interval, fresh-window, zone
                    # thresholds. All persisted as strings, parsed to the
                    # right type with safe-default fallbacks. Whitelisted
                    # values are also re-validated inside update_settings()
                    # so a corrupt DB row can't poison the scanner state.
                    timeframe = db.get_setting('top100_ob_timeframe', '1h')
                    try:
                        scan_interval_min = int(db.get_setting(
                            'top100_ob_scan_interval_min', '10'))
                    except (TypeError, ValueError):
                        scan_interval_min = 10
                    try:
                        fresh_hours = float(db.get_setting(
                            'top100_ob_fresh_window_hours', '3'))
                    except (TypeError, ValueError):
                        fresh_hours = 3.0
                    try:
                        long_max = float(db.get_setting(
                            'top100_ob_long_max_pct', '20'))
                    except (TypeError, ValueError):
                        long_max = 20.0
                    try:
                        short_min = float(db.get_setting(
                            'top100_ob_short_min_pct', '80'))
                    except (TypeError, ValueError):
                        short_min = 80.0
                    scanner.update_settings(
                        enabled=enabled,
                        telegram_alerts=tg_alerts,
                        include_bos_alerts=include_bos,
                        min_quote_volume_usd=min_vol,
                        timeframe=timeframe,
                        scan_interval_min=scan_interval_min,
                        fresh_window_hours=fresh_hours,
                        long_max_pct=long_max,
                        short_min_pct=short_min,
                    )
                    if enabled:
                        scanner.start()
                        print("[APP] TOP-100 OB Scanner auto-started")
                    else:
                        print("[APP] TOP-100 OB Scanner initialized (disabled by setting)")
                except Exception as e:
                    print(f"[APP] TOP-100 OB Scanner settings restore failed: {e}")
            except Exception as e:
                print(f"[APP] Failed to init TOP-100 OB Scanner: {e}")
        
        # Volumized OB Radar — same auto-start pattern as TOP-100 but a
        # different scanner (Pine Volumized algorithm + P/D zone filter).
        # Settings live as a single JSON blob under 'volumized_radar_settings',
        # loaded inside the singleton constructor — so all we do here is
        # call get_volumized_ob_radar() (constructs + auto-loads) and start
        # the daemon thread if `enabled=True` in those settings.
        _auto_started.setdefault('volradar', False)
        if not _auto_started['volradar']:
            _auto_started['volradar'] = True
            try:
                from detection.volumized_ob_radar import get_volumized_ob_radar
                vol_tg = None
                try:
                    from alerts.telegram_notifier import get_notifier
                    vol_tg = get_notifier()
                except Exception:
                    pass
                radar = get_volumized_ob_radar(telegram_notifier=vol_tg)
                if radar.get_settings().get('enabled'):
                    radar.start()
                    print("[APP] Volumized OB Radar auto-started")
                else:
                    print("[APP] Volumized OB Radar initialized (disabled by setting)")
            except Exception as e:
                print(f"[APP] Failed to init Volumized OB Radar: {e}")

    # Kick the daemon bootstrap ONCE, in a background thread, on the first
    # request. Previously the bootstrap ran inline in a before_request, so the
    # FIRST request (often Render's port probe) paid the full cost of starting
    # ~12 daemons synchronously and could time out. Now the worker answers
    # instantly and the daemons come up shortly after in the background.
    _bootstrap_kicked = {'v': False}

    @app.before_request
    def _kick_bootstrap():
        if _bootstrap_kicked['v']:
            return
        _bootstrap_kicked['v'] = True
        try:
            import threading as _th
            _th.Thread(target=_bootstrap_daemons, daemon=True,
                       name='daemon-bootstrap').start()
        except Exception as e:
            print(f"[APP] daemon bootstrap thread failed: {e}")

    return app


def register_routes(app):
    """Register all web routes"""
    
    @app.route('/')
    def home():
        """Start page → Smart Money Concepts (moved from Dashboard)."""
        return redirect(url_for('smart_money_page'))

    @app.route('/dashboard')
    def index():
        """Main dashboard (now at /dashboard; '/' redirects to Smart Money)."""
        db = get_db()
        
        # Get statistics
        trade_stats = db.get_trade_stats(days=30)
        sleepers = db.get_sleepers()
        open_trades = db.get_open_trades()
        recent_events = db.get_recent_events(limit=20)
        
        # Get settings
        settings = db.get_all_settings()
        execution_mode = settings.get('execution_mode', DEFAULT_SETTINGS['execution_mode'])
        paper_trading = settings.get('paper_trading', DEFAULT_SETTINGS['paper_trading'])
        paper_balance = settings.get('paper_balance', DEFAULT_SETTINGS['paper_balance'])
        
        # Count sleepers by state (sleepers are dicts)
        sleeper_counts = {
            'total': len(sleepers),
            'watching': len([s for s in sleepers if s.get('state') == 'WATCHING']),
            'building': len([s for s in sleepers if s.get('state') == 'BUILDING']),
            'ready': len([s for s in sleepers if s.get('state') == 'READY'])
        }
        
        return render_template('dashboard.html',
            trade_stats=trade_stats,
            sleepers=sleepers[:10],  # Top 10
            sleeper_counts=sleeper_counts,
            open_trades=open_trades,
            recent_events=recent_events,
            execution_mode=execution_mode,
            paper_trading=paper_trading,
            paper_balance=paper_balance,
            now=datetime.utcnow()
        )
    
    @app.route('/sleepers')
    def sleepers_page():
        """Sleeper candidates page"""
        db = get_db()
        sleepers = db.get_sleepers()
        
        # Sort by total_score desc (sleepers are dicts)
        sleepers.sort(key=lambda x: x.get('total_score') or 0, reverse=True)
        
        return render_template('sleepers.html',
            sleepers=sleepers,
            now=datetime.utcnow()
        )
    
    @app.route('/orderblocks')
    def orderblocks_page():
        """Order blocks page"""
        db = get_db()
        
        # Get active OBs
        obs = db.get_orderblocks(status='ACTIVE', limit=50)
        
        return render_template('orderblocks.html',
            orderblocks=obs,
            now=datetime.utcnow()
        )
    
    @app.route('/trades')
    def trades_page():
        """Trade history page"""
        db = get_db()
        
        page = request.args.get('page', 1, type=int)
        per_page = 20
        
        trades = db.get_trades(limit=per_page * page)
        total_trades = len(trades)
        
        # Pagination
        start = (page - 1) * per_page
        end = start + per_page
        trades_page = trades[start:end]
        
        # Stats
        trade_stats = db.get_trade_stats(days=30)
        
        return render_template('trades.html',
            trades=trades_page,
            trade_stats=trade_stats,
            page=page,
            total_pages=(total_trades + per_page - 1) // per_page,
            now=datetime.utcnow()
        )
    
    @app.route('/settings')
    def settings_page():
        """Bot settings page"""
        db = get_db()
        settings = db.get_all_settings()
        
        # Merge with defaults
        for key, value in DEFAULT_SETTINGS.items():
            if key not in settings:
                settings[key] = value
        
        return render_template('settings.html',
            settings=settings,
            execution_modes=[e.value for e in ExecutionMode]
        )
    
    @app.route('/signals')
    def signals_page():
        """Pending signals page"""
        from detection.signal_merger import get_signal_merger
        
        merger = get_signal_merger()
        pending = merger.get_pending_signals()
        ready = merger.get_ready_for_entry()
        
        return render_template('signals.html',
            pending_signals=pending,
            ready_signals=ready,
            now=datetime.utcnow()
        )


# ============== API ROUTES ==============

def register_api_routes(app):
    """Register API endpoints"""
    
    @app.route('/health')
    @app.route('/api/health')
    def api_health():
        """Health check endpoint for Render"""
        return jsonify({
            'status': 'ok',
            'service': 'sleeper-ob-bot',
            'timestamp': datetime.now().isoformat()
        })
    
    @app.route('/api/stats')
    def api_stats():
        """Get dashboard statistics"""
        db = get_db()
        
        trade_stats = db.get_trade_stats(days=30)
        sleepers = db.get_sleepers()
        open_trades = db.get_open_trades()
        
        settings = db.get_all_settings()
        paper_balance = settings.get('paper_balance', DEFAULT_SETTINGS['paper_balance'])
        
        return jsonify({
            'success': True,
            'data': {
                'trade_stats': trade_stats,
                'sleeper_count': len(sleepers),
                'ready_sleepers': len([s for s in sleepers if s.get('state') == 'READY']),
                'open_trades': len(open_trades),
                'paper_balance': paper_balance
            }
        })
    
    @app.route('/api/sleepers')
    def api_sleepers():
        """Get all sleeper candidates"""
        db = get_db()
        sleepers = db.get_sleepers()
        
        # Sleepers are already dicts from to_dict()
        return jsonify({'success': True, 'data': sleepers})
    
    @app.route('/api/orderblocks')
    def api_orderblocks():
        """Get active order blocks"""
        db = get_db()
        
        # Get OBs as dicts
        obs = db.get_orderblocks(status='ACTIVE', limit=50)
        
        # Convert datetime to string for JSON
        for ob in obs:
            if ob.get('created_at') and hasattr(ob['created_at'], 'isoformat'):
                ob['created_at'] = ob['created_at'].isoformat()
            if ob.get('expires_at') and hasattr(ob['expires_at'], 'isoformat'):
                ob['expires_at'] = ob['expires_at'].isoformat()
        
        return jsonify({'success': True, 'data': obs})
    
    @app.route('/api/trades')
    def api_trades():
        """Get recent trades"""
        db = get_db()
        
        limit = request.args.get('limit', 20, type=int)
        status = request.args.get('status')
        trades = db.get_trades(status=status, limit=limit)
        
        return jsonify({'success': True, 'data': trades})
    
    @app.route('/api/signals')
    def api_signals():
        """Get pending signals"""
        from detection.signal_merger import get_signal_merger
        
        merger = get_signal_merger()
        signals = merger.get_pending_signals()
        
        return jsonify({'success': True, 'data': signals})
    
    @app.route('/api/settings', methods=['GET', 'POST'])
    def api_settings():
        """Get or update settings"""
        db = get_db()
        
        if request.method == 'GET':
            settings = db.get_all_settings()
            for key, value in DEFAULT_SETTINGS.items():
                if key not in settings:
                    settings[key] = value
            return jsonify({'success': True, 'data': settings})
        
        else:  # POST
            data = request.get_json() or {}
            
            # Accept all settings, not just those in DEFAULT_SETTINGS
            for key, value in data.items():
                db.set_setting(key, value)
            
            # Reload alert settings in notifier if any alert settings were changed
            alert_keys = [k for k in data.keys() if k.startswith('alert_')]
            if alert_keys:
                from alerts.telegram_notifier import get_notifier
                notifier = get_notifier()
                notifier.load_alert_settings(db)
            
            db.log_event(
                message=f'Settings updated: {len(data)} parameters',
                level='INFO',
                category='SYSTEM'
            )
            return jsonify({'success': True, 'message': 'Settings updated'})
    
    @app.route('/api/settings/reset', methods=['POST'])
    def api_settings_reset():
        """Reset all settings to defaults"""
        db = get_db()
        
        # Set all defaults
        for key, value in DEFAULT_SETTINGS.items():
            db.set_setting(key, value)
        
        # Add additional defaults not in DEFAULT_SETTINGS
        additional_defaults = {
            # Sleeper detection
            'sleeper_min_score': 40,
            'sleeper_building_score': 50,
            'sleeper_ready_score': 60,
            'sleeper_min_volume': 75000000,
            'sleeper_timeframe': '240',
            'weight_fuel': 30,
            'weight_volatility': 25,
            'weight_price': 25,
            'weight_liquidity': 20,
            # Order Block (Pine Script params)
            'ob_swing_length': 5,
            'ob_max_atr_mult': 3.5,
            'ob_zone_count': 'Low',
            'ob_end_method': 'Wick',
            'ob_max_count': 30,
            'ob_timeframes': '15,5',
            'ob_min_quality': 60,
            'ob_signal_quality': 70,
            # Trading
            'atr_tp_multiplier': 3,
            'trailing_stop_enabled': True,
            'tp1_pct': 50,
            'tp2_pct': 25,
            'tp3_pct': 25,
            'max_daily_loss_pct': 5,
            'max_daily_trades': 10,
            'max_position_pct': 20,
        }
        
        for key, value in additional_defaults.items():
            db.set_setting(key, value)
        
        # Trend analyzer defaults
        trend_defaults = {
            'use_trend_filter': True,
            'trend_timeframe': '240',
            'min_trend_score': 65,
            'allow_signals_without_trend': False,
            'trading_mode': 'SWING',
        }
        
        for key, value in trend_defaults.items():
            db.set_setting(key, value)
        
        # v8.2.6: Direction Engine defaults
        direction_defaults = {
            'dir_weight_smc': 40,
            'dir_weight_structure': 20,
            'dir_weight_momentum': 20,
            'dir_weight_derivatives': 20,
            'bias_threshold_long': 0.10,
            'bias_threshold_short': -0.10,
        }
        
        for key, value in direction_defaults.items():
            db.set_setting(key, value)
        
        db.log_event(
            message='Settings reset to defaults',
            level='INFO',
            category='SYSTEM'
        )
        return jsonify({'success': True, 'message': 'Settings reset to defaults'})
    
    @app.route('/api/telegram/reload', methods=['POST'])
    def api_telegram_reload():
        """Reload Telegram configuration from environment"""
        from alerts.telegram_notifier import get_notifier
        
        notifier = get_notifier()
        enabled = notifier.reload()
        
        return jsonify({
            'success': True,
            'enabled': enabled,
            'message': 'Telegram enabled' if enabled else 'Telegram disabled (check env vars)'
        })
    
    @app.route('/api/telegram/test', methods=['POST'])
    def api_telegram_test():
        """Send test message to Telegram"""
        from alerts.telegram_notifier import get_notifier
        
        notifier = get_notifier()
        
        # Reload first to pick up any new env vars
        notifier.reload()
        
        if not notifier.enabled:
            return jsonify({
                'success': False,
                'error': 'Telegram not configured. Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to environment.'
            })
        
        # Send test message
        test_message = """
🧪 <b>TEST MESSAGE</b>

✅ Telegram integration working!
📊 VSV Webhook Bot v4.2
⏱ """ + datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')
        
        result = notifier.send_sync(test_message.strip())
        
        return jsonify({
            'success': result,
            'message': 'Test message sent!' if result else 'Failed to send message'
        })
    
    @app.route('/api/scan/sleepers', methods=['POST'])
    def api_scan_sleepers():
        """Trigger sleeper scan (legacy v2)"""
        from detection.sleeper_scanner import get_sleeper_scanner
        
        scanner = get_sleeper_scanner()
        results = scanner.scan()
        
        return jsonify({
            'success': True,
            'message': f'Scanned {len(results)} symbols',
            'data': {
                'total': len(results),
                'ready': len([r for r in results if r.get('state') == 'READY']),
                'building': len([r for r in results if r.get('state') == 'BUILDING'])
            }
        })
    
    @app.route('/api/scan/sleepers/v3', methods=['POST'])
    def api_scan_sleepers_v3():
        """Trigger sleeper scan with 5-day strategy (v3)"""
        from detection.sleeper_scanner_v3 import get_sleeper_scanner_v3
        
        scanner = get_sleeper_scanner_v3()
        results = scanner.run_scan()
        
        # Count by state
        states = {}
        for r in results:
            state = r.get('state', 'UNKNOWN')
            states[state] = states.get(state, 0) + 1
        
        return jsonify({
            'success': True,
            'message': f'5-Day Strategy: Scanned {len(results)} candidates',
            'data': {
                'total': len(results),
                'ready': states.get('READY', 0),
                'building': states.get('BUILDING', 0),
                'watching': states.get('WATCHING', 0),
                'triggered': states.get('TRIGGERED', 0),
                'by_state': states
            }
        })
    
    @app.route('/api/scan/orderblocks', methods=['POST'])
    def api_scan_orderblocks():
        """Trigger OB scan for a symbol"""
        data = request.get_json() or {}
        symbol = data.get('symbol')
        
        if not symbol:
            return jsonify({'success': False, 'error': 'Symbol required'}), 400
        
        from detection.ob_scanner import get_ob_scanner
        
        scanner = get_ob_scanner()
        obs = scanner.scan_symbol(symbol)
        
        return jsonify({
            'success': True,
            'message': f'Found {len(obs)} order blocks for {symbol}',
            'data': obs
        })
    
    @app.route('/api/sleepers/clear-bad', methods=['POST'])
    def api_clear_bad_sleepers():
        """Remove sleepers with poor data quality"""
        db = get_db()
        count = db.remove_low_quality_sleepers()
        
        return jsonify({
            'success': True,
            'message': f'Removed {count} low-quality sleepers',
            'removed': count
        })
    
    @app.route('/api/sleepers/clear-all', methods=['POST'])
    def api_clear_all_sleepers():
        """Remove ALL sleepers for fresh scan"""
        db = get_db()
        count = db.clear_all_sleepers()
        
        return jsonify({
            'success': True,
            'message': f'Cleared {count} sleepers',
            'removed': count
        })
    
    # ==========================================
    # BLACKLIST API (v8.2.2)
    # ==========================================
    
    @app.route('/api/blacklist', methods=['GET'])
    def api_get_blacklist():
        """Отримати список заблокованих монет"""
        db = get_db()
        entries = db.get_blacklist_full()
        return jsonify({
            'success': True,
            'count': len(entries),
            'data': entries
        })
    
    @app.route('/api/blacklist/add', methods=['POST'])
    def api_add_to_blacklist():
        """Додати монету в blacklist"""
        db = get_db()
        data = request.json or {}
        
        symbol = data.get('symbol', '').upper().strip()
        reason = data.get('reason', 'MANUAL')
        note = data.get('note', '')
        
        if not symbol:
            return jsonify({'success': False, 'error': 'Symbol required'}), 400
        
        if not symbol.endswith('USDT'):
            symbol = symbol + 'USDT'
        
        success = db.add_to_blacklist(symbol, reason=reason, note=note)
        
        if success:
            return jsonify({
                'success': True,
                'message': f'{symbol} added to blacklist'
            })
        else:
            return jsonify({
                'success': False,
                'error': f'{symbol} already in blacklist'
            }), 400
    
    @app.route('/api/blacklist/remove', methods=['POST'])
    def api_remove_from_blacklist():
        """Видалити монету з blacklist"""
        db = get_db()
        data = request.json or {}
        
        symbol = data.get('symbol', '').upper().strip()
        if not symbol:
            return jsonify({'success': False, 'error': 'Symbol required'}), 400
        
        success = db.remove_from_blacklist(symbol)
        
        return jsonify({
            'success': success,
            'message': f'{symbol} removed from blacklist' if success else f'{symbol} not found'
        })
    
    @app.route('/api/blacklist/clear', methods=['POST'])
    def api_clear_blacklist():
        """Очистити весь blacklist"""
        db = get_db()
        count = db.clear_blacklist()
        return jsonify({
            'success': True,
            'message': f'Cleared {count} entries',
            'removed': count
        })
    
    @app.route('/api/blacklist/init-defaults', methods=['POST'])
    def api_init_default_blacklist():
        """Ініціалізувати стандартний blacklist (stablecoins, wrapped tokens)"""
        db = get_db()
        
        # Default blacklist entries
        defaults = [
            ('USDCUSDT', 'STABLECOIN', 'USD Coin stablecoin'),
            ('FDUSDUSDT', 'STABLECOIN', 'First Digital USD stablecoin'),
            ('TUSDUSDT', 'STABLECOIN', 'TrueUSD stablecoin'),
            ('USDPUSDT', 'STABLECOIN', 'Pax Dollar stablecoin'),
            ('DAIUSDT', 'STABLECOIN', 'DAI stablecoin'),
            ('EURUSDT', 'STABLECOIN', 'Euro stablecoin'),
        ]
        
        added = 0
        for symbol, reason, note in defaults:
            if db.add_to_blacklist(symbol, reason=reason, note=note):
                added += 1
        
        return jsonify({
            'success': True,
            'message': f'Added {added} default entries',
            'added': added
        })
    
    @app.route('/api/sleepers/cleanup-blacklisted', methods=['POST'])
    def api_cleanup_blacklisted_sleepers():
        """Видалити sleepers що є в blacklist"""
        db = get_db()
        removed = db.remove_blacklisted_sleepers()
        return jsonify({
            'success': True,
            'message': f'Removed {removed} blacklisted sleepers',
            'removed': removed
        })
    
    @app.route('/api/sleepers/cleanup-duplicates', methods=['POST'])
    def api_cleanup_duplicate_sleepers():
        """Видалити дублікати sleepers"""
        db = get_db()
        removed = db.remove_duplicate_sleepers()
        return jsonify({
            'success': True,
            'message': f'Removed {removed} duplicate sleepers',
            'removed': removed
        })
    
    # ==========================================
    # END BLACKLIST API
    # ==========================================
    
    @app.route('/api/scan/full', methods=['POST'])
    def api_full_scan():
        """Run full scan cycle: Sleepers → OBs → Signals"""
        from detection.signal_merger import get_signal_merger
        
        merger = get_signal_merger()
        signals = merger.run_full_scan()
        
        return jsonify({
            'success': True,
            'message': f'Full scan complete, {len(signals)} signals generated',
            'data': signals
        })
    
    @app.route('/api/signal/confirm/<signal_id>', methods=['POST'])
    def api_confirm_signal(signal_id):
        """Confirm a pending signal"""
        from detection.signal_merger import get_signal_merger
        
        merger = get_signal_merger()
        result = merger.confirm_signal(signal_id)
        
        if result:
            return jsonify({'success': True, 'message': 'Signal confirmed and executed'})
        return jsonify({'success': False, 'error': 'Signal not found or already processed'}), 404
    
    @app.route('/api/signal/reject/<signal_id>', methods=['POST'])
    def api_reject_signal(signal_id):
        """Reject a pending signal"""
        from detection.signal_merger import get_signal_merger
        
        merger = get_signal_merger()
        result = merger.reject_signal(signal_id)
        
        if result:
            return jsonify({'success': True, 'message': 'Signal rejected'})
        return jsonify({'success': False, 'error': 'Signal not found'}), 404
    
    @app.route('/api/trade/close/<int:trade_id>', methods=['POST'])
    def api_close_trade(trade_id):
        """Close a specific trade"""
        from trading.order_executor import get_executor
        
        executor = get_executor()
        
        # Get trade
        db = get_db()
        from storage.db_models import Trade, get_session
        session = get_session()
        trade = session.query(Trade).filter_by(id=trade_id).first()
        
        if not trade:
            session.close()
            return jsonify({'success': False, 'error': 'Trade not found'}), 404
        
        result = executor.close_position(trade.symbol)
        session.close()
        
        if result:
            return jsonify({'success': True, 'message': 'Trade closed'})
        return jsonify({'success': False, 'error': 'Failed to close trade'}), 500
    
    @app.route('/api/trade/close-all', methods=['POST'])
    def api_close_all_trades():
        """Close all open trades"""
        from trading.order_executor import get_executor
        
        executor = get_executor()
        results = executor.close_all_positions()
        
        return jsonify({
            'success': True,
            'message': f'Closed {len(results)} trades',
            'data': results
        })
    
    @app.route('/api/events')
    def api_events():
        """Get recent events"""
        db = get_db()
        
        limit = request.args.get('limit', 50, type=int)
        category = request.args.get('category')
        
        events = db.get_recent_events(limit=limit, category=category)
        
        # events already are dicts from to_dict()
        return jsonify({'success': True, 'data': events})
    
    # ===== SCHEDULER API =====
    
    @app.route('/api/scheduler/status')
    def api_scheduler_status():
        """Get scheduler status and job stats"""
        from scheduler.background_jobs import get_scheduler
        
        scheduler = get_scheduler()
        
        jobs = []
        for job in scheduler.scheduler.get_jobs():
            jobs.append({
                'id': job.id,
                'name': job.name,
                'next_run': job.next_run_time.isoformat() if job.next_run_time else None,
                'trigger': str(job.trigger)
            })
        
        return jsonify({
            'success': True,
            'data': {
                'is_running': scheduler.is_running,
                'jobs': jobs,
                'job_stats': scheduler.job_stats
            }
        })
    
    @app.route('/api/scheduler/start', methods=['POST'])
    def api_scheduler_start():
        """Start the scheduler"""
        from scheduler.background_jobs import get_scheduler
        
        scheduler = get_scheduler()
        if scheduler.is_running:
            return jsonify({'success': False, 'message': 'Scheduler already running'})
        
        scheduler.start()
        return jsonify({'success': True, 'message': 'Scheduler started'})
    
    @app.route('/api/scheduler/stop', methods=['POST'])
    def api_scheduler_stop():
        """Stop the scheduler"""
        from scheduler.background_jobs import get_scheduler
        
        scheduler = get_scheduler()
        if not scheduler.is_running:
            return jsonify({'success': False, 'message': 'Scheduler not running'})
        
        scheduler.stop()
        return jsonify({'success': True, 'message': 'Scheduler stopped'})
    
    @app.route('/api/scheduler/trigger/<job_id>', methods=['POST'])
    def api_scheduler_trigger(job_id):
        """Manually trigger a specific job"""
        from scheduler.background_jobs import get_scheduler
        
        scheduler = get_scheduler()
        result = scheduler.trigger_job(job_id)
        
        if result:
            return jsonify({'success': True, 'message': f'Job {job_id} triggered'})
        return jsonify({'success': False, 'error': f'Job {job_id} not found'}), 404
    
    # =========================================
    # TREND ANALYSIS API
    # =========================================
    
    @app.route('/api/trend/<symbol>', methods=['GET'])
    def api_trend_analysis(symbol):
        """
        Get trend analysis for a symbol.
        Returns 4-component TrendScore with regime classification.
        """
        from detection.trend_analyzer import get_trend_analyzer
        
        analyzer = get_trend_analyzer()
        timeframe = request.args.get('timeframe', '240')  # 4H default
        
        result = analyzer.analyze(symbol, timeframe)
        
        if result:
            return jsonify({
                'success': True,
                'data': {
                    'symbol': result.symbol,
                    'timeframe': result.timeframe,
                    'total_score': round(result.total_score, 1),
                    'regime': result.regime.value,
                    'direction': result.overall_direction.value,
                    'components': {
                        'structure': {
                            'score': round(result.structure_score, 1),
                            'direction': result.structure_direction.value,
                            'weight': '30%',
                            'details': result.details.get('structure', {})
                        },
                        'volatility': {
                            'score': round(result.volatility_score, 1),
                            'weight': '25%',
                            'details': result.details.get('volatility', {})
                        },
                        'acceptance': {
                            'score': round(result.acceptance_score, 1),
                            'weight': '25%',
                            'details': result.details.get('acceptance', {})
                        },
                        'momentum': {
                            'score': round(result.momentum_score, 1),
                            'weight': '20%',
                            'details': result.details.get('momentum', {})
                        }
                    },
                    'calculated_at': result.calculated_at.isoformat()
                }
            })
        
        return jsonify({
            'success': False,
            'error': f'Could not analyze trend for {symbol}'
        }), 400
    
    @app.route('/api/trend/batch', methods=['POST'])
    def api_trend_batch():
        """
        Get trend analysis for multiple symbols.
        Request body: {"symbols": ["BTCUSDT", "ETHUSDT", ...]}
        """
        from detection.trend_analyzer import get_trend_analyzer
        
        data = request.get_json() or {}
        symbols = data.get('symbols', [])
        timeframe = data.get('timeframe', '240')
        
        if not symbols:
            return jsonify({'success': False, 'error': 'No symbols provided'}), 400
        
        analyzer = get_trend_analyzer()
        results = {}
        
        for symbol in symbols[:20]:  # Limit to 20
            result = analyzer.analyze(symbol, timeframe)
            if result:
                results[symbol] = {
                    'score': round(result.total_score, 1),
                    'regime': result.regime.value,
                    'direction': result.overall_direction.value
                }
        
        return jsonify({
            'success': True,
            'data': results,
            'count': len(results)
        })
    
    @app.route('/api/trend/check', methods=['POST'])
    def api_trend_check():
        """
        Check if trading is allowed for symbol + direction.
        Request body: {"symbol": "BTCUSDT", "direction": "LONG"}
        """
        from detection.trend_analyzer import get_trend_analyzer
        
        data = request.get_json() or {}
        symbol = data.get('symbol')
        direction = data.get('direction')
        
        if not symbol or not direction:
            return jsonify({'success': False, 'error': 'symbol and direction required'}), 400
        
        analyzer = get_trend_analyzer()
        allowed = analyzer.is_tradeable(symbol, direction)
        result = analyzer.analyze(symbol)
        
        return jsonify({
            'success': True,
            'data': {
                'symbol': symbol,
                'direction': direction,
                'allowed': allowed,
                'regime': result.regime.value if result else 'UNKNOWN',
                'score': round(result.total_score, 1) if result else 0,
                'reason': 'Trend aligned' if allowed else 'Trend filter blocked'
            }
        })
    
    @app.route('/api/trend/sleepers', methods=['GET'])
    def api_trend_sleepers():
        """
        Get trend analysis for all READY sleepers.
        Useful for dashboard display.
        """
        from detection.trend_analyzer import get_trend_analyzer
        
        db = get_db()
        analyzer = get_trend_analyzer()
        
        ready_sleepers = db.get_sleepers(state='READY')
        results = []
        
        for sleeper in ready_sleepers[:30]:  # Limit
            symbol = sleeper['symbol']
            trend = analyzer.analyze(symbol)
            
            if trend:
                results.append({
                    'symbol': symbol,
                    'sleeper_direction': sleeper['direction'],
                    'sleeper_score': sleeper['total_score'],
                    'trend_score': round(trend.total_score, 1),
                    'trend_regime': trend.regime.value,
                    'trend_direction': trend.overall_direction.value,
                    'allowed': (
                        (trend.regime.value == 'BULLISH' and sleeper['direction'] == 'LONG') or
                        (trend.regime.value == 'BEARISH' and sleeper['direction'] == 'SHORT')
                    )
                })
        
        return jsonify({
            'success': True,
            'data': results,
            'count': len(results),
            'allowed_count': len([r for r in results if r['allowed']])
        })
    
    # =========================================
    # DATABASE CLEANUP API
    # =========================================
    
    @app.route('/api/cleanup/orderblocks', methods=['POST'])
    def api_cleanup_orderblocks():
        """Delete all order blocks from database"""
        from storage.db_models import OrderBlock, get_session
        
        session = get_session()
        try:
            count = session.query(OrderBlock).delete()
            session.commit()
            
            db = get_db()
            db.log_event(f"Deleted {count} order blocks", level='WARN', category='CLEANUP')
            
            return jsonify({
                'success': True,
                'message': f'Deleted {count} order blocks',
                'deleted': count
            })
        except Exception as e:
            session.rollback()
            return jsonify({'success': False, 'error': str(e)}), 500
        finally:
            session.close()
    
    @app.route('/api/cleanup/sleepers', methods=['POST'])
    def api_cleanup_sleepers():
        """Delete all sleepers from database"""
        from storage.db_models import SleeperCandidate, get_session
        
        session = get_session()
        try:
            count = session.query(SleeperCandidate).delete()
            session.commit()
            
            db = get_db()
            db.log_event(f"Deleted {count} sleepers", level='WARN', category='CLEANUP')
            
            return jsonify({
                'success': True,
                'message': f'Deleted {count} sleepers',
                'deleted': count
            })
        except Exception as e:
            session.rollback()
            return jsonify({'success': False, 'error': str(e)}), 500
        finally:
            session.close()
    
    @app.route('/api/cleanup/all', methods=['POST'])
    def api_cleanup_all():
        """Delete all data from all tables (except settings and events)"""
        from storage.db_models import OrderBlock, SleeperCandidate, Trade, get_session
        
        session = get_session()
        try:
            ob_count = session.query(OrderBlock).delete()
            sleeper_count = session.query(SleeperCandidate).delete()
            trade_count = session.query(Trade).filter(Trade.status != 'OPEN').delete()
            session.commit()
            
            db = get_db()
            db.log_event(
                f"Full cleanup: {ob_count} OBs, {sleeper_count} sleepers, {trade_count} closed trades",
                level='WARN', category='CLEANUP'
            )
            
            return jsonify({
                'success': True,
                'message': 'Database cleaned',
                'deleted': {
                    'orderblocks': ob_count,
                    'sleepers': sleeper_count,
                    'trades': trade_count
                }
            })
        except Exception as e:
            session.rollback()
            return jsonify({'success': False, 'error': str(e)}), 500
        finally:
            session.close()
    
    @app.route('/api/debug/sleeper/<symbol>', methods=['GET'])
    def api_debug_sleeper(symbol):
        """Debug endpoint - show raw data for sleeper analysis"""
        from core import get_fetcher
        
        fetcher = get_fetcher()
        
        # Get raw data
        funding = fetcher.get_funding_rate(symbol)
        oi_change = fetcher.get_oi_change(symbol, hours=4)
        klines_4h = fetcher.get_klines(symbol, '240', limit=50)
        
        # Calculate indicators
        from core import get_indicators
        indicators = get_indicators()
        
        if klines_4h:
            ind = indicators.calculate_all(klines_4h)
        else:
            ind = {}
        
        return jsonify({
            'success': True,
            'symbol': symbol,
            'raw_data': {
                'funding_rate': funding,
                'oi_change_4h': oi_change,
                'klines_count': len(klines_4h) if klines_4h else 0,
                'last_kline': klines_4h[-1] if klines_4h else None
            },
            'indicators': {
                'rsi': ind.get('rsi_current'),
                'atr': ind.get('atr_current'),
                'bb_width': ind.get('bb_width_current'),
                'volume_profile': ind.get('volume_profile'),
                'price_range': ind.get('price_range')
            }
        })
    
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CTR SCANNER ROUTES
    # ═══════════════════════════════════════════════════════════════════════════
    
    @app.route('/ctr')
    def ctr_page():
        """CTR Scanner page"""
        from scheduler.ctr_job import get_ctr_job
        from storage.db_operations import get_db
        import json
        
        db = get_db()
        
        # Get watchlist
        watchlist_str = db.get_setting('ctr_watchlist', '')
        watchlist = [s.strip().upper() for s in watchlist_str.split(',') if s.strip()]
        
        # Get scan results
        scan_results_str = db.get_setting('ctr_last_scan', '[]')
        try:
            scan_results = json.loads(scan_results_str)
        except:
            scan_results = []
        
        # Get last scan time
        last_scan_time = db.get_setting('ctr_last_scan_time', None)
        if last_scan_time:
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(last_scan_time.replace('Z', '+00:00'))
                # Emit UTC ISO — the CLIENT localizes to the viewer's computer tz
                # (server-side strftime would freeze it in the server timezone).
                last_scan_time = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
            except:
                pass

        # Count statuses
        oversold_count = sum(1 for r in scan_results if r.get('status') == 'Oversold')
        overbought_count = sum(1 for r in scan_results if r.get('status') == 'Overbought')
        
        # Check if running and get status
        try:
            ctr_job = get_ctr_job(db)
            ctr_running = ctr_job.is_running()
            ctr_status = ctr_job.get_status()
            ws_connected = ctr_status.get('ws_connected', False)
            stats = ctr_status.get('stats', {})
            
            # Enrich scan_results with ZLT trend data (for Jinja template)
            if hasattr(ctr_job, '_zl_service') and ctr_job._zl_service and ctr_job._zl_service.enabled:
                for r in scan_results:
                    sym = r.get('symbol', '')
                    zl_data = ctr_job._zl_service._trends.get(sym, {})
                    zl_summary = {}
                    for key, label in [('5', '5m'), ('15', '15m'), ('60', '1h'), ('240', '4h')]:
                        td = zl_data.get(key)
                        if td:
                            zl_summary[label] = td['trend'].upper()
                    r['zl_trend'] = zl_summary if zl_summary else None
        except:
            ctr_running = False
            ws_connected = False
            stats = {}
        
        # Check CTR Only mode
        ctr_only_mode = db.get_setting('ctr_only_mode', '0')
        if isinstance(ctr_only_mode, str):
            ctr_only_mode = ctr_only_mode in ('1', 'true', 'yes')
        
        # Get settings
        smc_enabled_str = db.get_setting('ctr_smc_filter_enabled', '0')
        smc_filter_enabled = smc_enabled_str in ('1', 'true', 'True', 'yes')
        
        settings = {
            'ctr_timeframe': db.get_setting('ctr_timeframe', '15m'),
            'ctr_fast_length': db.get_setting('ctr_fast_length', 21),
            'ctr_slow_length': db.get_setting('ctr_slow_length', 50),
            'ctr_cycle_length': db.get_setting('ctr_cycle_length', 10),
            'ctr_upper': db.get_setting('ctr_upper', 75),
            'ctr_lower': db.get_setting('ctr_lower', 25),
            # Optional signal filters
            'ctr_use_trend_guard': db.get_setting('ctr_use_trend_guard', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_use_gap_detection': db.get_setting('ctr_use_gap_detection', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_use_cooldown': db.get_setting('ctr_use_cooldown', '1') in ('1', 'true', 'True', 'yes'),
            'ctr_cooldown_seconds': db.get_setting('ctr_cooldown_seconds', 300),
            # SMC Filter
            'ctr_smc_filter_enabled': smc_filter_enabled,
            'ctr_smc_swing_length': db.get_setting('ctr_smc_swing_length', 50),
            'ctr_smc_zone_threshold': db.get_setting('ctr_smc_zone_threshold', 1.0),
            'ctr_smc_require_trend': db.get_setting('ctr_smc_require_trend', '1') in ('1', 'true', 'True', 'yes'),
            # SMC Trend Filter (HTF direction)
            'ctr_smc_trend_enabled': db.get_setting('ctr_smc_trend_enabled', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_smc_trend_swing_4h': db.get_setting('ctr_smc_trend_swing_4h', 50),
            'ctr_smc_trend_swing_1h': db.get_setting('ctr_smc_trend_swing_1h', 50),
            'ctr_smc_trend_mode': db.get_setting('ctr_smc_trend_mode', 'both'),
            'ctr_smc_trend_refresh': db.get_setting('ctr_smc_trend_refresh', 900),
            'ctr_smc_trend_block_neutral': db.get_setting('ctr_smc_trend_block_neutral', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_smc_trend_early_warning': db.get_setting('ctr_smc_trend_early_warning', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_smc_trend_swing_15m': db.get_setting('ctr_smc_trend_swing_15m', 20),
            'ctr_telegram_mode': db.get_setting('ctr_telegram_mode', 'all'),
            # SL Monitor
            'ctr_sl_monitor_enabled': db.get_setting('ctr_sl_monitor_enabled', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_sl_monitor_pct': db.get_setting('ctr_sl_monitor_pct', '0'),
            'ctr_sl_check_interval': db.get_setting('ctr_sl_check_interval', '5'),
            # FVG Detector
            'ctr_fvg_enabled': db.get_setting('ctr_fvg_enabled', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_timeframe': db.get_setting('ctr_fvg_timeframe', '15m'),
            'ctr_fvg_min_pct': db.get_setting('ctr_fvg_min_pct', '0.1'),
            'ctr_fvg_max_per_symbol': db.get_setting('ctr_fvg_max_per_symbol', '2'),
            'ctr_fvg_rr_ratio': db.get_setting('ctr_fvg_rr_ratio', '1.5'),
            'ctr_fvg_sl_buffer_pct': db.get_setting('ctr_fvg_sl_buffer_pct', '0.2'),
            'ctr_fvg_scan_interval': db.get_setting('ctr_fvg_scan_interval', '60'),
            'ctr_fvg_check_interval': db.get_setting('ctr_fvg_check_interval', '3'),
            'ctr_fvg_trend_filter': db.get_setting('ctr_fvg_trend_filter', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_trend_fast_ema': db.get_setting('ctr_fvg_trend_fast_ema', '5'),
            'ctr_fvg_trend_slow_ema': db.get_setting('ctr_fvg_trend_slow_ema', '13'),
            'ctr_fvg_htf_trend': db.get_setting('ctr_fvg_htf_trend', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_htf_timeframe': db.get_setting('ctr_fvg_htf_timeframe', '1h'),
            'ctr_fvg_htf_fast_ema': db.get_setting('ctr_fvg_htf_fast_ema', '8'),
            'ctr_fvg_htf_slow_ema': db.get_setting('ctr_fvg_htf_slow_ema', '21'),
            'ctr_fvg_retest_enabled': db.get_setting('ctr_fvg_retest_enabled', '1') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_instant_enabled': db.get_setting('ctr_fvg_instant_enabled', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_zl_trend': db.get_setting('ctr_fvg_zl_trend', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_zl_15m': db.get_setting('ctr_fvg_zl_15m', '1') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_zl_1h': db.get_setting('ctr_fvg_zl_1h', '1') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_zl_4h': db.get_setting('ctr_fvg_zl_4h', '1') in ('1', 'true', 'True', 'yes'),
            'ctr_fvg_zl_length': db.get_setting('ctr_fvg_zl_length', '70'),
            'ctr_fvg_zl_mult': db.get_setting('ctr_fvg_zl_mult', '1.2'),
            'ctr_fvg_zl_5m': db.get_setting('ctr_fvg_zl_5m', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_zl_bot_enabled': db.get_setting('ctr_zl_bot_enabled', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_zl_bot_partial_pct': db.get_setting('ctr_zl_bot_partial_pct', '50'),
            # CTR Fast Scanner toggle + EMA Trend Filter
            'ctr_scanner_enabled': db.get_setting('ctr_scanner_enabled', '1') in ('1', 'true', 'True', 'yes'),
            'ctr_ema_trend_enabled': db.get_setting('ctr_ema_trend_enabled', '0') in ('1', 'true', 'True', 'yes'),
            'ctr_ema_trend_fast': db.get_setting('ctr_ema_trend_fast', '5'),
            'ctr_ema_trend_slow': db.get_setting('ctr_ema_trend_slow', '13'),
            # FVG TP Manager
            'fvg_tp_manager_enabled': db.get_setting('fvg_tp_manager_enabled', '0') in ('1', 'true', 'True', 'yes'),
            'fvg_tp_trigger_pct': db.get_setting('fvg_tp_trigger_pct', '0.5'),
            'fvg_tp_close_pct': db.get_setting('fvg_tp_close_pct', '50'),
            'fvg_tp_be_buffer_pct': db.get_setting('fvg_tp_be_buffer_pct', '0.05'),
            'fvg_tp_trail_pct': db.get_setting('fvg_tp_trail_pct', '0.3'),
            'fvg_tp_trail_start_pct': db.get_setting('fvg_tp_trail_start_pct', '0.8'),
        }
        
        # Статистика фільтрації
        signals_filtered = stats.get('signals_filtered', 0)
        
        # Get executed signals history
        signals_str = db.get_setting('ctr_signals', '[]')
        try:
            ctr_signals = json.loads(signals_str)
            # Sort by timestamp descending (newest first)
            ctr_signals = sorted(ctr_signals, key=lambda x: x.get('timestamp', ''), reverse=True)
        except:
            ctr_signals = []
        
        # Trade settings
        trade_settings = {
            'enabled': False,
            'leverage': 10,
            'deposit_pct': 5,
            'sizing_mode': 'percent',
            'fixed_margin': 10,
            'tp_pct': 0,
            'sl_pct': 0,
            'max_positions': 5,
            'trade_symbols': [],
        }
        try:
            trade_settings = ctr_job.get_trade_settings()
        except:
            pass
        
        return render_template('ctr.html',
            watchlist=watchlist,
            scan_results=scan_results,
            last_scan_time=last_scan_time,
            oversold_count=oversold_count,
            overbought_count=overbought_count,
            signals_today=stats.get('signals_sent', 0),
            signals_filtered=signals_filtered,
            ctr_running=ctr_running,
            ws_connected=ws_connected,
            smc_filter_enabled=smc_filter_enabled,
            ctr_only_mode=ctr_only_mode,
            settings=settings,
            stats=stats,
            ctr_signals=ctr_signals,
            trade_settings=trade_settings
        )
    
    @app.route('/api/ctr/watchlist/add', methods=['POST'])
    def api_ctr_watchlist_add():
        """Add symbol to CTR watchlist"""
        db = get_db()
        data = request.get_json()
        symbol = data.get('symbol', '').strip().upper()
        
        if not symbol:
            return jsonify({'success': False, 'error': 'Symbol required'})
        
        if not symbol.endswith('USDT'):
            return jsonify({'success': False, 'error': 'Symbol must end with USDT'})
        
        # Get current watchlist
        watchlist_str = db.get_setting('ctr_watchlist', '')
        watchlist = [s.strip().upper() for s in watchlist_str.split(',') if s.strip()]
        
        if symbol in watchlist:
            return jsonify({'success': False, 'error': 'Symbol already in watchlist'})
        
        # Validate symbol exists on Binance
        try:
            from core.binance_connector import get_binance_connector
            fetcher = get_binance_connector()
            ticker = fetcher.get_ticker(symbol)
            if not ticker:
                return jsonify({'success': False, 'error': f'Symbol {symbol} not found on Binance'})
        except Exception as e:
            return jsonify({'success': False, 'error': f'Validation error: {str(e)}'})
        
        # Add to watchlist
        watchlist.append(symbol)
        db.set_setting('ctr_watchlist', ','.join(watchlist))
        
        return jsonify({'success': True, 'watchlist': watchlist})
    
    @app.route('/api/ctr/watchlist/remove', methods=['POST'])
    def api_ctr_watchlist_remove():
        """Remove symbol from CTR watchlist"""
        db = get_db()
        data = request.get_json()
        symbol = data.get('symbol', '').strip().upper()
        
        if not symbol:
            return jsonify({'success': False, 'error': 'Symbol required'})
        
        # Get current watchlist
        watchlist_str = db.get_setting('ctr_watchlist', '')
        watchlist = [s.strip().upper() for s in watchlist_str.split(',') if s.strip()]
        
        if symbol not in watchlist:
            return jsonify({'success': False, 'error': 'Symbol not in watchlist'})
        
        # Remove from watchlist
        watchlist.remove(symbol)
        db.set_setting('ctr_watchlist', ','.join(watchlist))
        
        return jsonify({'success': True, 'watchlist': watchlist})
    
    @app.route('/api/ctr/settings', methods=['POST'])
    def api_ctr_settings():
        """Save CTR settings"""
        db = get_db()
        data = request.get_json()
        
        # Save all CTR settings
        ctr_settings = [
            'ctr_timeframe', 'ctr_fast_length', 'ctr_slow_length',
            'ctr_cycle_length', 'ctr_upper', 'ctr_lower',
            # Optional signal filters
            'ctr_use_trend_guard', 'ctr_use_gap_detection',
            'ctr_use_cooldown', 'ctr_cooldown_seconds',
            # SMC Filter settings
            'ctr_smc_filter_enabled', 'ctr_smc_swing_length', 'ctr_smc_zone_threshold',
            'ctr_smc_require_trend',
            # SMC Trend Filter (HTF direction)
            'ctr_smc_trend_enabled', 'ctr_smc_trend_swing_4h', 'ctr_smc_trend_swing_1h',
            'ctr_smc_trend_mode', 'ctr_smc_trend_refresh', 'ctr_smc_trend_block_neutral',
            'ctr_smc_trend_early_warning', 'ctr_smc_trend_swing_15m',
            # Telegram mode
            'ctr_telegram_mode',
            # SL Monitor
            'ctr_sl_monitor_enabled', 'ctr_sl_monitor_pct', 'ctr_sl_check_interval',
            # FVG Detector
            'ctr_fvg_enabled', 'ctr_fvg_timeframe', 'ctr_fvg_min_pct',
            'ctr_fvg_max_per_symbol', 'ctr_fvg_rr_ratio', 'ctr_fvg_sl_buffer_pct',
            'ctr_fvg_scan_interval', 'ctr_fvg_check_interval', 'ctr_fvg_trend_filter',
            'ctr_fvg_trend_fast_ema', 'ctr_fvg_trend_slow_ema',
            'ctr_fvg_htf_trend', 'ctr_fvg_htf_timeframe',
            'ctr_fvg_htf_fast_ema', 'ctr_fvg_htf_slow_ema',
            'ctr_fvg_retest_enabled', 'ctr_fvg_instant_enabled',
            'ctr_fvg_zl_trend', 'ctr_fvg_zl_5m', 'ctr_fvg_zl_15m', 'ctr_fvg_zl_1h', 'ctr_fvg_zl_4h',
            'ctr_fvg_zl_length', 'ctr_fvg_zl_mult',
            'ctr_zl_bot_enabled', 'ctr_zl_bot_partial_pct',
            # CTR Fast Scanner toggle + EMA Trend Filter
            'ctr_scanner_enabled', 'ctr_ema_trend_enabled',
            'ctr_ema_trend_fast', 'ctr_ema_trend_slow',
            # FVG TP Manager
            'fvg_tp_manager_enabled', 'fvg_tp_trigger_pct',
            'fvg_tp_close_pct', 'fvg_tp_be_buffer_pct',
            'fvg_tp_trail_pct', 'fvg_tp_trail_start_pct',
        ]
        
        for key in ctr_settings:
            if key in data:
                db.set_setting(key, str(data[key]))
        
        # Reload scanner settings (if running)
        from scheduler.ctr_job import get_ctr_job
        try:
            job = get_ctr_job(db)
            job.reload_settings()
        except:
            pass  # Scanner not initialized yet
        
        return jsonify({'success': True})
    
    @app.route('/api/ctr/start', methods=['POST'])
    def api_ctr_start():
        """Start CTR scanner"""
        from scheduler.ctr_job import start_ctr_job
        db = get_db()
        
        try:
            job = start_ctr_job(db)
            # Remember state for auto-start after restart
            db.set_setting('ctr_auto_start', '1')
            return jsonify({'success': True, 'running': job.is_running()})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})
    
    @app.route('/api/ctr/stop', methods=['POST'])
    def api_ctr_stop():
        """Stop CTR scanner"""
        from scheduler.ctr_job import stop_ctr_job
        
        try:
            stop_ctr_job()
            # Clear auto-start flag
            db = get_db()
            db.set_setting('ctr_auto_start', '0')
            return jsonify({'success': True, 'running': False})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})
    
    @app.route('/api/ctr/scan', methods=['POST'])
    def api_ctr_scan():
        """Run CTR scan manually"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        
        job = get_ctr_job(db)
        
        if not job.is_running():
            return jsonify({'success': False, 'error': 'CTR Scanner is not running. Start it first.'})
        
        # Run scan
        results = job.scan_now()
        
        return jsonify({
            'success': True,
            'results_count': len(results),
            'signals_count': 0  # Signals are sent automatically
        })
    
    @app.route('/api/ctr/smc-trend', methods=['GET'])
    def api_ctr_smc_trend():
        """Get SMC Trend Filter status for all symbols"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        
        try:
            job = get_ctr_job(db)
            return jsonify(job.get_smc_trend_status())
        except Exception as e:
            return jsonify({'enabled': False, 'error': str(e)})
    
    @app.route('/api/ctr/signals/delete', methods=['POST'])
    def api_ctr_signal_delete():
        """Delete a specific CTR signal by timestamp"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        
        data = request.get_json()
        timestamp = data.get('timestamp')
        
        if not timestamp:
            return jsonify({'success': False, 'error': 'Missing signal timestamp'})
        
        try:
            job = get_ctr_job(db)
            success = job.delete_signal(timestamp)
            return jsonify({'success': success})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})
    
    @app.route('/api/ctr/signals/clear', methods=['POST'])
    def api_ctr_signals_clear():
        """Clear all CTR signals"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        
        try:
            job = get_ctr_job(db)
            count = job.clear_signals()
            return jsonify({'success': True, 'cleared': count})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})
    
    @app.route('/api/ctr/only-mode', methods=['POST'])
    def api_ctr_only_mode():
        """Toggle CTR Only mode (disables other scans)"""
        db = get_db()
        data = request.get_json()
        enabled = data.get('enabled', False)
        
        db.set_setting('ctr_only_mode', '1' if enabled else '0')
        
        return jsonify({'success': True, 'enabled': enabled})
    
    # === CTR TRADE API ===
    
    @app.route('/api/ctr/trade/settings', methods=['GET'])
    def api_ctr_trade_settings_get():
        """Отримати налаштування торгівлі"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        return jsonify(job.get_trade_settings())
    
    @app.route('/api/ctr/trade/settings', methods=['POST'])
    def api_ctr_trade_settings_save():
        """Зберегти налаштування торгівлі"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        data = request.get_json()
        
        success = job.save_trade_settings(data)
        return jsonify({'success': success, 'settings': job.get_trade_settings()})
    
    @app.route('/api/ctr/trade/toggle', methods=['POST'])
    def api_ctr_trade_toggle():
        """Увімкнути/вимкнути Auto-Trade"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        data = request.get_json()
        
        enabled = data.get('enabled', False)
        success = job.save_trade_settings({'enabled': enabled})
        
        status = "ENABLED ✅" if enabled else "DISABLED ❌"
        print(f"[CTR Trade] Auto-Trade {status}")
        
        return jsonify({'success': success, 'enabled': enabled})
    
    @app.route('/api/ctr/trade/symbol', methods=['POST'])
    def api_ctr_trade_symbol():
        """Позначити/зняти символ для торгівлі"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        data = request.get_json()
        
        symbol = data.get('symbol', '').upper()
        enabled = data.get('enabled', False)
        
        if not symbol:
            return jsonify({'success': False, 'error': 'Symbol required'})
        
        trade_symbols = job.toggle_trade_symbol(symbol, enabled)
        return jsonify({'success': True, 'symbol': symbol, 'enabled': enabled,
                        'trade_symbols': trade_symbols})
    
    @app.route('/api/ctr/trade/status', methods=['GET'])
    def api_ctr_trade_status():
        """Статус торгівлі: баланс, позиції"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        return jsonify(job.get_trade_status())
    
    @app.route('/api/ctr/trade/log', methods=['GET'])
    def api_ctr_trade_log():
        """Історія торгів"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        limit = request.args.get('limit', 50, type=int)
        return jsonify({'log': job.get_trade_log(limit)})
    
    @app.route('/api/ctr/positions', methods=['GET'])
    def api_ctr_positions():
        """Bybit exchange positions only"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        
        result = {
            'positions': [],
            'bybit_connected': False,
            'auth_error': '',
            'balance': 0,
            'max_positions': 5,
            'sl_monitor_enabled': db.get_setting('ctr_sl_monitor_enabled', '0') in ('1', 'true', 'True'),
            'sl_monitor_pct': float(db.get_setting('ctr_sl_monitor_pct', '0')),
        }
        
        try:
            trade_status = job.get_trade_status()
            if trade_status.get('available'):
                result['bybit_connected'] = trade_status.get('auth_ok', False)
                result['auth_error'] = trade_status.get('error', '')
                result['balance'] = trade_status.get('balance', 0)
                result['max_positions'] = trade_status.get('max_positions', 5)
                if trade_status.get('auth_ok'):
                    result['positions'] = trade_status.get('positions', [])
        except:
            pass
        
        return jsonify(result)
    
    @app.route('/api/ctr/trade/reconnect', methods=['POST'])
    def api_ctr_trade_reconnect():
        """Reconnect to Bybit API"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        
        try:
            if hasattr(job, '_trade_executor') and job._trade_executor:
                result = job._trade_executor.reconnect()
                return jsonify(result)
            else:
                return jsonify({'success': False, 'error': 'Trade executor not initialized'})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})
    
    # ========================================
    # FVG Detector Routes
    # ========================================
    
    @app.route('/api/ctr/fvg/zones', methods=['GET'])
    def api_ctr_fvg_zones():
        """Get all FVG zones"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        return jsonify({
            'zones': job.get_fvg_zones(),
            'stats': job.get_fvg_stats(),
        })
    
    @app.route('/api/ctr/fvg/clear', methods=['POST'])
    def api_ctr_fvg_clear():
        """Clear all FVG zones"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        count = job.clear_fvg_zones()
        return jsonify({'success': True, 'cleared': count})
    
    @app.route('/api/ctr/fvg/scan', methods=['POST'])
    def api_ctr_fvg_scan():
        """Manual FVG scan"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        job.scan_fvg_now()
        return jsonify({'success': True})
    
    @app.route('/api/ctr/zl-bot/states', methods=['GET'])
    def api_ctr_zl_bot_states():
        """Get ZLT Bot states for all symbols"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        if hasattr(job, '_zl_bot') and job._zl_bot:
            return jsonify(job._zl_bot.get_stats())
        return jsonify({'enabled': False, 'states': {}})
    
    @app.route('/api/ctr/zl-bot/reset', methods=['POST'])
    def api_ctr_zl_bot_reset():
        """Reset ZLT Bot states"""
        from scheduler.ctr_job import get_ctr_job
        db = get_db()
        job = get_ctr_job(db)
        if hasattr(job, '_zl_bot') and job._zl_bot:
            job._zl_bot.reset_all()
        # Also clear persisted state
        db.set_setting('zl_bot_states', {})
        return jsonify({'status': 'ok'})
    
    # ========================================
    # BTC Liquidity Map Routes
    # ========================================
    
    @app.route('/api/liquidity/current')
    def api_liquidity_current():
        """Current liquidity walls."""
        from detection.liquidity_map import get_liquidity_map
        lm = get_liquidity_map()
        if not lm:
            return jsonify({'error': 'Liquidity Map not running'}), 503
        return jsonify(lm.get_current())
    
    @app.route('/api/liquidity/persistent')
    def api_liquidity_persistent():
        """Persistent walls (institutional levels)."""
        from detection.liquidity_map import get_liquidity_map
        lm = get_liquidity_map()
        if not lm:
            return jsonify({'error': 'Liquidity Map not running'}), 503
        return jsonify(lm.get_persistent_walls())
    
    @app.route('/api/liquidity/summary')
    def api_liquidity_summary():
        """Compact summary for dashboard."""
        from detection.liquidity_map import get_liquidity_map
        lm = get_liquidity_map()
        if not lm:
            return jsonify({'running': False})
        return jsonify(lm.get_summary())
    
    @app.route('/api/liquidity/bias-history')
    def api_liquidity_bias_history():
        """Bias history for chart. ?date=2026-04-05 (local date from browser)."""
        from detection.liquidity_map import HISTORY_DAYS
        db = get_db()
        
        req_date = request.args.get('date', '')
        
        # Scan today + past days + tomorrow (covers timezone differences)
        available = []
        for i in range(-1, HISTORY_DAYS + 1):
            d = (datetime.utcnow() - timedelta(days=i)).strftime('%Y-%m-%d')
            key = f'liq_bias_{d}'
            data = db.get_setting(key, [])
            if isinstance(data, list) and len(data) > 0:
                available.append({'date': d, 'points': len(data)})
        
        # Sort by date descending (newest first)
        available.sort(key=lambda x: x['date'], reverse=True)
        
        # If no data for requested date, use latest available
        data = db.get_setting(f'liq_bias_{req_date}', [])
        if (not isinstance(data, list) or len(data) == 0) and available:
            req_date = available[0]['date']
            data = db.get_setting(f'liq_bias_{req_date}', [])
            if not isinstance(data, list):
                data = []
        
        return jsonify({
            'date': req_date,
            'data': data,
            'available_days': available,
        })
    
    # ========================================
    # Market Analytics Routes (Stage 1: Heatmap)
    # ========================================
    
    @app.route('/market-analytics')
    def market_analytics_page():
        """Market Microstructure Analytics page with tabs."""
        return render_template('market_analytics.html')
    
    @app.route('/api/heatmap/liquidity')
    def api_heatmap_liquidity():
        """Liquidity Heatmap data — multi-symbol.

        Query params:
          symbol: default BTCUSDT
          hours:  int — time window (default 24, max 168 = 7d)
        """
        symbol = request.args.get('symbol', 'BTCUSDT').upper()
        if not symbol.endswith('USDT'):
            symbol += 'USDT'
        try:
            hours = int(request.args.get('hours', 24))
            hours = max(1, min(hours, 168))
        except:
            hours = 24

        # Prefer new multi-symbol HeatmapCollector. Fall back to legacy
        # BTC-only LiquidityMap when the collector hasn't started yet
        # (mostly for the first request after a cold deploy).
        from detection.heatmap_collector import get_heatmap_collector
        hc = get_heatmap_collector()
        if hc:
            return jsonify(hc.get_heatmap_data(symbol=symbol, hours=hours))

        from detection.liquidity_map import get_liquidity_map
        lm = get_liquidity_map()
        if not lm:
            return jsonify({'error': 'Heatmap not initialized', 'rows': []})
        return jsonify(lm.get_heatmap_data(hours=hours))

    @app.route('/api/heatmap/symbols')
    def api_heatmap_symbols():
        """List symbols currently tracked by HeatmapCollector, plus per-symbol
        last-seen status and the union of symbols that have any stored data.
        """
        from detection.heatmap_collector import get_heatmap_collector
        hc = get_heatmap_collector()
        configured = []
        status = {}
        if hc:
            st = hc.get_status()
            configured = st.get('symbols', [])
            status = st.get('last_results', {})

        stored = []
        try:
            stored = get_db().get_liq_heatmap_symbols()
        except Exception:
            pass

        # Union: configured first (preserve order), then any stored not yet listed
        seen = set(configured)
        union = list(configured)
        for s in stored:
            if s not in seen:
                seen.add(s)
                union.append(s)

        return jsonify({
            'configured': configured,
            'stored': stored,
            'all': union,
            'status': status,
        })

    @app.route('/api/heatmap/symbols/set', methods=['POST'])
    def api_heatmap_symbols_set():
        """Replace the tracked symbol list. Body: {symbols: ["BTCUSDT","ETHUSDT",...]}"""
        from detection.heatmap_collector import get_heatmap_collector
        hc = get_heatmap_collector()
        if not hc:
            return jsonify({'ok': False, 'reason': 'collector not initialized'})
        data = request.get_json() or {}
        items = data.get('symbols', []) or []
        if not isinstance(items, list):
            return jsonify({'ok': False, 'reason': 'symbols must be a list'})
        applied = hc.set_symbols(items)
        return jsonify({'ok': True, 'symbols': applied})

    @app.route('/api/heatmap/candles')
    def api_heatmap_candles():
        """Candles for the heatmap overlay.

        Query params:
          symbol:   default BTCUSDT
          interval: 1m|5m|15m|30m|1h|4h  (default 15m)
          hours:    1..168 (default 24)
        """
        symbol = request.args.get('symbol', 'BTCUSDT').upper()
        if not symbol.endswith('USDT'):
            symbol += 'USDT'
        interval = request.args.get('interval', '15m')
        try:
            hours = int(request.args.get('hours', 24))
            hours = max(1, min(hours, 168))
        except:
            hours = 24

        # Pick a sensible kline count for the chosen interval+window
        per_hour = {'1m': 60, '5m': 12, '15m': 4, '30m': 2, '1h': 1, '4h': 0.25}
        limit = int(min(1000, max(50, hours * per_hour.get(interval, 4))))

        try:
            from detection.market_data import get_market_data
            md = get_market_data()
            if md is None:
                return jsonify({'ok': False, 'reason': 'market_data unavailable',
                                 'candles': []})
            klines = md.fetch_klines(symbol, interval=interval, limit=limit)
            if not klines:
                return jsonify({'ok': True, 'candles': [], 'symbol': symbol,
                                 'interval': interval})
            # Normalize to {t,o,h,l,c} expected by the renderer
            candles = []
            for k in klines:
                t = k.get('t') or k.get('time') or k.get('open_time') or 0
                o = float(k.get('o') or k.get('open') or 0)
                h = float(k.get('h') or k.get('high') or 0)
                l = float(k.get('l') or k.get('low') or 0)
                c = float(k.get('c') or k.get('close') or k.get('p') or 0)
                if c == 0:
                    continue
                candles.append({'t': int(t), 'o': o, 'h': h, 'l': l, 'c': c})
            return jsonify({'ok': True, 'symbol': symbol, 'interval': interval,
                             'candles': candles})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e), 'candles': []})
    
    @app.route('/api/volume-profile')
    def api_volume_profile():
        """Volume Profile (POC / VAH / VAL) for a symbol.
        
        Query params:
          symbol: default BTCUSDT
          hours: 1-168 (default 24). Note: Binance 1m klines max ~25h per request.
          buckets: 20-100 (default 50)
        """
        from detection.volume_profile import build_volume_profile
        symbol = request.args.get('symbol', 'BTCUSDT').upper()
        if not symbol.endswith('USDT'):
            symbol += 'USDT'
        try:
            hours = int(request.args.get('hours', 24))
            hours = max(1, min(hours, 168))
        except:
            hours = 24
        try:
            buckets = int(request.args.get('buckets', 50))
            buckets = max(20, min(buckets, 100))
        except:
            buckets = 50
        
        return jsonify(build_volume_profile(symbol, hours=hours, buckets=buckets))
    
    @app.route('/api/whales/state')
    def api_whales_state():
        """Whale Tape state: recent large trades + stats.
        
        Query params:
          limit: max trades to return (default 100)
          window: stats window in minutes (default 60)
        """
        from detection.whale_tape import get_whale_tape
        wt = get_whale_tape()
        if not wt:
            return jsonify({'trades': [], 'stats': {}, 'running': False, 'error': 'Not initialized'})
        
        try:
            limit = int(request.args.get('limit', 100))
            limit = max(10, min(limit, 500))
        except:
            limit = 100
        try:
            window = int(request.args.get('window', 60))
            window = max(1, min(window, 1440))
        except:
            window = 60
        
        return jsonify(wt.get_state(limit=limit, window_minutes=window))
    
    @app.route('/api/whales/threshold', methods=['GET', 'POST'])
    def api_whales_threshold():
        """Get or set minimum trade size threshold (USD)."""
        from detection.whale_tape import get_whale_tape
        wt = get_whale_tape()
        if not wt:
            return jsonify({'ok': False, 'error': 'Not initialized'})
        
        if request.method == 'GET':
            return jsonify({'ok': True, 'threshold': wt.get_threshold()})
        
        data = request.get_json() or {}
        try:
            usd = int(data.get('threshold', 100000))
        except:
            return jsonify({'ok': False, 'error': 'Invalid threshold'})
        
        ok = wt.set_threshold(usd)
        return jsonify({'ok': ok, 'threshold': wt.get_threshold()})
    
    # ========================================
    # Position Exit Monitor Routes
    # ========================================
    
    @app.route('/api/exitmon/state')
    def api_exitmon_state():
        """Current Exit Monitor state for all tracked positions."""
        from detection.exit_monitor import get_exit_monitor
        em = get_exit_monitor()
        if not em:
            return jsonify({'positions': [], 'running': False})
        return jsonify(em.get_state())
    
    @app.route('/api/exitmon/settings', methods=['GET', 'POST'])
    def api_exitmon_settings():
        """Get or update Exit Monitor settings (weights, thresholds, etc)."""
        from detection.exit_monitor import get_exit_monitor
        em = get_exit_monitor()
        if not em:
            return jsonify({'ok': False, 'error': 'Not running'})
        if request.method == 'GET':
            return jsonify(em.get_settings())
        data = request.get_json() or {}
        ok = em.update_settings(data)
        return jsonify({'ok': ok, 'settings': em.get_settings()})
    
    @app.route('/api/exitmon/history')
    def api_exitmon_history():
        """Historical Exit Scores for charts."""
        from detection.exit_monitor import get_exit_monitor
        em = get_exit_monitor()
        if not em:
            return jsonify({'history': []})
        date = request.args.get('date', '')
        return jsonify(em.get_history(date))
    
    # ========================================
    # Webhook + Signal Validator Routes
    # ========================================
    
    @app.route('/webhook', methods=['POST'])
    def webhook():
        """Receive TradingView JSON → validate → store result."""
        try:
            import json as _json
            raw = request.get_data(as_text=True)
            data = _json.loads(raw) if raw else {}
            
            print(f"[WEBHOOK] 📥 {data.get('symbol','')} {data.get('action','')}")
            
            from detection.signal_validator import get_validator
            v = get_validator()
            if not v:
                return jsonify({'status': 'error', 'reason': 'Validator not initialized'}), 500
            
            result = v.validate(data)
            return jsonify(result)
        except Exception as e:
            print(f"[WEBHOOK] ❌ Error: {e}")
            return jsonify({'status': 'error', 'reason': str(e)}), 400
    
    @app.route('/api/validator/log')
    def api_validator_log():
        """Signal validation history."""
        from detection.signal_validator import get_validator
        v = get_validator()
        if not v:
            return jsonify({'log': []})
        return jsonify({'log': v.get_log()})
    
    @app.route('/api/validator/delete/<entry_id>', methods=['POST', 'DELETE'])
    def api_validator_delete(entry_id):
        """Delete a single entry."""
        from detection.signal_validator import get_validator
        v = get_validator()
        if not v:
            return jsonify({'ok': False})
        return jsonify({'ok': v.delete_entry(entry_id)})
    
    @app.route('/api/validator/clear', methods=['POST', 'DELETE'])
    def api_validator_clear():
        """Clear all entries."""
        from detection.signal_validator import get_validator
        v = get_validator()
        if not v:
            return jsonify({'ok': False})
        return jsonify({'ok': v.clear_all()})
    
    # ========================================
    # Volume Flow Routes
    # ========================================
    
    @app.route('/api/volume-flow/summary')
    def api_volume_flow_summary():
        from detection.volume_flow import get_volume_flow
        vf = get_volume_flow()
        if not vf:
            return jsonify({'running': False, 'has_data': False})
        return jsonify(vf.get_summary())
    
    @app.route('/api/volume-flow/history')
    def api_volume_flow_history():
        from detection.volume_flow import get_volume_flow
        vf = get_volume_flow()
        if not vf:
            return jsonify({'data': [], 'available_days': []})
        date = request.args.get('date', '')
        return jsonify(vf.get_history(date=date))
    
    # ========================================
    # Funding Rate Monitor Routes
    # ========================================
    
    @app.route('/api/funding/watchlist')
    def api_funding_watchlist():
        """Tracked coins with funding rate history."""
        from detection.funding_monitor import get_funding_monitor
        fm = get_funding_monitor()
        if not fm:
            return jsonify({'running': False, 'coins': [], 'total_tracked': 0})
        data = fm.get_watchlist()
        # Merge VSV (fuel) strength for coins FF currently tracks — CHEAP map
        # from the score cache (no per-coin compute). Coins without VSV data
        # simply won't carry mm_* fields (UI shows «—»).
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if ff:
                str_map = ff.get_fuel_strength_map()
                for c in (data.get('coins') or []):
                    fs = str_map.get(c.get('symbol'))
                    if fs:
                        c['mm_dir'] = fs.get('dir')
                        c['mm_str'] = fs.get('now')
                        c['mm_str_prev'] = fs.get('prev')
        except Exception as e:
            print(f"[Flask] funding VSV merge error: {e}")
        return jsonify(data)
    
    @app.route('/api/funding/remove/<symbol>', methods=['POST', 'DELETE'])
    def api_funding_remove(symbol):
        """Manually remove coin from watchlist."""
        from detection.funding_monitor import get_funding_monitor
        fm = get_funding_monitor()
        if not fm:
            return jsonify({'ok': False, 'error': 'Not running'})
        if not symbol.endswith('USDT'):
            symbol = symbol.upper() + 'USDT'
        else:
            symbol = symbol.upper()
        ok = fm.remove_coin(symbol)
        return jsonify({'ok': ok, 'symbol': symbol})
    
    @app.route('/api/funding/add/<symbol>', methods=['POST'])
    def api_funding_add(symbol):
        """Manually add coin to watchlist."""
        from detection.funding_monitor import get_funding_monitor
        fm = get_funding_monitor()
        if not fm:
            return jsonify({'ok': False, 'reason': 'Not running'})
        return jsonify(fm.add_coin(symbol))
    
    @app.route('/api/funding/toggle', methods=['GET', 'POST'])
    def api_funding_toggle():
        """Get or set Funding Scanner enabled state."""
        from detection.funding_monitor import get_funding_monitor
        fm = get_funding_monitor()
        if not fm:
            return jsonify({'ok': False, 'enabled': False, 'reason': 'Not initialized'})
        if request.method == 'GET':
            return jsonify({'ok': True, 'enabled': fm.is_enabled(), 'running': fm._running})
        data = request.get_json() or {}
        enabled = bool(data.get('enabled', True))
        fm.set_enabled(enabled)
        return jsonify({'ok': True, 'enabled': fm.is_enabled(), 'running': fm._running})

    @app.route('/api/funding/threshold', methods=['GET', 'POST'])
    def api_funding_threshold():
        """Get or set the Funding Scanner entry filters: entry threshold
        (%, negative) and minimum 24h volume (USD, 0 = off). Coins are tracked
        only when funding ≤ threshold AND 24h turnover ≥ min volume."""
        from detection.funding_monitor import get_funding_monitor
        fm = get_funding_monitor()
        if not fm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        if request.method == 'GET':
            return jsonify({'ok': True, 'threshold': fm._entry_threshold,
                            'min_volume': fm._min_volume})
        data = request.get_json() or {}
        if 'threshold' in data:
            fm.set_entry_threshold(data.get('threshold'))
        if 'min_volume' in data:
            fm.set_min_volume(data.get('min_volume'))
        # Apply the new filters immediately instead of waiting for the next
        # scan cycle (~5 min), so the user sees results right away.
        fm.trigger_rescan()
        return jsonify({'ok': True, 'threshold': fm._entry_threshold,
                        'min_volume': fm._min_volume})

    @app.route('/api/liqmap/power', methods=['GET', 'POST'])
    def api_liqmap_power():
        """Full on/off switch for the 💧 Liquidity Map module. Persisted
        in DB. When OFF: the frontend panel stops all its polling loops
        and hides its content, and the data endpoints below short-circuit
        so the background daemons aren't queried for a hidden panel."""
        db = get_db()
        if request.method == 'POST':
            data = request.get_json() or {}
            enabled = bool(data.get('enabled', True))
            db.set_setting('liqmap_module_enabled', 'true' if enabled else 'false')
            return jsonify({'ok': True, 'enabled': enabled})
        cur = str(db.get_setting('liqmap_module_enabled', 'true')).lower()
        return jsonify({'ok': True, 'enabled': cur in ('true', '1')})
    
    @app.route('/api/liquidity/toggle', methods=['GET', 'POST'])
    def api_liquidity_toggle():
        """Get or set Liquidity Map enabled state."""
        from detection.liquidity_map import get_liquidity_map
        lm = get_liquidity_map()
        if not lm:
            return jsonify({'ok': False, 'enabled': False, 'reason': 'Not initialized'})
        if request.method == 'GET':
            return jsonify({'ok': True, 'enabled': lm.is_enabled(), 'running': lm._running})
        data = request.get_json() or {}
        enabled = bool(data.get('enabled', True))
        lm.set_enabled(enabled)
        return jsonify({'ok': True, 'enabled': lm.is_enabled(), 'running': lm._running})
    
    @app.route('/api/volume-flow/toggle', methods=['GET', 'POST'])
    def api_volume_flow_toggle():
        """Get or set Volume Flow enabled state."""
        from detection.volume_flow import get_volume_flow
        vf = get_volume_flow()
        if not vf:
            return jsonify({'ok': False, 'enabled': False, 'reason': 'Not initialized'})
        if request.method == 'GET':
            return jsonify({'ok': True, 'enabled': vf.is_enabled(), 'running': vf._running})
        data = request.get_json() or {}
        enabled = bool(data.get('enabled', True))
        vf.set_enabled(enabled)
        return jsonify({'ok': True, 'enabled': vf.is_enabled(), 'running': vf._running})
    
    # ========================================
    # Smart Money Routes
    # ========================================
    
    @app.route('/smart-money')
    def smart_money_page():
        return render_template('smart_money.html')
    
    @app.route('/tickr')
    def tickr_page():
        return render_template('tickr.html')
    
    @app.route('/api/trade-archive/stats')
    def api_trade_archive_stats():
        """Counts of archived trades (permanent backtest dataset)."""
        try:
            db = get_db()
            return jsonify({
                'ok': True,
                'total': db.count_trade_archive(),
                'real': db.count_trade_archive(is_paper=False),
                'paper': db.count_trade_archive(is_paper=True),
            })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/trade-archive/clear', methods=['POST'])
    def api_trade_archive_clear():
        """Clear the trade archive. DESTRUCTIVE — requires explicit scope.
        Body: {"scope": "all"|"real"|"paper"}."""
        try:
            data = request.get_json(silent=True) or {}
            scope = data.get('scope', 'all')
            is_paper = None if scope == 'all' else (scope == 'paper')
            db = get_db()
            removed = db.clear_trade_archive(is_paper=is_paper)
            return jsonify({'ok': True, 'removed': removed, 'scope': scope})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/trade-archive/export')
    def api_trade_archive_export():
        """Export all trade archive data for analysis.

        Returns JSON with full dataset including entry snapshots.
        Query params:
          - limit: max trades to return (default 10000)
          - is_paper: 'true'/'false' to filter by type, omit for all
        """
        try:
            db = get_db()
            limit = int(request.args.get('limit', 10000))
            is_paper_str = request.args.get('is_paper')
            is_paper = None
            if is_paper_str is not None:
                is_paper = is_paper_str.lower() == 'true'

            trades = db.get_trade_archive(limit=limit, is_paper=is_paper)

            real = [t for t in trades if not t['is_paper']]
            paper = [t for t in trades if t['is_paper']]

            return jsonify({
                'ok': True,
                'total': len(trades),
                'real_count': len(real),
                'paper_count': len(paper),
                'trades': trades
            })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/trade-archive/toggle', methods=['POST'])
    def api_trade_archive_toggle():
        """Toggle trade archive collection on/off.

        Body: {"enabled": true/false}

        When enabled, all closed trades are saved to permanent archive.
        When disabled, trades only appear in Recent Closed (UI only, cap 500).
        """
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'TM not initialized'})

        data = request.get_json(silent=True) or {}
        enabled = bool(data.get('enabled', False))

        # Update setting
        tm.update_settings({'archive_trades': enabled})

        return jsonify({
            'ok': True,
            'archive_trades': enabled,
            'message': 'Archive enabled — trades will be saved for ML training' if enabled
                      else 'Archive disabled — trades only in Recent Closed list'
        })

    # ========== Fuel Auto-Filter (liquidation-fuel timed entries) ==========

    @app.route('/api/fuel-filter/state')
    def api_fuel_filter_state():
        """Live snapshot: settings + timers + open positions + recent closes.

        ⚡ `?sections=q4,fund` — ВАЖКІ секції, які реально потрібні викликачу.
        Сторінка /smart-money надсилає лише РОЗГОРНУТІ гармошки, тож згорнута
        Черга-4 / 💰 Funding більше не змушує сервер рахувати шари на кожен полл.
        Параметр НЕОБОВʼЯЗКОВИЙ: без нього віддається все, як і раніше — інфо-сайт
        та будь-який сторонній read-only споживач працюють без змін.
        """
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            _raw = request.args.get('sections')
            _sections = None
            if _raw is not None:
                _sections = {p.strip().lower() for p in _raw.split(',') if p.strip()}
            return jsonify(ff.get_state(sections=_sections))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ═══ 🎢 Фаза імпульсу (23.12): етапи пампу монет.
    def _pump():
        from detection.pump_phase import get_pump_radar, init_pump_radar
        return get_pump_radar() or init_pump_radar(db=get_db())

    @app.route('/api/pump/state')
    def api_pump_state():
        try:
            return jsonify(_pump().state())
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e), 'rows': []})

    @app.route('/api/pump/settings', methods=['POST'])
    def api_pump_settings():
        try:
            data = request.get_json(silent=True) or {}
            return jsonify({'ok': True, 'settings': _pump().update_settings(data)})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/pump/export')
    def api_pump_export():
        """⬇ Журнал сигналів Фази імпульсу з результатом тіні: CSV або JSON."""
        try:
            import csv, io, time as _t
            log = list(_pump()._log)
            if request.args.get('fmt') == 'json':
                return jsonify({'ok': True, 'rows': log})
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(['time_utc', 'symbol', 'stage', 'score', 'price', 'move_pct', 'result'])
            for x in log:
                w.writerow([_t.strftime('%Y-%m-%d %H:%M', _t.gmtime(x.get('t') or 0)), x.get('symbol'),
                            x.get('stage'), x.get('score'), x.get('price'), x.get('move'), x.get('res') or ''])
            from flask import Response
            return Response(buf.getvalue(), mimetype='text/csv',
                            headers={'Content-Disposition': 'attachment; filename=pump_signals.csv'})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ═══ 🚀 «Пробій із накопичення» (29.12): лише paper.
    def _sbk():
        from detection.spring_break import get_spring_break, init_spring_break
        return get_spring_break() or init_spring_break(db=get_db(), start_loop=False)

    @app.route('/api/spring-break/state')
    def api_spring_break_state():
        try:
            return jsonify(_sbk().state())
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/spring-break/settings', methods=['POST'])
    def api_spring_break_settings():
        try:
            st = _sbk().update_settings(request.get_json(silent=True) or {})
            return jsonify({'ok': True, 'settings': st})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ═══ 💰 «Funding — Моніторинг дисбалансу» (22.12, ЗАМІЩУЄ «Funding — Пружина»).
    def _fwatch():
        from detection.funding_watch import get_funding_watch, init_funding_watch
        return get_funding_watch() or init_funding_watch(db=get_db())

    @app.route('/api/funding-watch/state')
    def api_funding_watch_state():
        """Лише ЧИТАННЯ памʼяті рушія + де монета зараз (угода / черга)."""
        try:
            eng = _fwatch()
            if request.args.get('light'):
                return jsonify({'ok': True, 'enabled': eng.is_enabled()})
            st = eng.state()
            sides, queues = {}, {}
            try:
                from detection.fuel_filter import get_fuel_filter
                ff = get_fuel_filter()
                if ff is not None:
                    if hasattr(ff, '_mm_open_sides'):
                        sides = ff._mm_open_sides() or {}
                    if hasattr(ff, '_mm_queue_map'):
                        queues = ff._mm_queue_map() or {}
            except Exception:
                pass
            pv = {}
            try:
                from detection.pump_phase import get_pump_radar
                _pr = get_pump_radar()
                if _pr is not None:
                    pv = _pr.view([r['symbol'] for r in st.get('rows') or []])
            except Exception:
                pv = {}
            for r in st.get('rows') or []:
                r['pump'] = pv.get(r['symbol'])
                r['trade_side'] = sides.get(r['symbol'])
                r['queues'] = list(queues.get(r['symbol']) or [])
            return jsonify(st)
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e), 'rows': []})

    @app.route('/api/funding-watch/settings', methods=['POST'])
    def api_funding_watch_settings():
        """Тумблер рушія і поріг моніторингу: {enabled, show_min_pct}."""
        try:
            data = request.get_json(silent=True) or {}
            st = _fwatch().update_settings({k: data[k] for k in ('enabled', 'show_min_pct', 'main_sides', 'post_sides', 'sqz_sides',
                                                                     'paper', 'early', 'early_filter', 'max_risk_pct',
                                                                     'ext_short', 'ext_rate')
                                             if k in data})
            return jsonify({'ok': True, 'settings': st, 'saved': bool(st.get('saved', True))})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/funding-watch/remove', methods=['POST'])
    def api_funding_watch_remove():
        """22.12: ✕ видалити монету з моніторингу (сканер не поверне її 24 год)."""
        try:
            data = request.get_json(silent=True) or {}
            return jsonify(_fwatch().remove(data.get('symbol')))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/funding-watch/export')
    def api_funding_watch_export():
        """⬇ Тінь входів монітора (що дав би кожен ВХІД): CSV або JSON."""
        try:
            rows = _fwatch().export_rows()
            if request.args.get('fmt') == 'json':
                return jsonify({'ok': True, 'rows': rows})
            import csv
            import io
            from detection.funding_watch import SNAP_KEYS
            cols = ['symbol', 'side', 't', 'time_utc', 'entry', 'sl', 'tp', 'risk_pct', 'score',
                    'rate', 'res', 'r', 'mfe_r', 'exit', 'exit_t'] + ['s_' + k for k in SNAP_KEYS]
            from datetime import datetime, timezone
            for r in rows:
                try:
                    r['time_utc'] = datetime.fromtimestamp(float(r.get('t')), timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                except Exception:
                    r['time_utc'] = ''
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(cols)
            for r in rows:
                w.writerow([r.get(c, '') for c in cols])
            return Response(buf.getvalue(), mimetype='text/csv', headers={
                'Content-Disposition': 'attachment; filename=funding_watch_shadow.csv'})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ── 🔭 «Пружина — скан біржі» (08.11): РУЧНИЙ скан усіх USDT-перпів ──
    def _spring_scan_eng():
        from detection.spring_scan import get_spring_scan, init_spring_scan
        return get_spring_scan() or init_spring_scan(db=get_db(), start_loop=True)

    def _spring_wl_eng():
        from detection.spring_scan import get_spring_wl_scan, init_spring_wl_scan
        return get_spring_wl_scan() or init_spring_wl_scan(db=get_db(), start_loop=True)

    @app.route('/api/spring-wl-scan/run', methods=['POST'])
    def api_spring_wl_scan_run():
        """🌀 Ручний скан «Пружини» WATCHLIST — у фоні, через спільну чергу сканів."""
        try:
            return jsonify(_spring_wl_eng().start('ui'))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/spring-wl-scan/settings', methods=['POST'])
    def api_spring_wl_scan_settings():
        """{auto_on, auto_min} автоскану «Пружини» WATCHLIST."""
        try:
            data = request.get_json(silent=True) or {}
            return jsonify({'ok': True, 'settings': _spring_wl_eng().update_settings(
                {k: data[k] for k in ('auto_on', 'auto_min') if k in data})})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ── 📥 Історичний збір Binance / Bybit для навчання ШІ (29.12) ──
    @app.route('/api/hist/state', methods=['GET'])
    def api_hist_state():
        try:
            from detection.hist_collect import get_hist_collector
            return jsonify({'ok': True, **get_hist_collector().state()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/hist/start', methods=['POST'])
    def api_hist_start():
        try:
            from detection.hist_collect import get_hist_collector
            d = request.get_json(silent=True) or {}
            return jsonify(get_hist_collector().start(d.get('coins'), d.get('days')))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/hist/stop', methods=['POST'])
    def api_hist_stop():
        try:
            from detection.hist_collect import get_hist_collector
            return jsonify(get_hist_collector().stop())
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/hist/pack', methods=['POST'])
    def api_hist_pack():
        try:
            from detection.hist_collect import get_hist_collector
            d = request.get_json(silent=True) or {}
            return jsonify(get_hist_collector().pack_start(d.get('part_mb') or 20))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/hist/clear', methods=['POST'])
    def api_hist_clear():
        try:
            from detection.hist_collect import get_hist_collector
            return jsonify(get_hist_collector().clear())
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/hist/part/<int:n>', methods=['GET'])
    def api_hist_part(n):
        from flask import send_file
        from detection.hist_collect import get_hist_collector
        p = get_hist_collector().part_path(n)
        if not p:
            return jsonify({'ok': False, 'reason': 'частини немає — спершу «Запакувати»'}), 404
        return send_file(p, as_attachment=True, download_name=f'hist_part_{n:02d}.zip')

    @app.route('/api/spring-scan/state', methods=['GET'])
    def api_spring_scan_state():
        """Лише ЧИТАННЯ: налаштування, останній результат і живий прогрес."""
        import time
        try:
            st = _spring_scan_eng().state()
            sides, queues = {}, {}
            try:
                from detection.fuel_filter import get_fuel_filter
                ff = get_fuel_filter()
                if ff is not None:
                    if hasattr(ff, '_mm_open_sides'):
                        sides = ff._mm_open_sides() or {}
                    if hasattr(ff, '_mm_queue_map'):
                        queues = ff._mm_queue_map() or {}
            except Exception:
                pass
            _ad = None
            try:
                from detection.smc_scanner import get_smc_scanner
                _sc = get_smc_scanner()
                _ad = getattr(_sc, '_anom_dir', None) if _sc is not None else None
            except Exception:
                _ad = None
            for r in (st.get('result') or {}).get('rows') or []:
                r['trade_side'] = sides.get(r.get('symbol'))
                r['queues'] = list(queues.get(r.get('symbol')) or [])
                if callable(_ad):
                    r['adir'] = _adir_slim(_ad(r.get('symbol')))
            st['server_now'] = time.time()
            return jsonify(st)
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/spring-scan/run', methods=['POST'])
    def api_spring_scan_run():
        """Ручний запуск {exchange, min_vol_usd, select, mcap_top} — у фоні, через
        спільну чергу сканів."""
        try:
            data = request.get_json(silent=True) or {}
            return jsonify(_spring_scan_eng().start(data.get('exchange'), data.get('min_vol_usd'),
                                                    data.get('min_charge'),
                                                    select=data.get('select'),
                                                    mcap_top=data.get('mcap_top')))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/spring-scan/settings', methods=['POST'])
    def api_spring_scan_settings():
        """{exchange, select, min_vol_usd, mcap_top, min_charge, auto_on, auto_min,
        show_non_bybit}."""
        try:
            data = request.get_json(silent=True) or {}
            keys = ('exchange', 'min_vol_usd', 'min_charge', 'auto_on', 'auto_min',
                    'show_non_bybit', 'select', 'mcap_top')
            return jsonify({'ok': True, 'settings': _spring_scan_eng().update_settings(
                {k: data[k] for k in keys if k in data})})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/spring-scan/tg', methods=['POST'])
    def api_spring_scan_tg():
        """Кнопки 1H/4H рядка: {symbol, tfs: ['1h','4h']}."""
        try:
            data = request.get_json(silent=True) or {}
            return jsonify(_spring_scan_eng().set_tg(data.get('symbol'), data.get('tfs') or []))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/spring-scan/open', methods=['POST'])
    def api_spring_scan_open():
        """✋ {symbol, side?} — відкрити угоду по монеті з таблиці 🔭 Пружина —
        скан біржі. Напрямок — обраний людиною, інакше напрямок рядка
        (`row_side`: dir, інакше lean). Ворота не діють (✋ ручне), лишаються
        технічні умови; монета не з Bybit → відмова (бот торгує на Bybit)."""
        try:
            data = request.get_json(silent=True) or {}
            from detection import spring_scan as _ss
            from detection.fuel_filter import get_fuel_filter
            eng = _spring_scan_eng()
            row = eng.row_for(data.get('symbol'))
            ok, side, why = _ss.open_plan(row, data.get('side'))
            if not ok:
                return jsonify({'ok': False, 'symbol': str(data.get('symbol') or '').upper(),
                                'side': side, 'reason': why})
            ff = get_fuel_filter()
            if not ff or not hasattr(ff, 'hand_open'):
                return jsonify({'ok': False, 'reason': 'Fuel Filter не ініціалізовано'})
            note = (f"заряд {row.get('charge')} · напрямок рядка "
                    f"{_ss.row_side(row) or '⚖'}")
            return jsonify(ff.hand_open(row['symbol'], side, 'XSPR',
                                        '🔭 Пружина-скан', 'XSPR', note=note,
                                        price=row.get('price'), book=data.get('book')))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/spring/open', methods=['POST'])
    def api_spring_open():
        """✋ {symbol, side?} — відкрити угоду по монеті з таблиці 🌀 Пружина
        (WATCHLIST). Те саме правило, що в 🔭 скані (`open_plan`): бік обраний
        людиною, інакше напрямок рядка; ворота не діють (✋ ручне)."""
        try:
            data = request.get_json(silent=True) or {}
            from detection import spring_scan as _ss
            from detection.smc_scanner import get_smc_scanner
            from detection.fuel_filter import get_fuel_filter
            S = str(data.get('symbol') or '').upper().strip()
            sc = get_smc_scanner()
            row = None
            if S and sc is not None and hasattr(sc, 'spring_for'):
                row = (sc.spring_for([S]) or {}).get(S)
                if row is not None:
                    row = dict(row, symbol=S)
                    if row.get('state') == 'flat':
                        row['dir'] = None   # те саме правило, що в таблиці
            ok, side, why = _ss.open_plan(row, data.get('side'))
            if not ok:
                if not row:
                    why = 'монети немає в таблиці 🌀 Пружини'
                return jsonify({'ok': False, 'symbol': S, 'side': side, 'reason': why})
            ff = get_fuel_filter()
            if not ff or not hasattr(ff, 'hand_open'):
                return jsonify({'ok': False, 'reason': 'Fuel Filter не ініціалізовано'})
            note = (f"заряд {row.get('charge')} · напрямок рядка "
                    f"{_ss.row_side(row) or '⚖'}")
            return jsonify(ff.hand_open(S, side, 'SPR', '🌀 Пружина', 'SPR',
                                        note=note, price=row.get('price'),
                                        book=data.get('book')))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/spring-scan/remove', methods=['POST'])
    def api_spring_scan_remove():
        """✕ {symbol} — прибрати монету з таблиці; {all: true} — очистити таблицю."""
        try:
            data = request.get_json(silent=True) or {}
            eng = _spring_scan_eng()
            if data.get('all'):
                return jsonify(eng.clear())
            return jsonify(eng.remove(data.get('symbol')))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ── 🧾 Activity log (bot decisions on every signal) ──
    @app.route('/api/activity-log', methods=['GET'])
    def api_activity_log():
        """Recent bot-activity events (newest first). Query: limit, symbol, event."""
        try:
            from detection.activity_log import get_activity_log
            al = get_activity_log()
            limit = int(request.args.get('limit', 400) or 400)
            symbol = request.args.get('symbol') or None
            event = request.args.get('event') or None
            return jsonify({'ok': True, 'enabled': al.is_enabled(),
                            'count': al.count(),
                            'events': al.get(limit=limit, symbol=symbol, event=event)})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/activity-log/toggle', methods=['POST'])
    def api_activity_log_toggle():
        """Enable/disable the activity monitor. Body: {"enabled": true|false}."""
        try:
            from detection.activity_log import get_activity_log
            data = request.get_json(silent=True) or {}
            on = get_activity_log().set_enabled(bool(data.get('enabled')))
            # When turning the monitor ON, immediately stamp the CURRENT active
            # lever set so the chronology starts with «що саме задіяно».
            if on:
                try:
                    from detection.fuel_filter import get_fuel_filter
                    ff = get_fuel_filter()
                    if ff:
                        ff.log_active_config('увімкнено монітор', force=True)
                except Exception:
                    pass
            return jsonify({'ok': True, 'enabled': on})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/activity-log/clear', methods=['POST'])
    def api_activity_log_clear():
        try:
            from detection.activity_log import get_activity_log
            n = get_activity_log().clear()
            return jsonify({'ok': True, 'cleared': n})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/activity-log/delete', methods=['POST'])
    def api_activity_log_delete():
        """Delete specific events by id. Body: {"ids": [1,2,3]}."""
        try:
            from detection.activity_log import get_activity_log
            data = request.get_json(silent=True) or {}
            n = get_activity_log().delete(data.get('ids') or [])
            return jsonify({'ok': True, 'deleted': n})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/activity-log/export')
    def api_activity_log_export():
        """Analytical export that LINKS the 🧾 activity log to the closed-trade
        tables (real + paper). Events are grouped into SESSIONS (one per «signal»
        run of a coin), and each session is joined to the trade it produced,
        including that trade's full chronology (price/PnL/VSV/exhaustion series).

        format=json (default) → one self-contained object per session:
            {symbol, session_start/end, events[], trades[{is_shadow, …,
             chronology[]}]}  — nothing to cross-reference, no data confusion.
        format=csv → a FLAT events table with trade-link columns (real/paper PnL
            + exit reason + opened/closed times); the heavy chronology stays in
            JSON, where it can't be mixed up with event rows."""
        import time as _t
        from collections import defaultdict

        fmt = (request.args.get('format') or 'json').lower()
        try:
            from detection.activity_log import get_activity_log
            events = get_activity_log().get(limit=100000)   # newest-first, all
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

        # 📋 Pull CONFIG snapshots OUT of the per-coin stream: they aren't tied to
        # a symbol, so they'd pollute the trade sessions. Kept as a top-level
        # timeline of «which levers were active when» + the CURRENT snapshot.
        config_changes = [e for e in events if e.get('event') == 'config']
        events = [e for e in events if e.get('event') != 'config']
        active_config = None
        try:
            from detection.fuel_filter import get_fuel_filter
            _ff = get_fuel_filter()
            if _ff:
                active_config = _ff.active_config_summary()
        except Exception:
            active_config = None

        trades = {'real': [], 'shadow': []}
        try:
            from detection.trade_manager import get_trade_manager
            tm = get_trade_manager()
            if tm:
                trades = tm.export_closed_trades()
        except Exception:
            pass

        def _f(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        def _trade_export(c, is_shadow, is_open):
            hist = list(c.get('history') or [])
            # MAE (max adverse excursion) / MFE (peak) from the stored series +
            # record fields — key for SL / risk calibration.
            pnls = [h.get('pnl') for h in hist if h.get('pnl') is not None]
            mae = min(pnls) if pnls else c.get('mae_pnl_pct')
            mfe = c.get('peak_pnl_pct')
            if pnls:
                mfe = max([mfe] + pnls) if mfe is not None else max(pnls)
            # Derived calibration metrics.
            tit = None
            oa, ca = _f(c.get('opened_at')), _f(c.get('closed_at'))
            if oa is not None and ca is not None:
                tit = int(round(ca - oa))
            btp = None
            if hist and mfe is not None:
                for idx, h in enumerate(hist):
                    hp = h.get('pnl')
                    if hp is not None and hp >= mfe - 1e-9:
                        btp = idx
                        break
            return {
                'is_shadow': is_shadow,
                'is_open': is_open,
                'market': 'paper' if is_shadow else 'real',
                'status': 'open' if is_open else 'closed',
                'side': c.get('side'),
                'entry_price': c.get('entry_price'),
                'exit_price': c.get('exit_price'),
                'opened_at': c.get('opened_at'),
                'closed_at': c.get('closed_at'),
                'pnl_pct': c.get('pnl_pct'),
                'peak_pnl_pct': mfe,
                'mae_pnl_pct': mae,
                'exit_reason': c.get('reason'),
                'exit_reason_detail': c.get('reason_detail'),
                'ctr_open': c.get('ctr_open'),
                'ctr_close': c.get('ctr_close'),
                'entry_score': c.get('entry_score'),
                'exit_decision': c.get('exit_decision'),
                # 🔬 FF calibration fields (setup quality → outcome correlation).
                'ff_entry_score': c.get('ff_entry_score'),
                'queue_wait_sec': c.get('ff_queue_wait_sec'),
                'ctr_at_signal': c.get('ff_ctr_at_signal'),
                'ctr_at_open': c.get('ff_ctr_at_open'),
                'kind': c.get('ff_kind'),
                # Mature Decision Center at open — for FF-score vs Decision compare.
                'dec_score': c.get('ff_dec_score'),
                'dec_reco': c.get('ff_dec_reco'),
                'dec_verdict': c.get('ff_dec_verdict'),
                # Multi-TF CTR confluence at open (record-only, validation).
                'ctr_mtf_align': c.get('ff_ctr_mtf_align'),
                'ctr_mtf_trend': c.get('ff_ctr_mtf_trend'),
                'ctr_mtf_timing': c.get('ff_ctr_mtf_timing'),
                # ₿ session at open — to validate opening during a ₿ pause.
                'btc_at_open': c.get('ff_btc_at_open'),
                'btc_paused_at_open': c.get('ff_btc_paused_at_open'),
                'time_in_trade_sec': tit,
                'bars_to_peak': btp,
                # The chronology the closed-trade tables store, renamed for clarity.
                'chronology': hist,
            }

        # Index trades by symbol (both books, closed AND open).
        tindex = defaultdict(list)
        for is_shadow, key in ((False, 'real'), (True, 'shadow')):
            for c in trades.get(key, []) or []:
                tindex[str(c.get('symbol', '')).upper()].append((is_shadow, False, c))
        for is_shadow, key in ((False, 'open_real'), (True, 'open_shadow')):
            for c in trades.get(key, []) or []:
                tindex[str(c.get('symbol', '')).upper()].append((is_shadow, True, c))

        # Group events by symbol, then split each symbol's stream into sessions
        # at every «signal» event (same rule as the chart-marker tooltip).
        by_sym = defaultdict(list)
        for e in events:
            by_sym[(e.get('symbol') or '').upper()].append(e)

        sessions = []
        sid = 0
        for sym, evs in by_sym.items():
            evs = sorted(evs, key=lambda e: e.get('t') or 0)
            groups, cur = [], None
            # 🧵 ДЕ РІЖЕМО ЛАНЦЮГ. Раніше — ЛИШЕ на `signal`, без жодної межі
            # за часом. Наслідок в експорті (10.09): ORDIUSDT «blocked» об
            # 11:01 і «🆕 Новий OB» о 17:00 опинились в ОДНІЙ сесії — **через
            # 6 годин**, а `outcome` усього ланцюга став `ob_new`. Через це
            # здавалося, ніби «Сигнал» і «Новий OB» — те саме.
            #
            # ⚠️ `ob_new` — подія ІНШОЇ ПРИРОДИ: не крок життєвого циклу
            # угоди, а факт зміни СТРУКТУРИ на графіку (до того ж на ІНШОМУ
            # TF: 1H проти 15m у CHoCH). Вона вже винесена в окремий рядок у
            # 🧾 Лозі (`SOLO_EVENTS`), і експорт мусить робити ТЕ САМЕ —
            # інакше два подання того самого логу суперечать одне одному.
            _SOLO = {'ob_new', 'ai_scan', 'xspr_in'}
            _MAX_GAP = 3 * 3600     # розрив > 3 год — це вже інша історія
            _prev_t = None
            for e in evs:
                _t = e.get('t') or 0
                _solo = e.get('event') in _SOLO
                _gap = (_prev_t is not None and _t - _prev_t > _MAX_GAP)
                if (e.get('event') == 'signal' or cur is None
                        or _solo or _gap):
                    cur = []
                    groups.append(cur)
                cur.append(e)
                # ⚠️ Після solo-події наступна подія теж починає СВІЙ ланцюг —
                # інакше вона приклеїлась би вже до рядка «Новий OB» (той
                # самий найтонший момент, що й у таблиці логу).
                _prev_t = None if _solo else _t
                if _solo:
                    cur = None
            for g in groups:
                sid += 1
                start = g[0].get('t')
                end = g[-1].get('t')
                opened_ev = next((e for e in g if e.get('event') == 'opened'), None)
                anchor = _f((opened_ev or g[0]).get('t')) or 0.0
                # Link trades whose lifetime overlaps the session, or whose open
                # is within ~2h of the session's «opened» event. Keep the closest
                # real + closest paper (paper mirrors real → up to two).
                cand = []
                for is_shadow, is_open, c in tindex.get(sym, []):
                    oa = _f(c.get('opened_at'))
                    if oa is None:
                        continue
                    ca = _f(c.get('closed_at')) or oa
                    overlaps = (_f(start) is not None
                                and (start - 3600) <= oa <= (end + 3600))
                    near = abs(oa - anchor) <= 7200
                    if overlaps or near:
                        cand.append((abs(oa - anchor), is_shadow, is_open, c))
                cand.sort(key=lambda x: x[0])
                picked, seen = [], set()
                for _, is_shadow, is_open, c in cand:
                    # Prefer whichever (closed/open) is closest per book; one per book.
                    if is_shadow in seen:
                        continue
                    seen.add(is_shadow)
                    picked.append(_trade_export(c, is_shadow, is_open))
                # 🏁 Session outcome tag (funnel) + signal→open latency.
                ev_types = [e.get('event') for e in g]
                if 'opened' in ev_types:
                    outcome = 'opened'
                elif 'closed' in ev_types:
                    outcome = 'closed'
                elif 'ejected' in ev_types:
                    outcome = 'ejected'
                elif 'dropped' in ev_types:
                    outcome = 'dropped'
                elif 'queued' in ev_types:
                    outcome = 'queued'
                else:
                    outcome = (ev_types[-1] if ev_types else 'signal')
                sig_t = _f(start)
                open_ev = next((e for e in g if e.get('event') == 'opened'), None)
                latency = None
                if open_ev is not None and sig_t is not None:
                    _ot = _f(open_ev.get('t'))
                    if _ot is not None:
                        latency = int(round(_ot - sig_t))
                real_t = next((t for t in picked if not t['is_shadow']), None)
                paper_t = next((t for t in picked if t['is_shadow']), None)
                sessions.append({
                    'session_id': sid,
                    'symbol': sym,
                    'session_start': start,
                    'session_end': end,
                    'outcome': outcome,
                    'latency_sec': latency,
                    'real_pnl_pct': (real_t or {}).get('pnl_pct'),
                    'paper_pnl_pct': (paper_t or {}).get('pnl_pct'),
                    'events': g,
                    'trades': picked,
                })
        sessions.sort(key=lambda s: s.get('session_start') or 0)

        if fmt == 'csv':
            import csv as _csv
            import io as _io
            buf = _io.StringIO()
            w = _csv.writer(buf)

            def _iso0(t):
                try:
                    return datetime.fromtimestamp(float(t)).isoformat()
                except (TypeError, ValueError):
                    return ''
            # 📋 Leading section: the CURRENT active levers, then the timeline of
            # config changes — so the export starts with «що саме задіяно».
            if active_config:
                w.writerow(['# АКТИВНІ ПАРАМЕТРИ (на момент експорту)'])
                for grp in active_config.get('groups', []):
                    for it in grp.get('items', []):
                        w.writerow(['#', grp.get('title', ''), it.get('k', ''), it.get('v', '')])
                w.writerow([])
            if config_changes:
                w.writerow(['# ІСТОРІЯ ЗМІН ПАРАМЕТРІВ'])
                for e in sorted(config_changes, key=lambda x: x.get('t') or 0):
                    w.writerow(['#', _iso0(e.get('t')), e.get('detail', '')])
                w.writerow([])
            w.writerow(['session_id', 'outcome', 'latency_sec', 'time_iso', 'ts',
                        'symbol', 'side', 'event', 'source', 'detail',
                        'entry_score', 'ctr_stc', 'ctr_state', 'fuel_str',
                        'setup_score', 'setup_grade',
                        'su_struct', 'su_poi', 'su_zone', 'su_liq', 'su_mm',
                        'su_timing', 'su_context',
                        'trade_status', 'trade_opened_iso', 'trade_closed_iso',
                        'ff_entry_score', 'dec_score', 'dec_verdict',
                        'btc_at_open', 'btc_paused_open',
                        'queue_wait_sec', 'time_in_trade_sec',
                        'real_pnl_pct', 'real_mae_pct', 'real_exit_reason',
                        'paper_pnl_pct', 'paper_mae_pct', 'paper_exit_reason',
                        'hist_points'])

            def _iso(t):
                try:
                    return datetime.fromtimestamp(float(t)).isoformat()
                except (TypeError, ValueError):
                    return ''
            for s in sessions:
                real = next((t for t in s['trades'] if not t['is_shadow']), None)
                paper = next((t for t in s['trades'] if t['is_shadow']), None)
                any_tr = real or paper
                oa = _iso(any_tr['opened_at']) if any_tr else ''
                ca = _iso(any_tr['closed_at']) if any_tr else ''
                st = any_tr['status'] if any_tr else ''
                ff_es = (any_tr or {}).get('ff_entry_score', '') if any_tr else ''
                dsc = (any_tr or {}).get('dec_score', '') if any_tr else ''
                dvd = (any_tr or {}).get('dec_verdict', '') if any_tr else ''
                bao = (any_tr or {}).get('btc_at_open', '') if any_tr else ''
                bpo = (any_tr or {}).get('btc_paused_at_open', '') if any_tr else ''
                qw = (any_tr or {}).get('queue_wait_sec', '') if any_tr else ''
                tit = (any_tr or {}).get('time_in_trade_sec', '') if any_tr else ''
                hp = max((len(t['chronology']) for t in s['trades']), default=0)
                for e in s['events']:
                    x = e.get('x') or {}
                    w.writerow([
                        s['session_id'], s.get('outcome', ''), s.get('latency_sec', ''),
                        _iso(e.get('t')), e.get('t'),
                        e.get('symbol'), e.get('side'), e.get('event'),
                        e.get('source'), e.get('detail'),
                        x.get('entry_score', ''), x.get('ctr_stc', ''),
                        x.get('ctr_state', ''), x.get('fuel_str', ''),
                        x.get('setup_score', ''), x.get('setup_grade', ''),
                        x.get('su_struct', ''), x.get('su_poi', ''),
                        x.get('su_zone', ''), x.get('su_liq', ''), x.get('su_mm', ''),
                        x.get('su_timing', ''), x.get('su_context', ''),
                        st, oa, ca,
                        ff_es, dsc, dvd, bao, bpo, qw, tit,
                        real.get('pnl_pct') if real else '',
                        real.get('mae_pnl_pct') if real else '',
                        real.get('exit_reason') if real else '',
                        paper.get('pnl_pct') if paper else '',
                        paper.get('mae_pnl_pct') if paper else '',
                        paper.get('exit_reason') if paper else '',
                        hp,
                    ])
            csv_text = '﻿' + buf.getvalue()   # BOM → Excel UTF-8
            return Response(csv_text, mimetype='text/csv; charset=utf-8',
                            headers={'Content-Disposition':
                                     'attachment; filename=activity_log_linked.csv'})

        return jsonify({'ok': True, 'exported_at': _t.time(),
                        'session_count': len(sessions),
                        'trade_counts': {'real': len(trades.get('real') or []),
                                         'paper': len(trades.get('shadow') or [])},
                        # 📋 Which levers/filters are active NOW + their timeline.
                        'active_config': active_config,
                        'config_changes': config_changes,
                        'sessions': sessions})

    @app.route('/api/fuel-filter/readiness-log')
    def api_fuel_filter_readiness_log():
        """Read-only: recent «Готовність» (Queue-3) strategy decisions for
        analysis. Query params: limit (default 200), symbol, outcome
        (opened/hold/skipped)."""
        try:
            limit = min(int(request.args.get('limit', 200)), 2000)
        except (TypeError, ValueError):
            limit = 200
        symbol = request.args.get('symbol')
        outcome = request.args.get('outcome')
        try:
            db = get_db()
            rows = db.get_readiness_log(limit=limit, symbol=symbol, outcome=outcome)
            return jsonify({'ok': True, 'rows': rows, 'count': len(rows)})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/tg/topic-check', methods=['POST'])
    def api_tg_topic_check():
        """🩺 «Сповіщень немає» / «назва теми стара» — ПОКАЗАТИ, чому.

        Скарга 21.09: обидві несправності були мовчазні, і перевірити їх із
        боку користувача не було чим. Тут видно ВЕСЬ маршрут категорії (чат,
        тема, тумблер кабінету, остання відмова Telegram), а `test=1` реально
        шле пробне повідомлення ТИМ САМИМ шляхом, що й бот.
        """
        data = request.get_json(silent=True) or {}
        cat = str(data.get('category') or 'btc')
        send = bool(data.get('test'))
        try:
            from web.tg_bot import category_check
            return jsonify({'ok': True, **category_check(cat, send_test=send)})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/settings', methods=['POST'])
    def api_fuel_filter_settings():
        """Update settings. Body may include any of: enabled, duration_minutes,
        potential_threshold_pct, use_potential_exit, max_exhaustion_pct,
        skip_wait_coins. All persisted to DB and reloaded on boot."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            settings = ff.update_settings(data)
            return jsonify({'ok': True, 'settings': settings})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/toggle', methods=['POST'])
    def api_fuel_filter_toggle():
        """Enable/disable the filter. Body: {"enabled": true|false}."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            ff.set_enabled(bool(data.get('enabled', False)))
            return jsonify({'ok': True, 'settings': ff.get_settings()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/scan', methods=['POST'])
    def api_fuel_filter_scan():
        """Add/remove a symbol from the FF scan-list (whitelist of coins the
        Fuel Auto-Filter is allowed to scan). Body: {"symbol": "BTCUSDT",
        "on": true|false}. Returns the updated scan-list."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            symbol = data.get('symbol', '')
            on = bool(data.get('on', False))
            if not symbol:
                return jsonify({'ok': False, 'reason': 'symbol required'})
            scan_list = ff.set_scan(symbol, on)
            return jsonify({'ok': True, 'scan_list': scan_list,
                            'symbol': symbol.upper(), 'on': on})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/delete-timer', methods=['POST'])
    def api_fuel_filter_delete_timer():
        """Delete a specific timer. Body: {"symbol": "BTCUSDT"}."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            symbol = data.get('symbol', '')
            deleted = ff.delete_timer(symbol)
            return jsonify({'ok': True, 'deleted': deleted, 'symbol': symbol.upper()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/force-open', methods=['POST'])
    def api_fuel_filter_force_open():
        """Manually trigger position open for an active timer, bypassing the
        duration requirement. Body: {"symbol": "BTCUSDT"}."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            symbol = data.get('symbol', '')
            if not symbol:
                return jsonify({'ok': False, 'reason': 'symbol required'})
            result = ff.force_open_timer(symbol.upper())
            return jsonify(result)
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/clear-timers', methods=['POST'])
    def api_fuel_filter_clear_timers():
        """Clear all timers."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            count = ff.clear_all_timers()
            return jsonify({'ok': True, 'cleared': count})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/queue2/delete', methods=['POST'])
    def api_fuel_filter_queue2_delete():
        """Remove one coin from Queue 2 «⚡ CTR-зони». Body: {"symbol": "..."}."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            symbol = data.get('symbol', '')
            deleted = ff.delete_timer2(symbol)
            return jsonify({'ok': True, 'deleted': deleted, 'symbol': symbol.upper()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/queue2/clear', methods=['POST'])
    def api_fuel_filter_queue2_clear():
        """Clear Queue 2 «⚡ CTR-зони» entirely."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            count = ff.clear_all_timers2()
            return jsonify({'ok': True, 'cleared': count})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/queue3/delete', methods=['POST'])
    def api_fuel_filter_queue3_delete():
        """Remove one coin from Queue 3 «🎯 Готовність». Body: {"symbol": "..."}."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            symbol = data.get('symbol', '')
            deleted = ff.delete_timer3(symbol)
            return jsonify({'ok': True, 'deleted': deleted, 'symbol': symbol.upper()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/queue3/clear', methods=['POST'])
    def api_fuel_filter_queue3_clear():
        """Clear Queue 3 «🎯 Готовність» entirely."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            count = ff.clear_all_timers3()
            return jsonify({'ok': True, 'cleared': count})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/queue4/delete', methods=['POST'])
    def api_fuel_filter_queue4_delete():
        """Remove one coin from Queue 4 «🎯 Усі шари». Body: {"symbol": "..."}."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            symbol = data.get('symbol', '')
            deleted = ff.delete_timer4(symbol)
            return jsonify({'ok': True, 'deleted': deleted, 'symbol': symbol.upper()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/queue4/open', methods=['POST'])
    def api_fuel_filter_queue4_open():
        """✋ РУЧНЕ відкриття монети з Черги-4 (кнопка в таблиці).
        Body: {"symbol": "..."}. Напрямок береться із запису черги — відкриється
        рівно те, що показано в рядку. Ворота Черги-4 (збіг шарів, 🔁 повторна
        перевірка, «1 угода на 1H-OB») пропускаються: рішення ухвалює людина."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            symbol = (data.get('symbol') or '').strip().upper()
            if not symbol:
                return jsonify({'ok': False, 'reason': 'symbol required'})
            return jsonify(ff.force_open_queue4(symbol))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/mm-monitor/open', methods=['POST'])
    def api_fuel_filter_mm_group_open():
        """✋ ГРУПОВЕ відкриття обраних монет 🧮 VSV-монітора.
        Body: {"symbols": ["BTCUSDT", ...]}. Напрямок КОЖНОЇ монети — її власний
        живий VSV (те саме, що показано в рядку). Ворота черг пропускаються —
        рішення ухвалює людина; 🚦 головні кнопки напрямку і запобіжники `_open`
        лишаються. Відповідь несе результат ПО КОЖНІЙ монеті окремо."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            symbols = data.get('symbols') or []
            if not isinstance(symbols, list):
                return jsonify({'ok': False, 'reason': 'symbols must be a list'})
            # 🆕 `book='new'` — групове відкриття з блоку «VSV-Trend».
            # ⚡ `book='ctr'` — з блоку «VSV-CTR» (STC 1H+4H).
            # 🔮 `book='fc'` — з блоку «VSV-Local» (Forecast 1H+4H).
            _b = str(data.get('book') or '')
            # 🧠 `book='dec'` — з блоку «VSV-Decision» (вердикт банера Decision).
            # 🧩 `book='rdy'` — з блоку «VSV-Готовність» (SMC-грейд обох боків).
            book = _b if _b in ('new', 'ctr', 'fc', 'pull', 'dec', 'rdy', 'sbr') else 'old'
            return jsonify(ff.group_open(symbols, book=book))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ═══════ 🔔 SBR — сигнали Session Band Reversal 1H/4H (вимога 29.10) ═══
    def _wl_scan_state():
        try:
            return _spring_wl_eng().state()
        except Exception as e:
            return {'error': str(e)}

    @app.route('/api/spring-banner')
    def api_spring_banner():
        """⚖ Банер «SMC Forecast» (вимога 11.11): обидві «Пружини» + один
        спільний таймер. Рахує й веде бот; інфосайт читає ті самі числа."""
        try:
            from detection import spring_banner as _sb
            return jsonify(_sb.payload())
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)[:200]})

    def _adir_slim(a):
        """🧭 Напрямок за ⚠ аномаліями для рядка таблиці Пружини (ТЕ САМЕ, за
        чим судять ворота «Через Пружину»)."""
        if not isinstance(a, dict):
            return None
        return {k: a.get(k) for k in ('dir', 'state', 'up', 'dn', 'n', 'notes', 'last_t')}

    @app.route('/api/spring/state')
    def api_spring_state():
        """🌀 «Пружина» по монетах WATCHLIST (лише ЧИТАННЯ памʼяті сканера):
        заряд, напрямок, потенціал LONG/SHORT, вистріл + стан воріт «Через
        Пружину» і де монета зараз (угода / черга)."""
        import time   # у модулі `time` глобально НЕ імпортовано (кейс 29.10: NameError → вічне «Завантаження…»)
        try:
            from detection.smc_scanner import get_smc_scanner
            sc = get_smc_scanner()
            recs = sc.spring_for() if sc is not None and hasattr(sc, 'spring_for') else {}
            _ss = getattr(sc, '_settings', {}) or {}
            enabled = bool(_ss.get('spring_enabled', True))
            gate_on = enabled and bool(_ss.get('spring_gate_enabled', True))
            min_pot = _ss.get('spring_min_pot', 40)
            charge_gate_on = enabled and bool(_ss.get('spring_charge_gate_enabled', False))
            min_charge = _ss.get('spring_min_charge', 50)
            sides, queues = {}, {}
            try:
                from detection.fuel_filter import get_fuel_filter
                ff = get_fuel_filter()
                if ff is not None:
                    if hasattr(ff, '_mm_open_sides'):
                        sides = ff._mm_open_sides() or {}
                    if hasattr(ff, '_mm_queue_map'):
                        queues = ff._mm_queue_map() or {}
            except Exception:
                pass
            try:
                from detection import spring_coil as _spc
            except Exception:
                _spc = None
            rows, full = [], {}
            try:
                passmap = sc.spring_pass_map() if sc is not None and hasattr(sc, 'spring_pass_map') else {}
            except Exception:
                passmap = {}
            for sym, r in recs.items():
                r = dict(r)
                if _spc is not None and 'tension_long' not in r and r.get('box_hi') is not None:
                    # запис старішої версії (з минулого запуску) — добудувати
                    # проєкцію тими самими правилами, щоб до нового 1h-бару
                    # шкала, хід і напрямок не суперечили одне одному
                    try:
                        r.update(_spc.projection(r.get('price'), r.get('box_hi'), r.get('box_lo'),
                                                 r.get('atr') or 0.0, r.get('pot_long'),
                                                 r.get('pot_short'), r.get('fired'), r.get('charge')))
                    except Exception:
                        pass
                if r.get('state') == 'flat':
                    r['dir'] = None   # те саме правило, що в spring_coil.analyze
                full[sym] = r
                row = {'symbol': sym, **{k: r.get(k) for k in (
                    'state', 'label', 'charge', 'bias', 'dir', 'pot_long', 'pot_short',
                    'squeeze_bars', 'band', 'box_pct', 'vol_ratio', 'atr_rank',
                    'fired', 'price', 'bar_t', 'parts', 'restored',
                    'lean', 'released', 'lean_pp', 'prob_long', 'tgt_long', 'tgt_short',
                    'move_long_pct', 'move_short_pct', 'tension_long', 'tension_short',
                    'phase', 'atr_peak_ratio', 'move24_pct', 'unit_r')}}
                row['trade_side'] = sides.get(sym)
                row['queues'] = list(queues.get(sym) or [])
                _gp = passmap.get(sym) or {}
                row['gate_ok'] = bool(_gp.get('ok'))
                row['gate_side'] = _gp.get('side')
                row['gate_why'] = _gp.get('why') or ''
                row['adir'] = _adir_slim(_gp.get('adir'))
                rows.append(row)
            rows.sort(key=lambda x: -max(x.get('pot_long') or 0, x.get('pot_short') or 0))
            wl = len(sc.get_watchlist() or []) if sc is not None else 0
            stats = sc.spring_stats() if sc is not None and hasattr(sc, 'spring_stats') else {}
            _now = time.time()
            return jsonify({'ok': True, 'enabled': enabled, 'rows': rows, 'stats': stats,
                            'next_at': (int(_now // 3600) + 1) * 3600, 'server_now': _now,
                            'gate_on': gate_on, 'min_pot': min_pot,
                            'charge_gate_on': charge_gate_on, 'min_charge': min_charge,
                            'agg': (_spc.aggregate(full, total=len(full)) if _spc is not None else None),
                            'watchlist': wl, 'tf': '1h', 'ts': time.time(),
                            'wl_scan': _wl_scan_state(), 'dirstat': _spring_dirstat()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e), 'rows': []})

    def _spring_dirstat():
        import sys as _sys
        m = _sys.modules.get('detection.spring_dirstat')
        try:
            return m.summary() if m is not None else None
        except Exception:
            return None

    @app.route('/api/spring/dirstat-export')
    def api_spring_dirstat_export():
        """🧭 Журнал точності напрямку Пружини (09.12): CSV / JSON."""
        import sys as _sys, io, csv
        m = _sys.modules.get('detection.spring_dirstat')
        rows = m.rows() if m is not None else []
        if (request.args.get('fmt') or 'csv') == 'json':
            return jsonify({'ok': True, 'rows': rows})
        cols = ['kind', 'sym', 'src', 'dir', 'side', 'lean', 'prob_long', 'skew', 'charge',
                't', 'px', 'last', 'mfe', 'mae', 'm4', 'end', 'end_t', 'fire_side',
                'fire_match', 'fire_t', 'level', 'ok']
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
        return Response(buf.getvalue(), mimetype='text/csv',
                        headers={'Content-Disposition': 'attachment; filename=spring_dirstat.csv'})

    # 🖼 14.12: фірмове лого — ОДИН вибір на сервері (бот), інфосайт лише читає.
    SITE_LOGO_KEY = 'site_logo_variant'
    SITE_LOGOS = ('vector', 'pulse', 'vertex')

    @app.route('/api/site/logo', methods=['GET', 'POST'])
    def api_site_logo():
        db = get_db()
        if request.method == 'POST':
            try:
                from web.auth import current_user as _cu
                u = _cu()
            except Exception:
                u = None
            from flask import g as _g
            if not u or not getattr(u, 'is_admin', False) or getattr(_g, '_via_token', False):
                return jsonify({'ok': False, 'error': 'admin_only'}), 403
            v = str((request.get_json(silent=True) or {}).get('variant') or '')
            if v not in SITE_LOGOS:
                return jsonify({'ok': False, 'error': 'bad_variant'}), 400
            try:
                db.set_setting(SITE_LOGO_KEY, v)
            except Exception as e:
                return jsonify({'ok': False, 'error': str(e)[:120]}), 500
            return jsonify({'ok': True, 'variant': v})
        try:
            v = db.get_setting(SITE_LOGO_KEY, 'vector')
        except Exception:
            v = 'vector'
        return jsonify({'ok': True, 'variant': v if v in SITE_LOGOS else 'vector'})

    @app.route('/api/sbr/state')
    def api_sbr_state():
        """Стан рушія SBR: налаштування (вкл. монети з 🔔 Telegram), останні
        скани по TF, наступні закриття, журнал останніх сигналів. Лише ЧИТАННЯ."""
        try:
            from detection.sbr_signals import get_sbr_engine
            eng = get_sbr_engine()
            if not eng:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            return jsonify({'ok': True, **eng.state()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/sbr/settings', methods=['POST'])
    def api_sbr_settings():
        """Тумблери рушія: `enabled` (сам рушій) і `tg_enabled` (📨 у тему
        «🔔 Сигнали»)."""
        try:
            from detection.sbr_signals import get_sbr_engine
            eng = get_sbr_engine()
            if not eng:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            patch = {k: data[k] for k in ('enabled', 'tg_enabled', 'tg_1h', 'tg_4h', 'tg_tfs',
                                          'alarm_on', 'alarm_symbol', 'alarm_tf',
                                          'alarm_tfs', 'alarm_side', 'alarm_tm', 'alarm_src',
                                          'alarm_ai', 'vsv_on', 'score_1h_min', 'score_1h_max',
                                          'score_4h_min', 'score_4h_max')
                     if k in data}
            return jsonify({'ok': True, 'settings': eng.update_settings(patch)})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/sbr/vsv-test', methods=['POST'])
    def api_sbr_vsv_test():
        """🔷 Пробний фірмовий сигнал VSV у тему «🔔 Сигнали» (GIF)."""
        try:
            from detection.sbr_signals import get_sbr_engine
            eng = get_sbr_engine()
            if not eng:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            r = eng.vsv_test(str(data.get('side') or 'LONG'))
            return jsonify({'ok': bool(r.get('ok')), 'last': r,
                            'reason': r.get('note') or ''})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/sbr/tg-symbol', methods=['POST'])
    def api_sbr_tg_symbol():
        """Кнопка 🔔 у WATCHLIST: {symbol, on} — слати сигнали монети в Telegram."""
        try:
            from detection.sbr_signals import get_sbr_engine
            eng = get_sbr_engine()
            if not eng:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            data = request.get_json(silent=True) or {}
            sym = str(data.get('symbol') or '').upper().strip()
            if not sym:
                return jsonify({'ok': False, 'reason': 'немає символу'})
            tfs = data.get('tfs') if isinstance(data.get('tfs'), list) else None
            try:
                st = eng.set_tg_symbol(sym, bool(data.get('on')), tfs)
            except TypeError:
                st = eng.set_tg_symbol(sym, bool(data.get('on')))
            return jsonify({'ok': True, 'symbol': sym,
                            'on': sym in st['tg_symbols'],
                            'tg_symbols': st['tg_symbols'],
                            'tg_sym_tfs': st.get('tg_sym_tfs') or {}})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ═══════ 💧 СКАНЕР ЛІКВІДНОСТІ (власний рушій під 🧮 VSV-монітором) ═══
    @app.route('/api/liq-hunter/state')
    def api_liq_hunter_state():
        """Стан 💧 Сканера: таблиця відібраних монет + розклад останнього скану.
        Лише ЧИТАННЯ готового стану — жодних запитів до біржі тут немає."""
        try:
            from detection.liq_hunter import get_liq_hunter
            lh = get_liq_hunter()
            if not lh:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            return jsonify(lh.get_state())
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/liq-hunter/settings', methods=['POST'])
    def api_liq_hunter_settings():
        """Налаштування сканера (той самий блоб, що й читає рушій)."""
        try:
            from detection.liq_hunter import get_liq_hunter
            lh = get_liq_hunter()
            if not lh:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            s = lh.update_settings(request.get_json(silent=True) or {})
            return jsonify({'ok': True, 'settings': s})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/liq-hunter/scan', methods=['POST'])
    def api_liq_hunter_scan():
        """💧 Сканувати ЗАРАЗ (ручний запуск і оновлення даних).

        Іде тією самою спільною чергою сканів, що й періодичний скан, тож
        подвійне натискання не б'є по біржі двічі."""
        try:
            from detection.liq_hunter import get_liq_hunter
            lh = get_liq_hunter()
            if not lh:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            res = lh.scan('manual')
            st = lh.get_state()
            st['scan'] = res
            return jsonify(st)
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/queue4/clear', methods=['POST'])
    def api_fuel_filter_queue4_clear():
        """Clear Queue 4 «🎯 Усі шари» entirely."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            count = ff.clear_all_timers4()
            return jsonify({'ok': True, 'cleared': count})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/indicators/<symbol>')
    def api_fuel_filter_indicators(symbol):
        """Return key indicators for a symbol (forecast 1H/4H, fuel direction).
        Used by FF UI to show compact status row under each timer."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            indicators = ff.get_coin_indicators(symbol.upper())
            return jsonify({'ok': True, **indicators})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/fuel-filter/panel/<symbol>')
    def api_fuel_filter_panel(symbol):
        """Full FF decision-state for ONE symbol — drives the chart panel's
        second status row (fuel dir, exhaustion, verdict, timer, scan state)."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            status = ff.get_panel_status(symbol.upper())
            return jsonify({'ok': True, **status})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ========== Database Admin ==========

    @app.route('/database')
    def database_admin():
        """Database administration page."""
        return render_template('database_admin.html')

    @app.route('/api/db/analyze')
    def api_db_analyze():
        """Analyze database size and table usage."""
        from storage.db_models import engine
        from sqlalchemy import text

        # Bot's table prefixes
        BOT_PREFIXES = ['sob_', 'volumized_radar']

        def belongs_to_bot(table_name):
            return any(table_name.startswith(p) for p in BOT_PREFIXES)

        # Within the bot's tables, split СЛУЖБОВІ (logs / market snapshots /
        # liquidation & heatmap caches — high-volume, append-only telemetry)
        # from ДАНІ РОБОТИ БОТА (trades, order blocks, settings, state).
        def is_service(table_name):
            return _db_table_kind(table_name) == 'service'

        try:
            with engine.connect() as conn:
                # Get actual database size
                db_size_result = conn.execute(text("""
                    SELECT
                        pg_database_size(current_database()) AS db_size_bytes,
                        pg_size_pretty(pg_database_size(current_database())) AS db_size
                """))
                db_row = db_size_result.fetchone()
                actual_db_size_bytes = db_row[0]
                actual_db_size = db_row[1]

                # Get all tables with sizes (including indexes)
                result = conn.execute(text("""
                    SELECT
                        tablename,
                        pg_size_pretty(pg_total_relation_size('public.'||tablename)) AS size,
                        pg_total_relation_size('public.'||tablename) AS size_bytes,
                        pg_size_pretty(pg_relation_size('public.'||tablename)) AS table_size,
                        pg_relation_size('public.'||tablename) AS table_size_bytes,
                        pg_size_pretty(pg_total_relation_size('public.'||tablename) - pg_relation_size('public.'||tablename)) AS index_size,
                        pg_total_relation_size('public.'||tablename) - pg_relation_size('public.'||tablename) AS index_size_bytes
                    FROM pg_tables
                    WHERE schemaname = 'public'
                    ORDER BY pg_total_relation_size('public.'||tablename) DESC
                """))

                # Fast row-count ESTIMATES from the planner stats (reltuples).
                # Exact COUNT(*) per table full-scans every huge service table
                # and hangs the whole endpoint once the DB grows — the page then
                # shows "—" for everything. reltuples is instant and accurate
                # enough for a size dashboard. Fetched ONCE for all tables.
                row_counts = {}
                try:
                    est = conn.execute(text("""
                        SELECT c.relname, c.reltuples::bigint AS n
                        FROM pg_class c
                        JOIN pg_namespace ns ON ns.oid = c.relnamespace
                        WHERE ns.nspname = 'public' AND c.relkind = 'r'
                    """))
                    for _rn, _n in est:
                        row_counts[_rn] = max(0, int(_n or 0))
                except Exception:
                    row_counts = {}

                bot_tables = []
                foreign_tables = []
                bot_total = 0
                foreign_total = 0
                bot_indexes = 0
                foreign_indexes = 0
                bot_data_total = 0      # робочі дані стратегії
                bot_service_total = 0   # службові: логи/снапшоти/liq-кеші
                bot_research_total = 0  # 🔬 дослідження (у складі «даних»)

                for row in result:
                    table, size, size_bytes, table_size, table_size_bytes, index_size, index_size_bytes = row

                    # Row count = fast planner estimate (see row_counts above).
                    count = row_counts.get(table, 0)

                    table_info = {
                        'name': table,
                        'size': size,
                        'size_bytes': size_bytes,
                        'size_mb': round(size_bytes / (1024**2), 2),
                        'table_size': table_size,
                        'table_size_bytes': table_size_bytes,
                        'index_size': index_size,
                        'index_size_bytes': index_size_bytes,
                        'rows': count
                    }

                    if belongs_to_bot(table):
                        _kind = _db_table_kind(table)
                        _svc = (_kind == 'service')
                        table_info['category'] = _kind
                        table_info['label'] = _DB_TABLE_LABELS.get(table, '')
                        table_info['clearable'] = (table in _SERVICE_TABLES_TIME
                                                   or table in _RESEARCH_TABLES_TIME)
                        if _kind == 'research':
                            bot_research_total += size_bytes
                        bot_tables.append(table_info)
                        bot_total += size_bytes
                        bot_indexes += index_size_bytes
                        if _svc:
                            bot_service_total += size_bytes
                        else:
                            bot_data_total += size_bytes
                    else:
                        foreign_tables.append(table_info)
                        foreign_total += size_bytes
                        foreign_indexes += index_size_bytes

                total_bytes = bot_total + foreign_total
                overhead_bytes = actual_db_size_bytes - total_bytes

                return jsonify({
                    'ok': True,
                    'bot_tables': bot_tables,
                    'foreign_tables': foreign_tables,
                    'summary': {
                        'actual_db_size': actual_db_size,
                        'actual_db_size_bytes': actual_db_size_bytes,
                        'actual_db_mb': round(actual_db_size_bytes / (1024**2), 2),
                        'total_mb': round(total_bytes / (1024**2), 2),
                        'bot_mb': round(bot_total / (1024**2), 2),
                        'bot_data_mb': round(bot_data_total / (1024**2), 2),
                        'bot_service_mb': round(bot_service_total / (1024**2), 2),
                        'bot_research_mb': round(bot_research_total / (1024**2), 2),
                        'bot_data_pct': round(bot_data_total / actual_db_size_bytes * 100, 1) if actual_db_size_bytes > 0 else 0,
                        'bot_service_pct': round(bot_service_total / actual_db_size_bytes * 100, 1) if actual_db_size_bytes > 0 else 0,
                        'foreign_mb': round(foreign_total / (1024**2), 2),
                        'bot_indexes_mb': round(bot_indexes / (1024**2), 2),
                        'foreign_indexes_mb': round(foreign_indexes / (1024**2), 2),
                        'overhead_mb': round(overhead_bytes / (1024**2), 2),
                        'bot_pct': round(bot_total / actual_db_size_bytes * 100, 1) if actual_db_size_bytes > 0 else 0,
                        'foreign_pct': round(foreign_total / actual_db_size_bytes * 100, 1) if actual_db_size_bytes > 0 else 0,
                        'overhead_pct': round(overhead_bytes / actual_db_size_bytes * 100, 1) if actual_db_size_bytes > 0 else 0,
                    }
                })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/db/cleanup', methods=['POST'])
    def api_db_cleanup():
        """Perform database cleanup operations."""
        from storage.db_models import engine
        from sqlalchemy import text

        data = request.get_json() or {}
        action = data.get('action')  # 'foreign_tables' | 'event_logs' | 'trade_archive' | 'old_cache'
        table_name = data.get('table')  # specific table for foreign cleanup

        if not action:
            return jsonify({'ok': False, 'reason': 'action required'})

        try:
            with engine.connect() as conn:
                deleted_rows = 0
                freed_mb = 0

                if action == 'drop_table' and table_name:
                    # Drop specific foreign table
                    # Get size before dropping
                    size_res = conn.execute(text(f"""
                        SELECT pg_total_relation_size('public.{table_name}')
                    """))
                    freed_bytes = size_res.scalar() or 0
                    freed_mb = round(freed_bytes / (1024**2), 2)

                    conn.execute(text(f"DROP TABLE IF EXISTS {table_name} CASCADE"))
                    conn.commit()
                    return jsonify({
                        'ok': True,
                        'action': 'drop_table',
                        'table': table_name,
                        'freed_mb': freed_mb
                    })

                elif action == 'event_logs_old':
                    # Delete old event logs (>30 days)
                    result = conn.execute(text("""
                        DELETE FROM sob_event_logs
                        WHERE timestamp < NOW() - INTERVAL '30 days'
                    """))
                    deleted_rows = result.rowcount
                    conn.commit()

                elif action == 'event_logs_all':
                    # Delete ALL event logs
                    result = conn.execute(text("DELETE FROM sob_event_logs"))
                    deleted_rows = result.rowcount
                    conn.commit()

                elif action == 'readiness_log_old':
                    # Delete old «Готовність» (Queue-3) decision rows (>14 days)
                    result = conn.execute(text("""
                        DELETE FROM sob_readiness_log
                        WHERE timestamp < NOW() - INTERVAL '14 days'
                    """))
                    deleted_rows = result.rowcount
                    conn.commit()

                elif action == 'readiness_log_all':
                    # Delete ALL «Готовність» decision rows
                    result = conn.execute(text("DELETE FROM sob_readiness_log"))
                    deleted_rows = result.rowcount
                    conn.commit()

                elif action == 'trade_archive':
                    # Clear trade archive
                    result = conn.execute(text("DELETE FROM sob_trade_archive"))
                    deleted_rows = result.rowcount
                    conn.commit()

                elif action == 'old_cache':
                    # Кеші старші 7 днів. 🐞 Раніше DELETE шукав колонку `timestamp`,
                    # якої в цих таблицях НЕМАЄ (created_at / created_at_t), а помилка
                    # першої таблиці в спільній транзакції гасила решту — дія не
                    # видаляла нічого. Тепер — ті самі колонки, що й автоочистка.
                    for tbl in ('sob_order_blocks', 'sob_top100_ob_snapshots', 'sob_top100_ob_history'):
                        try:
                            deleted_rows += _db_prune_table(tbl, 7)
                        except Exception as _e:
                            print(f"[DB cleanup] {tbl} skip: {_e}")

                elif action in ('table_old', 'table_all'):
                    # Одна таблиця з білого списку (службові + 🔬 дослідження).
                    tbl = str(table_name or '')
                    if tbl not in _SERVICE_TABLES_TIME and tbl not in _RESEARCH_TABLES_TIME:
                        return jsonify({'ok': False, 'reason': f'таблицю {tbl or "?"} чистити не можна'})
                    try:
                        days = int(data.get('days', 30) or 30)
                    except (TypeError, ValueError):
                        days = 30
                    deleted_rows += _db_prune_table(tbl, days, wipe_all=(action == 'table_all'))

                elif action in ('service_old', 'service_all'):
                    # СЛУЖБОВІ дані (логи/снапшоти/liquidation/heatmap) — головне
                    # джерело росту БД. Логіка спільна з авто-очисткою.
                    try:
                        days = int(data.get('days', 3) or 3)
                    except (TypeError, ValueError):
                        days = 3
                    deleted_rows += _db_service_cleanup(
                        keep_days=days, wipe_all=(action == 'service_all'))

                elif action == 'vacuum_full':
                    # VACUUM FULL to actually reclaim disk space and return it to OS
                    # WARNING: This locks the entire database and can take 5-15 minutes
                    from sqlalchemy import create_engine
                    vacuum_engine = create_engine(
                        engine.url,
                        isolation_level='AUTOCOMMIT'
                    )
                    with vacuum_engine.connect() as vacuum_conn:
                        vacuum_conn.execute(text("VACUUM FULL ANALYZE"))
                    vacuum_engine.dispose()

                    return jsonify({
                        'ok': True,
                        'action': 'vacuum_full',
                        'message': 'VACUUM FULL completed - disk space reclaimed and returned to OS'
                    })

                else:
                    return jsonify({'ok': False, 'reason': 'unknown action'})

                return jsonify({
                    'ok': True,
                    'action': action,
                    'deleted_rows': deleted_rows,
                    'freed_mb': freed_mb
                })

        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/db/autoclean', methods=['GET', 'POST'])
    def api_db_autoclean():
        """Get/set the automatic service-data cleanup config."""
        db = get_db()
        if request.method == 'POST':
            body = request.get_json() or {}
            if 'enabled' in body:
                db.set_setting('db_autoclean_enabled', 'true' if body['enabled'] else 'false')
            if 'interval_days' in body:
                try:
                    db.set_setting('db_autoclean_interval_days',
                                   str(max(1, min(90, int(body['interval_days'])))))
                except (TypeError, ValueError):
                    pass
            if 'keep_days' in body:
                try:
                    db.set_setting('db_autoclean_keep_days',
                                   str(max(1, min(90, int(body['keep_days'])))))
                except (TypeError, ValueError):
                    pass
            if 'vacuum' in body:
                db.set_setting('db_autoclean_vacuum', 'true' if body['vacuum'] else 'false')
        try:
            last = float(db.get_setting('db_autoclean_last_ts', 0) or 0)
        except (TypeError, ValueError):
            last = 0
        return jsonify({
            'ok': True,
            'enabled': str(db.get_setting('db_autoclean_enabled', 'true')).lower() in ('true', '1'),
            'interval_days': int(db.get_setting('db_autoclean_interval_days', 1) or 1),
            'keep_days': int(db.get_setting('db_autoclean_keep_days', 3) or 3),
            'vacuum': str(db.get_setting('db_autoclean_vacuum', 'true')).lower() in ('true', '1'),
            'last_ts': last,
        })

    @app.route('/api/sm/data-source')
    def api_sm_data_source():
        """Report active analytics source + live API health of BOTH
        exchanges, so the UI can show whether Binance/Bybit are reachable
        or blocked."""
        try:
            from detection import exchange_router as xr
            avail = xr.binance_available()
            xr.bybit_available()  # refresh bybit flag (cached)
            h = xr.health()
            return jsonify({
                'ok': True,
                'active': 'binance' if avail else 'bybit',
                'binance_ok': h.get('binance_ok'),
                'binance_reason': h.get('binance_reason'),
                'bybit_ok': h.get('bybit_ok'),
                'bybit_reason': h.get('bybit_reason'),
            })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/sm/bias')
    def api_sm_bias():
        """Trade-bias verdict (LONG / SHORT / WAIT) for one symbol, by
        combining the signals the bot already computes:

          DIRECTION (where):
            • forecast 1H + 4H  — must AGREE on a side
            • squeeze fuel dir  — liq pool magnet (long/short/balanced)
            • book imbalance    — bid vs ask weight
          TRUST (whether now):
            • manipulation      — MIXED / high % ⇒ don't trust the book
            • sentiment         — contrarian damp at crowd extremes

        Verdict logic: direction needs forecast TF-agreement AND fuel not
        balanced, both pointing the same way. Trust gates can downgrade a
        directional setup to WAIT. Returns components + 'reasons' so the
        UI board can show what matched / what's missing.
        """
        import time as _t
        symbol = request.args.get('symbol', 'BTCUSDT').upper().strip()
        if symbol.endswith('.P'):
            symbol = symbol[:-2]
        # Watchlist consensus comes from the frontend (markers live there).
        # Package the query params into a dict the shared computer accepts.
        wl = None
        wl_src = (request.args.get('wl_src') or '').strip()
        if wl_src and request.args.get('wl_long') is not None:
            try:
                wl = {'src': wl_src,
                      'n_long': int(request.args.get('wl_long', 0)),
                      'n_short': int(request.args.get('wl_short', 0)),
                      'n_flat': int(request.args.get('wl_flat', 0))}
            except Exception:
                wl = None
        # Cache the consensus so the server-side Auto-gate loop can use it
        # when the browser is closed (with its own staleness guard).
        if wl is not None:
            try:
                import json as _wlj
                get_db().set_setting('sm_wl_consensus_cache', _wlj.dumps(
                    {**wl, 'ts': _t.time()}))
            except Exception:
                pass
        return jsonify(compute_bias(get_db(), symbol, wl))
    
    @app.route('/api/sm/auto-gate', methods=['GET', 'POST'])
    def api_sm_auto_gate():
        """Get/set the server-side Auto-gate state. Persisted in DB and
        restored on boot; a background loop applies the verdict to the
        side gates 24/7 (even with no browser open)."""
        from detection.auto_gate import get_auto_gate
        ag = get_auto_gate()
        if ag is None:
            return jsonify({'ok': False, 'reason': 'auto-gate not initialized'})
        if request.method == 'POST':
            body = request.get_json() or {}
            if 'enabled' in body:
                ag.set_enabled(bool(body['enabled']))
            if 'mode' in body:
                ag.set_mode(str(body['mode']))
            if 'close_on_wait' in body:
                ag.set_close_on_wait(bool(body['close_on_wait']))
            if 'wait_hysteresis' in body:
                ag.set_wait_hysteresis(body['wait_hysteresis'])
            if 'symbol' in body and body['symbol']:
                sym = str(body['symbol']).upper().strip()
                if sym.endswith('.P'):
                    sym = sym[:-2]
                get_db().set_setting('sm_bias_symbol', sym)
            if 'use_watchlist_consensus' in body:
                get_db().set_setting('sm_use_watchlist_consensus',
                                     'true' if bool(body['use_watchlist_consensus']) else 'false')
            status = ag.status()
            # Add watchlist consensus toggle state to status
            status['use_watchlist_consensus'] = str(get_db().get_setting(
                'sm_use_watchlist_consensus', 'true')).lower() in ('true', '1')
            return jsonify({'ok': True, **status})
        status = ag.status()
        status['use_watchlist_consensus'] = str(get_db().get_setting(
            'sm_use_watchlist_consensus', 'true')).lower() in ('true', '1')
        return jsonify({'ok': True, **status})

    @app.route('/api/sm/dir-alert', methods=['GET', 'POST'])
    def api_sm_dir_alert():
        """Пер-монетні TG-оповіщення про зміну напрямку (1H/4H).
        GET  → {ok, enabled_coins, coins, running} (стан усіх увімкнених монет);
               ?symbol=SYM → додає {symbol, enabled} для конкретної монети.
        POST {symbol, enabled} → увімкнути/вимкнути для однієї монети."""
        from detection.dir_alert import get_dir_alert
        da = get_dir_alert()
        if da is None:
            return jsonify({'ok': False, 'reason': 'dir-alert not initialized'})
        if request.method == 'POST':
            body = request.get_json() or {}
            sym = str(body.get('symbol') or '').upper().strip()
            if not sym:
                return jsonify({'ok': False, 'reason': 'no symbol'})
            res = da.set_enabled(sym, bool(body.get('enabled')))
            return jsonify({'ok': bool(res.get('ok')), **da.status(),
                            'symbol': res.get('symbol'),
                            'enabled': res.get('enabled')})
        out = {'ok': True, **da.status()}
        sym = str(request.args.get('symbol') or '').upper().strip()
        if sym.endswith('.P'):
            sym = sym[:-2]
        if sym:
            out['symbol'] = sym
            out['enabled'] = da.is_enabled(sym)
        return jsonify(out)

    @app.route('/api/sentiment')
    def api_sentiment():
        """Exchange-wide LONG vs SHORT mood (%). Default Binance.

        ⚠️ ФОЛБЕК: Binance регулярно блокує IP дата-центрів (418/451), і тоді
        банер просто гас із «Дані недоступні». Тому за потреби мовчки беремо
        другу біржу, а ВІДДАЄМО реальне джерело в полі `exchange` — підпис на
        сторінці малюється з нього, тож ніколи не бреше про походження цифр.
        """
        from detection.market_sentiment import get_sentiment
        exch = (request.args.get('exchange') or 'binance').lower()
        fb = (request.args.get('fallback') or '').lower()
        out = get_sentiment(exch)
        if not out.get('ok') and fb and fb != exch:
            alt = get_sentiment(fb)
            if alt.get('ok'):
                alt['fallback_from'] = exch
                return jsonify(alt)
        return jsonify(out)
    
    @app.route('/api/exchange/ping')
    def api_exchange_ping():
        """Lightweight connectivity check to an exchange's public API. Used by the
        Tickr page «Підключитися» button + status indicator. Returns
        {ok, exchange, status, latency_ms} (ok=False + error on failure)."""
        import time as _t
        import requests as _rq
        ex = (request.args.get('exchange') or 'binance').lower()
        # Бʼємо в РЕАЛЬНИЙ data-ендпоінт (той самий тип, що й Fetch), а не в
        # тривіальний /ping — інакше індикатор бреше: /ping може віддавати 200,
        # а data-ендпоінт — 418 (Binance блокує IP дата-центрів Render).
        urls = {
            'binance': 'https://fapi.binance.com/fapi/v1/ticker/24hr?symbol=BTCUSDT',
            'bybit':   'https://api.bybit.com/v5/market/tickers?category=linear&symbol=BTCUSDT',
            'mexc':    'https://contract.mexc.com/api/v1/contract/ticker?symbol=BTC_USDT',
            'bingx':   'https://open-api.bingx.com/openApi/swap/v2/quote/ticker?symbol=BTC-USDT',
        }
        url = urls.get(ex, urls['binance'])
        t0 = _t.time()
        try:
            r = _rq.get(url, timeout=6)
            blocked = r.status_code in (418, 451, 403)
            out = {'ok': r.status_code == 200, 'exchange': ex,
                   'status': r.status_code,
                   'latency_ms': int((_t.time() - t0) * 1000)}
            if blocked:
                out['error'] = f'HTTP {r.status_code} — біржа блокує IP сервера'
            elif r.status_code != 200:
                out['error'] = f'HTTP {r.status_code}'
            return jsonify(out)
        except Exception as e:
            return jsonify({'ok': False, 'exchange': ex, 'error': str(e)[:140],
                            'latency_ms': int((_t.time() - t0) * 1000)})

    @app.route('/api/tickr/fetch', methods=['POST'])
    def api_tickr_fetch():
        """Fetch+filter instruments for an exchange + categories.
        Body: {exchange, categories[], active_only, reverse}."""
        from detection import tickr_core
        data = request.get_json() or {}
        return jsonify(tickr_core.fetch(
            exchange=data.get('exchange', ''),
            categories=data.get('categories', []),
            active_only=bool(data.get('active_only', True)),
            reverse=bool(data.get('reverse', False))))
    
    @app.route('/api/tickr/snapshot', methods=['GET', 'POST'])
    def api_tickr_snapshot():
        """Per (exchange|categories) stored snapshot used for diff/watch.
        GET ?key=  → stored envelope. POST {key, envelope} → save."""
        import json as _json
        db = get_db()
        if request.method == 'POST':
            body = request.get_json() or {}
            key = body.get('key', '')
            env = body.get('envelope')
            if not key or env is None:
                return jsonify({'ok': False, 'reason': 'key+envelope required'})
            db.set_setting(f'tickr_snap::{key}', _json.dumps(env))
            return jsonify({'ok': True})
        key = request.args.get('key', '')
        raw = db.get_setting(f'tickr_snap::{key}', '')
        if not raw:
            return jsonify({'ok': True, 'envelope': None})
        try:
            return jsonify({'ok': True, 'envelope': _json.loads(raw)})
        except Exception:
            return jsonify({'ok': True, 'envelope': None})
    
    @app.route('/api/tickr/diff', methods=['POST'])
    def api_tickr_diff():
        """Diff a fresh symbol list against the stored snapshot for a key.
        Body: {old_symbols[], new_symbols[]}."""
        from detection import tickr_core
        data = request.get_json() or {}
        return jsonify({'ok': True, **tickr_core.diff(
            data.get('old_symbols', []), data.get('new_symbols', []))})
    
    @app.route('/api/tickr/top-active', methods=['POST'])
    def api_tickr_top_active():
        """Rank instruments by live activity (volume / spike / change /
        trades / OI / funding). For 'spike', merges the stored snapshot's
        per-symbol volume as the baseline."""
        from detection import tickr_core
        import json as _json
        data = request.get_json() or {}
        exchange = data.get('exchange', '')
        cats = data.get('categories', [])
        sort_by = data.get('sort_by', 'vol_usd')
        # For spike: load baseline volumes from the stored snapshot, if any
        baseline = {}
        if sort_by == 'spike':
            cats_key = ','.join(sorted(c.lower() for c in cats))
            raw = get_db().get_setting(f'tickr_act_snap::{exchange}|{cats_key}', '')
            if raw:
                try:
                    baseline = _json.loads(raw)
                except Exception:
                    baseline = {}
        # Min 24h volume filter — UI sends millions of USD.
        try:
            _min_vol_musd = float(data.get('min_vol_musd', 0) or 0)
        except (TypeError, ValueError):
            _min_vol_musd = 0.0
        res = tickr_core.top_active(
            exchange=exchange, categories=cats, sort_by=sort_by,
            top_n=int(data.get('top_n', 20)),
            active_only=bool(data.get('active_only', True)),
            min_vol_usd=_min_vol_musd * 1_000_000)
        # merge baseline + re-sort if spike requested and baseline exists
        if sort_by == 'spike' and baseline and res.get('ok'):
            for r in res['symbols']:
                bv = baseline.get(r['symbol'], 0)
                r['baseline_vol'] = bv
                r['spike'] = (r['vol_usd'] / bv) if bv else 0.0
            res['symbols'].sort(key=lambda r: r.get('spike', 0), reverse=True)
        return jsonify(res)
    
    @app.route('/api/tickr/save-activity-baseline', methods=['POST'])
    def api_tickr_save_activity_baseline():
        """Store current per-symbol volumes as the spike baseline."""
        from detection import tickr_core
        import json as _json
        data = request.get_json() or {}
        exchange = data.get('exchange', '')
        cats = data.get('categories', [])
        res = tickr_core.top_active(exchange, cats, sort_by='vol_usd',
                                    top_n=100, active_only=True)
        if not res.get('ok'):
            return jsonify(res)
        vols = {r['symbol']: r['vol_usd'] for r in res['symbols']}
        cats_key = ','.join(sorted(c.lower() for c in cats))
        get_db().set_setting(f'tickr_act_snap::{exchange}|{cats_key}',
                             _json.dumps(vols))
        return jsonify({'ok': True, 'saved': len(vols)})
    
    @app.route('/api/tickr/liquidity-scan', methods=['POST'])
    def api_tickr_liquidity_scan():
        """💧 Разовий скан ліквідності по списку монет обраної біржі.

        Повертає монети, відсортовані за ПЕРЕКОСОМ ліквідності: куди тягне
        маса рівнів ліквідації і де магніти. Це МОМЕНТАЛЬНИЙ ЗРІЗ із
        поточного OI (див. `detection/liq_scan.py`), а не жива liq-map —
        вона будується на приросту OI і є лише для монет, які демон веде.

        Body: {exchange, top_n, min_vol_usd, min_oi_usd, bars, sort_by,
               universe}
        `universe='watchlist'` → сканується РІВНО watchlist бота; `top_n` і
        пороги обігу/OI при цьому НЕ застосовуються (список склала людина).

        ⚠️ Watchlist читає САМЕ ЦЕЙ маршрут, а не `liq_scan`: модуль лишається
        без залежності від сканера (його беруть ізольовані тести), а джерело
        списку — те саме `scanner.get_watchlist()`, що малює сторінку.
        """
        from detection import liq_scan
        d = request.get_json() or {}

        def _num(k, dflt):
            try:
                return float(d.get(k, dflt))
            except (TypeError, ValueError):
                return dflt
        _uni = str(d.get('universe') or 'top').lower()
        _syms = None
        if _uni == 'watchlist':
            try:
                from detection.smc_scanner import get_smc_scanner
                _sc = get_smc_scanner()
                _syms = list(_sc.get_watchlist()) if _sc else []
            except Exception as e:
                return jsonify({'ok': False,
                                'reason': f'watchlist недоступний: {e}'})
            if not _syms:
                return jsonify({'ok': False, 'universe': 'watchlist',
                                'reason': 'watchlist порожній (сканер ще не '
                                          'піднявся або список не заданий)'})
        try:
            # ⏳ ЧЕРЕЗ СПІЛЬНУ ЧЕРГУ СКАНІВ (вимога 18.09): за раз біржу
            # сканує РІВНО один процес на весь бот. Подвійний клік по
            # «Сканувати» не дає подвійного залпу — другий запит чекає на той
            # самий результат (дедуп за іменем завдання).
            from detection import scan_queue
            return jsonify(scan_queue.run(
                'tickr:liq-list',
                lambda: liq_scan.scan_liquidity(
                    exchange=(d.get('exchange') or 'binance'),
                    top_n=int(_num('top_n', 40)),
                    min_vol_usd=_num('min_vol_usd', 20_000_000),
                    min_oi_usd=_num('min_oi_usd', 5_000_000),
                    bars=int(_num('bars', liq_scan.DEFAULT_BARS)),
                    sort_by=(d.get('sort_by') or 'pull'),
                    universe=_uni, symbols=_syms),
                source='tickr', timeout=600.0))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/tickr/liquidity-one', methods=['POST'])
    def api_tickr_liquidity_one():
        """💧 Ліквідність ОДНІЄЇ монети — повна драбина + вердикт.

        Питання bulk-OI тут не стоїть: на одну монету потрібні 2-3 запити,
        тож режим працює на ВСІХ біржах, зокрема на Binance і BingX, які не
        віддають відкритий інтерес пачкою.

        Body: {exchange, symbol, bars, rows}
        """
        from detection import liq_scan
        d = request.get_json() or {}
        _sym = liq_scan.norm_symbol(d.get('symbol') or 'BTCUSDT')
        try:
            # Теж через спільну чергу — 2-3 запити дрібні, але саме вони
            # найчастіше летять ПОРУЧ із великим сканом списку.
            from detection import scan_queue
            return jsonify(scan_queue.run(
                f'tickr:liq-one:{_sym}',
                lambda: liq_scan.scan_one(
                    exchange=(d.get('exchange') or 'binance'),
                    symbol=_sym,
                    bars=int(d.get('bars') or liq_scan.DEFAULT_BARS),
                    rows=int(d.get('rows') or 12)),
                source='tickr', timeout=180.0))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/tickr/opportunity', methods=['POST'])
    def api_tickr_opportunity():
        """Coiled-spring opportunity scan (Bybit swap-USDT). Body may
        override gates/weights via 'params'. Uses the stored OI baseline
        for the OI-acceleration component."""
        from detection import tickr_core
        import json as _json
        data = request.get_json() or {}
        raw = get_db().get_setting('tickr_opp_oi_baseline', '')
        oi_baseline = {}
        if raw:
            try:
                snap = _json.loads(raw)
                oi_baseline = snap.get('oi', {})
            except Exception:
                oi_baseline = {}
        res = tickr_core.opportunity_scan(
            exchange='bybit', params=data.get('params'),
            oi_baseline=oi_baseline)
        return jsonify(res)
    
    @app.route('/api/tickr/opportunity/oi-baseline', methods=['POST'])
    def api_tickr_opp_oi_baseline():
        """Capture current OI per symbol as the acceleration baseline."""
        from detection import tickr_core
        import json as _json, time as _t
        oi = tickr_core.opportunity_oi_snapshot('bybit')
        get_db().set_setting('tickr_opp_oi_baseline',
                             _json.dumps({'oi': oi, 'ts': _t.time()}))
        return jsonify({'ok': True, 'captured': len(oi)})
    
    @app.route('/api/tickr/opportunity/to-watchlist', methods=['POST'])
    def api_tickr_opp_to_watchlist():
        """Push selected opportunity symbols into the SMC watchlist.
        Body: {symbols:[...], replace:bool}. replace=True clears the
        current watchlist first (full rotation); else additive."""
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'SMC scanner not initialized'})
        data = request.get_json() or {}
        symbols = data.get('symbols', []) or []
        replace = bool(data.get('replace', False))
        added, removed = [], []
        if replace:
            try:
                for cur in list(s.get_watchlist()):
                    if cur not in symbols:
                        s.remove_symbol(cur)
                        removed.append(cur)
            except Exception as e:
                print(f"[Tickr→WL] clear error: {e}")
        for sym in symbols:
            try:
                r = s.add_symbol(sym, source='tickr')
                if r.get('ok'):
                    added.append(sym)
            except Exception as e:
                print(f"[Tickr→WL] add {sym} error: {e}")
        return jsonify({'ok': True, 'added': added, 'removed': removed,
                        'watchlist': s.get_watchlist()})

    @app.route('/api/tickr/opportunity/ff-scan', methods=['POST'])
    def api_tickr_opp_ff_scan():
        """FF-optimized opportunity scan — a separate selection tuned for the
        ❤️ Fuel Auto-Filter (high liquidity floors, OI-accel weighted heavy,
        compression de-emphasised). Body: {min_score?:float}. Returns the
        ranked candidates above min_score (default 60)."""
        from detection import tickr_core
        import json as _json
        data = request.get_json() or {}
        try:
            min_score = float(data.get('min_score', 60))
        except (ValueError, TypeError):
            min_score = 60.0
        raw = get_db().get_setting('tickr_opp_oi_baseline', '')
        oi_baseline = {}
        if raw:
            try:
                oi_baseline = _json.loads(raw).get('oi', {})
            except Exception:
                oi_baseline = {}
        res = tickr_core.opportunity_scan(
            exchange='bybit', params=dict(tickr_core.FF_OPP_PARAMS),
            oi_baseline=oi_baseline)
        if not res.get('ok'):
            return jsonify(res)
        syms = [r for r in res.get('symbols', [])
                if r.get('opportunity', 0) >= min_score]
        return jsonify({'ok': True, 'min_score': min_score,
                        'count_in': res.get('count_in', 0),
                        'count_passed': res.get('count_passed', 0),
                        'symbols': syms, 'params': res.get('params'),
                        'fetched_at': res.get('fetched_at')})

    @app.route('/api/tickr/opportunity/ff-to-watchlist', methods=['POST'])
    def api_tickr_opp_ff_to_watchlist():
        """Load the FF-pick list into the SMC watchlist tagged source='tickr_ff'.
        Skips coins already in the watchlist (any source). Each newly-added coin
        gets its FF flag and TRD (tradeable) enabled by default.
        Body: {symbols:[...]}. Returns {added, skipped, already}."""
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'SMC scanner not initialized'})
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
        except Exception:
            ff = None
        data = request.get_json() or {}
        symbols = [str(x).upper().strip() for x in (data.get('symbols') or []) if x]
        existing = set(s.get_watchlist())
        # ✅ Наявність на Bybit (бот торгує лише там). None = не вдалось → fail-open.
        bybit_set = _bybit_linear_symbols()
        added, already, skipped, not_on_bybit = [], [], [], []
        for sym in symbols:
            if sym in existing:
                already.append(sym)        # duplicate — do not load
                continue
            if bybit_set is not None and sym not in bybit_set:
                not_on_bybit.append(sym)
                continue
            r = s.add_symbol(sym, source='tickr_ff')
            if r.get('ok'):
                added.append(sym)
                existing.add(sym)
                # Default-enable FF scan flag + TRD (tradeable) for the coin.
                try:
                    if ff:
                        ff.set_scan(sym, True)
                except Exception as e:
                    print(f"[Tickr-FF→WL] FF flag {sym} error: {e}")
                try:
                    s.set_tradeable(sym, True)
                except Exception as e:
                    print(f"[Tickr-FF→WL] TRD {sym} error: {e}")
            else:
                skipped.append(sym)
        return jsonify({'ok': True, 'added': added, 'already': already,
                        'skipped': skipped, 'not_on_bybit': not_on_bybit,
                        'watchlist': s.get_watchlist()})

    @app.route('/api/tickr/opportunity/ff-clear-watchlist', methods=['POST'])
    def api_tickr_opp_ff_clear_watchlist():
        """Remove EVERY coin tagged source='tickr_ff' from the SMC watchlist
        (their FF flag + tradeable are cleaned up by remove_symbol)."""
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'SMC scanner not initialized'})
        removed = s.remove_by_source('tickr_ff')
        return jsonify({'ok': True, 'removed': removed,
                        'watchlist': s.get_watchlist()})

    # ---- ❤️ FF-добірка (staging list) ---------------------------------
    # A persistent, editable staging list of coins collected from Tickr
    # "Top Active" BEFORE they go into the SMC WATCHLIST. The user can review
    # it, drop unwanted coins, then transfer the survivors into the watchlist
    # (same rules as Tickr-FF: source='tickr_ff', FF scan + TRD on, skip dups)
    # or just clear it. Stored under DB key 'ff_dobirka' as a JSON symbol list.
    _FF_DOBIRKA_KEY = 'ff_dobirka'

    def _ff_dobirka_load():
        import json as _json
        raw = get_db().get_setting(_FF_DOBIRKA_KEY, '')
        try:
            lst = _json.loads(raw) if raw else []
        except Exception:
            lst = []
        return [str(x).upper().strip() for x in lst if x]

    def _ff_dobirka_save(lst):
        import json as _json
        get_db().set_setting(_FF_DOBIRKA_KEY, _json.dumps(lst))

    def _ff_valid_sym(sym):
        """Reject dated/delivery futures (e.g. ETHUSDT-03JUL26) — they carry a
        '-' suffix. Only standard perps belong in the FF-добірка."""
        return bool(sym) and '-' not in sym

    # Cache of Bybit LINEAR perpetuals currently in 'Trading' status. The
    # FF-добірка is built from a MULTI-exchange «Top Active» list, so some coins
    # simply don't exist on Bybit — the bot trades ONLY Bybit, so those must be
    # rejected before they pollute the WATCHLIST (klines/orders would fail).
    _bybit_syms_cache = {'ts': 0.0, 'set': None}

    def _bybit_linear_symbols(force=False):
        """Set of Bybit linear symbols (e.g. {'BTCUSDT', ...}) that are LIVE
        ('Trading'). Cached 10 min. Returns None if the fetch fails — callers
        must FAIL-OPEN (don't block a transfer on a transient network error)."""
        import time as _t
        now = _t.time()
        c = _bybit_syms_cache
        if (not force) and c['set'] is not None and (now - c['ts']) < 600:
            return c['set']
        syms = set()
        try:
            from detection.tickr_core import _get_json
            cursor = ''
            for _ in range(20):   # paginate defensively (1000/page)
                params = {'category': 'linear', 'limit': 1000}
                if cursor:
                    params['cursor'] = cursor
                data = _get_json('https://api.bybit.com/v5/market/instruments-info', params)
                result = (data.get('result') or {}) if isinstance(data, dict) else {}
                for ins in (result.get('list') or []):
                    if str(ins.get('status')) != 'Trading':
                        continue
                    nm = str(ins.get('symbol') or '').upper().strip()
                    if nm:
                        syms.add(nm)
                cursor = result.get('nextPageCursor', '')
                if not cursor:
                    break
        except Exception as e:
            print(f"[FF-добірка→WL] Bybit symbol fetch error: {e}")
            return None   # couldn't verify → fail-open
        if syms:
            c['ts'] = now
            c['set'] = syms
        return syms or None

    @app.route('/api/ff-dobirka', methods=['GET'])
    def api_ff_dobirka_get():
        """Current FF-добірка staging symbols. Also prunes any dated-futures
        entries that slipped in before the filter existed."""
        cur = _ff_dobirka_load()
        cleaned = [s for s in cur if _ff_valid_sym(s)]
        if cleaned != cur:
            _ff_dobirka_save(cleaned)
        return jsonify({'ok': True, 'symbols': cleaned})

    @app.route('/api/ff-dobirka/add', methods=['POST'])
    def api_ff_dobirka_add():
        """Append symbols to the FF-добірка (dedup, order preserved). Dated
        futures (symbols with a '-') are skipped."""
        data = request.get_json() or {}
        syms = [str(x).upper().strip() for x in (data.get('symbols') or []) if x]
        cur = [s for s in _ff_dobirka_load() if _ff_valid_sym(s)]
        seen = set(cur)
        added, already, skipped = [], [], []
        for sym in syms:
            if not _ff_valid_sym(sym):
                skipped.append(sym)
            elif sym in seen:
                already.append(sym)
            else:
                cur.append(sym)
                seen.add(sym)
                added.append(sym)
        _ff_dobirka_save(cur)
        return jsonify({'ok': True, 'added': added, 'already': already,
                        'skipped': skipped, 'symbols': cur})

    @app.route('/api/ff-dobirka/remove', methods=['POST'])
    def api_ff_dobirka_remove():
        """Drop one symbol from the FF-добірка."""
        data = request.get_json() or {}
        sym = str(data.get('symbol', '')).upper().strip()
        cur = [s for s in _ff_dobirka_load() if s != sym]
        _ff_dobirka_save(cur)
        return jsonify({'ok': True, 'symbols': cur})

    @app.route('/api/ff-dobirka/clear', methods=['POST'])
    def api_ff_dobirka_clear():
        """Empty the FF-добірка staging list."""
        _ff_dobirka_save([])
        return jsonify({'ok': True, 'symbols': []})

    @app.route('/api/ff-dobirka/to-watchlist', methods=['POST'])
    def api_ff_dobirka_to_watchlist():
        """Transfer the FF-добірка into the SMC watchlist using the same rules
        as Tickr-FF (source='tickr_ff', FF scan + TRD enabled, skip coins
        already in the watchlist). Clears the staging list unless keep=true.
        Only the symbols passed in body.symbols are transferred if provided
        (so per-coin selection is honoured); otherwise the whole добірка."""
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'SMC scanner not initialized'})
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
        except Exception:
            ff = None
        data = request.get_json() or {}
        keep = bool(data.get('keep', False))
        staging = [s0 for s0 in _ff_dobirka_load() if _ff_valid_sym(s0)]
        req_syms = [str(x).upper().strip() for x in (data.get('symbols') or []) if x]
        to_move = [s0 for s0 in staging if s0 in set(req_syms)] if req_syms else list(staging)
        # Transfer in the SAME order the добірка is displayed: alphabetical,
        # with number-prefixed symbols (1000PEPE…) pushed to the bottom.
        to_move = sorted(to_move, key=lambda x: (x[:1].isdigit(), x))
        existing = set(s.get_watchlist())
        # ✅ Перевірка НАЯВНОСТІ на Bybit: бот торгує ЛИШЕ на Bybit, тож монети з
        # «Top Active», яких немає в лінійних перпах Bybit, у WATCHLIST не пускаємо
        # (інакше klines/ордери по них просто падають). None = не вдалось перевірити
        # (мережа) → fail-open, не блокуємо передачу.
        bybit_set = _bybit_linear_symbols()
        added, already, skipped, not_on_bybit = [], [], [], []
        for sym in to_move:
            if sym in existing:
                already.append(sym)
                continue
            if bybit_set is not None and sym not in bybit_set:
                not_on_bybit.append(sym)
                continue
            r = s.add_symbol(sym, source='tickr_ff')
            if r.get('ok'):
                added.append(sym)
                existing.add(sym)
                try:
                    if ff:
                        ff.set_scan(sym, True)
                except Exception as e:
                    print(f"[FF-добірка→WL] FF flag {sym} error: {e}")
                try:
                    s.set_tradeable(sym, True)
                except Exception as e:
                    print(f"[FF-добірка→WL] TRD {sym} error: {e}")
            else:
                skipped.append(sym)
        # Remove the moved coins from staging (unless keep=true keeps everything).
        # Coins NOT on Bybit stay in staging (not «moved») so the user sees which
        # were rejected and can drop them manually.
        if not keep:
            moved = set(added) | set(already)   # already-present count as handled
            remaining = [s0 for s0 in staging if s0 not in moved]
            _ff_dobirka_save(remaining)
        return jsonify({'ok': True, 'added': added, 'already': already,
                        'skipped': skipped, 'not_on_bybit': not_on_bybit,
                        'kept': keep,
                        'symbols': _ff_dobirka_load(),
                        'watchlist': s.get_watchlist()})

    @app.route('/api/tickr/opportunity/auto', methods=['GET', 'POST'])
    def api_tickr_opp_auto():
        """Get/set the continuous Tickr→Watchlist auto-pipeline.

        POST body (any subset):
          enabled       bool   — turn the daemon on/off
          interval_min  int    — scan cadence in minutes (5..120)
          min_score     float  — opportunity threshold to fire (50..95)
          run_now       bool   — trigger one scan immediately
        GET → current status (settings + active tickr coins with TTL).
        """
        from detection.tickr_opportunity_daemon import get_opp_daemon
        d = get_opp_daemon()
        if d is None:
            return jsonify({'ok': False, 'reason': 'daemon not initialized'})
        if request.method == 'POST':
            body = request.get_json() or {}
            if 'enabled' in body:
                d.set_enabled(bool(body['enabled']))
            if 'interval_min' in body:
                try:
                    d.set_interval_min(int(body['interval_min']))
                except Exception:
                    pass
            if 'min_score' in body:
                try:
                    d.set_min_score(float(body['min_score']))
                except Exception:
                    pass
            if body.get('run_now'):
                try:
                    d.run_now()
                except Exception as e:
                    print(f"[Tickr auto] run_now error: {e}")
            return jsonify({'ok': True, **d.status()})
        return jsonify({'ok': True, **d.status()})
    
    @app.route('/api/tickr/tv', methods=['POST'])
    def api_tickr_tv():
        """Build a TradingView watchlist text from symbols."""
        from detection import tickr_core
        data = request.get_json() or {}
        txt = tickr_core.to_tv_list(data.get('symbols', []),
                                    data.get('separator', 'newline'))
        return jsonify({'ok': True, 'text': txt})
    
    @app.route('/api/tickr/alert', methods=['POST'])
    def api_tickr_alert():
        """Send a Telegram alert about new/changed listings via the bot's
        own notifier. Body: {message}."""
        try:
            from alerts.telegram_notifier import get_notifier
            n = get_notifier()
            if not n or not getattr(n, 'enabled', False):
                return jsonify({'ok': False, 'reason': 'Telegram not configured'})
            ok = n.send_message(request.get_json().get('message', ''))
            return jsonify({'ok': bool(ok)})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/smc/mcap-ranks')
    def api_smc_mcap_ranks():
        """🏦 Ранги ринкової капіталізації (CoinGecko) для монет watchlist.

        Окремий ендпоінт, а НЕ поле в `/api/smc/state`: `state` опитується що
        10 секунд, а ранги міняються раз на добу — тягнути їх щополла було б
        марним навантаженням. Фронт бере це один раз (і зрідка оновлює), лише
        коли увімкнено сортування «за капіталізацією».

        Повертає {'ok', 'ranks': {SYMBOL: rank}, 'available': bool}. Монети без
        рангу (немає в топ-250 CoinGecko або невідомий тікер) просто відсутні —
        фронт кладе їх у КІНЕЦЬ списку, а не вигадує їм місце.
        """
        try:
            from detection.smc_scanner import get_smc_scanner
            from detection.coingecko_client import get_coingecko_client
            s = get_smc_scanner()
            syms = list(s.get_watchlist()) if s else []
            cg = get_coingecko_client()
            if not cg.is_available():
                return jsonify({'ok': True, 'available': False, 'ranks': {},
                                'reason': 'CoinGecko недоступний (немає ключа / ліміт)'})
            ranks = {}
            for sym in syms:
                r = cg.get_rank(sym)
                if r is not None:
                    ranks[sym] = int(r)
            return jsonify({'ok': True, 'available': True, 'ranks': ranks,
                            'total': len(syms), 'ranked': len(ranks)})
        except Exception as e:
            return jsonify({'ok': False, 'available': False, 'ranks': {},
                            'reason': str(e)})

    @app.route('/api/smc/state')
    def api_smc_state():
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'running': False, 'error': 'Not initialized'})
        state = s.get_state()
        # Merge the Fuel Auto-Filter scan-list (whitelist) so the watchlist UI
        # can render the "FF" flag per coin without a second round-trip.
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if ff:
                state['fuel_scan_list'] = ff.get_scan_list()
                state['fuel_active_symbols'] = ff.active_symbols()
        except Exception:
            state['fuel_scan_list'] = []
            state['fuel_active_symbols'] = []
        return jsonify(state)
    
    @app.route('/api/smc/manual-signal', methods=['POST'])
    def api_smc_manual_signal():
        """✋ РУЧНИЙ СИГНАЛ — рішення ухвалює КОРИСТУВАЧ, тому фільтри НЕ діють.

        Body: {"symbol": "BTCUSDT", "side": "LONG"}.
        Сигнал іде ОДРАЗУ на обробку ПІСЛЯ фільтрів: `TradeManager.on_signal(
        opened_by='manual')` → черги (intercept) → двигун → відкриття. Тобто
        весь подальший алгоритм ТОЙ САМИЙ, що й для автоматичного сигналу, але
        ворота `_signal_allowed` (OB / PD / Forecast / POC / Decision)
        ПРОПУСКАЮТЬСЯ — ви натиснули кнопку свідомо.
        ⚠️ Гейти ЧЕРГИ (шари Черги-4, ₿-сеанс тощо) лишаються — вони належать
        до обробки ПІСЛЯ фільтрів, а не до фільтрів сканера.
        """
        try:
            from detection.smc_scanner import get_smc_scanner
            from detection.trade_manager import get_trade_manager
            from detection.activity_log import log_activity
            data = request.get_json(silent=True) or {}
            symbol = str(data.get('symbol') or '').upper().strip()
            side = str(data.get('side') or '').upper().strip()
            if not symbol or side not in ('LONG', 'SHORT'):
                return jsonify({'ok': False, 'reason': 'потрібні symbol і side (LONG/SHORT)'})
            sc = get_smc_scanner()
            # 🚦 ФІЛЬТРИ НЕ ЗАСТОСОВУЄМО (рішення користувача). Але показуємо в
            # лозі їх РОЗКЛАД — щоб було видно, ПРОТИ чого ви йдете (якщо проти).
            detail = ''
            try:
                if sc is not None:
                    _ok, _reason, detail = sc._signal_allowed(symbol, side, at_intake=True)
                    if not _ok:
                        detail = f'{detail} · (фільтри БУЛИ Б проти: {_reason} — пропущено, бо сигнал ручний)'
            except Exception:
                detail = ''
            log_activity(symbol, 'signal',
                         f'✋ РУЧНИЙ сигнал {side} — фільтри пропущено'
                         + (f' · {detail}' if detail else ''),
                         side=side, source='manual')
            tm = get_trade_manager()
            if not tm:
                return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
            price = 0
            try:
                price = (sc._get_live_price(symbol) or 0) if sc is not None else 0
            except Exception:
                price = 0
            # ⚠️ РЕЗУЛЬТАТ `on_signal` ПОВЕРТАЄМО КОРИСТУВАЧЕВІ. Раніше він
            # ІГНОРУВАВСЯ, і сторінка писала «відправлено в обробку» незалежно
            # від того, що сталось насправді — сигнал міг стати в чергу,
            # відкритись, або бути відхиленим (дубль, вимкнений напрямок), і
            # відрізнити це було ніяк. Питання «чому не відправляється сигнал?»
            # виникло саме тому, що відповідь нічого не казала.
            res = tm.on_signal(symbol=symbol, side=side, entry_price=price,
                               opened_by='manual') or {}
            _st = res.get('status') or 'processed'
            _lbl = {'queued': 'у ЧЕРГУ', 'opened': 'ВІДКРИТО угоду',
                    'duplicate': 'дубль — нової угоди немає',
                    'rejected': 'ВІДХИЛЕНО'}.get(_st, _st)
            return jsonify({'ok': True, 'symbol': symbol, 'side': side,
                            'detail': detail, 'status': _st,
                            'outcome': _lbl + (f" · {res['reason']}"
                                               if res.get('reason') else '')})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/smc/dedup/reset', methods=['POST'])
    def api_smc_dedup_reset():
        """Reset dedup state for one symbol or all.
        
        Body: {"symbol": "BTCUSDT"}  → reset just that symbol
              {}                      → reset all symbols
        
        After reset, the next signal of any direction will fire (state
        becomes "no prior signal"). Useful when the user knows the trend
        changed but no opposite signal has come through to flip dedup,
        or when re-entering a trade they manually closed.
        """
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'error': 'Scanner not initialised'}), 500
        body = request.get_json(silent=True) or {}
        symbol = (body.get('symbol') or '').strip().upper()
        try:
            # Use the scanner's reset_dedup which PERSISTS the change so it
            # survives restarts and settings reloads (previously this only
            # mutated in-memory state and reverted on the next _load_all_signals).
            res = s.reset_dedup(symbol if symbol else None)
            msg = (f"Dedup reset for {symbol}" if symbol
                   else "Dedup reset for all symbols")
            return jsonify({'ok': True, 'message': msg, 'result': res})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)}), 500
    
    @app.route('/api/smc/watchlist', methods=['GET'])
    def api_smc_watchlist():
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'watchlist': []})
        return jsonify({'watchlist': s.get_watchlist(),
                        'sources': s.get_watchlist_sources()})
    
    @app.route('/api/smc/watchlist/add', methods=['POST'])
    def api_smc_watchlist_add():
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        sym = data.get('symbol', '')
        # Manual UI adds default to 'manual'; the Tickr bulk push passes 'tickr'.
        source = data.get('source', 'manual')
        return jsonify(s.add_symbol(sym, source=source))
    
    @app.route('/api/smc/watchlist/remove', methods=['POST'])
    def api_smc_watchlist_remove():
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        sym = data.get('symbol', '')
        return jsonify(s.remove_symbol(sym))
    
    @app.route('/api/smc/settings', methods=['GET', 'POST'])
    def api_smc_settings():
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        if request.method == 'GET':
            return jsonify({'ok': True, 'settings': s.get_settings()})
        data = request.get_json() or {}
        new_settings = s.update_settings(data)
        return jsonify({'ok': True, 'settings': new_settings})
    
    @app.route('/api/smc/liq-exchange-check')
    def api_smc_liq_exchange_check():
        """💧 Доступність біржі для фільтра ліквідності — для індикатора в UI.

        `?exchange=binance` — перевірити конкретну; без параметра — ту, що
        стоїть у налаштуваннях. `?cached=1` — віддати ОСТАННІЙ відомий стан
        без нового запиту (ним користується автополл, щоб не бити біржу).

        Проба робить РІВНО той виклик, який робить фільтр (поштучний OI по
        BTC), тож зелений індикатор означає «фільтр працюватиме».
        """
        from detection.smc_scanner import get_smc_scanner
        sc = get_smc_scanner()
        if not sc:
            return jsonify({'ok': False, 'reason': 'Scanner not initialized'})
        if request.args.get('cached') in ('1', 'true', 'yes'):
            st = sc.get_liq_exchange_state()
            return jsonify(st or {'ok': None, 'reason': 'ще не перевірялось'})
        return jsonify(sc.check_liq_exchange(request.args.get('exchange')))

    @app.route('/api/smc/chart')
    def api_smc_chart():
        """Return klines + structure for a symbol. ?symbol=BTCUSDT"""
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'error': 'Not initialized', 'ohlc': []})
        symbol = request.args.get('symbol', 'BTCUSDT')
        return jsonify(s.get_chart_data(symbol))

    @app.route('/api/volume-profile/poc')
    def api_volume_profile_poc():
        """Volume Profile POC (біла лінія як у MobChart) з Binance SPOT/FUTURES.
        ОКРЕМИЙ від /api/volume-profile (build_volume_profile) — свій легкий шлях.
        Параметри: symbol; market=spot|futures; діапазон — from/to (сек, видимий
        діапазон графіка) АБО hours (фолбек-вікно); bins (роздільність); side +
        price → вердикт «ціна↔POC» (LONG ОК коли POC вище ціни, і навпаки)."""
        from detection.volume_profile import compute_poc, price_vs_poc
        symbol = request.args.get('symbol', 'BTCUSDT')

        def _f(name):
            v = request.args.get(name)
            try:
                return float(v) if v not in (None, '') else None
            except (TypeError, ValueError):
                return None
        from_sec = _f('from')
        to_sec = _f('to')
        hours = _f('hours')
        price = _f('price')
        bins = _f('bins')
        side = (request.args.get('side') or '').upper().strip() or None
        market = (request.args.get('market') or 'spot').strip().lower()
        # Таймфрейм klines для профілю (дефолт 1h — за замовч. у налаштуваннях).
        tf = (request.args.get('tf') or '1h').strip().lower()
        res = compute_poc(symbol, from_sec=from_sec, to_sec=to_sec, hours=hours,
                          bins=int(bins) if bins else 150, market=market, interval=tf)
        if res.get('ok') and price is not None:
            res['verdict'] = price_vs_poc(res.get('poc'), price, side)
        return jsonify(res)

    @app.route('/api/poc-setup/state')
    def api_poc_setup_state():
        """Стан POC-сетап моніторинг-таблиці (незалежний рушій)."""
        from detection.poc_setup import get_poc_setup
        ps = get_poc_setup()
        if ps is None:
            return jsonify({'enabled': False, 'settings': {}, 'rows': [],
                            'count': 0, 'running': False})
        return jsonify(ps.get_state())

    @app.route('/api/poc-setup/settings', methods=['POST'])
    def api_poc_setup_settings():
        """Оновити налаштування POC-сетапу (гармошка). Приймає будь-які поля з
        DEFAULTS (enabled/pct/market/tf/window_days/ob_tf/auto_open/…)."""
        from detection.poc_setup import get_poc_setup
        ps = get_poc_setup()
        if ps is None:
            return jsonify({'ok': False, 'reason': 'poc-setup not initialized'})
        body = request.get_json() or {}
        s = ps.update_settings(body)
        return jsonify({'ok': True, 'settings': s})

    @app.route('/api/poc-setup/open', methods=['POST'])
    def api_poc_setup_open():
        """Ручне відкриття угоди з таблиці POC-сетапу: {symbol}."""
        from detection.poc_setup import get_poc_setup
        ps = get_poc_setup()
        if ps is None:
            return jsonify({'ok': False, 'reason': 'poc-setup not initialized'})
        body = request.get_json() or {}
        sym = str(body.get('symbol') or '').strip()
        if not sym:
            return jsonify({'ok': False, 'reason': 'no symbol'})
        return jsonify(ps.open_symbol(sym))

    @app.route('/api/smc/signals/clear', methods=['POST'])
    def api_smc_signals_clear():
        """Clear persisted signal markers. POST {} for all, {'symbol': X} for one."""
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol')
        return jsonify(s.clear_signals(symbol))
    
    @app.route('/api/smc/watchlist/tradeable', methods=['POST'])
    def api_smc_watchlist_tradeable():
        """Toggle tradeable flag for a watchlist symbol.
        Body: {symbol: 'BTCUSDT', tradeable: true|false}
        """
        from detection.smc_scanner import get_smc_scanner
        s = get_smc_scanner()
        if not s:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol', '')
        tradeable = bool(data.get('tradeable', False))
        return jsonify(s.set_tradeable(symbol, tradeable))
    
    # ========================================
    # TOP-100 4H OB Radar — Variant B routes
    # ========================================
    # All endpoints under /api/top100-ob/. Lives as a sub-section of the
    # Smart Money page (no separate top-level page) — reuses smart_money.html.
    
    @app.route('/api/top100-ob/state')
    def api_top100_ob_state():
        """Return scanner settings + last scan summary."""
        from detection.top100_ob_scanner import get_top100_ob_scanner
        try:
            from alerts.telegram_notifier import get_notifier
            scanner = get_top100_ob_scanner(telegram_notifier=get_notifier())
        except Exception:
            scanner = get_top100_ob_scanner()
        return jsonify(scanner.get_settings())
    
    @app.route('/api/top100-ob/settings', methods=['POST'])
    def api_top100_ob_settings():
        """Update scanner settings.
        Body may contain any subset of:
          enabled, telegram_alerts, include_bos_alerts,
          min_quote_volume_usd, top_n,
          timeframe, scan_interval_min, fresh_window_hours,
          long_max_pct, short_min_pct
        Toggling 'enabled' true→false stops the scheduler; false→true starts it.
        Changing 'timeframe' clears stored snapshots (TF-specific data).
        Persists to DB so settings survive worker restart on Render.
        """
        from detection.top100_ob_scanner import get_top100_ob_scanner
        try:
            from alerts.telegram_notifier import get_notifier
            scanner = get_top100_ob_scanner(telegram_notifier=get_notifier())
        except Exception:
            scanner = get_top100_ob_scanner()
        data = request.get_json() or {}
        was_enabled = scanner.get_settings()['enabled']
        new_settings = scanner.update_settings(
            enabled=data.get('enabled'),
            telegram_alerts=data.get('telegram_alerts'),
            include_bos_alerts=data.get('include_bos_alerts'),
            min_quote_volume_usd=data.get('min_quote_volume_usd'),
            top_n=data.get('top_n'),
            timeframe=data.get('timeframe'),
            scan_interval_min=data.get('scan_interval_min'),
            fresh_window_hours=data.get('fresh_window_hours'),
            long_max_pct=data.get('long_max_pct'),
            short_min_pct=data.get('short_min_pct'),
        )
        # Persist to DB. We only write the fields the caller actually
        # tried to change — sending an empty body keeps prior values.
        # Setting names mirror the scanner's internal attrs.
        try:
            db = get_db()
            if 'enabled' in data:
                db.set_setting('top100_ob_enabled',
                               '1' if new_settings['enabled'] else '0')
            if 'telegram_alerts' in data:
                db.set_setting('top100_ob_telegram',
                               '1' if new_settings['telegram_alerts'] else '0')
            if 'include_bos_alerts' in data:
                db.set_setting('top100_ob_include_bos',
                               '1' if new_settings['include_bos_alerts'] else '0')
            if 'min_quote_volume_usd' in data:
                db.set_setting('top100_ob_min_vol_usd',
                               str(int(new_settings['min_quote_volume_usd'])))
            # New settings persistence
            if 'timeframe' in data:
                db.set_setting('top100_ob_timeframe',
                               str(new_settings['timeframe']))
            if 'scan_interval_min' in data:
                db.set_setting('top100_ob_scan_interval_min',
                               str(int(new_settings['scan_interval_min'])))
            if 'fresh_window_hours' in data:
                db.set_setting('top100_ob_fresh_window_hours',
                               str(float(new_settings['fresh_window_hours'])))
            if 'long_max_pct' in data:
                db.set_setting('top100_ob_long_max_pct',
                               str(float(new_settings['long_max_pct'])))
            if 'short_min_pct' in data:
                db.set_setting('top100_ob_short_min_pct',
                               str(float(new_settings['short_min_pct'])))
        except Exception as e:
            print(f"[APP] top100_ob settings persistence error: {e}")
            # Don't fail the request — settings still applied in-memory,
            # they just won't survive a worker restart. User will see
            # them work normally for the rest of this process.
        # Start/stop scheduler when enabled flips
        if not was_enabled and new_settings['enabled']:
            scanner.start()
        elif was_enabled and not new_settings['enabled']:
            scanner.stop()
        return jsonify({'ok': True, 'settings': new_settings})
    
    @app.route('/api/top100-ob/scan', methods=['POST'])
    def api_top100_ob_scan_now():
        """Manual scan trigger ("Refresh now" button). Returns immediately
        with a status — actual scan happens in this thread (might take ~60s).
        Caller should set a long timeout client-side or use the polling
        approach: start scan async (TODO?), then poll /api/top100-ob/state
        for is_scanning=False.
        
        For now we run synchronously — Flask will hold the connection ~60s
        which is fine for a manual user-clicked button. Gunicorn timeout
        on Render is typically 30s default; overridden in Procfile/render.yaml
        if needed. If user reports issues we can switch to async.
        """
        from detection.top100_ob_scanner import get_top100_ob_scanner
        try:
            from alerts.telegram_notifier import get_notifier
            scanner = get_top100_ob_scanner(telegram_notifier=get_notifier())
        except Exception:
            scanner = get_top100_ob_scanner()
        # Run scan in a background thread so we can return immediately and
        # let the UI poll for completion. Otherwise Gunicorn worker would
        # be tied up for 60+ seconds.
        import threading
        def _bg():
            try:
                scanner.scan(triggered_by='manual')
            except Exception as e:
                print(f'[TOP100-OB] Manual scan thread error: {e}')
        t = threading.Thread(target=_bg, name='Top100OB-manual',
                             daemon=True)
        t.start()
        return jsonify({'ok': True, 'message': 'Scan started in background',
                        'is_scanning': True})
    
    @app.route('/api/top100-ob/clear', methods=['POST'])
    def api_top100_ob_clear():
        """Clear all stored Top-100 OB snapshots from the DB.
        
        Use case: user wants a clean slate (e.g., after settings tweak or
        when stale OBs are showing up that no longer reflect current
        market structure). The next scan repopulates from scratch.
        
        We DON'T touch the history table (sob_top100_ob_history) — it's
        an audit log and stays intact for analytics/debugging.
        
        Returns count of rows cleared so the UI can display feedback.
        """
        try:
            db = get_db()
            cleared = db.clear_top100_ob_snapshots()
            print(f'[APP] Top-100 OB snapshots cleared by user '
                  f'({cleared} rows)')
            return jsonify({'ok': True, 'cleared': cleared})
        except Exception as e:
            print(f'[APP] Top-100 OB clear error: {e}')
            return jsonify({'ok': False, 'error': str(e)}), 500
    
    # ====================================================================
    # === Bybit API Credentials management ===
    # ====================================================================
    # Five endpoints power the UI Credentials panel:
    #   GET  /api/credentials/status            — current source + masked preview
    #   POST /api/credentials/save              — plain → encrypt → DB
    #   POST /api/credentials/save-encrypted    — already-encrypted blobs → DB
    #   POST /api/credentials/clear             — remove from DB (fall back to ENV)
    #   POST /api/credentials/test              — call Bybit private API with auth
    #   POST /api/credentials/generate-master   — generate new ENCRYPTION_KEY
    # All endpoints return JSON and never echo secrets back to the client.
    
    def _mask(secret: str) -> str:
        """Return masked preview: '••••••AB12' (8 dots + last 4 chars).
        Empty string returns 'none' so the UI shows a clear 'not set' state.
        """
        if not secret:
            return 'none'
        if len(secret) <= 4:
            return '•' * len(secret)
        return '•' * 8 + secret[-4:]
    
    @app.route('/api/credentials/status')
    def api_credentials_status():
        """Статус ключів Bybit — ЄДИНА реалізація в `web.exchange_keys`
        (той самий, що в особистому кабінеті адміністратора, 24.11)."""
        from web import exchange_keys
        return jsonify(exchange_keys.status())

    @app.route('/api/credentials/save', methods=['POST'])
    def api_credentials_save():
        """Шифрування (Fernet) і запис у БД — `web.exchange_keys.save` (24.11:
        основне місце керування ключами — особистий кабінет адміністратора)."""
        from web import exchange_keys
        data = request.get_json(silent=True) or {}
        r = exchange_keys.save(data.get('api_key') or '', data.get('api_secret') or '')
        return jsonify({k: v for k, v in r.items() if k != 'code'}), r.get('code', 200)

    @app.route('/api/credentials/save-encrypted', methods=['POST'])
    def api_credentials_save_encrypted():
        """Save already-encrypted blobs to DB without re-encrypting.
        
        For users who already have Fernet-encrypted values (e.g. from
        a previous deployment's ENV vars they want to migrate to DB).
        
        Request body (JSON):
          {"api_key_encrypted": "gAAAA...", "api_secret_encrypted": "gAAAA..."}
        
        Server verifies they decrypt with the current ENCRYPTION_KEY
        before storing — protects against putting unreachable garbage
        into the DB.
        """
        from config.bot_settings import _decrypt_fernet, reload_bybit_keys
        from storage.db_operations import get_db
        from core.bybit_connector import get_connector
        
        enc_key = os.environ.get('ENCRYPTION_KEY', '').strip()
        if not enc_key:
            return jsonify({'ok': False,
                'error': 'ENCRYPTION_KEY env var not set'}), 400
        
        data = request.get_json(silent=True) or {}
        key_enc = (data.get('api_key_encrypted') or '').strip()
        secret_enc = (data.get('api_secret_encrypted') or '').strip()
        if not key_enc or not secret_enc:
            return jsonify({'ok': False,
                'error': 'Both api_key_encrypted and api_secret_encrypted required'}), 400
        
        # Verify both decrypt cleanly — never store unreachable blobs
        test_key = _decrypt_fernet(key_enc, enc_key)
        test_secret = _decrypt_fernet(secret_enc, enc_key)
        if not test_key or not test_secret:
            return jsonify({'ok': False,
                'error': 'Decrypt verification failed — these blobs were '
                         'NOT encrypted with the current ENCRYPTION_KEY'}), 400
        
        try:
            db = get_db()
            db.set_setting('bybit_api_key_encrypted', key_enc)
            db.set_setting('bybit_api_secret_encrypted', secret_enc)
        except Exception as e:
            return jsonify({'ok': False, 'error': f'DB write failed: {e}'}), 500
        
        reload_bybit_keys()
        try:
            c = get_connector()
            if c: c.reload_keys()
        except Exception:
            pass
        print(f"[CREDS] ✅ Encrypted Bybit keys imported to DB ({len(test_key)} chars)")
        return jsonify({
            'ok': True,
            'source': 'db_encrypted',
            'key_preview': _mask(test_key),
        })
    
    @app.route('/api/credentials/clear', methods=['POST'])
    def api_credentials_clear():
        """Прибрати ключі з БД (далі ENV) — `web.exchange_keys.clear`."""
        from web import exchange_keys
        r = exchange_keys.clear()
        return jsonify({k: v for k, v in r.items() if k != 'code'}), r.get('code', 200)

    @app.route('/api/credentials/test', methods=['POST'])
    def api_credentials_test():
        """Перевірка ключів приватним запитом — `web.exchange_keys.test`."""
        from web import exchange_keys
        r = exchange_keys.test()
        return jsonify({k: v for k, v in r.items() if k != 'code'}), r.get('code', 200)

    # ========================================================================
    # CoinGecko API key (single key) — status / save / clear
    # ========================================================================
    @app.route('/api/credentials/coingecko/status')
    def api_cg_cred_status():
        from config.bot_settings import get_coingecko_key, _resolve_coingecko_key_from_db
        from storage.db_operations import get_db
        key = get_coingecko_key()
        source = 'none'
        if key:
            if _resolve_coingecko_key_from_db() == key:
                source = 'db_encrypted'
            elif os.environ.get('COINGECKO_API_KEY', '').strip() == key:
                source = 'env_plain'
        db_has = False
        try:
            db = get_db()
            db_has = bool(db.get_setting('coingecko_api_key_encrypted', ''))
        except Exception:
            pass
        return jsonify({
            'ok': True,
            'source': source,
            'has_key': bool(key),
            'key_preview': _mask(key),
            'encryption_key_set': bool(os.environ.get('ENCRYPTION_KEY', '').strip()),
            'db_has_stored': db_has,
            'env_plain_set': bool(os.environ.get('COINGECKO_API_KEY', '').strip()),
        })

    @app.route('/api/credentials/coingecko/save', methods=['POST'])
    def api_cg_cred_save():
        """Encrypt + store CoinGecko API key in DB. Body: {api_key}."""
        from config.bot_settings import _encrypt_fernet
        from storage.db_operations import get_db
        enc_key = os.environ.get('ENCRYPTION_KEY', '').strip()
        if not enc_key:
            return jsonify({'ok': False, 'error': 'ENCRYPTION_KEY env var not set'}), 400
        data = request.get_json(silent=True) or {}
        api_key = (data.get('api_key') or '').strip()
        if not api_key:
            return jsonify({'ok': False, 'error': 'api_key required'}), 400
        enc = _encrypt_fernet(api_key, enc_key)
        if not enc:
            return jsonify({'ok': False, 'error': 'Encryption failed'}), 500
        try:
            get_db().set_setting('coingecko_api_key_encrypted', enc)
        except Exception as e:
            return jsonify({'ok': False, 'error': f'DB write failed: {e}'}), 500
        # Hot-reload the CoinGecko client so the new key applies immediately
        try:
            from detection.coingecko_client import get_coingecko_client
            get_coingecko_client().reload_key()
        except Exception:
            pass
        print('[CREDS] ✅ CoinGecko key encrypted + stored in DB')
        return jsonify({'ok': True, 'key_preview': _mask(api_key)})

    @app.route('/api/credentials/coingecko/clear', methods=['POST'])
    def api_cg_cred_clear():
        from storage.db_operations import get_db
        try:
            get_db().set_setting('coingecko_api_key_encrypted', '')
        except Exception as e:
            return jsonify({'ok': False, 'error': f'DB write failed: {e}'}), 500
        try:
            from detection.coingecko_client import get_coingecko_client
            get_coingecko_client().reload_key()
        except Exception:
            pass
        print('[CREDS] ✅ CoinGecko DB key cleared; falling back to ENV')
        return jsonify({'ok': True, 'message': 'CoinGecko DB key cleared.'})

    # ========================================================================
    # Binance API keys (key + secret) — status / save / clear
    # NOTE: bot uses Binance public endpoints only; keys give higher rate
    # limits but aren't functionally required.
    # ========================================================================
    @app.route('/api/credentials/binance/status')
    def api_bn_cred_status():
        from config.bot_settings import get_binance_keys, _resolve_binance_keys_from_db
        from storage.db_operations import get_db
        api_key, api_secret = get_binance_keys()
        source = 'none'
        if api_key and api_secret:
            db_result = _resolve_binance_keys_from_db()
            if db_result and db_result[0] == api_key:
                source = 'db_encrypted'
            elif os.environ.get('BINANCE_API_KEY', '').strip() == api_key:
                source = 'env_plain'
        db_has = False
        try:
            db = get_db()
            db_has = bool(db.get_setting('binance_api_key_encrypted', '')
                          and db.get_setting('binance_api_secret_encrypted', ''))
        except Exception:
            pass
        return jsonify({
            'ok': True,
            'source': source,
            'has_keys': bool(api_key and api_secret),
            'key_preview': _mask(api_key),
            'secret_preview': _mask(api_secret),
            'encryption_key_set': bool(os.environ.get('ENCRYPTION_KEY', '').strip()),
            'db_has_stored': db_has,
            'env_plain_set': bool(os.environ.get('BINANCE_API_KEY', '').strip()
                                  and os.environ.get('BINANCE_API_SECRET', '').strip()),
        })

    @app.route('/api/credentials/binance/save', methods=['POST'])
    def api_bn_cred_save():
        """Encrypt + store Binance key+secret in DB. Body: {api_key, api_secret}."""
        from config.bot_settings import _encrypt_fernet
        from storage.db_operations import get_db
        enc_key = os.environ.get('ENCRYPTION_KEY', '').strip()
        if not enc_key:
            return jsonify({'ok': False, 'error': 'ENCRYPTION_KEY env var not set'}), 400
        data = request.get_json(silent=True) or {}
        api_key = (data.get('api_key') or '').strip()
        api_secret = (data.get('api_secret') or '').strip()
        if not api_key or not api_secret:
            return jsonify({'ok': False, 'error': 'Both api_key and api_secret required'}), 400
        k_enc = _encrypt_fernet(api_key, enc_key)
        s_enc = _encrypt_fernet(api_secret, enc_key)
        if not (k_enc and s_enc):
            return jsonify({'ok': False, 'error': 'Encryption failed'}), 500
        try:
            db = get_db()
            db.set_setting('binance_api_key_encrypted', k_enc)
            db.set_setting('binance_api_secret_encrypted', s_enc)
        except Exception as e:
            return jsonify({'ok': False, 'error': f'DB write failed: {e}'}), 500
        print('[CREDS] ✅ Binance keys encrypted + stored in DB '
              '(takes effect on next restart for the connector)')
        return jsonify({'ok': True, 'key_preview': _mask(api_key),
                        'note': 'Saved. Restart or redeploy to apply to the '
                                'Binance connector (public API works regardless).'})

    @app.route('/api/credentials/binance/clear', methods=['POST'])
    def api_bn_cred_clear():
        from storage.db_operations import get_db
        try:
            db = get_db()
            db.set_setting('binance_api_key_encrypted', '')
            db.set_setting('binance_api_secret_encrypted', '')
        except Exception as e:
            return jsonify({'ok': False, 'error': f'DB write failed: {e}'}), 500
        print('[CREDS] ✅ Binance DB keys cleared; falling back to ENV')
        return jsonify({'ok': True, 'message': 'Binance DB keys cleared.'})

    @app.route('/api/credentials/generate-master', methods=['POST'])
    def api_credentials_generate_master():
        """Generate a new Fernet master key for ENCRYPTION_KEY env var.
        
        Returns the generated key to display in the UI. User copies it
        to Render env vars manually (we can't write env vars from inside
        the app — that's a Render dashboard action). After they save
        the env var and redeploy, the new ENCRYPTION_KEY is active.
        
        Note: rotating the master key requires re-encrypting all stored
        keys. To keep this simple, we ALSO return a flag indicating
        whether the user has stored DB keys (which would become
        unreadable after a key rotation).
        """
        try:
            from cryptography.fernet import Fernet
            new_key = Fernet.generate_key().decode()
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)}), 500
        
        # Check whether user has DB-encrypted keys (which would need re-encryption)
        try:
            from storage.db_operations import get_db
            db = get_db()
            has_db_keys = bool(
                db.get_setting('bybit_api_key_encrypted', '')
                and db.get_setting('bybit_api_secret_encrypted', '')
            )
        except Exception:
            has_db_keys = False
        
        return jsonify({
            'ok': True,
            'encryption_key': new_key,
            'has_stored_keys': has_db_keys,
            'warning': ('You have DB-stored encrypted keys. Changing ENCRYPTION_KEY '
                        'will make them unreadable. Re-save your plain keys after '
                        'updating the env var.') if has_db_keys else None,
        })
    
    @app.route('/api/bybit/perpetual-symbols')
    def api_bybit_perpetual_symbols():
        """Return the set of USDT-perpetual symbols available on Bybit
        Futures, used by the Top-100 OB radar to filter out coins that
        only exist on Binance (which the radar scans against).
        
        Response shape:
          { "symbols": ["BTCUSDT", "ETHUSDT", ...], "count": N }
        
        Cached server-side for 5 minutes (in BybitConnector). Frontend
        caches the result in-memory for the session.
        """
        try:
            from core.bybit_connector import get_connector
            bc = get_connector()
            symbols = bc.get_perpetual_symbols()
            return jsonify({
                'symbols': sorted(list(symbols)),
                'count': len(symbols),
            })
        except Exception as e:
            print(f'[APP] Bybit perpetual symbols fetch error: {e}')
            # Return empty list — frontend treats this as "filter
            # disabled" (everything passes through), which is safer
            # than blanking the table on a transient API hiccup.
            return jsonify({'symbols': [], 'count': 0,
                            'error': str(e)}), 200
    
    @app.route('/api/top100-ob/snapshots')
    def api_top100_ob_snapshots():
        """List current snapshots. Query params:
          only_with_ob (bool): default true — hide rows with no OB
          min_quote_volume (float): override the configured min
        """
        from detection.top100_ob_scanner import get_top100_ob_scanner
        from storage.db_operations import get_db
        scanner = get_top100_ob_scanner()
        # Default to filtering to symbols with active OBs — that's the
        # interesting view. UI can flip the toggle to see all.
        only_with_ob_q = request.args.get('only_with_ob', 'true').lower()
        only_with_ob = (only_with_ob_q != 'false')
        try:
            min_vol = float(request.args.get('min_quote_volume',
                                             scanner._min_quote_volume_usd))
        except (TypeError, ValueError):
            min_vol = scanner._min_quote_volume_usd
        rows = get_db().list_top100_ob_snapshots(
            only_with_ob=only_with_ob, min_quote_volume=min_vol)
        return jsonify({'ok': True, 'count': len(rows), 'snapshots': rows})
    
    @app.route('/api/top100-ob/history')
    def api_top100_ob_history():
        """Recent OB lifecycle events (the "Recent Discoveries" feed).
        Query params:
          hours (int): lookback window, default 24
          event_types (csv): filter to specific events, e.g. 'created,replaced'
          limit (int): max rows, default 100
        """
        from storage.db_operations import get_db
        try:
            hours = int(request.args.get('hours', '24'))
        except (TypeError, ValueError):
            hours = 24
        types_arg = request.args.get('event_types', '')
        types = [t.strip() for t in types_arg.split(',') if t.strip()] or None
        try:
            limit = min(500, int(request.args.get('limit', '100')))
        except (TypeError, ValueError):
            limit = 100
        rows = get_db().list_top100_ob_history(
            hours=hours, event_types=types, limit=limit)
        return jsonify({'ok': True, 'count': len(rows), 'history': rows})
    
    @app.route('/api/top100-ob/add-to-watchlist', methods=['POST'])
    def api_top100_ob_add_to_watchlist():
        """Push a symbol from the TOP-100 view into the SMC scanner
        watchlist. Convenience for "Add to SMC Watchlist" button.
        Body: {symbol: 'BTCUSDT'}
        """
        from detection.smc_scanner import get_smc_scanner
        smc = get_smc_scanner()
        if not smc:
            return jsonify({'ok': False, 'reason': 'SMC scanner not initialized'})
        data = request.get_json() or {}
        symbol = (data.get('symbol') or '').upper().strip()
        if not symbol:
            return jsonify({'ok': False, 'reason': 'Missing symbol'})
        return jsonify(smc.add_symbol(symbol))
    
    # ===== Trade Manager =====
    
    @app.route('/api/tm/trade-history')
    def api_tm_trade_history():
        """Per-trade recorded time-series (price/PnL/VSV/exhaustion) for charting.
        Query: symbol=BTCUSDT&closed_at=<float>&shadow=0|1. Matches a closed
        trade (or the live open position as fallback)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        symbol = request.args.get('symbol', '')
        shadow = str(request.args.get('shadow', '0')).lower() in ('1', 'true')
        closed_at = request.args.get('closed_at')
        try:
            closed_at = float(closed_at) if closed_at not in (None, '') else None
        except (TypeError, ValueError):
            closed_at = None
        try:
            return jsonify(tm.get_trade_history(symbol, closed_at=closed_at,
                                                is_shadow=shadow))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    # ── ⚠ АНОМАЛІЇ ОБСЯГУ + 🔬 АРХІВ ДОСЛІДЖЕННЯ УГОД (16.11) ──────────────
    def _csv_resp(rows, cols, name):
        import csv as _csv, io as _io, json as _json
        buf = _io.StringIO()
        w = _csv.writer(buf)
        w.writerow(cols)
        for r in rows:
            w.writerow([(_json.dumps(r.get(c), ensure_ascii=False)
                         if isinstance(r.get(c), (dict, list)) else
                         ('' if r.get(c) is None else r.get(c))) for c in cols])
        return Response('\ufeff' + buf.getvalue(), mimetype='text/csv; charset=utf-8',
                        headers={'Content-Disposition': f'attachment; filename={name}'})

    def _days_since(default=30):
        import time as _t
        try:
            d = float(request.args.get('days') or default)
        except (TypeError, ValueError):
            d = default
        return None if d <= 0 else _t.time() - d * 86400

    @app.route('/api/vol-anomaly/state')
    def api_vol_anomaly_state():
        from detection.vol_anomaly import get_vol_anomaly, stats as _vstats
        eng = get_vol_anomaly()
        if request.args.get('light'):
            return jsonify({'ok': True, 'state': eng.state() if eng else None})
        since = _days_since(30)
        rows = get_db().get_vol_anomalies(since=since, tf=request.args.get('tf') or None,
                                          limit=50000)
        return jsonify({'ok': True, 'state': eng.state() if eng else None,
                        'stats': _vstats(rows), 'total': len(rows)})

    # ── 🔱 Quasimodo (07.12) ──
    @app.route('/api/quasimodo/state')
    def api_quasimodo_state():
        from detection.quasimodo import get_qm_engine, init_qm_engine
        eng = get_qm_engine() or init_qm_engine(db=get_db())
        st = eng.state()
        try:   # 07.12: план угоди + чи сетап ще придатний з ПОТОЧНОЇ ціни (одне правило з інфосайтом)
            from web import info_portal as _ip
            px = _ip._vsv_prices(sorted({r.get('symbol') for r in st.get('rows') or []} - {None}))
            for r in st.get('rows') or []:
                pl = _ip.qm_plan(r)
                r['plan'], r['price'] = pl, px.get(r.get('symbol'))
                r['act'] = _ip.qm_actuality(r.get('side'), pl, r['price'])
        except Exception as e:
            print(f"[QM] actuality: {e}")
        return jsonify({'ok': True, 'state': st})

    @app.route('/api/quasimodo/settings', methods=['POST'])
    def api_quasimodo_settings():
        from detection.quasimodo import get_qm_engine, init_qm_engine
        eng = get_qm_engine() or init_qm_engine(db=get_db())
        return jsonify({'ok': True, 'settings': eng.update_settings(request.get_json(silent=True) or {})})

    @app.route('/api/quasimodo/export')
    def api_quasimodo_export():
        """⬇ Тіньовий журнал сигналів QM (CSV / JSON)."""
        import csv as _csv
        import io as _io
        import json as _js
        from detection.quasimodo import get_qm_engine
        eng = get_qm_engine()
        rows = eng.shadow_rows() if eng else []
        if (request.args.get('fmt') or 'csv') == 'json':
            return jsonify({'ok': True, 'rows': rows})
        cols = ['S', 'side', 'src', 't', 'entry', 'sl', 'tgt', 'tp1', 'risk_pct', 'score', 'grade', 'rr1',
                'touches', 'ltf', 'htf', 'pd_pct', 'disp_atr', 'equal', 'acted', 'res', 'r', 'mfe', 'mae',
                'tp1_t', 'end_t', 'done']
        buf = _io.StringIO()
        w = _csv.writer(buf)
        w.writerow(cols + ['parts'])
        for r in rows:
            w.writerow([r.get(c) for c in cols] + [_js.dumps(r.get('parts') or {}, ensure_ascii=False)])
        return Response(buf.getvalue(), mimetype='text/csv',
                        headers={'Content-Disposition': 'attachment; filename=qm_shadow.csv'})

    @app.route('/api/vol-anomaly/settings', methods=['POST'])
    def api_vol_anomaly_settings():
        from detection.vol_anomaly import get_vol_anomaly, init_vol_anomaly
        eng = get_vol_anomaly() or init_vol_anomaly(db=get_db())
        return jsonify({'ok': True, 'settings': eng.update_settings(request.get_json(silent=True) or {})})

    @app.route('/api/vol-anomaly/clear', methods=['POST'])
    def api_vol_anomaly_clear():
        """🗑 Очистити дані аномалій обсягу: {days} — старші за N днів, без
        days — УСІ. Наслідки ще не дорахованих записів теж зникають."""
        body = request.get_json(silent=True) or {}
        days = None if body.get('all') else body.get('days')
        try:
            days = None if days in (None, '', 'all') else max(0, int(days))
        except (TypeError, ValueError):
            return jsonify({'ok': False, 'reason': 'некоректне число днів'})
        try:
            n = get_db().clear_vol_anomalies(days, raise_errors=True)
        except Exception as e:
            return jsonify({'ok': False, 'reason': f'БД: {e}'[:300]})
        left = None
        try:
            left = get_db().count_vol_anomalies()
        except Exception:
            pass
        return jsonify({'ok': True, 'deleted_rows': n, 'days': days, 'left': left})

    @app.route('/api/vol-anomaly/export')
    def api_vol_anomaly_export():
        """⚠ Усі аномалії з наслідками: ?days=30 (0 = усе) &fmt=csv|json &symbol="""
        rows = get_db().get_vol_anomalies(since=_days_since(30),
                                          symbol=request.args.get('symbol') or None,
                                          limit=200000)
        from detection.vol_anomaly import verdict_of
        for r in rows:
            r['verdict'] = verdict_of(r)
        if request.args.get('fmt') == 'csv':
            cols = ['ts', 'symbol', 'tf', 'bar_t', 'kind', 'hint', 'bar_dir', 'rv', 'buy_share',
                    'vol', 'med', 'price', 'bar_chg', 'pre_chg', 'o1', 'o4', 'o8', 'hi', 'lo',
                    'done', 'verdict', 'ctx']
            return _csv_resp(rows, cols, 'vol_anomalies.csv')
        return jsonify({'ok': True, 'rows': rows})

    @app.route('/api/tm/research-export')
    def api_tm_research_export():
        """🔬 Архів дослідження закритих угод: ?book=real|paper|all &days=0
        &fmt=json|csv. JSON — повний (події, зрізи, аномалії, підсумок)."""
        b = request.args.get('book') or 'all'
        rows = get_db().get_research(
            is_paper=None if b == 'all' else (b == 'paper'),
            since=_days_since(0), symbol=request.args.get('symbol') or None)
        if request.args.get('fmt') == 'csv':
            flat = []
            for r in rows:
                sm = r.get('summary') or {}
                pk = sm.get('peak') or {}
                ia = sm.get('if_exit_at') or {}
                d = {k: r.get(k) for k in ('id', 'is_paper', 'symbol', 'side', 'opened_by',
                                           'opened_at', 'closed_at', 'entry_price',
                                           'exit_price', 'pnl_pct', 'peak_pnl_pct',
                                           'mae_pnl_pct', 'reason')}
                d.update({'peak_share': sm.get('peak_share'), 'giveback': sm.get('giveback'),
                          'peak_prog': pk.get('prog'), 'peak_fp': pk.get('fp'),
                          'peak_rx': pk.get('rx'), 'peak_vx': pk.get('vx'),
                          'peak_clx': pk.get('clx'), 'events': sm.get('events'),
                          'anomalies': sm.get('anomalies')})
                for k, v in ia.items():
                    d['ifx_' + k] = (v or {}).get('pnl')
                flat.append(d)
            cols = []
            for d in flat:
                for k in d:
                    if k not in cols:
                        cols.append(k)
            return _csv_resp(flat, cols, 'trade_research.csv')
        return jsonify({'ok': True, 'rows': rows})

    @app.route('/api/ai/state')
    def api_ai_state():
        """🤖 Стан рушія ШІ: монети в заряді з живими балами входу (LONG/SHORT),
        розклад складових, калібровка, відкриті епізоди."""
        from detection.ai_signals import get_ai_engine, init_ai_engine
        eng = get_ai_engine() or init_ai_engine(db=get_db())
        def _lock():
            # 🔒 20.12: контроль, що фіксація прибутку справді працює на сервері
            try:
                from detection.trade_manager import get_trade_manager
                tm = get_trade_manager()
                if tm is None:
                    return {'tm': False}
                if not hasattr(tm, 'lock_health'):
                    return {'missing': True}
                return tm.lock_health()
            except Exception as e:
                return {'err': str(e)[:160]}
        if request.args.get('light'):
            # 🤖 головний тумблер ШІ: лише стан із памʼяті, без БД і таблиці монет
            return jsonify({'ok': True, 'ai': eng.ai_settings(), 'readiness': eng.readiness(),
                            'lock': _lock()})
        st = eng.state()
        st['lock'] = _lock()
        try:
            st['episodes_total'] = len(get_db().get_ai_episodes(since=_days_since(30), limit=50000))
        except Exception:
            st['episodes_total'] = None
        return jsonify(st)

    @app.route('/api/ai/settings', methods=['POST'])
    def api_ai_settings():
        """🤖 ВЛАСНІ налаштування ШІ (22.11): лише правила ШІ (дві Пружини,
        свої ліміти, вихід, еталон, автоочистка). Ворота бота тут не беруть участі."""
        from detection.ai_signals import get_ai_engine, init_ai_engine
        eng = get_ai_engine() or init_ai_engine(db=get_db())
        body = request.get_json(silent=True) or {}
        try:
            return jsonify({'ok': True, 'ai': eng.update_ai_settings(body)})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)}), 400

    @app.route('/api/ai/algo', methods=['GET', 'POST'])
    def api_ai_algo():
        """🧠 Версія алгоритму ШІ: «Алгоритм 1.0» (заморожений) / новий.
        Вибір пишеться в БД і діє після перезапуску бота."""
        from detection import ai_algo
        if request.method == 'POST':
            body = request.get_json(silent=True) or {}
            try:
                ai_algo.save(get_db(), body.get('algo'))
            except Exception as e:
                return jsonify({'ok': False, 'error': str(e)}), 400
        return jsonify({'ok': True, **ai_algo.state(get_db())})

    @app.route('/api/ai/etalon/clear', methods=['POST'])
    def api_ai_etalon_clear():
        """🏆 Очистити базу еталонів відмінних угод ШІ (вручну)."""
        from detection.ai_signals import get_ai_engine, init_ai_engine
        eng = get_ai_engine() or init_ai_engine(db=get_db())
        return jsonify({'ok': True, 'deleted': eng.etalon_clear()})

    @app.route('/api/ai/cleanup', methods=['POST'])
    def api_ai_cleanup():
        """🧹 Очистка таблиць навчання ШІ зараз (за тими самими правилами, що й авто)."""
        import time
        from detection.ai_signals import get_ai_engine, init_ai_engine
        eng = get_ai_engine() or init_ai_engine(db=get_db())
        try:
            return jsonify({'ok': True, 'result': eng._cleanup(time.time(), force=True) or {}})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)}), 500

    @app.route('/api/ai/shadow-export')
    def api_ai_shadow_export():
        """⬇ Тіньові журнали ШІ (07.12): ?kind=dis|sls|ovob|entries|exits|trail &fmt=csv|json.
        dis — 📊 тінь розряду (кожна точка підтвердження на КОЖНОМУ способі) ·
        sls — 🛑 тінь стопів / утримання в мінусі · ovob · entries · exits."""
        from detection.ai_signals import get_ai_engine, init_ai_engine
        eng = get_ai_engine() or init_ai_engine(db=get_db())
        kind = request.args.get('kind') or 'dis'
        if kind not in getattr(eng, 'SHADOW_KINDS', ()):
            return jsonify({'ok': False, 'error': 'kind: dis | sls | ovob | entries | exits | trail | thesis'}), 400
        rows = eng.shadow_rows(kind)
        if request.args.get('fmt') == 'csv':
            cols = []
            for r in rows:
                for k in r:
                    if k not in cols:
                        cols.append(k)
            return _csv_resp(rows, cols or ['S'], f'ai_shadow_{kind}.csv')
        return jsonify({'ok': True, 'kind': kind, 'rows': rows})

    @app.route('/api/ai/episodes-export')
    def api_ai_episodes_export():
        """🤖 Закриті епізоди заряджених монет: ?days=30 (0 = усе) &fmt=json|csv."""
        rows = get_db().get_ai_episodes(since=_days_since(30),
                                        symbol=request.args.get('symbol') or None,
                                        limit=100000)
        if request.args.get('fmt') == 'csv':
            cols = ['id', 'symbol', 'src', 'started_at', 'ended_at', 'end_reason', 'charge0',
                    'charge_max', 'price0', 'lean0', 'prob0', 'fire_side', 'fire_at',
                    'signal_side', 'signal_at', 'signal_score', 'move_pct', 'max_up_pct',
                    'max_dn_pct', 'discharge', 'sig_best_pct', 'sig_worst_pct', 'sig_end_pct',
                    'events']
            return _csv_resp(rows, cols, 'ai_episodes.csv')
        return jsonify({'ok': True, 'rows': rows})

    @app.route('/api/tm/banner-stats')
    def api_tm_banner_stats():
        """🧭 13.12: закриті угоди за станом банерів на ВІДКРИТТІ:
        ?book=all|real|paper &days=0 (0 = усі, що є в живому списку)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        b = request.args.get('book') or 'all'
        b = b if b in ('all', 'real', 'paper') else 'all'
        try:
            days = max(0.0, float(request.args.get('days') or 0))
        except (TypeError, ValueError):
            days = 0.0
        return jsonify({'ok': True, 'stats': tm.banner_stats(b, days)})

    @app.route('/api/tm/banner-export')
    def api_tm_banner_export():
        """🧭 13.12: рядок на закриту угоду — результат і стан КОЖНОГО банера
        на вході (?book=&days=&fmt=csv|json)."""
        from detection.trade_manager import get_trade_manager
        from detection import banner_stats as bs
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        b = request.args.get('book') or 'all'
        b = b if b in ('all', 'real', 'paper') else 'all'
        try:
            days = max(0.0, float(request.args.get('days') or 0))
        except (TypeError, ValueError):
            days = 0.0
        rows = bs.export_rows(tm.banner_trades(b, days))
        if request.args.get('fmt') == 'csv':
            cols = []
            for d in rows:
                for k in d:
                    if k not in cols:
                        cols.append(k)
            return _csv_resp(rows, cols, 'banners_at_open.csv')
        return jsonify({'ok': True, 'rows': rows})

    @app.route('/api/tm/exit-shadow')
    def api_tm_exit_shadow():
        """🧪 29.12: тінь виходів «БЗ → 50 % на TP1 → трейл під 15m» проти факту
        бота + тінь входу (OB 15m у бік / ширина стопу ×ATR). Лише читання."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        try:
            return jsonify({'ok': True, 'stats': tm.exit_shadow_stats()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)[:200]})

    @app.route('/api/tm/stop-sweep')
    def api_tm_stop_sweep():
        """🪤 30.12: тінь виносу стопу — повторний вхід після повернення за рівень і
        стоп за закриттям 15m з запасом 0.3·ATR для кожної угоди, закритої стопом."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        try:
            return jsonify({'ok': True, 'stats': tm.stop_sweep_stats()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)[:200]})

    @app.route('/api/tm/stop-sweep-export')
    def api_tm_stop_sweep_export():
        """🪤 30.12: рядок на кожну угоду, закриту стопом (?fmt=csv|json)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        rows = tm.stop_sweep_rows()
        if request.args.get('fmt') == 'csv':
            cols = []
            for d in rows:
                for k in d:
                    if k not in cols:
                        cols.append(k)
            return _csv_resp(rows, cols, 'stop_sweep.csv')
        return jsonify({'ok': True, 'rows': rows})

    @app.route('/api/tm/guard-shadow')
    def api_tm_guard_shadow():
        """🛡 29.12: «Охорона рахунку» + відбір стратегій — ЛИШЕ ТІНЬ: переграш
        закритих угод книги (?book=paper|real). Нічого не блокує."""
        from detection.trade_manager import get_trade_manager
        from detection import account_guard
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        try:
            paper = request.args.get('book', 'paper') != 'real'
            s = tm.get_settings()
            dep = (float(s.get('paper_deposit') or 1000.0) if paper
                   else float(tm._get_balance() or 0) or 1000.0)
            _rows, st = account_guard.replay(tm.closed_all(paper), dep,
                                             {'risk_pct': s.get('fixed_risk_pct', 3.0)})
            st['deposit'] = round(dep, 2)
            return jsonify({'ok': True, 'stats': st})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)[:200]})

    @app.route('/api/tm/exit-shadow-export')
    def api_tm_exit_shadow_export():
        """🧪 29.12: рядок на угоду: факт бота, результат кожного варіанта тіні,
        OB 15m на вході і стоп ×ATR (?fmt=csv|json)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        rows = tm.exit_shadow_rows()
        if request.args.get('fmt') == 'csv':
            cols = []
            for d in rows:
                for k in d:
                    if k not in cols:
                        cols.append(k)
            return _csv_resp(rows, cols, 'exit_shadow.csv')
        return jsonify({'ok': True, 'rows': rows})

    @app.route('/api/tm/stats')
    def api_tm_stats():
        """📊 Статистика закритих угод за період: ?from=<epoch>&to=<epoch>
        (межі дня рахує сторінка за годинником ПК) &book=real|paper."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        try:
            st = tm.stats_for_period(request.args.get('from'), request.args.get('to'),
                                     shadow=(request.args.get('book') == 'paper'))
            return jsonify({'ok': True, 'stats': st})
        except (TypeError, ValueError) as e:
            return jsonify({'ok': False, 'reason': f'некоректний період: {e}'})

    @app.route('/api/tm/exchange-stats')
    def api_tm_exchange_stats():
        """🏦 P&L реальних угод за період з ФАКТУ Bybit (closed-pnl) + звірка з
        ботом: ?from=<epoch>&to=<epoch> (кеш 60с у TM)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm or not hasattr(tm, 'exchange_stats_for_period'):
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        try:
            return jsonify(tm.exchange_stats_for_period(request.args.get('from'), request.args.get('to')))
        except (TypeError, ValueError) as e:
            return jsonify({'ok': False, 'reason': f'некоректний період: {e}'})

    @app.route('/api/tm/trade-days')
    def api_tm_trade_days():
        """📅 Час закриття і результат кожної закритої угоди (?book=real|paper)
        — сторінка позначає в календарі дні, коли була торгівля."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        return jsonify({'ok': True, 'items': tm.trade_days(shadow=(request.args.get('book') == 'paper'))})

    @app.route('/api/tm/balance')
    def api_tm_balance():
        """💰 Баланс USDT на Bybit (кеш 30с у TM)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        return jsonify(tm.wallet_info())

    @app.route('/api/tm/state')
    def api_tm_state():
        """Return Trade Manager state: positions, closed trades, stats.
        Merges exhaustion data from fuel filter for fuel-managed positions."""
        from detection.trade_manager import get_trade_manager
        from detection.fuel_filter import get_fuel_filter
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})

        state = tm.get_state()

        # Merge move-exhaustion into positions. The 'Exhaust' column shows the
        # journey entry→now→100%: `ff_exh_open` (stamped at open, already on the
        # position) is the entry value, `exhaustion` is the current value.
        # IMPORTANT: use the CHEAP pre-computed map — the FF manage loop already
        # refreshes track['exhaustion'] every cycle (fuel_filter._manage), so it
        # is fresh. Do NOT call ff._exhaustion() here: that runs compute_bias per
        # position on this hot, constantly-polled endpoint and, with a single
        # gunicorn worker (-w 1), blocks the whole app (page stops responding).
        try:
            ff = get_fuel_filter()
            if ff:
                exh_map = ff.get_exhaustion_map()
                # Fuel STRENGTH (0..100 + prev + dir) — CHEAP map from the score
                # cache; do NOT compute per position here (would block -w 1).
                str_map = ff.get_fuel_strength_map()
                _all_pos = ((state.get('positions') or [])
                            + (state.get('shadow_positions') or []))
                # 🔔 Колонка «VSV-SBR» + 🚨 сигнальна колонка (з 29.10; до того —
                # 🧮 VSV-Trend / 🧠 VSV-Decision). ЧИТАННЯ стану двигуна (той
                # самий `sbr_mm_dir`, що таблиця блоку VSV-SBR) — ЖОДНИХ
                # розрахунків на цьому гарячому ендпоінті. `pos['mmd']` — історична назва.
                _dec_map = {}
                try:
                    from detection.fuel_filter import mmd_trade_key
                    _dec_map = ff.dec_trade_for([
                        (p.get('symbol'), p.get('side'), p.get('opened_at'))
                        for p in _all_pos])
                except (AttributeError, ImportError):
                    mmd_trade_key = None   # старіший fuel_filter — колонки порожні
                # 🏷 Останній OB 4H (позначка в Side) — памʼять сканера, без БД.
                _ob4_map = {}
                _ob1_map = {}
                _spr_map = {}
                try:
                    from detection.smc_scanner import get_smc_scanner
                    _sc = get_smc_scanner()
                    if _sc is not None:
                        _ob4_map = _sc.ob_mark_for([p.get('symbol') for p in _all_pos])
                        try:
                            _ob1_map = _sc.ob_mark_for([p.get('symbol') for p in _all_pos], tf='1h')
                        except TypeError:   # старіший сканер без OB 1H
                            _ob1_map = {}
                        # 🌀 «Заряд» Пружини — ЧИТАННЯ памʼяті сканера (`spring_for`,
                        # той самий запис, що малює панель 🌀).
                        if hasattr(_sc, 'spring_for'):
                            _spr_map = _sc.spring_for([p.get('symbol') for p in _all_pos])
                except (AttributeError, ImportError):
                    pass
                # 🧮 16.12: угоди QM ↔ банер VSV-Trend (на вході й зараз) — попередження «проти тренду»
                _qm_tv, _trend_live = None, None
                try:
                    from detection.quasimodo import trade_trend_view as _qm_tv
                    from detection.fuel_filter import get_fuel_filter as _gff_q
                    _ffq = _gff_q()
                    _trend_live = (_ffq.banners_now() or {}).get('new') if _ffq and hasattr(_ffq, 'banners_now') else None
                except Exception:
                    _qm_tv = None
                for pos in _all_pos:
                    sym = pos.get('symbol')
                    if _qm_tv is not None:
                        _qt = _qm_tv(pos, _trend_live)
                        if _qt:
                            pos['qm_trend'] = _qt
                    if sym in exh_map:
                        pos['exhaustion'] = exh_map[sym]
                    if _dec_map and mmd_trade_key:
                        _dk = mmd_trade_key(sym, pos.get('side'), pos.get('opened_at'))
                        if _dk in _dec_map:
                            pos['mmd'] = _dec_map[_dk]
                    if sym in _ob4_map:
                        pos['ob4h'] = _ob4_map[sym]
                    if sym in _ob1_map:
                        pos['ob1h'] = _ob1_map[sym]
                    # 💥 Процес вистрілу Пружини — ЛИШЕ кеш TM (рахує монітор угод).
                    try:
                        _sf = tm._spring_fire_view(sym, fetch=False)
                    except Exception:
                        _sf = None
                    if _sf:
                        pos['spring_fire'] = _sf
                    try:            # 🎨 24.12: рівні з джерелом + діючий стоп бота
                        from detection.term_orders import levels_view as _lvv
                        pos['lvl'] = _lvv(pos)
                    except Exception:
                        pass
                    # 💥 «Виснаження» УГОДИ: вхід → ціль Пружини (те саме, що правило виходу).
                    try:
                        _ex = tm.trade_exh_for(pos, _sf, pos.get('current_price'))
                    except Exception:
                        _ex = None
                    if _ex:
                        pos['exh'] = _ex
                    _sr = _spr_map.get(str(sym or '').upper())
                    if _sr:
                        pos['spring'] = {k: _sr.get(k) for k in (
                            'charge', 'state', 'label', 'phase', 'dir',
                            'pot_long', 'pot_short', 'restored')}
                    # Колонку «VSV» прибрано з таблиць відкритих угод, тож
                    # ці поля більше не потрібні в кожному поллі (легший payload).
                    # Мапа лишається — її читають інші місця; щоб повернути
                    # колонку, розкоментуй три рядки нижче й поверни <th>/<td>.
                    # fs = str_map.get(sym)
                    # if fs:
                    #     pos['fuel_str'] = fs.get('now')
                    #     pos['fuel_str_prev'] = fs.get('prev')
                    #     pos['fuel_dir'] = fs.get('dir')
        except Exception as e:
            # Non-fatal — just log and continue without exhaustion data
            print(f"[Flask] fuel exhaustion merge error: {e}")

        # 🎯 Стан АВТОПІЛОТА по кожній позиції — для колонки «🎯 Автопілот».
        # Це ЧИТАННЯ готового знімка (`_pilot_state`), який пише монітор раз на
        # PILOT_TTL. Жодних розрахунків на цьому гарячому ендпоінті — інакше
        # сторінка блокувала б бота (той самий урок, що з VSV-колонкою вище).
        try:
            if tm.get_settings().get('pilot_enabled'):
                # ⚠️ КОЖНА КНИГА — СВІЙ ЗНІМОК. Раніше обидва списки читали
                # `get_pilot_state(symbol)` без ознаки книги, і по монеті, де
                # відкрита і реальна, і паперова позиція, в обидва рядки
                # потрапляв ОДИН стан: у paper-рядку світилось R реальної
                # угоди (кейс TRXUSDT: «114.38R» при фактичних 3.72R).
                for _shadow, _lst in ((False, state.get('positions') or []),
                                      (True, state.get('shadow_positions') or [])):
                    for pos in _lst:
                        _ps = tm.get_pilot_state(pos.get('symbol'), _shadow)
                        if _ps:
                            pos['pilot'] = _ps
        except Exception as e:
            print(f"[Flask] pilot state merge error: {e}")

        return jsonify(state)
    
    @app.route('/api/tm/settings', methods=['GET', 'POST'])
    def api_tm_settings():
        """Get or update Trade Manager settings."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        if request.method == 'GET':
            return jsonify({'ok': True, 'settings': tm.get_settings()})
        new_settings = request.get_json() or {}
        return jsonify({'ok': True, 'settings': tm.update_settings(new_settings)})
    
    @app.route('/api/tm/positions/open', methods=['POST'])
    def api_tm_open_position():
        """User-initiated manual position open from the Decision Center
        panel. Uses Position Sizing + SL/TP settings from TM exactly the
        same way an auto-opened (signal-driven) position would.
        
        Body: { symbol: 'BTCUSDT', side: 'LONG' | 'SHORT' }
        Returns: { ok: bool, reason?: str, position?: {...}, entry_price?: float }
        
        Failure cases (returned as ok=False with reason):
          - TM not enabled
          - Bybit not configured (no API key)
          - Position already exists for this symbol (real or shadow)
          - Bad inputs / order placement failed
        """
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'TM not initialized'})
        data = request.get_json() or {}
        # ✋ Кнопки ⬆LONG/⬇SHORT — РУЧНЕ відкриття людиною (вимога 25.10:
        # «любе ручне відкриття не має блокуватись»): без черг FF, без 🚦 кнопок
        # напрямку, без стелі max_open_positions. Лишаються технічні умови.
        return jsonify(tm.manual_open(
            symbol=data.get('symbol', ''),
            side=data.get('side', ''),
            by_hand=True,
        ))
    
    @app.route('/api/tm/positions/close', methods=['POST'])
    def api_tm_position_close():
        """Manually close an open position. Body: {symbol: 'BTCUSDT'}"""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol', '')
        if not symbol:
            return jsonify({'ok': False, 'reason': 'symbol required'})
        return jsonify(tm.manual_close(symbol))
    
    @app.route('/api/tm/shadow/close', methods=['POST'])
    def api_tm_shadow_close():
        """Manually close an open paper-trading position. Body: {symbol: 'BTCUSDT'}"""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol', '')
        if not symbol:
            return jsonify({'ok': False, 'reason': 'symbol required'})
        return jsonify(tm.manual_close_shadow(symbol))

    @app.route('/api/tm/shadow/close-all', methods=['POST'])
    def api_tm_shadow_close_all():
        """✋ Закрити ВСІ відкриті paper-позиції (реальні не чіпає)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        return jsonify(tm.manual_close_all_shadow())

    @app.route('/api/tm/positions/manual-sl-tp', methods=['POST'])
    def api_tm_manual_sl_tp():
        """Set or clear per-position manual SL/TP override.
        
        Body: {
            symbol: 'BTCUSDT',
            manual_sl?: <float>,    # absolute price, 0/'' clears
            manual_tp?: <float>,    # absolute price, 0/'' clears
            is_shadow?: bool        # default False (real position)
        }
        
        Either or both of manual_sl/manual_tp can be in the body.
        Omitting a field leaves it unchanged on the position; passing
        0 or empty string explicitly clears it.
        """
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol', '')
        if not symbol:
            return jsonify({'ok': False, 'reason': 'symbol required'})
        return jsonify(tm.update_manual_sl_tp(
            symbol=symbol,
            manual_sl=data.get('manual_sl'),
            manual_tp=data.get('manual_tp'),
            manual_tp1=data.get('manual_tp1'),
            is_shadow=bool(data.get('is_shadow')),
        ))
    
    @app.route('/api/tm/positions/manual-mode', methods=['POST'])
    def api_tm_manual_mode():
        """Toggle per-position manual mode.
        
        Body: {
            symbol: 'BTCUSDT',
            enabled: bool,          # True = manual mode ON, False = OFF
            is_shadow?: bool        # default False (real position)
        }
        
        When manual mode is ON for a position:
          - Automatic exits (SL, TP, time stop, HTF flip, Reverse SMC,
            CHoCH/BOS exits, trailing, BE) are bypassed.
          - Only Manual SL / Manual TP price levels OR force-close via UI
            can close the position.
          - New SMC signals on this symbol are ignored (no auto-reverse).
        
        When OFF (default), the full automatic strategy logic runs.
        """
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol', '')
        if not symbol:
            return jsonify({'ok': False, 'reason': 'symbol required'})
        return jsonify(tm.update_manual_mode(
            symbol=symbol,
            enabled=bool(data.get('enabled')),
            is_shadow=bool(data.get('is_shadow')),
        ))

    @app.route('/api/tm/positions/opp-ob-exit', methods=['POST'])
    def api_tm_opp_ob_exit():
        """🧱 Пер-угодний тумблер Opposite OB Exit (колонка «🧱 OB»).

        Body: {symbol, enabled: bool, is_shadow?: bool}. Діє НЕЗАЛЕЖНО від
        глобального `use_opposite_ob_exit`; TF — з налаштувань Exit Rules.
        Автомат (сигнал 🧠 VSV-Decision) перемикає той самий прапорець.
        """
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol', '')
        if not symbol:
            return jsonify({'ok': False, 'reason': 'symbol required'})
        return jsonify(tm.update_opp_ob_exit(
            symbol=symbol, enabled=bool(data.get('enabled')),
            is_shadow=bool(data.get('is_shadow')), origin='user'))

    @app.route('/api/tm/positions/sbr-exit', methods=['POST'])
    def api_tm_sbr_exit():
        """🔔 Пер-угодний «VSV-SBR проти → вихід» (колонка «🔔 SBR»).
        Body: {symbol, enabled: bool, tf: '1h'|'4h'|'any', is_shadow?: bool}."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol', '')
        if not symbol:
            return jsonify({'ok': False, 'reason': 'symbol required'})
        return jsonify(tm.update_sbr_exit(
            symbol=symbol, enabled=bool(data.get('enabled')),
            tf=str(data.get('tf') or 'any'), is_shadow=bool(data.get('is_shadow'))))

    @app.route('/api/tm/positions/breakeven-close', methods=['POST'])
    def api_tm_breakeven_close():
        """Toggle per-position breakeven + fees auto-close.

        Body: {
            symbol: 'BTCUSDT',
            enabled: bool,          # True = auto-close ON, False = OFF
            is_shadow?: bool        # default False (real position)
        }

        When breakeven_close=True:
          - Position closes automatically when price reaches entry +/- fees.
          - For LONG: closes when price >= entry * (1 + fee%)
          - For SHORT: closes when price <= entry * (1 - fee%)
          - Uses BE commission buffer setting (default 0.12%).

        When OFF (default), no breakeven auto-close.
        """
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        symbol = data.get('symbol', '')
        if not symbol:
            return jsonify({'ok': False, 'reason': 'symbol required'})
        return jsonify(tm.update_breakeven_close(
            symbol=symbol,
            enabled=bool(data.get('enabled')),
            is_shadow=bool(data.get('is_shadow')),
        ))

    @app.route('/api/tm/closed/delete', methods=['POST'])
    def api_tm_closed_delete():
        """Permanently delete a real-trade entry from Recent Closed Trades.
        Body: {index: <int>}. Stats are recomputed automatically.
        """
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        match = data.get('match')
        if match:
            return jsonify(tm.delete_closed_trade(match=match))
        idx = data.get('index')
        if idx is None:
            return jsonify({'ok': False, 'reason': 'index or match required'})
        return jsonify(tm.delete_closed_trade(idx))
    
    @app.route('/api/tm/shadow_closed/delete', methods=['POST'])
    def api_tm_shadow_closed_delete():
        """Permanently delete a paper-trade entry from Recent Paper Closes.
        Body: {index: <int>}. Stats are recomputed automatically.
        """
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        data = request.get_json() or {}
        match = data.get('match')
        if match:
            return jsonify(tm.delete_shadow_closed_trade(match=match))
        idx = data.get('index')
        if idx is None:
            return jsonify({'ok': False, 'reason': 'index or match required'})
        return jsonify(tm.delete_shadow_closed_trade(idx))
    
    @app.route('/api/tm/shadow_closed/clear', methods=['POST'])
    def api_tm_shadow_closed_clear():
        """Wipe the entire Recent Paper Closes list (user-confirmed)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        return jsonify(tm.clear_shadow_closed())

    @app.route('/api/tm/closed/clear', methods=['POST'])
    def api_tm_closed_clear():
        """Wipe the entire Recent Closed Trades (real) list (user-confirmed)."""
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return jsonify({'ok': False, 'reason': 'Not initialized'})
        return jsonify(tm.clear_closed())
    
    @app.route('/api/validator/toggle', methods=['GET', 'POST'])
    def api_validator_toggle():
        """Get or set Signal Validator (TradingView Signals) enabled state."""
        from detection.signal_validator import get_validator
        v = get_validator()
        if not v:
            return jsonify({'ok': False, 'enabled': False, 'reason': 'Not initialized'})
        if request.method == 'GET':
            return jsonify({'ok': True, 'enabled': v.is_enabled()})
        data = request.get_json() or {}
        enabled = bool(data.get('enabled', True))
        v.set_enabled(enabled)
        return jsonify({'ok': True, 'enabled': v.is_enabled()})
    
    @app.route('/api/funding/coin/<symbol>')
    def api_funding_coin(symbol):
        """Full rate history for a single coin (for chart)."""
        from detection.funding_monitor import get_funding_monitor
        fm = get_funding_monitor()
        if not fm:
            return jsonify({'found': False})
        if not symbol.endswith('USDT'):
            symbol = symbol.upper() + 'USDT'
        else:
            symbol = symbol.upper()
        return jsonify(fm.get_coin_rates(symbol))
    
    @app.route('/api/funding/flow/<symbol>')
    def api_funding_flow(symbol):
        """Volume flow analysis for a watchlist coin."""
        from detection.coin_flow import get_coin_flow
        cf = get_coin_flow()
        if not cf:
            return jsonify({'found': False})
        if not symbol.endswith('USDT'):
            symbol = symbol.upper() + 'USDT'
        else:
            symbol = symbol.upper()
        return jsonify(cf.get_coin_summary(symbol))
    
    @app.route('/api/funding/signals')
    def api_funding_signals():
        """All coin flow signals summary."""
        from detection.coin_flow import get_coin_flow
        cf = get_coin_flow()
        if not cf:
            return jsonify({'signals': {}, 'running': False})
        return jsonify(cf.get_all_signals())
    
    # ========================================
    # QM Zone Hunter Routes
    # ========================================
    
    @app.route('/qm')
    def qm_page():
        """QM Zone Hunter page"""
        from scheduler.qm_job import get_qm_job, QM_SETTINGS_DEFAULTS
        import json
        
        db = get_db()
        
        # Watchlist
        watchlist_str = db.get_setting('qm_watchlist', '')
        if not watchlist_str:
            watchlist_str = db.get_setting('ctr_watchlist', '')
        watchlist = [s.strip().upper() for s in watchlist_str.split(',') if s.strip()]
        
        # Settings (з дефолтами)
        settings = {}
        for key, default in QM_SETTINGS_DEFAULTS.items():
            settings[key] = db.get_setting(key, default)
        
        # Scan results
        scan_results_str = db.get_setting('qm_last_scan', '[]')
        try:
            scan_results = json.loads(scan_results_str)
        except:
            scan_results = []
        
        # Last scan time
        last_scan_time = db.get_setting('qm_last_scan_time', None)
        if last_scan_time:
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(last_scan_time.replace('Z', '+00:00'))
                # UTC ISO — client localizes (see qm.html).
                last_scan_time = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
            except:
                pass
        
        # Status
        try:
            qm_job = get_qm_job(db)
            qm_running = qm_job.is_running()
            status = qm_job.get_status()
            stats = status.get('stats', {})
        except:
            qm_running = False
            stats = {}
        
        # Signals
        signals_str = db.get_setting('qm_signals', '[]')
        try:
            qm_signals = json.loads(signals_str)
            qm_signals = sorted(qm_signals, key=lambda x: x.get('timestamp', ''), reverse=True)[:20]
        except:
            qm_signals = []
        
        return render_template('qm.html',
            watchlist=watchlist,
            scan_results=scan_results,
            last_scan_time=last_scan_time,
            qm_running=qm_running,
            zones_active=stats.get('zones_active', 0),
            signals_sent=stats.get('signals_sent', 0),
            settings=settings,
            qm_signals=qm_signals,
        )
    
    @app.route('/api/qm/start', methods=['POST'])
    def api_qm_start():
        from scheduler.qm_job import get_qm_job
        db = get_db()
        try:
            job = get_qm_job(db)
            ok = job.start()
            return jsonify({'ok': ok})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)})
    
    @app.route('/api/qm/stop', methods=['POST'])
    def api_qm_stop():
        from scheduler.qm_job import get_qm_job
        db = get_db()
        try:
            job = get_qm_job(db)
            job.stop()
            return jsonify({'ok': True})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)})
    
    @app.route('/api/qm/scan', methods=['POST'])
    def api_qm_scan():
        from scheduler.qm_job import get_qm_job
        db = get_db()
        try:
            job = get_qm_job(db)
            results = job.scan_now()
            return jsonify({'ok': True, 'signals': len(results)})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)})
    
    @app.route('/api/qm/results')
    def api_qm_results():
        from scheduler.qm_job import get_qm_job
        import json
        db = get_db()
        try:
            job = get_qm_job(db)
            status = job.get_status()
            stats = status.get('stats', {})
            scan_time = db.get_setting('qm_last_scan_time', '')
            if scan_time:
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(scan_time.replace('Z', '+00:00'))
                    # UTC ISO — client localizes.
                    scan_time = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
                except:
                    pass
            
            # Per-symbol scan results
            scan_results = job.get_results() if job.is_running() else []
            
            return jsonify({
                'scan_time': scan_time,
                'zones_active': stats.get('zones_active', 0),
                'signals_sent': stats.get('signals_sent', 0),
                'scans': stats.get('scans', 0),
                'patterns_found': stats.get('patterns_found', 0),
                'last_scan_ms': stats.get('last_scan_ms', 0),
                'scan_results': scan_results,
            })
        except:
            return jsonify({})
    
    @app.route('/api/qm/watchlist/add', methods=['POST'])
    def api_qm_watchlist_add():
        from scheduler.qm_job import get_qm_job
        db = get_db()
        data = request.get_json()
        symbol = data.get('symbol', '').strip().upper()
        if not symbol:
            return jsonify({'ok': False, 'error': 'Empty symbol'})
        if not symbol.endswith('USDT'):
            symbol += 'USDT'
        try:
            job = get_qm_job(db)
            job.add_symbol(symbol)
            return jsonify({'ok': True})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)})
    
    @app.route('/api/qm/watchlist/remove', methods=['POST'])
    def api_qm_watchlist_remove():
        from scheduler.qm_job import get_qm_job
        db = get_db()
        data = request.get_json()
        symbol = data.get('symbol', '').strip().upper()
        try:
            job = get_qm_job(db)
            job.remove_symbol(symbol)
            return jsonify({'ok': True})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)})
    
    @app.route('/api/qm/settings', methods=['POST'])
    def api_qm_settings():
        from scheduler.qm_job import get_qm_job, QM_SETTINGS_DEFAULTS
        db = get_db()
        data = request.get_json()
        
        saved = 0
        for key in QM_SETTINGS_DEFAULTS:
            if key in data:
                db.set_setting(key, str(data[key]))
                saved += 1
        
        try:
            job = get_qm_job(db)
            job.reload_settings()
        except:
            pass
        
        return jsonify({'ok': True, 'saved': saved})
    
    @app.route('/api/qm/signals/delete', methods=['POST'])
    def api_qm_signals_delete():
        from scheduler.qm_job import get_qm_job
        db = get_db()
        data = request.get_json()
        timestamp = data.get('timestamp')
        if not timestamp:
            return jsonify({'ok': False})
        try:
            job = get_qm_job(db)
            ok = job.delete_signal(timestamp)
            return jsonify({'ok': ok})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)})
    
    @app.route('/api/qm/signals/clear', methods=['POST'])
    def api_qm_signals_clear():
        from scheduler.qm_job import get_qm_job
        db = get_db()
        try:
            job = get_qm_job(db)
            count = job.clear_signals()
            return jsonify({'ok': True, 'cleared': count})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)})
    
    # ============================================================
    # Volumized OB Radar — 6 endpoints (mirrors TOP-100 OB Radar style)
    # ============================================================
    
    @app.route('/api/vol-radar/state')
    def api_volradar_state():
        """One-shot dashboard payload: settings + active items + recent
        snapshots + top stats. UI polls every ~30s."""
        try:
            from detection.volumized_ob_radar import get_volumized_ob_radar
            radar = get_volumized_ob_radar()
            return jsonify({'ok': True, **radar.get_state()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/vol-radar/settings', methods=['POST'])
    def api_volradar_settings():
        """Update settings. Body: any subset of settings keys (see
        radar.get_settings() for the full key list)."""
        try:
            from detection.volumized_ob_radar import get_volumized_ob_radar
            radar = get_volumized_ob_radar()
            data = request.get_json() or {}
            new_settings = radar.update_settings(**data)
            return jsonify({'ok': True, 'settings': new_settings})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/vol-radar/copy-from-main', methods=['POST'])
    def api_volradar_copy_from_main():
        """Pull Volumized algorithm params from the main SMC scanner's
        settings — single-button convenience that mirrors swing_length,
        ob_end_method, max_atr_mult, zone_count, combine_obs, timeframe."""
        try:
            from detection.volumized_ob_radar import get_volumized_ob_radar
            radar = get_volumized_ob_radar()
            new_settings = radar.copy_from_main_volumized()
            return jsonify({'ok': True, 'settings': new_settings})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/vol-radar/scan', methods=['POST'])
    def api_volradar_scan():
        """Trigger a manual scan tick. Blocks until done; large scans (~100
        symbols × 600ms throttle) can take 60+ seconds. Frontend should
        show a spinner. Returns the same summary shape as scheduled scans."""
        try:
            from detection.volumized_ob_radar import get_volumized_ob_radar
            radar = get_volumized_ob_radar()
            summary = radar.scan(triggered_by='manual')
            return jsonify({'ok': True, 'summary': summary})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/vol-radar/remove', methods=['POST'])
    def api_volradar_remove():
        """Manual remove from radar tracking. Body: {symbol: 'BTCUSDT'}.
        Removes from watchlist + bumps manual counter + starts cooldown.
        Same effect as user clicking 🗑 in the watchlist UI."""
        try:
            from detection.volumized_ob_radar import get_volumized_ob_radar
            data = request.get_json() or {}
            symbol = data.get('symbol', '')
            if not symbol:
                return jsonify({'ok': False, 'reason': 'symbol required'})
            radar = get_volumized_ob_radar()
            return jsonify(radar.manual_remove(symbol))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/vol-radar/stats/<symbol>')
    def api_volradar_stat(symbol):
        """Per-symbol lifetime stats. Useful for "how often does radar
        pick BTC, and what's its conversion rate?" — shown in tooltip."""
        try:
            from storage.db_operations import get_db
            stat = get_db().volradar_get_stat(symbol.upper())
            if stat is None:
                return jsonify({'ok': True, 'stat': None})
            return jsonify({'ok': True, 'stat': stat})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    # ========================================================================
    # Liquidation Map endpoints
    # ========================================================================
    
    @app.route('/api/liquidation-map/state')
    def api_liqmap_state():
        """Return full liquidation map state for the requested symbol.
        Query params:
          symbol (default BTCUSDT)
          lookback (hours; default 24; allowed 1, 4, 24, 168)
          include_mitigated (default 0; pass 1 to also see hit-through buckets)
        """
        try:
            from detection.liquidation_map import get_liquidation_map
            lm = get_liquidation_map()
            if lm is None:
                return jsonify({'ok': False, 'reason': 'Daemon not initialized'})
            
            symbol = request.args.get('symbol', 'BTCUSDT').upper()
            try:
                lookback = int(request.args.get('lookback', 24))
            except ValueError:
                lookback = 24
            include_mitigated = request.args.get('include_mitigated', '0') == '1'
            
            # Auto-register the symbol as on-demand if it's not already
            # being tracked — so first /state call seeds it.
            from detection.liquidation_map.liquidation_map import BACKGROUND_SYMBOLS
            if symbol not in BACKGROUND_SYMBOLS:
                lm.request_symbol(symbol)
            
            # Decay profile: explicit query param wins, otherwise the
            # user's persisted choice (default 'tori' — reference-style)
            profile = request.args.get('profile')
            if not profile:
                try:
                    profile = get_db().get_setting(
                        'liqmap_decay_profile', 'tori')
                except Exception:
                    profile = 'tori'
            state = lm.get_state(symbol=symbol,
                                   lookback_hours=lookback,
                                   include_mitigated=include_mitigated,
                                   profile=profile)
            return jsonify({'ok': True, **state})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/liquidity-ladder')
    def api_liquidity_ladder():
        """💧 Драбина ліквідності у ВІДСОТКАХ — компактний зріз для банера.

        Ті самі дані, що й /api/liquidation-map/state (приріст OI → плечі →
        ціни ліквідації), але згорнуті в кроки по $N і переведені в частки
        від усієї ліквідності у вікні. Чому частки, а не «кількість стопів»
        — див. docstring `liquidation_map/ladder.py`.

        Параметри: symbol (BTCUSDT), step (0 = авто), lookback (год), top.
        """
        try:
            from detection.liquidation_map import get_liquidation_map
            from detection.liquidation_map import ladder as _ladder
            lm = get_liquidation_map()
            if lm is None:
                return jsonify({'ok': False, 'reason': 'Модуль liq-map не піднято'})
            symbol = (request.args.get('symbol') or 'BTCUSDT').upper()
            def _num(name, dflt):
                try:
                    return float(request.args.get(name, dflt))
                except (TypeError, ValueError):
                    return dflt
            lookback = int(_num('lookback', 24))
            step = _num('step', 0)
            top = int(_num('top', _ladder.DEFAULT_TOP_N))
            try:
                profile = get_db().get_setting('liqmap_decay_profile', 'tori')
            except Exception:
                profile = 'tori'
            st = lm.get_state(symbol=symbol, lookback_hours=lookback,
                              profile=profile) or {}
            out = _ladder.build_ladder(st.get('levels') or [],
                                       st.get('mark_price'),
                                       step_usd=(step or None), top_n=top)
            out['symbol'] = symbol
            out['last_update'] = st.get('last_update')
            return jsonify(out)
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})

    @app.route('/api/liquidation-map/decay-profile', methods=['GET', 'POST'])
    def api_liqmap_decay_profile():
        """Get/set the ladder decay profile (full | fresh4h | win12h |
        tori). Persisted in DB so every consumer (state endpoint, squeeze
        probability) reads the same physics."""
        from detection.liquidation_map.liquidation_map import DECAY_PROFILES
        db = get_db()
        if request.method == 'POST':
            body = request.get_json(silent=True) or {}
            prof = str(body.get('profile', '')).strip()
            if prof not in DECAY_PROFILES:
                return jsonify({'ok': False,
                                'reason': f'unknown profile {prof}'}), 400
            db.set_setting('liqmap_decay_profile', prof)
            return jsonify({'ok': True, 'profile': prof})
        cur = db.get_setting('liqmap_decay_profile', 'tori')
        if cur not in DECAY_PROFILES:
            cur = 'tori'
        return jsonify({'ok': True, 'profile': cur,
                        'profiles': {k: {'halflife_h': v[0], 'window_h': v[1]}
                                     for k, v in DECAY_PROFILES.items()}})
    
    @app.route('/api/liquidation-map/request-symbol', methods=['POST'])
    def api_liqmap_request_symbol():
        """UI calls this when user types a new symbol into the input. Adds
        (or refreshes TTL of) the symbol on the daemon's active list."""
        try:
            from detection.liquidation_map import get_liquidation_map
            lm = get_liquidation_map()
            if lm is None:
                return jsonify({'ok': False, 'reason': 'Daemon not initialized'})
            data = request.get_json() or {}
            symbol = data.get('symbol', '')
            if not symbol:
                return jsonify({'ok': False, 'reason': 'symbol required'})
            return jsonify(lm.request_symbol(symbol))
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/liquidation-map/active-symbols')
    def api_liqmap_active_symbols():
        """List of symbols currently being scanned. Helpful for the UI to
        decide whether to wait for "building history" or render immediately."""
        try:
            from detection.liquidation_map import get_liquidation_map
            lm = get_liquidation_map()
            if lm is None:
                return jsonify({'ok': False, 'reason': 'Daemon not initialized',
                                 'symbols': []})
            return jsonify({'ok': True, 'symbols': lm.get_active_symbols()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e), 'symbols': []})
    
    @app.route('/api/liquidation-map/price-series')
    def api_liqmap_price_series():
        """Recent price series for the chart's price-action overlay. Returns
        OHLC candles for the requested interval, sorted ascending by ts.

        Query params:
          symbol:   default BTCUSDT
          hours:    lookback window in hours (default 24)
          interval: 1m | 5m | 15m | 30m | 1h | 4h (default 15m)

        Response shape:
          {ok, interval, series: [{ts, o, h, l, c}]}

        The 'close' field is also included for backward-compatibility with
        old chart code that may still expect a thin line; new candle renderer
        uses o/h/l/c.
        """
        try:
            symbol = request.args.get('symbol', 'BTCUSDT').upper()
            try:
                hours = int(request.args.get('hours', 24))
            except ValueError:
                hours = 24
            interval = request.args.get('interval', '15m')
            if interval not in ('1m', '5m', '15m', '30m', '1h', '4h'):
                interval = '15m'

            # Cap kline count per interval to keep response small while
            # covering the chosen window
            bars_per_hour = {'1m': 60, '5m': 12, '15m': 4, '30m': 2,
                              '1h': 1, '4h': 0.25}
            limit = int(min(1000, max(20, hours * bars_per_hour[interval])))

            from detection.market_data import get_market_data
            md = get_market_data()
            if md is None:
                return jsonify({'ok': False, 'interval': interval, 'series': []})
            klines = md.fetch_klines(symbol, interval=interval, limit=limit)
            if not klines:
                return jsonify({'ok': True, 'interval': interval, 'series': []})
            series = []
            for k in klines:
                ts = k.get('t') or k.get('ts') or k.get('open_time')
                if ts and ts > 1e12:  # ms → s
                    ts = int(ts / 1000)
                o = k.get('o') or k.get('open')
                h = k.get('h') or k.get('high')
                l = k.get('l') or k.get('low')
                # CRITICAL: market_data.fetch_klines returns bars with the
                # close price under key 'p' (see its docstring: bars are
                # {p, v, b, s, h, l, o, t}). The previous mapping only
                # checked 'c'/'close', so EVERY bar was skipped and the
                # endpoint always returned an empty series — that's why
                # the dashboard chart never showed any candles.
                c = k.get('c') or k.get('close') or k.get('p')
                if ts and c:
                    try:
                        series.append({
                            'ts': int(ts),
                            'o': float(o if o is not None else c),
                            'h': float(h if h is not None else c),
                            'l': float(l if l is not None else c),
                            'c': float(c),
                            # legacy alias
                            'close': float(c),
                        })
                    except (TypeError, ValueError):
                        continue
            return jsonify({'ok': True, 'interval': interval, 'series': series})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e), 'series': []})
    
    @app.route('/api/orderbook/walls')
    def api_orderbook_walls():
        """Live order-book walls for a single symbol.
        
        PRIMARY source (2026-06-09+): Bybit REST orderbook, 500 levels/side.
        Depth20 WS gave only ±0.01% coverage on BTC — every wall collapsed
        onto the mid-price stripe. Bybit deep book spans ±0.5–15% depending
        on symbol tick density, which makes walls actually spread across
        the chart like the user's reference.
        
        FALLBACK: Binance WS depth20 collector (kept for resilience if
        Bybit REST ever fails).
        
        Query params:
          symbol  (required, default BTCUSDT)
          top_n   (optional, default 8 — strongest walls per side)
        
        Response:
          {ok, symbol, walls: {bid_walls, ask_walls, mid_price, imbalance_pct, ...},
           source: 'bybit_rest' | 'binance_ws'}
        """
        try:
            symbol = request.args.get('symbol', 'BTCUSDT').upper().strip()
            if not symbol or len(symbol) > 20:
                return jsonify({'ok': False, 'reason': 'Invalid symbol'})
            try:
                top_n = int(request.args.get('top_n', 8))
            except ValueError:
                top_n = 8
            top_n = max(1, min(top_n, 20))
            
            from detection.orderbook_collector import (
                get_orderbook_collector, fetch_bybit_orderbook,
                fetch_aggregated_orderbook, compute_walls_buckets,
                compute_walls_buckets_v3)
            obc = get_orderbook_collector()
            
            # === Primary: aggregated Bybit+OKX+Hyperliquid deep book ===
            # Walls get per-exchange USD attribution; a wall standing on
            # 2-3 venues simultaneously is a stronger signal than a
            # single-venue one. Bucket params identical to v2.
            snapshot = fetch_aggregated_orderbook(symbol)
            if snapshot is not None:
                walls = compute_walls_buckets_v3(snapshot, top_n=top_n)
                if walls:
                    # Feed the spoof tracker on every poll and ship its
                    # rolling stats in the same response (no extra request).
                    try:
                        from detection.manipulation_tracker import get_manipulation_tracker
                        mt = get_manipulation_tracker()
                        mt.update(symbol, walls)
                        walls['manipulation'] = mt.get_state(symbol)
                    except Exception as _me:
                        print(f"[OBC] manipulation tracker error: {_me}")
                    return jsonify({
                        'ok': True,
                        'symbol': symbol,
                        'walls': walls,
                        'pending': False,
                        'source': 'aggregated:' + '+'.join(walls.get('sources') or []),
                    })
            
            # === Secondary: Bybit alone (if parallel fetch all failed
            # but a cached Bybit snapshot can still be had) ===
            snapshot = fetch_bybit_orderbook(symbol)
            if snapshot is not None:
                walls = compute_walls_buckets(snapshot, top_n=top_n)
                if walls:
                    return jsonify({
                        'ok': True,
                        'symbol': symbol,
                        'walls': walls,
                        'pending': False,
                        'source': 'bybit_rest',
                    })
            
            # === Fallback: Binance WS depth20 ===
            snapshot = obc.request(symbol)
            if snapshot is None:
                return jsonify({
                    'ok': True,
                    'symbol': symbol,
                    'walls': None,
                    'pending': True,
                    'hint': 'Bybit REST unavailable; subscribed to Binance WS, awaiting snapshot',
                })
            walls = obc.compute_walls(snapshot, top_n=top_n)
            return jsonify({
                'ok': True,
                'symbol': symbol,
                'walls': walls,
                'pending': False,
                'source': 'binance_ws',
            })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e), 'walls': None})
    
    @app.route('/api/orderbook/status')
    def api_orderbook_status():
        """Debug endpoint — which symbols are currently subscribed and
        whether their WS is healthy. Useful for spotting stuck connections."""
        try:
            from detection.orderbook_collector import get_orderbook_collector
            obc = get_orderbook_collector()
            return jsonify({
                'ok': True,
                'active': obc.active_symbols(),
            })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/health/apis')
    def api_health_apis():
        """Current status of every external API the bot depends on."""
        from detection.api_health import get_api_health_monitor
        mon = get_api_health_monitor()
        if mon is None:
            return jsonify({'running': False, 'services': []})
        return jsonify(mon.get_status())
    
    @app.route('/api/liqmap-signal/status')
    def api_liqsig_status():
        """Scanner status + latest scores per watchlist symbol — feeds the
        watchlist buttons (score badges) and the alerts toggle state."""
        try:
            from detection.liqmap_signal_scanner import get_liqmap_signal_scanner
            sc = get_liqmap_signal_scanner()
            if sc is None:
                return jsonify({'ok': False, 'reason': 'not initialized'})
            return jsonify({'ok': True, **sc.get_status()})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/liqmap-signal/settings', methods=['POST'])
    def api_liqsig_settings():
        """Update alert settings: {enabled?, threshold?, cooldown_min?}"""
        try:
            data = request.get_json() or {}
            db = get_db()
            if 'enabled' in data:
                db.set_setting('liqmap_signal_enabled',
                                'true' if data['enabled'] else 'false')
            if 'threshold' in data:
                t = max(50, min(95, int(data['threshold'])))
                db.set_setting('liqmap_signal_threshold', str(t))
            if 'cooldown_min' in data:
                c = max(5, min(720, int(data['cooldown_min'])))
                db.set_setting('liqmap_signal_cooldown', str(c))
            return jsonify({'ok': True})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/liqmap-signal/watchlist')
    def api_liqsig_watchlist():
        """SMC watchlist symbols — feeds the quick-switch buttons row."""
        try:
            import json as _json
            raw = get_db().get_setting('smc_watchlist', '[]')
            wl = _json.loads(raw) if isinstance(raw, str) else (raw or [])
            return jsonify({'ok': True,
                             'symbols': [str(s).upper() for s in wl if s]})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e), 'symbols': []})
    
    # Squeeze cache: (symbol, interval) -> {'ts': float, 'result': dict}.
    # Klines fetch costs one Bybit call; 60s TTL matches how fast a 15m
    # squeeze can meaningfully change.
    _squeeze_cache = {}
    
    @app.route('/api/squeeze')
    def api_squeeze():
        """TTM Squeeze (BB-inside-Keltner compression) for one symbol+TF.
        Feeds the SQUEEZE gauge on the dashboard Liquidity Map.
        
        Query: symbol (default BTCUSDT), interval (default 15m)
        Response: {ok, symbol, interval, squeeze_on, probability,
                   bars_in_squeeze, momentum_rising, momentum_side}
        """
        try:
            import time as _sqt
            symbol = request.args.get('symbol', 'BTCUSDT').upper().strip()
            if symbol.endswith('.P'):
                symbol = symbol[:-2]
            interval = request.args.get('interval', '15m')
            if interval not in ('1m', '5m', '15m', '30m', '1h', '4h'):
                interval = '15m'
            
            key = (symbol, interval)
            now = _sqt.time()
            cached = _squeeze_cache.get(key)
            if cached and (now - cached['ts']) < 60:
                return jsonify(cached['result'])
            
            from detection.market_data import get_market_data
            from detection.squeeze import calc_squeeze
            md = get_market_data()
            if md is None:
                return jsonify({'ok': False, 'reason': 'market data unavailable'})
            klines = md.fetch_klines(symbol, interval=interval, limit=120)
            # Multi-band TTM (see squeeze.py): graded compression bands
            # make higher TFs readable — 'low/mid/high' instead of the
            # old binary 1.5-cross that never fired on 1h/4h.
            sq = calc_squeeze(klines or [])
            
            # === Directional Squeeze Probability (2026-06-12) ===
            # Calibrated to the reference semantics ("squeeze probability"
            # = how likely price gets PULLED INTO the nearer liquidation
            # fuel), built from data we already have:
            #   fuel_dir  — decayed liq-levels above vs below mark, each
            #               level weighted by 1/(1+dist%/2): a $2M pool
            #               1% away pulls harder than $20M at 12%;
            #   compression — TTM probability (the timing factor);
            #   momentum  — agreement bonus when TTM momentum points the
            #               same way as the fuel.
            # prob = 100×clamp(0.55·|fuel_dir| + 0.25·comp + 0.20·agree).
            # No liq data → falls back to compression-only, undirected.
            sq_dir, sq_prob = 'flat', sq['probability']
            fuel_above = fuel_below = 0.0
            try:
                from detection.liquidation_map.liquidation_map import (
                    get_liquidation_map)
                lm = get_liquidation_map()
                if lm is not None:
                    try:
                        _prof = get_db().get_setting(
                            'liqmap_decay_profile', 'tori')
                    except Exception:
                        _prof = 'tori'
                    lstate = lm.get_state(symbol, lookback_hours=24,
                                           profile=_prof)
                    mark = lstate.get('mark_price')
                    for lev in (lstate.get('levels') or []):
                        if not mark:
                            break
                        dist_pct = abs(lev['price'] - mark) / mark * 100.0
                        if dist_pct > 15:
                            continue
                        wgt = lev['usd'] / (1.0 + dist_pct / 2.0)
                        if lev['price'] > mark:
                            fuel_above += wgt
                        else:
                            fuel_below += wgt
                    den = fuel_above + fuel_below
                    if den > 0:
                        fuel_dir = (fuel_above - fuel_below) / den
                        comp = sq['probability'] / 100.0
                        mom = (1 if sq['momentum'] > 0 else
                               -1 if sq['momentum'] < 0 else 0)
                        agree = 1.0 if (mom != 0 and
                                        mom == (1 if fuel_dir > 0 else -1)
                                        ) else 0.0
                        raw = (0.55 * abs(fuel_dir) + 0.25 * comp
                               + 0.20 * agree)
                        sq_prob = round(max(0.0, min(1.0, raw)) * 100.0, 1)
                        # 'balanced' = fuel data PRESENT but neither side
                        # dominates (|dir| ≤ 0.1) — distinct from 'flat'
                        # which means no liq data at all. The UI renders
                        # balanced as an explicit neutral state instead of
                        # silently falling back to the compression view.
                        sq_dir = ('long' if fuel_dir > 0.1 else
                                  'short' if fuel_dir < -0.1 else 'balanced')
            except Exception:
                pass
            result = {
                'ok': sq['ok'],
                'symbol': symbol,
                'interval': interval,
                'squeeze_on': sq['squeeze_on'],
                'band': sq.get('band', 'off'),
                'probability': sq['probability'],
                # Directional probability (reference-calibrated). Old
                # fields above untouched — the signal scanner keeps using
                # 'probability' (compression energy) unchanged.
                'squeeze_prob': sq_prob,
                'squeeze_dir': sq_dir,
                'fuel_above_usd': round(fuel_above, 0),
                'fuel_below_usd': round(fuel_below, 0),
                'bars_in_squeeze': sq['bars_in_squeeze'],
                'momentum_rising': sq['momentum_rising'],
                'momentum_side': 1 if sq['momentum'] > 0 else (-1 if sq['momentum'] < 0 else 0),
                'reason': sq.get('reason', ''),
            }
            _squeeze_cache[key] = {'ts': now, 'result': result}
            # Bound cache
            if len(_squeeze_cache) > 100:
                oldest = min(_squeeze_cache, key=lambda k: _squeeze_cache[k]['ts'])
                _squeeze_cache.pop(oldest, None)
            return jsonify(result)
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    # Throttle map for on-demand forecast computes: symbol -> last compute ts.
    # The dashboard polls every 2s; a fresh compute fetches 1H+4H klines, so
    # we only allow one per symbol per 120s. Watchlist symbols are already
    # refreshed by the SMC scanner on its own cadence and hit the cache path.
    _forecast_ondemand_ts = {}
    
    @app.route('/api/forecast')
    def api_forecast():
        """Forecast 1H/4H for one symbol — feeds the AI Market Pressure bar
        on the dashboard Liquidity Map.
        
        Cache-first (SMC scanner keeps watchlist symbols fresh). For symbols
        outside the watchlist, computes on-demand at most once per 120s.
        
        Response: {ok, symbol, forecast_1h: {side,pct,confidence},
                   forecast_4h: {...}, computed_at}
        """
        try:
            symbol = request.args.get('symbol', 'BTCUSDT').upper().strip()
            if symbol.endswith('.P'):
                symbol = symbol[:-2]
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if fe is None:
                return jsonify({'ok': False, 'reason': 'ForecastEngine not initialized'})
            
            import time as _ftime
            cached = fe.get(symbol)
            now = _ftime.time()
            # Refresh if: nothing cached, or cache older than 10 min — but
            # never more often than once per 120s per symbol from this path.
            stale = (cached is None
                     or (now - cached.get('computed_at', 0)) > 600)
            if stale:
                last = _forecast_ondemand_ts.get(symbol, 0)
                if now - last >= 120:
                    _forecast_ondemand_ts[symbol] = now
                    try:
                        cached = fe.update(symbol)
                    except Exception as e:
                        print(f"[Forecast API] on-demand compute {symbol} failed: {e}")
            
            if not cached:
                return jsonify({'ok': True, 'symbol': symbol,
                                 'forecast_1h': None, 'forecast_4h': None,
                                 'pending': True})
            return jsonify({
                'ok': True,
                'symbol': symbol,
                'forecast_1h': cached.get('forecast_1h'),
                'forecast_4h': cached.get('forecast_4h'),
                'computed_at': cached.get('computed_at'),
            })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/liquidation-map/status')
    def api_liqmap_status():
        """Authoritative state for the UI:
          - enabled_setting: what the persisted DB setting says
          - daemon_running: whether the singleton's thread is alive
          - oi_age_sec: how long since the last OI snapshot (any provider)
          - events_count: how many active events exist for the symbol
        UI uses this on init + on toggle to show the right overlay state."""
        import time as _t
        try:
            symbol = request.args.get('symbol', 'BTCUSDT').upper()
            from storage.db_operations import get_db
            db = get_db()
            enabled = db.get_setting('liquidation_map_enabled', '1') == '1'
            from detection.liquidation_map import get_liquidation_map
            lm = get_liquidation_map()
            daemon_running = bool(lm and lm.is_running())
            # Latest OI snapshot age (across all providers — pick min)
            oi_age = None
            if lm:
                for p in lm.providers:
                    row = db.liqmap_get_latest_oi(symbol, p.name)
                    if row and row.get('ts'):
                        age = int(_t.time()) - row['ts']
                        if oi_age is None or age < oi_age:
                            oi_age = age
            # Count active events for symbol in last 24h
            ev = db.liqmap_get_events(
                symbol, lookback_seconds=86400,
                include_mitigated=False, limit=10000)
            events_count = len(ev)
            return jsonify({
                'ok': True,
                'symbol': symbol,
                'enabled_setting': enabled,
                'daemon_running': daemon_running,
                'oi_age_sec': oi_age,
                'events_count': events_count,
                'scan_interval_sec': 60,
            })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/liquidation-map/poc')
    def api_liqmap_poc():
        """Volume Profile: POC (Point of Control), VAH/VAL (Value Area).
        
        Standard market-profile algorithm:
          1. Pull klines for the lookback window with an interval scaled
             to keep response size reasonable (1m for short, 1h for long).
          2. For each kline, distribute its volume evenly across the
             price buckets spanned by [low, high]. This is the textbook
             "TPO-equivalent" volume profile.
          3. POC = bucket with max accumulated volume.
          4. Value Area = expand outward from POC (always picking the side
             with higher adjacent volume) until 70% of total volume captured.
             VAH and VAL are the high/low of that expanded range.
        
        Returns:
          {ok, poc, vah, val, total_volume, value_area_pct, bucket_size}
        """
        try:
            symbol = request.args.get('symbol', 'BTCUSDT').upper()
            try:
                hours = int(request.args.get('hours', 24))
            except ValueError:
                hours = 24
            
            # Scale interval to keep response size sane across timeframes
            if hours <= 4:
                interval, limit = '1m', min(hours * 60, 240)
            elif hours <= 24:
                interval, limit = '5m', min(hours * 12, 300)
            else:
                interval, limit = '1h', min(hours, 200)
            
            from detection.market_data import get_market_data
            md = get_market_data()
            if md is None:
                return jsonify({'ok': False, 'reason': 'market_data unavailable'})
            klines = md.fetch_klines(symbol, interval=interval, limit=limit)
            if not klines:
                return jsonify({'ok': False, 'reason': 'no klines'})
            
            # Bucket size — matches the liquidation_map convention so POC
            # lines visually align with cluster bands on the same chart
            sym_upper = symbol.upper()
            if sym_upper.startswith('BTC'):
                bucket_size = 25.0
            elif sym_upper.startswith('ETH'):
                bucket_size = 1.0
            else:
                # Use mid price of first kline as anchor for 0.03% sizing
                ref_price = float(klines[0].get('c') or klines[0].get('close', 0))
                bucket_size = max(round(ref_price * 0.0003, 4), 0.0001)
            
            # Aggregate volume per price-bucket. Spread each kline's volume
            # uniformly across the buckets it touched ([low, high]).
            bucket_vol = {}
            for k in klines:
                high = float(k.get('h') or k.get('high', 0))
                low  = float(k.get('l') or k.get('low', 0))
                vol  = float(k.get('v') or k.get('volume', 0))
                if high <= 0 or low <= 0 or vol <= 0:
                    continue
                if high < low:
                    high, low = low, high
                # Number of buckets the candle range covers (inclusive)
                n = max(1, int((high - low) / bucket_size) + 1)
                per_bucket = vol / n
                for j in range(n):
                    price = low + j * bucket_size
                    # Round to bucket midpoint
                    bk = round(price / bucket_size) * bucket_size + bucket_size / 2
                    bucket_vol[bk] = bucket_vol.get(bk, 0) + per_bucket
            
            if not bucket_vol:
                return jsonify({'ok': False, 'reason': 'empty profile'})
            
            # POC = max-volume bucket
            sorted_prices = sorted(bucket_vol.keys())
            poc_price = max(bucket_vol, key=bucket_vol.get)
            poc_idx = sorted_prices.index(poc_price)
            
            total_vol = sum(bucket_vol.values())
            value_area_target = total_vol * 0.70
            captured = bucket_vol[poc_price]
            lo_idx = poc_idx
            hi_idx = poc_idx
            # Expand outward, always picking the side with higher volume
            while captured < value_area_target:
                upper = bucket_vol[sorted_prices[hi_idx + 1]] if hi_idx + 1 < len(sorted_prices) else -1
                lower = bucket_vol[sorted_prices[lo_idx - 1]] if lo_idx - 1 >= 0 else -1
                if upper < 0 and lower < 0:
                    break
                if upper >= lower:
                    hi_idx += 1
                    captured += upper
                else:
                    lo_idx -= 1
                    captured += lower
            
            return jsonify({
                'ok': True,
                'symbol': symbol,
                'poc': round(poc_price, 4),
                'vah': round(sorted_prices[hi_idx], 4),
                'val': round(sorted_prices[lo_idx], 4),
                'total_volume': round(total_vol, 4),
                'value_area_pct': round(captured / total_vol if total_vol else 0, 4),
                'bucket_size': bucket_size,
                'lookback_hours': hours,
                'interval': interval,
                'kline_count': len(klines),
            })
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    @app.route('/api/liquidation-map/toggle', methods=['POST'])
    def api_liqmap_toggle():
        """Enable/disable the daemon globally (persisted in DB setting)."""
        try:
            from storage.db_operations import get_db
            data = request.get_json() or {}
            enabled = bool(data.get('enabled'))
            get_db().set_setting('liquidation_map_enabled',
                                   '1' if enabled else '0')
            # Start/stop the daemon to honor the new setting immediately
            from detection.liquidation_map import (
                get_liquidation_map, init_liquidation_map)
            from detection.market_data import get_market_data
            lm = get_liquidation_map()
            if enabled:
                if lm is None:
                    lm = init_liquidation_map(db=get_db(),
                                                market_data=get_market_data())
                if not lm.is_running():
                    lm.start()
            else:
                if lm is not None and lm.is_running():
                    lm.stop()
            return jsonify({'ok': True, 'enabled': enabled})
        except Exception as e:
            return jsonify({'ok': False, 'reason': str(e)})
    
    # End of register_api_routes


# Create app with all routes
def get_app():
    """Get configured Flask app"""
    app = create_app()
    register_api_routes(app)
    return app


# Module-level app instance for gunicorn
app = get_app()


# For direct run
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)


def compute_bias(db, symbol, wl=None):
    """Shared trade-bias computation (LONG / SHORT / WAIT) used by both the
    /api/sm/bias endpoint and the server-side Auto-gate loop.

    db  — database handle
    symbol — already normalized (no .P)
    wl  — optional watchlist-consensus dict {src, n_long, n_short, n_flat}
          from the frontend; when None, falls back to scanner scores.
    Returns a plain dict (endpoint wraps it in jsonify).
    """
    import time as _t
    symbol = (symbol or 'BTCUSDT').upper().strip()
    if symbol.endswith('.P'):
        symbol = symbol[:-2]
    # Short-TTL result cache. compute_bias is heavy (klines fetch for squeeze +
    # forecast + liq-map + move-potential) and is hit by THREE consumers — the
    # panel poll, the FF tick (BTCUSDT) and the auto-gate — so without this the
    # same work runs several times within seconds and the panel feels slow to
    # paint. Keyed by symbol + watchlist signature.
    _wlsig = ''
    if wl:
        _wlsig = f"{wl.get('src','')}:{wl.get('n_long',0)}:{wl.get('n_short',0)}:{wl.get('n_flat',0)}"
    _ck = (symbol, _wlsig)
    _now = _t.time()
    _cache = globals().setdefault('_BIAS_RESULT_CACHE', {})
    _hit = _cache.get(_ck)
    if _hit and (_now - _hit[0]) < 8.0:
        return _hit[1]
    comp = {}
    reasons = []
    fc_side = 0  # +1 long, -1 short, 0 none/disagree
    try:
        from detection.forecast_engine import get_forecast_engine
        fe = get_forecast_engine()
        # Warm the forecast/CTR cache for THIS symbol on demand — otherwise a
        # coin the background scanner hasn't reached yet (fresh watchlist coin)
        # shows blank 1H/4H/CTR badges. Guarded by max_age so warm coins skip.
        if fe:
            try:
                # CTR TF must match what the SCANNER uses (stored inside the
                # 'smc_settings' blob, NOT a standalone key) — otherwise the
                # on-demand warm recomputes CTR at the wrong TF (e.g. 1h) and
                # the badge shows «CTR·1H» while the setting is 15m.
                _ctf = '1h'
                try:
                    from detection.smc_scanner import get_smc_scanner
                    _sc = get_smc_scanner()
                    if _sc:
                        _ctf = _sc.get_settings().get('ctr_timeframe', '1h')
                except Exception:
                    pass
                fe.ensure_fresh(symbol, ctr_tf=_ctf)
            except Exception:
                pass
        cached = fe.get(symbol) if fe else None
        if cached:
            f1 = cached.get('forecast_1h') or {}
            f4 = cached.get('forecast_4h') or {}
            s1, s4 = f1.get('side', 0), f4.get('side', 0)
            comp['forecast'] = {
                'f1_side': s1, 'f1_conf': f1.get('confidence', 0),
                'f4_side': s4, 'f4_conf': f4.get('confidence', 0)}
            # Each timeframe gets its own reason line, coloured by ITS own
            # direction — 1H and 4H are independent levers now.
            # Show BOTH numbers: the REAL directional strength `pct`
            # (sum/12·100, the true magnitude) and the coarse `confidence`
            # tier (50/60/75/90). The two %-values are drawn in a distinct
            # colour so they stand out from the green/red line; the reason
            # text is rendered via innerHTML on the panel, so the spans apply.
            _NUMC = '#67e8f9'  # distinct colour for the numeric values

            def _fc_line(tf, sd, cf, pc):
                if not sd or not cf:
                    return ('wait', f"Forecast {tf}: нейтральний", 'wait')
                d = 'LONG' if sd > 0 else 'SHORT'
                strength = abs(int(pc or 0))
                return ('ok',
                        f'Forecast {tf}: {d} '
                        f'<span style="color:{_NUMC};font-weight:700">{strength}%</span> '
                        f'(впевненість <span style="color:{_NUMC};font-weight:700">{cf}%</span>)',
                        'long' if sd > 0 else 'short')
            reasons.append(_fc_line('1H', s1, f1.get('confidence', 0), f1.get('pct', 0)))
            reasons.append(_fc_line('4H', s4, f4.get('confidence', 0), f4.get('pct', 0)))
            if s1 and s1 == s4:
                fc_side = 1 if s1 > 0 else -1
        else:
            comp['forecast'] = None
            reasons.append(('wait', "Forecast немає даних"))
    except Exception as e:
        comp['forecast'] = None
        reasons.append(('wait', "Forecast недоступний"))

    # --- Squeeze fuel direction (reference-calibrated) ---
    fuel_side = 0
    try:
        from detection.market_data import get_market_data
        from detection.squeeze import calc_squeeze
        from detection.liquidation_map.liquidation_map import get_liquidation_map
        md = get_market_data()
        kl = md.fetch_klines(symbol, interval='1h', limit=120) if md else None
        sq = calc_squeeze(kl or [])
        lm = get_liquidation_map()
        fa = fb = 0.0
        if lm is not None:
            # Register symbol so liq-map scans it. Without this, only BTC/ETH +
            # FF-flagged coins + recently UI-viewed coins have data; everything
            # else shows "Liq-палива немає даних". request_symbol adds it to the
            # on-demand list (30-min TTL, refreshed each call).
            try:
                lm.request_symbol(symbol)
            except Exception:
                pass
            try:
                prof = db.get_setting('liqmap_decay_profile', 'tori')
            except Exception:
                prof = 'tori'
            lst = lm.get_state(symbol, lookback_hours=24, profile=prof)
            mark = lst.get('mark_price')
            for lev in (lst.get('levels') or []):
                if not mark:
                    break
                dist = abs(lev['price'] - mark) / mark * 100.0
                if dist > 15:
                    continue
                w = lev['usd'] / (1.0 + dist / 2.0)
                if lev['price'] > mark:
                    fa += w
                else:
                    fb += w
        den = fa + fb
        fuel_dir = (fa - fb) / den if den > 0 else 0.0
        comp['fuel'] = {'above_usd': round(fa, 0), 'below_usd': round(fb, 0),
                        'dir': round(fuel_dir, 3),
                        'squeeze_on': sq.get('squeeze_on', False),
                        'band': sq.get('band', 'off')}
        if den <= 0:
            reasons.append(('wait', "Liq-палива немає даних"))
        elif fuel_dir > 0.1:
            fuel_side = 1
            reasons.append(('ok', "VSV-бабло ↑ зверху → тягне в LONG", 'long'))
        elif fuel_dir < -0.1:
            fuel_side = -1
            reasons.append(('ok', "VSV-бабло ↓ знизу → тягне в SHORT", 'short'))
        else:
            reasons.append(('wait', "VSV-бабло ⚖ рівновага — напрямку немає"))
    except Exception:
        comp['fuel'] = None
        reasons.append(('wait', "Squeeze/fuel недоступний"))

    # --- Book imbalance + manipulation trust ---
    trust_ok = True
    try:
        from detection.orderbook_collector import (
            fetch_aggregated_orderbook, compute_walls_buckets_v3)
        snap = fetch_aggregated_orderbook(symbol)
        walls = compute_walls_buckets_v3(snap) if snap else {}
        imb = walls.get('imbalance_pct', 0) or 0
        comp['imbalance_pct'] = round(imb, 1)
        manip = walls.get('manipulation') or {}
        mpct = manip.get('pct', 0)
        comp['manipulation'] = {'pct': mpct,
                                'low_sample': manip.get('low_sample', False)}
        if not manip.get('low_sample') and mpct >= 50:
            trust_ok = False
            reasons.append(('warn', f"Маніпуляція {mpct:.0f}% — книзі не вірити"))
        elif manip.get('low_sample'):
            reasons.append(('wait', "Маніпуляція: збір статистики"))
    except Exception:
        comp['imbalance_pct'] = None
        comp['manipulation'] = None

    # NOTE: Exchange sentiment was removed from the verdict calculation
    # (2026-06-14, user request). It no longer affects confidence or the
    # reasons list — it's purely informational and rendered separately on
    # the Trade-Direction panel with its own crowd-extreme caption. The
    # snapshot is still attached to the response below for the UI.

    # --- Watchlist consensus (how many watchlist coins lean which way) ---
    # PREFERRED source: the active watchlist FILTER passed from the UI
    # (★ OB-filter direction, or ▲ Volumized-trend), counting ONLY coins
    # that carry that marker. The frontend computes it because the
    # markers live there (wlObStates / wlVolumizedTrends), and passes
    # counts via query params wl_long / wl_short / wl_total / wl_src.
    # FALLBACK (no filter active): the signal scanner's persisted
    # per-symbol long/short scores, same as before.
    wl_side = 0
    wl_src = (wl or {}).get('src', '') if wl else ''
    if wl and wl_src:
        # Frontend-provided, filter-based consensus (passed in)
        try:
            n_long = int(wl.get('n_long', 0))
            n_short = int(wl.get('n_short', 0))
            n_flat = int(wl.get('n_flat', 0))
            total = n_long + n_short + n_flat
            src_label = {'ob': '★ OB-фільтр',
                         'vol': '▲ Volumized',
                         'dots': '⬤ Статус монет'}.get(wl_src, wl_src)
            if total > 0:
                long_share = round(n_long / total * 100, 0)
                short_share = round(n_short / total * 100, 0)
                comp['watchlist'] = {
                    'total': total, 'n_long': n_long, 'n_short': n_short,
                    'n_flat': n_flat, 'long_pct': long_share,
                    'short_pct': short_share, 'source': wl_src}
                decisive = n_long + n_short
                if decisive > 0:
                    maj = n_long / decisive
                    if maj >= 0.60 and n_long >= 2:
                        wl_side = 1
                        reasons.append(('ok', f"{src_label}: {n_long}/{total} монет "
                                        f"LONG ({long_share:.0f}%)", 'long'))
                    elif maj <= 0.40 and n_short >= 2:
                        wl_side = -1
                        reasons.append(('ok', f"{src_label}: {n_short}/{total} монет "
                                        f"SHORT ({short_share:.0f}%)", 'short'))
                    else:
                        reasons.append(('wait', f"{src_label} розділений "
                                        f"({n_long}↑ / {n_short}↓)"))
                else:
                    reasons.append(('wait', f"{src_label}: немає напрямлених монет"))
            else:
                comp['watchlist'] = None
        except Exception:
            comp['watchlist'] = None
    else:
        # Fallback: scanner scores across the whole watchlist
        try:
            import json as _json
            scores_raw = db.get_setting('liqmap_signal_scores', '{}')
            scores = _json.loads(scores_raw) if scores_raw else {}
            n_long = n_short = n_flat = 0
            for sym, v in scores.items():
                ls = v.get('long', 0) or 0
                ss = v.get('short', 0) or 0
                if max(ls, ss) < 40:
                    n_flat += 1
                elif ls > ss:
                    n_long += 1
                else:
                    n_short += 1
            total = n_long + n_short + n_flat
            if total > 0:
                long_share = round(n_long / total * 100, 0)
                short_share = round(n_short / total * 100, 0)
                comp['watchlist'] = {
                    'total': total, 'n_long': n_long, 'n_short': n_short,
                    'n_flat': n_flat, 'long_pct': long_share,
                    'short_pct': short_share, 'source': 'scanner'}
                decisive = n_long + n_short
                if decisive > 0:
                    maj = n_long / decisive
                    if maj >= 0.60 and n_long >= 2:
                        wl_side = 1
                        reasons.append(('ok', f"Watchlist (score): {n_long}/{total} "
                                        f"LONG ({long_share:.0f}%)", 'long'))
                    elif maj <= 0.40 and n_short >= 2:
                        wl_side = -1
                        reasons.append(('ok', f"Watchlist (score): {n_short}/{total} "
                                        f"SHORT ({short_share:.0f}%)", 'short'))
                    else:
                        reasons.append(('wait', f"Watchlist розділений "
                                        f"({n_long}↑ / {n_short}↓ / {n_flat}•)"))
            else:
                comp['watchlist'] = None
        except Exception:
            comp['watchlist'] = None

    # --- Verdict ---
    verdict, confidence = 'WAIT', 0
    # Three directional votes: forecast, liq-fuel, watchlist consensus.
    # Watchlist consensus can be toggled off via sm_use_watchlist_consensus.
    use_wl = str(db.get_setting('sm_use_watchlist_consensus', 'true')).lower() in ('true', '1')
    votes_pool = [fc_side, fuel_side]
    if use_wl:
        votes_pool.append(wl_side)
    dir_votes = [v for v in votes_pool if v != 0]
    agree = dir_votes and all(v == dir_votes[0] for v in dir_votes)
    if agree and len(dir_votes) >= 1:
        side = dir_votes[0]
        # base confidence scales with how many independent signals agree
        confidence = 40 + 20 * len(dir_votes)
        # imbalance nudge in the same direction
        imb = comp.get('imbalance_pct') or 0
        if (side > 0 and imb > 0) or (side < 0 and imb < 0):
            confidence += 10
        if not trust_ok:
            confidence -= 30
        confidence = max(0, min(100, confidence))
        if confidence >= 60 and trust_ok:
            verdict = 'LONG' if side > 0 else 'SHORT'
        else:
            verdict = 'WAIT'
    # sentiment snapshot always included so the board can render it
    try:
        from detection.market_sentiment import get_sentiment as _gs
        _s = _gs('bybit')
        if _s.get('ok'):
            comp['sentiment'] = {'long_pct': _s['long_pct'],
                                 'short_pct': _s['short_pct'],
                                 'bias': _s['bias']}
    except Exception:
        pass
    # Live price for the board (scanner cache first — no extra API hit —
    # then Bybit fallback for symbols outside the watchlist).
    price = None
    try:
        from detection.smc_scanner import get_smc_scanner
        sc = get_smc_scanner()
        if sc:
            price = sc._get_live_price(symbol)
        if not price:
            from core.bybit_connector import get_connector
            bc = get_connector()
            if bc:
                p = bc.get_price(symbol)
                if p and p > 0:
                    price = p
    except Exception:
        price = None
    # Move-potential snapshot — objective ATR / exhaustion / runway.
    # Computed for BOTH directions (LONG and SHORT) so the board can show
    # them side-by-side: this is the key to understanding why the verdict
    # flips. When SHORT is EXHAUSTED (63%) and LONG is FRESH (31%), the
    # verdict naturally tilts LONG — and the user can SEE that, instead of
    # the panel just swapping numbers. Pure measurement (no future-% promises).
    move = None          # current verdict direction (back-compat)
    move_long = None     # always LONG perspective
    move_short = None    # always SHORT perspective
    try:
        from detection.move_potential import analyze_move_potential
        mp_side = verdict if verdict in ('LONG', 'SHORT') else (
            'LONG' if (comp.get('forecast', {}) or {}).get('f1_side', 0) > 0
            else 'SHORT')
        # Work bars: prefer scanner LTF cache (the TF the bot trades, 15m);
        # fall back to the 1H klines already fetched above for squeeze.
        mp_klines = None
        try:
            from detection.smc_scanner import get_smc_scanner
            _sc = get_smc_scanner()
            if _sc:
                mp_klines = _sc._get_cached_klines(symbol)
        except Exception:
            mp_klines = None
        bars_per_day = 96  # 15m bars
        if not mp_klines:
            mp_klines = kl  # 1h fallback
            bars_per_day = 24
        # Liquidation levels (reuse fuel computation's state if present)
        liq_levels = None
        try:
            liq_levels = (lst.get('levels') if 'lst' in dir() and lst else None)
        except Exception:
            liq_levels = None
        if mp_klines and len(mp_klines) >= 20:
            move_long = analyze_move_potential(
                side='LONG', klines=mp_klines,
                liquidation_levels=liq_levels,
                bars_per_day=bars_per_day)
            move_short = analyze_move_potential(
                side='SHORT', klines=mp_klines,
                liquidation_levels=liq_levels,
                bars_per_day=bars_per_day)
            # `move` = the verdict-side one, for any legacy consumer.
            move = move_long if mp_side == 'LONG' else move_short
    except Exception as e:
        move = None
        move_long = None
        move_short = None

    # CTR-15M (cheap, from forecast cache) + Decision Center verdict — so the
    # info-site banner shows the SAME data as the bot without polling the heavy
    # /api/smc/chart. Both cached inside this result (short TTL) → no per-poll cost.
    _ctr = None
    try:
        from detection.forecast_engine import get_forecast_engine
        _fe = get_forecast_engine()
        if _fe:
            _fc = _fe.get(symbol)
            if _fc:
                _ctr = _fc.get('ctr')
                # ⚡ 1H CTR alongside the primary TF — cheap (per-(sym,'1h') cache,
                # TTL 5m). Copy the dict so we never mutate the forecast cache.
                # Skipped when the primary TF is already 1h (no duplicate).
                if isinstance(_ctr, dict) and str(_ctr.get('tf') or '').lower() != '1h':
                    try:
                        _h1 = _fe.get_ctr_tf(symbol, '1h')
                        if _h1 and _h1.get('stc') is not None:
                            _s1 = float(_h1['stc'])
                            _ctr = dict(_ctr)
                            _ctr['stc_1h'] = round(_s1, 1)
                            _ctr['lean_1h'] = ('SHORT' if _s1 > 50
                                               else ('LONG' if _s1 < 50 else None))
                            _ctr['lean_pct_1h'] = round(abs(_s1 - 50.0) / 50.0 * 100.0)
                    except Exception:
                        pass
                # ⚡ 4H CTR alongside (per-symbol, cheap — TTL 15m). Skip коли ТФ уже 4h.
                if isinstance(_ctr, dict) and str(_ctr.get('tf') or '').lower() != '4h':
                    try:
                        _h4 = _fe.get_ctr_tf(symbol, '4h')
                        if _h4 and _h4.get('stc') is not None:
                            _s4 = float(_h4['stc'])
                            _ctr = dict(_ctr)
                            _ctr['stc_4h'] = round(_s4, 1)
                            _ctr['lean_4h'] = ('SHORT' if _s4 > 50
                                               else ('LONG' if _s4 < 50 else None))
                            _ctr['lean_pct_4h'] = round(abs(_s4 - 50.0) / 50.0 * 100.0)
                    except Exception:
                        pass
    except Exception:
        _ctr = None
    _decision = None
    try:
        if price and price > 0:
            from detection.trade_manager import get_trade_manager
            _tm = get_trade_manager()
            if _tm:
                _decision = _tm.compute_decision(symbol, price)
    except Exception:
        _decision = None

    # ⚡ CTR_STC — розклад по 15m/1H/4H + напрямок для режиму Smart Direction «CTR_STC».
    _ctr_stc = None
    try:
        from detection.ctr_direction import compute_ctr_direction
        _ctr_stc = compute_ctr_direction(symbol)
    except Exception:
        _ctr_stc = None

    # 🧩 Confluence — згода незалежних вимірів (тренд+forecast+бабло) + гейт виснаження.
    _confluence = None
    try:
        from detection.confluence_direction import compute_confluence
        _confluence = compute_confluence(get_db(), symbol, {
            'components': comp, 'move_long': move_long, 'move_short': move_short,
            'verdict': verdict})
    except Exception:
        _confluence = None

    # 🔮 Явний прогноз-напрямок 1H / 4H (той самий forecast-движок, що й бейджі
    # на графіку) — щоб панель Smart Direction показувала ЧІТКЕ визначення у %
    # та підпис сили окремо для 1Н і 4Н таймфреймів.
    _forecast_1h = _forecast_4h = None
    try:
        from detection.forecast_engine import get_forecast_engine
        _fe2 = get_forecast_engine()
        if _fe2:
            _fcx = _fe2.ensure_fresh(symbol, max_age=120.0) or _fe2.get(symbol) or {}
            _forecast_1h = _fcx.get('forecast_1h')
            _forecast_4h = _fcx.get('forecast_4h')
    except Exception:
        _forecast_1h = _forecast_4h = None

    _result = {'ok': True, 'symbol': symbol, 'verdict': verdict,
               'confidence': confidence, 'components': comp,
               'reasons': reasons, 'price': price, 'move': move,
               'move_long': move_long, 'move_short': move_short,
               'ctr': _ctr, 'ctr_stc': _ctr_stc, 'confluence': _confluence,
               'forecast_1h': _forecast_1h, 'forecast_4h': _forecast_4h,
               'decision': _decision, 'ts': _t.time()}
    _cache[_ck] = (_now, _result)
    return _result


def compute_bias_for_ff(db, symbol):
    """Лагідніша версія compute_bias спеціально для Fuel Auto-Filter.

    Відмінності від звичайного compute_bias:
    1. Не вимагає повної згоди всіх 3 голосів (forecast, fuel, watchlist)
    2. Достатньо 2 з 3 співпадаючих голосів, або навіть 1 сильного
    3. Нижчий поріг confidence (50 замість 60) для віддання вердикту
    4. Більш толерантний до маніпуляції - не блокує LONG/SHORT за mpct < 70%
    5. Якщо forecast 1H і 4H не співпадають, бере пріоритет 1H (коротший TF)

    Це дозволяє FF відкривати позиції навіть коли основний алгоритм каже WAIT.
    """
    import time as _t
    symbol = (symbol or 'BTCUSDT').upper().strip()
    if symbol.endswith('.P'):
        symbol = symbol[:-2]

    comp = {}
    reasons = []
    fc_side = 0  # +1 long, -1 short, 0 none/disagree

    # Forecast - м'якша логіка: якщо 1H і 4H не співпадають, беремо 1H
    try:
        from detection.forecast_engine import get_forecast_engine
        fe = get_forecast_engine()
        cached = fe.get(symbol) if fe else None
        if cached:
            f1 = cached.get('forecast_1h') or {}
            f4 = cached.get('forecast_4h') or {}
            s1, s4 = f1.get('side', 0), f4.get('side', 0)
            c1, c4 = f1.get('confidence', 0), f4.get('confidence', 0)
            comp['forecast'] = {
                'f1_side': s1, 'f1_conf': c1,
                'f4_side': s4, 'f4_conf': c4}

            def _fc_line(tf, sd, cf):
                if not sd or not cf:
                    return ('wait', f"Forecast {tf}: нейтральний", 'wait')
                d = 'LONG' if sd > 0 else 'SHORT'
                return ('ok', f"Forecast {tf}: {d} {cf}%",
                        'long' if sd > 0 else 'short')
            reasons.append(_fc_line('1H', s1, c1))
            reasons.append(_fc_line('4H', s4, c4))

            # М'якша логіка: якщо обидва співпадають - супер. Якщо ні - беремо 1H
            if s1 and s1 == s4:
                fc_side = 1 if s1 > 0 else -1
            elif s1 and c1 >= 50:  # пріоритет 1H якщо є впевненість
                fc_side = 1 if s1 > 0 else -1
            elif s4 and c4 >= 60:  # 4H тільки якщо дуже впевнений
                fc_side = 1 if s4 > 0 else -1
        else:
            comp['forecast'] = None
            # Для FF відсутність forecast не критична
    except Exception:
        comp['forecast'] = None

    # Fuel - те саме
    fuel_side = 0
    kl = None    # 1h klines (reused below for move potential / exhaustion)
    lst = None   # liq-map state (reused below for move potential / exhaustion)
    try:
        from detection.market_data import get_market_data
        from detection.squeeze import calc_squeeze
        from detection.liquidation_map.liquidation_map import get_liquidation_map
        md = get_market_data()
        kl = md.fetch_klines(symbol, interval='1h', limit=120) if md else None
        sq = calc_squeeze(kl or [])
        lm = get_liquidation_map()
        fa = fb = 0.0
        if lm is not None:
            # Register symbol so liq-map scans it. Without this, only BTC/ETH +
            # FF-flagged coins + recently UI-viewed coins have data; everything
            # else shows "Liq-палива немає даних". request_symbol adds it to the
            # on-demand list (30-min TTL, refreshed each call).
            try:
                lm.request_symbol(symbol)
            except Exception:
                pass
            try:
                prof = db.get_setting('liqmap_decay_profile', 'tori')
            except Exception:
                prof = 'tori'
            lst = lm.get_state(symbol, lookback_hours=24, profile=prof)
            mark = lst.get('mark_price')
            for lev in (lst.get('levels') or []):
                if not mark:
                    break
                dist = abs(lev['price'] - mark) / mark * 100.0
                if dist > 15:
                    continue
                w = lev['usd'] / (1.0 + dist / 2.0)
                if lev['price'] > mark:
                    fa += w
                else:
                    fb += w
        den = fa + fb
        fuel_dir = (fa - fb) / den if den > 0 else 0.0
        comp['fuel'] = {'above_usd': round(fa, 0), 'below_usd': round(fb, 0),
                        'dir': round(fuel_dir, 3),
                        'squeeze_on': sq.get('squeeze_on', False),
                        'band': sq.get('band', 'off')}
        if den <= 0:
            reasons.append(('wait', "Liq-палива немає даних"))
        elif fuel_dir > 0.1:
            fuel_side = 1
            reasons.append(('ok', "VSV-бабло ↑ зверху → тягне в LONG", 'long'))
        elif fuel_dir < -0.1:
            fuel_side = -1
            reasons.append(('ok', "VSV-бабло ↓ знизу → тягне в SHORT", 'short'))
        else:
            reasons.append(('wait', "VSV-бабло ⚖ рівновага — напрямку немає"))
    except Exception:
        comp['fuel'] = None

    # Book imbalance + маніпуляція - лагідніша перевірка
    trust_ok = True
    try:
        from detection.orderbook_collector import (
            fetch_aggregated_orderbook, compute_walls_buckets_v3)
        snap = fetch_aggregated_orderbook(symbol)
        walls = compute_walls_buckets_v3(snap) if snap else {}
        imb = walls.get('imbalance_pct', 0) or 0
        comp['imbalance_pct'] = round(imb, 1)
        manip = walls.get('manipulation') or {}
        mpct = manip.get('pct', 0)
        comp['manipulation'] = {'pct': mpct,
                                'low_sample': manip.get('low_sample', False)}
        # М'якше: тільки при дуже високій маніпуляції (≥70%) блокуємо
        if not manip.get('low_sample') and mpct >= 70:
            trust_ok = False
            reasons.append(('warn', f"Маніпуляція {mpct:.0f}% — книзі не вірити"))
    except Exception:
        comp['imbalance_pct'] = None
        comp['manipulation'] = None

    # Watchlist - НЕ беремо до уваги для FF (за дизайном)
    comp['watchlist'] = None
    wl_side = 0

    # Вердикт - М'ЯКІША ЛОГІКА
    verdict, confidence = 'WAIT', 0
    # Два головних голоси: forecast та fuel (watchlist виключений)
    dir_votes = [v for v in (fc_side, fuel_side) if v != 0]

    if len(dir_votes) >= 2 and all(v == dir_votes[0] for v in dir_votes):
        # Обидва співпадають - сильний сигнал
        side = dir_votes[0]
        confidence = 70  # вища впевненість при згоді
        # Imbalance в тому ж напрямку
        imb = comp.get('imbalance_pct') or 0
        if (side > 0 and imb > 0) or (side < 0 and imb < 0):
            confidence += 10
        if not trust_ok:
            confidence -= 20  # м'якше покарання за маніпуляцію
        confidence = max(0, min(100, confidence))
        if confidence >= 50:  # НИЖЧИЙ ПОРІГ для FF
            verdict = 'LONG' if side > 0 else 'SHORT'
        else:
            verdict = 'WAIT'
    elif len(dir_votes) == 1:
        # Один голос - слабший, але може бути достатній
        side = dir_votes[0]
        # Перевіримо, чи це fuel (сильніший для FF)
        if dir_votes[0] == fuel_side and abs(comp.get('fuel', {}).get('dir', 0)) > 0.15:
            # Сильний fuel сам по собі може дати зелене світло
            confidence = 55
            imb = comp.get('imbalance_pct') or 0
            if (side > 0 and imb > 0) or (side < 0 and imb < 0):
                confidence += 5
            if not trust_ok:
                confidence -= 15
            confidence = max(0, min(100, confidence))
            if confidence >= 50:
                verdict = 'LONG' if side > 0 else 'SHORT'
        else:
            # Один голос без fuel - WAIT
            verdict = 'WAIT'

    # Move potential / exhaustion — SAME computation as compute_bias so FF's
    # "Виснаженість" column matches the "Потенціал LONG/SHORT" panel exactly.
    # Without this block move_long/move_short are absent and FF shows "—".
    move = None
    move_long = None
    move_short = None
    try:
        from detection.move_potential import analyze_move_potential
        mp_side = verdict if verdict in ('LONG', 'SHORT') else (
            'LONG' if (comp.get('forecast', {}) or {}).get('f1_side', 0) > 0
            else 'SHORT')
        # Work bars: prefer scanner LTF cache (15m), fall back to 1H klines.
        mp_klines = None
        try:
            from detection.smc_scanner import get_smc_scanner
            _sc = get_smc_scanner()
            if _sc:
                mp_klines = _sc._get_cached_klines(symbol)
        except Exception:
            mp_klines = None
        bars_per_day = 96  # 15m bars
        if not mp_klines:
            mp_klines = kl  # 1h fallback
            bars_per_day = 24
        liq_levels = lst.get('levels') if lst else None
        if mp_klines and len(mp_klines) >= 20:
            move_long = analyze_move_potential(
                side='LONG', klines=mp_klines,
                liquidation_levels=liq_levels,
                bars_per_day=bars_per_day)
            move_short = analyze_move_potential(
                side='SHORT', klines=mp_klines,
                liquidation_levels=liq_levels,
                bars_per_day=bars_per_day)
            move = move_long if mp_side == 'LONG' else move_short
    except Exception:
        move = None
        move_long = None
        move_short = None

    return {'ok': True, 'symbol': symbol, 'verdict': verdict,
            'confidence': confidence, 'components': comp,
            'reasons': reasons, 'move': move,
            'move_long': move_long, 'move_short': move_short,
            'ts': _t.time()}
