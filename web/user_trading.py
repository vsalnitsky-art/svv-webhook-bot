"""👤 КАБІНЕТ: Trade Manager користувача, ✋ ручні угоди і ключі біржі.

🗑 15.12: торгівлю «за сигналами ⚠ Аномалій обсягу» (24.11) ПРИБРАНО повністю —
дослівно: «ця торгівля по сигналам не оправдовує себе взагалі. Оповіщення
аномалій в телеграм залиш». Лишились:
• 👤 ХТО ТОРГУЄ: адміністратор = Trade Manager БОТА (ключі бота); кожен інший
  користувач — свій ОСОБИСТИЙ Trade Manager (`detection/user_tm.py`) з
  ВЛАСНИМИ ключами (`web.user_keys`). Ключі бота угоди користувача не бачать.
• Книги користувача — з прав (🛡 `trade_*` / `term_*`).
• Ключі біржі: адміністратор — `web.exchange_keys` (ключі бота);
  користувач — `web.user_keys` (лише свої, лише для свого TM).
"""
BOOKS = ('paper', 'real')
BOOK_UA = {'paper': '🧪 paper', 'real': '🏦 реальна'}


def _norm_symbol(x):
    try:
        from web.info_portal import norm_symbol
        return norm_symbol(x)
    except Exception:
        s = str(x or '').upper().strip().replace('/', '').replace('-', '')
        return s if s.endswith('USDT') else (s + 'USDT' if s else '')


def _perms_mod():
    """web.user_perms без важкого пакетного імпорту (`web/__init__` тягне
    flask_app): той самий модуль на процес (`sys.modules`)."""
    import sys
    m = sys.modules.get('web.user_perms')
    if m is not None:
        return m
    try:
        from web import user_perms as m
        return m
    except Exception:
        import importlib.util
        import os
        sp = importlib.util.spec_from_file_location(
            'web.user_perms', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'user_perms.py'))
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        sys.modules['web.user_perms'] = m
        return m


def user_books(u):
    """🛡 Книги, у які користувачу ДОЗВОЛЕНО торгувати з кабінету (адмін — усі;
    користувачу — ті, що адміністратор увімкнув у «🛡 Керування користувачами»)."""
    if u is None:
        return ()
    try:
        P = _perms_mod()
        return P.books(P.of_user(u))
    except Exception:
        return BOOKS if getattr(u, 'is_admin', False) else ()


def trade_allowed(u) -> bool:
    """Торгівля з кабінету: адміністратор — завжди, користувач — якщо
    адміністратор надав право хоча б на одну книгу."""
    return bool(user_books(u))


def keys_allowed(u) -> bool:
    """🔐 Ключі БОТА — лише адміністратор."""
    return bool(u is not None and getattr(u, 'is_admin', False))


def keys_owner(u) -> str:
    """🔐 Чиї ключі керує цей користувач у кабінеті: 'bot' (адміністратор —
    ключі бота) | 'user' (власні, для свого TM; потрібне право на реальну
    книгу) | '' (ключів немає)."""
    if u is None:
        return ''
    if getattr(u, 'is_admin', False):
        return 'bot'
    # 🔐 15.12: ключі користувача потрібні ЛИШЕ для реальних угод (тестовий
    # рахунок працює без них); форма — лише в особистому кабінеті.
    return 'user' if 'real' in user_books(u) else ''


def _tm():
    try:
        from detection.trade_manager import get_trade_manager
        return get_trade_manager()
    except Exception:
        return None


def _tm_view(tm):
    if tm is None:
        return {'available': False}
    try:
        s = tm.get_settings() if hasattr(tm, 'get_settings') else getattr(tm, '_settings', {})
    except Exception:
        s = {}
    has_key = bool(getattr(getattr(tm, 'bybit', None), 'api_key', None))
    return {'available': True, 'enabled': bool(tm.is_enabled()),
            'test_mode': bool((s or {}).get('test_mode', True)), 'has_key': has_key,
            'max_open': (s or {}).get('max_open_positions')}


_POS_KEYS = ('symbol', 'side', 'entry_price', 'current_price', 'qty', 'pnl_pct',
             'opened_at', 'opened_by', 'manual_sl', 'manual_tp', 'manual_tp1',
             'sl_price', 'tp_price', 'leverage', 'liq_price', 'pnl_net', 'paper_size',
             'cab_avg_n', 'cab_tranches', 'mirror_bot', 'sl_breakeven', 'manual_sl_tf',
             'manual_mode', 'tp1_done')
_CLOSED_KEYS = ('symbol', 'side', 'entry_price', 'exit_price', 'pnl_pct', 'pnl_usd',
                'opened_at', 'closed_at', 'reason', 'opened_by', 'paper_result',
                'cab_avg_n', 'pnl_source', 'peak_pnl_pct')


def _slim(rows, keys, limit=None):
    out = []
    for p in (rows or []):
        if isinstance(p, dict):
            out.append({k: p[k] for k in keys if k in p})
    return out[-limit:][::-1] if limit else out


PAPER_SETTING_KEYS = ('test_mode',)


def paper_strip(settings, books) -> dict:
    """ЧИСТА: 🧪 paper — лише адміністратор (24.11). Без дозволеної книги paper
    налаштування paper (`test_mode`, `paper_*`) клієнту не віддаються."""
    if 'paper' in (books or ()):
        return dict(settings or {})
    return {k: v for k, v in (settings or {}).items()
            if k not in PAPER_SETTING_KEYS and not str(k).startswith('paper_')}


def user_tm_view(t, light=False):
    """Стан ОСОБИСТОГО Trade Manager для кабінету (лише дані власника)."""
    from detection import user_tm as _u
    try:
        st = t.get_state()
    except Exception as e:
        st = {'error': str(e)[:200]}
    s = st.get('settings') or t.get_settings()
    bks = list(t.books())
    v = {'ok': True, 'owner': 'user', 'enabled': bool(s.get('enabled')),
         'running': bool(st.get('running')),
         'has_key': t.bybit is not None, 'books': bks,
         'mirror_allowed': t.mirror_allowed(), 'meta': t.meta(),
         'settings': paper_strip(_u.personal_only(s), bks),
         'positions': _slim(st.get('positions'), _POS_KEYS),
         'stats': st.get('stats') or {}}
    if not light:
        v['closed'] = _slim(st.get('closed_trades'), _CLOSED_KEYS, 40)
    if 'paper' in bks:                 # 🧪 paper — лише коли книгу дозволено
        v['test_mode'] = bool(s.get('test_mode', True))
        v['shadow_positions'] = _slim(st.get('shadow_positions'), _POS_KEYS)
        v['shadow_stats'] = st.get('shadow_stats') or {}
        v['paper_account'] = st.get('paper_account') or {}
        if not light:
            v['shadow_closed'] = _slim(st.get('shadow_closed'), _CLOSED_KEYS, 40)
    else:
        v['meta'] = {**v['meta'], 'mirror_book': 'real'}
    if not light:
        v["log"] = t.user_log(100)
        if t.bybit is not None:
            try:
                v['wallet'] = t.wallet_info()
            except Exception:
                v['wallet'] = {'ok': False}
    return v


def register_user_trading(app):
    from flask import jsonify, request

    def _me():
        from web.auth import current_user
        return current_user()

    def _deny(u):
        if u is None:
            return jsonify({'ok': False, 'error': 'auth_required'}), 401
        return jsonify({'ok': False, 'error': 'no_perm', 'allowed': False,
                        'reason': 'Адміністратор не надав доступ'}), 403

    def _utm(u, create=True):
        """👤 Особистий TM користувача (адміністратор — ні: його TM = бот)."""
        if u is None or getattr(u, 'is_admin', False):
            return None
        from detection import user_tm
        return user_tm.ensure(u.id, u.email) if create else user_tm.get(u.id)

    @app.route('/api/me/trading', methods=['GET'])
    def api_me_trading():
        """Стан картки «Мій Trade Manager»: права, ключі, Trade Manager."""
        u = _me()
        if u is None:
            return _deny(u)
        bks = user_books(u)
        if not bks:
            return jsonify({'ok': True, 'allowed': False,
                            'reason': 'Trade Manager у кабінеті вмикає адміністратор '
                                      '(🛡 Керування користувачами в боті)'})
        adm = keys_allowed(u)
        tm = _tm() if adm else _utm(u)
        view = _tm_view(tm)
        if not adm and tm is None:
            view['need_keys'] = True
        if 'paper' not in bks:
            view.pop('test_mode', None)
        view['owner'] = 'bot' if adm else 'user'
        return jsonify({'ok': True, 'allowed': True, 'books': list(bks),
                        'keys_allowed': bool(keys_owner(u)), 'keys_owner': keys_owner(u),
                        'is_admin': adm, 'tm': view})

    # ── 🔐 ключі: адміністратор — ключі БОТА, користувач — ЛИШЕ свої ─────────
    def _keys_mod(u):
        own = keys_owner(u)
        if own == 'bot':
            from web import exchange_keys
            return own, exchange_keys
        if own == 'user':
            from web import user_keys
            return own, user_keys
        return '', None

    def _out(r, owner):
        return jsonify({**{k: v for k, v in r.items() if k != 'code'}, 'owner': owner}), r.get('code', 200)

    def _pw_ok(u, d):
        """🔐 22.12: зміна ключів — лише з паролем акаунта (крадений токен
        сторінки або відкрита чужа вкладка ключі не підмінять і не видалять)."""
        return password_ok(u, (d or {}).get('password'))

    @app.route('/api/me/keys', methods=['GET', 'POST'])
    def api_me_keys():
        u = _me()
        own, m = _keys_mod(u)
        if m is None:
            return _deny(u)
        if request.method == 'POST':
            d = request.get_json(silent=True) or {}
            if not _pw_ok(u, d):
                return _out({'ok': False, 'code': 403, 'need_password': True,
                             'error': 'Підтвердіть дію паролем від акаунта'}, own)
            k, sc = d.get('api_key') or '', d.get('api_secret') or ''
            r = m.save(k, sc) if own == 'bot' else m.save(u.id, k, sc)
            return _out(r, own)
        return _out(m.status() if own == 'bot' else m.status(u.id), own)

    @app.route('/api/me/keys/clear', methods=['POST'])
    def api_me_keys_clear():
        u = _me()
        own, m = _keys_mod(u)
        if m is None:
            return _deny(u)
        d = request.get_json(silent=True) or {}
        if not _pw_ok(u, d):
            return _out({'ok': False, 'code': 403, 'need_password': True,
                         'error': 'Підтвердіть дію паролем від акаунта'}, own)
        return _out(m.clear() if own == 'bot' else m.clear(u.id, force=bool(d.get('force'))), own)

    @app.route('/api/me/keys/test', methods=['POST'])
    def api_me_keys_test():
        u = _me()
        own, m = _keys_mod(u)
        if m is None:
            return _deny(u)
        return _out(m.test() if own == 'bot' else m.test(u.id), own)

    # ── 👤 МІЙ TRADE MANAGER ───────────────────────────────────────────────
    def _tm_guard():
        u = _me()
        if u is None:
            return None, None, _deny(u)
        if getattr(u, 'is_admin', False):
            return u, None, (jsonify({'ok': True, 'owner': 'bot',
                                      'reason': 'Ваш Trade Manager — це Trade Manager бота'}), 200)
        if not user_books(u):
            return u, None, _deny(u)
        t = _utm(u)
        if t is None:
            # 🔐 TM зʼявляється лише після підключення ключів API
            return u, None, (jsonify({'ok': True, 'owner': 'user', 'need_keys': True,
                                      'reason': 'Підключіть свої ключі API Bybit — після '
                                                'цього зʼявиться ваш Trade Manager'}), 200)
        return u, t, None

    @app.route('/api/me/tm', methods=['GET'])
    def api_me_tm():
        u, t, err = _tm_guard()
        if err:
            return err
        return jsonify(user_tm_view(t, request.args.get('light') == '1'))

    @app.route('/api/me/tm/settings', methods=['POST'])
    def api_me_tm_settings():
        u, t, err = _tm_guard()
        if err:
            return err
        d = request.get_json(silent=True) or {}
        msg = []
        meta = d.get('meta') if isinstance(d.get('meta'), dict) else {}
        if meta:
            meta = dict(meta)
            if meta.get('mirror_signals') and not t.mirror_allowed():
                meta.pop('mirror_signals', None)
                msg.append('🪞 Дублювання угод бота не дозволено адміністратором')
            if meta.get('mirror_book') and meta.get('mirror_book') not in t.books():
                meta.pop('mirror_book', None)
                msg.append('Книга дублювання не дозволена адміністратором')
            t.set_meta(meta)
        st = d.get('settings') if isinstance(d.get('settings'), dict) else {}
        if st:
            st = dict(st)
            if st.get('enabled') and 'real' not in t.books():
                st.pop('enabled', None)
                msg.append('Реальну торгівлю не дозволено адміністратором')
            if st.get('test_mode') and 'paper' not in t.books():
                st.pop('test_mode', None)
                msg.append('Paper-книгу не дозволено адміністратором')
            from detection.activity_log import owner_scope
            with owner_scope(t._log_sink):
                t.update_personal(st)
        return jsonify({**user_tm_view(t, True), 'note': ' · '.join(msg)})

    def _sym_side_book(d, t):
        S = _norm_symbol(d.get('symbol'))
        sd = str(d.get('side') or '').upper()
        bk = d.get('book')
        if not S or bk not in BOOKS:
            return None, None, None, 'невірні параметри'
        if bk not in t.books():
            return None, None, None, 'Адміністратор не дозволив книгу ' + BOOK_UA[bk]
        return S, sd, bk, ''

    @app.route('/api/me/tm/open', methods=['POST'])
    def api_me_tm_open():
        u, t, err = _tm_guard()
        if err:
            return err
        S, sd, bk, why = _sym_side_book(request.get_json(silent=True) or {}, t)
        if why or sd not in ('LONG', 'SHORT'):
            return jsonify({'ok': False, 'reason': why or 'side: LONG / SHORT'}), 400
        from detection import user_tm
        r = user_tm.hand_open(u.id, u.email, S, sd, bk)
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/tm/add', methods=['POST'])
    def api_me_tm_add():
        u, t, err = _tm_guard()
        if err:
            return err
        S, _sd, bk, why = _sym_side_book(request.get_json(silent=True) or {}, t)
        if why:
            return jsonify({'ok': False, 'reason': why}), 400
        from detection import user_tm
        r = user_tm.hand_add(u.id, u.email, S, bk)
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/tm/close', methods=['POST'])
    def api_me_tm_close():
        u, t, err = _tm_guard()
        if err:
            return err
        d = request.get_json(silent=True) or {}
        S = _norm_symbol(d.get('symbol'))
        bk = d.get('book')
        if not S or bk not in BOOKS:
            return jsonify({'ok': False, 'reason': 'невірні параметри'}), 400
        from detection import user_tm
        r = user_tm.hand_close(u.id, u.email, S, bk)
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/tm/levels', methods=['POST'])
    def api_me_tm_levels():
        """✏️ Manual SL / TP-1 / TP-2 своєї угоди (null — не чіпати, '' — зняти)."""
        u, t, err = _tm_guard()
        if err:
            return err
        d = request.get_json(silent=True) or {}
        S = _norm_symbol(d.get('symbol'))
        bk = d.get('book')
        if not S or bk not in BOOKS or bk not in t.books():
            return jsonify({'ok': False, 'reason': 'невірні параметри'}), 400
        from detection import user_tm
        r = user_tm.hand_levels(u.id, u.email, S, bk, sl=d.get('sl'),
                                tp1=d.get('tp1'), tp2=d.get('tp2'))
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/tm/bot', methods=['POST'])
    def api_me_tm_bot():
        """🤖 Тумблер угоди: бот контролює (on) / лише рівні користувача (off)."""
        u, t, err = _tm_guard()
        if err:
            return err
        d = request.get_json(silent=True) or {}
        S = _norm_symbol(d.get('symbol'))
        bk = d.get('book')
        if not S or bk not in BOOKS or bk not in t.books():
            return jsonify({'ok': False, 'reason': 'невірні параметри'}), 400
        from detection import user_tm
        r = user_tm.hand_bot_control(u.id, u.email, S, bk, bool(d.get('on')))
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/tm/clear', methods=['POST'])
    def api_me_tm_clear():
        """🗑 Очистити журнал (what=log) або закриті угоди книги (what=closed)."""
        u, t, err = _tm_guard()
        if err:
            return err
        d = request.get_json(silent=True) or {}
        what, bk = d.get('what'), d.get('book') or 'paper'
        if what not in ('log', 'closed', 'one') or bk not in BOOKS or (what != 'log' and bk not in t.books()):
            return jsonify({'ok': False, 'reason': 'невірні параметри'}), 400
        from detection import user_tm
        r = user_tm.hand_clear(u.id, u.email, what, bk, symbol=_norm_symbol(d.get('symbol')),
                               closed_at=d.get('closed_at'))
        try:
            from web import info_portal
            info_portal.paper_cache_for(t)['at'] = 0.0
        except Exception:
            pass
        return jsonify(r), (200 if r.get('ok') else 400)

    # ── 📈 ТЕРМІНАЛ: угода з об'єкта Long / Short на графіку (15.12) ─────────
    def _term_books(u):
        if u is None:
            return ()
        try:
            P = _perms_mod()
            return P.terminal_books(P.of_user(u))
        except Exception:
            return ()

    @app.route('/api/me/terminal', methods=['GET'])
    def api_me_terminal():
        u = _me()
        if u is None:
            return _deny(u)
        bks = list(_term_books(u))
        adm = bool(getattr(u, 'is_admin', False))
        has_key = True
        if not adm and 'real' in bks:
            from detection import user_tm
            has_key = user_tm.has_keys(u.id)
        return jsonify({'ok': True, 'books': bks, 'owner': 'bot' if adm else 'user',
                        'has_key': has_key})

    @app.route('/api/me/terminal/open', methods=['POST'])
    def api_me_terminal_open():
        u = _me()
        if u is None:
            return _deny(u)
        d = request.get_json(silent=True) or {}
        bk = d.get('book')
        if bk not in _term_books(u):
            return jsonify({'ok': False, 'error': 'no_perm',
                            'reason': 'Адміністратор не ввімкнув ' +
                                      ('реальний' if bk == 'real' else 'тестовий') + ' термінал'}), 403
        from detection import user_tm
        if getattr(u, 'is_admin', False):
            tm, sink = _tm(), None              # адміністратор: Trade Manager бота
        else:
            tm = _utm(u)
            sink = getattr(tm, '_log_sink', None)
            if tm is None:
                return jsonify({'ok': False, 'reason': 'Підключіть свої ключі API Bybit — '
                                                       'без них реальну угоду не відкрити'}), 400
            if bk == 'real' and tm.bybit is None:
                return jsonify({'ok': False, 'reason': 'ваші ключі біржі не задано — '
                                                       'реальну угоду не відкрити'}), 400
        r = user_tm.terminal_open(tm, _norm_symbol(d.get('symbol')), d.get('side'), bk,
                                  d.get('sl'), d.get('tp'), log_sink=sink,
                                  margin_usd=d.get('margin_usd'))
        return jsonify(r), (200 if r.get('ok') else 400)

    # ── 📈 16.12 ТОРГОВА ПАНЕЛЬ ГРАФІКА (як у TradingView) ───────────────────
    # Ринок / Ліміт / Стоп, лінії позиції й рівнів, часткове закриття. Власник:
    # адміністратор → Trade Manager бота, користувач → ЙОГО Trade Manager (його
    # ключі; ключі бота й користувача не змішуються).
    from detection import term_orders as _TO
    _TO.init_term_orders(_term_db(), term_resolve)

    def _term_ctx(book=None):
        """→ (u, owner, tm, sink, err) — книга перевіряється правами терміналу."""
        u = _me()
        if u is None:
            return None, None, None, None, _deny(u)
        bks = _term_books(u)
        if not bks or (book is not None and book not in bks):
            return u, None, None, None, (jsonify({'ok': False, 'error': 'no_perm',
                                                  'reason': 'Адміністратор не ввімкнув цей термінал'}), 403)
        owner = term_owner(u)
        tm, sink = term_resolve(owner)
        if tm is None:
            return u, owner, None, None, (jsonify({'ok': False, 'reason': 'Trade Manager недоступний'}), 400)
        if book == 'real' and not getattr(u, 'is_admin', False) and getattr(tm, 'bybit', None) is None:
            return u, owner, tm, sink, (jsonify({'ok': False, 'reason': 'ваші ключі біржі не задано — '
                                                                       'реальну угоду не відкрити'}), 400)
        return u, owner, tm, sink, None

    @app.route('/api/me/terminal/state', methods=['GET'])
    def api_me_terminal_state():
        u, owner, tm, sink, err = _term_ctx()
        if err:
            return err
        S = _norm_symbol(request.args.get('symbol'))
        bks = list(_term_books(u))
        out = {'ok': True, 'books': bks, 'owner': 'bot' if getattr(u, 'is_admin', False) else 'user',
               'symbol': S, 'positions': [], 'orders': [], 'account': {}}
        for bk in bks:
            try:
                out['account'][bk] = _TO.account_view(tm, bk)
            except Exception as e:
                out['account'][bk] = {'reason': str(e)[:120]}
            if S:
                v = _TO.pos_view(tm, S, bk)
                if v:
                    out['positions'].append(v)
        eng = _TO.get_term_orders()
        if eng is not None:
            out['orders'] = [o for o in eng.list(owner, S or None) if o.get('book') in bks]
            out['events'] = eng.events_for(owner, float(request.args.get('since') or 0))[-10:]
        try:
            out['price'] = tm._get_current_price(S, cache_only=True) if S else None
        except Exception:
            out['price'] = None
        return jsonify(out)

    @app.route('/api/me/terminal/order', methods=['POST'])
    def api_me_terminal_order():
        """Ринок (kind=market) — одразу; Ліміт / Стоп — відкладена заявка бота."""
        d = request.get_json(silent=True) or {}
        bk = d.get('book')
        u, owner, tm, sink, err = _term_ctx(bk)
        if err:
            return err
        S = _norm_symbol(d.get('symbol'))
        sd = str(d.get('side') or '').upper()
        kind = d.get('kind') or 'market'
        if not S or sd not in ('LONG', 'SHORT'):
            return jsonify({'ok': False, 'reason': 'невірні параметри'}), 400
        if kind == 'market':
            from detection import user_tm
            r = user_tm.terminal_open(tm, S, sd, bk, d.get('sl'), d.get('tp'), log_sink=sink,
                                      margin_usd=d.get('margin_usd'), leverage=d.get('leverage'),
                                      sl_exchange=bool(d.get('sl_exchange')))
            return jsonify(r), (200 if r.get('ok') else 400)
        eng = _TO.get_term_orders()
        if eng is None:
            return jsonify({'ok': False, 'reason': 'рушій заявок недоступний'}), 503
        r = eng.place(owner, dict(d, symbol=S, side=sd), tm=tm)
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/terminal/order/cancel', methods=['POST'])
    def api_me_terminal_order_cancel():
        u, owner, tm, sink, err = _term_ctx()
        if err:
            return err
        eng = _TO.get_term_orders()
        r = eng.cancel(owner, str((request.get_json(silent=True) or {}).get('id') or '')) if eng else \
            {'ok': False, 'reason': 'рушій заявок недоступний'}
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/terminal/order/modify', methods=['POST'])
    def api_me_terminal_order_modify():
        u, owner, tm, sink, err = _term_ctx()
        if err:
            return err
        d = request.get_json(silent=True) or {}
        eng = _TO.get_term_orders()
        if eng is None:
            return jsonify({'ok': False, 'reason': 'рушій заявок недоступний'}), 503
        r = eng.modify(owner, str(d.get('id') or ''), tm=tm,
                       **{k: d[k] for k in ('price', 'sl', 'tp') if k in d})
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/terminal/levels', methods=['POST'])
    def api_me_terminal_levels():
        """Перетягнули SL / TP позиції на графіку (0 — зняти, null — не чіпати)."""
        d = request.get_json(silent=True) or {}
        bk = d.get('book')
        u, owner, tm, sink, err = _term_ctx(bk)
        if err:
            return err
        from detection import user_tm
        try:
            a = {k: user_tm.level_arg(d.get(k)) for k in ('sl', 'tp', 'tp1')}
        except (TypeError, ValueError):
            return jsonify({'ok': False, 'reason': 'невірне значення рівня'}), 400
        r = _TO.set_levels(tm, _norm_symbol(d.get('symbol')), bk, log_sink=sink, **a)
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/terminal/exchange-sl', methods=['POST'])
    def api_me_terminal_exchange_sl():
        """🏦 23.12: SL реальної угоди тримає ще й біржа (вкл / вимк)."""
        d = request.get_json(silent=True) or {}
        u, owner, tm, sink, err = _term_ctx('real')
        if err:
            return err
        from detection.activity_log import owner_scope
        with owner_scope(sink):
            r = tm.set_exchange_sl(_norm_symbol(d.get('symbol')), bool(d.get('on')))
        return jsonify(r), (200 if r.get('ok') else 400)

    @app.route('/api/me/terminal/close', methods=['POST'])
    def api_me_terminal_close():
        """✕ Закрити позицію: повністю або частково (qty монет або pct)."""
        d = request.get_json(silent=True) or {}
        bk = d.get('book')
        u, owner, tm, sink, err = _term_ctx(bk)
        if err:
            return err
        r = _TO.close_position(tm, _norm_symbol(d.get('symbol')), bk, pct=d.get('pct'),
                               qty=d.get('qty'), log_sink=sink)
        return jsonify(r), (200 if r.get('ok') else 400)


def password_ok(u, pw) -> bool:
    """🔐 ЧИСТА над хешем: пароль акаунта збігається (порожній — ні)."""
    pw = str(pw or '')
    if u is None or not pw:
        return False
    try:
        from werkzeug.security import check_password_hash
        return bool(check_password_hash(getattr(u, 'password_hash', '') or '', pw))
    except Exception:
        return False


def term_owner(u) -> str:
    """Власник заявок: адміністратор — 'bot', користувач — 'u<id>'."""
    return 'bot' if getattr(u, 'is_admin', False) else 'u%d' % int(u.id)


def term_resolve(owner):
    """owner → (Trade Manager, log_sink). 'bot' — TM бота; 'u<id>' — ЛИШЕ
    особистий TM цього користувача (його ключі)."""
    if owner == 'bot':
        return _tm(), None
    if isinstance(owner, str) and owner.startswith('u') and owner[1:].isdigit():
        try:
            from detection import user_tm
            t = user_tm.ensure(int(owner[1:]))
            return t, getattr(t, '_log_sink', None)
        except Exception:
            return None, None
    return None, None


def _term_db():
    try:
        from storage.db_operations import get_db
        return get_db()
    except Exception:
        return None
