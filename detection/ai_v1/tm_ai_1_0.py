"""🧠 «Алгоритм 1.0» — ЗАМОРОЖЕНІ методи ШІ з detection/trade_manager.py (стан 02.01.2027).

НЕ РЕДАГУВАТИ. Це не звичайний модуль: ai_algo.patch_tm() читає цей файл, виконує
клас TMAI10 у просторі імен detection/trade_manager (ті самі константи й хелпери) і
ставить його методи на TradeManager, коли обрано «Алгоритм 1.0». Тобто вихід ШІ
(_ai_exit_reason / _ai_exit_tick), 🔒 фіксація, трейл ШІ, 🎯 кульмінація, стоп і нагляд
SL угод ШІ, відкриття ai_open — рівно такі, як були на момент збереження, навіть коли
основний trade_manager.py далі змінюється.
"""


class TMAI10:
    @staticmethod
    def trade_exhaustion(side, entry, price, target, climax=None):
        """💥 «Виснаження» УГОДИ (калібровка 10.11). ЧИСТА.

        Скільки шляху руху вже пройдено: від ВХОДУ до цілі «Ймовірного ходу»
        Пружини, запамʼятованої на вході. На вході = 0%, ціль досягнута = 100%,
        ціна проти угоди = 0%. `climax` (бік бару-сплеску на живому 1h-барі) —
        окрема ознака кульмінації: сплеск у бік угоди теж означає, що енергію
        руху витрачено. Немає цілі → None («невідомо» ≠ «0%»).
        → {pct, done_pct, target, target_pct, climax}"""
        sd = str(side or '').upper()
        try:
            en = float(entry)
            px = float(price)
            tg = float(target)
        except (TypeError, ValueError):
            return None
        if sd not in ('LONG', 'SHORT') or en <= 0 or px <= 0 or tg <= 0:
            return None
        sign = 1.0 if sd == 'LONG' else -1.0
        tpct = sign * (tg - en) / en * 100.0
        if tpct <= 0:
            return None
        done = sign * (px - en) / en * 100.0
        prog = done / tpct * 100.0
        pct = max(0.0, min(100.0, prog))
        # `prog` — ЗНАКОВИЙ прогрес до цілі (колонка 🚨, вимога 11.11): ціна
        # проти угоди → від'ємний відсоток; понад ціль → >100.
        return {'pct': round(pct, 1), 'prog': round(max(-999.0, min(999.0, prog)), 1),
                'done_pct': round(done, 2), 'target': tg,
                'target_pct': round(tpct, 2), 'climax': climax == sd}

    def trade_exh_for(self, pos: Dict, view: Optional[Dict] = None,
                      price=None) -> Optional[Dict]:
        """💥 «Виснаження» угоди для показу І для правила виходу — ОДНЕ джерело.
        Ціна — `price` (24.12: таблиці передають ТУ САМУ поточну ціну, що й PnL,
        інакше «Ціль» і PnL розходились у знаку), далі живий 1h-бар
        (`view.price`), інакше поточна з кешу (без мережі)."""
        if not isinstance(pos, dict):
            return None
        vw = view if isinstance(view, dict) else {}
        try:
            px = float(price) if price else None
        except (TypeError, ValueError):
            px = None
        px = px or vw.get('price')
        if not px:
            try:
                px = self._get_current_price(pos.get('symbol'), cache_only=True)
            except Exception:
                px = None
        return self.trade_exhaustion(pos.get('side'), pos.get('entry_price'), px,
                                     pos.get('spring_open_tgt'), vw.get('climax'))

    @staticmethod
    def exh_exit_step(side, entry, st, view, price, lo=None, hi=None,
                      min_pct=75.0, atr_k=0.5, min_profit_pct=0.3):
        """🎯 Вихід на КУЛЬМІНАЦІЇ руху (за «💥 Виснаженням», 10.11). ЧИСТА.

        Ідея: найвигідніший момент виходу — коли рух угоди вичерпано:
        «Виснаження» угоди (пройдено ≥ `min_pct` шляху від входу до цілі
        Пружини) АБО бар-сплеск У БІК угоди (`climax`: діапазон і обʼєм ≥
        порогів вистрілу, закриття за 24-год коробкою), поки угода в плюсі. Такий бар зазвичай і є вершиною руху:
        енергію витрачено. Вершину заздалегідь не знати, тому після сплеску
        ведемо стоп від найкращої ціни на `atr_k`·ATR(1h) і виходимо на першому
        відкаті; стоп не гірший за вхід + `min_profit_pct` (комісії).

        `st` None → лише перевірка озброєння. Повертає (стан|None, причина|None):
        причина 'trail' = відкат від вершини, 'floor' = повернулись до входу."""
        sd = str(side or '').upper()
        try:
            px = float(price)
            en = float(entry)
        except (TypeError, ValueError):
            return st, None
        if sd not in ('LONG', 'SHORT') or px <= 0 or en <= 0:
            return st, None
        lo = px if lo is None else float(lo)
        hi = px if hi is None else float(hi)
        mp = max(0.0, float(min_profit_pct or 0)) / 100.0
        floor = en * (1 + mp) if sd == 'LONG' else en * (1 - mp)
        if not isinstance(st, dict):
            vw = view if isinstance(view, dict) else {}
            try:
                pct = float(vw.get('pct') or 0)
                atr = float(vw.get('atr') or 0)
            except (TypeError, ValueError):
                return None, None
            in_profit = px >= floor if sd == 'LONG' else px <= floor
            if not ((pct >= float(min_pct) or vw.get('climax') == sd) and atr > 0 and in_profit):
                return None, None
            ext = vw.get('bar_hi') if sd == 'LONG' else vw.get('bar_lo')
            try:
                ext = float(ext)
            except (TypeError, ValueError):
                ext = px
            best = max(px, ext) if sd == 'LONG' else min(px, ext)
            k = max(0.0, float(atr_k or 0)) * atr
            stop = max(best - k, floor) if sd == 'LONG' else min(best + k, floor)
            return {'armed_px': px, 'best_px': best, 'atr': atr, 'stop_px': stop,
                    'floor_px': floor, 'pct': round(pct, 1), 't': vw.get('t'),
                    'armed_at': time.time()}, None
        try:
            best = float(st.get('best_px'))
            k = max(0.0, float(atr_k or 0)) * float(st.get('atr') or 0)
        except (TypeError, ValueError):
            return st, None
        out = dict(st)
        why = None
        if sd == 'LONG':
            stop = max(best - k, floor)
            if lo < stop:
                why = 'trail' if stop > floor else 'floor'
            best = max(best, hi)
            out['stop_px'] = max(best - k, floor)
        else:
            stop = min(best + k, floor)
            if hi > stop:
                why = 'trail' if stop < floor else 'floor'
            best = min(best, lo)
            out['stop_px'] = min(best + k, floor)
        out['best_px'] = best
        out['floor_px'] = floor
        if why:
            out['hit_px'] = px
        return out, why

    @staticmethod
    def _ai_exh_on() -> bool:
        """🎯 Чи веде угоди ШІ «Вихід на кульмінації» (налаштування ШІ
        `exh_exit`, деф. УВІМК). Немає рушія ШІ → дефолт."""
        try:
            from detection import ai_signals
            return bool(ai_signals.ai_settings_now().get('exh_exit', True))
        except Exception:
            return True

    def _exh_exit_tick(self, symbol: str, pos: Dict, current_price: float,
                       is_shadow: bool, lo=None, hi=None, force: bool = False) -> bool:
        """🎯 Кожен тік монітора: озброєння на кульмінації + трейл від вершини.
        Живий 1h-бар — з кешу `_spring_fire_view` (його вже тягне монітор).
        `force` — угода ШІ (24.11): правило вмикає налаштування ШІ, а не
        глобальний `use_exh_exit`; пороги ті самі (`exh_exit_*`).
        True → позицію ЗАКРИТО."""
        s = self._settings
        if not force and not s.get('use_exh_exit'):
            return False
        _who = '🤖 ШІ · ' if force else ''
        side = str(pos.get('side') or '').upper()
        st = pos.get('exh_trail')
        kw = dict(min_pct=s.get('exh_exit_min', 75), atr_k=s.get('exh_exit_atr', 0.5),
                  min_profit_pct=s.get('exh_exit_min_profit', 0.3))
        if not isinstance(st, dict):
            vw = dict(self._spring_fire_view(symbol, fetch=False) or {})
            ex = self.trade_exh_for(pos, vw) or {}
            vw['pct'] = ex.get('pct') or 0.0     # «Виснаження» УГОДИ, а не готовність вистрілу
            new, _ = self.exh_exit_step(side, pos.get('entry_price'), None, vw,
                                        current_price, lo, hi, **kw)
            if not new:
                return False
            pos['exh_trail'] = new
            self._persist_book(is_shadow)
            msg = (f"{_who}🎯 Озброєно вихід на відкаті від вершини: «Виснаження» угоди {new['pct']:g}%"
                   f"{' · сплеск у бік угоди' if vw.get('climax') == side else ''}, "
                   f"ціна {float(current_price):g} — ведемо стоп від вершини "
                   f"{float(new['best_px']):g} на {float(kw['atr_k'] or 0):g}·ATR "
                   f"(стоп {float(new['stop_px']):g})")
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'sltp', msg, side=pos.get('side'), source='TM')
            except Exception:
                pass
            return False
        prev_best = st.get('best_px')
        new, why = self.exh_exit_step(side, pos.get('entry_price'), st, None,
                                      current_price, lo, hi, **kw)
        st.clear()
        st.update(new)
        now = time.time()
        if new.get('best_px') != prev_best and now - float(st.get('_saved', 0) or 0) > 30:
            st['_saved'] = now
            self._persist_book(is_shadow)
        if not why:
            return False
        txt = ('відкат від вершини після кульмінації' if why == 'trail'
               else 'ціна повернулась до входу після кульмінації')
        msg = (f"{_who}🎯 Виснаження: {txt} (вершина {float(st['best_px']):g}, "
               f"стоп {float(st['stop_px']):g}, зараз {float(current_price):g})")
        return self._signal_exit_close(symbol, pos, current_price, is_shadow,
                                       ('exh_exit', msg))

    def lock_health(self) -> Dict:
        """🔒 Стан фіксації прибутку для панелі ШІ: скільки разів перевірялась,
        коли востаннє, скільки разів озброїлась / закрила, і угоди ШІ, що зараз
        під нею (лише памʼять)."""
        h = dict(self._lock_health_rec())
        h['version'] = self.LOCK_VERSION
        rows = []
        with self._lock:
            books = ((False, dict(self._positions)), (True, dict(self._shadow_positions)))
        for is_sh, store in books:
            for sym, pos in store.items():
                if not isinstance(pos, dict) or not self._ai_owned(pos):
                    continue
                lk = pos.get('ai_lock') if isinstance(pos.get('ai_lock'), dict) else {}
                rows.append({'symbol': sym, 'book': 'paper' if is_sh else 'real',
                             'armed': bool(lk.get('armed')), 'peak_pct': lk.get('peak_pct'),
                             'stop_pct': lk.get('stop_pct'), 't': lk.get('t')})
        h['open'] = rows
        h['open_n'] = len(rows)
        h['armed_now'] = sum(1 for r in rows if r['armed'])
        return h

    @staticmethod
    def lock_seed_peak(prev, peak_pct):
        """ЧИСТА: стан фіксації з піком не меншим за записаний на позиції."""
        st = dict(prev or {})
        try:
            pk = float(peak_pct)
        except (TypeError, ValueError):
            return st
        if pk > float(st.get('peak_pct') or 0):
            st['peak_pct'] = round(pk, 4)
        return st

    def _ai_lock_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool,
                      lo=None, hi=None) -> bool:
        """🔒 Фіксація прибутку угоди ШІ (15.12, налаштування ШІ `profit_lock`).
        Пік угоди ≥ `lock_arm_pct` % → стоп = пік × `lock_keep`, не гірший за
        беззбиток + комісії; відкат до стопу → закриття (`ai_lock_exit`). Веде БОТ,
        на біржу нічого не ставиться. Без мережі. True → закрито."""
        try:
            from detection import ai_signals
            ai_s = ai_signals.ai_settings_now()
        except Exception:
            return False
        h = self._lock_health_rec()
        if not ai_s.get('profit_lock', True):
            h['off'] = True
            return False
        h['off'] = False
        side = str(pos.get('side') or '').upper()
        prev = pos.get('ai_lock') if isinstance(pos.get('ai_lock'), dict) else None
        # 20.12: пік угоди не губиться — якщо монітор пропустив тік (рестарт,
        # пауза), береться пік, що вже записаний на позиції.
        prev = self.lock_seed_peak(prev, pos.get('peak_pnl_pct'))
        try:
            st, hit = ai_signals.profit_lock_step(
                side, pos.get('entry_price'), prev, current_price, lo, hi,
                ai_s.get('lock_arm_pct', 1.0), ai_s.get('lock_keep', 0.5),
                be_at=((pos.get('ai_plan') or {}).get('be_at')
                       if isinstance(pos.get('ai_plan'), dict) else None))
        except Exception as e:
            h['err'] = f'{type(e).__name__}: {e}'[:160]
            return False
        h['ticks'] = int(h.get('ticks') or 0) + 1
        h['last_t'] = time.time()
        st['arm_pct'] = float(ai_s.get('lock_arm_pct', 1.0))
        st['keep'] = float(ai_s.get('lock_keep', 0.5))
        st['t'] = time.time()
        newly = bool(st.pop('armed_new', None))
        changed = (prev or {}).get('stop_pct') != st.get('stop_pct') or newly
        pos['ai_lock'] = st
        if newly:
            h['armed'] = int(h.get('armed') or 0) + 1
            h['last_armed'] = {'symbol': symbol, 't': time.time(),
                               'peak_pct': st.get('peak_pct'), 'stop_pct': st.get('stop_pct')}
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'sltp', f"{'🌀 Пробій' if pos.get('sbk') else '🤖 ШІ'} · 🔒 Фіксацію прибутку озброєно: пік угоди "
                             f"{float(st.get('peak_pct') or 0):+.2f}% ≥ {float(ai_s.get('lock_arm_pct', 1.0)):g}% → "
                             f"стоп {float(st.get('stop_pct') or 0):+.2f}% (частка піку "
                             f"{float(ai_s.get('lock_keep', 0.5)):g}, не гірше беззбитку з комісіями)",
                             side=pos.get('side'), source='AI')
            except Exception:
                pass
        if changed and time.time() - float(st.get('_saved', 0) or 0) > 30:
            st['_saved'] = time.time()
            self._persist_book(is_shadow)
        if not hit:
            return False
        px = current_price
        if is_shadow and hit.get('stop_px'):
            px = paper_fill(side, 'sl', hit['stop_px'], current_price)
        h['closed'] = int(h.get('closed') or 0) + 1
        msg = (f"{'🌀 Пробій' if pos.get('sbk') else '🤖 ШІ'} · 🔒 Фіксація прибутку: пік {hit['peak_pct']:+.2f}% → відкат до стопу "
               f"{hit['stop_pct']:+.2f}% (ціна {hit['stop_px']:g})")
        self._persist_book(is_shadow)
        return self._signal_exit_close(symbol, pos, px, is_shadow, ('ai_lock_exit', msg))

    def _ai_trail_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool,
                       lo=None, hi=None, force: bool = False) -> bool:
        """📈 Трейл прибутку угоди ШІ (07.12). Кожен тік: тінь УСІХ варіантів
        (`ai_trail.track`, пише `pos['ai_trail']`), а варіант, обраний мозком
        (`AiEngine.trail_pick`: найкращий у тіні для сценарію / загалом, або
        з налаштувань у режимі «on»), закриває угоду, коли ціна відкотилась від
        піку на його відстань. Стоп ніколи не гірший за беззбиток із комісіями,
        тож у мінусі цей трейл угоду НЕ закриває. Без мережі. True → закрито."""
        try:
            from detection import ai_signals
            at = ai_signals._sib('ai_trail')
            ai_s = ai_signals.ai_settings_now()
            eng = ai_signals.get_ai_engine()
        except Exception:
            return False
        if at is None:
            return False
        side = str(pos.get('side') or '').upper()
        now = time.time()
        prev = pos.get('ai_trail') if isinstance(pos.get('ai_trail'), dict) else None
        try:
            st = at.track(prev, side, pos.get('entry_price'), at.risk_of(pos), current_price,
                          lo, hi, now, pos.get('opened_at'))
        except Exception:
            return False
        mode = ai_s.get('profit_trail') if ai_s.get('profit_trail') in at.MODES else 'learn'
        if force:
            mode = 'on'           # 🔱 QM після TP-1: трейл вмикається завжди (13.12)
        if 'applied' not in st:
            key, why = None, ''
            try:
                if eng is not None and hasattr(eng, 'trail_pick'):
                    key, why = eng.trail_pick(pos.get('ai_scenario') or ('QM' if force else ''), side, mode,
                                              ai_s.get('trail_variant'))
                else:
                    key, why = at.pick(None, '', side, mode, ai_s.get('trail_variant'))
            except Exception:
                key, why = None, ''
            st['applied'], st['applied_why'] = key or '', why
        key = st.get('applied') or ''
        changed = (prev is None or (prev or {}).get('peak_r') != st.get('peak_r')
                   or 'applied' not in (prev or {}))
        v_now = (st.get('v') or {}).get(key) or {}
        v_prev = ((prev or {}).get('v') or {}).get(key) or {}
        pos['ai_trail'] = st
        if key and mode != 'off' and v_now.get('on_t') and not v_prev.get('on_t'):
            changed = True
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'sltp', f"🤖 ШІ · 📈 Озброєно трейл прибутку {key}R: пік угоди "
                             f"{float(st.get('peak_r') or 0):+.2f}R, стоп {float(v_now.get('stop_r') or 0):+.2f}R "
                             f"(не гірший за беззбиток) · {st.get('applied_why') or ''}",
                             side=pos.get('side'), source='AI')
            except Exception:
                pass
        if changed and now - float(st.get('_saved', 0) or 0) > 30:
            st['_saved'] = now
            self._persist_book(is_shadow)
        if not key or mode == 'off':
            return False
        hit = at.live_hit(st, key)
        if not hit:
            return False
        rk = float(st.get('risk') or at.risk_of(pos))
        try:
            en = float(pos.get('entry_price') or 0)
            sgn = 1 if side == 'LONG' else -1
            stop_px = en * (1 + sgn * float(hit['stop_r']) * rk / 100.0)
        except (TypeError, ValueError):
            stop_px = None
        px = current_price
        if is_shadow and stop_px:
            px = paper_fill(side, 'sl', stop_px, current_price)
        msg = (f"🤖 ШІ · 📈 Трейл прибутку {key}R: пік {float(hit.get('peak_r') or 0):+.2f}R → "
               f"відкат до стопу {float(hit['stop_r']):+.2f}R"
               + (f" (ціна {stop_px:g})" if stop_px else '') + f" · {st.get('applied_why') or ''}")
        self._persist_book(is_shadow)
        return self._signal_exit_close(symbol, pos, px, is_shadow, ('ai_trail_exit', msg))

    def _ai_exit_reason(self, symbol: str, pos: Dict, current_price,
                        is_shadow: bool = False) -> Optional[tuple]:
        """🤖 Вихід з угоди ШІ — ЄДИНИЙ МОЗОК (17.11): вердикт ⚠ аномалій
        (`ai_signals.exit_score`: живий 1h-бар із КЕШУ `_spring_fire_view`,
        аномалії від входу з БД, прогрес до цілі Пружини, віддача від піку) +
        супровід за ПЛАНОМ угоди мозку графіка (`professional_exit`: стоп плану,
        підтверджений розворот 15m/1h, віддача ≥ ½ піку, ціль, часовий стоп).
        Зводить їх `ai_brain.exit_merge`. Бари — ЛИШЕ кеш рушія ШІ (монітор у
        мережу не ходить). Знімок рішення — `pos['ai_exit']` (🚨 + 🔬)."""
        s = self._settings
        tk = getattr(self, '_ai_exit_at', None)
        if tk is None:
            tk = self._ai_exit_at = {}
        k = self._exit_key(symbol, is_shadow)
        now = time.time()
        if now - float(tk.get(k) or 0) < self.AI_EXIT_TTL:
            return None
        tk[k] = now
        from detection import ai_signals
        _ais = getattr(ai_signals, 'ai_settings_now', None)
        ai_s = _ais() if callable(_ais) else {'exit_enabled': s.get('use_ai_exit'),
                                              'exit_mode': s.get('ai_exit_mode')}
        if not ai_s.get('exit_enabled'):
            return None
        vw = self._spring_fire_view(symbol, fetch=False) or {}
        # ⚠ аномалії ВІД ВХОДУ (не давніші за EXIT_LOOK_MAX, не коротше 2 год):
        # вихід судить усю поведінку обсягу за час угоди, а не лише останні 2 год.
        try:
            opened = float(pos.get('opened_at') or 0) or None
        except (TypeError, ValueError):
            opened = None
        t0 = now - ai_signals.ANOM_LOOK_SEC
        if opened:
            t0 = max(now - ai_signals.EXIT_LOOK_MAX, min(t0, opened))
        anoms = self._trade_anomalies(symbol, t0, now)
        exh = self.trade_exh_for(pos, vw) or {}
        pnl = None
        try:
            en = float(pos.get('entry_price') or 0)
            px = float(current_price or 0)
            if en > 0 and px > 0:
                pnl = (px / en - 1) * 100 * (1 if str(pos.get('side')).upper() == 'LONG' else -1)
        except (TypeError, ValueError):
            pnl = None
        peak = ((pos.get('research') or {}).get('pk') or {}).get('pnl')
        if peak is None:
            peak = pos.get('peak_pnl_pct')
        mult = {}
        try:
            eng = ai_signals.get_ai_engine()
            mult = eng.calibration() if eng else {}
        except Exception:
            mult = {}
        lv, ch = ai_signals.scanner_context(getattr(self, 'scanner', None), symbol)
        try:
            r = ai_signals.exit_score(pos.get('side'), vw, anoms, now, exh, pnl, peak, mult,
                                      lv, ch, opened_at=opened, look=now - t0)
        except TypeError:                     # старіший ai_signals без opened_at/look
            r = ai_signals.exit_score(pos.get('side'), vw, anoms, now, exh, pnl, peak, mult, lv, ch)
        mode = ai_s.get('exit_mode') if ai_s.get('exit_mode') in ('confirmed', 'all') else 'confirmed'
        # 🌀 ЗАРЯД У БІК УГОДИ (вимога 22.11): «якщо монета все ще має хороший
        # заряд, то приймати рішення про вихід ще зарано, хіба що на це впливають
        # інші фактори» — потенціал Пружини в бік угоди зараз (той самий запис,
        # що колонка «Заряд»).
        charge = None
        try:
            _hp = float(ai_s.get('hold_pot') or 0)
            rec = self._spring_rec(symbol) if _hp > 0 else None
            if rec:
                _side = str(pos.get('side') or '').upper()
                charge = {'pot': rec.get('pot_long' if _side == 'LONG' else 'pot_short'),
                          'min': _hp, 'state': rec.get('state'), 'charge': rec.get('charge')}
        except Exception:
            charge = None
        # 🪤 Хибний старт (23.11): угода з E2, закрита після входу 1h-свічка
        # повернулась у коробку за межу пробою → вихід (захисний).
        fs = None
        _dsc = pos.get('ai_discharge') or {}
        if ai_s.get('false_start_exit', True) and _dsc.get('edge') and opened:
            try:
                eng0 = ai_signals.get_ai_engine()
                if eng0 is not None and hasattr(eng0, 'false_start_check'):
                    fs = eng0.false_start_check(symbol, pos.get('side'), _dsc['edge'], opened)
            except Exception:
                fs = None
        # 🧱 X6 «Structural Failure» (07.12): значущий свінг 15m пробито закриттям
        # і не повернуто — вихід навіть без аномалій обсягу (захисний).
        sf = None
        if opened:
            try:
                eng2 = ai_signals.get_ai_engine()
                if eng2 is not None and hasattr(eng2, 'structure_check'):
                    sf = eng2.structure_check(symbol, pos.get('side'), opened)
            except Exception:
                sf = None
        # 📦 Протилежний VOB 5m (07.12): самий останній блок графіка 5m проти угоди,
        # не зламаний і зʼявився ПІСЛЯ входу (кеш рушія, без мережі).
        ov = None
        if opened:
            try:
                eng3 = ai_signals.get_ai_engine()
                if eng3 is not None and hasattr(eng3, 'opp_vob_check'):
                    ov = eng3.opp_vob_check(symbol, pos.get('side'), opened)
            except Exception:
                ov = None
        # 🧠 супровід за планом мозку графіка (кеш барів; немає → HOLD)
        pro_d = self._ai_plan_follow(symbol, pos, current_price, ai_signals)
        _sibm = getattr(ai_signals, '_sib', None)
        if callable(_sibm):
            ai_brain = _sibm('ai_brain')
        else:                                 # старіший ai_signals без _sib
            from detection import ai_brain
        try:
            m = ai_brain.exit_merge(pos.get('side'), r, pro_d, mode, pos.get('ai_plan'),
                                    current_price, charge=charge, false_start=fs, structure=sf,
                                    opp_vob=ov)
        except TypeError:                     # старіший ai_brain без charge= / structure= / opp_vob=
            m = ai_brain.exit_merge(pos.get('side'), r, pro_d, mode, pos.get('ai_plan'), current_price)
        pos['ai_exit'] = {'score': r['score'], 'parts': r['parts'], 'ready': m['close'],
                          'hold': r.get('hold'), 'notes': ((r.get('flow_notes') or []) + m['notes'])[:8],
                          'verdict': m['verdict'], 'verdict_ua': m['verdict_ua'],
                          'groups': m['groups'], 'checklist': m['checklist'],
                          'scenario': r.get('scenario'), 'scenarios': r.get('scenarios'),
                          'anoms': len(anoms), 'ts': int(now), 'mode': mode,
                          'plan': m['plan'], 'r': m['r'], 'peak_r': m['peak_r'],
                          'data_ok': m['data_ok'], 'charge': m.get('charge'),
                          'plan_src': 'ai' if pos.get('ai_plan') else ('chart' if m['plan'] else None),
                          'opp_vob': ov}
        if ov:
            try:
                TradeManager._ai_note_opp_vob(self, symbol, pos, ov, m, current_price,
                                              ai_signals.get_ai_engine())
            except Exception:
                pass
        # 🎓 Самонавчання (24.11): причина виходу, яка в тіні частіше виявлялась
        # «зарано», сама угоду не закриває. Захисні — завжди.
        if m['close']:
            try:
                eng1 = ai_signals.get_ai_engine()
                if eng1 is not None and hasattr(eng1, 'exit_trust'):
                    try:                      # 🧠 пам'ять дивиться ще й R угоди
                        ok1, why1 = eng1.exit_trust(m['verdict'], m.get('r'))
                    except TypeError:
                        ok1, why1 = eng1.exit_trust(m['verdict'])
                else:
                    ok1, why1 = True, ''
            except Exception:
                ok1, why1 = True, ''
            if not ok1:
                m = dict(m, close=False)
                pos['ai_exit']['ready'] = False
                pos['ai_exit']['learn_hold'] = why1
                pos['ai_exit']['notes'] = ([why1] + list(pos['ai_exit'].get('notes') or []))[:8]
        # 🛑 07.12: угода в МІНУСІ закривається лише жорсткими причинами
        # (ai_brain.LOSS_HARD: стоп плану, хибний старт, віддача прибутку — 28.12);
        # мʼякі вердикти чекають — тінь веде, що дало б закриття саме тут.
        if m['close']:
            try:
                _lg = getattr(ai_brain, 'loss_gate', None)
                _slo = bool(ai_s.get('loss_sl_only', False))
                try:
                    ok2, why2 = (_lg(m['verdict'], pnl, bool(ai_s.get('loss_hard_only', True)), _slo)
                                 if callable(_lg) else (True, ''))
                except TypeError:             # старіший ai_brain без sl_only=
                    ok2, why2 = _lg(m['verdict'], pnl, bool(ai_s.get('loss_hard_only', True)))
            except Exception:
                ok2, why2 = True, ''
                _slo = False
            if not ok2 and not _slo:          # 🧠 супер мозок: такий вихід у мінусі був вчасно?
                try:
                    _e4 = ai_signals.get_ai_engine()
                    ok3, why3 = (_e4.loss_close_ok(m['verdict'])
                                 if _e4 is not None and hasattr(_e4, 'loss_close_ok') else (False, ''))
                except Exception:
                    ok3, why3 = False, ''
                if ok3:
                    ok2 = True
                    pos['ai_exit']['notes'] = ([why3] + list(pos['ai_exit'].get('notes') or []))[:8]
            if not ok2:
                m = dict(m, close=False)
                pos['ai_exit']['ready'] = False
                pos['ai_exit']['loss_hold'] = why2
                pos['ai_exit']['notes'] = ([why2] + list(pos['ai_exit'].get('notes') or []))[:8]
                try:
                    TradeManager._ai_note_loss_held(self, symbol, pos, m, pnl, current_price, why2)
                except Exception:
                    pass
        if m['close']:                        # 🔒 28.12: «close» у плюсі — лише після озброєння фіксації
            try:
                _eg = getattr(ai_brain, 'early_close_gate', None)
                ok4, why4 = (_eg(m['verdict'], pnl, pos.get('peak_pnl_pct'),
                                 ai_s.get('lock_arm_pct', 1.0), bool(ai_s.get('profit_lock', True)))
                             if callable(_eg) else (True, ''))
            except Exception:
                ok4, why4 = True, ''
            if not ok4:
                m = dict(m, close=False)
                pos['ai_exit']['ready'] = False
                pos['ai_exit']['early_hold'] = why4
                pos['ai_exit']['notes'] = ([why4] + list(pos['ai_exit'].get('notes') or []))[:8]
        if not m['close']:
            try:                              # ⏰ перше відкладене свідчення (для «запізно»)
                TradeManager._ai_note_held(self, pos, m, pos['ai_exit'])
            except Exception:
                pass
            return None
        _sct = r.get('scenario_text') if m['verdict'] == 'scenario' else ''
        pl = m['plan'] or {}
        return ('ai_exit', f"🤖 Вихід ШІ: {m['verdict_ua']}"
                           + (f" · 🧩 {_sct}" if _sct else '')
                           + f" · {ai_brain.exit_groups_text(m)}"
                           + (f" · R {m['r']} (пік {m['peak_r']}R)" if m['r'] is not None else '')
                           + (f" · план: стоп {pl.get('stop')} · ціль {pl.get('target')}" if pl else '')
                           + (f" · {'; '.join(m['notes'][:3])}" if m['notes'] else '')
                           + (f" · потік: {', '.join(r['flow_notes'][:3])}" if r.get('flow_notes') else ''))

    def _ai_note_opp_vob(self, symbol: str, pos: Dict, ov: Dict, m: Dict, price, eng) -> None:
        """📦 Момент «у відкритій угоді ШІ зʼявився протилежний VOB 5m» (07.12):
        ОДИН раз на блок — на позицію (`ai_opp_vob`, іде в закритий запис), у тінь
        рушія (чи мав блок рацію за 4 год і що дав би вихід саме тут) і в 🧾 Лог."""
        key = int(ov.get('seen_t') or ov.get('t') or 0)
        seen = pos.setdefault('ai_opp_vob', [])
        if not key or any(int(x.get('seen_t') or 0) == key for x in seen):
            return
        def _num(v):
            try:
                x = float(v)
                return x if x == x and x > 0 else None
            except (TypeError, ValueError):
                return None
        entry, sd = _num(pos.get('entry_price')), str(pos.get('side') or '').upper()
        pnl = None
        if entry and price:
            pnl = round((float(price) - entry) / entry * 100.0 * (1 if sd == 'LONG' else -1), 3)
        rec = {'seen_t': key, 't': ov.get('t'), 'side': ov.get('side'), 'top': ov.get('top'),
               'bottom': ov.get('bottom'), 'vol_pct': ov.get('vol_pct'), 'px': _num(price),
               'r': m.get('r'), 'pnl': pnl, 'at': int(time.time()),
               'closed': m.get('verdict') == 'opp_vob' and bool(m.get('close'))}
        seen.append(rec)
        del seen[:-12]
        if eng is not None and hasattr(eng, 'ovob_note'):
            try:
                eng.ovob_note(symbol, sd, ov, price, (pos.get('ai_plan') or {}).get('risk_pct'),
                              m.get('r'), pnl, pos.get('opened_at'))
            except Exception:
                pass
        try:
            from detection.activity_log import log_activity
            log_activity(symbol, 'ai_exit_note',
                         f"🤖 ШІ · 📦 зʼявився протилежний VOB 5m ({ov.get('side')}) "
                         f"{ov.get('bottom')}–{ov.get('top')}"
                         + (f" · обсяг {ov.get('vol_pct')}%" if ov.get('vol_pct') else '')
                         + (f" · угода {pnl:+.2f}%" if pnl is not None else '')
                         + (f" ({m.get('r')}R)" if m.get('r') is not None else '')
                         + (' → ВИХІД' if rec['closed'] else ' → лише інформація для статистики (вихід не рахує), тримаємо'),
                         side=sd, source='AI', extra={'opp_vob': rec})
        except Exception:
            pass

    @staticmethod
    def ai_held_reason(m: Dict, snap: Optional[Dict] = None) -> Optional[Dict]:
        """⏰ Чи було свідчення за вихід, яке НЕ закрило угоду, і чому (07.12).
        → {verdict, why} | None. ЧИСТА. Свідчення = вердикт, що відкладено
        (🌀 заряд, ⚡ продовження, 🎓 навчання), або ціна / прибуток уже за вихід."""
        m, snap = m or {}, snap or {}
        v = m.get('verdict')
        g = m.get('groups') or {}
        if snap.get('learn_hold'):
            return {'verdict': v, 'why': '🎓 ' + str(snap['learn_hold'])[:140]}
        if v == 'charged':
            ch = m.get('charge') or {}
            return {'verdict': v, 'why': f"🌀 заряд Пружини в бік угоди {ch.get('pot')} ≥ {ch.get('min')}"}
        if v == 'hold':
            return {'verdict': v, 'why': '⚡ свіже продовження за угодою тримало'}
        if v == 'watch':
            return {'verdict': v, 'why': '👁 аномалії проти без підтвердження ціною / прибутком'}
        if v == 'wait' and (g.get('price') or g.get('profit')):
            return {'verdict': v, 'why': '⏳ ціна / прибуток за вихід, але без аномалій обсягу'}
        return None

    def _ai_note_loss_held(self, symbol: str, pos: Dict, m: Dict, pnl, price, why: str) -> None:
        """🛑 Мʼякий вихід, відкладений, бо угода в мінусі (07.12): ПЕРШИЙ момент
        (ціна, PnL, вердикт) і лічильник → `pos['ai_loss_held']` (іде в закритий
        запис і тінь «утримання в мінусі»). У 🧾 Лог — один рядок на вердикт."""
        cur = pos.get('ai_loss_held')
        v = m.get('verdict')
        if cur:
            cur['n'] = int(cur.get('n') or 1) + 1
            cur['last_t'] = int(time.time())
            if v in (cur.get('verdicts') or []):
                return
            cur.setdefault('verdicts', []).append(v)
        else:
            try:
                p = round(float(pnl), 3)
            except (TypeError, ValueError):
                p = None
            pos['ai_loss_held'] = {'t': int(time.time()), 'pnl': p, 'r': m.get('r'),
                                   'px': price, 'verdict': v, 'verdicts': [v], 'n': 1}
        try:
            from detection.activity_log import log_activity
            log_activity(symbol, 'ai_exit_note', f"🤖 ШІ · {why}", side=pos.get('side'),
                         source='AI', extra={'verdict': v, 'pnl': pnl})
        except Exception:
            pass

    def _ai_note_held(self, pos: Dict, m: Dict, snap: Optional[Dict]) -> None:
        """Запамʼятати ПЕРШЕ відкладене свідчення за вихід (і лічильник) — щоб
        після закриття самонавчання знало, ЧОМУ вихід запізнився."""
        h = TradeManager.ai_held_reason(m, snap)
        try:                                  # важить лише свідчення, поки угода в ПЛЮСІ
            in_profit = m.get('r') is not None and float(m.get('r')) > 0
        except (TypeError, ValueError):
            in_profit = False
        if not h or not in_profit:
            return
        cur = pos.get('ai_exit_held')
        if cur:
            cur['n'] = int(cur.get('n') or 1) + 1
            cur['last_t'] = int(time.time())
            return
        pos['ai_exit_held'] = {'t': int(time.time()), 'r': m.get('r'), 'verdict': h['verdict'],
                               'verdict_ua': m.get('verdict_ua'), 'why': h['why'], 'n': 1}

    def _ai_plan_follow(self, symbol: str, pos: Dict, current_price,
                        ai_signals=None) -> Optional[Dict]:
        """🧠 Супровід угоди за ПЛАНОМ мозку графіка (частина «🤖 Вихід з угоди
        ШІ», 17.11): закриті 15m/1h/4h бари з КЕШУ рушія ШІ — стоп від ATR /
        структури на вході, підтверджений розворот 15m/1h, віддача прибутку,
        часовий стоп. Немає даних / рушія → None (вихід не вигадуємо: працюють
        аномалії і стоп плану угоди). Знімок — `pos['ai_pro']` (стисло)."""
        if ai_signals is None:
            from detection import ai_signals
        eng = ai_signals.get_ai_engine()
        if eng is None or not hasattr(eng, 'professional_exit'):
            return None
        side = str(pos.get('side') or '').upper()
        try:
            opened = float(pos.get('opened_at') or 0)
            entry = float(pos.get('entry_price') or 0)
        except (TypeError, ValueError):
            return None
        if side not in ('LONG', 'SHORT') or entry <= 0 or opened <= 0:
            return None
        peak = ((pos.get('research') or {}).get('pk') or {}).get('pnl')
        if peak is None:
            peak = pos.get('peak_pnl_pct')
        peak_price = None
        try:
            if peak is not None:
                peak_price = entry * (1.0 + float(peak) / 100.0 * (1.0 if side == 'LONG' else -1.0))
        except (TypeError, ValueError):
            peak_price = None
        d = eng.professional_exit(symbol, side, entry, opened,
                                  current_price=current_price, peak_price=peak_price)
        slim = getattr(eng, '_pro_exit_slim', None)
        pos['ai_pro'] = dict(slim(d) if callable(slim) else
                             {k: d.get(k) for k in ('action', 'close', 'reason', 'explanation')})
        return d

    @staticmethod
    def _ai_owned(pos) -> bool:
        """🤖 Угода ШІ (22.11): відкрита сигналом ШІ → її супроводжує ЛИШЕ ШІ
        (решта автоматики бота її не чіпає). 📌 Manual — сильніший (людина)."""
        try:
            if not pos or pos.get('manual_mode'):
                return False
            if pos.get('ai_owned') or pos.get('ai_escort'):
                return True          # 🤖 21.12: «бот контролює» = супровід ШІ
            ob = str(pos.get('opened_by') or '').strip().lower()
            return ob.split('→')[0].strip() == 'ai'
        except Exception:
            return False

    def ai_open_positions(self) -> List:
        """[(символ, is_shadow)] відкритих угод ШІ (обидві книги)."""
        with self._lock:
            out = [(S, False) for S, p in self._positions.items() if self._ai_owned(p)]
            out += [(S, True) for S, p in self._shadow_positions.items() if self._ai_owned(p)]
        return out

    @staticmethod
    def ai_stop_level(side: str, price: float, plan: Optional[Dict],
                      fallback_pct: float = 2.0):
        """Стоп угоди ШІ: стоп ПЛАНУ, якщо він з правильного боку від ціни;
        інакше % від ціни. → (рівень, підпис). ЧИСТА."""
        sd = str(side).upper()
        try:
            px = float(price)
        except (TypeError, ValueError):
            return None, ''
        try:
            st = float((plan or {}).get('stop'))
        except (TypeError, ValueError):
            st = None
        if st and ((sd == 'LONG' and st < px) or (sd == 'SHORT' and st > px)):
            lbl = str((plan or {}).get('stop_label') or '').strip()
            return st, 'ШІ · ' + (lbl or 'стоп плану')
        f = max(0.2, float(fallback_pct or 2.0)) / 100.0
        return (px * (1 - f) if sd == 'LONG' else px * (1 + f)), f'ШІ · {fallback_pct}% від входу'

    def ai_open(self, symbol: str, side: str, plan: Optional[Dict] = None,
                book: str = 'auto', sl_fallback_pct=2.0, feat: Optional[Dict] = None,
                scenario: Optional[str] = None, scenario_name: Optional[str] = None,
                context: Optional[Dict] = None, entry: Optional[Dict] = None,
                place_sl: bool = True, risk: Optional[Dict] = None) -> Dict:
        """🤖 ВІДКРИТТЯ УГОДИ ШІ (22.11) — власний шлях ШІ: ворота бота, кнопки
        напрямку й черги FF НЕ діють (`by_hand`-шлях `manual_open`), книга — з
        налаштувань ШІ ('auto' = правило TRD · TM · Test Mode). Стоп плану одразу
        стає Manual SL (🤖 бот · «ШІ · стоп плану»); угоду далі веде лише ШІ."""
        sym = (symbol or '').upper().strip()
        sd = (side or '').upper().strip()
        if sd not in ('LONG', 'SHORT') or not sym:
            return {'ok': False, 'reason': 'невірні параметри'}
        px = self._get_current_price(sym)
        if not px:
            return {'ok': False, 'reason': f'{sym}: немає ціни'}
        strict = (plan or {}).get('stop_src') == 'ob15'
        if strict:
            # 🛑 23.12: SL — ЛИШЕ останній OB 15m; ціна вже за рівнем → не відкриваємо
            try:
                st = float((plan or {}).get('stop'))
            except (TypeError, ValueError):
                st = 0.0
            if not st or not ((sd == 'LONG' and st < px) or (sd == 'SHORT' and st > px)):
                return {'ok': False, 'reason': f'{sym}: ціна вже за рівнем OB 15m — угоду не відкриваємо'}
            stop, slbl = st, 'ШІ · ' + str((plan or {}).get('stop_label') or 'OB 15m + буфер')
        else:
            stop, slbl = self.ai_stop_level(sd, px, plan, sl_fallback_pct)
        if not place_sl and not strict:          # 🛑 «SL з» ШІ вимкнено (23.11): Manual SL не ставимо
            stop, slbl = None, ''
        forced = book if book in ('real', 'paper') else None
        # ⚖ 28.12: розмір від ризику + плече, безпечне щодо ліквідації (обидві книги)
        rk_cm = None
        if risk and stop:
            d_pct = abs(px - float(stop)) / px * 100.0
            want = max(int(float(self._settings.get('leverage', 10) or 10)),
                       int(float(self._settings.get('paper_leverage', 10) or 10)))
            lev_cap = safe_leverage(d_pct, want, float(risk.get('liq_share') or LIQ_SHARE))
            if lev_cap is None:
                return {'ok': False, 'reason': f'{sym}: стоп −{d_pct:.2f}% зайшов би за ціну '
                                               f'ліквідації навіть при 1× — угоду не відкриваємо'}
            rk_cm = risk_override(risk_scale(d_pct, float(risk.get('ref_pct') or 2.0)),
                                  float(stop), lev_cap)
        if rk_cm:
            with rk_cm:
                res = self.manual_open(sym, sd, bypass_gates=True, opened_by='ai',
                                       manual_sl=stop, by_hand=True, book=forced)
        else:
            res = self.manual_open(sym, sd, bypass_gates=True, opened_by='ai',
                                   manual_sl=stop, by_hand=True, book=forced)
        if not (res or {}).get('ok') or res.get('queued'):
            return res or {'ok': False, 'reason': 'невідома відмова'}
        is_shadow = res.get('mode') == 'test'
        with self._lock:
            store = self._shadow_positions if is_shadow else self._positions
            pos = store.get(sym)
            if pos:
                pos['ai_owned'] = True
                if isinstance(plan, dict) and plan.get('stop') and plan.get('target'):
                    pos['ai_plan'] = dict(plan)
                if feat:
                    pos['ai_feat'] = dict(feat)
                pos['ai_scenario'] = scenario
                pos['ai_scenario_name'] = scenario_name
                if context:
                    pos['professional_entry'] = context
                if not place_sl:
                    pos['ai_sl_off'] = True
                ds = (entry or {}).get('discharge') or {}
                if scenario == 'E2' and ds.get('edge'):
                    # 🪤 межа пробою коробки — за нею вихід «хибний старт»
                    pos['ai_discharge'] = {'edge': ds.get('edge'), 't': ds.get('t'),
                                           'state': ds.get('state')}
                if entry:
                    pos['ai_entry'] = entry      # 📸 момент входу → у базу еталонів
                    if entry.get('src') in ('wl', 'scan'):
                        pos['ai_src'] = entry.get('src')   # 🌀/🔭 з якої Пружини (28.12)
                    try:
                        pos['ai_conf'] = int((entry.get('brain') or {}).get('confidence'))
                    except (TypeError, ValueError):
                        pass
                if pos.get('manual_sl'):
                    pos['manual_sl_src'] = self.SRC_AUTO
                    pos['manual_sl_by'] = slbl
                    if strict:
                        pos['ai_sl_ob15'] = float(stop)
                    # 🏷 09.12: TF джерела стопу (VOB 15m → 15M, OB 1H → 1H, % → %)
                    pos['manual_sl_tf'] = sl_tf_tag(slbl)
        try:
            (self._persist_shadow_positions if is_shadow else self._persist_positions)()
        except Exception:
            pass
        return res

    @staticmethod
    def ai_sl_ob15_ok(pos: Dict) -> bool:
        """🛑 23.12: чи стоп угоди ШІ — саме з OB 15m (або вже зсунутий у беззбиток /
        поставлений людиною). ЧИСТА."""
        if not pos.get('manual_sl'):
            return False
        if pos.get('sl_breakeven') or pos.get('manual_sl_src') == TradeManager.SRC_USER:
            return True
        by = str(pos.get('manual_sl_by') or '')
        return 'OB 15m' in by or 'під виносом' in by       # 🪤 30.12: E4 — стоп під виносом

    def _ai_sl_ob15_guard(self, symbol, pos, current_price, is_shadow, ai_signals) -> None:
        """🛑 23.12 (вимога): «щоб в угоді SL був саме визначений із останнього OB
        15m, і ніяким іншим варіантом». Немає стопу або стоп бота з іншого джерела →
        ставимо рівень останнього OB 15m у бік угоди (від поточної ціни — інакше
        він не захищає). OB 15m немає → НІЧОГО не вигадуємо (рядок у лозі раз на
        причину), повтор раз на 5 хв. Людський рівень і беззбиток не чіпаємо."""
        if self.ai_sl_ob15_ok(pos):
            return
        k = self._exit_key(symbol, is_shadow)
        g = getattr(self, '_ai_sl_guard_at', None)
        if g is None:
            g = self._ai_sl_guard_at = {}
        now = time.time()
        if now - float(g.get(k) or 0) < self.AI_SL_GUARD_GAP:
            return
        g[k] = now
        side = str(pos.get('side') or '').upper()
        try:
            px = float(current_price or 0)
        except (TypeError, ValueError):
            return
        if side not in ('LONG', 'SHORT') or px <= 0:
            return
        lvl = None
        try:
            eng = ai_signals.get_ai_engine()
            if eng is not None and hasattr(eng, '_ai_ob_stop'):
                lvl, _ = eng._ai_ob_stop(symbol, side, px, tfs=('15m',))
        except Exception:
            lvl = None
        old, old_by = pos.get('manual_sl'), pos.get('manual_sl_by')
        if not lvl:
            why = 'немає OB 15m у бік угоди'
            if pos.get('ai_sl_ob15_miss') != why:
                pos['ai_sl_ob15_miss'] = why
                try:
                    from detection.activity_log import log_activity
                    log_activity(symbol, 'ai_exit_note', f"🛑 ШІ: SL за OB 15m не поставлено — {why}"
                                 + (f" (стоїть {pos.get('manual_sl_by')})" if old else '') + ' · повтор раз на 5 хв',
                                 side=side, source='AI')
                except Exception:
                    pass
            return
        r = self.update_manual_sl_tp(symbol, manual_sl=float(lvl), is_shadow=is_shadow, origin='auto',
                                     origin_label='ШІ · OB 15m + буфер')
        if (r or {}).get('ok'):
            pos.pop('ai_sl_off', None)
            pos.pop('ai_sl_ob15_miss', None)
            pos['ai_sl_ob15'] = float(lvl)
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'ai_exit_note',
                             f"🛑 ШІ: SL → останній OB 15m {float(lvl):.6g}"
                             + (f" (замість «{old_by or 'іншого джерела'}» {old})" if old else ' (угода була без SL)'),
                             side=side, source='AI')
            except Exception:
                pass

    def _ai_sl_guard(self, symbol: str, pos: Dict, current_price, is_shadow: bool) -> None:
        """🛑 21.12: «у мінусі — лише SL» → угода ШІ МУСИТЬ мати Manual SL. Немає
        (стара угода, SL ШІ вимикали) → ставимо: OB 15m → 5m (той самий
        `_ai_ob_stop`, що при сигналі), далі стоп плану, далі % від входу. Рівень,
        знятий людиною, не повертаємо. Спроба — не частіше раз на 5 хв."""
        if self._sl_cleared_by_user(pos):
            return
        try:
            from detection import ai_signals
            ai_s = ai_signals.ai_settings_now() or {}
        except Exception:
            return
        if ai_s.get('sl_ob15_only', True):
            return self._ai_sl_ob15_guard(symbol, pos, current_price, is_shadow, ai_signals)
        if pos.get('manual_sl'):
            return
        if not ai_s.get('loss_sl_only', False):
            return
        k = self._exit_key(symbol, is_shadow)
        g = getattr(self, '_ai_sl_guard_at', None)
        if g is None:
            g = self._ai_sl_guard_at = {}
        now = time.time()
        if now - float(g.get(k) or 0) < self.AI_SL_GUARD_GAP:
            return
        g[k] = now
        side = str(pos.get('side') or '').upper()
        try:
            entry = float(pos.get('entry_price') or 0)
            px = float(current_price or 0)
        except (TypeError, ValueError):
            return
        if side not in ('LONG', 'SHORT') or entry <= 0 or px <= 0:
            return
        sg = 1 if side == 'LONG' else -1
        lvl, lbl = None, ''
        try:
            eng = ai_signals.get_ai_engine()
            if eng is not None and hasattr(eng, '_ai_ob_stop'):
                lvl, lbl = eng._ai_ob_stop(symbol, side, entry)
                lbl = (lbl or 'OB') + ' + буфер'
        except Exception:
            lvl = None
        plan = pos.get('ai_plan') or {}
        if not lvl and plan.get('stop') and not plan.get('stop_off'):
            lvl, lbl = plan.get('stop'), plan.get('stop_label') or 'стоп плану'
        try:
            lvl = float(lvl) if lvl else None
        except (TypeError, ValueError):
            lvl = None
        if lvl and sg * (px - lvl) <= 0:
            lvl = None                         # ціна вже за рівнем — він не захищає
        if lvl:
            dist = abs(entry - lvl) / entry * 100.0
            lo = float(ai_s.get('sl_min_pct') or 0)
            hi = 0.0 if ai_s.get('risk_sizing') else float(ai_s.get('sl_max_pct') or 0)
            if (lo > 0 and dist < lo) or (hi > 0 and dist > hi):
                dist = min(max(dist, lo or dist), hi or dist)
                lvl = entry * (1 - sg * dist / 100.0)
                if sg * (px - lvl) <= 0:
                    lvl = None
        if not lvl:
            f = max(0.2, float(ai_s.get('sl_fallback_pct') or 2.0))
            base = entry if sg * (px - entry * (1 - sg * f / 100.0)) > 0 else px
            lvl, lbl = base * (1 - sg * f / 100.0), f'{f}% від ' + ('входу' if base == entry else 'ціни')
        r = self.update_manual_sl_tp(symbol, manual_sl=lvl, is_shadow=is_shadow, origin='auto',
                                     origin_label='ШІ · ' + lbl)
        if (r or {}).get('ok'):
            pos.pop('ai_sl_off', None)
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'ai_exit_note', f"🛑 ШІ: угода без SL — поставлено {lbl} → {lvl:.6g} "
                             f"(у мінусі угоду закриває лише SL)", side=side, source='AI')
            except Exception:
                pass

    def _ai_exit_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool) -> bool:
        """🤖 Супровід УГОДИ ШІ самим ШІ. True → закрито."""
        try:
            self._ai_sl_guard(symbol, pos, current_price, is_shadow)
        except Exception as e:
            print(f"[TM] ai-sl-guard {symbol}: {e}")
        try:
            hit = self._ai_exit_reason(symbol, pos, current_price, is_shadow)
        except Exception as e:
            print(f"[TM] ai-exit check error {symbol}: {e}")
            hit = None
        if not hit:
            return False
        return self._signal_exit_close(symbol, pos, current_price, is_shadow, hit)

    def set_ai_professional_context(self, symbol: str, side: str, context: Dict,
                                    plan: Optional[Dict] = None) -> bool:
        """Зафіксувати знімок ШІ лише на вже відкритій угоді того самого боку.
        `plan` (17.11, єдиний мозок) — план угоди сигналу ШІ (стоп / ціль / R);
        лягає в `pos['ai_plan']`, і за ним «🤖 Вихід з угоди ШІ» судить стоп і
        ціль. Лише на СВІЖІЙ угоді (≤ 5 хв) без уже зафіксованого плану: чужа
        давня позиція того самого боку чужий план не отримує.

        Для відкладеної черги повертає False: застарілий контекст не переноситься
        на майбутній ордер. Сам сигнал уже має знімок у закритому AI-епізоді.
        """
        sym = (symbol or '').upper()
        side = str(side or '').upper()
        if not sym or side not in ('LONG', 'SHORT') or not isinstance(context, dict):
            return False
        attached = False
        with self._lock:
            for book in (self._positions, self._shadow_positions):
                pos = (book or {}).get(sym)
                if pos and str(pos.get('side') or '').upper() == side:
                    try:
                        fresh = time.time() - float(pos.get('opened_at') or 0) <= 300
                    except (TypeError, ValueError):
                        fresh = False
                    if not fresh or pos.get('ai_plan') or pos.get('professional_entry'):
                        continue
                    if context:
                        pos['professional_entry'] = context
                        rp = ((context.get('sides') or {}).get(side) or {}).get('risk_plan')
                        if rp:
                            pos['ai_professional_plan'] = rp
                    if isinstance(plan, dict) and plan.get('stop') and plan.get('target'):
                        pos['ai_plan'] = dict(plan)
                    attached = True
        return attached

    def set_ai_escort(self, symbol: str, on: bool, is_shadow: bool = False) -> bool:
        """🤖 21.12: угоду супроводжує ШІ бота (`_ai_owned` → вихід ШІ, фіксація
        прибутку, трейл, кульмінація). Вмикає тумблер «бот контролює угоду»
        в таблиці відкритих угод інфосайту. → чи змінено."""
        store = self._shadow_positions if is_shadow else self._positions
        with self._lock:
            pos = store.get(str(symbol or '').upper())
            if not pos:
                return False
            if on:
                pos['ai_escort'] = True
                pos.setdefault('ai_escort_at', time.time())
                # 🤖 24.12 (вимога): «бот контролює» = керування рівнями ПЕРЕХОДИТЬ
                # до бота. Рівні людини стають рівнями бота (позначка `auto`),
                # заборони «людина зняла SL / TP» знімаються — далі SL / TP
                # бот змінює сам (трейл, беззбиток, фіксація, OB-нагляд).
                hand_over_levels(pos, self.SRC_AUTO)
            else:
                pos.pop('ai_escort', None)
                pos.pop('ai_escort_at', None)
                # ✋ назад до ручного керування: рівні, що стоять, — знову рівні людини
                hand_over_levels(pos, self.SRC_USER)
        try:
            (self._persist_shadow_positions if is_shadow else self._persist_positions)()
        except Exception:
            pass
        return True

FROZEN_METHODS = ('trade_exhaustion', 'trade_exh_for', 'exh_exit_step', '_ai_exh_on', '_exh_exit_tick', 'lock_health', 'lock_seed_peak', '_ai_lock_tick', '_ai_trail_tick', '_ai_exit_reason', '_ai_note_opp_vob', 'ai_held_reason', '_ai_note_loss_held', '_ai_note_held', '_ai_plan_follow', '_ai_owned', 'ai_open_positions', 'ai_stop_level', 'ai_open', 'ai_sl_ob15_ok', '_ai_sl_ob15_guard', '_ai_sl_guard', '_ai_exit_tick', 'set_ai_professional_context', 'set_ai_escort')
