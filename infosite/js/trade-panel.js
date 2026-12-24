/* 📈 16.12 ТОРГОВА ПАНЕЛЬ ГРАФІКА — «як у TradingView» (вимога користувача).
   • SELL / BUY з цінами Bybit (bid / ask) у лівому верхньому куті графіка;
   • панель заявки: книга (Test / Real), Ринок / Ліміт (Стоп прибрано 21.12), маржа USD +
     повзунок % доступної маржі, сума угоди (× плече), TP / SL;
   • лінії на графіку: позиція (бік · кількість · PnL · ✕), TP / SL позиції,
     відкладені заявки — перетягуються мишею;
   • ✕ → «Закрити позицію»: повністю або частково (кількість / 25-50-75-100 %).
   Відкладені заявки тримає БОТ (як і інші рівні угоди), на біржі — лише позиція.
   Тексти — українською в DOM, переклад робить i18n (i18n-ui.js). */
(function () {
  "use strict";
  var H = function () { return window.VSV_HOOK || null; };
  var WS_URL = "wss://stream.bybit.com/v5/public/linear";
  var POLL_MS = 3000;
  var TP = {
    open: false, side: "LONG", kind: "market", book: "", margin: "", pct: 25,
    tpOn: false, slOn: false, tp: null, sl: null, price: null,
    st: null, stSym: "", stAt: 0, evSince: Date.now() / 1000,
    bid: null, ask: null, last: null, ws: null, wsSym: "", busy: false,
    /* 23.12: плече (на кожну книгу), одиниця маржі USD / %, «SL на біржі», об'єкт графіка */
    lev: lsGet("vsv_tp_lev", {}), mUnit: lsGet("vsv_tp_munit", "usd"), slEx: lsGet("vsv_tp_slex", false), posId: null
  };
  function lsGet(k, d) { try { var v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } }
  function lsSet(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} }
  var box = null, quick = null, panel = null, layer = null, dlg = null, lastSig = "", drag = null;

  function T() { var h = H(); return h && h.term ? h.term() : { books: [] }; }
  function books() { return ((T().books) || []).filter(function (b) { return b === "paper" || b === "real"; }); }
  function sym() { var h = H(); return h && h.curSym ? String(h.curSym() || "").toUpperCase() : ""; }
  function IW() { var h = H(); return h ? h.IW : null; }
  function fp(v) { var h = H(); return h && h.fmtPrice ? h.fmtPrice(v) : String(v); }
  function esc(s) { var h = H(); return h && h.esc ? h.esc(s) : String(s == null ? "" : s); }
  function toast(t, err) { var h = H(); if (h && h.toast) h.toast(t, err); }
  function num(v) { var n = Number(String(v == null ? "" : v).trim().replace(/\s/g, "").replace(",", ".")); return isFinite(n) && n > 0 ? n : null; }
  function dec(p) { p = Number(p) || 0; return p < 0.0001 ? 8 : p < 0.01 ? 6 : p < 1 ? 5 : p < 100 ? 4 : 2; }
  function pfix(p) { return p == null ? "" : Number(p).toFixed(dec(p)); }
  function usd(v) { v = Number(v) || 0; return (v < 0 ? "−" : "") + "$" + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }); }
  function lastPx() {
    var iw = IW(), o = iw && iw.coin && iw.coin.ohlc;
    if (o && o.length && iw.coin.symbol === sym()) return Number(o[o.length - 1].close) || null;
    return TP.st && TP.st.price ? Number(TP.st.price) : null;
  }
  function bid() { return TP.bid || lastPx(); }
  function ask() { return TP.ask || lastPx(); }
  function sidePx(side) { return side === "LONG" ? ask() : bid(); }
  function acc(bk) { return (TP.st && TP.st.account && TP.st.account[bk || TP.book]) || {}; }
  /* 23.12: плече заявки — вибір людини для книги, інакше налаштування Trade Manager */
  function levMax() { return Number(acc().lev_max) || 100; }
  function levOf() {
    var v = Number(TP.lev && TP.lev[TP.book]) || Number(acc().lev) || 1;
    return Math.max(1, Math.min(levMax(), Math.round(v)));
  }
  function avail() { var v = Number(acc().available); return isFinite(v) && v > 0 ? v : 0; }
  /* ЧИСТА: маржа в $ з поля (USD або % доступних коштів). */
  function marginOf(unit, val, av) {
    var n = num(val); if (!n) return null;
    if (unit === "pct") { if (!(av > 0)) return null; return Math.round(av * Math.min(100, n) / 100 * 100) / 100; }
    return n;
  }
  function marginUsd() { return marginOf(TP.mUnit, TP.margin, avail()); }

  /* ── bid / ask: публічний потік тікера Bybit (з IP користувача) ── */
  function wsSet(s) {
    if (s === TP.wsSym) return;
    TP.wsSym = s; TP.bid = TP.ask = null;
    if (TP.ws) { var w = TP.ws; TP.ws = null; w.onclose = w.onmessage = null; try { w.close(); } catch (e) {} }
    if (!s || !/^[A-Z0-9]+USDT$/.test(s) || typeof WebSocket === "undefined") return;
    var ws; try { ws = new WebSocket(WS_URL); } catch (e) { return; }
    TP.ws = ws;
    ws.onopen = function () {
      try { ws.send(JSON.stringify({ op: "subscribe", args: ["tickers." + s] })); } catch (e) {}
      ws._ping = setInterval(function () { try { ws.send('{"op":"ping"}'); } catch (e) {} }, 20000);
    };
    ws.onmessage = function (ev) {
      if (TP.ws !== ws) return;
      var m; try { m = JSON.parse(ev.data); } catch (e) { return; }
      var d = m && m.data; if (!d || m.topic !== "tickers." + s) return;
      if (Number(d.bid1Price) > 0) TP.bid = Number(d.bid1Price);
      if (Number(d.ask1Price) > 0) TP.ask = Number(d.ask1Price);
      if (Number(d.lastPrice) > 0) TP.last = Number(d.lastPrice);
      quickPaint();
    };
    ws.onclose = function () { clearInterval(ws._ping); if (TP.ws === ws) { TP.ws = null; var k = TP.wsSym; TP.wsSym = ""; setTimeout(function () { if (!TP.wsSym) wsSet(k); }, 5000); } };
  }

  /* ── DOM ── */
  function ensure() {
    var b = document.getElementById("iw-box");
    if (!b) return false;
    if (box === b && quick && quick.isConnected) return true;
    box = b;
    quick = document.createElement("div"); quick.className = "tp-quick"; quick.hidden = true;
    quick.innerHTML = '<button type="button" class="tp-q sell" data-tpq="SHORT"><b data-tpq-px>—</b><span>SELL</span></button>' +
      '<span class="tp-q-spread" data-tpq-spread></span>' +
      '<button type="button" class="tp-q buy" data-tpq="LONG"><b data-tpq-px>—</b><span>BUY</span></button>';
    layer = document.createElement("div"); layer.className = "tp-layer";
    panel = document.createElement("aside"); panel.className = "tp-panel"; panel.hidden = true; panel.setAttribute("aria-label", "Панель заявки");
    box.appendChild(layer); box.appendChild(quick); box.appendChild(panel);
    [quick, panel, layer].forEach(function (el) {
      el.addEventListener("pointerdown", function (e) { if (!e.target.closest(".tp-line")) e.stopPropagation(); });
      el.addEventListener("dblclick", function (e) { e.stopPropagation(); });
      el.addEventListener("wheel", function (e) { if (el !== layer) e.stopPropagation(); }, { passive: true });
    });
    quick.addEventListener("click", function (e) {
      var q = e.target.closest("[data-tpq]"); if (!q) return;
      e.preventDefault(); e.stopPropagation(); openPanel(q.getAttribute("data-tpq"));
    });
    panel.addEventListener("click", onPanelClick);
    panel.addEventListener("input", onPanelInput);
    panel.addEventListener("change", onPanelInput);
    panel.addEventListener("keydown", function (e) { if (e.key === "Escape") { e.stopPropagation(); closePanel(); } });
    layer.addEventListener("click", onLayerClick);
    layer.addEventListener("pointerdown", onLayerDown);
    return true;
  }

  function quickPaint() {
    if (!ensure()) return;
    var on = books().length > 0 && !!sym();
    quick.hidden = !on;
    if (!on) return;
    var sp = quick.querySelectorAll("[data-tpq-px]"), b = bid(), a = ask();
    sp[0].textContent = b ? pfix(b) : "—"; sp[1].textContent = a ? pfix(a) : "—";
    var spr = quick.querySelector("[data-tpq-spread]");
    spr.textContent = (b && a && a >= b) ? pfix(a - b).replace(/\.?0+$/, "") || "0" : "";
    if (TP.open) panelLive();
  }

  /* ── панель заявки ── */
  /* 24.12: книги, у яких по монеті графіка ВЖЕ є угода (зі свіжого стану сервера) */
  function busyBooks() {
    if (!TP.st || TP.stSym !== sym() || !stFresh()) return [];
    return (TP.st.positions || []).map(function (x) { return x.book; });
  }
  function hasPos(bk) { var b = busyBooks(); return bk ? b.indexOf(bk) >= 0 : b.length > 0; }
  /* side — LONG / SHORT; opts {tp, sl} — рівні з об'єкта Long / Short на графіку.
     24.12: об'єкт Long / Short відкриває ЦЮ САМУ панель (один алгоритм із SELL / BUY);
     коли угода по монеті вже відкрита у всіх доступних книгах — вікна не відкриваємо. */
  function openPanel(side, opts) {
    var bk = books(); if (!bk.length) return false;
    var free = bk.filter(function (b) { return !hasPos(b); });
    if (!free.length) { toast("Угода по " + sym() + " вже відкрита — керуйте нею лініями на графіку"); return false; }
    if (free.indexOf(TP.book) < 0) TP.book = free.indexOf("paper") >= 0 ? "paper" : free[0];
    TP.side = side === "SHORT" ? "SHORT" : "LONG";
    if (window.VSV_PRO && window.VSV_PRO.closeTicket) window.VSV_PRO.closeTicket();   // 21.12: одне вікно праворуч
    TP.open = true; panel.hidden = false;
    if (window.VSV_PRO && window.VSV_PRO.dockSync) window.VSV_PRO.dockSync();
    if (!num(TP.margin)) TP.margin = "";
    TP.price = null; TP.tp = null; TP.sl = null;
    opts = opts || {};
    if (num(opts.tp)) { TP.tp = num(opts.tp); TP.tpOn = true; }
    if (num(opts.sl)) { TP.sl = num(opts.sl); TP.slOn = true; }
    TP.posId = opts.posId || null;
    panelPaint(); poll(true); redraw(true);
    return true;
  }
  function closePanel() { TP.open = false; if (panel) panel.hidden = true; if (window.VSV_PRO && window.VSV_PRO.dockSync) window.VSV_PRO.dockSync(); redraw(true); }

  function panelPaint() {
    if (!panel) return;
    var bk = books(), lev = levOf();
    if (TP.kind === "stop") TP.kind = "market";   /* 21.12: вкладку «Стоп» прибрано */
    var kindTab = function (k, t) { return '<button type="button" class="tp-kind' + (TP.kind === k ? " on" : "") + '" data-tpkind="' + k + '">' + t + "</button>"; };
    var bookSeg = bk.length > 1 ? '<div class="tp-books">' + bk.map(function (b) {
      return '<button type="button" class="tp-book' + (TP.book === b ? " on" : "") + '" data-tpbook="' + b + '">' + (b === "paper" ? "Test" : "Real") + "</button>";
    }).join("") + "</div>" : '<div class="tp-books one"><span class="tp-book on">' + (TP.book === "paper" ? "Test" : "Real") + "</span></div>";
    panel.innerHTML =
      '<div class="tp-head"><span class="tp-title"><span class="tp-name"><svg aria-hidden="true"><use href="#i-order"/></svg><span>Заявка</span></span> <b>' + esc(sym()) + '</b></span>' + bookSeg + '<button type="button" class="tp-x" data-tpclose title="Закрити панель" aria-label="Закрити панель"><svg aria-hidden="true"><use href="#i-x"/></svg></button></div>' +
      '<div class="tp-sides"><button type="button" class="tp-side sell' + (TP.side === "SHORT" ? " on" : "") + '" data-tpside="SHORT"><span>Продати</span><b data-tp-bid>—</b></button>' +
      '<button type="button" class="tp-side buy' + (TP.side === "LONG" ? " on" : "") + '" data-tpside="LONG"><span>Купити</span><b data-tp-ask>—</b></button></div>' +
      '<div class="tp-kinds">' + kindTab("market", "Ринок") + kindTab("limit", "Ліміт") + "</div>" +
      (TP.kind !== "market" ? '<label class="tp-f"><span>Ціна</span><span class="tp-in"><input type="text" inputmode="decimal" data-tpin="price" autocomplete="off"><small data-tp-pricehint></small></span></label>' : "") +
      accHTML() +
      '<div class="tp-f"><span>Плече</span><span class="tp-in tp-lev"><button type="button" class="tp-lev-b" data-tplev="-" aria-label="Менше плече">−</button>' +
        '<input type="text" inputmode="numeric" data-tpin="lev" autocomplete="off" aria-label="Плече"><small>×</small>' +
        '<button type="button" class="tp-lev-b" data-tplev="+" aria-label="Більше плече">+</button></span></div>' +
      '<div class="tp-levs">' + [1, 3, 5, 10, 20, 50].filter(function (x) { return x <= levMax(); }).map(function (x) {
        return '<button type="button" class="tp-levq' + (levOf() === x ? " on" : "") + '" data-tplevq="' + x + '">' + x + "×</button>"; }).join("") + "</div>" +
      '<div class="tp-f"><span>Маржа</span><span class="tp-in"><input type="text" inputmode="decimal" data-tpin="margin" autocomplete="off">' +
        '<span class="tp-units"><button type="button" class="tp-unit' + (TP.mUnit !== "pct" ? " on" : "") + '" data-tpunit="usd">USD</button>' +
        '<button type="button" class="tp-unit' + (TP.mUnit === "pct" ? " on" : "") + '" data-tpunit="pct">%</button></span></span></div>' +
      '<div class="tp-slider"><input type="range" min="0" max="100" step="1" data-tpin="pct" aria-label="Частка доступних коштів"><span class="tp-ticks"><i></i><i></i><i></i><i></i><i></i></span><output data-tp-pct></output></div>' +
      '<div class="tp-sum"><div><span>Маржа угоди</span><b data-tp-mgn>—</b></div><div><span>Сума угоди</span><b data-tp-notional>—</b></div></div>' +
      '<div class="tp-exits"><div class="tp-exits-h">Рівні виходу</div>' +
      '<div class="tp-ex"><label class="tp-sw"><input type="checkbox" data-tpin="tpOn"' + (TP.tpOn ? " checked" : "") + '><span>Тейк-профіт</span></label><span class="tp-in"><input type="text" inputmode="decimal" data-tpin="tp" autocomplete="off"' + (TP.tpOn ? "" : " disabled") + '><small data-tp-tppct></small></span></div>' +
      '<div class="tp-ex"><label class="tp-sw"><input type="checkbox" data-tpin="slOn"' + (TP.slOn ? " checked" : "") + '><span>Стоп-лосс</span></label><span class="tp-in"><input type="text" inputmode="decimal" data-tpin="sl" autocomplete="off"' + (TP.slOn ? "" : " disabled") + '><small data-tp-slpct></small></span></div>' +
      (TP.book === "real" ? '<label class="tp-sw tp-slex" title="Стоп-лосс ставиться ще й на Bybit: спрацює навіть якщо бот недоступний. Кожна зміна SL (вручну, трейл, беззбиток) переноситься на біржу."><input type="checkbox" data-tpin="slEx"' + (TP.slEx ? " checked" : "") + (TP.slOn ? "" : " disabled") + '><span>SL на біржі</span></label>' : "") +
      "</div>" +
      (TP.posId && window.VSV_PRO && window.VSV_PRO.posLabels && window.VSV_PRO.posLabels(TP.posId) != null ?
        '<label class="tp-sw tp-lbl" title="Показувати або сховати підписи Entry, Target і Stop на об’єкті"><input type="checkbox" data-tpin="labels"' + (window.VSV_PRO.posLabels(TP.posId) ? " checked" : "") + '><span>Показувати підпис на об’єкті</span></label>' : "") +
      '<div class="tp-err" data-tp-err hidden></div>' +
      '<button type="button" class="tp-go ' + (TP.side === "LONG" ? "buy" : "sell") + '" data-tpgo>' + goText() + "</button>" +
      (TP.kind !== "market" ? '<div class="tp-note">Відкладену заявку тримає бот: коли ціна дійде до рівня, угоду буде відкрито за ринком.</div>' : "");
    setVal("margin", TP.margin);
    setVal("lev", String(levOf()));
    setVal("price", TP.price != null ? pfix(TP.price) : "");
    setVal("tp", TP.tp != null ? pfix(TP.tp) : "");
    setVal("sl", TP.sl != null ? pfix(TP.sl) : "");
    panelLive();
  }
  /* 23.12: кошти рахунку — тестовий (налаштування торгівлі) або Bybit (біржа). */
  function accHTML() {
    var paper = TP.book === "paper";
    return '<div class="tp-acc ' + (paper ? "paper" : "real") + '"><div class="tp-acc-h"><span>' +
      (paper ? "Тестовий рахунок" : "Рахунок Bybit") + '</span><small data-tp-accsrc>' +
      (paper ? "налаштування торгівлі" : "дані біржі") + "</small></div>" +
      '<div class="tp-acc-g"><div><span>Доступно</span><b data-tp-avail>…</b></div>' +
      '<div><span>Капітал</span><b data-tp-eq>…</b></div>' +
      '<div><span>У відкритих угодах</span><b data-tp-used>…</b></div></div>' +
      '<div class="tp-acc-n" data-tp-accnote hidden></div></div>';
  }
  function accLive() {
    var a = acc(), av = Number(a.available);
    var has = TP.st && TP.stSym === sym();
    txt("avail", isFinite(av) && av >= 0 && a.available != null ? usd(av) : (has ? "—" : "…"));
    txt("eq", a.equity != null ? usd(a.equity) : (has ? "—" : "…"));
    var used = a.margin_used != null ? usd(a.margin_used) : "—";
    txt("used", used + (a.open_n ? " · " + a.open_n : ""));
    var n = panel && panel.querySelector("[data-tp-accnote]");
    if (n) {
      var t = "";
      if (has && a.ok === false) t = a.reason || (TP.book === "real" ? "біржа не віддала баланс" : "немає даних рахунку");
      else if (a.stale) t = "біржа не відповіла — показано останній знімок";
      n.textContent = t; n.hidden = !t;
    }
  }
  function goText() {
    var s = TP.side === "LONG" ? "Купити" : "Продати";
    return TP.kind === "market" ? s : (s + " · " + (TP.kind === "limit" ? "ліміт" : "стоп"));
  }
  function setVal(k, v) { var el = panel && panel.querySelector('[data-tpin="' + k + '"]'); if (el && document.activeElement !== el) el.value = v == null ? "" : v; }
  function txt(k, v) { var el = panel && panel.querySelector("[data-tp-" + k + "]"); if (el) el.textContent = v; }
  function entryRef() { return TP.kind === "market" ? sidePx(TP.side) : (num(TP.price) || sidePx(TP.side)); }
  function panelLive() {
    if (!panel || panel.hidden) return;
    var lev = levOf(), av = avail();
    txt("bid", bid() ? pfix(bid()) : "—"); txt("ask", ask() ? pfix(ask()) : "—");
    var m = marginUsd();
    txt("notional", m ? usd(m * lev) + " · ×" + lev : "—");
    txt("mgn", m ? usd(m) : "—");
    accLive();
    var pct = (m && av > 0) ? Math.min(100, Math.round(m / av * 100)) : 0;
    var sl = panel.querySelector('[data-tpin="pct"]'); if (sl && document.activeElement !== sl) sl.value = pct;
    txt("pct", pct + "%");
    var ref = entryRef();
    var pp = function (lv) { return ref && lv ? ((lv - ref) / ref * 100).toFixed(2) + "%" : ""; };
    txt("tppct", TP.tpOn && TP.tp ? pp(TP.tp) : ""); txt("slpct", TP.slOn && TP.sl ? pp(TP.sl) : "");
    var cur = sidePx(TP.side);
    if (TP.kind !== "market") txt("pricehint", (num(TP.price) && cur) ? ((num(TP.price) - cur) / cur * 100).toFixed(2) + "%" : "");
  }
  function err(t) { var e = panel && panel.querySelector("[data-tp-err]"); if (e) { e.textContent = t || ""; e.hidden = !t; } }

  function onPanelClick(e) {
    var t = e.target;
    if (t.closest("[data-tpclose]")) { closePanel(); return; }
    var b = t.closest("[data-tpbook]"); if (b) { TP.book = b.getAttribute("data-tpbook"); panelPaint(); poll(true); return; }
    var s = t.closest("[data-tpside]"); if (s) { TP.side = s.getAttribute("data-tpside"); TP.tp = TP.sl = null; panelPaint(); redraw(true); return; }
    var lb = t.closest("[data-tplev]"); if (lb) { setLev(levOf() + (lb.getAttribute("data-tplev") === "+" ? 1 : -1)); return; }
    var lq = t.closest("[data-tplevq]"); if (lq) { setLev(Number(lq.getAttribute("data-tplevq"))); return; }
    var un = t.closest("[data-tpunit]"); if (un) {
      var nu = un.getAttribute("data-tpunit"); if (nu === TP.mUnit) return;
      var mu = marginUsd(), av = avail();
      TP.mUnit = nu; lsSet("vsv_tp_munit", nu);
      TP.margin = mu ? (nu === "pct" ? (av > 0 ? String(Math.round(mu / av * 1000) / 10) : "") : mu.toFixed(2)) : "";
      panelPaint(); return;
    }
    var k = t.closest("[data-tpkind]"); if (k) { TP.kind = k.getAttribute("data-tpkind"); if (TP.kind !== "market" && !TP.price) TP.price = defaultPrice(); panelPaint(); redraw(true); return; }
    if (t.closest("[data-tpgo]")) submit();
  }
  function setLev(v) {
    v = Math.max(1, Math.min(levMax(), Math.round(Number(v) || 1)));
    TP.lev = TP.lev || {}; TP.lev[TP.book] = v; lsSet("vsv_tp_lev", TP.lev);
    setVal("lev", String(v));
    var qs = panel ? panel.querySelectorAll("[data-tplevq]") : [];
    for (var i = 0; i < qs.length; i++) qs[i].classList.toggle("on", Number(qs[i].getAttribute("data-tplevq")) === v);
    err(""); panelLive();
  }
  function defaultPrice() {
    var c = sidePx(TP.side); if (!c) return null;
    var up = (TP.kind === "limit") === (TP.side === "SHORT");
    return Number((c * (up ? 1.005 : 0.995)).toFixed(dec(c)));
  }
  function defaultLevel(k) {
    var ref = entryRef(); if (!ref) return null;
    var up = (k === "tp") === (TP.side === "LONG");
    return Number((ref * (up ? 1.02 : 0.99)).toFixed(dec(ref)));
  }
  function onPanelInput(e) {
    var k = e.target.getAttribute && e.target.getAttribute("data-tpin"); if (!k) return;
    var v = e.target.value;
    if (k === "margin") { TP.margin = v; }
    else if (k === "lev") { var lv = Number(String(v).replace(/[^\d]/g, "")); if (lv >= 1) setLev(lv); return; }
    else if (k === "slEx") { TP.slEx = !!e.target.checked; lsSet("vsv_tp_slex", TP.slEx); }
    else if (k === "labels") { if (window.VSV_PRO && window.VSV_PRO.posLabelsSet) window.VSV_PRO.posLabelsSet(TP.posId, !!e.target.checked); return; }
    else if (k === "pct") {
      var av = avail(); TP.pct = Number(v) || 0;
      TP.margin = TP.mUnit === "pct" ? String(TP.pct) : (av > 0 ? (av * TP.pct / 100).toFixed(2) : "");
      setVal("margin", TP.margin);
    } else if (k === "price") { TP.price = num(v); redraw(true); }
    else if (k === "tp" || k === "sl") { TP[k] = num(v); redraw(true); }
    else if (k === "tpOn" || k === "slOn") {
      TP[k] = !!e.target.checked; var lk = k === "tpOn" ? "tp" : "sl";
      if (TP[k] && !TP[lk]) TP[lk] = defaultLevel(lk);
      var inp = panel.querySelector('[data-tpin="' + lk + '"]'); if (inp) { inp.disabled = !TP[k]; inp.value = TP[k] && TP[lk] ? pfix(TP[lk]) : ""; }
      var sx = k === "slOn" && panel.querySelector('[data-tpin="slEx"]'); if (sx) sx.disabled = !TP.slOn;
      redraw(true);
    }
    err(""); panelLive();
  }
  /* ЧИСТА перевірка заявки перед відправкою (дзеркало order_check / levels_check бота). */
  function validate(o, cur, av) {
    if (!o.book) return "Оберіть рахунок";
    if (!(o.margin_usd > 0)) return "Вкажіть маржу USD";
    if (o.leverage != null && !(o.leverage >= 1)) return "Вкажіть плече";
    if (av > 0 && o.margin_usd > av + 0.005) return "Маржа більша за доступні кошти рахунку";
    if (o.kind !== "market") {
      if (!(o.price > 0)) return "Вкажіть ціну заявки";
      if (cur) {
        var below = o.price < cur;
        if (o.kind === "limit" && o.side === "LONG" && !below) return "Лімітна заявка на купівлю має бути нижче поточної ціни";
        if (o.kind === "limit" && o.side === "SHORT" && below) return "Лімітна заявка на продаж має бути вище поточної ціни";
        if (o.kind === "stop" && o.side === "LONG" && below) return "Стоп-заявка на купівлю має бути вище поточної ціни";
        if (o.kind === "stop" && o.side === "SHORT" && !below) return "Стоп-заявка на продаж має бути нижче поточної ціни";
      }
    }
    var ref = o.kind === "market" ? cur : o.price, L = o.side === "LONG";
    if (ref && o.sl && (L ? o.sl >= ref : o.sl <= ref)) return "Стоп-лосс має бути з боку збитку від ціни входу";
    if (ref && o.tp && (L ? o.tp <= ref : o.tp >= ref)) return "Тейк-профіт має бути з боку прибутку від ціни входу";
    return "";
  }
  function submit() {
    if (TP.busy) return;
    var o = { symbol: sym(), side: TP.side, book: TP.book, kind: TP.kind, margin_usd: marginUsd(), leverage: levOf(),
      price: TP.kind === "market" ? null : num(TP.price), tp: TP.tpOn ? TP.tp : null, sl: TP.slOn ? TP.sl : null };
    o.sl_exchange = !!(o.book === "real" && TP.slEx && o.sl);
    var why = validate(o, sidePx(TP.side), avail()); if (why) { err(why); return; }
    var real = o.book === "real";
    var go = function () {
      TP.busy = true; err("");
      H().apiPostJ("/api/me/terminal/order", o).then(function (d) {
        TP.busy = false;
        if (d && d.ok) {
          toast((o.kind === "market" ? "Ринкову заявку виконано" : o.kind === "limit" ? "Лімітну заявку розміщено" : "Стоп-заявку розміщено")
            + " · " + o.side + " " + o.symbol + (d.note ? " · " + d.note : ""), !!d.note);
          TP.tp = TP.sl = null; TP.tpOn = TP.slOn = false;
          if (o.kind === "market") closePanel(); else panelPaint();
          poll(true); H().refreshUt();
        } else err((d && (d.reason || d.error)) || "Не прийнято");
      }).catch(function () { TP.busy = false; err("Немає звʼязку з ботом"); });
    };
    if (!real) { go(); return; }
    window.vsvAsk({ kind: "real", icon: o.side === "LONG" ? "i-long" : "i-short",
      title: "Реальна заявка · " + o.side + " " + o.symbol,
      sub: T().owner === "bot" ? "На рахунку БОТА" : "На вашому рахунку Bybit, вашими ключами",
      rows: [["Тип", o.kind === "market" ? "Ринок" : o.kind === "limit" ? "Ліміт" : "Стоп", ""],
        ["Ціна", o.price ? fp(o.price) : "за поточною ціною", "px"], ["Маржа", usd(o.margin_usd), ""],
        ["Плече", "×" + o.leverage, ""], ["Сума угоди", usd(o.margin_usd * o.leverage), ""],
        ["Стоп-лосс", o.sl ? fp(o.sl) + (o.sl_exchange ? " · на біржі" : " · тримає бот") : "—", "sl"], ["Тейк-профіт", o.tp ? fp(o.tp) : "—", "tp"]],
      ok: o.side === "LONG" ? "Купити" : "Продати" }).then(function (y) { if (y) go(); });
  }

  /* ── стан з бота ── */
  function poll(force) {
    var s = sym();
    if (!books().length || !s) { TP.st = null; redraw(true); return; }
    if (!force && Date.now() - TP.stAt < POLL_MS - 50) return;
    TP.stAt = Date.now();
    H().api("/api/me/terminal/state?symbol=" + encodeURIComponent(s) + "&since=" + TP.evSince).then(function (d) {
      if (!d || !d.ok) { stFail(); return; }
      if (d.symbol !== sym()) return;
      TP.st = d; TP.stSym = d.symbol; TP.okAt = Date.now(); TP.fail = 0;
      (d.events || []).forEach(function (ev) { TP.evSince = Math.max(TP.evSince, ev.t || 0); toast(ev.text, !ev.ok); });
      if (d.events && d.events.length) H().refreshUt();
      if (TP.open) panelLive();
      redraw(true);
    }).catch(stFail);
  }
  /* 21.12: стан угоди НЕ можна домальовувати з минулої відповіді. Сервер не
     відповів (або відповідь стара) → ліній позиції немає, інакше закрита угода
     «жила» б далі з PnL, що рахується за живою ціною. */
  var STALE_MS = 12000;
  function stFail() { TP.fail = (TP.fail || 0) + 1; if (TP.st && Date.now() - (TP.okAt || 0) > STALE_MS) { TP.st = null; redraw(true); } }
  function stFresh() { return !!(TP.st && Date.now() - (TP.okAt || 0) <= STALE_MS); }

  /* ── лінії на графіку ── */
  function yOf(p) { var iw = IW(); if (!iw || !iw.series || !(p > 0)) return null; var y = iw.series.priceToCoordinate(Number(p)); return y == null ? null : y; }
  function pOfY(y) { var iw = IW(); if (!iw || !iw.series) return null; var p = iw.series.coordinateToPrice(y); return p > 0 ? Number(p.toFixed(dec(p))) : null; }
  function pnlAt(pos, px) {
    var c = Number(pos.coins) || 0, e = Number(pos.entry) || 0; if (!c || !e || !px) return null;
    return (px - e) * c * (pos.side === "LONG" ? 1 : -1);
  }
  function lines() {
    var out = [], st = TP.st, s = sym(), cur = lastPx();
    if (st && st.symbol === s && stFresh()) {
      (st.positions || []).forEach(function (p) {
        var bk = p.book === "paper" ? "Test" : "Real", L = p.side === "LONG";
        var pn = pnlAt(p, cur);
        out.push({ id: "pos|" + p.book, kind: "pos", pin: true, book: p.book, price: p.entry, cls: L ? "long" : "short",
          chip: '<span class="tp-c-side">' + bk + " · " + (L ? "Long" : "Short") + '</span><span class="tp-c-qty">' + esc(p.coins != null ? Number(p.coins).toPrecision(5).replace(/\.?0+$/, "") : "—") +
            '</span><span class="tp-c-pnl ' + (pn >= 0 ? "pos" : "neg") + '">' + (pn == null ? "—" : usd(pn)) + "</span>" +
            (p.tp2 ? "" : '<button type="button" class="tp-c-add" data-tpadd="tp" data-book="' + p.book + '">TP</button>') +
            (p.sl ? "" : '<button type="button" class="tp-c-add" data-tpadd="sl" data-book="' + p.book + '">SL</button>') +
            '<button type="button" class="tp-c-x" data-tpcloseps="' + p.book + '" title="Закрити позицію" aria-label="Закрити позицію">✕</button>' });
        [["tp2", "TP", "tp"], ["tp1", "TP-1", "tp1"], ["sl", "SL", "sl"]].forEach(function (r) {
          var v = Number(p[r[0]]); if (!(v > 0) || (r[0] === "tp1" && p.tp1_done)) return;
          var pv = pnlAt(p, v);
          /* 21.12: стратегічний SL / TP (не Manual) — теж видно; перетягнути можна
             (стане Manual), зняти ✕ — ні: його веде стратегія бота */
          var strat = p[r[0] + "_src"] === "strategy";
          out.push({ id: r[0] + "|" + p.book, kind: "lvl", lvl: r[2], book: p.book, price: v, pin: true, cls: (r[0] === "sl" ? "sl" : "tp") + (strat ? " strat" : ""), drag: true,
            chip: '<span class="tp-c-side">' + r[1] + (strat ? " · бот" : "") + '</span>' +
              /* 🏦 23.12: SL тримає ще й біржа (або біржа його не прийняла) */
              (r[0] === "sl" && p.ex_sl_on ? (p.ex_sl ? '<span class="tp-c-ex" title="Цей стоп стоїть і на Bybit">Bybit</span>' :
                '<span class="tp-c-ex err" title="' + esc(p.ex_sl_err || "біржа стоп не тримає") + '">Bybit ✕</span>') : "") +
              '<span class="tp-c-pnl ' + (pv >= 0 ? "pos" : "neg") + '">' + (pv == null ? "" : usd(pv)) + "</span>" +
              (strat ? "" : '<button type="button" class="tp-c-x" data-tpdellvl="' + r[2] + '" data-book="' + p.book + '" title="Зняти рівень" aria-label="Зняти рівень">✕</button>') });
        });
        /* 21.12: стопи, які веде БОТ (фіксація / трейли) — де угоду закриють */
        (p.stops || []).forEach(function (x, i) {
          var v = Number(x.price); if (!(v > 0)) return;
          var pv = pnlAt(p, v);
          out.push({ id: "stop" + i + "|" + p.book, kind: "stop", book: p.book, price: v, pin: true, cls: "sl stop",
            chip: '<span class="tp-c-side">' + esc(x.label || "Стоп") + " · бот" + '</span><span class="tp-c-pnl ' + (pv >= 0 ? "pos" : "neg") + '">' + (pv == null ? "" : usd(pv)) + "</span>" });
        });
      });
      (st.orders || []).forEach(function (o) {
        var bk = o.book === "paper" ? "Test" : "Real";
        out.push({ id: "ord|" + o.id, kind: "ord", oid: o.id, price: o.price, cls: (o.side === "LONG" ? "long" : "short") + " ord", drag: true,
          chip: '<span class="tp-c-side">' + bk + " · " + (o.side === "LONG" ? "Купівля" : "Продаж") + " · " + (o.kind === "limit" ? "ліміт" : "стоп") +
            '</span><span class="tp-c-qty">' + (o.margin_usd ? usd(o.margin_usd) : "") + '</span><button type="button" class="tp-c-x" data-tpcancel="' + esc(o.id) + '" title="Скасувати заявку" aria-label="Скасувати заявку">✕</button>' });
        if (o.tp) out.push({ id: "otp|" + o.id, kind: "olvl", oid: o.id, lvl: "tp", price: o.tp, cls: "tp ord", drag: true, chip: '<span class="tp-c-side">TP · заявка</span>' });
        if (o.sl) out.push({ id: "osl|" + o.id, kind: "olvl", oid: o.id, lvl: "sl", price: o.sl, cls: "sl ord", drag: true, chip: '<span class="tp-c-side">SL · заявка</span>' });
      });
    }
    if (TP.open) {
      if (TP.kind !== "market" && TP.price) out.push({ id: "pv|price", kind: "pv", lvl: "price", price: TP.price, cls: (TP.side === "LONG" ? "long" : "short") + " pv", drag: true,
        chip: '<span class="tp-c-side">' + (TP.side === "LONG" ? "Купівля" : "Продаж") + " · " + (TP.kind === "limit" ? "ліміт" : "стоп") + "</span>" });
      if (TP.tpOn && TP.tp) out.push({ id: "pv|tp", kind: "pv", lvl: "tp", price: TP.tp, cls: "tp pv", drag: true, chip: '<span class="tp-c-side">TP</span>' });
      if (TP.slOn && TP.sl) out.push({ id: "pv|sl", kind: "pv", lvl: "sl", price: TP.sl, cls: "sl pv", drag: true, chip: '<span class="tp-c-side">SL</span>' });
    }
    return out;
  }
  function redraw(force) {
    if (!ensure()) return;
    var iw = IW(), sig = (window.VSV_TIME && iw ? window.VSV_TIME.sig(iw) : "") + "|" + (TP.st ? TP.stAt : 0) + "|" + TP.open + "|" + TP.price + "|" + TP.tp + "|" + TP.sl + "|" + TP.tpOn + "|" + TP.slOn + "|" + TP.kind + "|" + TP.side + "|" + lastPx();
    if (!force && sig === lastSig && !drag) return;
    lastSig = sig;
    var ls = drag ? null : lines();
    if (ls) {
      var hh = box.clientHeight, rows = [];
      ls.forEach(function (l) {
        var y = yOf(l.price), pin = "";
        /* 21.12: позиція поза видимою ціною не зникає — притискається до краю зі стрілкою */
        if (y != null && l.pin && (y < 10 || y > hh - 10)) { pin = y < 10 ? " pin-up" : " pin-dn"; y = y < 10 ? 10 : hh - 10; }
        if (y == null || y < -2 || y > hh + 2) return;
        rows.push({ l: l, y: y, pin: pin, cy: y });
      });
      /* 21.12: підписи ліній (позиція, TP, SL, заявки) не налазять один на одного —
         лінія лишається на своїй ціні, а чип зсувається по вертикалі з виноскою. */
      rows.sort(function (a, b) { return a.y - b.y; });
      var CH = 21, prev = -1e9;
      rows.forEach(function (r) { r.cy = Math.max(r.y, prev + CH); prev = r.cy; });
      for (var i = rows.length - 1, nxt = 1e9; i >= 0; i--) {
        var lim = Math.min(hh - 9, nxt - CH);
        if (rows[i].cy > lim) rows[i].cy = Math.max(9, lim);
        nxt = rows[i].cy;
      }
      var html = rows.map(function (r) {
        var l = r.l, dy = r.cy - r.y;
        return '<div class="tp-line ' + l.cls + (l.drag ? " drag" : "") + r.pin + (dy ? " shifted" : "") + '" data-tpl="' + esc(l.id) + '" style="top:' + r.y.toFixed(1) + 'px">' +
          '<div class="tp-chip"' + (dy ? ' style="margin-top:' + dy.toFixed(1) + 'px"' : "") + ">" + l.chip + "</div><span class=\"tp-px\"" + (dy ? ' style="margin-top:' + dy.toFixed(1) + 'px"' : "") + ">" + pfix(l.price) + "</span></div>";
      }).join("");
      if (layer._html !== html) { layer._html = html; layer.innerHTML = html; }
      layer.classList.toggle("panel-open", !!TP.open);
      layer._lines = ls;
    }
  }
  function lineOf(el) { var id = el && el.getAttribute("data-tpl"); return (layer._lines || []).filter(function (l) { return l.id === id; })[0] || null; }
  function onLayerDown(e) {
    var el = e.target.closest(".tp-line.drag"); if (!el || e.target.closest("button")) return;
    var l = lineOf(el); if (!l) return;
    e.preventDefault(); e.stopPropagation();
    var r = box.getBoundingClientRect();
    drag = { l: l, el: el, y0: e.clientY, price: l.price };
    el.classList.add("dragging");
    var mv = function (ev) {
      var y = ev.clientY - r.top, p = pOfY(y); if (!p) return;
      drag.price = p; el.style.top = y.toFixed(1) + "px";
      var px = el.querySelector(".tp-px"); if (px) px.textContent = pfix(p);
    };
    var up = function () {
      document.removeEventListener("pointermove", mv, true); document.removeEventListener("pointerup", up, true);
      var d = drag; drag = null; el.classList.remove("dragging");
      if (d && Math.abs(d.price - d.l.price) > 0) commitDrag(d.l, d.price); else redraw(true);
    };
    document.addEventListener("pointermove", mv, true); document.addEventListener("pointerup", up, true);
  }
  function post(path, body, okMsg) {
    return H().apiPostJ(path, body).then(function (d) {
      if (d && d.ok) { if (okMsg) toast(okMsg); }
      else {
        var rs = (d && (d.reason || d.error)) || "помилка";
        var hr = window.vsvHumanReason ? window.vsvHumanReason(rs) : rs;
        toast(hr !== rs ? hr : "Не прийнято: " + rs, true);
      }
      poll(true); H().refreshUt(); return d;
    }).catch(function () { toast("Немає звʼязку з ботом", true); redraw(true); });
  }
  function commitDrag(l, p) {
    var s = sym();
    if (l.kind === "pv") {
      if (l.lvl === "price") TP.price = p; else TP[l.lvl] = p;
      setVal(l.lvl, pfix(p)); panelLive(); redraw(true); return;
    }
    if (l.kind === "lvl") { var b = { symbol: s, book: l.book }; b[l.lvl] = p; post("/api/me/terminal/levels", b, "Рівень змінено"); return; }
    if (l.kind === "ord") { post("/api/me/terminal/order/modify", { id: l.oid, price: p }, "Заявку переміщено"); return; }
    if (l.kind === "olvl") { var o = { id: l.oid }; o[l.lvl] = p; post("/api/me/terminal/order/modify", o, "Рівень заявки змінено"); }
  }
  function onLayerClick(e) {
    var t = e.target, s = sym();
    var c = t.closest("[data-tpcancel]"); if (c) { e.stopPropagation(); post("/api/me/terminal/order/cancel", { id: c.getAttribute("data-tpcancel") }, "Заявку скасовано"); return; }
    var dl = t.closest("[data-tpdellvl]"); if (dl) { e.stopPropagation(); var b = { symbol: s, book: dl.getAttribute("data-book") }; b[dl.getAttribute("data-tpdellvl")] = 0; post("/api/me/terminal/levels", b, "Рівень знято"); return; }
    var ad = t.closest("[data-tpadd]"); if (ad) {
      e.stopPropagation();
      var bk = ad.getAttribute("data-book"), k = ad.getAttribute("data-tpadd");
      var p = (TP.st.positions || []).filter(function (x) { return x.book === bk; })[0]; if (!p) return;
      /* 21.12: стартова ціна рівня — від входу АЛЕ й від поточної ціни: TP — у бік
         прибутку від кращої з двох, SL — у бік збитку від гіршої (інакше, коли ціна
         вже пройшла «вхід ±1%», рівень опинявся не з того боку і TM відхиляв його). */
      var cur = lastPx() || p.entry, L = p.side === "LONG", up = (k === "tp") === L;
      var base = up ? Math.max(p.entry, cur) : Math.min(p.entry, cur);
      var v = Number((base * (up ? (k === "tp" ? 1.02 : 1.01) : (k === "tp" ? 0.98 : 0.99))).toFixed(dec(p.entry)));
      var bb = { symbol: s, book: bk }; bb[k] = v; post("/api/me/terminal/levels", bb, (k === "tp" ? "Тейк-профіт додано" : "Стоп-лосс додано") + " — перетягніть лінію на потрібну ціну"); return;
    }
    var cp = t.closest("[data-tpcloseps]"); if (cp) { e.stopPropagation(); closeDialog(cp.getAttribute("data-tpcloseps")); }
  }

  /* ── «Закрити позицію» (повністю / частково) ── */
  function closeDialog(bk) {
    var p = ((TP.st && TP.st.positions) || []).filter(function (x) { return x.book === bk; })[0]; if (!p) return;
    if (dlg) dlg.remove();
    var coins = Number(p.coins) || 0;
    dlg = document.createElement("div"); dlg.className = "tp-dlg-ov";
    dlg.innerHTML = '<div class="tp-dlg" role="dialog" aria-modal="true"><div class="tp-dlg-h"><b>Закрити позицію</b><button type="button" class="tp-x" data-dx aria-label="Закрити"><svg aria-hidden="true"><use href="#i-x"/></svg></button></div>' +
      '<div class="tp-dlg-sub">' + esc(sym()) + " · " + (bk === "paper" ? "Test" : "Real") + " · " + (p.side === "LONG" ? "Long" : "Short") + " " + esc(coins.toPrecision(6).replace(/\.?0+$/, "")) + " @ " + esc(pfix(p.entry)) + "</div>" +
      '<label class="tp-sw"><input type="checkbox" data-dpart><span>Часткове закриття</span></label>' +
      '<div class="tp-dlg-part" hidden><span class="tp-in"><input type="text" inputmode="decimal" data-dqty value="' + esc(coins) + '"><small>монет</small></span>' +
      '<div class="tp-dlg-pcts"><button type="button" data-dp="25">25%</button><button type="button" data-dp="50">50%</button><button type="button" data-dp="75">75%</button><button type="button" data-dp="100">100%</button></div></div>' +
      '<div class="tp-err" data-derr hidden></div>' +
      '<div class="tp-dlg-btns"><button type="button" class="tp-dlg-reset" data-dx>Скасувати</button><button type="button" class="tp-dlg-ok" data-dok>Підтвердити</button></div></div>';
    document.body.appendChild(dlg);
    var part = dlg.querySelector("[data-dpart]"), pb = dlg.querySelector(".tp-dlg-part"), q = dlg.querySelector("[data-dqty]");
    var shut = function () { if (dlg) { dlg.remove(); dlg = null; } document.removeEventListener("keydown", key, true); };
    var key = function (e) { if (e.key === "Escape") { e.stopPropagation(); shut(); } else if (e.key === "Enter") { e.preventDefault(); ok(); } };
    var ok = function () {
      var body = { symbol: sym(), book: bk };
      if (part.checked) {
        var v = num(q.value), de = dlg.querySelector("[data-derr]");
        if (!v || v > coins * 1.0001) { de.textContent = "Кількість має бути більше 0 і не більше залишку позиції · " + coins; de.hidden = false; return; }
        body.qty = v;
      } else body.pct = 100;
      shut(); post("/api/me/terminal/close", body, part.checked ? "Позицію закрито частково" : "Позицію закрито");
    };
    part.addEventListener("change", function () { pb.hidden = !part.checked; });
    dlg.addEventListener("mousedown", function (e) { if (e.target === dlg) shut(); });
    dlg.addEventListener("click", function (e) {
      if (e.target.closest("[data-dx]")) shut();
      else if (e.target.closest("[data-dok]")) ok();
      else { var pp = e.target.closest("[data-dp]"); if (pp) q.value = Number((coins * Number(pp.getAttribute("data-dp")) / 100).toPrecision(8)); }
    });
    document.addEventListener("keydown", key, true);
  }

  /* ── цикл ── */
  function frame() {
    try {
      var s = sym(), on = books().length > 0 && !!s;
      if (s !== TP.stSym) { TP.st = null; TP.stSym = s; if (TP.open) closePanel(); }
      wsSet(on ? s : "");
      quickPaint();
      if (on) poll(false);
      redraw(false);
    } catch (e) {}
    if (document.hidden) setTimeout(function () { requestAnimationFrame(frame); }, 1000);
    else requestAnimationFrame(frame);
  }
  window.VSV_TRADE = { open: openPanel, close: closePanel, validate: validate, marginOf: marginOf, hasPos: hasPos,
    books: books, isOpen: function () { return TP.open; }, state: function () { return TP; } };
  if (typeof requestAnimationFrame !== "undefined" && typeof document !== "undefined") requestAnimationFrame(frame);
})();
