// ═══════════════════════════════════════════════════════════════════════
//  chart-pro.js — TradingView-подібні функції для lightweight-charts v4
// ═══════════════════════════════════════════════════════════════════════
(function () {
  "use strict";

  var PRO = {
    type: "candles",
    log: false,
    measure: { on: false, start: null, end: null },
    lastHA: null,
  };

  function fmtBar(v, IW) {
    if (v == null) return "—";
    var d = IW && IW.prec != null ? IW.prec : 4;
    return Number(v).toFixed(d);
  }

  function toHA(data) {
    var out = [], prevO = null, prevC = null;
    for (var i = 0; i < data.length; i++) {
      var d = data[i];
      var c = (d.open + d.high + d.low + d.close) / 4;
      var o = prevO == null ? (d.open + d.close) / 2 : (prevO + prevC) / 2;
      var h = Math.max(d.high, o, c);
      var l = Math.min(d.low, o, c);
      var hb = { time: d.time, open: o, high: h, low: l, close: c };
      if (d.color) { hb.color = d.color; hb.wickColor = d.wickColor || d.color; hb.borderColor = d.borderColor || d.color; }   // 📌 30.12: свічки угоди
      out.push(hb);
      prevO = o; prevC = c;
    }
    return out;
  }

  // ═══════════════════════════════════════════════════════════════════════
  //  ПОЗИЦІЇ (Long/Short Tools)
  // ═══════════════════════════════════════════════════════════════════════
  var posList = [];
  var pendingPos = null;
  var posLayer = null;
  var orderTicket = null;
  var activePosId = null;
  var POS_STORE = "vsv_chart_positions";

  function activePosition() {
    if (!activePosId) return null;
    for (var i = 0; i < posList.length; i++) if (posList[i].id === activePosId) return posList[i];
    return null;
  }
  function orderIcon(id, cls) {
    return '<svg class="' + (cls || "order-ic") + '" aria-hidden="true"><use href="#' + id + '"/></svg>';
  }
  /* 21.12: як у TradingView — відкрите вікно «Ордер» / «Заявка» стоїть праворуч
     на всю висоту графіка, а сам графік стискається вліво (padding .iw-box.dock-r;
     autoSize бібліотеки міряє content-box, тож шкала цін стає лівіше вікна). */
  function dockSync() {
    var b = document.getElementById("iw-box"); if (!b) return;
    var on = !!b.querySelector(".chart-order-ticket:not([hidden]), .tp-panel:not([hidden])");
    if (b.classList.contains("dock-r") === on) return;
    b.classList.toggle("dock-r", on);
    /* бібліотека стежить за border-box контейнера — padding його не змінює, тож
       перезапускаємо autoSize: новий ResizeObserver одразу віддає content-box */
    var IW = window.VSV_HOOK && window.VSV_HOOK.IW, c = IW && IW.chart;
    if (c && c.applyOptions) { try { c.applyOptions({ autoSize: false }); c.applyOptions({ autoSize: true }); } catch (e) {} }
  }
  function dockWatch() {
    var b = document.getElementById("iw-box");
    if (!b || b._dockObs || typeof MutationObserver === "undefined") return;
    b._dockObs = new MutationObserver(dockSync);
    b._dockObs.observe(b, { subtree: true, childList: true, attributes: true, attributeFilter: ["hidden"] });
    dockSync();
  }
  function initOrderTicket() {
    dockWatch();
    var box = document.getElementById("iw-box"); if (!box) return;
    if (orderTicket && orderTicket.isConnected && orderTicket.parentNode === box) return;
    orderTicket = box.querySelector(".chart-order-ticket");
    if (!orderTicket) {
      orderTicket = document.createElement("aside");
      orderTicket.className = "chart-order-ticket";
      orderTicket.hidden = true;
      orderTicket.setAttribute("aria-label", "Панель торгового ордера");
      box.appendChild(orderTicket);
    }
    if (orderTicket._bound) return;
    orderTicket._bound = true;
    orderTicket.innerHTML =
      '<div class="order-ticket-head"><span class="order-ticket-title">' + orderIcon("i-order") + '<span>Ордер</span></span>' +
        '<button type="button" class="order-ticket-close" data-order-close title="Закрити панель" aria-label="Закрити панель">' + orderIcon("i-x") + '</button></div>' +
      '<div class="order-ticket-symbol"><div><small>Інструмент</small><b data-order-symbol>—</b></div><span class="order-side" data-order-side>—</span></div>' +
      '<div class="order-ticket-metrics">' +
        '<div class="order-metric"><span>Entry</span><div class="order-value"><output data-order-entry>—</output></div></div>' +
        '<div class="order-metric target"><label for="order-target-input">Target</label><div class="order-value"><input id="order-target-input" data-order-target type="text" inputmode="decimal" autocomplete="off" spellcheck="false" aria-label="Target" title="Введіть ціну Target і натисніть Enter"><small data-order-target-pct></small></div></div>' +
        '<div class="order-metric stop"><label for="order-stop-input">Stop</label><div class="order-value"><input id="order-stop-input" data-order-stop type="text" inputmode="decimal" autocomplete="off" spellcheck="false" aria-label="Stop" title="Введіть ціну Stop і натисніть Enter"><small data-order-stop-pct></small></div></div>' +
        '<div class="order-metric rr"><span>R:R</span><div class="order-value"><output data-order-rr>—</output></div></div>' +
      '</div>' +
      '<div class="order-level-error" data-order-level-error role="status" aria-live="polite" hidden></div>' +
      '<label class="order-label-toggle" title="Показувати або сховати підписи Entry, Target і Stop на об’єкті"><input type="checkbox" data-order-labels><span class="order-check" aria-hidden="true">' + orderIcon("i-check") + '</span><span>Показувати підпис</span></label>' +
      '<div class="order-ticket-note">Target і Stop змінюються вручну або перетягуванням. Вхід — за поточною ціною, SL / TP — з об’єкта.</div>' +
      '<div class="order-ticket-actions" data-order-actions></div>';
    function clearLevelError(input) {
      if (input) { input.classList.remove("invalid"); input.removeAttribute("aria-invalid"); }
      var err = orderTicket.querySelector("[data-order-level-error]");
      if (err) { err.hidden = true; err.textContent = ""; }
    }
    function showLevelError(input, message) {
      if (input) { input.classList.add("invalid"); input.setAttribute("aria-invalid", "true"); }
      var err = orderTicket.querySelector("[data-order-level-error]");
      if (err) { err.textContent = message; err.hidden = false; }
    }
    function commitOrderLevel(input) {
      var kind = input && input.getAttribute("data-order-target") !== null ? "target" : input && input.getAttribute("data-order-stop") !== null ? "stop" : "";
      var pos = activePosition(), IW = window.VSV_HOOK && window.VSV_HOOK.IW;
      if (!kind || !pos || !IW) return;
      var value = Number(String(input.value || "").trim().replace(/\s/g, "").replace(",", "."));
      var name = kind === "target" ? "Target" : "Stop";
      if (!(value > 0) || !isFinite(value)) { showLevelError(input, name + ": введіть додатне число."); return; }
      var valid = pos.type === "short"
        ? (kind === "target" ? value < pos.entry : value > pos.entry)
        : (kind === "target" ? value > pos.entry : value < pos.entry);
      if (!valid) {
        var side = pos.type === "short" ? "SHORT" : "LONG";
        var relation = (pos.type === "short") === (kind === "target") ? "нижче" : "вище";
        showLevelError(input, "Для " + side + " " + name + " має бути " + relation + " Entry (" + fmtBar(pos.entry, IW) + ").");
        return;
      }
      pos[kind] = value;
      clearLevelError(input);
      input.value = fmtBar(value, IW);
      renderPositions(IW);
      savePositions();
    }
    orderTicket.addEventListener("pointerdown", function (e) { e.stopPropagation(); });
    orderTicket.addEventListener("dblclick", function (e) { e.stopPropagation(); });
    orderTicket.addEventListener("change", function (e) {
      var input = e.target && e.target.closest ? e.target.closest("[data-order-target],[data-order-stop]") : null;
      if (input) { commitOrderLevel(input); return; }
      var labels = e.target && e.target.closest ? e.target.closest("[data-order-labels]") : null;
      if (!labels) return;
      var pos = activePosition(), IW = window.VSV_HOOK && window.VSV_HOOK.IW;
      if (!pos || !IW) return;
      pos.style = Object.assign({}, pos.style || {}, { showLabels: labels.checked });
      savePositions();
      renderPositions(IW);
    });
    orderTicket.addEventListener("keydown", function (e) {
      var input = e.target && e.target.closest ? e.target.closest("[data-order-target],[data-order-stop]") : null;
      if (!input) return;
      if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); commitOrderLevel(input); }
      else if (e.key === "Escape") {
        e.preventDefault(); e.stopPropagation();
        var pos = activePosition(), IW = window.VSV_HOOK && window.VSV_HOOK.IW;
        var kind = input.hasAttribute("data-order-target") ? "target" : "stop";
        clearLevelError(input);
        if (pos && IW) input.value = fmtBar(pos[kind], IW);
        input.blur();
        orderTicketPaint(IW);
      }
    });
    orderTicket.addEventListener("click", function (e) {
      var close = e.target && e.target.closest ? e.target.closest("[data-order-close]") : null;
      if (close) { e.preventDefault(); e.stopPropagation(); closeOrderTicket(); return; }
      var b = e.target && e.target.closest ? e.target.closest("[data-posopen]") : null;
      if (!b || b.disabled) return;
      e.preventDefault(); e.stopPropagation();
      var pos = activePosition(), H = window.VSV_HOOK;
      if (pos && H && H.termOpen) H.termOpen(pos, b.getAttribute("data-posopen"));
    });
    if (!PRO.orderKeyBound) {
      PRO.orderKeyBound = true;
      document.addEventListener("keydown", function (e) {
        if (e.key === "Escape" && orderTicket && !orderTicket.hidden && !document.querySelector(".vsv-ask")) closeOrderTicket();
      });
    }
  }
  function closeOrderTicket() {
    activePosId = null;
    posList.forEach(function (p) { if (p.dom && p.dom.wrap) p.dom.wrap.classList.remove("is-active"); });
    if (orderTicket) {
      orderTicket.hidden = true;
      orderTicket._posId = null;
      orderTicket.querySelectorAll("[data-order-target],[data-order-stop]").forEach(function (el) { el.classList.remove("invalid"); el.removeAttribute("aria-invalid"); });
      var err = orderTicket.querySelector("[data-order-level-error]"); if (err) { err.hidden = true; err.textContent = ""; }
    }
  }
  function selectPosition(pos) {
    if (!pos) { closeOrderTicket(); return; }
    activePosId = pos.id;
    posList.forEach(function (p) { if (p.dom && p.dom.wrap) p.dom.wrap.classList.toggle("is-active", p.id === pos.id); });
    /* 24.12: об'єкт Long / Short відпрацьовує ТОЙ САМИЙ алгоритм, що кнопки SELL / BUY —
       панель заявки з рівнями об'єкта (TP = Ціль, SL = Стоп). Угода по монеті вже
       відкрита → вікна відкриття не показуємо. Старе вікно «Ордер» лишилось лише
       для профілю без торгових книг (редагування самого об'єкта). */
    var VT = window.VSV_TRADE;
    if (VT && VT.open && VT.books && VT.books().length) {
      if (activePosId === pos.id && VT.isOpen && VT.isOpen()) return;   // перетягування — вікно вже відкрите
      closeOrderTicket(); activePosId = pos.id;
      posList.forEach(function (p) { if (p.dom && p.dom.wrap) p.dom.wrap.classList.toggle("is-active", p.id === pos.id); });
      VT.open(pos.type === "short" ? "SHORT" : "LONG", { tp: pos.target, sl: pos.stop, posId: pos.tag ? null : pos.id });
      return;
    }
    if (VT && VT.close) VT.close();   // 21.12: одне вікно праворуч
    initOrderTicket();
    orderTicketPaint(window.VSV_HOOK && window.VSV_HOOK.IW);
  }
  function orderTicketPaint(IW) {
    initOrderTicket(); if (!orderTicket) return;
    var pos = activePosition(), cs = IW && (IW.view || IW.sel);
    if (!pos || !IW || (pos.symbol && cs && pos.symbol !== cs) || !posTfVisible(pos, IW.tf)) {
      orderTicket.hidden = true; return;
    }
    orderTicket.hidden = false;
    if (orderTicket._posId !== pos.id) {
      orderTicket._posId = pos.id;
      orderTicket.querySelectorAll("[data-order-target],[data-order-stop]").forEach(function (el) { el.classList.remove("invalid"); el.removeAttribute("aria-invalid"); });
      var levelError = orderTicket.querySelector("[data-order-level-error]"); if (levelError) { levelError.hidden = true; levelError.textContent = ""; }
    }
    orderTicket.classList.toggle("is-short", pos.type === "short");
    orderTicket.classList.toggle("is-long", pos.type !== "short");
    var set = function (name, value) { var el = orderTicket.querySelector("[data-order-" + name + "]"); if (el) el.textContent = value; };
    var setInput = function (name, value) {
      var el = orderTicket.querySelector("[data-order-" + name + "]");
      if (el && document.activeElement !== el && el.getAttribute("aria-invalid") !== "true") el.value = value;
    };
    var targetPct = Math.abs((pos.target - pos.entry) / pos.entry) * 100;
    var stopPct = Math.abs((pos.stop - pos.entry) / pos.entry) * 100;
    var rr = targetPct / (stopPct || 1);
    set("symbol", String(pos.symbol || cs || "—").toUpperCase());
    set("side", pos.type === "short" ? "SHORT" : "LONG");
    set("entry", fmtBar(pos.entry, IW));
    setInput("target", fmtBar(pos.target, IW));
    setInput("stop", fmtBar(pos.stop, IW));
    set("target-pct", targetPct.toFixed(2) + "%");
    set("stop-pct", stopPct.toFixed(2) + "%");
    set("rr", rr.toFixed(2));
    var labels = orderTicket.querySelector("[data-order-labels]");
    if (labels) labels.checked = !!(pos.style && pos.style.showLabels === true);
    var H = window.VSV_HOOK, T = H && H.term ? H.term() : null;
    var bks = ((T && T.books) || []).filter(function (b) { return b === "paper" || b === "real"; });
    var sig = bks.join(",") + "|" + (pos.opened || "");
    var actions = orderTicket.querySelector("[data-order-actions]");
    if (actions && actions._sig !== sig) {
      actions._sig = sig;
      actions.innerHTML = ["paper", "real"].map(function (b) {
        var available = bks.indexOf(b) >= 0;
        var done = pos.opened && pos.opened.indexOf(b) >= 0;
        var label = b === "paper" ? "Test" : "Real";
        var tip = done ? label + " угоду вже відкрито" : (!available ?
          (b === "paper" ? "Тестовий рахунок недоступний для цього профілю" : "Реальний рахунок недоступний. Активуйте його, щоб відкривати угоди") :
          (b === "paper" ? "Відкрити тестову угоду" : "Відкрити реальну угоду"));
        var disabled = !available || done;
        return '<button type="button" class="order-action ' + b + (done ? " done" : "") + (!available ? " unavailable" : "") + '" data-posopen="' + b + '" title="' + tip + '"' + (disabled ? " disabled" : "") + '>' +
          orderIcon(done ? "i-check" : b === "paper" ? "i-flask" : "i-wallet") + '<span>' + (done ? "Відкрито" : label) + '</span></button>';
      }).join("");
    }
  }

  /* 23.12: тумблер «Показувати підпис» об'єкта Long / Short — тепер і у вікні «Заявка» */
  function posLabels(id) {
    var p = posList.filter(function (x) { return x.id === id; })[0];
    return p ? !!(p.style && p.style.showLabels === true) : null;
  }
  function posLabelsSet(id, on) {
    var p = posList.filter(function (x) { return x.id === id; })[0]; if (!p) return false;
    p.style = Object.assign({}, p.style || {}, { showLabels: !!on });
    savePositions();
    var IW = window.VSV_HOOK && window.VSV_HOOK.IW; if (IW) renderPositions(IW);
    return true;
  }
  function savePositions() {
    try {
      var rows = posList.filter(function (p) { return !p.tag; }).map(function (p) {
        return { id: p.id, type: p.type, entry: p.entry, target: p.target, stop: p.stop, time: p.time, time2: p.time2, symbol: p.symbol, style: p.style || null, visibility: p.visibility || null };
      });
      localStorage.setItem(POS_STORE, JSON.stringify(rows));
    } catch (e) {}
  }
  function restorePositions() {
    var rows = []; try { rows = JSON.parse(localStorage.getItem(POS_STORE) || "[]") || []; } catch (e) {}
    if (!Array.isArray(rows)) return;
    rows.slice(0, 100).forEach(function (p) {
      if (!p || (p.type !== "long" && p.type !== "short") || !p.symbol || !(Number(p.entry) > 0) || !(Number(p.time) > 0)) return;
      addPos(p.type, Number(p.entry), 0, { id: p.id, target: Number(p.target) > 0 ? Number(p.target) : null, stop: Number(p.stop) > 0 ? Number(p.stop) : null, time: Number(p.time), time2: Number(p.time2) > 0 ? Number(p.time2) : null, symbol: p.symbol, style: p.style || null, visibility: p.visibility || null, restored: true });
    });
  }

  function initPosLayer() {
    if (posLayer) return;
    var box = document.getElementById("iw-box");
    if (!box) return;
    posLayer = document.createElement("div");
    posLayer.className = "pos-layer";
    box.appendChild(posLayer);
  }

  function addPos(type, entryPrice, clickX, opt) {
    var IW = window.VSV_HOOK && window.VSV_HOOK.IW;
    if (!IW) return;
    initPosLayer(); if (!posLayer) return;
    opt = opt || null;
    var time = opt && opt.time != null ? opt.time : (window.VSV_TIME ? window.VSV_TIME.at(IW, clickX) : null);
    if (time == null) time = IW.chart.timeScale().coordinateToTime(clickX);
    if (time === null) {
      var oc = IW.coin && IW.coin.ohlc;
      if (!oc || !oc.length) return;
      time = oc[oc.length - 1].time;
    }

    var id = opt && opt.id ? String(opt.id) : "pos_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 7);
    var wrap = document.createElement("div");
    wrap.className = "pos-wrap";
    wrap.innerHTML = 
      '<div class="pos-box profit"></div>' +
      '<div class="pos-box loss"></div>' +
      '<div class="pos-line entry"><div class="pos-label">Відкр. поз.</div></div>' +
      '<div class="pos-line profit"><div class="pos-label">Ціль</div></div>' +
      '<div class="pos-line loss"><div class="pos-label">Стоп</div></div>' +
      '<div class="pos-line tp1" style="display:none"><div class="pos-label">TP-1</div></div>' +
      '<div class="pos-resize" title="Змінити ширину"></div>' +
      '<div class="pos-resize pos-resize-l" title="Змінити ширину"></div>' +
      '<button class="pos-del" title="Видалити">×</button>' +
      '<div class="pos-warn" style="display:none"></div>';
    
    posLayer.appendChild(wrap);
    if (opt && opt.tag === "trade") wrap.classList.add("pos-trade");   // 📌 30.12: угода — лише перегляд

    var tpPct = type === "long" ? 0.05 : -0.05;
    var slPct = type === "long" ? -0.02 : 0.02;

    var pos = {
      id: id,
      type: type,
      entry: entryPrice,
      target: opt && opt.target != null ? opt.target : entryPrice * (1 + tpPct),
      stop: opt && opt.stop != null ? opt.stop : entryPrice * (1 + slPct),
      time: time,
      symbol: (opt && opt.symbol) || IW.view || IW.sel || null,
      tag: opt && opt.tag || null,
      style: opt && opt.style ? opt.style : null,
      visibility: opt && opt.visibility ? opt.visibility : null,
      tp1: opt && opt.tp1 != null ? Number(opt.tp1) : null,          // 📌 30.12: рівень TP-1 угоди
      names: opt && opt.names ? opt.names : null,
      noStop: !!(opt && opt.noStop), noTarget: !!(opt && opt.noTarget),
      time2: opt && opt.time2 != null ? opt.time2 : posTimeAt(IW, (window.VSV_TIME ? window.VSV_TIME.x(IW, time) : clickX) + 250),
      dom: {
        wrap: wrap,
        boxProfit: wrap.querySelector(".profit.pos-box"),
        boxLoss: wrap.querySelector(".loss.pos-box"),
        lineEntry: wrap.querySelector(".pos-line.entry"),
        lineTarget: wrap.querySelector(".pos-line.profit"),
        lineStop: wrap.querySelector(".pos-line.loss"),
        lineTp1: wrap.querySelector(".pos-line.tp1"),
        labelEntry: wrap.querySelector(".pos-line.entry .pos-label"),
        labelTarget: wrap.querySelector(".pos-line.profit .pos-label"),
        labelStop: wrap.querySelector(".pos-line.loss .pos-label"),
        resizeHandle: wrap.querySelector(".pos-resize:not(.pos-resize-l)"),
        resizeLeft: wrap.querySelector(".pos-resize-l"),
        delBtn: wrap.querySelector(".pos-del"),
        warn: wrap.querySelector(".pos-warn")
      }
    };
    /* 16.12: попередження (напр. «проти тренду») — над об'єктом, не в центрі */
    if (opt && opt.warn && pos.dom.warn) {
      pos.warn = String(opt.warn);
      pos.dom.warn.innerHTML = '<svg class="pos-warn-ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.5 15 14.5H1z"/><path d="M8 6v4.2M8 12.2v.3" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/></svg><span></span>';
      pos.dom.warn.querySelector("span").textContent = pos.warn;
      pos.dom.warn.style.display = "";
    }

    /* Жест завжди рахується від початкових time/price anchors, а не від
       попереднього pointermove. Тому autoscale між подіями не накопичує похибку. */
    setupDrag(pos.dom.lineTarget, function(dy, dx, start) {
      if (start) pos._drag = { target: pos.target };
      var o = pos._drag, y = IW.series.priceToCoordinate(o.target);
      y = posClampY(type, "target", IW.series.priceToCoordinate(pos.entry), y + dy);
      var pr = IW.series.coordinateToPrice(y); if (pr != null) pos.target = pr;
    }, function () { restorePosDrag(pos); });

    setupDrag(pos.dom.lineStop, function(dy, dx, start) {
      if (start) pos._drag = { stop: pos.stop };
      var o = pos._drag, y = IW.series.priceToCoordinate(o.stop);
      y = posClampY(type, "stop", IW.series.priceToCoordinate(pos.entry), y + dy);
      var pr = IW.series.coordinateToPrice(y); if (pr != null) pos.stop = pr;
    }, function () { restorePosDrag(pos); });

    /* Entry переміщує весь інструмент і по ціні, і по часу — як корпус
       Long/Short Position у TradingView. Ручки країв змінюють лише свій час. */
    setupDrag(pos.dom.lineEntry, function(dy, dx, start) {
      if (start) pos._drag = { entry: pos.entry, target: pos.target, stop: pos.stop, time: pos.time, time2: pos.time2 };
      var o = pos._drag;
      var yEntry = IW.series.priceToCoordinate(o.entry) + dy;
      var yTgt = IW.series.priceToCoordinate(o.target) + dy;
      var yStop = IW.series.priceToCoordinate(o.stop) + dy;
      var pe = IW.series.coordinateToPrice(yEntry), pt = IW.series.coordinateToPrice(yTgt), ps = IW.series.coordinateToPrice(yStop);
      if (pe != null && pt != null && ps != null) { pos.entry = pe; pos.target = pt; pos.stop = ps; }
      if (dx) {
        var x1 = posX(IW, o.time), x2 = posX(IW, o.time2), t1 = x1 == null ? null : posTimeAt(IW, x1 + dx), t2 = x2 == null ? null : posTimeAt(IW, x2 + dx);
        if (t1 != null && t2 != null) { pos.time = t1; pos.time2 = t2; }
      }
    }, function () { restorePosDrag(pos); });

    setupDragX(pos.dom.resizeHandle, function(dx, start) {
      if (start) pos._drag = { time: pos.time, time2: pos.time2 };
      var o = pos._drag, x0 = posX(IW, o.time), x2 = posX(IW, o.time2);
      if (x0 == null || x2 == null) return;
      var nx = Math.max(x0 + posMinWidth(pos), x2 + dx);
      var t = posTimeAt(IW, nx); if (t != null) pos.time2 = t;
    }, function () { restorePosDrag(pos); });

    setupDragX(pos.dom.resizeLeft, function(dx, start) {
      if (start) pos._drag = { time: pos.time, time2: pos.time2 };
      var o = pos._drag, x0 = posX(IW, o.time), x2 = posX(IW, o.time2);
      if (x0 == null || x2 == null) return;
      var nx = Math.min(x2 - posMinWidth(pos), x0 + dx);
      var t = posTimeAt(IW, nx); if (t != null) pos.time = t;
    }, function () { restorePosDrag(pos); });

    pos.dom.delBtn.addEventListener("pointerdown", function(e) {
      e.stopPropagation();
      removePos(pos);
    });
    /* Вибір позиції відкриває окремий order ticket. Capture потрібен тому,
       що drag-лінії зупиняють подію раніше за bubbling до контейнера. */
    wrap.addEventListener("pointerdown", function(e) {
      if (e.target && e.target.closest && e.target.closest(".pos-del")) return;
      if (pos.tag === "trade") return;   // 📌 30.12: угода з історії — вікно відкриття не відкриваємо
      selectPosition(pos);
    }, true);

    wrap.addEventListener("dblclick", function(e) {
      if (pos.tag || !window.VSV_TOOLS || !window.VSV_TOOLS.openPositionSettings) return;
      e.preventDefault(); e.stopPropagation();
      window.VSV_TOOLS.openPositionSettings(pos, {
        save: savePositions,
        render: function() { var cur = window.VSV_HOOK && window.VSV_HOOK.IW; if (cur) renderPositions(cur); }
      });
    });

    posList.push(pos);
    renderPositions(IW);
    if (!opt || (!opt.restored && !opt.tag)) selectPosition(pos);   // 24.12: об'єкт карти (QM / Funding) вікно сам не відкриває
    if (!opt || (!opt.tag && !opt.restored)) savePositions();
    return pos;
  }
  /* 🔱 07.12: позиція з готовими рівнями (дорожня карта сетапу QM) і її прибирання за тегом. */
  function placePos(o) {
    if (!o || !o.entry) return null;
    return addPos(o.type === "long" ? "long" : "short", o.entry, 0, o);
  }
  function removeTag(tag) {
    posList.filter(function (p) { return p.tag === tag; }).forEach(removePos);
  }

  /* ЧИСТА (02.12): нова Y лінії Цілі / Стопу — не ближче за POS_GAP_PX до входу
     і лише зі «свого» боку (LONG: ціль вище, стоп нижче; SHORT — навпаки). */
  var POS_GAP_PX = 22;
  function posClampY(type, kind, yEntry, y) {
    if (yEntry == null || y == null) return y;
    var up = (type === "long") === (kind === "target");   // лінія має бути ВИЩЕ входу
    return up ? Math.min(y, yEntry - POS_GAP_PX) : Math.max(y, yEntry + POS_GAP_PX);
  }
  function posX(IW, t) {
    if (t == null) return null;
    return window.VSV_TIME ? window.VSV_TIME.x(IW, t) : IW.chart.timeScale().timeToCoordinate(t);
  }
  function posTimeAt(IW, px) {
    return window.VSV_TIME ? window.VSV_TIME.at(IW, px) : IW.chart.timeScale().coordinateToTime(px);
  }
  /* ЧИСТА (02.12): ширина позиції в px з двох моментів часу; старі записи без time2 — px-ширина. */
  function posWidthPx(x1, x2, legacyW) {
    if (x1 != null && x2 != null) return Math.max(2, x2 - x1);
    return legacyW || 250;
  }
  function posMinWidth(pos) {
    var w = 0;
    ["labelEntry", "labelTarget", "labelStop"].forEach(function (k) { var el = pos.dom[k]; if (el) w = Math.max(w, el.offsetWidth || 0); });
    return Math.max(60, w + 34);   // + відступ підпису і кнопка ×
  }

  function removePos(pos) {
    pos.dom.wrap.remove();
    posList = posList.filter(function(p) { return p.id !== pos.id; });
    if (activePosId === pos.id) closeOrderTicket();
    savePositions();
  }

  function restorePosDrag(pos) {
    if (!pos || !pos._drag) return;
    Object.keys(pos._drag).forEach(function (k) { pos[k] = pos._drag[k]; });
  }

  function setupDrag(el, onMove, onCancel) {
    var drag = null;
    function finish(e, cancel) {
      if (!drag) return;
      drag = null;
      try { el.releasePointerCapture(e.pointerId); } catch (x) {}
      /* pointercancel — скасування жесту браузером/системою, а не підтвердження
         зміни. Повертаємо саме початкові time/price anchors цього жесту. */
      if (cancel && onCancel) onCancel();
      var IW = window.VSV_HOOK && window.VSV_HOOK.IW;
      if (IW) renderPositions(IW);
      savePositions();
    }
    el.addEventListener("pointerdown", function(e) {
      if (e.button !== 0) return;
      drag = { x: e.clientX, y: e.clientY, id: e.pointerId };
      try { el.setPointerCapture(e.pointerId); } catch (x) {}
      onMove(0, 0, true);
      e.preventDefault(); e.stopPropagation();
    });
    el.addEventListener("pointermove", function(e) {
      if (!drag || e.pointerId !== drag.id) return;
      onMove(e.clientY - drag.y, e.clientX - drag.x, false);
      var IW = window.VSV_HOOK && window.VSV_HOOK.IW;
      if (IW) renderPositions(IW);
      e.preventDefault();
    });
    el.addEventListener("pointerup", function(e) { finish(e, false); });
    el.addEventListener("pointercancel", function(e) { finish(e, true); });
  }

  function setupDragX(el, onMove, onCancel) {
    setupDrag(el, function(dy, dx, start) { onMove(dx, start); }, onCancel);
  }

  function posTfVisible(pos, tf) {
    var v = pos.visibility; if (!v || v.all) return true;
    var s = String(tf || "1h"), g = /s$/i.test(s) ? "seconds" : /m$/.test(s) ? "minutes" : /h$/i.test(s) ? "hours" : /d$/i.test(s) ? "days" : /w$/i.test(s) ? "weeks" : /M$/.test(s) ? "months" : "minutes";
    return v[g] === true;
  }

  function renderPositions(IW) {
    if (!IW || !IW.chart || !IW.series) return;
    var ts = IW.chart.timeScale();

    posList.forEach(function(pos) {
      var cs = IW.view || IW.sel;
      if (pos.symbol && cs && pos.symbol !== cs) { pos.dom.wrap.style.display = "none"; return; }
      if (!posTfVisible(pos, IW.tf)) { pos.dom.wrap.style.display = "none"; return; }
      var x1 = posX(IW, pos.time), x2 = posX(IW, pos.time2);
      /* Поза видимим часовим діапазоном об’єкт не перестрибує на край:
         координати лишаються своїми, а контейнер робить звичайний clipping. */
      if (x1 == null || x2 == null) { pos.dom.wrap.style.display = "none"; return; }
      
      var yEntry = IW.series.priceToCoordinate(pos.entry);
      var yTarget = IW.series.priceToCoordinate(pos.target);
      var yStop = IW.series.priceToCoordinate(pos.stop);

      if (yEntry === null || yTarget === null || yStop === null) {
        pos.dom.wrap.style.display = "none";
        return;
      }
      pos.dom.wrap.style.display = "block";
      var ps = pos.style || {}, wrap = pos.dom.wrap, pc = /^#[0-9a-fA-F]{6}$/.test(ps.profitColor || "") ? ps.profitColor : "", lc = /^#[0-9a-fA-F]{6}$/.test(ps.lossColor || "") ? ps.lossColor : "", ec = /^#[0-9a-fA-F]{6}$/.test(ps.entryColor || "") ? ps.entryColor : "";
      [["--pos-profit", pc], ["--pos-loss", lc], ["--pos-entry", ec]].forEach(function(v) { if (v[1]) wrap.style.setProperty(v[0], v[1]); else wrap.style.removeProperty(v[0]); });
      wrap.style.setProperty("--pos-fill", (isFinite(Number(ps.fillOpacity)) ? Math.max(0, Math.min(1, Number(ps.fillOpacity))) * 100 : 10) + "%");
      wrap.style.setProperty("--pos-line-w", (isFinite(Number(ps.lineWidth)) ? Math.max(1, Math.min(5, Number(ps.lineWidth))) : 1) + "px");
      wrap.style.setProperty("--pos-font", (isFinite(Number(ps.fontSize)) ? Math.max(8, Math.min(18, Number(ps.fontSize))) : 9) + "px");
      wrap.classList.toggle("pos-labels-off", ps.showLabels !== true);

      // Динамічний розрахунок розмірів контейнера позиції
      var pTop = Math.min(yEntry, yTarget, yStop);
      var pBottom = Math.max(yEntry, yTarget, yStop);
      var pHeightTotal = Math.max(10, pBottom - pTop);

      pos.dom.wrap.style.left = x1 + "px";
      pos.dom.wrap.style.top = pTop + "px";
      if (pos.time2 == null && pos.width) { pos.time2 = posTimeAt(IW, x1 + pos.width); }
      var w = posWidthPx(x1, x2, pos.width);
      pos.dom.wrap.style.width = w + "px";
      pos.dom.wrap.classList.toggle("pos-narrow", w < posMinWidth(pos));
      pos.dom.wrap.style.height = pHeightTotal + "px";

      // Блок прибутку (відносно контейнера)
      var pTopProfit = Math.min(yEntry, yTarget);
      var pHeightProfit = Math.abs(yEntry - yTarget);
      pos.dom.boxProfit.style.top = (pTopProfit - pTop) + "px";
      pos.dom.boxProfit.style.height = pHeightProfit + "px";
      pos.dom.boxProfit.style.left = "0px";
      pos.dom.boxProfit.style.width = "100%";

      // Блок збитку (відносно контейнера)
      var lTop = Math.min(yEntry, yStop);
      var lHeight = Math.abs(yEntry - yStop);
      pos.dom.boxLoss.style.top = (lTop - pTop) + "px";
      pos.dom.boxLoss.style.height = lHeight + "px";
      pos.dom.boxLoss.style.left = "0px";
      pos.dom.boxLoss.style.width = "100%";

      // Лінії (відносно контейнера)
      pos.dom.lineEntry.style.top = (yEntry - pTop) + "px";
      pos.dom.lineTarget.style.top = (yTarget - pTop) + "px";
      pos.dom.lineStop.style.top = (yStop - pTop) + "px";

      var isLong = pos.type === "long";
      var targetPct = Math.abs((pos.target - pos.entry) / pos.entry) * 100;
      var stopPct = Math.abs((pos.stop - pos.entry) / pos.entry) * 100;
      var rr = targetPct / (stopPct || 1);

      pos.dom.labelEntry.innerHTML = "Відкр. поз: " + fmtBar(pos.entry, IW) + 
        '<br><span style="font-size:10px;opacity:0.8">Ризик/Прибуток: ' + rr.toFixed(2) + '</span>';
      
      pos.dom.labelTarget.innerHTML = "Ціль: " + fmtBar(pos.target, IW) + " (" + targetPct.toFixed(2) + "%)";
      pos.dom.labelStop.innerHTML = "Стоп: " + fmtBar(pos.stop, IW) + " (" + stopPct.toFixed(2) + "%)";
      /* 📌 30.12: об'єкт угоди — назви рівнів угоди, TP-1 (рівня немає — не малюємо) */
      if (pos.names) {
        var nm = pos.names;
        pos.dom.labelEntry.innerHTML = '<span>' + (nm.entry || "Вхід") + '</span>: ' + fmtBar(pos.entry, IW) +
          (pos.noStop || pos.noTarget ? "" : '<br><span style="font-size:10px;opacity:0.8">Ризик/Прибуток: ' + rr.toFixed(2) + '</span>');
        pos.dom.labelTarget.innerHTML = pos.noTarget ? "" :
          '<span>' + (nm.target || "TP") + '</span>: ' + fmtBar(pos.target, IW) + " (" + targetPct.toFixed(2) + "%)";
        pos.dom.labelStop.innerHTML = pos.noStop ? "" :
          '<span>' + (nm.stop || "SL") + '</span>: ' + fmtBar(pos.stop, IW) + " (" + stopPct.toFixed(2) + "%)";
      }
      /* 30.12: рівня угоди не було → ні лінії, ні зони, ні підпису */
      pos.dom.lineTarget.style.display = pos.noTarget ? "none" : "";
      pos.dom.boxProfit.style.display = pos.noTarget ? "none" : "";
      pos.dom.lineStop.style.display = pos.noStop ? "none" : "";
      pos.dom.boxLoss.style.display = pos.noStop ? "none" : "";
      if (pos.dom.lineTp1) {
        var yT1 = pos.tp1 != null ? IW.series.priceToCoordinate(pos.tp1) : null;
        if (yT1 == null) pos.dom.lineTp1.style.display = "none";
        else {
          pos.dom.lineTp1.style.display = "";
          pos.dom.lineTp1.style.top = (yT1 - pTop) + "px";
          var t1Pct = Math.abs((pos.tp1 - pos.entry) / pos.entry) * 100;
          pos.dom.lineTp1.querySelector(".pos-label").innerHTML = "TP-1: " + fmtBar(pos.tp1, IW) + " (" + t1Pct.toFixed(2) + "%)";
        }
      }
      /* попередження — над об'єктом; немає місця зверху → під ним */
      if (pos.dom.warn) pos.dom.warn.classList.toggle("below", pTop < 34);
    });
    orderTicketPaint(IW);
  }

  function posOpenRefresh() { orderTicketPaint(window.VSV_HOOK && window.VSV_HOOK.IW); }

  function attach(IW) {
    if (!IW || !IW.chart || !IW.series) return;
    var box = document.getElementById("iw-box");
    if (!box) return;
    if (PRO.subs) PRO.subs.forEach(function (u) { try { u(); } catch (e) {} });
    PRO.subs = [];

    // Повторний attach (перестворення графіка, зміна теми): прибираємо старі
    // оверлеї, щоб не накопичувались дублікати, і дозволяємо переприв'язку лінійки.
    box.querySelectorAll(".tv-pro").forEach(function (el) { el.remove(); });
    PRO.measure.on = false; PRO.measure.start = null; PRO.measure.end = null;
    PRO.measure.finished = false; PRO.measure.dragging = false; PRO.measureSym = null;

    initPosLayer();
    initOrderTicket();
    if (!PRO.restored) { PRO.restored = true; restorePositions(); }
    var ov = document.createElement("div");
    ov.className = "tv-pro tv-measure-overlay";
    box.appendChild(ov);

    var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "tv-pro tv-measure");
    box.appendChild(svg);

    var bars = document.createElement("div");
    bars.className = "tv-pro tv-bars";
    bars.id = "tv-bars";
    box.appendChild(bars);

    var onLegendCross = function (param) {
      if (!param || !param.time) { renderLegendLast(IW); return; }
      var data = param.seriesData && param.seriesData.get(IW.series);
      if (!data || data.open == null) renderLegendLast(IW);
      else renderLegend(IW, data, param.time);
    };
    IW.chart.subscribeCrosshairMove(onLegendCross);
    PRO.subs.push(function () { IW.chart.unsubscribeCrosshairMove(onLegendCross); });

    var onRange = function (r) {
      var el = document.getElementById("tv-bars");
      if (el && r) el.textContent = "📊 " + Math.round(r.to - r.from) + " бар";
      renderPositions(IW);
    };
    IW.chart.timeScale().subscribeVisibleLogicalRangeChange(onRange);
    PRO.subs.push(function () { IW.chart.timeScale().unsubscribeVisibleLogicalRangeChange(onRange); });

    var onPosCross = function() { if (posList.length) renderPositions(IW); };
    IW.chart.subscribeCrosshairMove(onPosCross);
    PRO.subs.push(function () { IW.chart.unsubscribeCrosshairMove(onPosCross); });

    /* 02.12: щокадрова звірка шкал — позиції йдуть за графіком при колесі над
       шкалою цін, автомасштабі, вертикальному перетягуванні (подій на це немає). */
    if (!PRO.posWatch) {
      PRO.posWatch = true;
      (function tick() {
        requestAnimationFrame(tick);
        if (document.hidden || !posList.length) return;
        var iw = window.VSV_HOOK && window.VSV_HOOK.IW;
        if (!iw || !window.VSV_TIME || !window.VSV_TIME.sig) return;
        var sgn = window.VSV_TIME.sig(iw);
        if (sgn !== PRO.posSig) { PRO.posSig = sgn; renderPositions(iw); }
      })();
    }

    if (!IW.series.__proWrapped) {
      var origSetData = IW.series.setData.bind(IW.series);
      var origUpdate = IW.series.update.bind(IW.series);
      IW.series.setData = function (data) {
        if (PRO.type === "ha") {
          var ha = toHA(data || []);
          PRO.lastHA = ha.length ? ha[ha.length - 1] : null;
          PRO.prevHA = ha.length > 1 ? ha[ha.length - 2] : null;
          return origSetData(ha);
        }
        PRO.lastHA = null;
        return origSetData(data || []);
      };
      IW.series.update = function (bar) {
        if (PRO.type === "ha" && bar) {
          /* 15.11: жива свічка оновлює ТОЙ САМИЙ бар щосекунди — база HA
             лишається попереднім баром, а не поточним (інакше «пливе»). */
          var same = PRO.lastHA && PRO.lastHA.time === bar.time;
          var base = same ? PRO.prevHA : PRO.lastHA;
          var prevO = base && base.open, prevC = base && base.close;
          var c = (bar.open + bar.high + bar.low + bar.close) / 4;
          var o = prevO == null ? (bar.open + bar.close) / 2 : (prevO + prevC) / 2;
          var h = Math.max(bar.high, o, c);
          var l = Math.min(bar.low, o, c);
          var ha = { time: bar.time, open: o, high: h, low: l, close: c };
          if (bar.color) { ha.color = bar.color; ha.wickColor = bar.wickColor || bar.color; ha.borderColor = bar.borderColor || bar.color; }
          if (!same) PRO.prevHA = PRO.lastHA;
          PRO.lastHA = ha;
          return origUpdate(ha);
        }
        return origUpdate(bar);
      };
      IW.series.__proWrapped = true;
    }

    bindMeasure(IW, box, ov, svg);

    if (PRO.log) applyLog(IW);
    updateTypeBtn();
    renderLegendLast(IW);

    var onChartClick = function (param) {
      if (!pendingPos) return;
      if (!param.point) return;
      var price = IW.series.coordinateToPrice(param.point.y);
      if (price) {
        addPos(pendingPos, price, param.point.x);
        pendingPos = null;
        document.getElementById("iw-box").style.cursor = "";
        document.getElementById("tv-long").classList.remove("on");
        document.getElementById("tv-short").classList.remove("on");
      }
    };
    IW.chart.subscribeClick(onChartClick);
    PRO.subs.push(function () { IW.chart.unsubscribeClick(onChartClick); });

    document.getElementById("tv-long").onclick = function() {
      pendingPos = "long";
      document.getElementById("iw-box").style.cursor = "crosshair";
      document.getElementById("tv-long").classList.add("on");
      document.getElementById("tv-short").classList.remove("on");
    };
    document.getElementById("tv-short").onclick = function() {
      pendingPos = "short";
      document.getElementById("iw-box").style.cursor = "crosshair";
      document.getElementById("tv-short").classList.add("on");
      document.getElementById("tv-long").classList.remove("on");
    };
    document.getElementById("tv-clear-pos").onclick = function() {
      posList.forEach(removePos);
      posList = [];
      closeOrderTicket();
    };
  }

  function onData(IW, c) {
    if (!IW || !c) return;
    var nextSym = IW.view || IW.sel || "";
    if (PRO.orderSym && nextSym && PRO.orderSym !== nextSym) closeOrderTicket();
    if (nextSym) PRO.orderSym = nextSym;
    /* Лінійка прив'язана до монети: незавершений кресленик чужої монети зникає. */
    if (PRO.measure.start && PRO.measureSym && PRO.measureSym !== IW.sel) clearMeasure();
    renderLegendLast(IW);
    renderPositions(IW);
    /* drawCoin уже оновлює звичайну або HA-серію через wrappers setData/update.
       Повторний setData тут пересобирав увесь графік кожні 5 секунд і створював
       самовільні стрибки шкали. Повна HA-перебудова потрібна лише у toggleType. */
  }

  function renderLegend(IW, bar, time) {
    var el = document.querySelector("#tv-ohlc .ohlc-legend");
    if (!el || !bar) return;
    var o = bar.open, h = bar.high, l = bar.low, c = bar.close;
    var chg = o ? ((c - o) / o) * 100 : 0;
    var cls = chg >= 0 ? "up" : "dn";
    var f = function (v) { return fmtBar(v, IW); };
    var t = "";
    if (time) {
      var d = new Date((typeof time === "number" ? time : time.time) * 1000);
      var p2 = function (n) { return ("0" + n).slice(-2); };
      t = '<span class="t">' + p2(d.getDate()) + "." + p2(d.getMonth() + 1) + " " + p2(d.getHours()) + ":" + p2(d.getMinutes()) + "</span>";
    }
    el.innerHTML =
      t +
      '<span class="k">O</span><span class="v">' + f(o) + "</span>" +
      '<span class="k">H</span><span class="v">' + f(h) + "</span>" +
      '<span class="k">L</span><span class="v">' + f(l) + "</span>" +
      '<span class="k">C</span><span class="v ' + cls + '">' + f(c) + "</span>" +
      '<span class="chg ' + cls + '">' + (chg >= 0 ? "+" : "") + chg.toFixed(2) + "%</span>";
  }

  function renderLegendLast(IW) {
    if (!IW || !IW.coin) return;
    var ohlc = IW.coin.ohlc || [];
    if (!ohlc.length) return;
    renderLegend(IW, ohlc[ohlc.length - 1], ohlc[ohlc.length - 1].time);
  }

  function toggleType() {
    var IW = window.VSV_HOOK && window.VSV_HOOK.IW;
    if (!IW || !IW.series || !IW.coin) return;
    PRO.type = PRO.type === "candles" ? "ha" : "candles";
    var range = IW.chart.timeScale().getVisibleLogicalRange();
    IW.series.setData(IW.coin.ohlc || []);
    if (range) IW.chart.timeScale().setVisibleLogicalRange(range);
    updateTypeBtn();
  }

  function updateTypeBtn() {
    var b = document.getElementById("tv-type");
    if (!b) return;
    b.innerHTML = '<svg><use href="#i-candles"/></svg>' + (PRO.type === "ha" ? '<span>HA</span>' : "");
    b.title = PRO.type === "ha" ? "Heikin Ashi — повернути звичайні свічки (H)" : "Звичайні свічки — увімкнути Heikin Ashi (H)";
    b.classList.toggle("on", PRO.type === "ha");
  }

  function toggleLog() {
    var IW = window.VSV_HOOK && window.VSV_HOOK.IW;
    if (!IW || !IW.chart) return;
    PRO.log = !PRO.log;
    applyLog(IW);
    var b = document.getElementById("tv-log");
    if (b) b.classList.toggle("on", PRO.log);
  }

  function applyLog(IW) {
    if (!IW.chart) return;
    IW.chart.priceScale("right").applyOptions({
      mode: PRO.log ? LightweightCharts.PriceScaleMode.Logarithmic : LightweightCharts.PriceScaleMode.Normal,
    });
  }

  /* 📸 07.12: знімок = УСЕ, що на графіку (свічки, примітиви, малюнки, позиції,
     підписи, легенда). Блок #iw-box клонується з обчисленими стилями, полотна
     стають картинками, далі SVG foreignObject → canvas. Не вийшло → знімок бібліотеки. */
  var SHOT_SKIP = ".pos-del,.pos-resize,.tv-guides,.draw-hit,.draw-handle,button,.tv-tip";
  function shotClone(node) {
    if (node.nodeType === 3) return node.cloneNode(false);
    if (node.nodeType !== 1) return null;
    if (node.matches && node.matches(SHOT_SKIP)) return null;
    var cs = window.getComputedStyle(node);
    if (cs.display === "none" || cs.visibility === "hidden") return null;
    var tag = node.tagName.toLowerCase(), out;
    if (tag === "canvas") {
      out = document.createElement("img");
      try { out.src = node.toDataURL("image/png"); } catch (e) { return null; }
    } else if (tag === "img") {
      out = document.createElement("img");
      try {
        var c = document.createElement("canvas"); c.width = node.naturalWidth || node.width; c.height = node.naturalHeight || node.height;
        c.getContext("2d").drawImage(node, 0, 0); out.src = c.toDataURL("image/png");
      } catch (e) { return null; }
    } else if (tag === "use") {
      var ref = (node.getAttribute("href") || node.getAttribute("xlink:href") || "").replace(/^#/, "");
      var sym = ref && document.getElementById(ref);
      if (!sym) return null;
      out = document.createElementNS("http://www.w3.org/2000/svg", "g");
      Array.prototype.forEach.call(sym.childNodes, function (ch) { out.appendChild(ch.cloneNode(true)); });
      return out;
    } else {
      out = node.cloneNode(false);
      Array.prototype.forEach.call(node.childNodes, function (ch) { var k = shotClone(ch); if (k) out.appendChild(k); });
    }
    for (var i = 0; i < cs.length; i++) {
      var n = cs[i];
      try { out.style.setProperty(n, cs.getPropertyValue(n), cs.getPropertyPriority(n)); } catch (e) {}
    }
    out.removeAttribute && out.removeAttribute("id");
    return out;
  }
  function shotHeader(IW, w) {
    var h = 34, c = document.createElement("canvas"), dpr = window.devicePixelRatio || 1;
    c.width = w * dpr; c.height = h * dpr;
    var g = c.getContext("2d"); g.scale(dpr, dpr);
    var bg = getComputedStyle(document.body).backgroundColor || "#0b0e14";
    g.fillStyle = bg; g.fillRect(0, 0, w, h);
    var sym = (IW.view || IW.sel || "").toUpperCase(), tf = String(IW.tf || "").toUpperCase();
    var bars = (IW.coin && IW.coin.ohlc) || [], b = bars[bars.length - 1];
    var cl0 = b ? Number(b.close) : 0, px = b ? (cl0 >= 100 ? cl0.toFixed(2) : cl0 >= 1 ? cl0.toFixed(4) : cl0.toPrecision(5)) : "";
    g.font = "600 15px Inter, Arial, sans-serif"; g.fillStyle = "#e6e9ef"; g.textBaseline = "middle";
    var x = 12; g.fillText(sym, x, h / 2); x += g.measureText(sym).width + 10;
    g.font = "500 13px Inter, Arial, sans-serif"; g.fillStyle = "#8b93a1";
    if (tf) { g.fillText(tf, x, h / 2); x += g.measureText(tf).width + 12; }
    if (b) {
      var up = b.close >= b.open; g.fillStyle = up ? "#00c853" : "#ff3d3d";
      g.font = "600 13px 'JetBrains Mono', monospace"; g.fillText(px, x, h / 2);
    }
    var d = new Date(), z = function (v) { return (v < 10 ? "0" : "") + v; };
    var ts = z(d.getDate()) + "." + z(d.getMonth() + 1) + "." + d.getFullYear() + " " + z(d.getHours()) + ":" + z(d.getMinutes());
    g.font = "500 12px Inter, Arial, sans-serif"; g.fillStyle = "#8b93a1";
    var tw = g.measureText("VSV · " + ts).width; g.fillText("VSV · " + ts, w - tw - 12, h / 2);
    return { canvas: c, h: h };
  }
  function shotSave(canvas, IW) {
    canvas.toBlob(function (blob) {
      if (!blob) return;
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url; a.download = "vsv-" + (IW.view || IW.sel || "chart") + "-" + Date.now() + ".png";
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 1500);
    });
  }
  function shotFallback(IW) {
    try { shotSave(IW.chart.takeScreenshot(), IW); } catch (e) { console.error("screenshot:", e); }
  }
  function shotCompose(IW, cb) {
    var box = document.getElementById("iw-box");
    if (!box) return cb(null);
    var r = box.getBoundingClientRect(), w = Math.round(r.width), h = Math.round(r.height);
    var cl = shotClone(box); if (!cl) return cb(null);
    cl.style.position = "relative"; cl.style.left = "0"; cl.style.top = "0"; cl.style.margin = "0";
    cl.style.width = w + "px"; cl.style.height = h + "px";
    var bg = getComputedStyle(document.body).backgroundColor || "#0b0e14";
    var xml = new XMLSerializer().serializeToString(cl);
    var svg = '<svg xmlns="http://www.w3.org/2000/svg" width="' + w + '" height="' + h + '"><foreignObject x="0" y="0" width="' + w + '" height="' + h + '">' + xml + "</foreignObject></svg>";
    var img = new Image();
    img.onload = function () {
      try {
        var dpr = window.devicePixelRatio || 1, hd = shotHeader(IW, w);
        var c = document.createElement("canvas"); c.width = w * dpr; c.height = (h + hd.h) * dpr;
        var g = c.getContext("2d");
        g.fillStyle = bg; g.fillRect(0, 0, c.width, c.height);
        g.drawImage(hd.canvas, 0, 0);
        g.drawImage(img, 0, hd.h * dpr, w * dpr, h * dpr);
        c.toDataURL("image/png");          // перевірка: полотно не «забруднене»
        cb(c);
      } catch (e) { console.error("screenshot compose:", e); cb(null); }
    };
    img.onerror = function () { cb(null); };
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  }
  function screenshot() {
    var IW = window.VSV_HOOK && window.VSV_HOOK.IW;
    if (!IW || !IW.chart) return;
    try {
      shotCompose(IW, function (c) { if (c) shotSave(c, IW); else shotFallback(IW); });
    } catch (e) { console.error("screenshot:", e); shotFallback(IW); }
  }
  window.VSV_SHOT = { compose: shotCompose };

  function setMeasureUI(on) {
    var box = document.getElementById("iw-box");
    if (box) box.classList.toggle("measuring", on);
    var b = document.getElementById("tv-measure");
    if (b) b.classList.toggle("on", on);
  }

  function toggleMeasure() {
    PRO.measure.on = !PRO.measure.on;
    setMeasureUI(PRO.measure.on);
    if (!PRO.measure.on) clearMeasure();
    else { PRO.measure.start = null; PRO.measure.end = null; PRO.measure.finished = false; }
  }

  function finishMeasure(IW, svg) {
    /* Готова лінійка одразу стає персистентним об’єктом шару малювання:
       зберігається в localStorage, рухається разом із графіком, прив’язана
       до монети, виділяється кліком і видаляється Delete. Жодних
       «застряглих» піксельних оверлеїв — або збережено, або очищено. */
    var s = PRO.measure.start, e = PRO.measure.end, saved = false;
    if (s && e && IW.series && window.VSV_TOOLS && window.VSV_TOOLS.addMeasure) {
      try {
        var ts = IW.chart.timeScale(), ohlc = (IW.coin && IW.coin.ohlc) || [];
        var last = ohlc.length - 1, step = ohlc.length > 1 ? Number(ohlc[last].time) - Number(ohlc[last - 1].time) : 0;
        /* Права область за останнім баром: час відновлюємо з логічного індексу,
           а сам індекс зберігаємо — об’єкт лишається точно там, де його намалювали. */
        var x2p = function (x) {
          var l = window.VSV_TIME ? window.VSV_TIME.x2l(IW, x) : (ts.coordinateToLogical ? ts.coordinateToLogical(x) : null);
          var t = (l != null && window.VSV_TIME) ? window.VSV_TIME.at(IW, x) : ts.coordinateToTime(x);
          if (t == null && l != null && step > 0) t = Number(ohlc[last].time) + Math.round(l - last) * step;
          if (t == null && ohlc.length) t = Number(ohlc[last].time);
          return { t: t != null ? Number(t) : null, l: l };
        };
        var a = x2p(s.x), b = x2p(e.x);
        var p1 = IW.series.coordinateToPrice(s.y), p2 = IW.series.coordinateToPrice(e.y);
        if (a.t != null && p1 != null && b.t != null && p2 != null) {
          window.VSV_TOOLS.addMeasure({ t1: a.t, p1: p1, t2: b.t, p2: p2, l1: a.l, l2: b.l });
          saved = true;
        } else if (window.console) console.warn("[VSV] лінійка: координати поза діапазоном даних, об’єкт не збережено");
      } catch (x) { console.error("[VSV] measure save:", x); }
    } else if (window.console) console.warn("[VSV] лінійка: шар малювання недоступний (VSV_TOOLS)");
    PRO.measure.on = false;
    PRO.measure.start = null; PRO.measure.end = null;
    PRO.measure.finished = false; PRO.measure.dragging = false;
    setMeasureUI(false);
    svg.style.display = "none"; svg.innerHTML = "";
  }

  function clearMeasure() {
    PRO.measure.start = null;
    PRO.measure.end = null;
    PRO.measure.finished = false;
    PRO.measure.dragging = false;
    var svg = document.querySelector(".tv-measure");
    if (svg) { svg.style.display = "none"; svg.innerHTML = ""; }
  }

  function bindMeasure(IW, box, ov, svg) {
    /* Overlay новий після кожного attach — його handlers прив’язуємо завжди.
       Box живе постійно — Shift+click на нього ставимо лише один раз. */
    function pt(e) { var r = box.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }
    function beginAt(e) {
      PRO.measure.start = pt(e);
      PRO.measure.end = { x: PRO.measure.start.x, y: PRO.measure.start.y };
      PRO.measure.dragging = true; PRO.measure.finished = false;
      var cur = window.VSV_HOOK && window.VSV_HOOK.IW;
      PRO.measureSym = cur ? (cur.view || cur.sel) : null;
    }

    // Shift + клік по графіку — старт лінійки, як у TradingView
    if (!box.__proMeasureBound) {
      box.__proMeasureBound = true;
      box.addEventListener("mousedown", function (e) {
        var cur = window.VSV_HOOK && window.VSV_HOOK.IW;
        if (!e.shiftKey || e.button !== 0 || !cur || !cur.series) return;
        if (!PRO.measure.on) { PRO.measure.on = true; setMeasureUI(true); }
        beginAt(e);
        e.preventDefault(); e.stopPropagation();
      }, true);
    }

    ov.addEventListener("mousedown", function (e) {
      if (!PRO.measure.on || e.button !== 0) return;
      beginAt(e);
      e.preventDefault(); e.stopPropagation();
    });

    ov.addEventListener("mousemove", function (e) {
      if (!PRO.measure.on || !PRO.measure.start || PRO.measure.finished) return;
      PRO.measure.end = pt(e);
      drawMeasure(IW, svg);
    });

    ov.addEventListener("mouseup", function (e) {
      if (!PRO.measure.on || !PRO.measure.start || !PRO.measure.dragging) return;
      PRO.measure.dragging = false;
      var d = pt(e);
      if (Math.abs(d.x - PRO.measure.start.x) + Math.abs(d.y - PRO.measure.start.y) > 4) finishMeasure(IW, svg);
    });

    // Другий клік завершує сценарій «клік-рух-клік»
    ov.addEventListener("click", function () {
      if (PRO.measure.on && PRO.measure.start && !PRO.measure.finished && !PRO.measure.dragging) finishMeasure(IW, svg);
    });
  }

  function drawMeasure(IW, svg) {
    if (!IW || !IW.chart || !IW.series) return;
    var s = PRO.measure.start, e = PRO.measure.end;
    if (!s || !e) return;
    svg.style.display = "block";
    svg.setAttribute("width", "100%"); svg.setAttribute("height", "100%");
    svg.setAttribute("viewBox", "0 0 " + document.getElementById("iw-box").clientWidth + " " + document.getElementById("iw-box").clientHeight);

    var x = Math.min(s.x, e.x), y = Math.min(s.y, e.y);
    var w = Math.abs(e.x - s.x), h = Math.abs(e.y - s.y);

    var p1 = IW.series.coordinateToPrice(s.y);
    var p2 = IW.series.coordinateToPrice(e.y);
    var chg = p1 && p2 ? p2 - p1 : 0;
    var pct = p1 && p2 ? (p2 - p1) / p1 * 100 : 0;
    var cls = chg >= 0 ? "up" : "dn";

    var tA = window.VSV_TIME ? window.VSV_TIME.at(IW, s.x) : IW.chart.timeScale().coordinateToTime(s.x);
    var tB = window.VSV_TIME ? window.VSV_TIME.at(IW, e.x) : IW.chart.timeScale().coordinateToTime(e.x);
    var lA = window.VSV_TIME && tA != null ? window.VSV_TIME.t2l(IW, tA) : null;
    var lB = window.VSV_TIME && tB != null ? window.VSV_TIME.t2l(IW, tB) : null;
    /* Кількість барів походить із часових точок, а не з поточного barSpacing:
       зум і ширина вікна не змінюють результат вимірювання. */
    var bars = lA != null && lB != null ? Math.round(Math.abs(lB - lA)) : 0;
    var df = IW.prec != null ? IW.prec : 4;
    var dur = "";
    if (tA != null && tB != null) {
      var sec = Math.abs(Number(tA) - Number(tB));
      var dd = Math.floor(sec / 86400), hh = Math.floor(sec % 86400 / 3600), mm2 = Math.floor(sec % 3600 / 60);
      if (dd || hh || mm2) dur = " · " + (dd ? dd + "д " : "") + (hh ? hh + "г " : "") + (!dd && mm2 ? mm2 + "хв" : "");
      dur = dur.replace(/[ \u00a0]+$/, "");
    }
    var lbl = (chg >= 0 ? "+" : "") + Number(chg).toFixed(df) + " (" + (pct >= 0 ? "+" : "") + pct.toFixed(2) + "%) · " + bars + " бар" + dur;

    var lblW = Math.max(170, Math.round(lbl.length * 6.4) + 16);
    var lblY = y > 36 ? y - 10 : y + h + 22;
    var lblX = Math.max(lblW / 2 + 4, Math.min(x + w / 2, document.getElementById("iw-box").clientWidth - lblW / 2 - 4));

    svg.innerHTML =
      '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" class="meas-box ' + cls + '"/>' +
      '<line x1="' + s.x + '" y1="' + s.y + '" x2="' + e.x + '" y2="' + e.y + '" class="meas-line ' + cls + '"/>' +
      '<rect x="' + (lblX - lblW / 2) + '" y="' + (lblY - 10) + '" width="' + lblW + '" height="22" rx="4" class="meas-lbl"/>' +
      '<text x="' + lblX + '" y="' + (lblY + 4) + '" class="meas-txt ' + cls + '" text-anchor="middle">' + lbl + "</text>" +
      '<circle cx="' + s.x + '" cy="' + s.y + '" r="3" class="meas-dot"/>' +
      '<circle cx="' + e.x + '" cy="' + e.y + '" r="3" class="meas-dot"/>';
  }

  function onKey(e) {
    var t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
    var IW = window.VSV_HOOK && window.VSV_HOOK.IW;
    if (!IW || !IW.chart) return;
    var ts = IW.chart.timeScale();
    var range = ts.getVisibleLogicalRange();
    if (!range) return;
    var step = e.shiftKey ? 10 : 1;

    switch (e.key) {
      case "ArrowLeft": ts.setVisibleLogicalRange({ from: range.from - step, to: range.to - step }); e.preventDefault(); break;
      case "ArrowRight": ts.setVisibleLogicalRange({ from: range.from + step, to: range.to + step }); e.preventDefault(); break;
      case "Home": ts.fitContent(); e.preventDefault(); break;
      case "End": ts.scrollToRealTime(); e.preventDefault(); break;
      case "+": case "=": {
        var mid = (range.from + range.to) / 2, w = (range.to - range.from) * 0.85;
        ts.setVisibleLogicalRange({ from: mid - w / 2, to: mid + w / 2 }); e.preventDefault(); break;
      }
      case "-": case "_": {
        var mid2 = (range.from + range.to) / 2, w2 = (range.to - range.from) * 1.15;
        ts.setVisibleLogicalRange({ from: mid2 - w2 / 2, to: mid2 + w2 / 2 }); e.preventDefault(); break;
      }
      case "l": case "L": toggleLog(); e.preventDefault(); break;
      case "h": case "H": toggleType(); e.preventDefault(); break;
      case "f": case "F": var fs = document.getElementById("iw-fs"); if (fs) fs.click(); e.preventDefault(); break;
      case "m": case "M": toggleMeasure(); e.preventDefault(); break;
      case "s": case "S": screenshot(); e.preventDefault(); break;
      case "Escape": if (PRO.measure.on) toggleMeasure(); else clearMeasure(); break;
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  //  ТУЛТІПИ в стилі TradingView: іконка + назва + гаряча клавіша + підказка
  // ═══════════════════════════════════════════════════════════════════════
  var TIPS = [
    ["#tv-type", "i-candles", "Тип свічок", "H", "Звичайні / Heikin Ashi"],
    ["#tv-indicators", "i-sliders", "Індикатори", "", "EMA 20/50/200 · Обсяг"],
    ["#tv-log", "i-chart", "Логарифмічна шкала", "L", "Цінова шкала log"],
    ["#tv-measure", "i-ruler", "Лінійка", "M", "Shift + клік на графіку"],
    ["#tv-shot", "i-camera", "Знімок графіка", "S", "Завантажити PNG"],
    ["#tv-zoom-out", "i-zoom-out", "Зменшити", "−", "Масштаб графіка"],
    ["#tv-zoom-in", "i-zoom-in", "Збільшити", "+", "Масштаб графіка"],
    ["#tv-reset", "i-reset", "Скинути масштаб", "Home", "Підігнати всі бари"],
    ["#iw-fs", "i-full", "На весь екран", "F", ""],
    ["#tv-long", "i-long", "Довга позиція", "", "Клікніть на графіку, щоб розмістити"],
    ["#tv-short", "i-short", "Коротка позиція", "", "Клікніть на графіку, щоб розмістити"],
    ["#tv-clear-pos", "i-trash", "Видалити позиції", "", "Очистити всі Long/Short"],
    ['[data-draw="cursor"]', "i-cursor", "Курсор", "Esc", "Вибір і переміщення об’єктів"],
    ['[data-draw="trend"]', "i-trend", "Трендова лінія", "", "Тягніть між двома точками"],
    ['[data-draw="path"]', "i-path", "Траєкторія", "", "Кліки — точки · подвійний клік або права кнопка — завершити"],
    ['[data-draw="hline"]', "i-hline", "Горизонтальна лінія", "", "Клік для розміщення"],
    ['[data-draw="rect"]', "i-rect", "Прямокутник", "", "Тягніть між двома точками"],
    ['[data-draw="arc"]', "i-arc", "Дуга", "", "Початок → кінець → вигин"],
    ['[data-draw="fib"]', "i-fib", "Корекція Фібоначчі", "", "Тягніть між двома точками"],
    ['[data-draw="pencil"]', "i-pencil", "Олівець", "", "Вільне малювання"],
    ['[data-draw="text"]', "i-text", "Текст", "", "Подвійний клік по об’єкту — підпис"],
    ["#tv-undo-draw", "i-undo", "Скасувати", "Ctrl+Z", "Остання дія з об’єктом"],
    ["#tv-redo-draw", "i-redo", "Повторити", "Ctrl+Shift+Z", "Повернути скасовану дію"],
    ["#tv-delete-draw", "i-trash", "Видалити об’єкт", "Delete", "Виділений об’єкт"],
    ["#tv-clear-draw", "i-trash", "Очистити малювання", "", "Видалити всі об’єкти"],
    ["#iw-liq-btn", "i-chart", "Профіль ліквідності", "", "Шари скупчення ліквідацій"],
    ["#iw-ob-on", "i-chart", "Order Block", "", "Показати / сховати OB"],
    ["#iw-vob-on", "i-chart", "Volumized OB", "", "Показати / сховати VOB"],
    ["#theme-btn", "i-sun", "Тема оформлення", "", "Темна / світла"],
    ["#site-search", "i-search", "Пошук монети", "", "Знайти у всесвіті бота"],
    ["#pp-amt", "i-eye", "Суми P&L", "", "Показати / сховати"]
  ];
  function tipT(x) { try { return (window.VSV_I18N && VSV_I18N.translate) ? (VSV_I18N.translate(x) || x) : x; } catch (e) { return x; } }
  function tipEsc(x) { return String(x).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  /* Стан кнопки, який код пише в title (напр. «Heikin Ashi — повернути…»), стає
     поясненням фірмової підказки, а не ДРУГОЮ підказкою поверх неї. */
  function hintOf(el, def) {
    var d = el.getAttribute("data-tvtip-title");
    if (!d) return def || "";
    return tipT(d).replace(/\s*\([^()]{1,8}\)\s*$/, "");
  }
  function infoTipIcon(el, preferred) {
    if (preferred) return preferred;
    var use = el && el.querySelector ? el.querySelector("svg use") : null;
    var href = use && (use.getAttribute("href") || use.getAttribute("xlink:href")) || "";
    var id = href.charAt(0) === "#" ? href.slice(1) : "";
    if (/^i-[a-z0-9-]+$/.test(id)) return id;
    if (el && el.matches && el.matches("[data-layer],[data-tgl],.iw-tgl,.iw-liq-btn")) return "i-chart";
    return "i-info";
  }
  function infoTipData(el, text) {
    var lines = String(text || "").split(/\n+/).map(function (x) { return x.trim(); }).filter(Boolean);
    var first = lines.shift() || "", key = "";
    first = first.replace(/\s*\((Ctrl\+Shift\+[^)]+|Ctrl\+[^)]+|Shift\+[^)]+|Alt\+[^)]+|Home|End|Delete|Esc|Enter|[A-Z]|[+−-])\)\s*$/, function (_, k) { key = k; return ""; });
    var name = first, hint = lines.join("\n"), split = first.match(/^(.{2,70}?)(?:\s+—\s+|:\s+)(.+)$/);
    if (split) { name = split[1]; hint = (split[2] + (hint ? "\n" + hint : "")); }
    return { icon: infoTipIcon(el, ""), name: name, key: key, hint: hint };
  }
  function buildInfoTip(el, data) {
    var tip = document.createElement("div");
    tip.className = "tv-tip";
    tip.id = "vsv-info-tip";
    tip.setAttribute("role", "tooltip");
    tip.setAttribute("data-i18n-ignore", "");
    var icon = infoTipIcon(el, data.icon || "");
    tip.innerHTML = '<svg class="tv-tip-ic" aria-hidden="true"><use href="#' + icon + '"/></svg>';
    var nm = document.createElement("span");
    nm.className = "tv-tip-name";
    nm.textContent = tipT(data.name || "");
    tip.appendChild(nm);
    if (data.key) {
      var kbd = document.createElement("kbd");
      kbd.className = "tv-tip-kbd";
      kbd.textContent = data.key;
      tip.appendChild(kbd);
    }
    if (data.hint) {
      var hint = document.createElement("span");
      hint.className = "tv-tip-hint";
      hint.textContent = tipT(data.hint);
      tip.appendChild(hint);
    }
    return tip;
  }
  function placeInfoTip(el, tip) {
    if (!el || !tip) return;
    var r = el.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight, gap = 8;
    var left, top, placement = "bottom";
    if (el.closest(".drawing-rail")) {
      left = r.right + 9;
      if (left + tw > window.innerWidth - 6) { left = Math.max(6, r.left - tw - 9); placement = "left"; }
      else placement = "right";
      top = Math.max(6, Math.min(r.top + r.height / 2 - th / 2, window.innerHeight - th - 6));
    } else {
      left = Math.max(6, Math.min(r.left + r.width / 2 - tw / 2, window.innerWidth - tw - 6));
      top = r.bottom + gap;
      if (top + th > window.innerHeight - 6) { top = Math.max(6, r.top - th - gap); placement = "top"; }
    }
    tip.setAttribute("data-placement", placement);
    tip.style.left = Math.round(left) + "px";
    tip.style.top = Math.round(top) + "px";
  }
  function initTips() {
    var tip = null, tm = null, tipOwner = null;
    function hide() {
      clearTimeout(tm); tm = null;
      if (tip) { tip.remove(); tip = null; }
      if (tipOwner && tipOwner.getAttribute("aria-describedby") === "vsv-info-tip") tipOwner.removeAttribute("aria-describedby");
      tipOwner = null;
    }
    TIPS.forEach(function (t) {
      var el = document.querySelector(t[0]);
      if (!el) return;
      if (t[2] && !el.getAttribute("aria-label")) el.setAttribute("aria-label", t[2]);
      el.removeAttribute("title");
      function show() {
        hide();
        tm = setTimeout(function () {
          tipOwner = el;
          tip = buildInfoTip(el, { icon: t[1], name: t[2], key: t[3], hint: hintOf(el, t[4]) });
          document.body.appendChild(tip);
          el.setAttribute("aria-describedby", tip.id);
          placeInfoTip(el, tip);
        }, 380);
      }
      el.addEventListener("pointerenter", function (e) { if (e.pointerType !== "touch") show(); });
      el.addEventListener("focus", show);
      el.addEventListener("pointerleave", hide);
      el.addEventListener("blur", hide);
      el.addEventListener("pointerdown", hide);
      el.setAttribute("data-tvtip", "1");
    });
    initGlobalTips();
  }

  /* 01.12: УСІ підказки інфосайту — в тому самому стилі .tv-tip, що й інструменти
     графіка («Курсор», «Трендова лінія»). Будь-який елемент із title: на час
     наведення title ховається (інакше браузер показав би свою сіру підказку) і
     повертається ТИМ САМИМ текстом — переклад (i18n) його не «перезапише»,
     бо значення збігається з уже перекладеним. Перший рядок — назва, решта —
     пояснення. */
  function initGlobalTips() {
    var tip = null, tm = null, cur = null;
    var ups = [];
    function restoreUps() {
      ups.forEach(function (u) {
        if (u.hasAttribute("data-vtip-up")) {
          if (!u.hasAttribute("title")) u.setAttribute("title", u.getAttribute("data-vtip-up"));
          u.removeAttribute("data-vtip-up");
        }
      });
      ups = [];
    }
    /* Зовнішні елементи з title: коли ми забрали title внутрішнього, браузер
       показав би підказку ЗОВНІШНЬОГО — другу, поверх нашої. Ховаємо й їх. */
    function stripUps(t) {
      for (var u = t.parentElement; u && u !== document.body; u = u.parentElement) {
        if (u.hasAttribute("title")) { u.setAttribute("data-vtip-up", u.getAttribute("title")); u.removeAttribute("title"); ups.push(u); }
      }
    }
    function restore() {
      restoreUps();
      if (cur && cur.hasAttribute("data-vtip")) {
        if (!cur.hasAttribute("title")) cur.setAttribute("title", cur.getAttribute("data-vtip"));
        cur.removeAttribute("data-vtip");
      }
      cur = null;
    }
    function hide() {
      clearTimeout(tm); tm = null;
      if (cur && cur.getAttribute("aria-describedby") === "vsv-info-tip") cur.removeAttribute("aria-describedby");
      if (tip) { tip.remove(); tip = null; }
      restore();
    }
    function place(el) { placeInfoTip(el, tip); }
    function show(el, text) {
      var data = infoTipData(el, text);
      if (!data.name) return;
      /* Той самий constructor, surface і layout, що й у «Скинути масштаб». */
      tip = buildInfoTip(el, data);
      document.body.appendChild(tip);
      el.setAttribute("aria-describedby", tip.id);
      place(el);
    }
    var lastX = -1, lastY = -1;
    function pick(node) {
      if (!node || !node.closest) return null;
      var t = node.closest("[title],[data-vtip],[data-tvtip]");
      if (t && (t.closest(".tv-tip") || t.tagName === "IFRAME")) t = null;
      return t;
    }
    function check(node) {
      var t = pick(node);
      if (t === cur) return;
      hide();
      if (!t) return;
      if (t.hasAttribute("data-tvtip")) { cur = t; stripUps(t); return; }   /* фірмова: своя підказка, зовнішні title — геть */
      var text = t.getAttribute("title");
      if (!text || !text.trim()) return;
      cur = t;
      t.setAttribute("data-vtip", text);
      t.removeAttribute("title");
      stripUps(t);
      tm = setTimeout(function () { if (cur === t && t.isConnected) show(t, tipT(t.getAttribute("data-vtip") || text)); }, 380);
    }
    /* pointermove — бо таблиці перемальовуються під нерухомим курсором: новий
       елемент із title без руху не дає pointerover, і браузер показав би свою
       сіру підказку поверх нашої. */
    function onMove(e) {
      if (e.pointerType === "touch") return;
      lastX = e.clientX; lastY = e.clientY;
      check(e.target);
    }
    document.addEventListener("pointerover", onMove, true);
    document.addEventListener("pointermove", onMove, true);
    document.addEventListener("focusin", function (e) { check(e.target); }, true);
    document.addEventListener("focusout", function (e) {
      if (cur && (e.target === cur || cur.contains(e.target))) hide();
    }, true);
    /* Елемент під підказкою перемалювали: той самий текст на новому елементі —
       підказка лишається на місці (без мерехтіння), інакше — ховаємо. */
    setInterval(function () {
      if (!cur || cur.isConnected) return;
      var text = cur.getAttribute("data-vtip"), at = lastX >= 0 ? document.elementFromPoint(lastX, lastY) : null;
      var t = pick(at);
      if (t && t.getAttribute("title") === text) {
        cur = t; t.setAttribute("data-vtip", text); t.removeAttribute("title");
        if (tip) { t.setAttribute("aria-describedby", tip.id); place(t); }
        return;
      }
      var hadTip = !!tip; hide();
      if (t && !hadTip) check(at);
    }, 250);
    document.addEventListener("pointerout", function (e) {
      if (!cur) return;
      var to = e.relatedTarget;
      if (to && cur.contains(to)) return;
      if (e.target === cur || cur.contains(e.target)) hide();
    }, true);
    ["pointerdown", "wheel", "keydown"].forEach(function (ev) { document.addEventListener(ev, hide, true); });
    window.addEventListener("scroll", hide, true);
    window.addEventListener("blur", hide);
    /* Код оновлює title на ходу (стан кнопки, ціна, точність…). Якщо це фірмова
       кнопка або елемент під курсором — браузер інакше показав би ДРУГУ, сіру
       підказку поверх нашої. Забираємо title одразу. */
    try {
      new MutationObserver(function (recs) {
        recs.forEach(function (r) {
          var el = r.target;
          if (!el || !el.hasAttribute || !el.hasAttribute("title")) return;
          var v = el.getAttribute("title");
          if (el.hasAttribute("data-tvtip")) { el.setAttribute("data-tvtip-title", v); el.removeAttribute("title"); return; }
          if (ups.indexOf(el) >= 0) { el.setAttribute("data-vtip-up", v); el.removeAttribute("title"); return; }
          if (el === cur) {
            el.setAttribute("data-vtip", v); el.removeAttribute("title");
            if (tip) { tip.remove(); tip = null; show(el, tipT(v)); }
          }
        });
      }).observe(document.body, { subtree: true, attributes: true, attributeFilter: ["title"] });
    } catch (e) {}
    window.VSV_TIP_HIDE = hide;
  }

  function init() {
    if (window.VSV_PRO) return;
    window.VSV_PRO = { attach: attach, onData: onData, place: placePos, removeTag: removeTag, openRefresh: posOpenRefresh, closeTicket: closeOrderTicket, dockSync: dockSync, posLabels: posLabels, posLabelsSet: posLabelsSet };
    document.addEventListener("keydown", onKey);
    initTips();

    var bType = document.getElementById("tv-type"); if (bType) bType.addEventListener("click", toggleType);
    var bLog = document.getElementById("tv-log"); if (bLog) bLog.addEventListener("click", toggleLog);
    var bMeas = document.getElementById("tv-measure"); if (bMeas) bMeas.addEventListener("click", toggleMeasure);
    var bShot = document.getElementById("tv-shot"); if (bShot) bShot.addEventListener("click", screenshot);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();