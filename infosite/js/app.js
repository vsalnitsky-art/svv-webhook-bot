// ─────────────────────────────────────────────────────────────────────────
//  VSV — особистий кабінет користувача (інфосайт).
// ─────────────────────────────────────────────────────────────────────────

(function () {
  "use strict";

  var CFG = window.INFOSITE_CONFIG || {};
  var BASE = (CFG.BOT_API_BASE || "").replace(/\/+$/, "") || window.location.origin;
  var REFRESH = CFG.REFRESH_MS || 5000;
  var FORCED_SYMBOL = (CFG.POTENTIAL_SYMBOL || "").toUpperCase().trim();
  var BOT_LINK = (CFG.BOT_TELEGRAM_LINK || "").trim();
  var API_KEY = (CFG.INFO_API_KEY || "").trim();
  var CROSS = BASE !== window.location.origin;

  function botUrl(p) { return BASE + p; }

  var TOK_KEY = "vsv_info_token";
  function getTok() { try { return localStorage.getItem(TOK_KEY) || ""; } catch (e) { return ""; } }
  function setTok(t) {
    try { t ? localStorage.setItem(TOK_KEY, t) : localStorage.removeItem(TOK_KEY); } catch (e) {}
    // щойно увійшли — мова сайту йде в профіль (мова особистих повідомлень бота)
    if (t) { try { window.VSV_I18N && window.VSV_I18N.syncProfile && window.VSV_I18N.syncProfile(); } catch (e) {} }
  }
  (function captureToken() {
    var h = window.location.hash || "";
    var m = h.match(/[#&]it=([^&]+)/);
    if (m) {
      setTok(decodeURIComponent(m[1]));
      try { history.replaceState(null, "", window.location.pathname + window.location.search); } catch (e) {}
    }
  })();
  function logout() {
    var go = function () {
      setTok("");
      window.location.href = botUrl("/logout?next=info");
    };
    apiPost("/api/me/logout", {}).then(go, go);
  }

  function $(sel) { return document.querySelector(sel); }

  /* Оновлення даних не має повертати користувача на початок таблиці. Знімок
     прив’язаний до стабільного контейнера, тому працює і коли замінюють лише
     tbody, і коли перемальовують всю вкладку Trade Manager. */
  var VSV_SCROLL_SEL = ".pp-wrap,.rec-wrap,.qm-wrap,.tr-wrap,.ut-log-scroll,.iw-list,.rec-an-dlg,[data-vsv-scroll]";
  function vsvScrollRestoreState(items, scope) {
    var current = [];
    if (scope && scope.matches && scope.matches(VSV_SCROLL_SEL)) current.push(scope);
    if (scope && scope.querySelectorAll) Array.prototype.push.apply(current, scope.querySelectorAll(VSV_SCROLL_SEL));
    items.forEach(function (s) {
      var el = current[s.index];
      if (!el || vsvScrollSignature(el) !== s.signature) return;
      var maxTop = Math.max(0, el.scrollHeight - el.clientHeight), maxLeft = Math.max(0, el.scrollWidth - el.clientWidth);
      /* Проміжний repaint без overflow не є наміром користувача повернутись на
         початок: такий знімок не відновлюємо, коли прокрутка вже з'явилась. */
      if (s.scrollable === false && maxTop > 0) return;
      var top = s.atBottom ? maxTop : s.atTop ? 0 : maxTop - s.bottomGap;
      el.scrollTop = Math.max(0, Math.min(maxTop, top));
      el.scrollLeft = Math.max(0, Math.min(maxLeft, s.left));
    });
  }
  function vsvScrollSignature(el) {
    if (el.id) return "#" + el.id;
    return el.tagName + "." + String(el.className || "").trim().replace(/\s+/g, ".");
  }
  function vsvPreserveScroll(host, update) {
    if (!host) { update(); return; }
    var scope = host.closest && host.closest(VSV_SCROLL_SEL);
    if (!scope || !(scope === host || scope.contains(host))) scope = host;
    var nodes = [];
    if (scope.matches && scope.matches(VSV_SCROLL_SEL)) nodes.push(scope);
    if (scope.querySelectorAll) Array.prototype.push.apply(nodes, scope.querySelectorAll(VSV_SCROLL_SEL));
    var items = nodes.map(function (el, index) {
      var bottomGap = Math.max(0, el.scrollHeight - el.clientHeight - el.scrollTop);
      return { index: index, signature: vsvScrollSignature(el), left: el.scrollLeft,
        bottomGap: bottomGap, atBottom: bottomGap <= 2 && el.scrollHeight > el.clientHeight,
        atTop: el.scrollTop <= 1, scrollable: el.scrollHeight > el.clientHeight };
    });
    update();
    vsvScrollRestoreState(items, scope);
    if (window.requestAnimationFrame) window.requestAnimationFrame(function () {
      vsvScrollRestoreState(items, scope);
      window.requestAnimationFrame(function () { vsvScrollRestoreState(items, scope); });
    });
  }

  function _headers(extra) {
    var h = { "Accept": "application/json" };
    var t = getTok();
    if (t) h["X-Info-Token"] = t;
    if (API_KEY) h["X-API-Key"] = API_KEY;
    if (extra) for (var k in extra) h[k] = extra[k];
    return h;
  }

  var CREDS = CROSS ? "omit" : "same-origin";
  var API_TIMEOUT = Number(CFG.API_TIMEOUT_MS) || 12000;
  function isSyncPath(path) {
    return path.indexOf("/api/info/") === 0 || path === "/api/me" ||
      path === "/api/me/watchlist" || path === "/api/me/notify" ||
      path === "/api/me/trading" || path === "/api/me/tm";
  }
  function markSync(path) {
    if (!isSyncPath(path)) return;
    var lu = $("#last-update");
    if (lu) lu.textContent = "оновлено: " + new Date().toLocaleTimeString(window.VSV_I18N ? window.VSV_I18N.locale() : "uk-UA");
    if (started) setConn("ok", "онлайн");
  }
  function markSyncError(path, e) {
    if (!isSyncPath(path)) return;
    if (e && (e.status === 401 || e.status === 403)) {
      if (!appRevealed) return;                 // первинний boot сам покаже вхід / відмову
      var deny = e.status === 403 && DENY_TXT[e.code];
      if (getTok()) setTok("");
      showData(false, deny ? e.code : "");
      renderAuth(null);
      setConn(deny ? "err" : "wait", deny ? "доступ закрито" : "потрібен вхід");
      return;
    }
    if (started) setConn("err", "немає зв’язку");
  }

  function api(path) {
    var ctl = typeof AbortController !== "undefined" ? new AbortController() : null;
    var tm = ctl ? setTimeout(function () { ctl.abort(); }, API_TIMEOUT) : null;
    return fetch(BASE + path, {
      headers: _headers(), credentials: CREDS, cache: "no-store",
      signal: ctl ? ctl.signal : undefined
    }).then(function (r) {
        if (tm) { clearTimeout(tm); tm = null; }
        if (!r.ok) {
          var e = new Error("HTTP " + r.status); e.status = r.status;
          return r.json().then(function (j) { e.code = j && j.error; throw e; },
                               function () { throw e; });
        }
        return r.json();
      }).then(function (d) { markSync(path); return d; }, function (e) {
        if (tm) clearTimeout(tm);
        markSyncError(path, e);
        throw e;
      });
  }

  function apiPost(path, body) {
    return fetch(BASE + path, {
      method: "POST", credentials: CREDS,
      headers: _headers({ "Content-Type": "application/json" }),
      body: JSON.stringify(body || {})
    }).then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); });
  }

  // 📊 07.12: які можливості графіка вмикає користувач (індикатори, інструменти
  // малювання, шари, повний екран) — лише для статистики адміністратора бота.
  // Пачкою раз на 30 с; без входу нічого не шлемо.
  var _usageQ = [];
  function usageNote(name) {
    if (!name || !getTok() && CROSS) return;
    if (_usageQ.indexOf(name) < 0 && _usageQ.length < 30) _usageQ.push(name);
  }
  function usageFlush() {
    if (!_usageQ.length) return;
    var f = _usageQ.splice(0, _usageQ.length);
    try {
      fetch(BASE + "/api/me/usage", { method: "POST", credentials: CREDS, keepalive: true,
        headers: _headers({ "Content-Type": "application/json" }),
        body: JSON.stringify({ f: f }) }).catch(function () {});
    } catch (e) {}
  }
  setInterval(usageFlush, 30000);
  try {
    document.addEventListener("visibilitychange", function () { if (document.hidden) usageFlush(); });
    document.addEventListener("click", function (ev) {
      var el = ev.target && ev.target.closest ? ev.target.closest("[data-indicator],[data-draw],[data-layer],#iw-fs,#iw-liq-btn,[data-tgl]") : null;
      if (!el) return;
      var a = el.getAttribute("data-indicator"), d = el.getAttribute("data-draw"),
          l = el.getAttribute("data-layer"), t = el.getAttribute("data-tgl");
      usageNote(a ? "ind:" + a : d ? "draw:" + d : l ? "layer:" + l : t ? "toggle:" + t :
                el.id === "iw-fs" ? "fullscreen" : "liq");
    }, true);
  } catch (e) {}

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  /* Єдине оформлення валюти лише у видимому тексті таблиць. Значення й атрибути
     не змінюються; спостерігач охоплює також рядки, створені після оновлення. */
  function vsvTableDollars(table) {
    if (!table || !table.isConnected) return;
    var walker = document.createTreeWalker(table, 4, null), text, nodes = [];
    while ((text = walker.nextNode())) {
      if (!text.nodeValue || text.nodeValue.indexOf("$") < 0) continue;
      var parent = text.parentElement;
      if (!parent || parent.closest(".table-usd,script,style")) continue;
      nodes.push(text);
    }
    nodes.forEach(function (node) {
      var parts = node.nodeValue.split("$"), frag = document.createDocumentFragment();
      parts.forEach(function (part, i) {
        if (part) frag.appendChild(document.createTextNode(part));
        if (i < parts.length - 1) {
          var usd = document.createElement("span");
          usd.className = "table-usd";
          usd.textContent = "$";
          frag.appendChild(usd);
        }
      });
      if (node.parentNode) node.parentNode.replaceChild(frag, node);
    });
  }
  (function initTableDollars() {
    document.querySelectorAll("table").forEach(vsvTableDollars);
    if (!window.MutationObserver || !document.body) return;
    var pending = [], scheduled = false;
    function flush() {
      scheduled = false;
      var tables = pending.slice(); pending.length = 0;
      tables.forEach(vsvTableDollars);
    }
    function queue(table) {
      if (!table) return;
      if (pending.indexOf(table) < 0) pending.push(table);
      if (!scheduled) { scheduled = true; requestAnimationFrame(flush); }
    }
    new MutationObserver(function (records) {
      records.forEach(function (rec) {
        if (rec.type === "characterData") {
          queue(rec.target.parentElement && rec.target.parentElement.closest("table"));
          return;
        }
        Array.prototype.forEach.call(rec.addedNodes, function (node) {
          if (node.nodeType !== 1) return;
          queue(node.tagName === "TABLE" ? node : node.closest("table"));
          if (node.querySelectorAll) node.querySelectorAll("table").forEach(queue);
        });
      });
    }).observe(document.body, { childList: true, subtree: true, characterData: true });
  })();

  /* SpotHQ Cryptocurrency Icons: SVG за тикером; невідомі / нові монети
     автоматично отримують локальний generic без битих зображень. */
  function coinIcon(sym, extra) {
    if (isStock(sym)) return stockIcon(sym, extra);
    var s = String(sym || "").toUpperCase().replace(/\.P$/, "");
    var m = s.match(/^(.*?)(USDT|USDC|USD)$/), base = m && m[1] ? m[1] : s;
    base = base.replace(/^(?:1000000|100000|10000|1000|1M|1K)(?=[A-Z])/, "");
    if (base === "XBT") base = "BTC";
    var key = base.toLowerCase().replace(/[^a-z0-9]/g, "");
    var srcs = coinIconSrcs(key, base);
    var seed = 0; for (var i = 0; i < s.length; i++) seed = (seed + s.charCodeAt(i) * (i + 3)) % 37;
    return '<span class="coin-ic' + (extra ? " " + esc(extra) : "") + '" data-coin="' + esc(s) + '" aria-hidden="true" style="--coin-delay:-' + (seed / 10).toFixed(1) + 's">' +
      '<img src="' + esc(srcs[0]) + '" data-alt="' + esc(srcs.slice(1).join("|")) + '" alt="" loading="eager" decoding="async" referrerpolicy="no-referrer" onerror="vsvCoinIconNext(this)"></span>';
  }
  /* 🪙 01.12: ланцюг джерел рідної іконки монети. SpotHQ (SVG) покриває лише ~95
     ф'ючерсних монет із 1069 — тому далі йдуть каталоги бірж: OKX → Binance →
     Gate (найповніший, ~1037) → CoinCap; немає ніде → локальна generic.
     Відсутня іконка в кожного джерела дає 404/403, тож onerror бере наступне. */
  var COIN_ICON_ALIAS = { XBT: "btc", MIOTA: "iota" };
  function coinIconSrcs(key, base) {
    if (!key) return ["img/coin-generic.svg"];
    key = COIN_ICON_ALIAS[String(base || "").toUpperCase()] || key;
    return [
      "https://cdn.jsdelivr.net/gh/spothq/cryptocurrency-icons@master/svg/color/" + key + ".svg",
      "https://static.okx.com/cdn/oksupport/asset/currency/icon/" + key + ".png",
      "https://bin.bnbstatic.com/static/assets/logos/" + key.toUpperCase() + ".png",
      "https://icon.gateimg.com/images/coin_icon/64/" + key + ".png",
      "https://assets.coincap.io/assets/icons/" + key + "@2x.png",
      "img/coin-generic.svg"];
  }
  window.vsvCoinIconNext = function (img) {
    var rest = String(img.getAttribute("data-alt") || "").split("|").filter(Boolean);
    var nx = rest.shift();
    img.setAttribute("data-alt", rest.join("|"));
    if (!nx) { img.onerror = null; nx = "img/coin-generic.svg"; }
    img.src = nx;
  };
  function keepCoinIcons(host, old) {
    host.querySelectorAll(".coin-ic[data-coin]").forEach(function (el) {
      var prev = old[el.getAttribute("data-coin")];
      if (prev) el.parentNode.replaceChild(prev, el);
    });
  }

  function tvSym(sym, inBot) {
    var s = String(sym || "").toUpperCase();
    if (isStock(s)) {                                       // 💱 21.12: Forex / метал → OANDA у TradingView
      var tk = stkTicker(s), r = (IW.rows || {})[s] || {}, st = (IW.coin && IW.coin.stock) || {};
      var nm = r.name || st.name || "";
      var tvs = r.tv || st.tv || ("OANDA:" + tk);
      return '<a href="https://ru.tradingview.com/chart/?symbol=' + encodeURIComponent(tvs) + '" target="tvchart" rel="noopener" title="' + esc((nm ? nm + " · " : "") + "графік " + tvs + " у TradingView") + '" style="color:inherit;text-decoration:none;border-bottom:1px dotted rgba(255,255,255,0.4)"><b class="sym-b">' + esc(tk) + '</b><small class="sym-q">' + (isIdx(s) ? "IDX" : "FX") + '</small></a>' +
        ' <span class="iw-stk-note" data-stk="' + esc(s) + '">' + stkStateHTML(Object.assign({}, st, r), true) + "</span>";
    }
    var url = "https://ru.tradingview.com/chart/?symbol=BYBIT:" + s + ".P";
    var m = s.match(/^(.*?)(USDT|USDC\.P|USDC|USD)$/);
    var bCls = "sym-b" + (inBot ? " in-bot" : "");
    var inner = m && m[1] ? '<b class="' + bCls + '">' + esc(m[1]) + '</b><small class="sym-q">' + esc(m[2]) + "</small>" : esc(s);
    return '<a href="' + url + '" target="tvchart" rel="noopener" ' +
      'title="Графік BYBIT:' + s + '.P (USDT-перпетуал) у TradingView" ' +
      'style="color:inherit;text-decoration:none;border-bottom:1px dotted rgba(255,255,255,0.4)">' +
      inner + "</a>";
  }

  var SIGNAL_BADGES_JS = { "choch": "CHoCH", "choch_bos": "CHoCH+BOS", "vob_alert": "Volumized OB", "vob": "Volumized OB", "mm_vob": "VOB з VSV-монітора", "liq_vob": "VOB + Сканер ліквідності", "ob_alert": "Новий OB", "ai": "Сигнал ШІ", "anom": "Аномалії обсягу", "qm": "Quasimodo", "fund": "Funding-монітор", "sbk": "Пробій із накопичення", "poc": "POC-сетап", "opp": "Реверс", "external": "Зовнішня", "manual": "Ручний", "manual_ui": "Ручний", "manual_ui_overflow": "Ручний" };
  var ENGINE_BADGES_JS = { "Q1": "Черга-1", "Q2": "Черга-2", "Q3": "Готовність", "Q4": "Черга-4", "Q3-VOB(funding)": "VOB+Шари", "POC-сетап": "POC-сетап", "MMM": "VSV-монітор", "MMN": "VSV-Trend", "MMC": "VSV-CTR", "MMF": "VSV-Local", "MMP": "VSV-Pull", "MMD": "VSV-Decision", "MMR": "VSV-Готовність", "MMS": "VSV-SBR", "XSPR": "Пружина-скан", "SPR": "Пружина", "MIR": "Дзеркало бота", "QMT": "QM", "TERM": "Термінал", "FND": "Funding", "EXH": "Виснаженість", "FF": "FF", "direct": "Прямий" };
  var SIGNAL_ICON_JS = { "choch": "CH", "choch_bos": "CB", "vob_alert": "VA", "vob": "VOB", "mm_vob": "MV", "liq_vob": "LV", "ob_alert": "OB", "ai": "AI", "anom": "AN", "qm": "QM", "fund": "FND", "sbk": "SBK", "poc": "POC", "opp": "REV", "external": "EXT", "manual": "M", "manual_ui": "M", "manual_ui_overflow": "M", "Q3-VOB(funding)": "VOB", "POC-сетап": "POC", "EXH": "EXH", "FF": "FF", "MMM": "MMM", "MMN": "MMN", "MMC": "MMC", "MMF": "MMF", "MMP": "MMP", "MMD": "MMD", "MMR": "MMR", "MMS": "SBR", "XSPR": "XS", "SPR": "SPR" };
  var ENGINE_ICON_OVERRIDE_JS = { "MMM": "MMM", "MMN": "MMN", "MMC": "MMC", "MMF": "MMF", "MMP": "MMP", "MMD": "MMD", "MMR": "MMR", "MMS": "SBR", "XSPR": "XS", "SPR": "SPR" };
  
  function signalCodeOf(raw) { return raw ? String(raw).split(" · ")[0].split(" → ")[0].trim() : ""; }
  function engineCodeOf(raw) { if (!raw) return ""; var parts = String(raw).split(" · ")[0].split(" → "); return parts.length > 1 ? parts[parts.length - 1].trim() : ""; }
  function prettyOpenedBy(raw) {
    if (!raw) return "";
    raw = String(raw);
    var tail = "", ci = raw.indexOf(" · ");
    if (ci >= 0) { tail = raw.slice(ci); raw = raw.slice(0, ci); }
    var parts = raw.split(" → ");
    var out = parts.map(function (p, i) {
      p = p.trim();
      return i === 0 ? (SIGNAL_BADGES_JS[p] || ENGINE_BADGES_JS[p] || p) : (ENGINE_BADGES_JS[p] || SIGNAL_BADGES_JS[p] || p);
    });
    return out.join(" → ") + tail;
  }
  // Фірмова іконка ШІ та єдине джерело активного варіанта логотипа.
  function vsvLogoSrc() { return window.VSV_LOGO_SRC || "img/logo-vector.svg?v=325"; }
  // 16.12: лого лоадера — у кеш одразу (щоб «LOADING» ніколи не чекав картинку)
  try { (new Image()).src = vsvLogoSrc(); } catch (e) {}
  document.addEventListener("vsv:logo", function (e) { try { (new Image()).src = (e.detail || {}).src || vsvLogoSrc(); } catch (x) {} });
  function vsvBrandImg(cls) { return '<img class="' + (cls || "ai-brand") + '" src="' + vsvLogoSrc() + '" alt="VSV AI">'; }
  function uiIcon(id, cls) { return '<svg class="' + (cls || "inline-ic") + '" aria-hidden="true"><use href="#' + id + '"/></svg>'; }
  var AI_BRAND = vsvBrandImg("ai-brand");
  function aiBrand(title) { return '<span class="ai-mark" title="' + esc(title || "ШІ бота") + '">' + AI_BRAND + "</span>"; }
  var SIGNAL_SVG_JS = {
    choch: "i-path", choch_bos: "i-path", vob_alert: "i-chart", vob: "i-chart", mm_vob: "i-chart", liq_vob: "i-chart",
    ob_alert: "i-candles", anom: "i-pump", qm: "i-qm", fund: "i-clock", sbk: "i-chart", poc: "i-chart", opp: "i-undo",
    external: "i-link", manual: "i-pencil", manual_ui: "i-pencil", manual_ui_overflow: "i-pencil"
  };
  var ENGINE_SVG_JS = { MMM: "i-chart", MMN: "i-trend", MMC: "i-path", MMF: "i-chart", MMP: "i-undo", MMD: "i-qm-signal",
    MMR: "i-rdy", MMS: "i-path", XSPR: "i-pump", SPR: "i-pump", EXH: "i-pump", FF: "i-chart", "Q3-VOB(funding)": "i-chart", "POC-сетап": "i-chart" };
  function signalIconHtml(raw) {
    if (!raw) return "";
    raw = String(raw).split(" · ")[0];   // 15.12: без хвоста « · 🤪 вердикт Decision»
    var code = signalCodeOf(raw), engine = engineCodeOf(raw), title = esc(prettyOpenedBy(raw));
    if (code === "ai") return '<span class="signal-ic signal-ic-ai" title="' + title + '">' + vsvBrandImg("ai-brand") + "</span>";
    /* 15.09: двигун з ENGINE_ICON_OVERRIDE_JS (🧮 VSV-монітор тощо) перекриває картинку сигналу */
    var icon = (ENGINE_ICON_OVERRIDE_JS[engine] && ENGINE_SVG_JS[engine]) || SIGNAL_SVG_JS[code] || ENGINE_SVG_JS[engine] || ENGINE_SVG_JS[code] || "i-qm-signal";
    return '<span class="signal-ic' + (code === "qm" ? " signal-ic-qm" : "") + '" title="' + title + '">' + uiIcon(icon, "signal-ic-svg") + "</span>";
  }

  function tradeSideHtml(side, arrow) {
    var s = String(side || "").toUpperCase();
    var cls = s === "LONG" ? " long" : (s === "SHORT" ? " short" : "");
    var mark = arrow && s === "LONG" ? "▲ " : (arrow && s === "SHORT" ? "▼ " : "");
    return '<span class="trade-side' + cls + '">' + mark + esc(s || "—") + "</span>";
  }

  function fmtPrice(p) {
    if (p == null || isNaN(p) || Number(p) <= 0) return "—";
    p = Number(p);
    if (p < 0.0001) return "$" + p.toFixed(8);
    if (p < 0.01) return "$" + p.toFixed(6);
    if (p < 1) return "$" + p.toFixed(5);
    if (p < 100) return "$" + p.toFixed(4);
    return "$" + p.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function setConn(state, text) {
    var el = $("#conn");
    if (el) { el.className = "conn conn--" + state; el.textContent = "● " + text; }
  }

  var NTF_KEY = "vsv_ntf_open";
  function ntfOpen() { try { return localStorage.getItem(NTF_KEY) === "1"; } catch (e) { return false; } }
  function ntfApply() {
    var on = ntfOpen(), b = $("#notify-body"), h = $("#notify-head");
    if (b) b.style.display = on ? "" : "none";
    if (h) h.setAttribute("aria-expanded", on ? "true" : "false");
  }
  document.addEventListener("click", function (e) {
    if (!e.target.closest || !e.target.closest("#notify-head")) return;
    try { localStorage.setItem(NTF_KEY, ntfOpen() ? "0" : "1"); } catch (x) {}
    ntfApply();
  });

  function renderNotify(n) {
    var card = $("#notify-card"), body = $("#notify-body");
    if (!card || !body) return;
    if (!n || n.ok === false) { card.style.display = "none"; return; }
    card.style.display = "";
    ntfApply();
    var linked = !!n.tg_linked;
    var linkA = BOT_LINK ? ' <a href="' + esc(BOT_LINK) + '" target="_blank" rel="noopener">відкрити бота</a>' : "";
    var warn = linked ? "" :
      '<p class="ntf-warn">' + uiIcon("i-info") + '<span>Telegram ще не прив’язано. Акаунт уже є? Натисніть ' +
      '<button class="tglink-btn" data-tglink="1">' + uiIcon("i-link") + 'Привʼязати Telegram</button> — бот привʼяже його ' +
      'саме до цього акаунта (повторна реєстрація не потрібна).' + linkA + '</span></p>' +
      '<p class="ntf-warn" id="tglink-msg" style="display:none"></p>';
    var nSub = Object.keys(IW.sbr || {}).length;
    body.innerHTML =
      '<div class="ntf-info">' +
        '<p><b class="ntf-label">' + uiIcon("i-send") + 'Особисто вам</b> (чат із ботом): сигнали <b>SBR</b> по монетах вашого ' +
        'WATCHLIST — натисніть іконку дзвоника біля монети й оберіть <b>1H</b> та/або <b>4H</b>. ' +
        (nSub ? "Зараз підписано монет: <b>" + nSub + "</b>." : "Зараз підписок немає.") + "</p>" +
        '<p><b class="ntf-label">' + uiIcon("i-send") + 'У Telegram-групі</b> (теми): <b>VSV-монітор</b> — зміни банерів VSV, ' +
        '<b>Сигнали</b> — SBR 1H/4H по основних монетах, <b>Угоди</b> — відкриття й закриття угод бота. ' +
        'Група — лише для читання.</p>' +
        '<p>Доступ до групи — <b>після реєстрації та схвалення адміністратором</b>; посилання прийде автоматично. ' +
        'Якщо доступ закрито (вимкнено / строк минув) — доступу до групи немає, ' +
        'а особисто бот нічого не надсилає. Видалений акаунт прибирається з групи повністю.</p>' +
        warn + '</div>';
  }

  document.addEventListener("click", function (e) {
    var b = e.target.closest ? e.target.closest("[data-tglink]") : null;
    if (!b || b.disabled) return;
    b.disabled = true;
    var m = $("#tglink-msg");
    apiPost("/api/me/tg-link", {}).then(function (d) {
      b.disabled = false;
      if (!d || !d.ok || !d.url) {
        if (m) { m.style.display = ""; m.textContent = "⚠️ " + ((d && d.error) || "Не вдалось отримати посилання"); }
        return;
      }
      if (m) {
        m.style.display = "";
        m.innerHTML = 'Відкрийте бота й натисніть <b>Start</b>: <a href="' + esc(d.url) +
          '" target="_blank" rel="noopener"><b>@' + esc(d.bot || "bot") + '</b></a> (посилання одноразове, діє 30 хв).';
      }
      try { window.open(d.url, "_blank", "noopener"); } catch (x) {}
    }, function () {
      b.disabled = false;
      if (m) { m.style.display = ""; m.textContent = "⚠️ Немає звʼязку з ботом"; }
    });
  });

  var notifyBusy = false;
  function refreshNotify() {
    if (notifyBusy) return Promise.resolve(null);
    notifyBusy = true;
    return api("/api/me/notify").then(renderNotify).catch(function () { return null; })
      .then(function (d) { notifyBusy = false; return d; });
  }

  /* 🤖 ТОРГІВЛЯ З КАБІНЕТУ (вимога 24.11): угоди за сигналом ⚠ «сценарій входу»,
     книга real / paper на монету, ключі Bybit із шифруванням. Поки що — лише
     адміністратору (сервер вирішує: allowed). Правило: немає угоди → відкрити ·
     той самий бік → нічого · протилежний → закрити поточну і відкрити нову. */
  /* 🛡 Права інфосайту (вимога 24.11): що показувати користувачу вирішує
     адміністратор у боті («🛡 Керування користувачами»). Сервер перевіряє
     кожне право сам; тут лише ховаємо розділи / кнопки без доступу.
     Поки права ще не прийшли — нічого не ховаємо (PERMS = null). */
  var PERMS = null;
  var PERM_KEYS = ["sec_terminal", "sec_signals", "sec_paper", "ly_struct", "ly_ob", "ly_vob", "ly_imb", "ly_sbr", "ly_anom", "ly_hl",
                   "ly_poc", "ly_shl", "ly_pd", "ly_vol", "ly_liq", "ntf_sbr", "ntf_anom", "trade_paper", "trade_real", "trade_mirror", "term_paper", "term_real"];
  // 🧪 PAPER — ЛИШЕ АДМІНІСТРАТОР (вимога 24.11, `user_perms.ADMIN_ONLY`): поки
  // права не прийшли або не дано явно — не показуємо нічого про paper.
  // 15.12: перегляд тестових угод (sec_paper) видає адміністратор (деф. вимк) —
  // як і торгівля paper, показується лише явним «так».
  var ANOM_LAYER_ON = false;   // ⚠ 15.12: шар «⚠ Сигнали» на графіку приховано для всіх
  var PERM_EXPLICIT = ["sec_paper", "trade_paper", "term_paper", "term_real"];
  function pOk(k) {
    if (PERM_EXPLICIT.indexOf(k) >= 0) return !!(PERMS && PERMS[k] === true);
    return !PERMS || PERMS[k] !== false;
  }
  function permSig(p) { return PERM_KEYS.map(function (k) { return p && p[k] === false ? "0" : "1"; }).join(""); }
  function applyPerms(p) {
    if (!p || typeof p !== "object") return;
    var was = permSig(PERMS), now = permSig(p);
    PERMS = p;
    var b = document.body;
    if (b) PERM_KEYS.forEach(function (k) { b.classList.toggle("perm-no-" + k, !pOk(k)); });
    var none = p.sec_terminal === false && p.sec_signals === false && p.sec_paper === false;
    var pn = $("#perm-note"); if (pn) pn.style.display = none ? "" : "none";
    try { sigShowApply(); } catch (e) {}
    if (was !== now || !TERM.at) termLoad();
    if (was === now) return;
    if (!started) return;
    if (p.ly_liq === false && typeof LQ !== "undefined" && LQ.on && typeof liqOff === "function") liqOff();
    renderTfBar(); renderList(); IW.sig = ""; loadCoin(true); loadRec(); loadQm(); loadRdy(); loadPaper(); loadRows();
  }

  /* 📈 15.12: ТЕРМІНАЛ — угода з об'єкта Long / Short на графіку. Книги дає
     адміністратор (🛡 «Тестовий термінал» / «Реальний термінал», деф. вимк). */

  /* 💬 15.12: власне вікно підтвердження замість сірого window.confirm —
     кольори за типом дії (LONG / SHORT / реальна / видалення), рівні рядками.
     vsvAsk({kind, icon, title, sub, rows:[[підпис, значення, клас]], note, ok, cancel})
     → Promise<bool>. Текст — український, перекладає спостерігач i18n. */
  function vsvAsk(o) {
    o = o || {};
    return new Promise(function (resolve) {
      var old = document.getElementById("vsv-ask"); if (old) old.remove();
      var ov = document.createElement("div"); ov.id = "vsv-ask"; ov.className = "vsv-ask";
      var box = document.createElement("div"); box.className = "vsv-ask-box k-" + (o.kind || "info");
      box.setAttribute("role", "dialog"); box.setAttribute("aria-modal", "true");
      var hd = document.createElement("div"); hd.className = "vsv-ask-h";
      var ic = document.createElement("span"); ic.className = "vsv-ask-ic";
      if (/^i-[a-z0-9-]+$/.test(o.icon || "")) ic.innerHTML = uiIcon(o.icon);
      else ic.textContent = o.icon || "?";
      var tt = document.createElement("div"); tt.className = "vsv-ask-t";
      var t1 = document.createElement("div"); t1.className = "vsv-ask-title"; t1.textContent = o.title || "";
      tt.appendChild(t1);
      if (o.sub) { var t2 = document.createElement("div"); t2.className = "vsv-ask-sub"; t2.textContent = o.sub; tt.appendChild(t2); }
      hd.appendChild(ic); hd.appendChild(tt); box.appendChild(hd);
      if (o.rows && o.rows.length) {
        var gr = document.createElement("div"); gr.className = "vsv-ask-rows";
        o.rows.forEach(function (r) {
          var row = document.createElement("div"); row.className = "vsv-ask-row";
          var l = document.createElement("span"); l.className = "l"; l.textContent = r[0];
          var v = document.createElement("span"); v.className = "v " + (r[2] || ""); v.textContent = r[1];
          row.appendChild(l); row.appendChild(v); gr.appendChild(row);
        });
        box.appendChild(gr);
      }
      if (o.note) { var nt = document.createElement("div"); nt.className = "vsv-ask-note"; nt.textContent = o.note; box.appendChild(nt); }
      var bt = document.createElement("div"); bt.className = "vsv-ask-b";
      var bc = document.createElement("button"); bc.type = "button"; bc.className = "vsv-ask-no"; bc.textContent = o.cancel || "Відміна";
      var bo = document.createElement("button"); bo.type = "button"; bo.className = "vsv-ask-ok"; bo.textContent = o.ok || "Підтвердити";
      bt.appendChild(bc); bt.appendChild(bo); box.appendChild(bt);
      ov.appendChild(box); document.body.appendChild(ov);
      var done = false;
      function fin(v) {
        if (done) return; done = true;
        document.removeEventListener("keydown", key, true);
        ov.classList.add("out"); setTimeout(function () { ov.remove(); }, 140);
        resolve(v);
      }
      function key(e) {
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); fin(false); }
        else if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); fin(true); }
      }
      document.addEventListener("keydown", key, true);
      bc.addEventListener("click", function () { fin(false); });
      bo.addEventListener("click", function () { fin(true); });
      ov.addEventListener("mousedown", function (e) { if (e.target === ov) fin(false); });
      setTimeout(function () { try { bo.focus(); } catch (e) {} }, 30);
    });
  }
  window.vsvAsk = vsvAsk;
  var TERM = { books: [], has_key: true, owner: "user", at: 0 };
  function termLoad() {
    if (!pOk("term_paper") && !pOk("term_real")) {
      TERM.books = []; if (window.VSV_PRO && window.VSV_PRO.openRefresh) window.VSV_PRO.openRefresh();
      return Promise.resolve(TERM);
    }
    return api("/api/me/terminal").then(function (d) {
      if (d && d.ok) { TERM.books = d.books || []; TERM.has_key = d.has_key !== false; TERM.owner = d.owner || "user"; TERM.at = Date.now(); }
      if (window.VSV_PRO && window.VSV_PRO.openRefresh) window.VSV_PRO.openRefresh();
      return TERM;
    }).catch(function () { return TERM; });
  }
  function termOpen(pos, book) {
    if (!pos || TERM.books.indexOf(book) < 0) return;
    var sym = String(pos.symbol || curSym() || "").toUpperCase();
    if (!sym) return;
    var side = pos.type === "long" ? "LONG" : "SHORT";
    var fp = function (v) { return Number(v) > 0 ? fmtPrice(Number(v)) : "—"; };
    var real = book === "real";
    if (real && TERM.owner !== "bot" && !TERM.has_key) { recToast("Підключіть свої ключі API Bybit — без них реальну угоду не відкрити", true); return; }
    vsvAsk({
      kind: real ? "real" : (side === "LONG" ? "long" : "short"),
      icon: side === "LONG" ? "i-long" : "i-short",
      title: (real ? "Реальна угода " : "Тестова угода ") + side + " · " + sym,
      sub: real ? (TERM.owner === "bot" ? "На рахунку БОТА" : "На вашому рахунку Bybit, вашими ключами") : "Тестовий рахунок",
      rows: [["Вхід", "за поточною ціною", "px"], ["Стоп (Manual SL)", fp(pos.stop), "sl"], ["Ціль (Manual TP)", fp(pos.target), "tp"]],
      ok: side === "LONG" ? "Відкрити LONG" : "Відкрити SHORT"
    }).then(function (yes) { if (yes) termDoOpen(pos, book, sym, side, real); });
  }
  function termDoOpen(pos, book, sym, side, real) {
    apiPostJ("/api/me/terminal/open", { symbol: sym, side: side, book: book, sl: pos.stop, tp: pos.target }).then(function (d) {
      if (d && d.ok) {
        pos.opened = (pos.opened || "") + book + ",";
        if (window.VSV_PRO && window.VSV_PRO.openRefresh) window.VSV_PRO.openRefresh();
        recToast(sym + " " + side + " — " + (real ? "реальну" : "тестову") + " угоду відкрито" + (d.note ? " · " + d.note : ""), !!d.note);
        try { refreshUt(); } catch (e) {}
      } else {
        recToast("Не відкрито: " + ((d && (d.reason || d.error)) || "помилка"), true);
      }
    }).catch(function () { recToast("Немає звʼязку з ботом", true); });
  }

  var TR = { allowed: null, tm: {}, keys: null, reason: "", books: ["real"], keys_allowed: false, keys_owner: "", is_admin: false };
  // 👤 Мій Trade Manager (дзеркало бота, ВЛАСНІ ключі) — стан з /api/me/tm
  var UT = { d: null, at: 0 };
  var TR_KEY = "vsv_trade_open";
  var TR_BOOK = { paper: "Тестовий рахунок", real: "Реальний рахунок" };
  function trOpen() { try { return localStorage.getItem(TR_KEY) !== "0"; } catch (e) { return true; } }
  function trApplyAcc() {
    var on = trOpen(), b = $("#trade-body"), h = $("#trade-head");
    if (b) b.style.display = on ? "" : "none";
    if (h) h.setAttribute("aria-expanded", on ? "true" : "false");
  }
  document.addEventListener("click", function (e) {
    var nv = e.target.closest && e.target.closest('a[href="#pp-card"]');
    if (nv && $("#pp-card") && $("#pp-card").classList.contains("pp-docked")) {
      e.preventDefault();
      try { localStorage.setItem(TR_KEY, "1"); localStorage.setItem(UT_TAB_KEY, "paper"); } catch (x) {}
      trApplyAcc(); utTabsPaint(); var tc = $("#trade-card"); if (tc) tc.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });
  document.addEventListener("click", function (e) {
    if (!e.target.closest || !e.target.closest("#trade-head")) return;
    /* Вкладки живуть у шапці, але є самостійними контролами: їхній клік не
       повинен згортати Trade Manager. */
    if (e.target.closest("#ut-tabs") || e.target.closest("#ut-head-extra")) return;
    try { localStorage.setItem(TR_KEY, trOpen() ? "0" : "1"); } catch (x) {}
    trApplyAcc();
  });
  // POST, що повертає JSON навіть на 4xx — причину відмови показуємо людині.
  function apiPostJ(path, body) {
    return fetch(BASE + path, {
      method: "POST", credentials: CREDS,
      headers: _headers({ "Content-Type": "application/json" }),
      body: JSON.stringify(body || {})
    }).then(function (r) { return r.json().catch(function () { return { ok: false, error: "HTTP " + r.status }; }); });
  }
  function trApply(d) {
    if (!d) return;
    TR.allowed = !!d.allowed; TR.reason = d.reason || "";
    TR.keys_allowed = !!d.keys_allowed; TR.keys_owner = d.keys_owner || (d.keys_allowed ? "bot" : "");
    TR.is_admin = !!d.is_admin;
    if (Array.isArray(d.books) && d.books.length) TR.books = d.books.slice();
    if (d.allowed) {
      TR.tm = d.tm || {};
    }
  }
  function trMsg(t, bad) {
    var m = $("#tr-msg"); if (!m) return;
    m.style.display = t ? "" : "none"; m.className = "tr-msg" + (bad ? " bad" : ""); m.textContent = t || "";
  }
  /* 🔐 15.12: ключі API — ЛИШЕ в особистому кабінеті і лише для реальних угод. */
  function trKeysLink(has) {
    return '<a class="tglink-btn" href="' + esc(botUrl("/cabinet?from=info#keys")) + '">' + uiIcon("i-shield") +
      (TR.is_admin ? "API-ключі бота — в особистому кабінеті" : has ? "Ключі API — в особистому кабінеті" : "Підключити ключі в особистому кабінеті") + "</a>";
  }
  var UT_SET = [["fixed_usd_amount", "Сума на угоду, $", "real"], ["leverage", "Плече", "real"],
                ["max_open_positions", "Макс. угод", "real"], ["paper_deposit", "Депозит, $", "paper"],
                ["paper_margin_pct", "% балансу на угоду", "paper"], ["paper_leverage", "Плече", "paper"]];
  function utPx(v) { return v == null || v === "" ? "—" : (typeof fmtPrice === "function" ? fmtPrice(+v) : String(v)); }
  function utPosRows(rows, book) {
    return (rows || []).map(function (p) {
      var sym = String(p.symbol || ""), pnl = +p.pnl_pct || 0;
      return '<tr data-chart-symbol="' + esc(sym) + '" data-trade-side="' + esc(p.side || "") + '"><td class="sym">' + esc(sym.replace(/USDT$/, "")) + (p.mirror_bot ? ' <span class="cell-ic" title="Повтор угоди бота">' + uiIcon("i-bot") + '</span>' : "") +
        (p.cab_avg_n ? ' <span class="pp-avg" title="додавань">' + uiIcon("i-plus") + (+p.cab_avg_n) + "</span>" : "") +
        '</td><td class="trade-side-cell">' + tradeSideHtml(p.side) +
        '</td><td class="r">' + utPx(p.entry_price) + '</td><td class="r">' + utPx(p.current_price) +
        '</td><td class="r ' + (pnl >= 0 ? "pp-long" : "pp-short") + '">' + (pnl >= 0 ? "+" : "") + pnl.toFixed(2) + "%</td>" +
        '<td class="r">' + utLvlInput(p, book, "sl", p.manual_sl) + '</td><td class="r">' + utLvlInput(p, book, "tp1", p.manual_tp1, p.tp1_done) +
        '</td><td class="r">' + utLvlInput(p, book, "tp2", p.manual_tp) + '</td><td class="c">' + utBotSw(p, book) + "</td>" +
        '<td class="r"><button type="button" class="tglink-btn ut-act" data-utadd="' + esc(sym) + '" data-utbook="' + book + '" title="Додати до угоди (розмір — як у нової)" aria-label="Додати до угоди">' + uiIcon("i-plus") + '</button> ' +
        '<button type="button" class="tglink-btn tr-del ut-act" data-utclose="' + esc(sym) + '" data-utbook="' + book + '" title="Закрити угоду" aria-label="Закрити угоду">' + uiIcon("i-x") + '</button></td></tr>';
    }).join("");
  }
  /* 🧩 15.12: «Мій Trade Manager» = ОДНА картка з вкладками (вимога «щоб було
     разом, без дублювання»): 🧪 Тестовий рахунок (блок PAPER переїжджає сюди
     цілим — картки P&L, відкриті й закриті угоди) · 🏦 Реальний рахунок ·
     ⚙ Налаштування · 🧾 Журнал. Тестові угоди більше НЕ дублюються таблицями
     Trade Manager — їх показує лише блок PAPER (з діями ➕ / ✕ для власних). */
  var UT_TAB_KEY = "vsv_ut_tab";
  function utTabs() {
    var out = [], bk = TR.books || [];
    if (ppSources().length) out.push(["paper", TR.is_admin ? "Тестові угоди бота" : "Тестовий рахунок"]);
    if (bk.indexOf("real") >= 0) out.push(["real", TR.is_admin ? "Реальні угоди бота" : "Реальний рахунок"]);
    out.push(["set", TR.is_admin ? "Trade Manager бота" : "Налаштування"]);
    return out;
  }
  function utTab() {
    var L = utTabs().map(function (t) { return t[0]; }), v = "";
    try { v = localStorage.getItem(UT_TAB_KEY) || ""; } catch (e) {}
    return L.indexOf(v) >= 0 ? v : L[0];
  }
  function utOpenBar(book) {
    return '<div class="ut-open" data-utbar="' + book + '"><span class="ut-open-k">' + uiIcon("i-plus") + '<span>Відкрити угоду</span></span>' +
      '<input type="text" class="ut-sym" list="ut-syms" placeholder="BTC" spellcheck="false" aria-label="Монета">' +
      '<button type="button" class="tglink-btn ut-long" data-utopen="LONG">' + uiIcon("i-long") + 'LONG</button>' +
      '<button type="button" class="tglink-btn ut-short" data-utopen="SHORT">' + uiIcon("i-short") + 'SHORT</button></div>';
  }
  /* 🏦 22.12: «Реальний рахунок» — ТОЙ САМИЙ блок, що тестовий (картки P&L,
     відкриті й закриті угоди, календар, журнал): блок #pp-card переїжджає у
     вкладку, джерело даних — РЕАЛЬНА книга (факт Bybit). Тут — лише шапка:
     стан реальної торгівлі, ключі, баланс. */
  function utRealHTML(d) {
    if (TR.is_admin) {
      var tm = TR.tm || {};
      return '<div class="tr-status ut-real-head"><span>Trade Manager бота: <b class="' + (tm.enabled ? "pp-long" : "pp-short") + '">' + (tm.enabled ? "увімкнено" : "вимкнено") + "</b></span>" +
        '<span>Ключі бота: <b class="' + (tm.has_key ? "pp-long" : "pp-short") + '">' + (tm.has_key ? "є" : "немає") + "</b></span>" +
        '<span class="muted">Реальні угоди бота — перегляд</span></div>';
    }
    if (!d) return '<div class="muted">Завантаження вашого Trade Manager…</div>';
    var w = d.wallet || {}, eq = w.ok ? (w.equity != null ? w.equity : w.wallet) : null;
    return '<div class="tr-status ut-real-head">' +
        '<label class="tr-chk" title="Угоди на вашому рахунку Bybit, вашими ключами"><input type="checkbox" id="ut-real"' + (d.enabled ? " checked" : "") + (d.has_key ? "" : " disabled") + "> <b>Реальна торгівля</b></label>" +
        "<span>Ключі: <b class=\"" + (d.has_key ? "pp-long\">ваші ✓" : "pp-short\">не підключено") + "</b></span>" +
        (eq != null ? "<span>Баланс на біржі: <b>" + ppMoney(eq) + "</b></span>" : "") +
        '<span class="muted ut-real-sec" title="Ключі зашифровано на сервері; бот торгує лише на вашому рахунку і лише вашими ключами">' + uiIcon("i-shield") + "<span>захищено</span></span></div>" +
      (d.has_key ? "" : '<p class="tr-note">' + uiIcon("i-shield") + '<span>Підключіть свої ключі API Bybit в особистому кабінеті — реальна торгівля увімкнеться автоматично.</span></p><div class="tr-kbtns">' + trKeysLink() + "</div>");
  }
  // 15.12: повідомлення в шапці закритих реальних угод переживає перемальовування вкладки
  function utRealMsgHTML() {
    var m = UT._msg && UT._msg.until > Date.now() ? UT._msg : null;
    return '<span class="pp-msg' + (m ? " on" : "") + (m && m.bad ? " bad" : "") + '" id="ut-real-msg">' + (m ? esc(m.t) : "") + "</span>";
  }
  // 🧾 Журнал — одразу ПІСЛЯ таблиці закритих угод (15.12), а не окремою вкладкою.
  /* 🧾 15.12: журнал — гармошка (деф. ЗГОРНУТО, стан у localStorage['vsv_utlog_open']);
     не більше 10 рядків, далі прокрутка; до 10 — висота за наповненням. */
  var UTLOG_KEY = "vsv_utlog_open", UTLOG_ROWS = 10, UTLOG_SEQ = 0;
  function utLogOpen() { try { return localStorage.getItem(UTLOG_KEY) === "1"; } catch (e) { return false; } }
  function utLogBlock(d) {
    var n = ((d || {}).log || []).length, op = utLogOpen(), bid = "ut-log-events-" + (++UTLOG_SEQ);
    return '<h3 class="pp-h acc-h ut-log-head" role="button" tabindex="0" aria-expanded="' + (op ? "true" : "false") + '" aria-controls="' + bid + '">' +
      uiIcon("i-journal", "h-ic") + '<span class="section-title">Журнал</span>' +
      '<span class="count-badge">' + n + "</span>" +
      (n ? '<button type="button" class="tglink-btn tr-del ut-clear" data-utclear="log" title="Очистити журнал">' + uiIcon("i-trash") + '<span>Очистити журнал</span></button>' : "") +
      '<span class="acc-caret" aria-hidden="true"><svg><use href="#i-chevron"/></svg></span></h3>' +
      '<div class="ut-log-box" id="' + bid + '"' + (op ? "" : ' hidden') + ">" + utLogHTML(d) + "</div>";
  }
  // висота вікна журналу = рівно перші 10 рядків (рядки бувають у 2 стрічки)
  function utLogFit() {
    document.querySelectorAll(".ut-log-box:not([hidden]) .ut-log-scroll").forEach(function (w) {
      /* Прихована вкладка має нульові координати: не фіксуємо помилкові 1px,
         а після повернення на вкладку utLogFitSoon() перерахує видимі рядки. */
      if (!w.getClientRects().length) { w.style.maxHeight = ""; return; }
      var tr = w.querySelectorAll("tbody tr");
      if (tr.length <= UTLOG_ROWS) { w.style.maxHeight = ""; return; }
      var top = w.getBoundingClientRect().top, last = tr[UTLOG_ROWS - 1].getBoundingClientRect();
      w.style.maxHeight = Math.ceil(last.bottom - top + w.scrollTop + 1) + "px";
    });
  }
  function utLogFitSoon() { (window.requestAnimationFrame || setTimeout)(utLogFit); }
  function utLogToggle() {
    var op = !utLogOpen();
    try { localStorage.setItem(UTLOG_KEY, op ? "1" : "0"); } catch (e) {}
    document.querySelectorAll(".ut-log-head").forEach(function (h) { h.setAttribute("aria-expanded", op ? "true" : "false"); });
    document.querySelectorAll(".ut-log-box").forEach(function (b) { if (op) b.removeAttribute("hidden"); else b.setAttribute("hidden", ""); });
    if (op) utLogFitSoon();
  }
  /* ✋ «Відкрити угоду» стоїть у шапці PAPER поруч із «Період» (15.12). Місце під
     нею тримається і на «Бот» (visibility), щоб шапка не стрибала при
     перемиканні «Мої / Бот»; лише одне джерело без власних угод — прибрано. */
  function utPaperExtrasPaint() {
    var rl = PP.book === "real", src = ppSrc();
    var own = !TR.is_admin && !IW.isAdmin && (rl ? !!(UT.d && UT.d.has_key) : src === "own");
    var ob = $("#ut-open-paper");
    /* 29.12: на «Бот» блок відкриття НЕ тримає місце — інакше в шапці P&L з'являвся
       порожній рядок (блок переносився на другий рядок шапки невидимим). */
    if (ob) { ob.style.display = own ? "" : "none"; ob.style.visibility = ""; }
    var lg = $("#pp-log-slot");
    if (lg) {
      var html = (own && UT.d && $("#pp-card.pp-docked")) ? utLogBlock(UT.d) : "";
      var wrap = lg.querySelector(".ut-log-scroll");
      /* Не перестворюємо scroll-контейнер під час фонових оновлень. Це усуває
         короткі проміжки з detached DOM, скидання native scroll і блимання rail. */
      var unchanged = lg._vsvLogHTML === html && ((html && wrap) || (!html && !lg.firstChild));
      if (!unchanged) {
        lg._vsvLogHTML = html;
        if (!html) lg.innerHTML = "";
        else if (wrap && lg.querySelector(".ut-log-head") && lg.querySelector(".ut-log-box")) {
          var tpl = document.createElement("template"); tpl.innerHTML = html;
          var nextHead = tpl.content.querySelector(".ut-log-head");
          var nextBox = tpl.content.querySelector(".ut-log-box");
          var nextBody = tpl.content.querySelector(".ut-log-scroll tbody");
          var head = lg.querySelector(".ut-log-head"), box = lg.querySelector(".ut-log-box");
          head.innerHTML = nextHead.innerHTML;
          head.setAttribute("aria-expanded", nextHead.getAttribute("aria-expanded"));
          head.setAttribute("aria-controls", nextHead.getAttribute("aria-controls"));
          box.id = nextBox.id;
          if (nextBox.hidden) box.setAttribute("hidden", ""); else box.removeAttribute("hidden");
          vsvPreserveScroll(wrap, function () {
            wrap.querySelector("tbody").innerHTML = nextBody.innerHTML;
            utLogFit();
          });
        } else lg.innerHTML = html;
      }
    }
    utLogFitSoon();
  }
  function utSetHTML(d) {
    var tm = TR.tm || {};
    if (TR.is_admin) {
      return '<div class="tr-status"><span>Trade Manager бота: <b class="' + (tm.enabled ? "pp-long" : "pp-short") + '">' + (tm.enabled ? "увімкнено" : "вимкнено") + "</b></span>" +
        '<span>Test Mode: <b class="' + (tm.test_mode ? "pp-long" : "pp-short") + '">' + (tm.test_mode ? "увімкнено" : "вимкнено") + "</b></span>" +
        '<span>Ключі бота: <b class="' + (tm.has_key ? "pp-long" : "pp-short") + '">' + (tm.has_key ? "є" : "немає") + "</b></span></div>" +
        (TR.keys_allowed ? '<div class="tr-kbtns">' + trKeysLink() + "</div>" : "");
    }
    if (!d) return '<div class="muted">Завантаження вашого Trade Manager…</div>';
    var s = d.settings || {}, m = d.meta || {}, bk = d.books || [];
    var hasReal = bk.indexOf("real") >= 0, hasPaper = bk.indexOf("paper") >= 0;
    var tg = function (id, on, lbl, dis, tip) {
      return '<label class="tr-chk" title="' + esc(tip || "") + '"><input type="checkbox" id="' + id + '"' + (on ? " checked" : "") + (dis ? " disabled" : "") + "> " + lbl + "</label>";
    };
    var grp = function (book, title) {
      var f = UT_SET.filter(function (x) { return x[2] === book; }).map(function (x) {
        return '<label>' + esc(x[1]) + '<input type="text" inputmode="decimal" data-utset="' + x[0] + '" value="' + esc(s[x[0]] == null ? "" : String(s[x[0]])) + '"></label>';
      }).join("");
      return '<fieldset class="ut-grp"><legend>' + uiIcon(book === "paper" ? "i-flask" : "i-wallet") + '<span>' + title + "</span></legend>" + f + "</fieldset>";
    };
    return '<div class="tr-status">' +
        (hasPaper ? "<span>Тестовий рахунок: <b class=\"pp-long\">увімкнено</b> <span class=\"muted\">(адміністратор)</span></span>" : "") +
        (hasReal ? "<span>Реальна торгівля: <b class=\"" + (d.enabled ? "pp-long\">увімкнено" : "pp-short\">вимкнено") + "</b></span>" : "") +
        '<span class="muted">' + (d.running ? "● працює" : "○ зупинено") + "</span></div>" +
      '<div class="tr-status">' +
        tg("ut-mset", m.mirror_settings, "Алгоритм бота (дзеркало налаштувань)", false,
           "Правила виходу, SL/TP, автопілот, трейли — як у бота. Ваші: увімкнення, розмір, плече, ліміт" + (hasPaper ? ", тестовий депозит." : ".")) +
        tg("ut-msig", m.mirror_signals && d.mirror_allowed, "Дублювати угоди бота", !d.mirror_allowed,
           d.mirror_allowed ? "Бот відкрив / закрив угоду → ваш Trade Manager повторює її на вашому рахунку" : "Не дозволено адміністратором") +
        (d.mirror_allowed && bk.length > 1 ? '<select id="ut-mbook" class="tr-book">' + bk.map(function (b) { return '<option value="' + b + '"' + (b === m.mirror_book ? " selected" : "") + ">" + TR_BOOK[b] + "</option>"; }).join("") + "</select>" : "") +
      "</div>" +
      '<form class="tr-kform ut-form" id="ut-form">' + (hasPaper ? grp("paper", "Тестовий рахунок") : "") + (hasReal ? grp("real", "Реальний рахунок") : "") +
        '<div class="tr-kbtns"><button type="submit" class="tglink-btn">' + uiIcon("i-check") + 'Зберегти</button></div></form>' +
      (hasReal ? '<div class="tr-kbtns">' + trKeysLink(d.has_key) + "</div>" : "");
  }
  /* Журнал очищує декоративні emoji лише для відображення. Оригінальні події,
     їхній формат і API залишаються незмінними. */
  function utLogClean(t) {
    return String(t == null ? "" : t)
      .replace(/[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{200D}\u{FE0E}\u{FE0F}]/gu, "")
      .replace(/[\t ]{2,}/g, " ").replace(/[\t ]+·/g, " ·").replace(/·[\t ]+/g, " · ")
      .replace(/^[ ·|—–-]+|[ |]+$/g, "").trim();
  }
  function utLogParts(t) {
    return utLogClean(t).split(/\s*·\s*/).filter(function (x) { return !!x; }).map(function (x) {
      return '<span class="ut-log-fragment">' + esc(x) + "</span>";
    }).join('<span class="ut-log-dot" aria-hidden="true">·</span>');
  }
  function utLogKind(e) {
    var raw = utLogClean(((e || {}).event || "") + " " + ((e || {}).detail || "")).toLowerCase();
    if (/помил|ошиб|error|fail|reject/.test(raw)) return { label: "Помилка", icon: "i-info", cls: "error" };
    if (/фанд|funding|оплачен|оплачен|paid/.test(raw)) return { label: "Фандинг", icon: "i-wallet", cls: "funding" };
    if (/manual|тейк|стоп|\btp\b|\bsl\b|рівн|пользовател|користувач/.test(raw)) return { label: "Рівні", icon: "i-sliders", cls: "levels" };
    if (/закрит|закрыт|close|liquid|ліквід|stop.?out/.test(raw)) return { label: "Закриття", icon: "i-check", cls: "close" };
    if (/відкрит|открыт|open|нова угода/.test(raw)) return { label: "Відкриття", icon: "i-plus", cls: "open" };
    if (/бот|bot|автоп|контрол/.test(raw)) return { label: "Автоматизація", icon: "i-bot", cls: "bot" };
    return { label: "Подія", icon: "i-journal", cls: "event" };
  }
  function utLogTime(t) {
    var sec = Number(t) || 0, d = new Date(sec * 1000);
    if (!(sec > 0) || isNaN(d.getTime())) return { date: "—", time: "", iso: "" };
    return { date: locDM(sec), time: locHM(sec) + ":" + p2(d.getSeconds()), iso: d.toISOString() };
  }
  function utLogHTML(d) {
    var lg = ((d || {}).log || []).slice(0, 200);
    return '<div class="pp-wrap tr-wrap ut-log-scroll" role="region" aria-label="Події торгового журналу">' +
      '<table class="pp-tbl ut-log-table"><colgroup><col class="ut-log-col-time"><col class="ut-log-col-sym"><col class="ut-log-col-event"><col></colgroup>' +
      '<thead><tr><th scope="col">Час</th><th scope="col">Монета</th><th scope="col">Подія</th><th scope="col">Деталі</th></tr></thead><tbody>' +
      (lg.map(function (e) {
        var tm = utLogTime(e.t), sym = String(e.symbol || "").toUpperCase(), kind = utLogKind(e);
        return '<tr data-chart-symbol="' + esc(sym) + '" data-log-kind="' + kind.cls + '" title="Подвійний клік — відкрити графік монети">' +
          '<td class="ut-log-time"><time datetime="' + esc(tm.iso) + '"><span>' + esc(tm.date) + '</span><small>' + esc(tm.time) + '</small></time></td>' +
          '<td class="sym ut-log-sym">' + (sym ? esc(sym.replace(/USDT$/, "")) + '<small>USDT</small>' : "—") + '</td>' +
          '<td class="ut-log-event"><span class="ut-log-kind ' + kind.cls + '">' + uiIcon(kind.icon) + '<span>' + kind.label + '</span></span></td>' +
          '<td class="ut-log-t">' + (utLogParts(e.detail || e.event || "") || '<span class="muted">—</span>') + "</td></tr>";
      }).join("") || '<tr class="ut-log-empty-row"><td colspan="4"><div class="ut-log-empty">' + uiIcon("i-journal") + '<div><b>Подій ще немає</b><span>Операції та зміни рівнів з’являться тут автоматично.</span></div></div></td></tr>') +
      "</tbody></table></div>";
  }
  // 🧪 Блок PAPER живе ВСЕРЕДИНІ вкладки «Тестовий рахунок» (перенос DOM-вузла,
  // а не копія). Без картки Trade Manager — на своєму місці (#pp-anchor).
  function ppDock(host) {
    var pc = $("#pp-card"), anchor = $("#pp-anchor"); if (!pc) return;
    var to = host || anchor; if (!to || pc.parentNode === to) return;
    to.appendChild(pc); pc.classList.toggle("pp-docked", !!host);
    ppHeadExtraDock(!!host);
    var slot = $("#pp-open-slot"); if (slot) slot.innerHTML = host ? '<div id="ut-open-paper" style="display:none">' + utOpenBar(host.id === "ut-pp-real-host" ? "real" : "paper") + "</div>" : "";
    var lg = $("#pp-log-slot"); if (lg && !host) lg.innerHTML = "";
    ppFitTradeTables();
  }
  /* 29.12: «за 7 днів» і «Сховати суми» — у шапці Trade Manager, одразу за
     вкладками (вимога «перенеси їх до кнопки Налаштування»). Вузли ті самі
     (#pp-note, #pp-amt) — лише переїжджають; без картки Trade Manager — назад
     у шапку P&L. Видно лише на вкладках рахунків (не на «Налаштуваннях»). */
  function ppHeadExtraDock(on) {
    var slot = $("#ut-head-extra"), head = $("#pp-card .pp-head");
    var nodes = [$("#pp-note"), $("#pp-amt")];
    nodes.forEach(function (n) {
      if (!n) return;
      var to = on && slot ? slot : head;
      if (to && n.parentNode !== to) to.appendChild(n);
    });
    if (slot) slot.style.display = on && utTab() !== "set" ? "" : "none";
  }
  /* 🏦 22.12: блок P&L живе у вкладці, яку зараз відкрито: тестова книга —
     «Тестовий рахунок», реальна — «Реальний рахунок». Вкладка «Налаштування» —
     блок лишається, де був (схований разом із вкладкою). */
  function ppRealOk() { return (TR.books || []).indexOf("real") >= 0 && (TR.is_admin || !!(UT.d && UT.d.has_key)); }
  function ppBookSet(b) {
    if (PP.book === b) return false;
    PP.book = b; PP.last = null; PP.closedSig = ""; PP.daysAt = 0; PP.busy = false;
    var kp = $("#pp-kpis"); if (kp) kp.innerHTML = '<div class="muted">Завантаження…</div>';
    ppHeadPaint(); return true;
  }
  function ppDockActive() {
    if (!$("#ut-tabs")) return;
    var cur = utTab(), host = null, book = null;
    if (cur === "real" && $("#ut-pp-real-host")) {
      if (ppRealOk()) { host = $("#ut-pp-real-host"); book = "real"; }
      else { var pc0 = $("#pp-card"); if (pc0 && pc0.parentNode === $("#ut-pp-real-host")) ppDock(null); return; }
    } else if (cur === "paper" && $("#ut-pp-host") && ppSources().length) { host = $("#ut-pp-host"); book = "paper"; }
    if (!host) return;
    var moved = $("#pp-card") && $("#pp-card").parentNode !== host;
    ppDock(host);
    if (ppBookSet(book) || moved || !PP.last) loadPaper();
  }
  function utTabCount(k) {
    if (k === "paper") return PP.book !== "real" && PP.last && PP.last.positions ? PP.last.positions.length : (PP.paperN || 0);
    if (k === "real") return PP.book === "real" && PP.last && PP.last.positions ? PP.last.positions.length : (UT.d && UT.d.positions ? UT.d.positions.length : 0);
    return 0;
  }
  function utTabsPaint() {
    var bar = $("#ut-tabs"); if (!bar) return;
    var cur = utTab();
    var icons = { paper: "i-flask", real: "i-wallet", set: "i-sliders" };
    bar.innerHTML = utTabs().map(function (t) {
      var n = utTabCount(t[0]), on = t[0] === cur;
      return '<button type="button" role="tab" data-uttab="' + t[0] + '" class="' + (on ? "on" : "") + '" aria-selected="' + (on ? "true" : "false") + '" tabindex="' + (on ? "0" : "-1") + '">' +
        uiIcon(icons[t[0]]) + '<span>' + t[1] + '</span>' + (n ? ' <span class="sig-cnt">' + n + "</span>" : "") + "</button>";
    }).join("");
    document.querySelectorAll("#trade-body [data-utpanel]").forEach(function (p) {
      var on = p.getAttribute("data-utpanel") === cur;
      p.style.display = on ? "" : "none"; p.setAttribute("aria-hidden", on ? "false" : "true");
    });
    var hx = $("#ut-head-extra"); if (hx) hx.style.display = cur !== "set" && $("#pp-card.pp-docked") ? "" : "none";
    if (cur === "paper") ppFitTradeTables();
    utLogFitSoon();
  }
  function utPaint() {
    var r = $("#ut-p-real"), rh = utRealHTML(UT.d); if (r && r._h !== rh) { r._h = rh; r.innerHTML = rh; }
    var s = $("#ut-p-set"); if (s && !(s.contains(document.activeElement) && document.activeElement.tagName === "INPUT")) s.innerHTML = utSetHTML(UT.d);
    utPaperExtrasPaint();
    var dl = $("#ut-syms"); if (dl) dl.innerHTML = (IW.wl || []).map(function (x) { return '<option value="' + esc(x.replace(/USDT$/, "")) + '">'; }).join("");
    if (TR._shellSig && TR._shellSig !== utShellSig()) { renderTrade(); return; }
    utTabsPaint(); ppDockActive();
  }
  function utShellSig() { return utTabs().map(function (t) { return t[0]; }).join(",") + "|" + (TR.is_admin ? 1 : 0); }
  // 🏦 після дії з угодою в реальній книзі — оновити і блок P&L
  function ppAfterAct() { if (typeof loadPaper === "function") setTimeout(function () { PP.busy = false; loadPaper(); }, 600); }
  function utMsg(t, bad) {
    /* 15.12: повідомлення («✅ BTCUSDT закрито») — у шапці закритих угод поточної
       вкладки, а не блоком над карткою (екран не зсувається). */
    var tab = typeof utTab === "function" ? utTab() : "";
    var ms = bad ? 15000 : 8000;
    UT._msg = t ? { t: t, bad: !!bad, until: Date.now() + ms } : null;
    var m = ((tab === "paper" || tab === "real") && $("#pp-msg")) || null;
    if (m) {
      m.className = "pp-msg" + (t ? " on" : "") + (bad ? " bad" : ""); m.textContent = t || "";
      clearTimeout(utMsg._t); if (t) utMsg._t = setTimeout(function () { m.textContent = ""; m.className = "pp-msg"; }, ms);
      var o = $("#ut-msg"); if (o) o.style.display = "none"; return;
    }
    m = $("#ut-msg"); if (!m) return;
    m.style.display = t ? "" : "none"; m.className = "tr-msg" + (bad ? " bad" : ""); m.textContent = t || "";
  }
  var utBusy = false;
  function refreshUt() {
    if (utBusy || TR.is_admin || !TR.allowed || (TR.tm || {}).need_keys) return Promise.resolve(null);
    utBusy = true;
    return api("/api/me/tm").then(function (d) {
      if (d && d.need_keys) { TR.tm = TR.tm || {}; TR.tm.need_keys = true; renderTrade(); return d; }
      UT.d = d; UT.at = Date.now(); utPaint(); return d;
    }).catch(function () { return null; }).then(function (d) { utBusy = false; return d; });
  }
  function utPost(path, body, okMsg) {
    return apiPostJ(path, body).then(function (d) {
      if (d && d.ok !== false) { if (d.settings || d.meta) UT.d = Object.assign(UT.d || {}, d); utPaint();
        utMsg(d.note ? "⚠️ " + d.note : (okMsg || ""), !!d.note); refreshUt(); ppAfterAct(); }
      else utMsg("⚠️ " + humanReason((d && (d.reason || d.error)) || "не вдалося"), true);
      return d;
    }, function () { utMsg("⚠️ Немає звʼязку з ботом", true); });
  }
  setInterval(function () { if (!document.hidden && trOpen() && UT.d) refreshUt(); }, 10000);
  document.addEventListener("submit", function (e) {
    if (!e.target || e.target.id !== "ut-form") return;
    e.preventDefault();
    var st = {};
    e.target.querySelectorAll("[data-utset]").forEach(function (i) {
      var v = parseFloat(String(i.value || "").replace(",", ".").trim());
      if (isFinite(v)) st[i.getAttribute("data-utset")] = v;
    });
    utPost("/api/me/tm/settings", { settings: st }, "✅ Збережено");
  });
  document.addEventListener("click", function (e) {
    var t = e.target.closest ? e.target : null; if (!t) return;
    var tb = t.closest("[data-uttab]");
    if (tb) { try { localStorage.setItem(UT_TAB_KEY, tb.getAttribute("data-uttab")); } catch (x) {} utTabsPaint(); ppDockActive(); return; }
    var o = t.closest("[data-utopen]");
    if (o) {
      var bar = o.closest("[data-utbar]"), inp = bar && bar.querySelector(".ut-sym");
      var sym = String((inp || {}).value || "").trim().toUpperCase().replace(/[^A-Z0-9]/g, "");
      if (!sym) { utMsg(trU("Вкажіть монету"), true); return; }
      if (!/USDT$/.test(sym)) sym += "USDT";
      var sd = o.getAttribute("data-utopen"), bk = (bar && bar.getAttribute("data-utbar")) || "paper";
      vsvAsk({ kind: bk === "real" ? "real" : (sd === "LONG" ? "long" : "short"), icon: sd === "LONG" ? "i-long" : "i-short",
        title: (bk === "real" ? "Реальна угода " : "Тестова угода ") + sd + " · " + sym,
        sub: bk === "real" ? "На вашому рахунку Bybit, вашими ключами" : "Тестовий рахунок",
        rows: [["Вхід", "за поточною ціною", "px"]], ok: sd === "LONG" ? "Відкрити LONG" : "Відкрити SHORT" })
        .then(function (y) { if (y) utPost("/api/me/tm/open", { symbol: sym, side: sd, book: bk }, "✅ " + sym + " " + sd + " " + trU("відкрито")); });
      return;
    }
    var a = t.closest("[data-utadd]");
    if (a) {
      var s1 = a.getAttribute("data-utadd"), b1 = a.getAttribute("data-utbook");
      vsvAsk({ kind: b1 === "real" ? "real" : "info", icon: "i-plus", title: "Додати до угоди · " + s1, sub: TR_BOOK[b1],
        note: "Розмір — як у нової угоди.", ok: "Додати" })
        .then(function (y) { if (y) utPost("/api/me/tm/add", { symbol: s1, book: b1 }, "✅ " + s1 + ": " + trU("додано до угоди")); });
      return;
    }
    var c = t.closest("[data-utclose]");
    if (c) {
      var s2 = c.getAttribute("data-utclose"), b2 = c.getAttribute("data-utbook");
      vsvAsk({ kind: "danger", icon: "i-x", title: "Закрити угоду · " + s2, sub: TR_BOOK[b2],
        note: "Угоду буде закрито за поточною ціною.", ok: "Закрити" })
        .then(function (y) { if (y) { var q = utActReq("close", { symbol: s2, book: b2 }, !!IW.isAdmin); utPost(q.path, q.body, "✅ " + s2 + " " + trU("закрито")).then(function () { if (typeof loadPaper === "function") loadPaper(true); }); } });
      return;
    }
    // 🧾 15.12: шапка журналу — гармошка (клік по 🗑 не згортає)
    if (t.closest(".ut-log-head") && !t.closest("[data-utclear]")) { utLogToggle(); return; }
    // 🗑 15.12: очистити журнал / закриті угоди, видалити один запис
    var cl = t.closest("[data-utclear]");
    if (cl) {
      e.preventDefault(); e.stopPropagation();
      var what = cl.getAttribute("data-utclear"), b3 = cl.getAttribute("data-utbook") || "paper";
      vsvAsk({ kind: "danger", icon: "i-trash", title: what === "log" ? "Очистити журнал угод?" : (b3 === "real" ? "Очистити закриті реальні угоди?" : "Очистити закриті тестові угоди?"),
        note: "Дію не можна скасувати.", ok: "Очистити" })
        .then(function (y) {
          if (!y) return;
          utPost("/api/me/tm/clear", { what: what, book: b3 }, "✅ " + trU(what === "log" ? "Журнал очищено" : "Закриті угоди очищено")).then(function () { if (typeof loadPaper === "function") loadPaper(true); });
        });
      return;
    }
    var dc = t.closest("[data-utdelc]");
    if (dc) {
      var s4 = dc.getAttribute("data-utdelc");
      var dcT = Number(dc.getAttribute("data-utc")), dcB = dc.getAttribute("data-utbook") === "real" ? "real" : "paper";
      vsvAsk({ kind: "danger", icon: "i-x", title: "Видалити запис закритої угоди · " + s4, note: "Дію не можна скасувати.", ok: "Видалити" })
        .then(function (y) {
          if (!y) return;
          utPost("/api/me/tm/clear", { what: "one", book: dcB, symbol: s4, closed_at: dcT }, "✅ " + s4 + ": " + trU("запис видалено"))
            .then(function () { if (typeof loadPaper === "function") loadPaper(true); });
        });
    }
  });
  document.addEventListener("keydown", function (e) {
    var b = e.target && e.target.closest ? e.target.closest("[data-uttab]") : null;
    if (!b || ["ArrowLeft", "ArrowRight", "Home", "End"].indexOf(e.key) < 0) return;
    var tabs = Array.prototype.slice.call(document.querySelectorAll("#ut-tabs [data-uttab]"));
    var i = tabs.indexOf(b); if (i < 0 || !tabs.length) return;
    e.preventDefault();
    var next = e.key === "Home" ? tabs[0] : e.key === "End" ? tabs[tabs.length - 1] : tabs[(i + (e.key === "ArrowLeft" ? tabs.length - 1 : 1)) % tabs.length];
    next.click(); next.focus();
  });
  document.addEventListener("keydown", function (e) {
    var h = e.target && e.target.closest ? e.target.closest(".ut-log-head") : null;
    if (!h || (e.key !== "Enter" && e.key !== " ") || e.target.closest("[data-utclear]")) return;
    e.preventDefault(); utLogToggle();
  });
  // ✏️ 15.12: Enter у полі рівня — зберегти (change), Esc — повернути як було
  document.addEventListener("keydown", function (e) {
    var t = e.target; if (!t || !t.classList || !t.classList.contains("ut-lvl")) return;
    if (e.key === "Enter") { e.preventDefault(); t.blur(); }
    else if (e.key === "Escape") { t.value = t.getAttribute("data-orig") || ""; t.blur(); }
  });
  document.addEventListener("change", function (e) {
    var t = e.target; if (!t) return;
    if (t.classList && t.classList.contains("ut-lvl")) {
      var raw = String(t.value || "").trim().replace(",", ".").replace(/\s/g, "");
      if (raw === (t.getAttribute("data-orig") || "")) return;
      if (raw !== "" && !(Number(raw) > 0)) { utMsg("⚠️ " + trU("Невірна ціна"), true); t.value = t.getAttribute("data-orig") || ""; return; }
      var body = { symbol: t.getAttribute("data-utsym"), book: t.getAttribute("data-utbook") };
      body[t.getAttribute("data-utlvl")] = raw;
      t.setAttribute("data-orig", raw);
      var lq = utActReq("levels", body, !!IW.isAdmin);
      utPost(lq.path, lq.body, "✅ " + body.symbol + ": " + trU(raw === "" ? "рівень знято" : "рівень збережено"))
        .then(function () { if (typeof loadPaper === "function") loadPaper(true); });
      return;
    }
    if (t.hasAttribute && t.hasAttribute("data-utbot")) {
      var bs = t.getAttribute("data-utbot"), bb = t.getAttribute("data-utbook");
      var bOn = t.checked;
      utPost("/api/me/tm/bot", { symbol: bs, book: bb, on: bOn }, "✅ " + bs + ": " + trU(bOn ? "бот контролює угоду" : "угода за вашими рівнями"))
        .then(function (d) {
          if (d && d.ok !== false && d.cleared && d.cleared.length) utMsg("✅ " + bs + ": " + trU("бот контролює угоду") + " · " + trU("очищено") + " " + d.cleared.join(", "));
          if (d && d.ok !== false && d.restored && d.restored.length) utMsg("↩ " + bs + ": " + trU("угода за вашими рівнями") + " · " + trU("повернуто") + " " + d.restored.join(", "));
          if (typeof loadPaper === "function") loadPaper(true);
        });
      return;
    }
    if (!t.id) return;
    if (t.id === "ut-real") {
      if (t.checked) {
        t.checked = false;
        vsvAsk({ kind: "real", icon: "i-wallet", title: "Увімкнути РЕАЛЬНУ торгівлю?", sub: "Ваш Trade Manager",
          note: "Угоди — на вашому рахунку Bybit, вашими ключами.", ok: "Увімкнути" })
          .then(function (y) { if (y) { t.checked = true; utPost("/api/me/tm/settings", { settings: { enabled: true } }); } });
        return;
      }
      utPost("/api/me/tm/settings", { settings: { enabled: false } }); return;
    }
    if (t.id === "ut-paper") { utPost("/api/me/tm/settings", { settings: { test_mode: t.checked } }); return; }
    if (t.id === "ut-mset") { utPost("/api/me/tm/settings", { meta: { mirror_settings: t.checked } }); return; }
    if (t.id === "ut-msig") {
      if (t.checked && ($("#ut-mbook") || {}).value === "real") {
        t.checked = false;
        vsvAsk({ kind: "real", icon: "i-bot", title: "Дублювати угоди бота на вашому РЕАЛЬНОМУ рахунку?", ok: "Дублювати" })
          .then(function (y) { if (y) { t.checked = true; utPost("/api/me/tm/settings", { meta: { mirror_signals: true, mirror_book: "real" } }); } });
        return;
      }
      utPost("/api/me/tm/settings", { meta: { mirror_signals: t.checked, mirror_book: ($("#ut-mbook") || {}).value } }); return;
    }
    if (t.id === "ut-mbook") utPost("/api/me/tm/settings", { meta: { mirror_book: t.value } });
  });

  function renderTrade() {
    var card = $("#trade-card"), body = $("#trade-body");
    if (!card || !body || TR.allowed === null) return;
    // 🛡 немає права на торгівлю — картки не показуємо; PAPER (перегляд книги
    // бота) лишається окремим блоком на своєму місці.
    if (document.body) document.body.classList.toggle("perm-no-trade", !TR.allowed);
    if (!TR.allowed) { ppDock(null); card.style.display = "none"; TR._shellSig = ""; return; }
    card.style.display = ""; trApplyAcc();
    var st = $("#trade-state");
    var ttl = $("#trade-title"); if (ttl) ttl.textContent = TR.is_admin ? "Trade Manager бота" : "Мій Trade Manager";
    var tm = TR.tm || {};
    if (st) {
      var on = TR.is_admin ? tm.enabled : (UT.d && UT.d.running);
      st.textContent = TR.is_admin ? (tm.enabled ? "● працює" : "○ вимкнено") : (UT.d ? (UT.d.running ? "● працює" : "○ зупинено") : "");
      st.className = "tr-state" + (on ? " on" : "");
    }
    // 🔐 реальна книга без ключів і без тестового рахунку — лише підказка
    if (!TR.is_admin && tm.need_keys && !ppSources().length) {
      ppDock(null); TR._shellSig = "";
      body.innerHTML = '<p class="tr-note">🔐 Для реальних угод підключіть <b>свої</b> ключі API Bybit в особистому кабінеті — після цього зʼявиться <b>ваш особистий Trade Manager</b>, що торгує лише на вашому рахунку.</p>' +
        '<div class="tr-kbtns">' + trKeysLink() + "</div>";
      return;
    }
    // 🗑 15.12: торгівлю за сигналами ⚠ Аномалій обсягу прибрано повністю.
    var sig = utShellSig();
    if (TR._shellSig !== sig) {
      ppDock(null);                                   // спершу забрати PAPER, потім перебудувати
      body.innerHTML = '<datalist id="ut-syms"></datalist>' +
        '<div id="tr-msg" class="tr-msg" style="display:none"></div><div id="ut-msg" class="tr-msg" style="display:none"></div>' +
        '<div class="ut-panel" data-utpanel="paper"><div id="ut-pp-host"></div></div>' +
        '<div class="ut-panel" data-utpanel="real"><div id="ut-p-real"></div><div id="ut-pp-real-host"></div></div>' +
        '<div class="ut-panel" data-utpanel="set" id="ut-p-set"></div>';
      TR._shellSig = sig;
      ppDockActive();
    }
    utPaint();
  }
  var tradeBusy = false;
  function refreshTrade() {
    if (tradeBusy) return Promise.resolve(null);
    tradeBusy = true;
    return api("/api/me/trading").then(function (d) {
      trApply(d); renderTrade(); renderList();
      if (TR.allowed && !TR.is_admin && !(TR.tm || {}).need_keys) refreshUt();
      return d;
    }).catch(function () { return null; }).then(function (d) { tradeBusy = false; return d; });
  }
  function renderAuth(me) {
    var el = $("#auth-links");
    if (!el) return;
    if (me && me.ok) {
      IW.isAdmin = !!me.is_admin;
      if (me.perms) applyPerms(me.perms);
      // ЗМІНА: Динамічна назва вкладки з ім'ям користувача
      var uname = me.email ? me.email.split('@')[0] : "Користувач";
      // 🌐 Назва вкладки — мовою інтерфейсу (спостерігач перекладу title
      // документа не бачить) і оновлюється при зміні мови.
      IW_TITLE_USER = uname; setDocTitle();
      
      var nc = $("#nav-cabinet"); if (nc) { nc.href = botUrl("/cabinet?from=info"); nc.hidden = false; }
      el.innerHTML =
        '<a class="who" href="' + botUrl("/cabinet?from=info") + '" title="Мій кабінет">👤 ' +
          esc(me.email || "") + (me.is_admin ? " · адмін" : "") + '</a>' +
        '<a href="#" class="lo">Вихід</a>';
    } else {
      var nc0 = $("#nav-cabinet"); if (nc0) nc0.hidden = true;
      var reg = BOT_LINK || botUrl("/register");
      var ext = BOT_LINK ? ' target="_blank" rel="noopener"' : "";
      el.innerHTML = '<a href="' + botUrl("/info-login") + '">Вхід</a>' +
                     '<a href="' + reg + '"' + ext + '>Реєстрація</a>';
    }
  }

  var authBusy = false;
  function refreshAuth() {
    if (authBusy) return Promise.resolve(null);
    authBusy = true;
    return api("/api/me").then(renderAuth).catch(function (e) {
      if (e && (e.status === 401 || e.status === 403)) renderAuth(null);
      return null;
    }).then(function (d) { authBusy = false; return d; });
  }

  var REC_MS = 10000, QM_MS = 15000, PROFILE_MS = 15000, ACCOUNT_MS = 30000, UNIVERSE_MS = 60000;
  var CHART_TFS = ["5m", "15m", "1h", "4h", "1d"];   // 16.12: 30m прибрано
  var OB_TFS = ["15m", "1h", "4h"];
  var VOB_TFS = ["5m", "15m", "1h", "4h"];
  // 📈 HH/HL/LH/LL — свінг-структура на графіку (15.11), свій TF, деф. вимкнено
  var HL_TFS = ["15m", "1h", "4h", "1d"];
  var POC_DAYS = [1, 2, 3, 5, 7, 14, 30];
  var POC_TFS = ["15m", "1h", "4h"];
  /* 💱 21.12: Forex і метали (EURUSD.FX, XAUUSD.FX) — свій список і вкладка Watchlist.
     Крипто й Forex не змішуються: окремі списки, свої ліміти (імена isStock/stk* — історичні). */
  function isStock(s) { return /^[A-Z0-9]{3,8}\.FX$/.test(String(s || "").toUpperCase()); }
  function stkTicker(s) { return String(s || "").toUpperCase().replace(/\.FX$/, ""); }
  /* 📊 21.12: індекс (NAS100, GER40, US30…) — у тикері є цифра, у валютної пари / металу — ні */
  function isIdx(s) { return isStock(s) && /\d/.test(stkTicker(s)); }
  function stkQuote(s) { return isIdx(s) ? "IDX" : stkTicker(s).slice(3); }
  function symLabel(s) { return isStock(s) ? (isIdx(s) ? stkTicker(s) : stkTicker(s).slice(0, 3)) : String(s || "").replace(/USDT$/, ""); }
  /* 🕒 21.12: стан ринку Forex / металів — ГОДИННИКОМ ПК (Date.now): сервер дає лише
     моменти сесії за розкладом (нд 17:00 → пт 17:00 Нью-Йорк; метали — з перервою
     17:00–18:00), сторінка порівнює їх із поточним часом пристрою. */
  function nyWeekday(sec) {
    try { var w = new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", weekday: "short" }).format(new Date(sec * 1000)); return ["Sun","Mon","Tue","Wed","Thu","Fri","Sat"].indexOf(w); } catch (e) { return new Date(sec * 1000).getUTCDay(); }
  }
  function stkState(r) {
    r = r || {};
    var now = Date.now() / 1000, wd = nyWeekday(now), oa = Number(r.open_at) || 0, ca = Number(r.close_at) || 0, no = Number(r.next_open) || 0;
    if (oa && ca && now >= oa && now < ca) return { open: true, left: ca - now, known: true };
    var at = oa && now < oa ? oa : (no && now < no ? no : 0);   // момент минув — чекаємо оновлення розкладу
    var wk = wd === 6 || wd === 0 || wd === 5, exh = /^(xetra|lse|paris)$/.test(String(r.kind || ""));
    if (exh) wk = !!r.weekend;                                   // біржа Європи: вихідний — за розкладом біржі
    return { open: false, weekend: wk, exh: !wk && exh && !r.holiday, brk: !wk && (r.kind === "metal" || r.kind === "cme") && !r.holiday,
             holiday: !wk && (!!r.holiday || r.kind === "fx"),
             until: at ? at - now : null, known: !!(oa || no || r.state) };
  }
  function stkDur(sec) {
    sec = Math.max(0, Math.round(sec)); var d = Math.floor(sec / 86400), h = Math.floor(sec % 86400 / 3600), m = Math.floor(sec % 3600 / 60);
    var p = function (x) { return (x < 10 ? "0" : "") + x; };      // формат без слів — однаковий для всіх мов
    return (d ? d + "d " : "") + p(h) + ":" + p(m);
  }
  function stkStateHTML(r, long) {
    var st = stkState(r);
    if (!st.known) return "";
    if (st.open) return long ? '<span style="color:var(--long)">● ринок відкритий</span> · <span>до закриття</span> ' + stkDur(st.left) : "";
    var tail = st.until != null ? ' · <span>відкриття через</span> ' + stkDur(st.until) : "";
    var why = st.weekend ? ' · <span>вихідний</span>' : (st.exh ? ' · <span>поза годинами біржі</span>' : (st.brk ? ' · <span>перерва 17:00–18:00 Нью-Йорк</span>' : (st.holiday ? ' · <span>свято</span>' : "")));
    return long ? '<span>● ринок закритий</span>' + why + tail : "";
  }
  setInterval(function () {
    document.querySelectorAll(".stk-st[data-stk]").forEach(function (el) {
      var r = (IW.rows || {})[el.getAttribute("data-stk")] || {}, st = stkState(r), cls = "stk-st " + (st.open ? "open" : "closed");
      if (el.className !== cls) el.className = cls;
    });
    var h = document.querySelector(".iw-stk-note[data-stk]");
    if (h) { var S = h.getAttribute("data-stk"), html = stkStateHTML(Object.assign({}, (IW.coin && IW.coin.stock) || {}, (IW.rows || {})[S] || {}), true); if (h.innerHTML !== html) h.innerHTML = html; }
  }, 1000);
  var WL_MKT = (function () { try { return localStorage.getItem("vsv_wl_mkt") === "stock" ? "stock" : "crypto"; } catch (e) { return "crypto"; } })();
  function wlList() { return WL_MKT === "stock" ? (IW.swl || []) : IW.wl; }
  /* 🖼 21.12: картинки Forex / металів / індексів — як у крипто-монет: ланцюг джерел
     (логотипи TradingView → прапорці flagcdn); не завантажилось жодне — лишається
     плашка з тикером під картинкою. Пара — дві картинки: база і (менша) валюта котирування. */
  var FX_CC = { USD: "US", EUR: "EU", GBP: "GB", JPY: "JP", CHF: "CH", AUD: "AU", CAD: "CA", NZD: "NZ", SEK: "SE", NOK: "NO",
                DKK: "DK", PLN: "PL", CZK: "CZ", HUF: "HU", TRY: "TR", ZAR: "ZA", MXN: "MX", SGD: "SG", HKD: "HK", CNH: "CN" };
  var FX_METAL = { XAU: "gold", XAG: "silver", XPT: "platinum", XPD: "palladium" };
  var FX_IDX = { NAS100: ["nasdaq-100", "US"], SPX500: ["s-and-p-500", "US"], US30: ["dow-30", "US"], US2000: ["russell-2000", "US"],
                 GER40: ["dax", "DE"], UK100: ["ftse-100", "GB"], FRA40: ["cac-40", "FR"], EU50: ["euro-stoxx-50", "EU"], JP225: ["nikkei-225", "JP"] };
  var TV_LOGO = "https://s3-symbol-logo.tradingview.com/";
  function fxFlagSrcs(cc) {
    if (!cc) return [];
    var lc = cc.toLowerCase();
    return [TV_LOGO + "country/" + cc + ".svg", "https://flagcdn.com/w80/" + (lc === "eu" ? "eu" : lc) + ".png"];
  }
  function fxIconSrcs(sym) {
    var t = stkTicker(sym);
    if (FX_IDX[t]) return [[TV_LOGO + "indices/" + FX_IDX[t][0] + ".svg"].concat(fxFlagSrcs(FX_IDX[t][1])), []];
    var b = t.slice(0, 3), q = t.slice(3);
    var main = FX_METAL[b] ? [TV_LOGO + "metal/" + FX_METAL[b] + ".svg"] : fxFlagSrcs(FX_CC[b]);
    return [main, FX_METAL[b] ? [] : fxFlagSrcs(FX_CC[q])];
  }
  window.vsvFxIconNext = function (img) {
    var rest = String(img.getAttribute("data-alt") || "").split("|").filter(Boolean);
    var nx = rest.shift();
    img.setAttribute("data-alt", rest.join("|"));
    if (!nx) { img.onerror = null; if (img.parentNode) img.parentNode.removeChild(img); return; }   // лишається плашка
    img.src = nx;
  };
  function fxImg(list, cls) {
    if (!list || !list.length) return "";
    return '<img class="' + cls + '" src="' + esc(list[0]) + '" data-alt="' + esc(list.slice(1).join("|")) + '" alt="" loading="eager" decoding="async" referrerpolicy="no-referrer" onerror="vsvFxIconNext(this)">';
  }
  function stockIcon(sym, extra) {
    var t = stkTicker(sym), seed = 0;
    for (var i = 0; i < t.length; i++) seed = (seed * 31 + t.charCodeAt(i)) % 360;
    var src = fxIconSrcs(sym);
    return '<span class="coin-ic stk-ic' + (extra ? " " + esc(extra) : "") + '" data-coin="' + esc(String(sym || "").toUpperCase()) + '" aria-hidden="true" style="--stk-h:' + seed + '">' +
      '<b class="stk-tx">' + esc(t.slice(0, 3)) + "</b>" + fxImg(src[0], "stk-main") + fxImg(src[1], "stk-q") + "</span>";
  }
  var IW = { wl: [], swl: [], smax: 20, sel: "", rows: {}, max: 20, sig: "", coin: null, chart: null, series: null,
             prim: null, pocLine: null, chartKey: "", universe: [],
             tf: "1h", ob_tf: "off", vob_tf: "off", hl_tf: "off", sbr_tf: "1h", poc_days: 7, poc_tf: "1h", show_imb: false, show_sbr: false, show_shl: true, shl_tf: "1h", show_anom: false,
             show_poc: false, show_struct: true, cleanBoot: true, chartOwn: false,
             sbr: {}, anom: [], tg_linked: true, bellOpen: "" };
  var SBR_TFS = ["15m", "1h", "4h"];   // TF особистих 🔔 підписок (15.12: + 15M лише Score 100%; сервер шле sbr_tfs)
  var SBR_MARK_PX = 14;                 // розмір позначки S/B на графіку (css px)
  /* 🔔 SBR на графіку — лише 1H / 4H (вимога 02.12, ЗАМІЩУЄ «усі TF» 16.11);
     сигнали обраного TF стоять на свічці графіка будь-якого TF. */
  var SBR_CHART_TFS = ["15m", "1h", "4h"];   // 02.12: 15m — лише сигнали Score = 100% (напис «· 100%» на панелі прибрано)
  /* 🔷 Фірмова мітка VSV (02.12): лого на графіку замість літери B/S. */
  var VSV_LOGO = (typeof Image !== "undefined") ? new Image() : null;
  if (VSV_LOGO) { VSV_LOGO.onload = function () { try { if (IW.prim && IW.prim._req) IW.prim._req(); } catch (e) {} }; VSV_LOGO.src = vsvLogoSrc(); }
  document.addEventListener("vsv:logo", function () {
    AI_BRAND = vsvBrandImg("ai-brand");
    if (VSV_LOGO) VSV_LOGO.src = vsvLogoSrc();
  });
  /* 👁 25.11: монета, відкрита подвійним кліком із VSV SIGNALS (може бути поза
     вашим WATCHLIST) — показується замість обраної, доки графік на весь екран. */
  function curSym() { return IW.view || IW.sel; }
  function iwKey(o) { o = o || IW; return [o.view || o.sel, o.tf, o.ob_tf, o.vob_tf, o.poc_days, o.poc_tf, o.hl_tf, o.sbr_tf, o.shl_tf, o.show_anom ? 1 : 0].join("|"); }
  function sbrTfOk(tf) { return SBR_TFS.indexOf(String(tf || "").toLowerCase()) >= 0; }
  function sbrEff() { return SBR_CHART_TFS.indexOf(IW.sbr_tf) >= 0 ? IW.sbr_tf : "1h"; }
  function sbrCtl() {
    var on = !!IW.show_sbr;
    return '<span class="iw-sel s-sbr"><button type="button" data-layer="show_sbr" class="ly-sbr ' + (on ? "on" : "") + '" title="SBR — Session Band Reversal: розворот від межі волатильної смуги">SBR</button>' +
      '<select id="iw-sbr-tf" title="TF сигналів SBR: 15M (лише Score 100%), 1H або 4H (позначка стоїть на свічці графіка, де сигнал спрацював)" aria-label="Таймфрейм SBR"' + (on ? "" : " disabled") + ">" +
      SBR_CHART_TFS.map(function (tf) { return '<option value="' + tf + '"' + (tf === sbrEff() ? " selected" : "") + ">" + tfLbl(tf) + "</option>"; }).join("") + "</select></span>";
  }

  function tfLbl(tf) {
    tf = String(tf || "").toLowerCase();
    if (tf === "off") return "вимк.";
    return /[hd]$/.test(tf) ? tf.toUpperCase() : tf;
  }
  function tfWord(tf) {
    var m = String(tf || "").toLowerCase().match(/^(\d+)([mhd])$/);
    if (!m) return String(tf || "").toUpperCase();
    return m[1] + " " + ({ m: "Min", h: "H", d: "D" })[m[2]];
  }
  function fmtVol(v, dp) {
    v = Number(v); dp = dp == null ? 2 : dp;
    if (!isFinite(v) || v <= 0) return "";
    if (v >= 1e9) return (v / 1e9).toFixed(dp) + "B";
    if (v >= 1e6) return (v / 1e6).toFixed(dp) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(dp) + "K";
    return v >= 10 ? String(Math.round(v)) : v.toFixed(2);
  }

  function pdBadge(pd) {
    if (!pd) return '<span class="bdg mute" title="Premium / Discount ще розраховується">PD —</span>';
    var name = pd.zone === "discount" ? "Discount" : (pd.zone === "premium" ? "Premium" : "Equilibrium");
    var cls = pd.zone === "discount" ? "long" : (pd.zone === "premium" ? "short" : "mute");
    return '<span class="bdg hb ' + cls + '" title="Позиція ціни в дилінг-діапазоні ' + pd.tf + ': Premium — зона продажу, Discount — зона покупки, Equilibrium — 50%"><span class="d"></span>' +
      '<span class="hb-z">' + name + '</span><span class="hb-v">' + Math.round(pd.pct) + '%</span>' +
      '<span class="hb-tf">' + esc(pd.tf) + "</span></span>";
  }

  function pocBadge(poc, state) {
    // 16.12: POC вимкнено → у шапці лише кнопка, жодних (навіть приглушених) значень
    if (!IW.show_poc) return "";
    if (!poc) {
      var t = state === "none" ? "POC немає даних" : "POC ⏳";
      return '<span class="bdg mute" title="Volume Profile: POC розраховується">' + t + "</span>";
    }
    var d = poc.dist_pct, rel = poc.rel;
    var cls = rel === "above" ? "short" : (rel === "below" ? "long" : "mute");
    var hint = rel === "above" ? "ціна над POC — перевага SHORT (mean reversion)" : (rel === "below" ? "ціна під POC — перевага LONG (mean reversion)" : "ціна на POC — баланс");
    var tip = "POC (Point of Control) — рівень максимального обсягу за " + poc.days + " дн · " + hint;
    // 14.12: підпис «POC» дає кнопка-перемикач поруч (у шапці) — тут лише значення
    return '<span class="bdg hb ' + cls + '" title="' + esc(tip) + '">' +
      '<span class="hb-px">' + fmtPrice(poc.poc).replace("$", "") + "</span>" +
      (d == null ? "" : '<span class="hb-v">' + (d >= 0 ? "+" : "") + Number(d).toFixed(2) + "%</span>") +
      '<span class="hb-tf">' + esc(poc.days) + "д·" + esc(poc.tf) + "</span></span>";
  }

  function sbrMove(side, trigger, price) {
    var tr = Number(trigger), px = Number(price);
    if (!(tr > 0) || !(px > 0)) return null;
    var pct = (px - tr) / tr * 100;
    var fav = Math.abs(pct) < 1e-9 ? null : (side === "LONG" ? pct > 0 : (side === "SHORT" ? pct < 0 : null));
    return { pct: pct, fav: fav };
  }

  function p2(n) { return ("0" + n).slice(-2); }
  function locHM(sec) { var d = new Date(sec * 1000); return p2(d.getHours()) + ":" + p2(d.getMinutes()); }
  function sct(s) { return s ? (s.ct || 0) : 0; }
  function locDM(sec) { var d = new Date(sec * 1000); return p2(d.getDate()) + "." + p2(d.getMonth() + 1); }
  var LOC_MON = ["січ", "лют", "бер", "кві", "тра", "чер", "лип", "сер", "вер", "жов", "лис", "гру"];
  function locTick(t, type) {
    var d = new Date(t * 1000);
    if (type === 0) return String(d.getFullYear());
    if (type === 1) return LOC_MON[d.getMonth()];
    if (type === 2) return String(d.getDate());
    if (type === 4) return locHM(t) + ":" + p2(d.getSeconds());
    return locHM(t);
  }
  function locFull(t) { return locDM(t) + "." + String(new Date(t * 1000).getFullYear()).slice(-2) + " " + locHM(t); }

  function sbrLastBadge(tf, s, price) {
    var T = tf.toUpperCase();
    if (!s) return '<span class="bdg mute sbr-last" title="SBR ' + T + ': сигнал розраховується">SBR ' + T + " ⏳</span>";
    if (s.none) return '<span class="bdg mute sbr-last" title="SBR ' + T + ': активного сигналу немає">SBR ' + T + " —</span>";
    var lg = s.side === "LONG", m = sbrMove(s.side, s.trigger, price);
    var cls = !m || m.fav == null ? "mute" : (m.fav ? "long" : "short");
    var pct = m ? (m.pct >= 0 ? "+" : "") + m.pct.toFixed(2) + "%" : "—";
    var tip = "Останній сигнал SBR " + T + (s.n ? " #" + s.n : "") + " · спрацював " + (sct(s) ? locDM(sct(s)) + " " + locHM(sct(s)) : "") +
      " · Trigger " + fmtPrice(s.trigger) + (s.score != null ? " · Score " + Number(s.score).toFixed(1) + "%" : "") +
      " → зараз " + (price ? fmtPrice(price) : "—") + " · " + (!m || m.fav == null ? "без руху" : (m.fav ? "у бік сигналу" : "проти сигналу"));
    return '<span class="bdg hb sbr-last ' + cls + '" title="' + esc(tip) + '">' +
      '<span class="hb-k k-sbr">SBR</span><span class="hb-tf">' + T + "</span>" +
      '<span class="sl-side ' + (lg ? "lg" : "sh") + '">' + (lg ? "▲ LONG" : "▼ SHORT") + "</span>" +
      '<span class="sl-pct">' + pct + "</span></span>";
  }

  function iwMsg(t, err) {
    var el = $("#iw-msg");
    if (el) { el.textContent = t || ""; el.className = "iw-msg" + (err ? " err" : ""); }
  }

  function livePx(sym) {
    var c = IW.coin;
    if (c && c.symbol === sym && c.ohlc && c.ohlc.length) return c.ohlc[c.ohlc.length - 1].close;
    return (IW.rows[sym] || {}).price;
  }
  function dirCls(sym) {
    var c = (IW.rows[sym] || {}).chg24;
    return c == null ? "" : (c > 0 ? " up" : (c < 0 ? " dn" : ""));
  }

  var MM_SYMS = ["BTCUSDT"];
  function mmCls(sym) {
    if (MM_SYMS.indexOf(sym) < 0) return "";
    var m = (IW.rows[sym] || {}).mm;
    if (!m) return "";
    return m.dir === "LONG" ? " mm-long" : (m.dir === "SHORT" ? " mm-short" : "");
  }
  /* 02.12: невеличка позначка біля назви BTC — реагує ЛИШЕ на LONG / SHORT
     показника бота «VSV-бабло» (⚖ рівновага або немає даних → позначки немає).
     Джерело — те саме поле r.mm, що й колір назви. */
  function mmMarkInner(sym) {
    if (MM_SYMS.indexOf(sym) < 0) return "";
    var m = (IW.rows[sym] || {}).mm;
    if (!m || (m.dir !== "LONG" && m.dir !== "SHORT")) return "";
    var L = m.dir === "LONG";
    return '<span class="iw-mm-mark ' + (L ? "long" : "short") + '">' + (L ? "▲" : "▼") + "</span>";
  }
  function mmMark(sym) {
    if (MM_SYMS.indexOf(sym) < 0) return "";
    return '<span class="iw-mm-slot" title="' + esc(mmTip(sym)) + '">' + mmMarkInner(sym) + "</span>";
  }
  function mmTip(sym) {
    if (MM_SYMS.indexOf(sym) < 0) return sym;
    var m = (IW.rows[sym] || {}).mm;
    if (!m) return "VSV (ліквідність): даних немає";
    if (m.dir === "LONG") return "VSV (ліквідність): кластери ліквідацій над ціною — тяга вгору, перевага LONG · сила " + m.str + "%";
    if (m.dir === "SHORT") return "VSV (ліквідність): кластери ліквідацій під ціною — тяга вниз, перевага SHORT · сила " + m.str + "%";
    return "VSV (ліквідність) ⚖ баланс — вираженої тяги немає · сила " + m.str + "%";
  }

  var IW_SORT = "default";
  try { IW_SORT = localStorage.getItem("vsv_watchlist_sort") || "default"; } catch (e) {}
  function renderList() {
    var host = $("#iw-list");
    if (!host) return;
    var _stk = WL_MKT === "stock", _lst = wlList();
    var c = $("#iw-count"); if (c) c.textContent = _lst.length + " / " + (_stk ? IW.smax : IW.max);
    wlMktPaint();
    if (!_lst.length) {
      host.innerHTML = '<div class="iw-empty">' + (_stk ? "Список порожній — додайте актив вище (EURUSD, XAUUSD, NAS100, GER40…)." : "Список порожній — додайте монету вище.") + '</div>';
      return;
    }
    var oldIcons = {};
    host.querySelectorAll(".coin-ic[data-coin]").forEach(function (el) { oldIcons[el.getAttribute("data-coin")] = el; });
    var sorted = _lst.slice();
    if (IW_SORT === "name") sorted.sort(function (a, b) { return a.localeCompare(b); });
    if (IW_SORT === "price") sorted.sort(function (a, b) { return (Number(livePx(b)) || 0) - (Number(livePx(a)) || 0); });
    if (IW_SORT === "change") sorted.sort(function (a, b) { var av = Number((IW.rows[a] || {}).chg24), bv = Number((IW.rows[b] || {}).chg24); return (isFinite(bv) ? bv : -Infinity) - (isFinite(av) ? av : -Infinity); });
    vsvPreserveScroll(host, function () {
    host.innerHTML = sorted.map(function (sym) {
      var r = IW.rows[sym] || {};
      var ext = r.src === "ext" ? '<small title="Поза WATCHLIST бота — розрахунок окремим потоком">🛰</small>' : "";
      if (isStock(sym)) { var _ss = stkState(r); ext = _ss.known ? '<small class="stk-st ' + (_ss.open ? "open" : "closed") + '" data-stk="' + esc(sym) + '" title="' + (_ss.open ? "Ринок відкритий" : (isIdx(sym) ? "Ринок закритий · за розкладом біржі індексу" : "Ринок закритий · Forex: нд 17:00 – пт 17:00 Нью-Йорк")) + '">●</small>' : ""; }
      var chg = r.chg24, bell = bellHTML(sym);
      var chgHtml = chg == null ? '<span class="iw-chg">—</span>'
        : '<span class="iw-chg ' + (chg > 0 ? "up" : (chg < 0 ? "dn" : "")) + '" title="Зміна за 24 год">' +
          (chg > 0 ? "+" : "") + Number(chg).toFixed(2) + "%</span>";
      return '<div class="iw-row' + (sym === IW.sel ? " sel" : "") + '" data-sym="' + esc(sym) + '">' +
        '<div class="iw-main"><span class="iw-sym' + mmCls(sym) + '" title="' + esc(mmTip(sym)) + '">' + coinIcon(sym) + '<b class="' + (r.src && r.src !== "ext" && r.src !== "stock" ? "in-bot" : "") + '"' + (isStock(sym) && r.name ? ' title="' + esc(r.name) + '"' : "") + '>' + esc(symLabel(sym)) + '</b><small>' + (isStock(sym) ? esc(stkQuote(sym)) : "USDT") + '</small>' + (isStock(sym) ? "" : mmMark(sym)) + ext + "</span>" +
        '<span class="iw-quote"><span class="iw-price' + dirCls(sym) + '">' + (livePx(sym) ? fmtPrice(livePx(sym)) : "—") + "</span>" + chgHtml + '</span></div>' +
        bell.btn + '<button class="iw-del" data-del="' + esc(sym) + '" title="Видалити з WATCHLIST">×</button>' + bell.menu +
        (r.err ? '<div class="iw-err" title="' + esc(r.err) + '">⚠ ' + esc(r.err) + "</div>" : "") + "</div>";
    }).join("");
    keepCoinIcons(host, oldIcons);
    });
  }

  /* Live-оновлення лише другого рядка: назва, іконка, дзвоник і весь
     перший рядок DOM не перестворюються та не перемальовуються. */
  function renderQuotes() {
    var host = $("#iw-list"); if (!host) return;
    host.querySelectorAll(".iw-row[data-sym]").forEach(function (row) {
      var sym = row.getAttribute("data-sym"), r = IW.rows[sym] || {}, px = livePx(sym);
      var name = row.querySelector(".iw-sym");
      if (name) {
        var title = mmTip(sym);
        if (name.title !== title) name.title = title;
        name.classList.toggle("mm-long", !!(r.mm && r.mm.dir === "LONG"));
        name.classList.toggle("mm-short", !!(r.mm && r.mm.dir === "SHORT"));
        var slot = name.querySelector(".iw-mm-slot");
        if (slot) {
          var mk = mmMarkInner(sym);
          if (slot.innerHTML !== mk) slot.innerHTML = mk;
          if (slot.title !== title) slot.title = title;
        }
      }
      var price = row.querySelector(".iw-price"), chgEl = row.querySelector(".iw-chg");
      if (price) {
        var pt = px ? fmtPrice(px) : "—", pc = "iw-price" + dirCls(sym);
        if (price.textContent !== pt) price.textContent = pt;
        if (price.className !== pc) price.className = pc;
      }
      var chg = r.chg24;
      if (!chgEl && chg != null) {
        chgEl = document.createElement("span"); chgEl.className = "iw-chg";
        var quote = row.querySelector(".iw-quote"); if (quote) quote.appendChild(chgEl);
      }
      if (chgEl) {
        var ct = chg == null ? "—" : (chg > 0 ? "+" : "") + Number(chg).toFixed(2) + "%";
        var cc = "iw-chg" + (chg > 0 ? " up" : chg < 0 ? " dn" : "");
        if (chgEl.textContent !== ct) chgEl.textContent = ct;
        if (chgEl.className !== cc) chgEl.className = cc;
        if (chg == null) chgEl.removeAttribute("title"); else chgEl.title = "Зміна ціни за ~24 год";
      }
    });
    /* Живе сортування — переміщенням тих самих рядків, без innerHTML. */
    if (IW_SORT === "price" || IW_SORT === "change") {
      var rows = Array.prototype.slice.call(host.querySelectorAll(".iw-row[data-sym]")), previous = rows.slice();
      rows.sort(function (a, b) {
        var sa = a.getAttribute("data-sym"), sb = b.getAttribute("data-sym");
        if (IW_SORT === "price") return (Number(livePx(sb)) || 0) - (Number(livePx(a)) || 0);
        var av = Number((IW.rows[sa] || {}).chg24), bv = Number((IW.rows[sb] || {}).chg24);
        return (isFinite(bv) ? bv : -Infinity) - (isFinite(av) ? av : -Infinity);
      });
      var changed = rows.some(function (row, i) { return row !== previous[i]; });
      if (changed) rows.forEach(function (row) { host.appendChild(row); });
    }
  }

  var sortSelect = $("#iw-sort");
  if (sortSelect) {
    if (["default", "name", "price", "change"].indexOf(IW_SORT) < 0) IW_SORT = "default";
    sortSelect.value = IW_SORT;
    sortSelect.addEventListener("change", function () { IW_SORT = sortSelect.value; try { localStorage.setItem("vsv_watchlist_sort", IW_SORT); } catch (e) {} renderList(); });
  }

  function bellHTML(sym) {
    var okS = pOk("ntf_sbr"), okA = pOk("ntf_anom") && !isStock(sym);   // 💱 Forex / індекси — лише SBR
    if (!okS && !okA) return { btn: "", menu: "" };      // 🛡 нічого не дозволено
    var tfs = okS ? (IW.sbr[sym] || []) : [];
    var an = okA && (IW.anom || []).indexOf(sym) >= 0;
    var on = tfs.length > 0 || an;
    var lbl = tfs.map(function (t) { return String(t).toUpperCase(); }).join("+") + (an ? (tfs.length ? "+" : "") + "AN" : "");
    var tip = on ? "У Telegram по " + sym + ": " + (tfs.length ? "SBR " + tfs.map(function (t) { return String(t).toUpperCase(); }).join("+") : "") +
      (an ? (tfs.length ? " · " : "") + "Аномалії обсягу" : "") : "Отримувати сигнали по " + sym + " у Telegram";
    var menu = IW.bellOpen === sym
      ? '<div class="iw-bell-menu" data-bellmenu="' + esc(sym) + '">' +
          '<div class="t ntf-label">' + uiIcon("i-bell") + esc(isStock(sym) ? stkTicker(sym) : sym.replace(/USDT$/, "")) + "</div>" +
          (okS ? '<div class="t t2">SBR у Telegram</div><div class="iw-bell-tfs">' + SBR_TFS.map(function (tf) {
            return '<label><input type="checkbox" data-belltf="' + tf + '"' + (tfs.indexOf(tf) >= 0 ? " checked" : "") + "> " + tf.toUpperCase() + "</label>";
          }).join("") + "</div>" : "") +
          (okA ? '<div class="t t2">Аномалії обсягу у Telegram</div>' +
          '<label class="iw-bell-anom" title="Сетап на вхід за order flow: сценарій ШІ підтверджено (climax / абсорбція / follow-through), тригер свіжий — не старший за 2 свічки, фон order flow за 6 год не проти позиції."><input type="checkbox" data-bellanom="1"' + (an ? " checked" : "") + '><span class="iw-bell-anom-t">сценарій входу<small>LONG / SHORT</small></span></label>' +
          (an ? '<div class="iw-bell-fmt" title="Формат алерту в Telegram (для всіх інструментів): коротке — напрямок, інструмент, ціна сигналу й сетап; повне — ще й етапи сетапу та фон order flow за 6 год.">' +
            ["short", "full"].map(function (f) {
              return '<button type="button" data-bellanomfmt="' + f + '" class="' + ((IW.anom_fmt || "short") === f ? "on" : "") + '">' + (f === "short" ? "коротке" : "повне") + "</button>";
            }).join("") + "</div>" : "") : "") +
          (IW.tg_linked ? "" : '<div class="w">Telegram не прив’язано — сигнали не дійдуть. <button class="tglink-btn" data-tglink="1">' + uiIcon("i-link") + 'Привʼязати</button></div>') +
          '<div class="n">Сигнали приходять у ваш особистий чат із ботом: SBR — після закриття бару, ⚠ — щойно склався сценарій входу.</div></div>'
      : "";
    return { btn: '<span class="iw-bell-wrap"><button type="button" class="iw-bell' + (on ? " on" : "") +
      '" data-bell="' + esc(sym) + '" title="' + esc(tip) + '"><svg class="iw-bell-ic" aria-hidden="true"><use href="#i-bell"/></svg>' +
      (lbl ? "<small>" + esc(lbl) + "</small>" : "") + "</button></span>", menu: menu };
  }

  var TF_LAST_KEY = "vsv_tf_last";
  function tfLast(k) {
    var d = k === "vob_tf" ? "15m" : "1h", L = k === "ob_tf" ? OB_TFS : (k === "hl_tf" ? HL_TFS : VOB_TFS);
    try { var v = (JSON.parse(localStorage.getItem(TF_LAST_KEY) || "{}") || {})[k]; if (L.indexOf(v) >= 0) return v; } catch (e) {}
    return d;
  }
  function tfLastSet(k, v) {
    try { var o = JSON.parse(localStorage.getItem(TF_LAST_KEY) || "{}") || {}; o[k] = v; localStorage.setItem(TF_LAST_KEY, JSON.stringify(o)); } catch (e) {}
  }

  function renderTfBar() {
    var host = $("#iw-tfs");
    if (host) host.innerHTML = CHART_TFS.map(function (tf) {
      return '<button type="button" data-tf="' + tf + '" class="' + (tf === IW.tf ? "on" : "") + '">' + tfLbl(tf) + "</button>";
    }).join("");
    ["ob_tf", "vob_tf"].forEach(function (k) {
      var on = IW[k] !== "off", bt = $("#iw-" + k.replace("_tf", "") + "-on");
      if (bt) { bt.className = "iw-tgl" + (on ? " on" : ""); bt.setAttribute("aria-pressed", on ? "true" : "false"); }
      var se = $("#iw-" + k.replace("_", "-")); if (se) se.disabled = !on;
    });
    var opt = function (list, cur) {
      if (cur === "off") cur = tfLast(list === OB_TFS ? "ob_tf" : "vob_tf");
      return list.map(function (tf) { return '<option value="' + tf + '"' + (tf === cur ? " selected" : "") + ">" + tfLbl(tf) + "</option>"; }).join("");
    };
    var o = $("#iw-ob-tf"); if (o) o.innerHTML = opt(OB_TFS, IW.ob_tf);
    var v = $("#iw-vob-tf"); if (v) v.innerHTML = opt(VOB_TFS, IW.vob_tf);
    var pd = $("#iw-poc-days");
    if (pd) pd.innerHTML = POC_DAYS.map(function (n) { return '<option value="' + n + '"' + (n === Number(IW.poc_days) ? " selected" : "") + ">" + n + " дн</option>"; }).join("");
    var pt = $("#iw-poc-tf");
    if (pt) pt.innerHTML = POC_TFS.map(function (tf) { return '<option value="' + tf + '"' + (tf === IW.poc_tf ? " selected" : "") + ">" + tfLbl(tf) + "</option>"; }).join("");
    var pb = $("#iw-poc-on");
    if (pb) { pb.className = "iw-tgl ly-poc" + (IW.show_poc ? " on" : ""); pb.setAttribute("aria-pressed", IW.show_poc ? "true" : "false"); }
    if (pd) pd.disabled = !IW.show_poc; if (pt) pt.disabled = !IW.show_poc;
    var lay = $("#iw-layers");
    if (lay) lay.innerHTML =
      (pOk("ly_imb") ? '<button type="button" data-layer="show_imb" class="ly-imb ' + (IW.show_imb ? "on" : "") + '" title="FVG — Fair Value Gap (імбаланс) з розкладом обсягу покупців / продавців">FVG</button>' : "") +
      (pOk("ly_sbr") ? sbrCtl() : "") +
      // ⚠ 15.12: кнопку «⚠ Сигнали» з панелі графіка приховано (сповіщення й шар аномалій вимкнено)
      (ANOM_LAYER_ON && pOk("ly_anom") ? '<button type="button" data-layer="show_anom" class="ly-anom ' + (IW.show_anom ? "on" : "") + '" title="⚠ Сетапи на вхід за аномаліями обсягу (ті самі, що в Telegram): B — Buy / LONG, S — Sell / SHORT. Маркери накопичуються з моменту, коли інструмент узято на моніторинг (графік із цим шаром, Пружини або підписки).">⚠ Сигнали</button>' : "");
    // 14.12: структура графіка — у ВЕРХНЬОМУ ряду, поруч із Long / Short
    var top = $("#iw-layers-top");
    if (top) {
      top.innerHTML =
        (pOk("ly_struct") ? '<button type="button" data-layer="show_struct" class="ly-struct ' + (IW.show_struct ? "on" : "") + '" title="Структура — CHoCH / BOS (зміна і продовження структури ринку)">CHoCH/BOS</button>' : "") +
        (pOk("ly_hl") ? hlCtl() : "") +
        (pOk("ly_shl") ? shlCtl() : "") +
        (pOk("sec_signals") ? qmBtn() : "");
      zdBtnPlace();
    }
    liqUi();
  }

  /* 16.12: кнопка QM — три стани монети з одного погляду:
       ▲/▼ СЕТАП  — монета в таблиці Quasimodo (патерн пройшов перевірку VOB бота);
       ● УГОДА    — по монеті відкрита угода QM (карта патерну збережена в угоді);
       історія    — є збережені карти патернів / закритих угод QM;
       немає      — нічого: кнопка приглушена, клік лише пояснює.
     «Увімкнено» = на графіку ЗАРАЗ намальована карта QM цієї монети (і коли її
     відкрито подвійним кліком із таблиці) — стан не розходиться з малюнком.
     Проти банера VSV-Trend → бурштинова мітка ⚠. */
  var QMI = {};                       // SYM → {at, maps, busy}
  var QMI_TTL = 60000;
  function qmSetupOf(sym) {
    var S = String(sym || "").toUpperCase(), rows = (typeof QM !== "undefined" && QM && QM.rows) || [];
    for (var i = 0; i < rows.length; i++) if (String(rows[i].symbol || "").toUpperCase() === S) return rows[i];
    return null;
  }
  function qmProbe(sym, force) {
    var S = String(sym || "").toUpperCase(); if (!S || !pOk("sec_signals")) return Promise.resolve(null);
    var c = QMI[S], now = Date.now();
    if (c && (c.busy || (!force && now - c.at < QMI_TTL))) return c.busy || Promise.resolve(c);
    var pr = api("/api/info/qm-map?hist=1&symbol=" + encodeURIComponent(S)).then(function (d) {
      QMI[S] = { at: Date.now(), maps: (d && d.maps) || [], tf: d && d.tf };
      if (curSym() === S) qmBtnPaint();
      return QMI[S];
    }).catch(function () { QMI[S] = { at: Date.now(), maps: [], err: true }; if (curSym() === S) qmBtnPaint(); return QMI[S]; });
    QMI[S] = Object.assign({}, c || { at: 0, maps: [] }, { busy: pr });
    return pr;
  }
  function qmState(sym) {
    var S = String(sym || "").toUpperCase(), r = qmSetupOf(S), c = QMI[S] || null, maps = (c && c.maps) || [];
    var tr = maps.filter(function (m) { return m && m.src === "trade" && m.open; })[0];
    var qmap = (typeof QM !== "undefined" && QM && QM.map) || "";
    var shown = !!(qmap && qmap.split("|")[0] === S);
    var against = (r && (r.trend || r.trend_now) === "against") || (tr && tr.trend === "against");
    var n = maps.length + (r && !maps.some(function (m) { return m.key === r.key && m.side === r.side; }) ? 1 : 0);
    if (r) return { k: "setup", side: r.side, row: r, shown: shown, against: against, n: n };
    if (tr) return { k: "trade", side: tr.side, map: tr, shown: shown, against: against, n: n };
    if (maps.length) return { k: "hist", side: maps[maps.length - 1].side, map: maps[0], shown: shown, against: against, n: n };
    return { k: c && !c.busy ? "none" : "probe", shown: shown, against: false, n: 0 };
  }
  function qmBtn() {
    var S = curSym(), st = qmState(S), L = st.side === "LONG";
    if (st.k === "probe") qmProbe(S);
    var badge = "", tip;
    if (st.k === "setup") { badge = '<span class="qm-b-st ' + (L ? "l" : "s") + '">' + (L ? "▲ LONG" : "▼ SHORT") + "</span>"; tip = "QM — є сетап Quasimodo: " + (L ? "▲ LONG" : "▼ SHORT") + " (пройшов перевірку VOB бота)"; }
    else if (st.k === "trade") { badge = '<span class="qm-b-st ' + (L ? "l" : "s") + '">● угода</span>'; tip = "QM — по монеті відкрита угода Quasimodo " + (L ? "LONG" : "SHORT"); }
    else if (st.k === "hist") { badge = '<span class="qm-b-st h">' + st.n + '</span>'; tip = "QM — в архіві є патерни Quasimodo по монеті: " + st.n; }
    else if (st.k === "probe") { badge = '<span class="qm-b-st h">…</span>'; tip = "QM — перевіряємо патерни по монеті"; }
    else tip = "QM — по цій монеті немає ні сетапу, ні угод Quasimodo";
    if (st.against) {
      badge += '<span class="qm-b-warn" aria-hidden="true"><svg viewBox="0 0 16 16"><path d="M8 1.4 15 14H1L8 1.4Z"/><path d="M7 5h2v4.5H7V5Zm0 5.4h2v2H7v-2Z" fill="var(--surface)"/></svg><small>AGAINST TREND</small></span>';
      tip += "\n⚠ Проти тренду VSV-Trend — TP-1 на ½ шляху QML → точка 4";
    }
    if (st.n > 1 && st.k !== "hist") badge += '<span class="qm-b-st h">' + st.n + '</span>';
    tip += st.k === "none" || st.k === "probe" ? "" : (st.shown ? "\nКлік — прибрати патерни з графіка" : "\nКлік — уся історія патернів QM монети на графіку");
    var cls = "ly-qm qm-k-" + st.k + (st.shown ? " on" : "") + (st.k === "none" ? " none" : "") + (st.against ? " qm-ag" : "");
    return '<button type="button" data-layer="show_qm" class="' + cls + '" aria-pressed="' + (st.shown ? "true" : "false") + '" title="' + esc(tip) + '">' +
      uiIcon("i-qm", "qm-b-ic") + "<b>QM</b>" + badge + "</button>";
  }
  function qmBtnPaint() {
    var b = document.querySelector('#iw-layers-top [data-layer="show_qm"]'); if (!b) return;
    var w = document.createElement("span"); w.innerHTML = qmBtn();
    var nb = w.firstChild; if (nb && nb.outerHTML !== b.outerHTML) b.parentNode.replaceChild(nb, b);
  }
  /* клік по кнопці QM: показати / прибрати карту, інакше — пояснити, чому нічого немає */
  function qmBtnClick() {
    var S = curSym(), st = qmState(S);
    if (st.shown) { qmMapDraw(null); IW.show_qm = false; qmBtnPaint(); return; }
    var b = document.querySelector('#iw-layers-top [data-layer="show_qm"]');
    if (b) b.classList.add("busy");
    /* 21.12: кнопка показує ВСЮ історію патернів монети (архів сервера + живий
       сетап + угоди); вимкнено за замовчуванням — лише позначка, що архів є. */
    qmProbe(S, true).then(function (c) {
      if (b) b.classList.remove("busy");
      var maps = ((c && c.maps) || []).slice(), r = qmSetupOf(S);
      if (r && !maps.some(function (m) { return m.key === r.key && m.side === r.side; })) maps.push(r);
      if (!maps.length) { recToast(recT("По цій монеті немає збереженого патерну QM"), true); qmBtnPaint(); return; }
      if (curSym() !== S) return;
      qmMapDrawAll(S, maps, (c && c.tf) || (QM.meta || {}).tf);
    });
  }
  // 🏁 High/Low + вибір TF (24.11, як у HH/HL і SBR).
  function shlCtl() {
    var on = !!IW.show_shl;
    return '<span class="iw-sel s-shl"><button type="button" data-layer="show_shl" class="ly-shl ' + (on ? "on" : "") + '" title="Strong / Weak High і Low — межі дилінг-діапазону (Weak — ціль ліквідності, Strong — захищений екстремум)">High/Low</button>' +
      '<select id="iw-shl-tf" title="Таймфрейм High/Low" aria-label="Таймфрейм High/Low"' + (on ? "" : " disabled") + ">" +
      HL_TFS.map(function (tf) { return '<option value="' + tf + '"' + (tf === IW.shl_tf ? " selected" : "") + ">" + tfLbl(tf) + "</option>"; }).join("") + "</select></span>";
  }

  // 📈 Кнопка HH/HL + вибір TF (поруч з IMB). Вимкнено = hl_tf "off" (сервер не рахує).
  function hlCtl() {
    var on = IW.hl_tf !== "off", cur = on ? IW.hl_tf : tfLast("hl_tf");
    return '<span class="iw-sel s-hl"><button type="button" id="iw-hl-on" class="iw-tgl ly-hl' + (on ? " on" : "") + '" data-tgl="hl_tf" aria-pressed="' + (on ? "true" : "false") +
      '" title="Ринкова структура: HH / HL — висхідна (bullish), LH / LL — низхідна (bearish)">HH/HL</button>' +
      '<select id="iw-hl-tf" title="Таймфрейм HH/HL" aria-label="Таймфрейм HH/HL"' + (on ? "" : " disabled") + ">" +
      HL_TFS.map(function (tf) { return '<option value="' + tf + '"' + (tf === cur ? " selected" : "") + ">" + tfLbl(tf) + "</option>"; }).join("") + "</select></span>";
  }

  /* 14.12: стан кнопок графіка на старті інфосайту: чистий 1H, VOB / OB / HH-HL / IMB / POC
     вимкнені, CHoCH/BOS і High/Low — увімкнені. */
  // 16.12: POC — разовий (деф. вимкнено, вибір не зберігаємо, нова монета → вимкнено)
  var CHART_BOOT = { tf: "1h", ob_tf: "1h", vob_tf: "off", hl_tf: "off", show_imb: true, show_shl: true, show_struct: true, show_poc: false };   // 21.12: старт — 1H · OB 1H · FVG
  function chartKeysNow() {
    var o = {}; Object.keys(CHART_BOOT).forEach(function (k) { o[k] = IW[k]; }); return o;
  }
  function applyMine(d) {
    if (!d) return;
    try { fndApplyMine(d); } catch (e) {}
    IW.wl = d.wl || []; IW.max = d.max || IW.max;
    if (Array.isArray(d.swl)) IW.swl = d.swl.slice();
    if (d.swl_max) IW.smax = d.swl_max;
    if (d.sig_show) {
      var _sel = sigPick(d.sig_show);
      SIG_SHOW = sigOne(_sel);
      try { localStorage.setItem("vsv_sig_source", _sel); } catch (e) {}
      sigShowApply();
    }
    // ✏️ 01.12: малюнки — свої в кожного користувача; прибрана з WATCHLIST монета → без малюнків
    try { if (window.VSV_TOOLS && window.VSV_TOOLS.syncWl) window.VSV_TOOLS.syncWl(IW.wl.concat(IW.swl || [])); } catch (e) {}
    /* 14.12: на старті інфосайту — ЧИСТИЙ графік 1H: усі шари вимкнені,
       збережений вибір кнопок графіка на старті не застосовується. */
    if (IW.cleanBoot) {
      IW.cleanBoot = false; IW.chartOwn = true;
      d = Object.assign({}, d, CHART_BOOT);
    } else if (IW.chartOwn) {
      // 14.12: кнопки графіка в цій сесії — лише клік людини; збережений на сервері
      // вибір більше НЕ повертає їх (раніше VOB «вмикався сам» після першого ж запиту).
      d = Object.assign({}, d, chartKeysNow());
    }
    var changed = iwKey({ view: IW.view, sel: d.sel, tf: d.tf || IW.tf, ob_tf: d.ob_tf || IW.ob_tf, vob_tf: d.vob_tf || IW.vob_tf, poc_days: d.poc_days || IW.poc_days, poc_tf: d.poc_tf || IW.poc_tf, hl_tf: d.hl_tf || IW.hl_tf, sbr_tf: d.sbr_tf || IW.sbr_tf, shl_tf: d.shl_tf || IW.shl_tf, show_anom: IW.show_anom }) !== iwKey();
    IW.sel = d.sel || "";
    if (d.tf) IW.tf = d.tf;
    if (d.ob_tf) IW.ob_tf = d.ob_tf;
    if (d.vob_tf) IW.vob_tf = d.vob_tf;
    if (d.hl_tf) IW.hl_tf = d.hl_tf;
    if (d.sbr_tf) IW.sbr_tf = d.sbr_tf;
    if (d.poc_days) IW.poc_days = Number(d.poc_days);
    if (d.poc_tf) IW.poc_tf = d.poc_tf;
    if (typeof d.show_imb === "boolean") IW.show_imb = d.show_imb;
    if (typeof d.show_shl === "boolean") IW.show_shl = d.show_shl;
    if (typeof d.show_struct === "boolean") IW.show_struct = d.show_struct;
    if (d.shl_tf) IW.shl_tf = d.shl_tf;
    if (d.sbr && typeof d.sbr === "object") IW.sbr = d.sbr;
    if (Array.isArray(d.anom)) IW.anom = d.anom.slice();
    if (d.anom_fmt) IW.anom_fmt = d.anom_fmt;
    if (Array.isArray(d.sbr_tfs) && d.sbr_tfs.length) SBR_TFS = d.sbr_tfs.slice();
    if (typeof d.tg_linked === "boolean") IW.tg_linked = d.tg_linked;
    if (d.perms) applyPerms(d.perms);
    recSetupTgPaint(d);
    if (typeof d.qm_tg === "boolean") { IW.qm_tg = d.qm_tg; qmTgPaint(); }
    renderList(); renderTfBar();
    if (changed) { IW.sig = ""; IW.coin = null; loadCoin(true); }
  }

  // 🛰 02.12: «СЕТАП» у VSV SIGNALS → особисто в Telegram — 🔔 у рядку КОНКРЕТНОЇ монети
  function recSetupTgPaint(d) {
    if (!Array.isArray(d.vsv_setup)) return;
    IW.vsvSetup = d.vsv_setup.slice();
    if (typeof REC !== "undefined" && REC && REC.rows) recRender();
  }
  // 🔕 07.12: сервер сам вимикає «СЕТАП» по монеті, що вийшла з таблиці (рух
  // відпрацьовано) — підписана монета поза таблицею → раз на 2 хв дочитуємо свій стан.
  var _recSetSyncAt = 0;
  function recSetupSync(rows) {
    if (!Array.isArray(IW.vsvSetup) || !IW.vsvSetup.length || !rows || !rows.length) return;
    var inT = {};
    rows.forEach(function (r) { inT[String(r.symbol || "").toUpperCase()] = 1; });
    if (!IW.vsvSetup.some(function (S) { return !inT[S]; })) return;
    if (Date.now() - _recSetSyncAt < 120000) return;
    _recSetSyncAt = Date.now();
    try { loadMine(); } catch (x) {}
  }
  function recSetBtn(r) {
    if (!Array.isArray(IW.vsvSetup)) return "";          // без входу — кнопки немає
    var S = String(r.symbol || "").toUpperCase(), on = IW.vsvSetup.indexOf(S) >= 0;
    var tip = on ? "СЕТАП → Telegram увімкнено для цієї монети · клік — вимкнути"
                 : "Клік — надсилати вам у Telegram появу «СЕТАП» по цій монеті (один сигнал на напрямок)";
    return '<button type="button" class="rec-set-btn' + (on ? " on" : "") + '" data-vsvset="' + esc(S) + '" aria-pressed="' + (on ? "true" : "false") + '" title="' + esc(recT(tip) + (on && IW.tg_linked === false ? "\n⚠ Telegram не прив’язано" : "")) + '"><svg aria-hidden="true"><use href="' + (on ? "#i-bell" : "#i-bell-off") + '"/></svg></button>';
  }
  document.addEventListener("click", function (e) {
    var b = e.target && e.target.closest ? e.target.closest("#rec-tbl [data-vsvset]") : null;
    if (!b) return;
    e.preventDefault(); e.stopPropagation();
    var S = b.getAttribute("data-vsvset"), on = (IW.vsvSetup || []).indexOf(S) < 0;
    saveMine({ vsv_setup: { symbol: S, on: on } });
  }, true);

  var mineBusy = false, mineVersion = 0;
  function saveMine(body) {
    mineVersion++;
    return apiPost("/api/me/watchlist", body).then(function (d) {
      if (d && d.error) iwMsg(d.error, true); else iwMsg("");
      applyMine(d); loadRows(); return d;
    }).catch(function () { iwMsg("не вдалося зберегти", true); });
  }

  function loadMine() {
    if (mineBusy) return Promise.resolve(null);
    mineBusy = true;
    var version = mineVersion;
    return api("/api/me/watchlist").then(function (d) {
      if (version === mineVersion) applyMine(d);
      return d;
    }).then(function (d) { mineBusy = false; return d; }, function (e) { mineBusy = false; throw e; });
  }

  var rowsBusy = false;
  function loadRows() {
    var _all = IW.wl.concat(IW.swl || []);
    if (rowsBusy || !_all.length || !pOk("sec_terminal")) return Promise.resolve(null);
    rowsBusy = true;
    return api("/api/info/rows?symbols=" + encodeURIComponent(_all.join(","))).then(function (d) {
      (d.rows || []).forEach(function (r) { IW.rows[r.symbol] = r; });
      renderQuotes(); renderHead();
      return d;
    }).catch(function () { return null; }).then(function (d) { rowsBusy = false; return d; });
  }

  var universeBusy = false;
  function loadUniverse() {
    if (universeBusy) return Promise.resolve(null);
    universeBusy = true;
    return api("/api/info/universe").then(function (d) {
      IW.universe = d.symbols || [];
      IW.stocks = d.stocks || [];
      wlDatalist();
      return d;
    }).catch(function () { return null; }).then(function (d) { universeBusy = false; return d; });
  }

  function wlDatalist() {
    var dl = $("#iw-universe"); if (!dl) return;
    if (WL_MKT === "stock") {
      dl.innerHTML = (IW.stocks || []).map(function (x) { return '<option value="' + esc(x.ticker) + '">' + esc(x.ticker + " · " + x.name) + "</option>"; }).join("");
    } else {
      dl.innerHTML = (IW.universe || []).map(function (s) { return '<option value="' + esc(s.replace(/USDT$/, "")) + '">' + esc(s) + "</option>"; }).join("");
    }
    var inp = $("#iw-add-in");
    if (inp) inp.placeholder = WL_MKT === "stock" ? "EURUSD, XAUUSD, NAS100, DAX…" : "Знайти або додати";
  }
  function wlMktPaint() {
    document.querySelectorAll("#iw-mkt [data-mkt]").forEach(function (b) {
      var on = b.getAttribute("data-mkt") === WL_MKT;
      b.classList.toggle("on", on); b.setAttribute("aria-selected", on ? "true" : "false");
      var n = b.querySelector(".iw-mkt-n"); if (n) n.textContent = String((b.getAttribute("data-mkt") === "stock" ? IW.swl || [] : IW.wl).length);
    });
  }
  document.addEventListener("click", function (e) {
    var b = e.target && e.target.closest ? e.target.closest("#iw-mkt [data-mkt]") : null;
    if (!b) return;
    WL_MKT = b.getAttribute("data-mkt") === "stock" ? "stock" : "crypto";
    try { localStorage.setItem("vsv_wl_mkt", WL_MKT); } catch (x) {}
    wlDatalist(); renderList();
  });
  document.addEventListener("submit", function (e) {
    if (!e.target || e.target.id !== "iw-add-form") return;
    e.preventDefault();
    var inp = $("#iw-add-in"); var v = (inp.value || "").trim();
    if (!v) return;
    inp.value = ""; saveMine(WL_MKT === "stock" ? { add: v, market: "stock" } : { add: v });
  });

  document.addEventListener("click", function (e) {
    if (!e.target.closest) return;
    var bell = e.target.closest("[data-bell]");
    if (bell) {
      e.stopPropagation();
      var bs = bell.getAttribute("data-bell");
      IW.bellOpen = IW.bellOpen === bs ? "" : bs;
      renderList(); return;
    }
    var fb = e.target.closest("[data-bellanomfmt]");
    if (fb) {
      e.stopPropagation();
      var fsym = fb.closest("[data-bellmenu]").getAttribute("data-bellmenu");
      IW.anom_fmt = fb.getAttribute("data-bellanomfmt");
      renderList();
      saveMine({ anom_fmt: IW.anom_fmt }).then(function () { IW.bellOpen = fsym; renderList(); });
      return;
    }
    if (e.target.closest("[data-bellmenu]")) { e.stopPropagation(); return; }
    if (IW.bellOpen) { IW.bellOpen = ""; renderList(); }
  }, true);

  document.addEventListener("change", function (e) {
    var ca = e.target && e.target.closest ? e.target.closest("[data-bellanom]") : null;
    if (!ca) return;
    var sym = ca.closest("[data-bellmenu]").getAttribute("data-bellmenu"), on = !!ca.checked;
    IW.anom = (IW.anom || []).filter(function (x) { return x !== sym; }).concat(on ? [sym] : []);
    saveMine({ anom: { symbol: sym, on: on } }).then(function () { IW.bellOpen = sym; renderList(); refreshNotify(); });
  });

  document.addEventListener("change", function (e) {
    var cb = e.target && e.target.closest ? e.target.closest("[data-belltf]") : null;
    if (!cb) return;
    var menu = cb.closest("[data-bellmenu]"); var sym = menu.getAttribute("data-bellmenu"); var tfs = [];
    menu.querySelectorAll("[data-belltf]").forEach(function (x) { if (x.checked) tfs.push(x.getAttribute("data-belltf")); });
    if (tfs.length) IW.sbr[sym] = tfs; else delete IW.sbr[sym];
    saveMine({ sbr: { symbol: sym, tfs: tfs } }).then(function () { IW.bellOpen = sym; renderList(); refreshNotify(); });
  });

  document.addEventListener("click", function (e) {
    var tfb = e.target.closest ? e.target.closest("#iw-tfs [data-tf]") : null;
    if (tfb) {
      var tf = tfb.getAttribute("data-tf");
      if (tf === IW.tf) return;
      IW.tf = tf; IW.sig = ""; IW.coin = null;
      renderTfBar(); loadCoin(true); saveMine({ tf: tf }); return;
    }
    var tg = e.target.closest ? e.target.closest("[data-tgl]") : null;
    if (tg) {
      var tk = tg.getAttribute("data-tgl");
      if (IW[tk] === "off") IW[tk] = tfLast(tk); else { tfLastSet(tk, IW[tk]); IW[tk] = "off"; }
      IW.sig = ""; renderTfBar(); loadCoin(false, true);
      var tb = {}; tb[tk] = IW[tk]; saveMine(tb); return;
    }
    var lyr = e.target.closest ? e.target.closest("#iw-layers [data-layer], #iw-layers-top [data-layer], #iw-poc-on") : null;
    if (lyr) {
      var k = lyr.getAttribute("data-layer");
      if (k === "show_qm") { qmBtnClick(); return; }      // 16.12: власна логіка кнопки QM
      IW[k] = !IW[k]; renderTfBar();
      if (k === "show_anom" || k === "show_poc" || k === "show_sbr") { IW.sig = ""; loadCoin(false, true); }   // ⚠ сигнали, POC (16.12) і SBR (21.12) сервер рахує лише з увімкненим шаром
      else if (IW.coin) drawCoin(IW.coin, false);
      // 01.12: SBR / ⚠ Сигнали — РАЗОВІ (на час перегляду монети), вибір не зберігаємо
      if (EPHEMERAL_LAYERS.indexOf(k) < 0) { var b = {}; b[k] = IW[k]; saveMine(b); }
      return;
    }
    var del = e.target.closest ? e.target.closest("[data-del]") : null;
    if (del) { e.stopPropagation(); saveMine({ remove: del.getAttribute("data-del") }); return; }
    var row = e.target.closest ? e.target.closest(".iw-row[data-sym]") : null;
    if (row) {
      var sym = row.getAttribute("data-sym");
      if (sym === IW.sel && !IW.view) return;
      IW.sel = sym; IW.view = ""; IW.sig = ""; IW.coin = null;
      renderList(); loadCoin(true); saveMine({ sel: sym });
    }
  });

  document.addEventListener("change", function (e) {
    var id = e.target && e.target.id;
    var MAP = { "iw-ob-tf": "ob_tf", "iw-vob-tf": "vob_tf", "iw-hl-tf": "hl_tf", "iw-sbr-tf": "sbr_tf", "iw-shl-tf": "shl_tf", "iw-poc-days": "poc_days", "iw-poc-tf": "poc_tf" };
    var k = MAP[id]; if (!k) return;
    IW[k] = k === "poc_days" ? Number(e.target.value) : e.target.value; IW.sig = "";
    if (k === "ob_tf" || k === "vob_tf" || k === "hl_tf") tfLastSet(k, e.target.value);
    loadCoin(false, true); var b = {}; b[k] = e.target.value; saveMine(b);
  });

  // ═══ 💧 ПРОФІЛЬ ЛІКВІДНОСТІ ════════════════════════════════════════════
  var LIQ_KEY = "vsv_liq_ui";
  var LIQ_BARS = [24, 48, 72, 120, 168, 240, 336, 504, 720, 1000];
  var LQ = { ex: "binance", bars: 168, res: "mid", on: false, sym: "", data: null, busy: 0, seq: 0 };
  try { var _lq = JSON.parse(localStorage.getItem(LIQ_KEY) || "{}"); if (_lq.ex) LQ.ex = _lq.ex; if (_lq.bars) LQ.bars = Number(_lq.bars); if (_lq.res) LQ.res = _lq.res; } catch (e) {}
  function liqSaveUi() { try { localStorage.setItem(LIQ_KEY, JSON.stringify({ ex: LQ.ex, bars: LQ.bars, res: LQ.res })); } catch (e) {} }
  function liqUi() {
    if (!LQ) return;
    var b = $("#iw-liq-bars"); if (b && !b.options.length) b.innerHTML = LIQ_BARS.map(function (n) { return '<option value="' + n + '">' + liqBarsLbl(n) + "</option>"; }).join("");
    if (b) b.value = String(LQ.bars);
    var ex = $("#iw-liq-ex"); if (ex) ex.value = LQ.ex;
    var rs = $("#iw-liq-res"); if (rs) rs.value = LQ.res;
    var btn = $("#iw-liq-btn"); if (btn) { btn.classList.toggle("on", LQ.on); btn.classList.toggle("busy", !!LQ.busy); btn.setAttribute("aria-pressed", LQ.on ? "true" : "false"); }
    var box = $("#iw-liq"); if (box) box.classList.toggle("on", LQ.on);
  }
  function liqStatus(html, title) { var st = $("#iw-liq-st"); if (st) { st.innerHTML = html || ""; st.title = title || ""; } }
  /* 02.12: профіль ліквідності більше НЕ зсуває шкалу часу (rightOffset) — це й
     давало «смикання». Поточна свічка стоїть у центрі, справа вистачає місця. */
  function liqOffset(on) { return on; }
  function liqOff() {
    var had = !!LQ.data;
    LQ.on = false; LQ.sym = ""; LQ.data = null; LQ.busy = 0;
    if (IW.prim) IW.prim.setLiq(null);
    liqOffset(false); if (had) liqLevelTitles();
    liqStatus(""); liqUi();
  }
  var LIQ_RES_PX = { fine: 5, mid: 9, coarse: 14 };
  function liqNiceStep(raw) {
    if (!(raw > 0)) return null;
    var mag = Math.pow(10, Math.floor(Math.log10(raw))), ms = [1, 2, 2.5, 5, 10];
    for (var i = 0; i < ms.length; i++) if (raw <= mag * ms[i] * 1.0000001) return +(mag * ms[i]).toPrecision(6);
    return +(mag * 10).toPrecision(6);
  }
  function liqStepFromChart() {
    if (!IW.chart || !IW.series) return null;
    var h = 0; try { h = IW.chart.paneSize ? IW.chart.paneSize().height : 0; } catch (e) { h = 0; }
    if (!(h > 50)) { var bx = $("#iw-box"); h = bx ? bx.clientHeight - 28 : 0; }
    if (!(h > 50)) return null;
    var p0 = IW.series.coordinateToPrice(0), p1 = IW.series.coordinateToPrice(h);
    if (p0 == null || p1 == null) return null;
    return liqNiceStep(Math.abs(p0 - p1) * (LIQ_RES_PX[LQ.res] || 9) / h);
  }
  var LIQ_BR_FAIL_MS = 30 * 60 * 1000, LIQ_BR_KEY = "vsv_liq_br_fail";
  function liqBrFailed(ex) { try { var m = JSON.parse(localStorage.getItem(LIQ_BR_KEY) || "{}"); return m[ex] && Date.now() - m[ex] < LIQ_BR_FAIL_MS; } catch (e) { return false; } }
  function liqBrMark(ex, bad) { try { var m = JSON.parse(localStorage.getItem(LIQ_BR_KEY) || "{}"); if (bad) m[ex] = Date.now(); else delete m[ex]; localStorage.setItem(LIQ_BR_KEY, JSON.stringify(m)); } catch (e) {} }
  function liqXGet(url) {
    var ctl = typeof AbortController !== "undefined" ? new AbortController() : null;
    var tm = ctl ? setTimeout(function () { ctl.abort(); }, 12000) : null;
    return fetch(url, { credentials: "omit", cache: "no-store", signal: ctl ? ctl.signal : undefined })
      .then(function (r) {
        if (tm) clearTimeout(tm);
        if (!r.ok) { var e = new Error("HTTP " + r.status); e.net = true; throw e; }
        return r.json();
      }, function (e) { if (tm) clearTimeout(tm); e.net = true; throw e; });
  }
  function liqNotFound(sym, ex) { var e = new Error(sym + " не знайдено на " + ex.toUpperCase()); e.data = true; return e; }
  var LIQ_BROWSER = {
    binance: function (sym, bars) {
      var B = "https://fapi.binance.com/fapi/v1/";
      return Promise.all([liqXGet(B + "openInterest?symbol=" + sym), liqXGet(B + "ticker/price?symbol=" + sym), liqXGet(B + "klines?symbol=" + sym + "&interval=1h&limit=" + bars)]).then(function (a) {
        var px = Number(a[1] && a[1].price) || 0, oi = Number(a[0] && a[0].openInterest) || 0;
        if (!(px > 0) || !Array.isArray(a[2])) throw liqNotFound(sym, "binance");
        return { price: px, oi_usd: oi * px, klines: a[2].map(function (x) { return [x[2], x[3], x[4], x[7]]; }) };
      });
    },
    bybit: function (sym, bars) {
      var B = "https://api.bybit.com/v5/market/";
      return Promise.all([liqXGet(B + "tickers?category=linear&symbol=" + sym), liqXGet(B + "kline?category=linear&symbol=" + sym + "&interval=60&limit=" + bars)]).then(function (a) {
        if (a[0] && a[0].retCode === 10006) { var e = new Error("ліміт Bybit"); e.net = true; throw e; }
        var t = ((a[0] && a[0].result) || {}).list || []; if (!t.length) throw liqNotFound(sym, "bybit");
        var px = Number(t[0].lastPrice) || 0, oi = Number(t[0].openInterest) || 0;
        var kl = (((a[1] && a[1].result) || {}).list || []).slice().reverse();
        return { price: px, oi_usd: oi * px, klines: kl.map(function (x) { return [x[2], x[3], x[4], x[6]]; }) };
      });
    }
  };
  function liqFromBrowser(sym, st) {
    var ex = LQ.ex, f = LIQ_BROWSER[ex];
    if (!f || liqBrFailed(ex)) return Promise.reject(Object.assign(new Error("skip"), { net: true }));
    return f(sym, LQ.bars).then(function (raw) {
      if (!(raw.oi_usd > 0)) { var e = new Error(ex.toUpperCase() + " не віддає відкритий інтерес"); e.data = true; throw e; }
      liqBrMark(ex, false);
      return apiPost("/api/me/liq-calc", { symbol: sym, exchange: ex, bars: LQ.bars, res: LQ.res, step: st || null, price: raw.price, oi_usd: raw.oi_usd, klines: raw.klines });
    }, function (e) { if (e && e.net) liqBrMark(ex, true); throw e; });
  }
  function liqFromServer(sym, st) { return api("/api/info/liq?symbol=" + encodeURIComponent(sym) + "&exchange=" + LQ.ex + "&bars=" + LQ.bars + "&res=" + LQ.res + (st ? "&step=" + st : "")); }
  function liqSrcLbl(d) { return d.src === "browser" ? '<span class="src" title="Дані завантажено з біржі напряму (браузер)">🖥</span>' : '<span class="src" title="Дані з кешу сервера">☁ ' + (Number(d.age) || 0) + "с</span>"; }
  function liqLoad() {
    var sym = curSym(); if (!sym || !pOk("ly_liq")) return;
    if (isStock(sym)) { liqStatus('<span class="wait">Профіль ліквідності — лише для крипто (дані ф’ючерсних бірж)</span>'); return; }
    var tok = ++LQ.seq;
    LQ.on = true; LQ.sym = sym; LQ.busy = tok; liqUi();
    liqStatus('<span class="wait">⏳ рахую ' + esc(sym) + "…</span>");
    var st = liqStepFromChart();
    liqFromBrowser(sym, st).then(null, function (e) { if (e && e.data) return { ok: false, reason: e.message }; return liqFromServer(sym, st); })
      .then(function (d) {
        if (LQ.busy !== tok || !LQ.on || LQ.sym !== curSym()) return;
        LQ.busy = 0;
        if (!d || !d.ok) { LQ.data = null; if (IW.prim) IW.prim.setLiq(null); liqStatus('<span class="bad">' + esc((d && d.reason) || "немає даних") + "</span>"); liqUi(); return; }
        LQ.data = d; if (IW.prim) IW.prim.setLiq(d); liqOffset(true); liqLevelTitles();
        var up = Number(d.above_pct) || 0, dn = Number(d.below_pct) || 0;
        var pull = d.pull === "up" ? '<b class="up">⬆ вгору</b>' : d.pull === "down" ? '<b class="dn">⬇ вниз</b>' : "<b>⚖ рівновага</b>";
        liqStatus('<span class="up">▲' + up.toFixed(1) + '%</span> <span class="dn">▼' + dn.toFixed(1) + "%</span> · " + pull + " " + liqSrcLbl(d), d.verdict || "");
        liqUi();
      }, function (e) { if (LQ.busy !== tok) return; LQ.busy = 0; liqStatus('<span class="bad">помилка: ' + esc(e && e.message || "") + "</span>"); liqUi(); });
  }
  document.addEventListener("click", function (e) {
    var b = e.target.closest ? e.target.closest("#iw-liq-btn") : null; if (!b) return;
    if (LQ.on) liqOff(); else liqLoad();
  });
  document.addEventListener("change", function (e) {
    var id = e.target && e.target.id;
    if (id !== "iw-liq-ex" && id !== "iw-liq-bars" && id !== "iw-liq-res") return;
    if (id === "iw-liq-ex") LQ.ex = e.target.value;
    if (id === "iw-liq-bars") LQ.bars = Number(e.target.value);
    if (id === "iw-liq-res") LQ.res = e.target.value;
    liqSaveUi(); if (LQ.on || LQ.busy) { liqOff(); liqStatus('<span class="wait">параметри змінено</span>'); }
  });

  function liqWidth(W, hr) { return Math.round(Math.max(64, Math.min(148, (W / hr) * 0.15)) * hr); }
  var LIQ_UP = "6,182,192", LIQ_DN = "194,24,91", LIQ_MAG = "245,158,11";
  function _liqPx(v) { var d = IW.prec != null ? IW.prec : 4; return Number(v).toFixed(d); }
  function _liqDraw(ctx, liq, sr, XR, W, H, hr, vr, font, dark, levels) {
    var rows = liq.rows, taken = [], px0 = XR + 3 * hr, px1 = W - 3 * hr, PW = px1 - px0, mx = 0;
    rows.forEach(function (r) { if (r.pct > mx) mx = r.pct; });
    if (mx <= 0 || PW <= 10 * hr) return taken;
    ctx.fillStyle = dark ? "rgba(13,17,26,.26)" : "rgba(248,250,252,.46)"; _rrect(ctx, px0, 2 * vr, PW, H - 4 * vr, 4 * vr); ctx.fill();
    ctx.strokeStyle = dark ? "rgba(6,182,192,.14)" : "rgba(14,116,144,.16)"; ctx.lineWidth = Math.max(1, Math.round(hr)); _rrect(ctx, px0, 2 * vr, PW, H - 4 * vr, 4 * vr); ctx.stroke();
    ctx.font = font(700, 10); ctx.textBaseline = "middle";
    var up = Number(liq.above_pct) || 0, dn = Number(liq.below_pct) || 0;
    var tUp = "▲" + up.toFixed(0) + "%", tDn = "▼" + dn.toFixed(0) + "%";
    var wDn = ctx.measureText(tDn).width, wUp = ctx.measureText(tUp).width;
    var wRight = wDn + wUp + 6 * hr, xRight = px1 - 6 * hr;
    var tTitle = "LIQUIDITY · " + String(liq.exchange || "").toUpperCase() + " · " + cvT(liqBarsLbl(liq.bars));
    var wTitle = ctx.measureText(tTitle).width, twoLines = false;
    if (px0 + 7 * hr + wTitle + 10 * hr > xRight - wRight) {
      tTitle = "LIQUIDITY · " + String(liq.exchange || "").toUpperCase(); wTitle = ctx.measureText(tTitle).width;
      if (px0 + 7 * hr + wTitle + 10 * hr > xRight - wRight) {
        tTitle = "LIQUIDITY"; wTitle = ctx.measureText(tTitle).width;
        if (px0 + 7 * hr + wTitle + 10 * hr > xRight - wRight) twoLines = true;
      }
    }
    var top = (twoLines ? 34 : 22) * vr;
    ctx.textAlign = "left"; ctx.fillStyle = dark ? "#7dd3fc" : "#0369a1";
    ctx.fillText(tTitle, px0 + 7 * hr, 12 * vr);
    var yPct = twoLines ? 26 * vr : 12 * vr;
    ctx.textAlign = "right";
    ctx.fillStyle = "rgb(" + LIQ_DN + ")"; ctx.fillText(tDn, xRight, yPct);
    ctx.fillStyle = "rgb(" + LIQ_UP + ")"; ctx.fillText(tUp, xRight - wDn - 6 * hr, yPct);
    var bx0 = px0 + 6 * hr, bx1 = px1 - 6 * hr, BW = bx1 - bx0;
    ctx.save(); ctx.beginPath(); ctx.rect(px0, top, PW, H - top - 4 * vr); ctx.clip();
    var mag = liq.magnet, magY = null, lbl = [];
    rows.forEach(function (r) {
      var yA = sr.priceToCoordinate(r.hi), yB = sr.priceToCoordinate(r.lo); if (yA == null || yB == null) return;
      var y0 = Math.min(yA, yB) * vr, y1 = Math.max(yA, yB) * vr; if (y1 < top || y0 > H) return;
      var mid = (y0 + y1) / 2, h = Math.max(3 * vr, (y1 - y0) - 2 * vr); if (h > y1 - y0 && y1 - y0 > 0) h = Math.max(3 * vr, y1 - y0);
      var len = Math.max(3 * hr, BW * r.pct / mx);
      var isMag = mag && Math.abs(r.lo - mag.lo) < 1e-12 * Math.max(1, Math.abs(mag.lo)) + 1e-9;
      var rgb = isMag ? LIQ_MAG : (r.dir === "up" ? LIQ_UP : LIQ_DN);
      var x = bx1 - len, yy = mid - h / 2, g = ctx.createLinearGradient(bx1, 0, x, 0);
      g.addColorStop(0, "rgba(" + rgb + ",.18)"); g.addColorStop(1, "rgba(" + rgb + "," + (isMag ? ".95" : ".72") + ")");
      ctx.fillStyle = g; _rrect(ctx, x, yy, len, h, Math.min(3 * vr, h / 2)); ctx.fill();
      if (isMag) { magY = mid; ctx.strokeStyle = "rgba(" + LIQ_MAG + ",1)"; ctx.lineWidth = Math.max(1, Math.round(1.5 * hr)); _rrect(ctx, x, yy, len, h, Math.min(3 * vr, h / 2)); ctx.stroke(); }
      lbl.push({ r: r, y: mid, x: x, isMag: isMag });
    });
    var cp = liq.price != null ? sr.priceToCoordinate(Number(liq.price)) : null;
    if (cp != null) {
      var cy = cp * vr; ctx.strokeStyle = dark ? "rgba(226,232,240,.75)" : "rgba(30,41,59,.65)"; ctx.lineWidth = Math.max(1, Math.round(hr));
      if (ctx.setLineDash) ctx.setLineDash([3 * hr, 3 * hr]);
      ctx.beginPath(); ctx.moveTo(bx0, Math.round(cy) + 0.5); ctx.lineTo(bx1, Math.round(cy) + 0.5); ctx.stroke();
      if (ctx.setLineDash) ctx.setLineDash([]);
    }
    var used = (levels || []).map(function (lv) { var y = sr.priceToCoordinate(lv.price); return y == null ? -1e9 : y * vr; });
    lbl.sort(function (a, b) { return (b.isMag - a.isMag) || (b.r.pct - a.r.pct); });
    var lh = 12 * vr, shown = 0; ctx.font = font(700, 10); ctx.textAlign = "right";
    lbl.forEach(function (q) {
      if (shown >= 4 && !q.isMag) return; if (used.some(function (u) { return Math.abs(u - q.y) < lh; })) return;
      used.push(q.y); shown++;
      var t = (q.isMag ? "🧲 " : "") + liqUsd(q.r.usd) + " · " + Number(q.r.pct).toFixed(1) + "%";
      ctx.lineWidth = 3 * hr; ctx.strokeStyle = dark ? "rgba(13,17,26,.9)" : "rgba(248,250,252,.9)"; ctx.strokeText(t, bx1 - 2 * hr, q.y);
      ctx.fillStyle = q.isMag ? (dark ? "#fcd34d" : "#92400e") : (dark ? "#e2e8f0" : "#1e293b"); ctx.fillText(t, bx1 - 2 * hr, q.y);
    });
    ctx.restore();
    if (mag && magY == null) { var ya = sr.priceToCoordinate(mag.hi), yb = sr.priceToCoordinate(mag.lo); if (ya != null && yb != null) magY = (ya + yb) / 2 * vr; }
    if (mag && magY != null && magY > top && magY < H) {
      ctx.strokeStyle = "rgba(" + LIQ_MAG + ",.55)"; ctx.lineWidth = Math.max(1, Math.round(hr));
      if (ctx.setLineDash) ctx.setLineDash([6 * hr, 5 * hr]);
      ctx.beginPath(); ctx.moveTo(0, Math.round(magY) + 0.5); ctx.lineTo(XR - 10 * hr, Math.round(magY) + 0.5); ctx.stroke();
      if (ctx.setLineDash) ctx.setLineDash([]);
      if (cp != null) {
        var ax = px0 + 3 * hr, y0a = cp * vr, y1a = magY, dirUp = y1a < y0a;
        if (Math.abs(y1a - y0a) > 8 * vr) {
          ctx.strokeStyle = "rgba(" + LIQ_MAG + ",.95)"; ctx.lineWidth = Math.max(1, Math.round(2 * hr));
          ctx.beginPath(); ctx.moveTo(ax, y0a); ctx.lineTo(ax, y1a + (dirUp ? 5 : -5) * vr); ctx.stroke();
          ctx.fillStyle = "rgba(" + LIQ_MAG + ",1)"; ctx.beginPath(); ctx.moveTo(ax - 4 * hr, y1a + (dirUp ? 6 : -6) * vr); ctx.lineTo(ax + 4 * hr, y1a + (dirUp ? 6 : -6) * vr); ctx.lineTo(ax, y1a); ctx.closePath(); ctx.fill();
        }
      }
      var dist = mag.dist != null ? (mag.dir === "up" ? "↑" : "↓") + Number(mag.dist).toFixed(2) + "%" : "";
      var t1 = "🧲 " + cvT("магніт") + " " + _liqPx(mag.lo) + (mag.hi > mag.lo ? "–" + _liqPx(mag.hi) : ""), t2 = dist;
      ctx.font = font(700, 11); var w1 = ctx.measureText(t1).width;
      ctx.font = font(600, 10.5); var w2 = t2 ? ctx.measureText(t2).width + 8 * hr : 0;
      var cw = w1 + w2 + 16 * hr, ch = 18 * vr, cx = XR - cw - 10 * hr, cyy = magY - ch / 2;
      if (cx < 2 * hr) cx = 2 * hr;
      ctx.fillStyle = dark ? "rgba(28,20,4,.95)" : "rgba(255,251,235,.97)"; _rrect(ctx, cx, cyy, cw, ch, 4 * vr); ctx.fill();
      ctx.strokeStyle = "rgba(" + LIQ_MAG + ",.95)"; ctx.lineWidth = Math.max(1, Math.round(hr)); _rrect(ctx, cx, cyy, cw, ch, 4 * vr); ctx.stroke();
      ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.font = font(700, 11); ctx.fillStyle = dark ? "#fcd34d" : "#92400e";
      ctx.fillText(t1, cx + 8 * hr, cyy + ch / 2 + 0.5 * vr);
      if (t2) { ctx.font = font(600, 10.5); ctx.fillStyle = dark ? "#fde68a" : "#b45309"; ctx.fillText(t2, cx + 8 * hr + w1 + 8 * hr, cyy + ch / 2 + 0.5 * vr); }
      taken.push({ x0: cx - 2 * hr, x1: cx + cw + 2 * hr, y0: cyy - 2 * vr, y1: cyy + ch + 2 * vr });
    }
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; return taken;
  }
  // Текст на canvas спостерігач перекладу не бачить → перекладаємо при малюванні.
  function cvT(x) { try { return (window.VSV_I18N && VSV_I18N.translate) ? (VSV_I18N.translate(x) || x) : x; } catch (e) { return x; } }
  function liqBarsLbl(n) { n = Number(n) || 0; return n >= 48 && n % 24 === 0 ? (n / 24) + " дн" : n + " год"; }
  function liqUsd(v) { v = Number(v) || 0; if (v >= 1e9) return "$" + (v / 1e9).toFixed(2) + "B"; if (v >= 1e6) return "$" + (v / 1e6).toFixed(v >= 1e8 ? 0 : 1) + "M"; if (v >= 1e3) return "$" + (v / 1e3).toFixed(0) + "K"; return "$" + v.toFixed(0); }

  function BoxPrimitive() {
    this._b = []; this._l = []; this._s = []; this._lv = []; this._hits = []; this._liq = null;
    this._chart = null; this._series = null; this._req = null;
  }
  BoxPrimitive.prototype.attached = function (p) { this._chart = p.chart; this._series = p.series; this._req = p.requestUpdate; };
  BoxPrimitive.prototype.detached = function () { this._chart = null; this._series = null; this._req = null; };
  BoxPrimitive.prototype.set = function (boxes, lines, sigs, levels) { this._b = boxes || []; this._l = lines || []; this._s = sigs || []; this._lv = levels || []; if (this._req) this._req(); };
  BoxPrimitive.prototype.setHl = function (pts) { this._hl = pts || []; if (this._req) this._req(); };
  BoxPrimitive.prototype.setLiq = function (liq) { this._liq = liq && liq.rows && liq.rows.length ? liq : null; if (this._req) this._req(); };
  BoxPrimitive.prototype.hitAt = function (x, y) {
    for (var i = this._hits.length - 1; i >= 0; i--) { var h = this._hits[i]; if (x >= h.x0 - 3 && x <= h.x1 + 3 && y >= h.y0 - 3 && y <= h.y1 + 3) return h.sig; }
    return null;
  };
  function _rrect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r); ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h); ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r); ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.closePath(); }

  /* 15.11 IMB «як у TradingView»: зверху помаранчева смуга продажу, знизу бірюзова купівлі
     (довжина = %), обсяг — праворуч у зоні світлим текстом, зона тягнеться за останню свічку. */
  /* Кольори й розміри — рівно з Pine «PRO Volumatic FVG» (Bull FVG #1ac2d8 / Bear
     FVG #d8761a з прозорістю 50; тло зони — та сама барва з прозорістю 70;
     смуги з обводкою кольору тла графіка; бокс до останньої свічки + 25). */
  var IMB_SELL = "rgba(216,118,26,.5)", IMB_BUY = "rgba(26,194,216,.5)", IMB_MIN_PX = 1.5, IMB_EXT_BARS = 25;
  var IMB_BG_SELL = "rgba(216,118,26,.3)", IMB_BG_BUY = "rgba(26,194,216,.3)";
  function _imbBar(ctx, X1, w, y, bh, pct, color, hr, vr, font, dark, tv, quiet) {
    if (pct == null || pct <= 0 || bh < 1) return;
    var sw = Math.max(2 * hr, w * Math.min(100, Math.max(0, pct)) / 100);
    ctx.fillStyle = color; ctx.fillRect(X1, y, sw, bh);
    ctx.strokeStyle = tv ? (dark ? "#000" : "#fff") : (dark ? "rgba(0,0,0,.55)" : "rgba(0,0,0,.25)"); ctx.lineWidth = Math.max(1, Math.round(hr)); ctx.strokeRect(X1, y, sw, bh);
    if (quiet || bh < 8 * vr) return;       // 16.12: «Дані зон» вимкнено — смуги лишаються, тексту немає
    /* TradingView: компактний %, розмір обмежений для читабельності на будь-якому масштабі. */
    var fp = tv ? Math.max(8, Math.min(24, bh / vr * 0.38)) : Math.max(8, Math.min(22, bh / vr * 0.42));
    ctx.font = font(500, fp); ctx.textBaseline = "middle"; ctx.fillStyle = dark ? "rgba(240,242,248,.94)" : "rgba(20,24,32,.9)";   // Pine: chart.fg_color
    var t = pct + "%", tw = ctx.measureText(t).width;
    if (sw >= tw + 10 * hr) { ctx.textAlign = "right"; ctx.fillText(t, X1 + sw - 5 * hr, y + bh / 2); }
    else if (w - sw >= tw + 8 * hr) { ctx.textAlign = "left"; ctx.fillText(t, X1 + sw + 4 * hr, y + bh / 2); }
  }
  function _imbBody(ctx, b, X1, X2, yT, yB, hr, vr, font, dark, wms) {
    var w = X2 - X1, h = yB - yT;
    /* 15.11 як у TV: обсяг IMB — на ЗАДНЬОМУ плані (під смугами), а не поверх */
    if (b.kind === "imb" && !b.quiet) _imbVol(ctx, b, X1, X2, yT, yB, hr, vr, font, dark);
    if (w > 4 * hr && (b.topPct != null || b.botPct != null)) {
      var bh = h / 2;
      _imbBar(ctx, X1, w, yT, bh, b.topPct, b.topCol || IMB_SELL, hr, vr, font, dark, b.kind === "imb", b.quiet);
      _imbBar(ctx, X1, w, yT + bh, bh, b.botPct, b.botCol || IMB_BUY, hr, vr, font, dark, b.kind === "imb", b.quiet);
    }
    if (b.kind === "imb") { ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; return; }
    if (b.volTxt && !b.quiet && h >= 18 * vr && w > 40 * hr) {
      var wk = b.volTxt + "|" + Math.round(w) + "|" + Math.round(h), fv;
      if (b._wk === wk) { fv = b._fv; ctx.font = font(500, fv); }
      else { fv = b.kind === "vob" ? Math.max(10, Math.min(22, h / vr * 0.26)) : Math.max(10, Math.min(36, h / vr * 0.48)); ctx.font = font(500, fv); while (fv > 10 && ctx.measureText(b.volTxt).width > w * 0.92) { fv -= 2; ctx.font = font(500, fv); } b._wk = wk; b._fv = fv; }
      var tw = ctx.measureText(b.volTxt).width, cx = (X1 + X2) / 2, cy = (yT + yB) / 2;
      var wm = { txt: b.volTxt, fv: fv, x: cx, y: cy + fv * vr * 0.04, color: b.kind === "vob" ? b.text : null, r: { x0: cx - tw / 2, x1: cx + tw / 2, y0: cy - fv * vr * 0.45, y1: cy + fv * vr * 0.45 } };
      if (wms) wms.push(wm); else wmDraw(ctx, [wm], font, dark);
    }
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  }
  /* Обсяг IMB — праворуч у зоні, з обмеженою типографікою TradingView. */
  function _imbVol(ctx, b, X1, X2, yT, yB, hr, vr, font, dark) {
    var w = X2 - X1, h = yB - yT;
    if (!b.volTxt || h < 7 * vr || w < 30 * hr) return;
    /* 15.11 як у TV: обсяг ТЕМНИЙ, ПІД смугами (малюється першим), праворуч, розмір від висоти зони */
    var fv = Math.max(8, Math.min(64, h / vr * 0.42));
    ctx.font = font(400, fv);
    while (fv > 7 && ctx.measureText(b.volTxt).width > w * 0.62) { fv -= 1; ctx.font = font(400, fv); }
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillStyle = dark ? "#000" : "#fff";   // Pine: set_text_color(chart.bg_color)
    ctx.fillText(b.volTxt, X2 - 5 * hr, (yT + yB) / 2 + fv * vr * 0.04);
  }
  function wmDraw(ctx, wms, font, dark) {
    var done = [];
    for (var i = wms.length - 1; i >= 0; i--) {
      var w = wms[i], r = w.r;
      if (done.some(function (q) { return r.x0 < q.x1 && r.x1 > q.x0 && r.y0 < q.y1 && r.y1 > q.y0; })) continue;
      done.push(r); ctx.font = font(500, w.fv); ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillStyle = w.color || (dark ? "rgba(4,6,12,.34)" : "rgba(0,0,0,.14)"); ctx.fillText(w.txt, w.x, w.y);
    }
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; return done;
  }

  BoxPrimitive.prototype.paneViews = function () {
    var self = this;
    return [{ renderer: function () { return { draw: function (target) {
      if (!self._chart || !self._series) return;
      var ts = self._chart.timeScale(), sr = self._series;
      var dark = (document.documentElement.getAttribute("data-theme") || "dark") === "dark";
      target.useBitmapCoordinateSpace(function (sc) {
        var ctx = sc.context, hr = sc.horizontalPixelRatio, vr = sc.verticalPixelRatio;
        var W = sc.bitmapSize.width, H = sc.bitmapSize.height;
        var FONT = "-apple-system,Segoe UI,Roboto,sans-serif";
        var font = function (w, px) { return w + " " + Math.round(px * vr) + "px " + FONT; };
        var LW = self._liq ? liqWidth(W, hr) : 0, XR = W - LW;
        window._vsvLiqCss = LW / (hr || 1);
        var liqTaken = LW ? _liqDraw(ctx, self._liq, sr, XR, W, H, hr, vr, font, dark, self._lv) : [];
        var sLbl = [];
        (self._hl || []).forEach(function (p) {
          var x = ts.timeToCoordinate(p.t), y = sr.priceToCoordinate(p.price);
          if (x == null || y == null || x * hr > XR) return;
          ctx.font = font(800, HL_PX); ctx.textAlign = "center"; ctx.textBaseline = p.high ? "bottom" : "top";
          ctx.fillStyle = p.color; ctx.fillText(p.text, x * hr, (y + (p.high ? -5 : 5)) * vr);
        });
        ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
        self._l.forEach(function (l) {
          var x1 = ts.timeToCoordinate(l.t1), x2 = ts.timeToCoordinate(l.t2), y = sr.priceToCoordinate(l.price);
          if (x1 == null || x2 == null || y == null) return;
          ctx.strokeStyle = l.color; ctx.lineWidth = Math.max(1, Math.round(hr));
          if (l.dashed && ctx.setLineDash) ctx.setLineDash([4 * hr, 3 * hr]);
          ctx.beginPath(); ctx.moveTo(x1 * hr, Math.round(y * vr) + 0.5); ctx.lineTo(x2 * hr, Math.round(y * vr) + 0.5); ctx.stroke();
          if (ctx.setLineDash) ctx.setLineDash([]);
          if (l.text) sLbl.push({ l: l, x: (x1 + x2) / 2, y: y });
        });
        var placed = [], wms = [];
        for (var i = self._b.length - 1; i >= 0; i--) {
          var b = self._b[i];
          var x1 = ts.timeToCoordinate(b.t);
          var yA = sr.priceToCoordinate(b.top), yB = sr.priceToCoordinate(b.bottom);
          if (x1 == null || yA == null || yB == null) continue;
          var X1 = Math.max(0, x1 * hr), X2 = XR - (LW ? 3 * hr : 0);
          if (b.ext) X2 = Math.min(X2, (x1 + b.ext * ts.options().barSpacing) * hr);
          var yT = Math.min(yA, yB) * vr, yBt = Math.max(yA, yB) * vr;
          if (X2 <= X1) continue;
          if (b.kind === "imb" && (yBt - yT) < IMB_MIN_PX * vr) continue;
          if (yBt - yT < 1) yBt = yT + 1;
          ctx.fillStyle = b.fill; ctx.fillRect(X1, yT, X2 - X1, yBt - yT);
          if (b.kind === "imb" || b.kind === "vob") _imbBody(ctx, b, X1, X2, yT, yBt, hr, vr, font, dark, wms);
          ctx.strokeStyle = b.stroke; ctx.lineWidth = Math.max(1, Math.round((b.thin ? 1 : 1.2) * hr));
          if (b.dashed && ctx.setLineDash) ctx.setLineDash([6 * hr, 4 * hr]);
          ctx.strokeRect(X1, yT, X2 - X1, yBt - yT);
          if (ctx.setLineDash) ctx.setLineDash([]);
          if (b.edgeCol) {
            var ey = b.edge === "top" ? yT : yBt;
            ctx.strokeStyle = b.edgeCol; ctx.lineWidth = Math.max(2, Math.round(2 * hr));
            ctx.beginPath(); ctx.moveTo(X1, Math.round(ey) + 0.5); ctx.lineTo(X2, Math.round(ey) + 0.5); ctx.stroke();
          }
          if (b.centerCol) {
            var cym = (yT + yBt) / 2;
            ctx.strokeStyle = b.centerCol; ctx.lineWidth = Math.max(1, Math.round(hr));
            if (ctx.setLineDash) ctx.setLineDash([3 * hr, 3 * hr]);
            ctx.beginPath(); ctx.moveTo(X1, Math.round(cym) + 0.5); ctx.lineTo(X2, Math.round(cym) + 0.5); ctx.stroke();
            if (ctx.setLineDash) ctx.setLineDash([]);
          }
          placed.push({ b: b, X1: X1, X2: X2, yT: yT, yB: yBt });
        }
        var wmTaken = wmDraw(ctx, wms, font, dark);
        var bs = SBR_MARK_PX, marks = [];   // 16.11: позначку S/B зменшено (було 18)
        self._s.forEach(function (s) {
          var x = ts.timeToCoordinate(s.t);
          var y = sr.priceToCoordinate(s.side === "SHORT" ? s.hi : s.lo);
          if (x == null || y == null) return;
          var up = s.side === "SHORT";
          var cy = up ? y - 10 - bs / 2 : y + 10 + bs / 2;
          for (var g = 0; g < 6; g++) {
            var hit = marks.some(function (m) { return Math.abs(m.x - x) < bs + 2 && Math.abs(m.cy - cy) < bs + 2; });
            if (!hit) break;
            cy += up ? -(bs + 3) : (bs + 3);
          }
          marks.push({ s: s, x: x, y: y, cy: cy, x0: x - bs / 2, y0: cy - bs / 2 });
        });
        var taken = marks.map(function (m) { return { x0: (m.x0 - 2) * hr, x1: (m.x0 + bs + 2) * hr, y0: (m.y0 - 2) * vr, y1: (m.y0 + bs + 7) * vr }; });
        if (LW) taken.push({ x0: XR - 2 * hr, x1: W, y0: 0, y1: H });
        liqTaken.forEach(function (r) { taken.push(r); });
        self._lv.forEach(function (lv) { var y = sr.priceToCoordinate(lv.price); if (y == null) return; ctx.font = font(500, 12); var tw = ctx.measureText(lv.title || "").width + 24 * hr; taken.push({ x0: W - tw, x1: W, y0: (y - 10) * vr, y1: (y + 10) * vr }); });
        var overlaps = function (r) { for (var k = 0; k < taken.length; k++) { var q = taken[k]; if (r.x0 < q.x1 && r.x1 > q.x0 && r.y0 < q.y1 && r.y1 > q.y0) return true; } return false; };
        var LIQ_GAP = 10 * hr;
        if (LW) self._lv.forEach(function (lv) {
          var y = sr.priceToCoordinate(lv.price); if (y == null) return;
          ctx.strokeStyle = lv.color || "#f5f5f5"; ctx.lineWidth = Math.max(1, Math.round(hr));
          ctx.beginPath(); ctx.moveTo(0, Math.round(y * vr) + 0.5); ctx.lineTo(XR - LIQ_GAP, Math.round(y * vr) + 0.5); ctx.stroke();
        });
        if (LW) self._lv.forEach(function (lv) {
          if (!lv.title) return;
          var y = sr.priceToCoordinate(lv.price); if (y == null) return;
          ctx.font = font(700, 11); var tw = ctx.measureText(lv.title).width + 14 * hr, chh = 17 * vr;
          var r = { x0: XR - LIQ_GAP - tw, x1: XR - LIQ_GAP, y0: y * vr - chh / 2, y1: y * vr + chh / 2 };
          for (var g = 0; g < 6 && overlaps(r); g++) { var mv = 0; taken.forEach(function (q) { if (r.x0 < q.x1 && r.x1 > q.x0 && r.y0 < q.y1 && r.y1 > q.y0) mv = Math.max(mv, r.x1 - q.x0 + 4 * hr); }); r.x0 -= mv; r.x1 -= mv; }
          if (r.x0 < 0) return; taken.push(r);
          ctx.fillStyle = lv.color || "#f5f5f5"; _rrect(ctx, r.x0, r.y0, tw, chh, 3 * vr); ctx.fill();
          ctx.fillStyle = "#0b0f17"; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(lv.title, r.x0 + 7 * hr, y * vr + 0.5 * vr); ctx.textBaseline = "alphabetic";
        });
        var prio = { vob: 0, ob: 1, imb: 2 }; var pr = function (k) { return Object.prototype.hasOwnProperty.call(prio, k) ? prio[k] : 9; };
        placed.sort(function (a, c) { return pr(a.b.kind) - pr(c.b.kind); });
        var padX = 6 * hr, chipH = 17 * vr, gap = 2 * vr;
        var vobBodies = placed.filter(function (p) { return p.b.kind === "vob"; }).map(function (p) { return { x0: p.X1, x1: p.X2, y0: p.yT, y1: p.yB }; });
        placed.forEach(function (p) {
          var b = p.b; if (!b.label || b.kind === "imb") return;
          ctx.font = font(700, 11); var w1 = ctx.measureText(b.label).width; ctx.font = font(500, 10.5); var w2 = b.sub ? ctx.measureText(b.sub).width + 6 * hr : 0;
          var w = w1 + w2 + padX * 2 + 4 * hr, right = b.kind === "vob";
          var x0 = right ? (XR - w - (LW ? 10 : 8) * hr) : Math.min(p.X1 + 4 * hr, XR - w - (LW ? 10 : 8) * hr);
          if (x0 < 2 * hr) x0 = 2 * hr;
          var mid = (p.yT + p.yB) / 2, tries = [0, -1, 1, -2, 2, -3, 3], ok = null, avoid = b.kind === "ob" ? vobBodies : [];
          for (var pass = avoid.length ? 0 : 1; pass < 2 && !ok; pass++) {
            for (var k = 0; k < tries.length; k++) {
              var y0 = mid - chipH / 2 + tries[k] * (chipH + gap); if (y0 < 0 || y0 + chipH > H) continue;
              var r = { x0: x0, x1: x0 + w, y0: y0, y1: y0 + chipH };
              if (overlaps(r)) continue;
              if (pass === 0 && avoid.some(function (q) { return r.x0 < q.x1 && r.x1 > q.x0 && r.y0 < q.y1 && r.y1 > q.y0; })) continue;
              ok = r; break;
            }
          }
          if (!ok) return; taken.push(ok);
          ctx.globalAlpha = 0.92; ctx.fillStyle = dark ? "rgba(13,17,26,.88)" : "rgba(255,255,255,.92)"; _rrect(ctx, ok.x0, ok.y0, w, chipH, 4 * vr); ctx.fill(); ctx.globalAlpha = 1;
          ctx.strokeStyle = b.stroke; ctx.lineWidth = Math.max(1, Math.round(hr)); _rrect(ctx, ok.x0, ok.y0, w, chipH, 4 * vr); ctx.stroke();
          ctx.fillStyle = b.stroke; ctx.fillRect(ok.x0, ok.y0 + 3 * vr, 3 * hr, chipH - 6 * vr);
          ctx.textBaseline = "middle"; ctx.textAlign = "left"; ctx.font = font(700, 11); ctx.fillStyle = b.text;
          var tx = ok.x0 + padX + 2 * hr, ty = ok.y0 + chipH / 2 + 0.5 * vr;
          ctx.fillText(b.label, tx, ty);
          if (b.sub) { ctx.font = font(500, 10.5); ctx.fillStyle = dark ? "#94a3b8" : "#5b6475"; ctx.fillText(b.sub, tx + w1 + 6 * hr, ty); }
          ctx.textBaseline = "alphabetic";
        });
        wmTaken.forEach(function (r) { taken.push(r); });
        ctx.font = font(600, 10.5); sLbl.sort(function (a, c) { return c.l.t2 - a.l.t2; });
        sLbl.forEach(function (q) {
          var tw = ctx.measureText(q.l.text).width, th = 12 * vr, cx = q.x * hr, up = q.l.up;
          var y0 = up ? q.y * vr - 3 * vr - th : q.y * vr + 3 * vr;
          var r = { x0: cx - tw / 2 - 2 * hr, x1: cx + tw / 2 + 2 * hr, y0: y0, y1: y0 + th };
          if (r.y0 < 0 || r.y1 > H || r.x1 > XR || overlaps(r)) return;
          taken.push(r); ctx.fillStyle = q.l.color; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(q.l.text, cx, y0 + th / 2);
        });
        ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; self._hits = [];
        marks.forEach(function (m) {
          var s = m.s, x = m.x, cy = m.cy, x0 = m.x0, y0 = m.y0, col = s.kind === "anom" ? (s.side === "SHORT" ? ANOM_SHORT : ANOM_LONG) : (s.side === "SHORT" ? "#f23645" : "#22c55e");
          if (s.kind === "vsv") {
            /* 🔷 лого VSV у кружку кольору напрямку + хвостик до свічки */
            var rr = bs / 2 + 1;
            ctx.beginPath();
            if (s.side === "SHORT") { ctx.moveTo((x - 3) * hr, (cy + rr - 1) * vr); ctx.lineTo((x + 3) * hr, (cy + rr - 1) * vr); ctx.lineTo(x * hr, (cy + rr + 4) * vr); }
            else { ctx.moveTo((x - 3) * hr, (cy - rr + 1) * vr); ctx.lineTo((x + 3) * hr, (cy - rr + 1) * vr); ctx.lineTo(x * hr, (cy - rr - 4) * vr); }
            ctx.closePath(); ctx.fillStyle = col; ctx.fill();
            ctx.beginPath(); ctx.arc(x * hr, cy * vr, rr * vr, 0, Math.PI * 2); ctx.fillStyle = dark ? "#0b0f17" : "#ffffff"; ctx.fill();
            ctx.lineWidth = Math.max(1.5, 1.5 * hr); ctx.strokeStyle = col; ctx.stroke();
            if (VSV_LOGO && VSV_LOGO.complete && VSV_LOGO.naturalWidth) {
              var lw = (bs - 3) * hr, lh = (bs - 3) * vr;
              try { ctx.drawImage(VSV_LOGO, x * hr - lw / 2, cy * vr - lh / 2, lw, lh); } catch (e) {}
            } else { ctx.font = font(800, 8); ctx.fillStyle = col; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("V", x * hr, (cy + 0.5) * vr); }
            ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; self._hits.push({ x0: x0, x1: x0 + bs, y0: y0, y1: y0 + bs, sig: s });
            return;
          }
          _rrect(ctx, x0 * hr, y0 * vr, bs * hr, bs * vr, 3 * vr); ctx.fillStyle = col; ctx.fill();
          ctx.strokeStyle = dark ? "rgba(255,255,255,.35)" : "rgba(0,0,0,.25)"; ctx.lineWidth = Math.max(1, Math.round(hr)); ctx.stroke();
          ctx.beginPath();
          if (s.side === "SHORT") { ctx.moveTo((x - 3) * hr, (y0 + bs) * vr); ctx.lineTo((x + 3) * hr, (y0 + bs) * vr); ctx.lineTo(x * hr, (y0 + bs + 4) * vr); }
          else { ctx.moveTo((x - 3) * hr, y0 * vr); ctx.lineTo((x + 3) * hr, y0 * vr); ctx.lineTo(x * hr, (y0 - 4) * vr); }
          ctx.closePath(); ctx.fillStyle = col; ctx.fill();
          ctx.font = font(800, 9); ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
          ctx.fillText(s.side === "SHORT" ? "S" : "B", x * hr, (cy + 0.5) * vr);
          ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; self._hits.push({ x0: x0, x1: x0 + bs, y0: y0, y1: y0 + bs, sig: s });
        });
      });
    } }; } }];
  };

  function snapSec(sec, ohlc) {
    if (!ohlc.length || !sec) return sec;
    if (sec <= ohlc[0].time) return ohlc[0].time;
    var last = ohlc[ohlc.length - 1].time;
    if (sec >= last) return last;
    var lo = 0, hi = ohlc.length - 1, ans = ohlc[0].time;
    while (lo <= hi) {
      var mid = (lo + hi) >> 1;
      if (ohlc[mid].time <= sec) { ans = ohlc[mid].time; lo = mid + 1; } else hi = mid - 1;
    }
    return ans;
  }

  function autoScaleOn() { if (IW.fixedRange) return false; try { return IW.chart.priceScale("right").options().autoScale !== false; } catch (e) { return true; } }
  function setAutoScale(on) {
    if (!IW.chart) return;
    if (on) IW.fixedRange = null;
    IW.chart.priceScale("right").applyOptions({ autoScale: !!on });
    var b = $("#iw-auto"); if (b) b.classList.toggle("on", !!on);
  }
  function zoomRange(lo, hi, k) { var mid = (lo + hi) / 2, half = (hi - lo) / 2 * k; if (!(half > 0)) return null; return { lo: mid - half, hi: mid + half }; }
  function wheelPrice(k, paneH) {
    var sr = IW.series, top = sr.coordinateToPrice(0), bot = sr.coordinateToPrice(paneH);
    if (top == null || bot == null) return;
    var v = zoomRange(Math.min(top, bot), Math.max(top, bot), k); if (!v) return;
    var m = (IW.chart.priceScale("right").options().scaleMargins) || { top: 0.2, bottom: 0.1 }, span = v.hi - v.lo;
    IW.fixedRange = { minValue: v.lo + span * (m.bottom || 0), maxValue: v.hi - span * (m.top || 0) };
    IW.chart.priceScale("right").applyOptions({ autoScale: true });
    var b = $("#iw-auto"); if (b) b.classList.remove("on");
    sr.applyOptions({ autoscaleInfoProvider: priceRangeProvider });
  }
  /* 🎯 02.12: монету відкрито → поточна ціна в ЦЕНТРІ екрана (і по часу, і по ціні),
     без fitContent (2000 свічок стискались би в «кашу», а потім графік смикався).
     Вертикальне центрування живе, доки користувач не почав рухати графік. */
  var VIEW_BAR_PX = 7;
  function centerView(n) {
    var ts = IW.chart.timeScale(), w = 0;
    try { w = ts.width(); } catch (e) { w = 0; }
    if (!(w > 50)) { var bx = $("#iw-box"); w = bx ? bx.clientWidth - 70 : 600; }
    var half = Math.max(20, Math.floor(w / 2 / VIEW_BAR_PX));
    /* Початкове центрування не повинно перетворюватися на нескінченне
       переслідування останньої ціни. Після завантаження шкала працює як у
       TradingView: автоматично враховує видимі бари, але не зсуває весь графік
       на кожному тику. Ручний wheel/pan і далі керують нею через fixedRange. */
    IW.centerY = false;
    try { ts.setVisibleLogicalRange({ from: n - 1 - half, to: n - 1 + half }); } catch (e) { try { ts.fitContent(); } catch (e2) {} }
  }
  function centerRange(r, c) {
    if (!r || !(c > 0)) return r;
    var d = Math.max(r.maxValue - c, c - r.minValue);
    return d > 0 ? { minValue: c - d, maxValue: c + d } : r;
  }
  function priceRangeProvider(base) {
    if (IW.fixedRange) return { priceRange: IW.fixedRange };
    /* Не центруємо шкалу на live close під час простою: таке центрування
       змінює Y усіх барів і малюнків навіть без дій користувача. Звичайний
       autoscale бібліотеки змінюється лише разом із діапазоном видимих барів. */
    return base();
  }

  function tvPanInit(box) {
    var y0 = null, x0 = null;
    box.addEventListener("pointerdown", function (e) {
      if (e.button !== 0) return;
      if (e.target.closest && e.target.closest("#iw-sig, .pos-wrap, .draw-colors, .tv-drawings .drawing")) { y0 = null; return; }
      var r = box.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      var psw = 0, tsh = 0; try { psw = IW.chart.priceScale("right").width(); tsh = IW.chart.timeScale().height(); } catch (er) {}
      if (x > r.width - psw || y > r.height - tsh) { y0 = null; return; }
      x0 = e.clientX; y0 = e.clientY;
    }, true);
    box.addEventListener("pointermove", function (e) {
      if (y0 == null || !(e.buttons & 1)) return;
      var dy = Math.abs(e.clientY - y0), dx = Math.abs(e.clientX - x0);
      if (dx > 5 || dy > 5) IW.centerY = false;   // центрування знімає лише справжнє перетягування графіка
      if (dy > 5 && dy > dx * 0.6 && (autoScaleOn() || IW.fixedRange)) {
        IW.fixedRange = null; IW.chart.priceScale("right").applyOptions({ autoScale: false });
        var ab = $("#iw-auto"); if (ab) ab.classList.remove("on");
      }
    }, true);
    window.addEventListener("pointerup", function () { y0 = null; }, true);
    box.addEventListener("dblclick", function (e) {
      var r = box.getBoundingClientRect(), psw = 0, tsh = 0; try { psw = IW.chart.priceScale("right").width(); tsh = IW.chart.timeScale().height(); } catch (er) {}
      var x = e.clientX - r.left, y = e.clientY - r.top;
      if (psw > 0 && x >= r.width - psw) {
        setAutoScale(true);
        setTimeout(function () { var b = $("#iw-auto"); if (b) b.classList.toggle("on", autoScaleOn()); }, 0);
        return;
      }
      if (chartDblFree(e, x, y, r.height - tsh)) setFull(!isFull());
    });
    box.addEventListener("wheel", function (e) {
      if (!IW.chart || !IW.series || (e.target.closest && e.target.closest("#iw-sig"))) return;
      IW.centerY = false;
      var r = box.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      var psw = 0, tsh = 0; try { psw = IW.chart.priceScale("right").width(); tsh = IW.chart.timeScale().height(); } catch (er) {}
      if (!(psw > 0) || x < r.width - psw || y > r.height - tsh) return;
      e.preventDefault(); e.stopPropagation(); var dy = e.deltaY || 0;
      if (e.deltaMode === 1) dy *= 16; if (!dy) return;
      wheelPrice(Math.pow(1.0015, Math.max(-300, Math.min(300, dy))), r.height - tsh);
    }, { capture: true, passive: false });
    var b = document.createElement("button");
    b.id = "iw-auto"; b.type = "button"; b.className = "iw-auto on"; b.textContent = "A"; b.title = "Автомасштаб ціни";
    b.addEventListener("click", function () { setAutoScale(!autoScaleOn()); });
    IW.series.applyOptions({ autoscaleInfoProvider: priceRangeProvider });
    box.appendChild(b);
  }

  /* 🖱 25.11: подвійний клік по ЧИСТОМУ простору графіка → на весь екран і назад.
     Не чіпаємо: шкалу часу, кнопки / картку сигналу, позначки S/B (клік по
     них відкриває картку) і зону обсягу (там подвійний клік — «Σ від свічки»). */
  function chartDblFree(e, x, y, plotH) {
    if (e.target && e.target.closest && e.target.closest("#iw-sig, #iw-sig-arrow, button, a, input, select, label")) return false;
    if (!(plotH > 0) || y < 0 || y > plotH) return false;
    if (VOL.on && y >= plotH * VOL_TOP - 12) return false;
    try { if (IW.prim && IW.prim.hitAt(x, y)) return false; } catch (er) {}
    return true;
  }
  /* 🛰 25.11: подвійний клік по рядку VSV SIGNALS → ця монета на графіку на весь
     екран. Монета з вашого WATCHLIST стає обраною; інша — показується, доки
     графік розгорнутий (вихід із повного екрана повертає вашу монету). */
  /* 24.12: бейдж у шапці графіка називає ТАБЛИЦЮ, з якої відкрито монету
     (раніше завжди писало «VSV SIGNALS» — і для Funding, QM, READY, угод). */
  var VIEW_SRC = { rec: "🛰 SIGNALS BOT", qm: "🔱 Quasimodo", rdy: "🎯 READY", fund: "💰 Funding",
    trade: "📈 Угода", log: "🧾 Журнал", view: "👁 Перегляд" };
  function viewSrcLabel(src) { return VIEW_SRC[src] || VIEW_SRC.view; }
  function recOpenOnChart(sym, src) {
    sym = String(sym || "").toUpperCase(); if (!sym || !pOk("sec_terminal")) return;
    IW.viewSrc = VIEW_SRC[src] ? src : "view";
    if (typeof QM !== "undefined" && QM.map) qmMapDraw(null);
    if ((IW.wl || []).indexOf(sym) >= 0) {
      if (sym !== IW.sel || IW.view) { IW.sel = sym; IW.view = ""; IW.sig = ""; IW.coin = null; renderList(); loadCoin(true); saveMine({ sel: sym }); }
    } else if (sym !== curSym()) { IW.view = sym; IW.sig = ""; IW.coin = null; renderList(); loadCoin(true); }
    setFull(true);
  }
  /* Подвійний клік по будь-якому рядку таблиці з монетою відкриває її графік.
     VSV SIGNALS і QUASIMODO мають власні обробники нижче (QM додає дорожню карту). */
  document.addEventListener("dblclick", function (e) {
    var tr = e.target && e.target.closest ? e.target.closest('tr[data-chart-symbol]') : null;
    if (!tr || e.target.closest("button,input,select,textarea,label,[contenteditable='true']")) return;
    var sym = tr.getAttribute("data-chart-symbol"); if (!sym) return;
    e.preventDefault();
    try { var sel = window.getSelection && window.getSelection(); if (sel) sel.removeAllRanges(); } catch (er) {}
    recOpenOnChart(sym, tr.getAttribute("data-chart-src") || (tr.hasAttribute("data-log-kind") ? "log" : tr.hasAttribute("data-trade-side") ? "trade" : "view"));
    if (tr.hasAttribute("data-trade-side")) qmOpenCached(sym, tr.getAttribute("data-trade-side"));
  });
  /* ⭐ 01.12: клік по іконці монети в VSV SIGNALS → монета у ваш WATCHLIST
     (той самий /api/me/watchlist {add}, що й пошук; ліміт перевіряє сервер). */
  /* 💬 21.12: причина відмови рівня (SL / TP) людською мовою. Trade Manager
     відповідає англійською («TP $X must be BELOW current price $Y for SHORT…»),
     тут — пояснення, ЩО не так і як виправити. Числа — без «$», щоб шаблони
     перекладу (i18n-ui) підставляли їх у будь-якій мові. ЧИСТА. */
  var LVL_REASON_UA = {
    "TP|LONG": "Тейк-профіт {} не прийнято: для LONG він має стояти ВИЩЕ поточної ціни {} — ціна вже пройшла цей рівень. Перетягніть TP вище поточної ціни.",
    "TP|SHORT": "Тейк-профіт {} не прийнято: для SHORT він має стояти НИЖЧЕ поточної ціни {} — ціна вже пройшла цей рівень. Перетягніть TP нижче поточної ціни.",
    "TP-1|LONG": "Частковий тейк-профіт {} не прийнято: для LONG він має стояти ВИЩЕ поточної ціни {} — ціна вже пройшла цей рівень.",
    "TP-1|SHORT": "Частковий тейк-профіт {} не прийнято: для SHORT він має стояти НИЖЧЕ поточної ціни {} — ціна вже пройшла цей рівень.",
    "SL|LONG": "Стоп-лосс {} не прийнято: для LONG він має стояти НИЖЧЕ поточної ціни {} — інакше угода закрилась би одразу. Перетягніть SL нижче поточної ціни.",
    "SL|SHORT": "Стоп-лосс {} не прийнято: для SHORT він має стояти ВИЩЕ поточної ціни {} — інакше угода закрилась би одразу. Перетягніть SL вище поточної ціни."
  };
  function humanReason(r) {
    var s = String(r || ""), out = [];
    var re = /(TP-1|TP|SL) \$?([\d.,eE+-]+) must be (?:BELOW|ABOVE) current price \$?([\d.,eE+-]+)\s+for (LONG|SHORT)/g, m;
    while ((m = re.exec(s))) {
      var t = LVL_REASON_UA[m[1] + "|" + m[4]], a = Number(m[2]), b = Number(m[3]);
      var f = function (v) { return isFinite(v) ? (typeof fmtPrice === "function" ? String(fmtPrice(v)).replace(/[$,]/g, "") : String(v)) : "—"; };
      if (t) { var i = 0, vals = [f(a), f(b)]; out.push(t.replace(/\{\}/g, function () { return vals[i++]; })); }
    }
    if (out.length) return out.join(" ");
    if (/no price available/i.test(s)) return "Немає поточної ціни монети — рівень перевірити неможливо, спробуйте за кілька секунд";
    if (/no open (shadow )?position/i.test(s)) return "Угоди по монеті вже немає — рівень не потрібен";
    return s;
  }
  window.vsvHumanReason = humanReason;
  function recToast(t, err) {
    var el = document.getElementById("rec-toast");
    if (!el) { el = document.createElement("div"); el.id = "rec-toast"; el.setAttribute("role", "status"); document.body.appendChild(el); }
    el.textContent = t; el.className = "rec-toast show" + (err ? " err" : "");
    /* 21.12: помилку тримаємо довше (12с) — її треба встигнути прочитати; клік закриває. */
    el.onclick = function () { clearTimeout(recToast._t); el.className = "rec-toast" + (err ? " err" : ""); };
    clearTimeout(recToast._t); recToast._t = setTimeout(function () { el.className = "rec-toast" + (err ? " err" : ""); }, err ? 12000 : 2600);
  }
  function recAddToWl(sym) {
    sym = String(sym || "").toUpperCase(); if (!sym || !pOk("sec_terminal")) return;
    if ((IW.wl || []).indexOf(sym) >= 0) { recToast(sym + " — уже у вашому WATCHLIST"); return; }
    if (IW.max && (IW.wl || []).length >= IW.max) { recToast("WATCHLIST заповнено: максимум " + IW.max + " монет — спершу приберіть одну", true); return; }
    saveMine({ add: sym }).then(function (d) {
      if (d && d.error) recToast(d.error, true);
      else if (d) { recToast("⭐ " + sym + " — додано до вашого WATCHLIST"); if (REC.rows.length) recRender(); }
      else recToast("не вдалося зберегти", true);
    });
  }
  document.addEventListener("click", function (e) {
    var c = e.target && e.target.closest ? e.target.closest("#rec-tbl [data-wladd]") : null;
    if (!c) return;
    e.preventDefault(); e.stopPropagation(); recAddToWl(c.getAttribute("data-wladd"));
  });
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Enter" && e.key !== " ") return;
    var c = e.target && e.target.closest ? e.target.closest("#rec-tbl [data-wladd]") : null;
    if (c) { e.preventDefault(); recAddToWl(c.getAttribute("data-wladd")); }
  });
  document.addEventListener("dblclick", function (e) {
    var tr = e.target && e.target.closest ? e.target.closest("#rec-tbl tr.rec-row[data-sym]") : null;
    if (tr && e.target.closest("[data-wladd]")) return;
    if (!tr || e.target.closest(".rec-an-btn") || e.target.closest(".rec-set-btn")) return;
    try { var sel = window.getSelection && window.getSelection(); if (sel) sel.removeAllRanges(); } catch (er) {}
    recOpenOnChart(tr.getAttribute("data-sym"), "rec");
  });

  function setFull(on) {
    var card = $("#iw-chart"), b = $("#iw-fs"); if (!card) return;
    on = !!on; card.classList.toggle("iw-full", on); document.body.classList.toggle("iw-full-on", on);
    if (!on && QM.map) qmMapDraw(null);
    if (!on && IW.view) { IW.view = ""; IW.sig = ""; IW.coin = null; renderList(); loadCoin(true); }
    if (b) { b.setAttribute("aria-pressed", on ? "true" : "false"); b.textContent = on ? "✕" : "⛶"; b.title = on ? "Згорнути (Esc)" : "На весь екран"; }
  }
  function isFull() { var c = $("#iw-chart"); return !!(c && c.classList.contains("iw-full")); }
  document.addEventListener("click", function (e) { var b = e.target.closest ? e.target.closest("#iw-fs") : null; if (b) { e.preventDefault(); setFull(!isFull()); } });
  document.addEventListener("keydown", function (e) { if ((e.key === "Escape" || e.key === "Esc") && isFull()) { setFull(false); } });

  function standardCandles() { try { return localStorage.getItem("vsv_candle_standard") === "1"; } catch (e) { return false; } }
  function applyCandlePalette() {
    if (!IW.series) return;
    var dark = (document.documentElement.getAttribute("data-theme") || "dark") === "dark", standard = standardCandles();
    var up = standard ? (dark ? "#00bb7f" : "#26a69a") : "#c7ccd6";
    var down = standard ? (dark ? "#fb2c36" : "#ef5350") : "#5b6475";
    IW.series.applyOptions({ upColor: up, downColor: down, borderVisible: !standard, borderUpColor: up, borderDownColor: standard ? down : "#8b94a5", wickUpColor: up, wickDownColor: standard ? down : "#8b94a5" });
  }

  function ensureChart() {
    if (IW.chart || !window.LightweightCharts) return !!IW.chart;
    var box = $("#iw-box"), dark = (document.documentElement.getAttribute("data-theme") || "dark") === "dark";
    IW.chart = LightweightCharts.createChart(box, {
      autoSize: true,
      layout: { background: { color: "transparent" }, textColor: dark ? "#8f9aad" : "#4b5565", fontFamily: "Inter,Segoe UI,sans-serif", fontSize: 13 },
      grid: { vertLines: { color: dark ? "rgba(42,46,57,.55)" : "rgba(225,229,235,.75)" }, horzLines: { color: dark ? "rgba(42,46,57,.55)" : "rgba(225,229,235,.75)" } },
      rightPriceScale: { borderColor: dark ? "#2a2e39" : "#d7dde5" },
      timeScale: { borderColor: dark ? "#2a2e39" : "#d7dde5", timeVisible: true, secondsVisible: false, rightOffset: 18, tickMarkFormatter: locTick },
      crosshair: { mode: 0 }, kineticScroll: { mouse: true, touch: true },
      handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: true },
      handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: { time: true, price: true }, axisDoubleClickReset: { time: true, price: true } },
      localization: { locale: "uk-UA", timeFormatter: locFull },
    });
    IW.series = IW.chart.addCandlestickSeries({ priceFormat: { type: "price", precision: 2, minMove: 0.01 } });
    applyCandlePalette();
    IW.prim = new BoxPrimitive(); IW.series.attachPrimitive(IW.prim); IW.pocLine = null;
    IW.chart.subscribeClick(function (p) { var s = p && p.point ? IW.prim.hitAt(p.point.x, p.point.y) : null; sigCard(s, p && p.point ? p.point.x : 0, p && p.point ? p.point.y : 0); });
    IW.chart.subscribeCrosshairMove(function (p) { var hit = p && p.point ? IW.prim.hitAt(p.point.x, p.point.y) : null; box.style.cursor = hit ? "pointer" : ""; });
    tvPanInit(box);

    if (window.VSV_PRO) { try { window.VSV_PRO.attach(IW); } catch (err) { console.error("[VSV_PRO]", err); } }
    return true;
  }

  function precisionOf(p) { p = Number(p) || 0; return p < 0.0001 ? 8 : p < 0.01 ? 6 : p < 1 ? 5 : p < 100 ? 4 : 2; }

  /* OB і VOB утворює бот. Тут не змінюємо їхні межі чи модель виявлення:
     лише відсіюємо пошкоджені дані, прив'язуємо до реальної ділянки OHLC
     та прибираємо звичайний блок після закриття за протилежною межею. */
  function blockGeometry(z, o) {
    var side = String(z.side || "").toUpperCase(), top = Number(z.top), bottom = Number(z.bottom), start = Number(z.start);
    if ((side !== "LONG" && side !== "SHORT") || !o.length || !isFinite(start) || !isFinite(top) || !isFinite(bottom) || top <= bottom) return null;
    if (start < Number(o[0].time) || start > Number(o[o.length - 1].time)) return null;
    return { start: snapSec(start, o), top: top, bottom: bottom, side: side };
  }
  function blockMitigated(z, o) {
    var step = o.length > 1 ? Number(o[1].time) - Number(o[0].time) : 0;
    var from = Number(z.start) + step; // свічка утворення не вважається ретестом
    for (var i = 0; i < o.length; i++) {
      var b = o[i]; if (Number(b.time) < from) continue;
      var close = Number(b.close); if (!isFinite(close)) continue;
      if (z.side === "LONG" && close < Number(z.bottom)) return true;
      if (z.side === "SHORT" && close > Number(z.top)) return true;
    }
    return false;
  }

  /* 16.12: «Дані зон» — ТЕКСТ (відсотки й обсяги) у блоках FVG / VOB. Увімкнено (деф.).
     Вимкнено → прибирається ЛИШЕ текст: зони, смуги, межі й кольори лишаються.
     Вибір памʼятає браузер (`vsv_zone_data`: "0" — вимкнено). */
  var ZD_KEY = "vsv_zone_data";
  function zoneDataOn() { try { return localStorage.getItem(ZD_KEY) !== "0"; } catch (e) { return true; } }
  function zoneDataSet(on) { try { localStorage.setItem(ZD_KEY, on ? "1" : "0"); } catch (e) {} }
  function zdBtnPaint() {
    var b = document.getElementById("iw-zdata"); if (!b) return;
    var on = zoneDataOn();
    b.classList.toggle("on", on); b.setAttribute("aria-pressed", on ? "true" : "false");
    b.title = on ? "Дані зон увімкнено: відсотки й обсяги у блоках FVG / VOB · клік — сховати текст"
                 : "Дані зон вимкнено: у блоках FVG / VOB немає тексту, зони й смуги лишаються · клік — показати";
  }
  function boxesOf(c) {
    var o = c.ohlc || [], out = [], zd = zoneDataOn();
    (c.vob || []).forEach(function (raw) {
      var g = blockGeometry(raw, o); if (!g) return;
      var v = Object.assign({}, raw, g);
      if (!v.breaker && blockMitigated(v, o)) return;
      var L = v.side === "LONG";
      /* 21.12: немає обсягу (Forex / cash-індекси) → розкладу немає, смуг 50/50 не малюємо */
      var vHas = Number(v.volume) > 0 && v.hi_pct != null;
      out.push({ kind: "vob", t: v.start, top: v.top, bottom: v.bottom, dashed: v.breaker,
        fill: L ? "rgba(34,197,94,.30)" : "rgba(242,54,69,.32)", stroke: L ? "rgba(34,197,94,.55)" : "rgba(242,54,69,.6)", text: L ? "#86efac" : "#fca5a5",
        volTxt: vHas ? fmtVol(v.volume, 3) : "", topPct: vHas ? v.hi_pct : null, botPct: vHas ? v.lo_pct : null, quiet: !zd,
        topCol: L ? "rgba(34,197,94,.45)" : "rgba(242,54,69,.45)", botCol: L ? "rgba(34,197,94,.18)" : "rgba(242,54,69,.18)",
        label: ((v.tf || (c.vob_tf !== "off" ? c.vob_tf : "")) ? tfWord(v.tf || c.vob_tf) + " " : "") + "VOB" + (v.breaker ? " ✕" : ""),
        sub: zd && vHas ? [fmtVol(v.volume, 3), v.hi_pct != null ? Math.round(Math.max(v.hi_pct, v.lo_pct)) + "%" : (v.pct != null ? v.pct + "%" : "")].filter(Boolean).join(" · ") : "" });
    });
    (c.ob || []).forEach(function (raw) {
      var g = blockGeometry(raw, o); if (!g) return;
      var b = Object.assign({}, raw, g);
      if (blockMitigated(b, o)) return;
      var L = b.side === "LONG", sw = b.fam === "swing";
      out.push({ kind: "ob", thin: true, t: b.start, top: b.top, bottom: b.bottom, dashed: false,
        fill: L ? "rgba(41,98,255,.16)" : "rgba(190,90,105,.18)", stroke: L ? "rgba(96,140,255,.4)" : "rgba(224,122,138,.45)", text: L ? "#93c5fd" : "#fda4af",
        label: "OB " + tfLbl(c.ob_tf), sub: (sw ? "swing" : "int") + (b.tag ? " · " + b.tag : "") });
    });
    if (IW.show_imb) (c.imb || []).forEach(function (z) {
      var L = z.side === "LONG", zHas = Number(z.vol) > 0;
      var t0 = snapSec(z.start, o), k0 = o.length - 1;
      while (k0 > 0 && Number(o[k0].time) > t0) k0--;
      out.push({ kind: "imb", thin: true, t: t0, top: z.top, bottom: z.bottom, ext: (o.length - 1 - k0) + IMB_EXT_BARS,
        fill: L ? IMB_BG_BUY : IMB_BG_SELL, stroke: "rgba(0,0,0,0)", text: L ? "#5eead4" : "#fdba74",
        volTxt: zHas ? fmtVol(z.vol, 3) : "", topPct: zHas ? z.sell_pct : null, botPct: zHas ? z.buy_pct : null, quiet: !zd,
        topCol: IMB_SELL, botCol: IMB_BUY, label: "FVG" });
    });
    return out;
  }

  /* 🔷 Фірмові сигнали VSV (02.12): коли увімкнено SBR — ЗАВЖДИ, лого замість
     B/S; стоять на свічці графіка, де сигнал спрацював (закриття його бару). */
  /* 🔔 21.12: на графіку — лише ОСТАННІ N міток SBR / VSV, а не вся історія */
  var SBR_LAST = 10;
  function vsvOf(c) {
    if (!IW.show_sbr) return [];
    var o = c.ohlc || [], byT = {}, out = [];
    if (!o.length) return [];
    o.forEach(function (b) { byT[b.time] = b; });
    (c.vsv_sig || []).forEach(function (s) {
      var ct = (s.ct || s.t) - 1; if (ct < o[0].time) return;
      var t = snapSec(ct, o), bar = byT[t]; if (!bar) return;
      out.push(Object.assign({ hi: bar.high, lo: bar.low, close: bar.close }, s, { t: t, kind: "vsv" }));
    });
    return out.slice(-SBR_LAST);
  }

  function sbrOf(c) {
    if (!IW.show_sbr) return [];
    var o = c.ohlc || [], byT = {}, out = [], same = !c.sbr_eff || c.sbr_eff === (c.tf || IW.tf);
    if (!o.length) return [];
    o.forEach(function (b) { byT[b.time] = b; });
    (c.sbr || []).forEach(function (s) {
      /* Свій TF — свічка сигналу; інший TF — свічка ГРАФІКА, на якій сигнал
         спрацював (закриття його бару), щоб позначка стояла в момент сигналу. */
      var t = same ? s.t : snapSec((s.ct || s.t) - 1, o);
      if (!same && ((s.ct || s.t) - 1 < o[0].time)) return;      // раніше за графік
      var bar = byT[t]; if (!bar) return;
      out.push(Object.assign({ hi: bar.high, lo: bar.low, close: bar.close }, s, { t: t, tf: String(s.tf || "").toUpperCase() }));
    });
    return out.slice(-SBR_LAST);
  }

  /* ⚠ 24.11: сигнали «Аномалії обсягу» — та сама позначка B/S, що SBR, лише
     ІНШОГО кольору; стоїть на свічці графіка, де сигнал спрацював (ct). */
  var ANOM_LONG = "#38bdf8", ANOM_SHORT = "#f59e0b";
  function anomOf(c) {
    if (!IW.show_anom) return [];
    var o = c.ohlc || [], byT = {}, out = [];
    if (!o.length) return [];
    o.forEach(function (b) { byT[b.time] = b; });
    (c.anom_sig || []).forEach(function (s) {
      var ct = s.ct || s.t; if (ct < o[0].time) return;
      var t = snapSec(ct, o), bar = byT[t]; if (!bar) return;
      out.push(Object.assign({ hi: bar.high, lo: bar.low, close: bar.close }, s, { t: t, kind: "anom" }));
    });
    return out;
  }

  function sigCard(s, x, y) {
    var box = $("#iw-box"), el = $("#iw-sig");
    if (!box) return;
    if (!el) { el = document.createElement("div"); el.id = "iw-sig"; el.className = "iw-sig"; box.appendChild(el); sigDragInit(el, box); }
    if (!s) { el.style.display = "none"; IW.sigSel = null; sigArrow(); return; }
    IW.sigSel = { t: s.t, side: s.side, kind: s.kind || "" };
    if (s.kind === "anom") { anomCard(el, box, s, x, y); return; }
    if (s.kind === "vsv") { vsvCard(el, box, s, x, y); return; }
    var S = s.side === "SHORT", ct = sct(s), dd = ct ? locDM(ct) : "", slPct = s.sl && s.close ? Math.abs(s.sl / s.close - 1) * 100 : null;
    var row = function (k, v, cls) { return '<div class="r"><span>' + k + '</span><b class="' + (cls || "") + '">' + v + "</b></div>"; };
    var sc = s.score != null ? Number(s.score) : null, scCls = sc == null ? "" : (sc >= 85 ? "v-hi" : (sc >= 65 ? "v-mid" : "v-lo"));
    el.innerHTML =
      '<div class="h ' + (S ? "short" : "long") + '"><span class="tag">' + (S ? "S" : "B") + "</span>" + (S ? "SHORT" : "LONG") + (s.n ? " #" + s.n : "") +
      '<span class="tf">SBR · ' + esc(s.tf || "") + " · " + esc(dd) + " " + esc(ct ? locHM(ct) : "") + "</span>" +
      '<button class="x" aria-label="Закрити">×</button></div>' +
      row("Trigger", fmtPrice(s.trigger), "v-trg") +
      '<div class="r"><span>Score<small>(сила)</small></span><b class="' + scCls + '">' + (sc != null ? sc.toFixed(2) + "%" : "—") + "</b></div>" +
      row("Ризик", esc(s.risk || "—"), "v-risk") +
      row("SL", fmtPrice(s.sl) + (slPct != null ? ' <i>' + slPct.toFixed(2) + "%</i>" : ""), "v-sl");
    el.classList.toggle("is-short", S); el.classList.toggle("is-long", !S); el.classList.remove("is-anom"); el.style.display = "block";
    var bw = box.clientWidth, bh = box.clientHeight, ew = el.offsetWidth, eh = el.offsetHeight;
    var left = Math.min(Math.max(8, x + 14), bw - ew - 8), top = Math.min(Math.max(8, y - eh / 2), bh - eh - 8);
    el.style.left = left + "px"; el.style.top = top + "px"; sigArrowLoop();
  }

  /* 🔷 Картка фірмового сигналу VSV (02.12): бік, час, Trigger, SL — без Score і Ризику. */
  function vsvCard(el, box, s, x, y) {
    var S = s.side === "SHORT", ct = sct(s);
    el.innerHTML =
      '<div class="h ' + (S ? "short" : "long") + '"><span class="tag vsv-tag"><img src="' + vsvLogoSrc() + '" alt="VSV"></span>' + (S ? "SHORT" : "LONG") +
      '<span class="tf">VSV · ' + esc(ct ? locDM(ct) : "") + " " + esc(ct ? locHM(ct) : "") + "</span>" +
      '<button class="x" aria-label="Закрити">×</button></div>' +
      '<div class="r vsv-attn"><span>На графіку відбуваються зміни, що потребують уваги</span></div>';
    el.classList.toggle("is-short", S); el.classList.toggle("is-long", !S); el.classList.remove("is-anom"); el.style.display = "block";
    var bw = box.clientWidth, bh = box.clientHeight, ew = el.offsetWidth, eh = el.offsetHeight;
    var left = Math.min(Math.max(8, x + 14), bw - ew - 8), top = Math.min(Math.max(8, y - eh / 2), bh - eh - 8);
    el.style.left = left + "px"; el.style.top = top + "px"; sigArrowLoop();
  }

  /* ⚠ 02.12: картка сигналу аномалій — підпис над значенням, ціна й order flow
     поруч, етапи нумерованим списком; КОЖНА фраза окремим елементом (переклад). */
  function anomCard(el, box, s, x, y) {
    var S = s.side === "SHORT", ct = s.ct || s.t;
    var st = (s.stages || []).filter(Boolean);
    var fl = s.adir ? '<b class="' + (s.adir === "LONG" ? "v-hi" : "v-sl") + '"><span>' + (s.adir === "LONG" ? "▲" : "▼") + "</span> <span>" + esc(s.adir) + "</span></b>" : "<b>—</b>";
    el.innerHTML =
      '<div class="h ' + (S ? "short" : "long") + '"><span class="tag">' + (S ? "S" : "B") + "</span><span>" + (S ? "SHORT" : "LONG") + "</span>" +
      '<span class="tf"><span>⚠ Аномалії</span> · <span>' + esc(locDM(ct)) + " " + esc(locHM(ct)) + "</span></span>" +
      '<button class="x" aria-label="Закрити">×</button></div>' +
      '<div class="an-blk"><div class="an-k">Сетап</div><div class="an-name">' + esc(s.name || "—") + "</div></div>" +
      '<div class="an-grid"><div class="an-blk"><div class="an-k">Ціна сигналу</div><b class="v-trg">' + (s.px ? fmtPrice(s.px) : "—") + "</b></div>" +
      '<div class="an-blk"><div class="an-k">Order flow 6 год</div>' + fl + "</div></div>" +
      (st.length ? '<div class="an-blk"><div class="an-k">Етапи</div><ol class="an-st">' +
        st.map(function (x) { return '<li><i>✓</i><span>' + esc(x) + "</span></li>"; }).join("") + "</ol></div>" : "");
    el.classList.toggle("is-short", S); el.classList.toggle("is-long", !S); el.classList.add("is-anom"); el.style.display = "block";
    var bw = box.clientWidth, bh = box.clientHeight, ew = el.offsetWidth, eh = el.offsetHeight;
    var left = Math.min(Math.max(8, x + 14), bw - ew - 8), top = Math.min(Math.max(8, y - eh / 2), bh - eh - 8);
    el.style.left = left + "px"; el.style.top = top + "px"; sigArrowLoop();
  }

  function sigAnchor() {
    var sel = IW.sigSel, hits = (IW.prim && IW.prim._hits) || []; if (!sel) return null;
    for (var i = 0; i < hits.length; i++) {
      var h = hits[i], g = h.sig || {};
      if (g.t === sel.t && g.side === sel.side && (g.kind || "") === (sel.kind || "")) return { x: (h.x0 + h.x1) / 2, y: (h.y0 + h.y1) / 2, r: (h.x1 - h.x0) / 2 };
    }
    return null;
  }

  function sigEdge(L, T, W, H, tx, ty) {
    var cx = L + W / 2, cy = T + H / 2, dx = tx - cx, dy = ty - cy;
    if (!dx && !dy) return null;
    var k = Math.min(dx ? (W / 2) / Math.abs(dx) : Infinity, dy ? (H / 2) / Math.abs(dy) : Infinity);
    if (k >= 1) return null;
    return { x: cx + dx * k, y: cy + dy * k, ux: dx, uy: dy };
  }

  function sigArrow() {
    var box = $("#iw-box"), el = $("#iw-sig"); if (!box) return false;
    var svg = $("#iw-sig-arrow");
    if (!svg) { svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); svg.id = "iw-sig-arrow"; svg.setAttribute("class", "iw-sig-arrow"); svg.innerHTML = '<path class="tail"/><path class="edge"/><circle class="ring" r="0"/>'; box.appendChild(svg); }
    var a = el && el.style.display !== "none" ? sigAnchor() : null;
    if (!a) { svg.style.display = "none"; return !!(el && el.style.display !== "none"); }
    var L = el.offsetLeft, T = el.offsetTop, W = el.offsetWidth, H = el.offsetHeight, e = sigEdge(L, T, W, H, a.x, a.y);
    if (!e) { svg.style.display = "none"; return true; }
    
    var len = Math.hypot(a.x - e.x, a.y - e.y) || 1, ux = (a.x - e.x) / len, uy = (a.y - e.y) / len;
    var tx = a.x - ux * (a.r + 3), ty = a.y - uy * (a.r + 3);
    var half = Math.min(13, Math.max(6, len / 4)), px = -uy * half, py = ux * half;
    
    // ЗМІНА: Заводимо основу стрілки глибоко всередину картки, щоб вона зливалася з нею
    var bx = e.x - ux * 24, by = e.y - uy * 24;
    
    var mx = (bx + tx) / 2, my = (by + ty) / 2;
    var c1x = mx + px * 0.35, c1y = my + py * 0.35, c2x = mx - px * 0.35, c2y = my - py * 0.35;
    var A = (bx + px) + "," + (by + py), B = (bx - px) + "," + (by - py), P = tx + "," + ty;
    
    svg.style.display = "block"; svg.setAttribute("width", box.clientWidth); svg.setAttribute("height", box.clientHeight);
    var path = svg.querySelector(".tail"), edge = svg.querySelector(".edge"), ring = svg.querySelector(".ring");
    
    path.setAttribute("d", "M" + A + " Q" + c1x + "," + c1y + " " + P + " Q" + c2x + "," + c2y + " " + B + " Z");
    edge.setAttribute("d", "M" + A + " Q" + c1x + "," + c1y + " " + P + " Q" + c2x + "," + c2y + " " + B);
    
    ring.setAttribute("cx", a.x); ring.setAttribute("cy", a.y); ring.setAttribute("r", a.r + 3);
    var S = IW.sigSel && IW.sigSel.side === "SHORT"; svg.classList.toggle("short", S); svg.classList.toggle("long", !S); svg.classList.toggle("anom", !!(IW.sigSel && IW.sigSel.kind === "anom"));
    return true;
  }

  function sigArrowLoop() {
    if (IW.sigRaf) return;
    var step = function () { IW.sigRaf = null; if (sigArrow()) IW.sigRaf = requestAnimationFrame(step); };
    IW.sigRaf = requestAnimationFrame(step);
  }

  function sigDragInit(el, box) {
    var d = null;
    el.addEventListener("pointerdown", function (e) {
      if (e.button !== 0 || !(e.target.closest && e.target.closest(".h")) || e.target.closest(".x")) return;
      d = { id: e.pointerId, sx: e.clientX, sy: e.clientY, l: el.offsetLeft, t: el.offsetTop };
      try { el.setPointerCapture(e.pointerId); } catch (x) {} el.classList.add("drag"); e.preventDefault();
    });
    el.addEventListener("pointermove", function (e) {
      if (!d || e.pointerId !== d.id) return;
      var bw = box.clientWidth, bh = box.clientHeight, ew = el.offsetWidth, eh = el.offsetHeight;
      var l = Math.min(Math.max(0, d.l + e.clientX - d.sx), Math.max(0, bw - ew)), t = Math.min(Math.max(0, d.t + e.clientY - d.sy), Math.max(0, bh - eh));
      el.style.left = l + "px"; el.style.top = t + "px"; sigArrow();
    });
    var end = function (e) { if (!d || (e && e.pointerId !== d.id)) return; d = null; el.classList.remove("drag"); };
    el.addEventListener("pointerup", end); el.addEventListener("pointercancel", end);
    ["wheel", "dblclick"].forEach(function (ev) { el.addEventListener(ev, function (e) { e.stopPropagation(); }); });
  }

  document.addEventListener("click", function (e) { if (e.target.closest && e.target.closest("#iw-sig .x")) sigCard(null); });

  var HL_BULL = "#00e676", HL_BEAR = "#ff1744", HL_PX = 9;
  function structOf(c) {
    var o = c.ohlc || [], lines = [], marks = [], hl = []; if (!o.length) return { lines: lines, marks: marks, hl: hl };
    var first = o[0].time;
    (c.events || []).forEach(function (e) {
      if (!e.to || e.to < first) return;
      var bull = e.dir === "bull", col = bull ? "#22c55e" : "#ef4444", t2 = snapSec(e.to, o);
      lines.push({ t1: snapSec(e.from, o), t2: t2, price: e.level, color: col, dashed: e.tag !== "BOS", text: e.tag, up: bull });
    });
    // 📈 HH/HL/LH/LL: мітка над (high) / під (low) свічкою півота, яскравий
    // колір напрямку структури; малює примітив (свій, менший шрифт HL_PX). Півот іншого TF прив'язується до свічки графіка.
    (c.hl || []).forEach(function (h) {
      if (!h.t || h.t < first) return;
      var bull = h.dir === "bull";
      hl.push({ t: snapSec(h.t, o), price: h.price, high: !!h.high, color: bull ? HL_BULL : HL_BEAR, text: h.type });
    });
    return { lines: lines, marks: marks, hl: hl };
  }

  function setShl(shl) {
    if (!IW.series) return;
    var key = shl && IW.show_shl ? [shl.tf, (shl.high || {}).price, (shl.low || {}).price, (shl.high || {}).label, (shl.low || {}).label, _lvTitleOff()].join("|") : "";
    if (key === IW.shlKey) return;
    (IW.shlLines || []).forEach(function (l) { try { IW.series.removePriceLine(l); } catch (x) {} });
    IW.shlLines = []; IW.shlKey = key; if (!shl || !IW.show_shl) return;
    [["high", "#f87171"], ["low", "#4ade80"]].forEach(function (p) {
      var v = shl[p[0]]; if (!v || !(v.price > 0)) return;
      IW.shlLines.push(IW.series.createPriceLine({ price: Number(v.price), color: p[1], lineWidth: 1, lineStyle: 0, axisLabelVisible: true, lineVisible: !_lvTitleOff(), title: _lvTitleOff() ? "" : (v.label || "") + " " + (shl.tf || "") }));
    });
  }

  function setPoc(poc) {
    if (!IW.series) return;
    if (IW.pocLine) { try { IW.series.removePriceLine(IW.pocLine); } catch (x) {} IW.pocLine = null; }
    if (!poc || !poc.poc || !IW.show_poc) return;
    IW.pocLine = IW.series.createPriceLine({ price: Number(poc.poc), color: "#f5f5f5", lineWidth: 1, lineStyle: 0, axisLabelVisible: true, lineVisible: !_lvTitleOff(), title: _lvTitleOff() ? "" : "POC" });
  }
  function _lvTitleOff() { return !!(LQ && LQ.on && LQ.data); }
  function liqLevelTitles() { if (!IW.series) return; var c = IW.coin || {}; setShl(c.shl); setPoc(c.poc); if (IW.prim && IW.prim._req) IW.prim._req(); }

  /* 🧠 13.12: вердикт Decision по монеті — у шапці графіка, у два рядки
     (той самий `compute_decision`, що банер Decision бота; кеш сервера 30с). */
  var DEC = { sym: "", d: null, at: 0, busy: false };
  /* 22.12: останні вердикти — у браузері (≤20 монет, ≤10 хв). На старті й при
     виборі монети рядок Decision показується ОДРАЗУ, а сервер оновлює його за мить;
     поки вердикту немає — заглушка тієї самої висоти (шапка графіка не «стрибає»). */
  var DEC_CACHE = "vsv_dec_v1", DEC_CACHE_MAX_MS = 10 * 60000, DEC_CACHE_N = 20;
  function decCacheGet(sym) {
    try {
      var m = JSON.parse(localStorage.getItem(DEC_CACHE) || "{}"), r = m && m[sym];
      if (r && r.d && r.d.ok && Date.now() - Number(r.at || 0) < DEC_CACHE_MAX_MS) return r.d;
    } catch (x) {}
    return null;
  }
  function decCachePut(sym, d) {
    if (!d || !d.ok) return;
    try {
      var m = JSON.parse(localStorage.getItem(DEC_CACHE) || "{}") || {};
      m[sym] = { at: Date.now(), d: d };
      var ks = Object.keys(m).sort(function (a, b) { return Number(m[b].at) - Number(m[a].at); });
      ks.slice(DEC_CACHE_N).forEach(function (k) { delete m[k]; });
      localStorage.setItem(DEC_CACHE, JSON.stringify(m));
    } catch (x) {}
  }
  /* 13.12: другий рядок — фактори «за» окремими пунктами ✓ і застереження «попри …» ⚠,
     без суцільного речення, що обрізалось «…». Повний текст — у підказці. */
  /* 14.12: вердикт Decision — ФРАЗАМИ (кожна окремим вузлом): перекладач сторінки
     перекладає фразу цілком, а склеєне речення лишалось би напівперекладеним.
     Формат сервера: «A + B → підтверджують SIDE (попри C) — ⚠ обмежено: вхід у зону
     розвороту CTR (зона N%)». Обмеження відрізаємо ПЕРШИМ — інакше дужки обох
     частин зливались і текст обрізався посередині. */
  function decParts(raw) {
    var t = String(raw || "").trim(), lim = null, lm = t.match(/\s*—\s*⚠\s*обмежено:\s*вхід у зону розвороту CTR\s*\((.+?)\)\s*$/);
    if (lm) { lim = lm[1]; t = t.slice(0, lm.index).trim(); }
    var m = t.match(/^(.*?)\s*→\s*підтверджують\s+(LONG|SHORT)\s*(?:\(\s*попри\s+(.*)\))?\s*$/);
    if (m) return { pros: m[1].split(/\s+\+\s+/).filter(Boolean), side: m[2], why: String(m[3] || "").trim(), lim: lim };
    var mx = t.match(/^Змішані сигнали:\s*(.*?)\s*—\s*чіткої переваги немає$/);
    if (mx) return { mixed: mx[1].split(/,\s+/).filter(Boolean), lim: lim };
    return { plain: t, lim: lim };
  }
  /* 14.12: кольори — ТІ САМІ, що банер Decision бота: Premium / перекупленість /
     SHORT — червоний, Discount / перепроданість / LONG — зелений, Equilibrium —
     сірий, «обмежено» — бурштин. Фраза лишається одним вузлом (інакше перекладач
     її не впізнає), тож колір — на всю фразу за її ключовим словом. */
  function decSideCls(x) {
    x = String(x || "");
    if (/перекупленість|Premium/.test(x)) return " neg";
    if (/перепроданість|Discount/.test(x)) return " pos";
    if (/Equilibrium/.test(x)) return " eq";
    return /\bLONG\b/.test(x) ? " pos" : /\bSHORT\b/.test(x) ? " neg" : "";
  }
  function decSeg(x, cls) { return '<span class="iw-dec-seg' + (cls || decSideCls(x)) + '">' + esc(x) + "</span>"; }
  /* 21.12: структура з сервера (`rationale_parts`) — без розбору тексту і без
     дублів: фактор «назва: значення», окремо «проти» і ОДИН ризик CTR (що
     загрожує угоді + що бот зробив). Кожен шматок — окремий вузол для перекладу. */
  function decPh(ph, cls) {
    if (!ph) return "";
    return (ph.k ? decSeg(ph.k, " k") : "") + (ph.v ? decSeg(ph.v, cls) : "");
  }
  function decPartsHTML(p) {
    var h = "";
    if (p.mixed && p.mixed.length) {
      h += '<span class="iw-dec-pro">' + decSeg("Змішані сигнали", " m") + "</span>" +
        p.mixed.map(function (x) { return '<span class="iw-dec-pro">' + decPh(x) + "</span>"; }).join("") +
        '<span class="iw-dec-pro">' + decSeg("чіткої переваги немає", " m") + "</span>";
    } else if (p.plain && !(p.pros && p.pros.length)) {
      h += '<span class="iw-dec-pro">' + decSeg(p.plain) + "</span>";
    }
    (p.pros || []).forEach(function (x) { h += '<span class="iw-dec-pro"><i>✓</i>' + decPh(x) + "</span>"; });
    /* 22.12: значення «проти» — кольором СВОГО напрямку (LONG зелений / SHORT червоний). */
    if (p.against) h += '<span class="iw-dec-why"><i>✗</i>' + decSeg("проти", " m") + decPh(p.against) + "</span>";
    /* 22.12: ризик — стисло, в один рядок із рештою; пояснення — у підказці. */
    if (p.risk) h += '<span class="iw-dec-lim" title="' + esc(p.risk.tail || "") + '"><i>⚠</i>' + decSeg(p.risk.lead, " w") +
      (p.risk.zone ? decSeg(p.risk.zone, decSideCls(p.risk.zone) + " z") : "") + "</span>";
    return h;
  }
  function decSkel() {
    return '<span class="iw-dec dec-flat dec-skel" aria-hidden="true"><span class="iw-dec-l1"><b class="iw-dec-h">Decision</b>' +
      '<span class="iw-dec-v">···</span></span><span class="iw-dec-l2"><span class="iw-dec-pro"><span class="iw-dec-seg m">рахується вердикт…</span></span></span></span>';
  }
  function decHead(sym) {
    if (!sym || isStock(sym) || !pOk("sec_terminal")) return "";
    var d = DEC.sym === sym ? DEC.d : null;
    if (!d) {
      var c = decCacheGet(sym);
      if (c) { DEC.sym = sym; DEC.d = c; DEC.at = 0; d = c; }
    }
    if (!(DEC.sym === sym && DEC.at) && !DEC.busy && Date.now() - (DEC.failAt || 0) > 10000) setTimeout(decTick, 0);   // одразу, не чекаючи інтервалу
    if (!d) return decSkel();
    if (!d.ok) return "";
    var rec = String(d.recommended || "NEUTRAL"), cls = rec === "LONG" ? "long" : rec === "SHORT" ? "short" : "flat";
    var pr = d.parts ? null : decParts(d.rationale), l2 = "";
    if (d.parts) l2 = decPartsHTML(d.parts);
    else if (pr.pros) {
      l2 = pr.pros.map(function (x) { return '<span class="iw-dec-pro"><i>✓</i>' + decSeg(x) + "</span>"; }).join("") +
        (pr.why ? '<span class="iw-dec-why"><i>⚠</i>' + decSeg("попри", " m") + decSeg(pr.why) + "</span>" : "");
    } else if (pr.mixed) {
      l2 = '<span class="iw-dec-pro">' + decSeg("Змішані сигнали:", " m") + "</span>" +
        pr.mixed.map(function (x) { return '<span class="iw-dec-pro">' + decSeg(x) + "</span>"; }).join("") +
        '<span class="iw-dec-pro">' + decSeg("чіткої переваги немає", " m") + "</span>";
    } else if (pr.plain) l2 = '<span class="iw-dec-pro">' + decSeg(pr.plain) + "</span>";
    if (pr && pr.lim) l2 += '<span class="iw-dec-lim"><i>⚠</i>' + decSeg("обмежено: вхід у зону розвороту CTR", " w") + decSeg(pr.lim) + "</span>";
    var tip = recT("Вердикт Decision Center по монеті (ймовірність LONG / SHORT і що його підтверджує)") + (d.rationale ? "\n" + d.rationale : "");
    /* 13.12: уся шапка — у ДВА рядки: 1-й — монета · ціна · PD · POC · OHLC,
       2-й — вердикт Decision на всю ширину (CSS: order + flex-basis 100%). */
    return '<span class="iw-dec dec-' + cls + '" title="' + esc(tip) + '">' +
      '<span class="iw-dec-l1"><b class="iw-dec-h">' + esc(d.headline) + "</b>" + (d.verdict_ua ? '<span class="iw-dec-v v-' + esc(d.verdict || "") + '">' + esc(d.verdict_ua) + "</span>" : "") + "</span>" +
      (l2 ? '<span class="iw-dec-l2">' + l2 + "</span>" : "") + "</span>";
  }
  function decTick() {
    var sym = curSym();
    if (!sym || isStock(sym) || DEC.busy || !pOk("sec_terminal") || document.hidden) return;
    if (DEC.sym === sym && DEC.at && Date.now() - DEC.at < 30000) return;
    DEC.busy = true;
    api("/api/info/decision?symbol=" + encodeURIComponent(sym)).then(function (d) {
      if (curSym() !== sym) return;
      DEC.sym = sym; DEC.d = d; DEC.at = Date.now(); decCachePut(sym, d);
      if (DEC.sig !== JSON.stringify(d)) { DEC.sig = JSON.stringify(d); renderHead(); }
    }).catch(function () { DEC.failAt = Date.now(); }).then(function () { DEC.busy = false; });
  }
  setInterval(decTick, 3000);
  /* 14.12: кнопка POC (+ дні і TF) — у ШАПЦІ графіка, одразу за Premium/Discount.
     Вузол один і той самий (обробники делеговані на document), тож шапка, що
     перемальовується, просто ставить його у свій слот. */
  function zdBtnPlace() {
    var zd = IW.zdBtn || (IW.zdBtn = document.getElementById("iw-zdata")), top = document.getElementById("iw-layers-top");
    if (!zd || !top) return;
    var qm = top.querySelector('[data-layer="show_qm"]');
    if (qm) { if (zd.parentNode !== top || zd.previousElementSibling !== qm) qm.insertAdjacentElement("afterend", zd); }
    else if (zd.parentNode !== top) top.appendChild(zd);
    zd.hidden = false; zdBtnPaint();
  }
  function pocCtlPlace(h) {
    var ctl = IW.pocCtl || (IW.pocCtl = document.getElementById("iw-poc-ctl"));
    zdBtnPlace();
    if (!ctl) return;
    var slot = document.getElementById("iw-poc-slot");
    if (slot && slot.parentNode === h) { slot.parentNode.replaceChild(ctl, slot); ctl.classList.add("in-head"); }
  }
  document.addEventListener("click", function (e) {
    var b = e.target.closest ? e.target.closest("#iw-zdata") : null; if (!b) return;
    e.preventDefault(); zoneDataSet(!zoneDataOn()); zdBtnPaint();
    if (IW.coin) drawCoin(IW.coin, false);
  });

  function renderHead(quotesOnly) {
    var h = $("#iw-head"), lg = $("#iw-legend");
    if (!h) return;
    var sym = curSym();
    if (!sym) { h.innerHTML = '<span class="iw-title">—</span>'; IW.layerLg = ""; if (lg) legendPaint(); return; }
    var c = IW.coin || {}, px = livePx(sym);
    if (quotesOnly) {
      var quote = h.querySelector(".iw-px");
      if (quote) {
        var qt = px ? fmtPrice(px) : "—", qc = "iw-px" + dirCls(sym);
        if (quote.textContent !== qt) quote.textContent = qt;
        if (quote.className !== qc) quote.className = qc;
        return;
      }
    }
    /* OHLC-легенда переїхала у шапку графіка; SBR-бейджі 1H/4H видалені. */
    /* 17.11: OHLC-легенду НЕ перестворюємо — шапка перемальовується щосекунди
       (жива ціна), і порожній новий вузол легенди блимав «то є, то нема», доки
       її не домальовувало наступне оновлення. Тепер той самий вузол
       переноситься в нову розмітку, а незмінна шапка не чіпається взагалі. */
    var headHtml = '<span class="iw-title' + mmCls(sym) + '" title="' + esc(mmTip(sym)) + '">' + tvSym(sym, !!(c.src && c.src !== "ext")) + "</span>" +
      (IW.view ? '<span class="iw-peek" title="Монета відкрита подвійним кліком із таблиці. Вихід із повного екрана (Esc / ✕ / подвійний клік) повертає вашу монету.">' + esc(viewSrcLabel(IW.viewSrc)) + '</span>' : "") +
      '<span class="iw-px' + dirCls(sym) + '">' + (px ? fmtPrice(px) : "—") + "</span>" + decHead(sym) + (pOk("ly_pd") ? pdBadge(c.pd) : "") + (pOk("ly_poc") ? '<span id="iw-poc-slot"></span>' + pocBadge(c.poc, c.poc_state) : "") +
      (c.src === "ext" ? '<span class="bdg warn ext-badge" title="Поза WATCHLIST бота — розрахунок окремим потоком">🛰 NOT IN BOT</span>' : "");
    var keepLg = document.getElementById("tv-ohlc"), keepCoin = document.getElementById("iw-head-coin");
    var _pc = IW.pocCtl || document.getElementById("iw-poc-ctl");
    if (h._headSig !== headHtml || !keepLg || keepLg.parentNode !== h || !keepCoin || keepCoin.parentNode !== h ||
        (_pc && pOk("ly_poc") && _pc.parentNode !== h)) {
      h.innerHTML = headHtml;
      h._headSig = headHtml;
      if (!keepCoin || keepCoin.getAttribute("data-coin") !== sym) {
        var coinWrap = document.createElement("span");
        coinWrap.innerHTML = coinIcon(sym, "coin-ic-head"); keepCoin = coinWrap.firstChild; keepCoin.id = "iw-head-coin";
      }
      h.insertBefore(keepCoin, h.firstChild);
      if (!keepLg) {
        keepLg = document.createElement("span");
        keepLg.className = "tv-ohlc"; keepLg.id = "tv-ohlc";
        keepLg.innerHTML = '<span class="ohlc-legend"></span>';
      }
      h.appendChild(keepLg);
    }
    pocCtlPlace(h);
    /* Легенда шарів переїхала в нижній рядок графіка (chart-footer). */
    IW.layerLg =
      '<span title="Volumized Order Block"><i style="background:rgba(34,197,94,.55)"></i>VOB ' + tfLbl(IW.vob_tf) + "</span>" +
      '<span title="Order Block"><i style="background:rgba(41,98,255,.2);outline:1px solid rgba(120,160,255,.7)"></i>OB ' + tfLbl(IW.ob_tf) + "</span>" +
      '<span title="CHoCH — зміна характеру руху · BOS — злам структури"><i style="background:#22c55e;height:2px"></i>CHoCH/BOS</span>' +
      '<span title="FVG — Fair Value Gap (імбаланс) з розкладом обсягу покупців / продавців"><i style="background:rgba(234,128,38,.6)"></i>FVG</span>' +
      '<span title="SBR — Session Band Reversal"><i style="background:#f23645;width:9px"></i><i style="background:#22c55e;width:9px;margin-left:-3px"></i>SBR</span>' +
      '<span title="POC — Point of Control"><i style="background:#f5f5f5;height:2px"></i>POC</span>' +
      '<span title="High / Low — межі дилінг-діапазону"><i style="background:#f87171;height:2px;width:7px"></i><i style="background:#4ade80;height:2px;width:7px;margin-left:-3px"></i>High/Low</span>';
    if (lg) legendPaint();
  }

  function setNote(t) {
    var n = $("#iw-note"); if (!n) return;
    /* Усі повідомлення про процес завантаження — лише у новому вигляді
       лоадера; тексти помилок лишаються текстовими. */
    var s = String(t || "");
    if (s && /завантаж|очіку|рахуєть|loading|загруз/i.test(s) && !/не вдалося|не завантажилась|помилка|error|fail/i.test(s)) { setLoading(); return; }
    n.textContent = s; n.style.display = s ? "" : "none";
  }
  function chartLoading(on) {
    var box = $("#iw-box");
    if (box) box.classList.toggle("is-loading", !!on);
  }
  function setLoading(sub) {
    /* Єдиний вигляд процесу завантаження скрізь: лого → LOADING → круг.
       Жодних додаткових текстів. Непрозорий шар перекриває й попередні
       свічки, й SVG-малюнки / QM-позиції до фінального рендера монети. */
    var n = $("#iw-note"); if (!n) return;
    chartLoading(true);
    /* 16.12: шар НЕ перестворюємо, якщо він уже на екрані — інакше лого щоразу
       вантажилось заново і на мить показувало сірий квадрат із текстом «VSV»
       (alt). Оновлюємо лише підпис; немає картинки → запасне лого PNG. */
    var cur = n.querySelector(".chart-loading");
    if (cur && n.style.display !== "none") {
      var sm = cur.querySelector(".chart-loading-sub");
      if (sub) { if (!sm) { sm = document.createElement("small"); sm.className = "chart-loading-sub"; cur.appendChild(sm); } sm.textContent = sub; }
      else if (sm) sm.remove();
      return;
    }
    n.innerHTML = '<span class="chart-loading" role="status" aria-label="LOADING"><img src="' + vsvLogoSrc() + '" alt="" decoding="sync" onerror="this.onerror=null;this.src=\'img/logo.png\'"><b>LOADING</b><span class="boot-spin" aria-hidden="true"></span>' + (sub ? '<small class="chart-loading-sub">' + esc(sub) + '</small>' : '') + '</span>';
    n.style.display = "";
  }
  function setWait(c) {
    var w = $("#iw-tf-wait"); if (!w) return;
    var parts = []; if (c && c.ob_wait) parts.push("OB " + tfLbl(c.ob_tf)); if (c && c.vob_wait) parts.push("VOB " + tfLbl(c.vob_tf)); if (c && c.hl_wait) parts.push("HH/HL " + tfLbl(c.hl_tf)); if (c && c.sbr_wait) parts.push("SBR " + tfLbl(c.sbr_eff)); if (c && c.vsv_wait) parts.push("VSV");
    w.innerHTML = parts.length ? '<span class="wait">⏳ рахується: ' + esc(parts.join(", ")) + "</span>" : "";
  }

  /* ⚡ 15.11 ЖИВА СВІЧКА як у TradingView: публічний WebSocket Bybit
     (kline.<iv>.<SYM>) прямо з браузера — ціна рухається щосекунди, сервер
     бота не навантажується. Мережа/обрив → перепідключення з паузою; полл
     сервера (раз на 15-30с) лишається запасним шляхом. */
  var LIVE_WS_URL = "wss://stream.bybit.com/v5/public/linear";
  var LIVE_IV = { "1m": "1", "3m": "3", "5m": "5", "15m": "15", "30m": "30", "1h": "60", "2h": "120", "4h": "240", "6h": "360", "12h": "720", "1d": "D" };
  function liveIv(tf) { return LIVE_IV[String(tf || "").toLowerCase()] || null; }
  function liveBarOf(k) {
    if (!k) return null;
    var t = Math.floor(Number(k.start) / 1000), o = Number(k.open), h = Number(k.high), l = Number(k.low), c = Number(k.close);
    if (!(t > 0) || !(c > 0) || !(h > 0) || !(l > 0)) return null;
    return { time: t, open: o, high: h, low: l, close: c, confirm: !!k.confirm };
  }
  function LiveKline(onBar, onTrade) { this.onBar = onBar; this.onTrade = onTrade || null; this.ws = null; this.key = ""; this.tkey = ""; this.t0 = 0; this.retry = 0; this.ping = null; this.rt = null; this.last = 0; }
  /* trades=true → у тому самому зʼєднанні ще й publicTrade.<SYM> (кожна угода
     зі стороною тейкера) — для розкладу обсягу живої свічки. */
  LiveKline.prototype.set = function (sym, tf, trades) {
    var iv = liveIv(tf), s = String(sym || "").toUpperCase();
    var key = (iv && /^[A-Z0-9]+USDT$/.test(s)) ? "kline." + iv + "." + s : "";
    var tkey = (key && trades) ? "publicTrade." + s : "";
    if (key === this.key && tkey === this.tkey) return;
    this.key = key; this.tkey = tkey; this.retry = 0; this._close();
    if (key) this._open();
  };
  LiveKline.prototype._close = function () {
    clearInterval(this.ping); this.ping = null; clearTimeout(this.rt); this.rt = null;
    if (this.ws) { var w = this.ws; this.ws = null; w.onclose = w.onmessage = w.onerror = null; try { w.close(); } catch (e) {} }
  };
  LiveKline.prototype._open = function () {
    if (typeof WebSocket === "undefined" || !this.key) return;
    var self = this, key = this.key, ws;
    try { ws = new WebSocket(LIVE_WS_URL); } catch (e) { return this._later(); }
    this.ws = ws;
    ws.onopen = function () {
      if (self.ws !== ws) return;
      self.retry = 0; self.t0 = 0;
      ws.send(JSON.stringify({ op: "subscribe", args: self.tkey ? [key, self.tkey] : [key] }));
      self.ping = setInterval(function () { try { ws.send('{"op":"ping"}'); } catch (e) {} }, 20000);
    };
    ws.onmessage = function (ev) {
      if (self.ws !== ws) return;
      var m; try { m = JSON.parse(ev.data); } catch (e) { return; }
      if (!m || !m.topic || !m.data) return;
      /* t0 — час БІРЖІ першого повідомлення після (пере)підключення: від нього
         потік без розривів (годинник ПК тут не бере участі). */
      if (!self.t0 && Number(m.ts) > 0) self.t0 = Number(m.ts);
      if (self.tkey && m.topic === self.tkey) { if (self.onTrade) { try { self.onTrade(self.tkey, m.data, self.t0); } catch (e) { console.error("[live]", e); } } return; }
      if (m.topic !== key) return;
      self.last = Date.now();
      for (var i = 0; i < m.data.length; i++) { var b = liveBarOf(m.data[i]); if (b) { var q = Number(m.data[i].volume); if (q >= 0) b.volume = q; try { self.onBar(key, b); } catch (e) { console.error("[live]", e); } } }
    };
    ws.onerror = function () {};
    ws.onclose = function () { if (self.ws === ws) { self.ws = null; clearInterval(self.ping); self.ping = null; self._later(); } };
  };
  LiveKline.prototype._later = function () {
    var self = this; if (!this.key) return;
    var d = Math.min(30000, 1000 * Math.pow(2, this.retry++));
    clearTimeout(this.rt); this.rt = setTimeout(function () { self._open(); }, d);
  };
  LiveKline.prototype.ok = function () { return !!this.ws && Date.now() - this.last < 15000; };

  function liveKeyOf(sym, tf) { var iv = liveIv(tf); return iv ? "kline." + iv + "." + String(sym || "").toUpperCase() : ""; }
  /* Свіжий бар потоку поверх даних сервера: той самий бар → ціни з потоку;
     новіший → дописується (ahead: true — сервер його ще не бачив). */
  function liveMerge(c) {
    var b = IW.liveBar, o = c && c.ohlc;
    if (!b || !o || !o.length || !IW.live || !IW.live.ok() || b.key !== liveKeyOf(c.symbol, c.tf)) return {};
    var last = o[o.length - 1];
    if (b.time === last.time) { last.open = b.open; last.high = b.high; last.low = b.low; last.close = b.close; if (b.volume != null) last.volume = b.volume; return { same: true }; }
    if (b.time > last.time) { o.push({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close, volume: b.volume || 0 }); return { ahead: true, bar: b }; }
    return {};
  }
  function liveSet(c) {
    if (!IW.live) IW.live = new LiveKline(onLiveBar, onLiveTrades);
    IW.live.set(c && !isStock(c.symbol) ? c.symbol : null, c && c.tf, VOL.on);   // 💱 Forex у потоці Bybit немає
  }
  var liveUiAt = 0;
  function onLiveBar(key, b) {
    var c = IW.coin;
    if (!IW.series || !c || !c.ohlc || !c.ohlc.length || key !== liveKeyOf(c.symbol, c.tf)) return;
    var o = c.ohlc, last = o[o.length - 1];
    if (b.time < last.time) return;
    b.key = key; IW.liveBar = b;
    var bar = { time: b.time, open: b.open, high: b.high, low: b.low, close: b.close };
    if (b.time === last.time) { last.open = b.open; last.high = b.high; last.low = b.low; last.close = b.close; if (b.volume != null) last.volume = b.volume; }
    else o.push({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close, volume: b.volume || 0 });
    try { IW.series.update(trmTintBar(bar)); } catch (e) { return; }
    volLive();
    var now = Date.now();
    if (now - liveUiAt >= 1000) { liveUiAt = now; try { renderHead(true); renderQuotes(); } catch (e) {} }
  }

  /* 📊 16.11 ОБСЯГ: ПОКУПЦІ / ПРОДАВЦІ В КОЖНІЙ СВІЧЦІ.
     Стовпчик = обсяг свічки (монети, як у TradingView); знизу — частка
     агресивних ПОКУПЦІВ (зелена), зверху — ПРОДАВЦІВ (червона); бік, якого
     було більше, — насичений. Джерела розкладу, за точністю:
       ⚡ tape — справжні угоди Bybit (publicTrade, сторона тейкера), коли потік
                 покрив свічку з її відкриття: точно;
       ⚡≈ mix — свічка, посеред якої відкрили сторінку: оцінка сервера до
                 моменту asof + справжні угоди після;
       ≈ sub  — історія: підсвічки Bybit (зелена → покупці, червона → продавці),
                 рахує сервер бота, спільний кеш на всіх.
     Малює РІДНА серія графіка (custom series): прокрутка, масштаб, зміна
     розміру й автошкала — тим самим проходом, що й свічки. */
  var VOL_UP = "0,187,127", VOL_DN = "251,44,54", VOL_NA = "128,138,157", VOL_TOP = 0.82;
  /* 24.11: «Обсяг» / «Аномалії обсягу» на відкритті сторінки ЗАВЖДИ вимкнені (вибір не памʼятаємо — діє, поки вікно відкрите). */
  function volInd(k) { return false; }
  function volOn() { return volInd("volume"); }
  var VOL = { on: volOn(), anom: volInd("volanom"), chart: null, series: null, plain: false, key: "", srv: {}, sub: 0, fill: false, wait: false, base: null, tape: null, rows: [], idx: {}, hover: null, html: "", sel: null, tm: null };

  /* ⚠ 16.11 АНОМАЛІЇ ОБСЯГУ — те, на що варто звернути увагу перед входом.
     Лише з даних самого індикатора (обсяг свічки + розклад покупці/продавці),
     без нових запитів. База — МЕДІАНА обсягу попередніх VOL_AN.base свічок
     (медіана, а не середнє: один сплеск не роздуває базу для сусідів).
     Пріоритет (одна позначка на свічку):
       🧽 absorb — поглинання: агресія одного боку ≥ 65% при обсязі ≥ ×1.5, а
                   свічка закрилась ПРОТИ неї (тиск поглинули лімітні ордери —
                   часта ознака розвороту);
       🔥 climax — кульмінація: обсяг ≥ ×3 медіани (вершина / дно руху,
                   ліквідації, новина);
       ⚡ side   — одностороння агресія: ≥ 75% в один бік при обсязі ≥ ×1.5;
       📈 spike  — сплеск обсягу ≥ ×2 без явної переваги боку.
     Свічки без розкладу (≈ ще рахується) мають лише 🔥 / 📈. */
  var VOL_AN = { base: 20, minBase: 10, rv: 1.5, spike: 2, climax: 3, side: 0.75, absorb: 0.65 };
  var VOL_AN_COL = { absorb: "#c084fc", climax: "#f59e0b", spike: "#94a3b8", side_up: "#00bb7f", side_dn: "#fb2c36" };
  function volMedian(a) { var b = a.slice().sort(function (x, y) { return x - y; }), n = b.length; return n ? (n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2) : 0; }
  function volAnomalyAt(rows, i) {
    var r = rows[i], v = r ? Number(r.value) : 0;
    if (!(v > 0)) return null;
    var prev = [];
    for (var j = i - 1; j >= 0 && prev.length < VOL_AN.base; j--) { var pv = Number(rows[j].value); if (pv > 0) prev.push(pv); }
    if (prev.length < VOL_AN.minBase) return null;
    var med = volMedian(prev); if (!(med > 0)) return null;
    var rv = v / med, sh = r.buy, up = r.up;
    if (sh != null && rv >= VOL_AN.rv && up != null) {
      if (sh >= VOL_AN.absorb && !up) return { k: "absorb", rv: rv, sh: sh, by: "sell" };
      if (sh <= 1 - VOL_AN.absorb && up) return { k: "absorb", rv: rv, sh: sh, by: "buy" };
    }
    if (rv >= VOL_AN.climax) return { k: "climax", rv: rv, sh: sh };
    if (sh != null && rv >= VOL_AN.rv && (sh >= VOL_AN.side || sh <= 1 - VOL_AN.side)) return { k: "side", rv: rv, sh: sh, dir: sh >= 0.5 ? "up" : "dn" };
    if (rv >= VOL_AN.spike) return { k: "spike", rv: rv, sh: sh };
    return null;
  }
  function volMarkAnomalies(rows, from) {
    for (var i = Math.max(0, from || 0); i < rows.length; i++) rows[i].an = volAnomalyAt(rows, i);
  }
  /* Σ 16.11 СУМА ВІД СВІЧКИ ДО ПОТОЧНОЇ (подвійний клік по стовпчику обсягу).
     ЧИСТА: рядки обсягу + свічки графіка → підсумок діапазону [t0 … остання].
     Покупці/продавці — лише зі свічок, де розклад уже є (`split` / `n`). */
  function volRangeSum(rows, t0, ohlc) {
    var i0 = -1;
    for (var i = 0; i < (rows || []).length; i++) if (rows[i].time === t0) { i0 = i; break; }
    if (i0 < 0) return null;
    var vol = 0, buy = 0, sell = 0, split = 0, an = 0, n = 0;
    for (var j = i0; j < rows.length; j++) {
      var r = rows[j], v = Number(r.value) || 0;
      n++; vol += v;
      if (r.buy != null && v > 0) { buy += v * r.buy; sell += v * (1 - r.buy); split++; }
      if (r.an) an++;
    }
    var o0 = null, cN = null;
    (ohlc || []).forEach(function (b) { if (b.time === t0) o0 = Number(b.open); });
    if (ohlc && ohlc.length) cN = Number(ohlc[ohlc.length - 1].close);
    var chg = (o0 > 0 && cN > 0) ? (cN / o0 - 1) * 100 : null;
    return { t0: t0, n: n, vol: vol, buy: buy, sell: sell, split: split, delta: buy - sell,
             share: (buy + sell) > 0 ? buy / (buy + sell) : null, anoms: an, chg: chg };
  }
  function volRangeHTML(m) {
    var h = '<span class="vl-k vl-sum">Σ від ' + esc(locFull(m.t0)) + "</span>" +
      ' <span class="vl-n">' + m.n + " св.</span>" +
      ' <b class="vl-v">' + esc(fmtVol(m.vol, 3) || "0") + "</b>";
    if (m.share != null) {
      var bp = Math.round(m.share * 100);
      h += ' <span class="vl-up' + (bp >= 50 ? " vl-win" : "") + '">▲ покупці ' + bp + "% · " + esc(fmtVol(m.buy, 3) || "0") + "</span>" +
        ' <span class="vl-dn' + (bp < 50 ? " vl-win" : "") + '">▼ продавці ' + (100 - bp) + "% · " + esc(fmtVol(m.sell, 3) || "0") + "</span>" +
        ' <span class="' + (m.delta >= 0 ? "vl-up" : "vl-dn") + '">Δ ' + (m.delta >= 0 ? "+" : "−") + esc(fmtVol(Math.abs(m.delta), 3) || "0") + "</span>";
      if (m.split < m.n) h += ' <span class="vl-n" title="Дельта ще розраховується: розклад buy / sell є для ' + m.split + ' свічок">розклад ' + m.split + "/" + m.n + "</span>";
    }
    if (m.chg != null) h += ' <span class="' + (m.chg >= 0 ? "vl-up" : "vl-dn") + '" title="Зміна ціни від open першої свічки діапазону">ціна ' + (m.chg >= 0 ? "+" : "") + m.chg.toFixed(2) + "%</span>";
    if (VOL.anom && m.anoms) h += ' <span class="vl-n">⚠ ' + m.anoms + "</span>";
    return h + ' <span class="vl-x" title="Скинути діапазон (Esc або повторний подвійний клік)">✕</span>';
  }
  function volSetRange(t) {
    VOL.sel = (t == null || VOL.sel === t) ? null : t;
    /* Нові обʼєкти рядків → бібліотека гарантовано перемальовує панель
       (setData з тими самими обʼєктами вона вважає «без змін»). */
    if (VOL.series && IW.coin) volRebuild(IW.coin);
    volLegend();
  }
  /* Подвійний клік — лише в зоні стовпчиків обсягу (нижні 18% панелі), щоб
     не плутати з подвійним кліком по шкалі цін (автомасштаб). */
  function volDbl(p) {
    if (!VOL.on || !VOL.series || !p || p.time == null || !p.point) return;
    var box = $("#iw-box"); if (!box) return;
    var axis = 0; try { axis = IW.chart.timeScale().height(); } catch (e) {}
    if (p.point.y < (box.clientHeight - axis) * VOL_TOP - 12) return;
    volSetRange(p.time);
  }
  function volAnColor(a) { return a.k === "side" ? VOL_AN_COL[a.dir === "up" ? "side_up" : "side_dn"] : VOL_AN_COL[a.k]; }
  function volAnText(a) {
    if (!a) return ["", ""];
    var x = "×" + a.rv.toFixed(1), bp = a.sh != null ? Math.round(a.sh * 100) : null;
    if (a.k === "absorb") return a.by === "sell"
      ? ["🧽 абсорбція покупок", "Агресивні ринкові покупки " + bp + "%, обсяг " + x + ", але свічка закрилась ЧЕРВОНОЮ: лімітні продавці абсорбували попит — ризик розвороту вниз. LONG без підтвердження не брати."]
      : ["🧽 абсорбція продажів", "Агресивні ринкові продажі " + (100 - bp) + "%, обсяг " + x + ", але свічка закрилась ЗЕЛЕНОЮ: лімітні покупці абсорбували пропозицію — ймовірний розворот угору. SHORT без підтвердження не брати."];
    if (a.k === "climax") return ["🔥 climax-обсяг " + x, "Обсяг " + x + " до медіани " + VOL_AN.base + " свічок: кульмінація руху (buying / selling climax) — каскад ліквідацій або новина. Вхід навздогін — ризик купити вершину / продати дно; чекати реакції наступних свічок." + (bp != null ? " Ринкові покупки " + bp + "%." : "")];
    if (a.k === "side") return a.dir === "up"
      ? ["⚡ агресія покупців " + bp + "%", "Ринкові покупки " + bp + "% при обсязі " + x + ": сильний дисбаланс дельти вгору — підтримує LONG, проти SHORT."]
      : ["⚡ агресія продавців " + (100 - bp) + "%", "Ринкові продажі " + (100 - bp) + "% при обсязі " + x + ": сильний дисбаланс дельти вниз — підтримує SHORT, проти LONG."];
    return ["📈 сплеск обсягу " + x, "Обсяг " + x + " до медіани " + VOL_AN.base + " свічок без вираженої дельти — пожвавлення інтересу, стежити за реакцією ціни."];
  }
  function volTfSec(tf) { var t = String(tf || "").toLowerCase(), n = parseInt(t, 10) || 1, u = t.slice(-1); return n * (u === "d" ? 86400 : u === "h" ? 3600 : 60); }
  /* Стрічка угод: t0 — час біржі, з якого потік БЕЗ розривів; bars[t] = {b, s,
     full, p}. full — потік покрив свічку з відкриття. Для неповної свічки
     угоди памʼятаються шматками по 5 с (p), щоб додати до оцінки сервера лише
     те, що було ПІСЛЯ її asof. */
  function volTapeNew(key, t0) { return { key: key, t0: Number(t0) || 0, bars: {}, last: 0 }; }
  function volTapeAdd(tape, T, side, v, bs) {
    T = Number(T); v = Number(v);
    if (!tape || !(T > 0) || !(v > 0) || !(bs > 0)) return;
    var t = Math.floor(T / 1000 / bs) * bs, r = tape.bars[t];
    if (!r) r = tape.bars[t] = { b: 0, s: 0, full: tape.t0 > 0 && tape.t0 <= t * 1000, p: [] };
    var buy = String(side) === "Buy";
    if (buy) r.b += v; else r.s += v;
    if (!r.full) {
      var k = Math.floor(T / 5000) * 5, q = r.p.length ? r.p[r.p.length - 1] : null;
      if (!q || q[0] !== k) { q = [k, 0, 0]; r.p.push(q); }
      if (buy) q[1] += v; else q[2] += v;
    }
  }
  /* Розрив потоку: точні ЗАКРИТІ свічки зберігаються, поточна — починає знову. */
  function volTapeCarry(old, fresh, liveT) {
    if (!old || !fresh) return fresh;
    Object.keys(old.bars).forEach(function (t) { var r = old.bars[t]; if (r.full && Number(t) < liveT) fresh.bars[t] = { b: r.b, s: r.s, full: true, p: [] }; });
    return fresh;
  }
  /* Розклад однієї свічки → {buy, sell, src} | null (даних ще немає). */
  function volSplit(t, srv, base, tape) {
    var r = tape && tape.bars[t];
    if (r && r.full && r.b + r.s > 0) return { buy: r.b, sell: r.s, src: "tape" };
    if (base && base.t === t) {
      var b = Number(base.b) || 0, s = Number(base.s) || 0, mix = false;
      if (r) for (var i = 0; i < r.p.length; i++) if (r.p[i][0] * 1000 >= base.asof) { b += r.p[i][1]; s += r.p[i][2]; mix = true; }
      if (b + s > 0) return { buy: b, sell: s, src: mix ? "mix" : "sub" };
    }
    var v = srv && srv[t];
    if (v && v[0] + v[1] > 0) return { buy: v[0], sell: v[1], src: "sub" };
    if (r && r.b + r.s > 0) return { buy: r.b, sell: r.s, src: "part" };
    return null;
  }
  /* Рядок серії: value — обсяг свічки; buy — ЧАСТКА покупців 0..1 (null — невідомо). */
  function volRow(bar, srv, base, tape) {
    var sp = volSplit(bar.time, srv, base, tape), sum = sp ? sp.buy + sp.sell : 0, tot = Number(bar.volume) || 0;
    if (!(tot > 0)) tot = sum;
    var share = sp ? sp.buy / sum : null;
    return { time: bar.time, ts: bar.time, value: tot, buy: share, up: (bar.close != null && bar.open != null) ? Number(bar.close) >= Number(bar.open) : null, src: sp ? sp.src : "", color: "rgba(" + (share == null ? VOL_NA : share >= 0.5 ? VOL_UP : VOL_DN) + ",.55)" };
  }
  /* Ширина стовпчика = ширина тіла свічки бібліотеки (той самий розрахунок),
     тож стовпчики стоять рівно під свічками на будь-якому масштабі. */
  function volBarW(spacing, pr) {
    if (spacing >= 2.5 && spacing <= 4) return Math.max(1, Math.floor(3 * pr));
    var k = 1 - 0.2 * Math.atan(Math.max(4, spacing) - 4) / (Math.PI * 0.5);
    var w = Math.max(Math.floor(pr), Math.min(Math.floor(spacing * k * pr), Math.floor(spacing * pr)));
    if (w >= 2 && (Math.floor(pr) % 2) !== (w % 2)) w--;
    return Math.max(1, w);
  }
  /* Геометрія одного стовпчика у пікселях полотна: покупці знизу, продавці зверху. */
  function volBarGeom(y0, yTop, share) {
    var h = Math.max(1, y0 - yTop);
    if (share == null) return { h: h, buy: 0, sell: h, gap: 0 };
    var hb = Math.round(h * Math.max(0, Math.min(1, share)));
    if (share > 0 && hb < 1 && h >= 2) hb = 1;
    if (share < 1 && hb > h - 1 && h >= 2) hb = h - 1;
    var gap = (h >= 8 && hb > 1 && h - hb > 1) ? 1 : 0;
    return { h: h, buy: hb, sell: h - hb - gap, gap: gap };
  }
  /* Анімація лише тоді, коли у видимій області справді є аномалії.
     Новий обʼєкт останнього рядка гарантовано інвалідовує полотно серії,
     не змінюючи жодного значення обсягу чи розкладу покупців / продавців. */
  function volAnFrame(now) {
    VOL.raf = 0;
    if (!VOL.on || !VOL.anom || !VOL.anVisible || !VOL.series || VOL.plain || document.hidden) return;
    if (!VOL.anFrame || now - VOL.anFrame >= 40) {
      VOL.anFrame = now;
      var last = VOL.rows[VOL.rows.length - 1];
      if (!last) return;
      try { VOL.series.update(Object.assign({}, last)); } catch (e) { return; }
    }
    if (!VOL.raf) VOL.raf = requestAnimationFrame(volAnFrame);
  }
  function volAnimate() {
    if (VOL.raf || !VOL.on || !VOL.anom || !VOL.anVisible || !VOL.series || VOL.plain || document.hidden || !window.requestAnimationFrame) return;
    VOL.raf = requestAnimationFrame(volAnFrame);
  }
  document.addEventListener("visibilitychange", function () { if (!document.hidden) volAnimate(); });
  function volAnMarker(ctx, cx, top, col, a, idx, hr, vr, now) {
    var cy = top - Math.round(11 * vr), phase = ((now / 1500) + idx * 0.173) % 1;
    var rot = now / 620 + idx * 0.71, pulse = 1 + Math.sin(now / 170 + idx) * 0.12;
    ctx.save();
    /* Хвиля реакції: мʼяко розходиться й зникає, не обводячи стовпчик. */
    ctx.globalAlpha = (1 - phase) * 0.52;
    ctx.strokeStyle = col; ctx.lineWidth = Math.max(1, 0.85 * hr);
    ctx.beginPath(); ctx.arc(cx, cy, (3.2 + phase * 8.5) * hr, 0, Math.PI * 2); ctx.stroke();
    /* Обертова дуга — спокійний «радар» навколо ядра. */
    ctx.globalAlpha = 0.82; ctx.lineWidth = Math.max(1, 1.05 * hr); ctx.lineCap = "round";
    ctx.beginPath(); ctx.arc(cx, cy, 5.2 * hr, rot, rot + Math.PI * 0.82); ctx.stroke();
    if (a.k === "absorb" || a.k === "climax") {
      ctx.globalAlpha = 0.42;
      ctx.beginPath(); ctx.arc(cx, cy, 7.1 * hr, -rot * 0.72, -rot * 0.72 + Math.PI * 0.55); ctx.stroke();
    }
    /* Три іскри підіймаються з різним зсувом фази. */
    for (var j = 0; j < 3; j++) {
      var p = ((now / 1150) + idx * 0.11 + j / 3) % 1;
      var sx = cx + Math.sin(rot * 0.35 + j * 2.1) * (2.2 + j * 0.6) * hr;
      var sy = cy - (3 + p * 10) * vr;
      ctx.globalAlpha = Math.sin(p * Math.PI) * 0.78; ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(sx, sy, Math.max(0.65, (1.05 - p * 0.45) * hr), 0, Math.PI * 2); ctx.fill();
    }
    /* Діамантове ядро з легким світінням у кольорі типу аномалії. */
    ctx.translate(cx, cy); ctx.rotate(Math.PI / 4);
    ctx.globalAlpha = 1; ctx.fillStyle = col; ctx.shadowColor = col; ctx.shadowBlur = 6 * hr;
    var sz = (a.k === "climax" ? 2.7 : 2.35) * hr * pulse;
    ctx.fillRect(-sz, -sz, sz * 2, sz * 2);
    ctx.restore();
  }
  function VolRenderer() { this.d = null; }
  VolRenderer.prototype.update = function (d) { this.d = d; };
  VolRenderer.prototype.draw = function (target, toY) {
    var d = this.d;
    if (!d || !d.bars || !d.bars.length || !d.visibleRange) return;
    target.useBitmapCoordinateSpace(function (sc) {
      var ctx = sc.context, hr = sc.horizontalPixelRatio, vr = sc.verticalPixelRatio, y0c = toY(0);
      if (y0c == null) return;
      var y0 = Math.round(y0c * vr), w = volBarW(d.barSpacing, hr), half = Math.floor(w / 2);
      var from = Math.max(0, d.visibleRange.from), to = Math.min(d.bars.length, d.visibleRange.to);
      if (VOL.sel != null) {
        /* Σ діапазон від обраної свічки до поточної — смуга над стовпчиками. */
        var si = -1, top0 = y0;
        for (var q = 0; q < d.bars.length; q++) if (d.bars[q].originalData.ts === VOL.sel) { si = q; break; }   // `time` бібліотека з рядка прибирає
        for (var q2 = from; q2 < to; q2++) { var qy = toY(Number(d.bars[q2].originalData.value) || 0); if (qy != null) top0 = Math.min(top0, Math.round(qy * vr)); }
        if (si >= 0 && si < to) {
          var xs = si >= from ? Math.round(d.bars[si].x * hr) - half - Math.round(2 * hr) : 0;
          var yt = Math.max(0, top0 - Math.round(14 * vr));
          ctx.fillStyle = "rgba(56,189,248,.16)"; ctx.fillRect(xs, yt, sc.bitmapSize.width - xs, y0 - yt);
          if (si >= from) {
            ctx.fillStyle = "rgba(56,189,248,.95)"; ctx.fillRect(xs, yt, Math.max(2, Math.round(1.5 * hr)), y0 - yt);
            ctx.font = "700 " + Math.round(10 * vr) + "px JetBrains Mono, monospace"; ctx.textBaseline = "top";
            ctx.fillText("Σ", xs + Math.round(4 * hr), yt + Math.round(2 * vr));
          }
        }
      }
      for (var i = from; i < to; i++) {
        var b = d.bars[i], r = b.originalData, v = Number(r.value);
        if (!(v > 0)) continue;
        var yc = toY(v); if (yc == null) continue;
        var g = volBarGeom(y0, Math.min(Math.round(yc * vr), y0 - 1), r.buy), x = Math.round(b.x * hr) - half;
        if (r.buy == null) { ctx.fillStyle = "rgba(" + VOL_NA + ",.38)"; ctx.fillRect(x, y0 - g.h, w, g.h); continue; }
        var up = r.buy >= 0.5;
        if (g.sell > 0) { ctx.fillStyle = "rgba(" + VOL_DN + "," + (up ? ".30" : ".80") + ")"; ctx.fillRect(x, y0 - g.h, w, g.sell); }
        if (g.buy > 0) { ctx.fillStyle = "rgba(" + VOL_UP + "," + (up ? ".80" : ".30") + ")"; ctx.fillRect(x, y0 - g.buy, w, g.buy); }
      }
      VOL.anVisible = false;
      if (!VOL.anom) return;
      var now = window.performance && performance.now ? performance.now() : Date.now();
      for (var k = from; k < to; k++) {
        var bb = d.bars[k], rr = bb.originalData, a = rr.an;
        if (!a || !(Number(rr.value) > 0)) continue;
        var yk = toY(Number(rr.value)); if (yk == null) continue;
        var top = Math.min(Math.round(yk * vr), y0 - 1), cx = Math.round(bb.x * hr);
        VOL.anVisible = true;
        volAnMarker(ctx, cx, top, volAnColor(a), a, k, hr, vr, now);
      }
      volAnimate();
    });
  };
  function VolPane() { this.r = new VolRenderer(); }
  VolPane.prototype.priceValueBuilder = function (row) { return [0, Number(row.value) || 0]; };
  VolPane.prototype.isWhitespace = function (row) { return row.value == null; };
  VolPane.prototype.renderer = function () { return this.r; };
  VolPane.prototype.update = function (data) { this.r.update(data); };
  VolPane.prototype.defaultOptions = function () { return Object.assign({}, window.LightweightCharts.customSeriesDefaultOptions || {}); };

  function volAnHit(p) {
    if (!VOL.on || !VOL.anom || VOL.plain || !p || p.time == null || !p.point || !VOL.series || !IW.chart) return null;
    var r = VOL.idx[p.time];
    if (!r || !r.an) return null;
    var x = IW.chart.timeScale().timeToCoordinate(p.time), y = VOL.series.priceToCoordinate(Number(r.value));
    if (x == null || y == null) return null;
    var cy = y - 11;
    if (Math.abs(p.point.x - x) > 13 || Math.abs(p.point.y - cy) > 17) return null;
    return { r: r, x: x, y: cy };
  }
  function volAnTipHTML(r) {
    var a = r.an, txt = volAnText(a), bp = r.buy == null ? null : Math.round(r.buy * 100);
    var h = '<div class="va-head"><i style="background:' + volAnColor(a) + '"></i><b>' + esc(txt[0]) + "</b></div>" +
      '<div class="va-time">' + esc(locFull(r.time)) + ' · обсяг ' + esc(fmtVol(r.value, 3)) + ' · ×' + a.rv.toFixed(2) + "</div>";
    if (bp != null) h += '<div class="va-split"><span class="va-up">▲ Покупці ' + bp + '%</span><span class="va-dn">▼ Продавці ' + (100 - bp) + '%</span></div>';
    var o = (IW.coin && IW.coin.ohlc) || [], bar = null;
    for (var i = 0; i < o.length; i++) if (o[i].time === r.time) { bar = o[i]; break; }
    if (bar) h += '<div class="va-ohlc"><span>O ' + esc(fmtPrice(bar.open)) + '</span><span>H ' + esc(fmtPrice(bar.high)) + '</span><span>L ' + esc(fmtPrice(bar.low)) + '</span><span>C ' + esc(fmtPrice(bar.close)) + "</span></div>";
    return h + '<div class="va-note">' + esc(txt[1]) + "</div>";
  }
  function volAnHover(p) {
    var box = $("#iw-box"), tip = $("#vol-an-tip");
    if (!box) return;
    if (!tip) {
      tip = document.createElement("div"); tip.id = "vol-an-tip"; tip.className = "vol-an-tip";
      tip.setAttribute("role", "tooltip"); tip.style.display = "none"; box.appendChild(tip);
    }
    var hit = volAnHit(p);
    if (!hit) { tip.style.display = "none"; return; }
    tip.innerHTML = volAnTipHTML(hit.r); tip.style.borderColor = volAnColor(hit.r.an);
    tip.style.display = "block"; tip.style.visibility = "hidden";
    var bw = box.clientWidth, bh = box.clientHeight, tw = tip.offsetWidth, th = tip.offsetHeight;
    var left = hit.x + 16;
    if (left + tw > bw - 8) left = hit.x - tw - 16;
    left = Math.max(8, Math.min(left, bw - tw - 8));
    var top = hit.y - th - 15;
    if (top < 8) top = hit.y + 19;
    top = Math.max(8, Math.min(top, bh - th - 8));
    tip.style.left = Math.round(left) + "px"; tip.style.top = Math.round(top) + "px"; tip.style.visibility = "visible";
  }
  function volEnsure() {
    if (!IW.chart) return;
    if (VOL.chart !== IW.chart) {
      VOL.chart = IW.chart; VOL.series = null; VOL.hover = null;
      IW.chart.subscribeCrosshairMove(function (p) { VOL.hover = (p && p.time != null && p.point) ? p.time : null; volAnHover(p); volLegend(); });
      if (IW.chart.subscribeDblClick) IW.chart.subscribeDblClick(volDbl);
    }
    if (VOL.on && !VOL.series) {
      var opt = { priceScaleId: "volume", priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false };
      VOL.plain = !IW.chart.addCustomSeries;
      VOL.series = VOL.plain ? IW.chart.addHistogramSeries(opt) : IW.chart.addCustomSeries(new VolPane(), opt);
      IW.chart.priceScale("volume").applyOptions({ scaleMargins: { top: VOL_TOP, bottom: 0 }, visible: false });
    } else if (!VOL.on && VOL.series) {
      try { IW.chart.removeSeries(VOL.series); } catch (e) {}
      VOL.series = null; VOL.rows = []; VOL.idx = {};
    }
    if (!VOL.on) volLegend();
  }
  function volRebuild(c) {
    var o = (c && c.ohlc) || [], rows = [], idx = {};
    for (var i = 0; i < o.length; i++) { var r = volRow(o[i], VOL.srv, VOL.base, VOL.tape); rows.push(r); idx[r.time] = r; }
    volMarkAnomalies(rows, 0);
    VOL.rows = rows; VOL.idx = idx;
    VOL.anVisible = rows.some(function (r) { return !!r.an; });
    try { VOL.series.setData(rows); } catch (e) { console.error("[vol]", e); }
    volAnimate();
  }
  /* Нові дані сервера: розклад історії + оцінка живої свічки. */
  function volApply(c) {
    volEnsure();
    if (!VOL.on || !VOL.series || !c) return;
    var key = c.symbol + "|" + c.tf;
    if (VOL.key !== key) { VOL.key = key; VOL.srv = {}; VOL.base = null; VOL.sub = 0; VOL.sel = null; if (VOL.tape && VOL.tape.key !== volTapeKey(c)) VOL.tape = null; }
    var vs = c.vsplit;
    VOL.wait = !!c.vol_wait; VOL.fill = !!(vs && vs.fill);
    if (vs) {
      var m = {}, a = vs.m || [];
      for (var i = 0; i < a.length; i++) m[a[i][0]] = [Number(a[i][1]) || 0, Number(a[i][2]) || 0];
      VOL.srv = m; VOL.sub = Number(vs.sub) || 0;
      var lv = vs.live, tp = VOL.tape, alive = !!tp && Date.now() - tp.last < 20000;
      /* Оцінка живої свічки береться ОДИН раз (далі її уточнюють угоди); якщо
         потоку немає — завжди найсвіжіша. Свічку, покриту потоком повністю,
         оцінка не чіпає. */
      if (lv && lv.t > 0 && !(tp && tp.bars[lv.t] && tp.bars[lv.t].full) && (!VOL.base || VOL.base.t !== lv.t || !alive))
        VOL.base = { t: lv.t, b: Number(lv.b) || 0, s: Number(lv.s) || 0, asof: Number(lv.asof) || 0 };
    }
    volRebuild(c); volLegend();
  }
  function volTapeKey(c) { return "publicTrade." + String((c && c.symbol) || "").toUpperCase() + "|" + volTfSec(c && c.tf); }
  function onLiveTrades(tkey, data, t0) {
    var c = IW.coin;
    if (!VOL.on || !c || !data || tkey !== "publicTrade." + String(c.symbol || "").toUpperCase()) return;
    var bs = volTfSec(c.tf), id = volTapeKey(c);
    if (!VOL.tape || VOL.tape.key !== id || VOL.tape.t0 !== t0) {
      var old = (VOL.tape && VOL.tape.key === id) ? VOL.tape : null, o = c.ohlc || [];
      VOL.tape = volTapeCarry(old, volTapeNew(id, t0), o.length ? o[o.length - 1].time : 0);
      if (old) { VOL.base = null; IW.sig = ""; setTimeout(function () { try { loadCoin(false, true); } catch (e) {} }, 1500); }
    }
    for (var i = 0; i < data.length; i++) volTapeAdd(VOL.tape, data[i].T, data[i].S, data[i].v, bs);
    VOL.tape.last = Date.now();
    volLive();
  }
  /* Жива свічка: не частіше ніж раз на 400 мс (угод — сотні на секунду). */
  function volLive() {
    if (!VOL.on || !VOL.series || VOL.tm) return;
    VOL.tm = setTimeout(function () { VOL.tm = null; try { volLiveNow(); } catch (e) { console.error("[vol]", e); } }, 400);
  }
  function volLiveNow() {
    var c = IW.coin, o = c && c.ohlc;
    if (!VOL.on || !VOL.series || !o || !o.length || VOL.key !== c.symbol + "|" + c.tf) return;
    var last = o[o.length - 1], n = VOL.rows.length;
    /* нова свічка → попередня дістає остаточний розклад (повна перебудова, 400 рядків) */
    if (!n || VOL.rows[n - 1].time !== last.time) { volRebuild(c); volLegend(); return; }
    var r = volRow(last, VOL.srv, VOL.base, VOL.tape);
    VOL.rows[n - 1] = r; VOL.idx[r.time] = r;
    r.an = volAnomalyAt(VOL.rows, n - 1);
    try { VOL.series.update(r); } catch (e) { volRebuild(c); }
    if (VOL.hover == null || VOL.hover === r.time || VOL.sel != null) volLegend();
  }
  var VOL_SRC = {
    tape: ["⚡ угоди", "Точно: кожна угода Bybit за цю свічку, сторона — хто бив по ринку (тейкер)."],
    mix: ["⚡≈ угоди + оцінка", "Свічку відкрито до завантаження сторінки: початок — оцінка за підсвічками, далі — справжні угоди Bybit."],
    part: ["⚡ частково", "Лише угоди, що пройшли після відкриття сторінки (оцінка сервера ще не надійшла)."],
    sub: ["≈ підсвічки", "Оцінка за підсвічками Bybit всередині свічки: зелена підсвічка → покупці, червона → продавці."]
  };
  function volLegendHTML(r, sub, note) {
    var h = '<span class="vl-k">Обсяг</span>';
    if (!r || !(r.value > 0)) return note ? h + ' <span class="vl-n">' + esc(note) + "</span>" : h + ' <span class="vl-n">—</span>';
    h += ' <b class="vl-v">' + esc(fmtVol(r.value, 3) || "0") + "</b>";
    if (r.buy != null) {
      var bp = Math.round(r.buy * 100), bv = r.value * r.buy, sv = r.value - bv, d = bv - sv, src = VOL_SRC[r.src] || ["", ""];
      var lbl = r.src === "sub" && sub ? src[0] + " " + sub + " хв" : src[0];
      h += ' <span class="vl-up' + (bp >= 50 ? " vl-win" : "") + '">▲ покупці ' + bp + "% · " + esc(fmtVol(bv, 3) || "0") + "</span>" +
        ' <span class="vl-dn' + (bp < 50 ? " vl-win" : "") + '">▼ продавці ' + (100 - bp) + "% · " + esc(fmtVol(sv, 3) || "0") + "</span>" +
        ' <span class="' + (d >= 0 ? "vl-up" : "vl-dn") + '">Δ ' + (d >= 0 ? "+" : "−") + esc(fmtVol(Math.abs(d), 3) || "0") + "</span>" +
        (lbl ? ' <span class="vl-s" title="' + esc(src[1]) + '">' + esc(lbl) + "</span>" : "");
    }
    if (VOL.anom && r.an) {
      var t = volAnText(r.an);
      h += ' <span class="vl-an" style="color:' + volAnColor(r.an) + ";border-color:" + volAnColor(r.an) + '" title="' + esc(t[1]) + '">' + esc(t[0]) + "</span>";
    }
    return h + (note ? ' <span class="vl-n">' + esc(note) + "</span>" : "");
  }
  /* 📊 Дані обсягу — у НИЖНЬОМУ РЯДКУ графіка ЗАМІСТЬ легенди шарів (вимога
     16.11); індикатор вимкнено → легенда шарів повертається на місце.
     Показуємо свічку під курсором, інакше останню. */
  function volLegend() {
    var on = !!(VOL.on && VOL.series && IW.chart);
    var r = VOL.hover != null ? VOL.idx[VOL.hover] : null;
    if (!r && VOL.hover == null) r = VOL.rows.length ? VOL.rows[VOL.rows.length - 1] : null;
    var note = VOL.wait ? "⏳ рахується розклад покупці / продавці" : (r && r.buy == null && VOL.fill) ? "⏳ історія дозаповнюється" : "";
    var rng = (on && VOL.sel != null) ? volRangeSum(VOL.rows, VOL.sel, (IW.coin || {}).ohlc) : null;
    if (on && VOL.sel != null && !rng) VOL.sel = null;      // свічка випала з графіка
    VOL.html = !on ? "" : (rng ? volRangeHTML(rng) : volLegendHTML(r, VOL.sub, note));
    VOL.rngOn = !!rng;
    legendPaint();
  }
  function legendPaint() {
    var lg = $("#iw-legend"); if (!lg) return;
    if (!lg._volX) {
      lg._volX = true;
      lg.addEventListener("click", function (e) { if (e.target.closest && e.target.closest(".vl-x")) volSetRange(null); });
      document.addEventListener("keydown", function (e) {
        if ((e.key === "Escape" || e.key === "Esc") && VOL.sel != null) volSetRange(null);
      });
    }
    var vol = !!(typeof VOL !== "undefined" && VOL && VOL.on && VOL.html);
    var html = vol ? VOL.html : (IW.layerLg || "");
    lg.classList.toggle("vol", vol);
    lg.classList.toggle("rng", vol && !!VOL.rngOn);     // Σ-режим — підсвічена панель
    if (lg._h !== html) { lg.innerHTML = html; lg._h = html; }
  }
  /* Перемикач «Обсяг» у меню індикаторів (chart-tools). */
  function volToggle(on, anom) {
    var was = VOL.on; VOL.on = !!on;
    if (anom != null && VOL.anom !== !!anom) {
      VOL.anom = !!anom;
      if (VOL.series && IW.coin) volRebuild(IW.coin);
    }
    if (!VOL.on) { VOL.tape = null; VOL.base = null; }   // потік угод зупиняється → у стрічці була б діра
    volEnsure();
    if (IW.coin) { liveSet(IW.coin); if (VOL.on) volApply(IW.coin); }
    if (VOL.on && !was && curSym()) { IW.sig = ""; try { loadCoin(false, true); } catch (e) {} }
  }

  function drawCoin(c, fit) {
    if (!ensureChart()) { setNote("графічна бібліотека не завантажилась"); return; }
    var o = c.ohlc || [], key = c.symbol + "|" + c.tf;
    /* Точність ціни застосовуємо лише за наявності даних: інакше precisionOf(0)
       давав би 8 знаків, а після перестворення графіка (зміна теми) кеш IW.prec
       мусить бути скинутий — тоді формат перевстановлюється гарантовано. */
    if (o.length) {
      var prec = precisionOf(o[o.length - 1].close);
      if (IW.prec !== prec) { IW.series.applyOptions({ priceFormat: { type: "price", precision: prec, minMove: Math.pow(10, -prec) } }); IW.prec = prec; }
    }
    var ttl = String(c.symbol || "");
    if (IW.seriesTitle !== ttl) { IW.series.applyOptions({ title: ttl }); IW.seriesTitle = ttl; }
    var j = -1, lv0 = liveMerge(c);
    /* Для тієї самої монети й TF фоновий poll лише оновлює змінені бари.
       live-Bar, якого сервер ще не знає, уже додано до o функцією liveMerge —
       він не є приводом для повного setData і повторного update. */
    var incremental = !fit && IW.chartKey === key && IW.lastT != null && o.length;
    if (incremental) { for (var q = o.length - 1; q >= Math.max(0, o.length - 6); q--) { if (o[q].time === IW.lastT) { j = q; break; } } }
    var keptRange = incremental && j < 0 ? IW.chart.timeScale().getVisibleLogicalRange() : null;
    var ot = trmTint(o);   // 📌 30.12: свічки на час угоди — зелено-червоні
    try {
      if (j >= 0) { for (var u = j; u < ot.length; u++) IW.series.update(ot[u]); }
      else IW.series.setData(ot);
    } catch (e) { IW.series.setData(ot); }
    if (keptRange) IW.chart.timeScale().setVisibleLogicalRange(keptRange);
    IW.lastT = o.length ? o[o.length - 1].time : null;
    liveSet(c); volApply(c);
    var st = structOf(c); if (!IW.show_struct) st.lines = []; IW.structMarks = st.marks; IW.series.setMarkers(trmMarksMerge(st.marks, o));
    var lv = [];
    if (IW.show_poc && c.poc && c.poc.poc) lv.push({ price: Number(c.poc.poc), title: "POC", color: "#f5f5f5" });
    if (c.shl && IW.show_shl) ["high", "low"].forEach(function (k) { var v = c.shl[k]; if (v && v.price > 0) lv.push({ price: Number(v.price), title: (v.label || "") + " " + (c.shl.tf || ""), color: k === "high" ? "#f87171" : "#4ade80" }); });
    IW.prim.setHl(st.hl); IW.prim.set(boxesOf(c), st.lines, sbrOf(c).concat(anomOf(c)).concat(vsvOf(c)), lv); setPoc(c.poc); setShl(c.shl);
    if ((fit || IW.chartKey !== key) && o.length) { setAutoScale(true); centerView(o.length); IW.chartKey = key; }
    /* Єдиний вигляд завантаження на графіку: будь-який текстовий варіант
       (зокрема reason із бекенду на кшталт «завантаження барів 1H»)
       замінюється на лого-лоадер. */
    if (o.length) setNote("");
    else {
      var rsn = String(c.reason || "");
      if (rsn) setLoading();
      else setNote("немає даних");
    }
    setWait(c);
    
    if (window.VSV_PRO) { try { window.VSV_PRO.onData(IW, c); } catch (err) { console.error("[VSV_PRO]", err); } }
    /* Показуємо графік лише після даних, масштабу, малюнків і позицій.
       Проміжний кешований кадр лишається під непрозорим лоадером. */
    if (o.length || !String(c.reason || "")) chartLoading(false);
  }

  /* 02.12: СКЛЕЮВАННЯ СВІЧОК. Закриті свічки не змінюються, тож історію тягнемо
     один раз, а далі просимо в сервера лише свічки від останньої закритої
     (`since`) і доклеюємо їх. Історія зберігається в IndexedDB браузера —
     повернення на монету миттєве, докачується лише хвіст. */
  var HIST_MAX = 5000, HIST_KEYS = 40, HIST_AGE_MS = 7 * 86400000, HIST_PUT_MS = 60000, COIN_LIVE_MS = 30000;
  /* ЧИСТА: час останньої ЗАКРИТОЇ свічки (остання — жива). */
  function ohlcSince(o) { return o && o.length > 1 ? o[o.length - 2].time : 0; }
  /* ЧИСТА: історія + хвіст сервера (хвіст починається свічкою t0). Немає t0 в історії → null. */
  function ohlcMergeTail(base, tail, t0) {
    if (!base || !base.length || !tail || !tail.length || tail[0].time !== t0) return null;
    for (var i = base.length - 1; i >= 0; i--) {
      if (base[i].time === t0) { var m = base.slice(0, i).concat(tail); return m.length > HIST_MAX ? m.slice(m.length - HIST_MAX) : m; }
      if (base[i].time < t0) break;
    }
    return null;
  }
  var HIST = (function () {
    var dbp = null, putAt = {}, IDX = "vsv_hist_idx";
    function db() {
      if (dbp) return dbp;
      dbp = new Promise(function (res) {
        try {
          if (!window.indexedDB) return res(null);
          var r = indexedDB.open("vsv_hist", 1);
          r.onupgradeneeded = function () { try { r.result.createObjectStore("bars", { keyPath: "k" }); } catch (e) {} };
          r.onsuccess = function () { res(r.result); };
          r.onerror = function () { res(null); };
        } catch (e) { res(null); }
      });
      return dbp;
    }
    function idx() { try { return JSON.parse(localStorage.getItem(IDX) || "{}") || {}; } catch (e) { return {}; } }
    function get(k) {
      return db().then(function (d) {
        if (!d) return null;
        return new Promise(function (res) {
          try {
            var q = d.transaction("bars").objectStore("bars").get(k);
            q.onsuccess = function () { var v = q.result; res(v && v.bars && v.bars.length && Date.now() - v.t < HIST_AGE_MS ? v.bars : null); };
            q.onerror = function () { res(null); };
          } catch (e) { res(null); }
        });
      });
    }
    function put(k, o) {
      var now = Date.now();
      if (!o || o.length < 3 || (putAt[k] && now - putAt[k] < HIST_PUT_MS)) return;
      putAt[k] = now;
      var bars = o.slice(Math.max(0, o.length - 1 - HIST_MAX), o.length - 1);   // лише ЗАКРИТІ
      db().then(function (d) {
        if (!d) return;
        try {
          var st = d.transaction("bars", "readwrite").objectStore("bars"), ix = idx();
          st.put({ k: k, bars: bars, t: now }); ix[k] = now;
          var ks = Object.keys(ix).sort(function (a, b) { return ix[a] - ix[b]; });
          while (ks.length > HIST_KEYS) { var old = ks.shift(); delete ix[old]; try { st.delete(old); } catch (e) {} }
          try { localStorage.setItem(IDX, JSON.stringify(ix)); } catch (e) {}
        } catch (e) {}
      });
    }
    return { get: get, put: put };
  })();

  var coinBusy = false, coinSeq = 0, coinPromise = null;
  // 01.12: SBR, ⚠ Сигнали і «Обсяг» — разові: на старті й при ЗМІНІ МОНЕТИ вимкнені.
  var EPHEMERAL_LAYERS = ["show_sbr", "show_anom", "show_qm", "show_poc"];
  var _layerSym = "";
  function ephemeralReset(sym) {
    if (sym === _layerSym) return false;
    var had = _layerSym !== "";
    _layerSym = sym;
    if (!had) return false;
    var ch = false;
    EPHEMERAL_LAYERS.forEach(function (k) { if (IW[k]) { IW[k] = false; ch = true; } });
    try { if (window.VSV_TOOLS && window.VSV_TOOLS.volumeOff) window.VSV_TOOLS.volumeOff(); } catch (e) {}
    if (ch) renderTfBar();
    return ch;
  }
  var _coinFail = { sym: "", n: 0, t: null };
  function coinRetry(sym, req) {
    if (_coinFail.sym !== sym) _coinFail = { sym: sym, n: 0, t: null };
    _coinFail.n++;
    var wait = Math.min(30, 3 * _coinFail.n);
    setLoading(coinWaitText(_coinFail.n, wait));
    clearTimeout(_coinFail.t);
    _coinFail.t = setTimeout(function () { if (req === coinSeq && curSym() === sym) loadCoin(true); }, wait * 1000);
  }
  /* ЧИСТА: підпис під лоадером при повторних спробах. */
  function coinWaitText(n, wait) {
    if (n <= 1) return "сервер готує дані графіка…";
    return "сервер ще готує дані (спроба " + n + ") — повтор через " + wait + " с";
  }
  /* 22.12: ЧИСТА — відповідь графіка ще неповна (частина «рахується»). */
  var COIN_WAIT_KEYS = ["ob_wait", "vob_wait", "hl_wait", "sbr_wait", "vsv_wait", "vol_wait"];
  function coinWaiting(c) {
    if (!c || !c.ok) return true;
    for (var i = 0; i < COIN_WAIT_KEYS.length; i++) if (c[COIN_WAIT_KEYS[i]]) return true;
    return !!(c.vsplit && c.vsplit.fill);
  }
  /* поки частина рахується — повтор кожні 2 с (раніше відповідь «без змін»
     обривала повтори, і VOB / SBR чекали звичайного опитування раз на 30 с) */
  var COIN_WAIT_MS = 2000;
  function coinWaitAgain(c, req, want) {
    if (!coinWaiting(c)) return;
    setTimeout(function () { if (req === coinSeq && want === iwKey()) loadCoin(false, true); }, COIN_WAIT_MS);
  }
  function loadCoin(force, keepBars) {
    if (!pOk("sec_terminal")) return Promise.resolve(null);
    var sym = curSym();
    if (sym) ephemeralReset(sym);
    if (!sym) { setNote("оберіть монету зі списку"); renderHead(); return Promise.resolve(null); }
    if (coinBusy && !force) return coinPromise || Promise.resolve(null);
    coinBusy = true;
    var req = ++coinSeq;
    if (force) {
      setLoading();
      if (IW.series) { IW.series.setData([]); IW.series.setMarkers([]); IW.prim.setHl([]); IW.prim.set([], [], []); setPoc(null); setShl(null); IW.lastT = null; }
      sigCard(null); if (LQ && LQ.on && LQ.sym !== sym) liqOff();
      IW.liveBar = null;
    }
    var want = iwKey(), hk = sym + "|" + IW.tf;
    var q = "/api/info/coin?symbol=" + encodeURIComponent(sym) + "&tf=" + IW.tf + "&ob_tf=" + IW.ob_tf + "&vob_tf=" + IW.vob_tf + "&poc=" + (IW.show_poc ? 1 : 0) + "&poc_days=" + IW.poc_days + "&poc_tf=" + IW.poc_tf + "&hl_tf=" + IW.hl_tf + "&sbr_tf=" + IW.sbr_tf + "&shl_tf=" + IW.shl_tf + "&sbr=" + (IW.show_sbr ? 1 : 0) + (IW.show_anom ? "&anom=1" : "") + (VOL.on ? "&vol=1" : "") + (IW.sig && !force ? "&sig=" + encodeURIComponent(IW.sig) : "");
    /* база для склеювання: поточні свічки тієї самої монети й TF, інакше — IndexedDB */
    var cur = IW.coin && IW.coin.symbol === sym && IW.coin.tf === IW.tf && IW.coin.ohlc && IW.coin.ohlc.length ? IW.coin.ohlc : null;
    var baseP = cur ? Promise.resolve(cur) : HIST.get(hk).then(function (h) {
      if (h && req === coinSeq && want === iwKey() && IW.series && force) {
        try { IW.series.setData(h); IW.lastT = null; centerView(h.length); setLoading(); } catch (e) {}   // кеш готує хвіст, але не показує проміжний кадр
      }
      return h;
    }, function () { return null; });
    var request = baseP.then(function (base) {
      // поточні свічки: остання — жива, шиємо по передостанній; кеш IndexedDB — лише закриті
      var since = cur ? ohlcSince(cur) : (base && base.length ? base[base.length - 1].time : 0);
      return api(q + (since ? "&since=" + since : "")).then(function (c) {
        if (c && c.ohlc_tail != null) {
          var m = ohlcMergeTail(base, c.ohlc, c.ohlc_tail);
          if (!m) return api(q.replace(/&sig=[^&]*/, ""));                // розрив → повна історія
          c.ohlc = m;
        }
        return c;
      });
    }).then(function (c) {
      if (req !== coinSeq || want !== iwKey()) return c;
      if (c.same) { coinWaitAgain(IW.coin, req, want); return c; }   // 22.12: «рахується» — питаємо далі
      IW.coin = c; IW.sig = c.sig || ""; IW.coinAt = Date.now(); _coinFail.n = 0;
      if (c.ok && c.ohlc && c.ohlc.length) HIST.put(hk, c.ohlc);
      renderHead(); renderQuotes(); drawCoin(c, force);
      coinWaitAgain(c, req, want);
      return c;
    }).catch(function (e) {
      /* 14.12: замість «не вдалося завантажити графік» — лого-лоадер і повтор із наростаючою паузою. */
      if (req === coinSeq && !(e && (e.status === 401 || e.status === 403))) coinRetry(sym, req);
      if (e && (e.status === 401 || e.status === 403)) throw e;
      return null;
    });
    coinPromise = request.then(function (result) {
      if (req === coinSeq) { coinBusy = false; coinPromise = null; }
      return result;
    }, function (e) {
      if (req === coinSeq) { coinBusy = false; coinPromise = null; }
      throw e;
    });
    return coinPromise;
  }

  document.addEventListener("click", function (e) {
    if (!e.target.closest || !e.target.closest("#theme-btn") || !IW.chart) return;
    setTimeout(function () {
      try { IW.chart.remove(); } catch (x) {}
      IW.chart = null; IW.series = null; IW.prim = null; IW.pocLine = null; IW.chartKey = ""; IW.prec = null;
      if (IW.coin) drawCoin(IW.coin, true);
    }, 30);
  });

  const TCAL_MON = ['січень', 'лютий', 'березень', 'квітень', 'травень', 'червень', 'липень', 'серпень', 'вересень', 'жовтень', 'листопад', 'грудень'];
  const TCal = { el: null, inp: null, y: 0, m: 0, days: {}, onPick: null, max: '', usd: true };
  function tcalYmd(d) { const p = n => String(n).padStart(2, '0'); return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`; }
  function tcalBucket(items) {
    const out = {};
    (items || []).forEach(it => {
      const t = Number(it && it[0]); if (!(t > 0)) return;
      const k = tcalYmd(new Date(t * 1000)), o = out[k] || (out[k] = { n: 0, w: 0, l: 0, z: 0, usd: 0, pct: 0, wUsd: 0, lUsd: 0, wPct: 0, lPct: 0 });
      const u = Number(it[1]) || 0, pc = Number(it[2]) || 0, result = u || pc;
      o.n += 1; o.usd += u; o.pct += pc;
      if (result > 0) { o.w += 1; o.wUsd += u; o.wPct += pc; }
      else if (result < 0) { o.l += 1; o.lUsd += u; o.lPct += pc; }
      else o.z += 1;
    });
    return out;
  }
  function tcalFmt(ymd) { const [y, m, d] = String(ymd).split('-'); return `${d}.${m}.${y}`; }
  function tcalMoney(v) { v = Number(v) || 0; return `${v >= 0 ? '+' : '−'}$${Math.abs(v).toFixed(2)}`; }
  function tcalClose() {
    if (TCal.el) TCal.el.remove();
    TCal.el = null; TCal.inp = null;
    document.removeEventListener('mousedown', tcalOutside, true); document.removeEventListener('keydown', tcalKey, true);
  }
  function tcalOutside(e) { if (TCal.el && !TCal.el.contains(e.target) && e.target !== TCal.inp) tcalClose(); }
  function tcalKey(e) { if (e.key === 'Escape') tcalClose(); }
  function tcalOpen(inp, days, onPick, usd) {
    if (TCal.el && TCal.inp === inp) { tcalClose(); return; }
    tcalClose();
    const cur = inp.dataset.ymd || tcalYmd(new Date()), [y, m] = cur.split('-').map(Number);
    Object.assign(TCal, { inp, days: days || {}, onPick, y, m: m - 1, max: tcalYmd(new Date()), usd: usd !== false });
    const el = document.createElement('div'); el.className = 'tcal'; document.body.appendChild(el); TCal.el = el;
    tcalRender();
    const r = inp.getBoundingClientRect(), w = el.offsetWidth, h = el.offsetHeight;
    let left = r.left + window.scrollX, top = r.bottom + window.scrollY + 4;
    if (left + w > window.scrollX + document.documentElement.clientWidth - 8) left = window.scrollX + document.documentElement.clientWidth - w - 8;
    if (r.bottom + h + 8 > window.innerHeight && r.top > h) top = r.top + window.scrollY - h - 4;
    el.style.left = Math.max(8, left) + 'px'; el.style.top = top + 'px';
    document.addEventListener('mousedown', tcalOutside, true); document.addEventListener('keydown', tcalKey, true);
  }
  function tcalNav(step) {
    let m = TCal.m + step, y = TCal.y;
    if (m < 0) { m = 11; y -= 1; } else if (m > 11) { m = 0; y += 1; }
    TCal.m = m; TCal.y = y; tcalRender();
  }
  function tcalPick(ymd) {
    if (!ymd || ymd > TCal.max) return;
    const inp = TCal.inp, fn = TCal.onPick;
    if (inp) { inp.dataset.ymd = ymd; inp.value = tcalFmt(ymd); }
    tcalClose(); if (fn) fn(ymd);
  }
  function tcalRender() {
    const el = TCal.el; if (!el) return;
    const y = TCal.y, m = TCal.m, first = new Date(y, m, 1), shift = (first.getDay() + 6) % 7;
    const start = new Date(y, m, 1 - shift), sel = TCal.inp ? TCal.inp.dataset.ymd : '', today = tcalYmd(new Date());
    let mn = 0, mw = 0, ml = 0, musd = 0, mwusd = 0, mlusd = 0, cells = '';
    for (let i = 0; i < 42; i++) {
      const d = new Date(start.getFullYear(), start.getMonth(), start.getDate() + i), k = tcalYmd(d), info = TCal.days[k];
      const out = d.getMonth() !== m, fut = k > TCal.max;
      if (info && !out) { mn += info.n; mw += info.w; ml += info.l; musd += info.usd; mwusd += info.wUsd; mlusd += info.lUsd; }
      const v = info ? (info.usd || info.pct) : 0;
      let cls = 'tcal-d' + (out ? ' out' : '') + (fut ? ' fut' : '') + (k === today ? ' today' : '') + (k === sel ? ' sel' : '');
      let tip = tcalFmt(k), badge = '';
      if (info) {
        cls += v > 0 ? ' up' : (v < 0 ? ' dn' : ' eq');
        const ap = info.pct / info.n;
        tip += ` · угод: ${info.n} · ${info.w} плюс / ${info.l} мінус` + (TCal.usd ? ` · плюс ${tcalMoney(info.wUsd)} · мінус ${tcalMoney(info.lUsd)} · разом ${tcalMoney(info.usd)}` : '') + ` · сер. рух ${ap >= 0 ? '+' : ''}${ap.toFixed(2)}%`;
        badge = (info.w ? `<i class="tcal-n tcal-win" title="Прибуткових угод: ${info.w}">${info.w}</i>` : '') + (info.l ? `<i class="tcal-n tcal-loss" title="Збиткових угод: ${info.l}">${info.l}</i>` : '');
      } else if (!fut) tip += ' · угод не було';
      cells += `<button type="button" class="${cls}" title="${tip}"` + (fut ? ' disabled' : ` onclick="tcalPick('${k}')"`) + `><span>${d.getDate()}</span>${badge}</button>`;
    }
    const sum = mn ? `<span>угод за місяць: <b>${mn}</b> · <b class="up">${mw} плюс</b> · <b class="dn">${ml} мінус</b></span>` + (TCal.usd ? `<span class="tcal-sums"><b class="up">${tcalMoney(mwusd)}</b> / <b class="dn">${tcalMoney(mlusd)}</b> · разом <b class="${musd >= 0 ? 'up' : 'dn'}">${tcalMoney(musd)}</b></span>` : '') : 'угод цього місяця не було';
    const nextOk = tcalYmd(new Date(y, m + 1, 1)) <= TCal.max;
    el.innerHTML =
      `<div class="tcal-h"><button type="button" onclick="tcalNav(-1)" title="Попередній місяць">‹</button>` +
      `<b>${TCAL_MON[m]} ${y}</b><button type="button" onclick="tcalNav(1)" title="Наступний місяць"${nextOk ? '' : ' disabled'}>›</button></div>` +
      `<div class="tcal-w">${['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Нд'].map(x => `<span>${x}</span>`).join('')}</div>` +
      `<div class="tcal-g">${cells}</div><div class="tcal-s">${sum}</div>` +
      `<div class="tcal-f"><span class="tcal-lg"><i class="up"></i>плюс <i class="dn"></i>мінус · N угод</span><button type="button" onclick="tcalPick('${today}')">Сьогодні</button></div>`;
  }
  window.tcalPick = tcalPick; window.tcalNav = tcalNav;

  var PP = { period: { mode: "all" }, last: null, days: {}, daysAt: 0, shown: false, busy: false, src: "", book: "paper" };
  var PP_KEY = "vsv_pp_period", PP_AMT = "vsv_pp_amt", PP_CL = "vsv_pp_closed_open", PP_SRC = "vsv_pp_src";
  /* 👤 15.12: блок PAPER — той самий вигляд для ВЛАСНОЇ тестової книги
     користувача (право «Тестовий термінал») і для книги бота (право «P&L
     тестових угод бота»). Адміністратор — книга бота (вона і є його). */
  function ppSources() {
    if (IW.isAdmin) return pOk("sec_paper") ? ["bot"] : [];
    var out = [];
    if (pOk("term_paper")) out.push("own");
    if (pOk("sec_paper")) out.push("bot");
    return out;
  }
  function ppSrc() {
    if (PP.book === "real") return TR.is_admin || IW.isAdmin ? "bot" : "own";
    var L = ppSources(); if (!L.length) return "";
    if (L.indexOf(PP.src) < 0) { var sv = ""; try { sv = localStorage.getItem(PP_SRC) || ""; } catch (e) {} PP.src = L.indexOf(sv) >= 0 ? sv : L[0]; }
    return PP.src;
  }
  function ppHeadPaint() {
    var rl = PP.book === "real", L = rl ? ["real"] : ppSources(), src = ppSrc();
    if (document.body) document.body.classList.toggle("pp-none", !L.length && !ppRealOk());
    var t = $("#pp-title"), sm = $("#pp-sub"), bd = $("#pp-badge"), ot = $("#pp-open-title"), ct = $("#pp-closed-title");
    var pc = $("#pp-card"); if (pc) pc.classList.toggle("pp-real", rl);
    if (bd) bd.textContent = rl ? "REAL" : "PAPER";
    if (t) t.textContent = rl ? (src === "bot" ? "P&L · Реальні угоди бота" : "P&L · Мій реальний рахунок") : (src === "own" ? "P&L · Мої тестові угоди" : "P&L · Тестові угоди бота");
    if (sm) sm.textContent = rl ? "Факт біржі Bybit · ваш рахунок і ваші ключі" : (src === "own" ? "Ваш власний віртуальний рахунок" : "Результати без реального ризику");
    if (ot) ot.textContent = rl ? "Відкриті реальні угоди" : "Відкриті тестові угоди";
    if (ct) ct.textContent = rl ? "Останні закриті реальні угоди" : "Останні закриті тестові угоди";
    if (typeof utPaperExtrasPaint === "function") utPaperExtrasPaint();
    var sw = $("#pp-src");
    if (sw) {
      sw.style.display = !rl && L.length > 1 ? "" : "none";
      sw.innerHTML = !rl && L.length > 1 ? L.map(function (k) {
        return '<button type="button" data-ppsrc="' + k + '" class="' + (k === src ? "on" : "") + '">' + (k === "own" ? "Мої" : "Бот") + "</button>";
      }).join("") : "";
    }
  }
  /* 28.12: на кожному завантаженні — «7Д» (вибір не відновлюємо); «День» =
     сьогодні, «Період» = 1-ше число місяця … сьогодні (годинник ПК). */
  function ppPeriodBoot(now) {
    var d = now || new Date(), today = tcalYmd(d);
    return { mode: "7d", day: today, from: tcalYmd(new Date(d.getFullYear(), d.getMonth(), 1)), to: today };
  }
  PP.period = ppPeriodBoot();
  try { PP.shown = localStorage.getItem(PP_AMT) === "1"; } catch (e) {}
  var PP_MON = 86400;
  function ppDayStart(ymd) { var a = String(ymd || "").split("-").map(Number); return a[0] ? new Date(a[0], a[1] - 1, a[2]).getTime() / 1000 : null; }
  function ppNextDay(ts) { return ppDayStart(tcalYmd(new Date((ts + PP_MON + 3600) * 1000))); }
  function ppRange(p) {
    var now = new Date(), t0 = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
    switch (p.mode) {
      case "today": return { from: t0, to: t0 + PP_MON, label: "сьогодні" };
      case "7d": return { from: t0 - 6 * PP_MON, to: t0 + PP_MON, label: "за 7 днів" };
      case "30d": return { from: t0 - 29 * PP_MON, to: t0 + PP_MON, label: "за 30 днів" };
      case "day": { var f = ppDayStart(p.day); return f == null ? null : { from: f, to: ppNextDay(f), label: "за " + tcalFmt(p.day) }; }
      case "range": {
        var a = ppDayStart(p.from), b = ppDayStart(p.to); if (a == null || b == null) return null;
        var lo = Math.min(a, b), hi = Math.max(a, b), x = a <= b ? p.from : p.to, y = a <= b ? p.to : p.from;
        return { from: lo, to: ppNextDay(hi), label: x === y ? "за " + tcalFmt(x) : tcalFmt(x) + " — " + tcalFmt(y) };
      }
      default: return { from: null, to: null, label: "за весь час" };
    }
  }
  function ppAmt(h) { return PP.shown ? h : '<span class="pp-mask">••••</span>'; }
  function ppUsd(v) { v = Number(v || 0); return ppAmt('<span class="pp-cur">' + (v >= 0 ? "+" : "−") + "$</span>" + Math.abs(v).toFixed(2)); }
  function ppMoney(v) { return ppAmt("$" + Number(v || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })); }
  function ppCls(v) { v = Number(v || 0); return v > 0 ? "pp-up" : (v < 0 ? "pp-dn" : ""); }
  function ppPct(v, dp) { v = Number(v || 0); return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(dp == null ? 2 : dp) + '<span class="pp-pc">%</span>'; }

  function ppSync() {
    var P = PP.period, today = tcalYmd(new Date());
    document.querySelectorAll("#pp-period button[data-p]").forEach(function (b) { b.classList.toggle("on", b.getAttribute("data-p") === P.mode); });
    $("#pp-day-wrap").style.display = P.mode === "day" ? "inline-flex" : "none";
    $("#pp-range-wrap").style.display = P.mode === "range" ? "inline-flex" : "none";
    [["#pp-day", P.day], ["#pp-from", P.from], ["#pp-to", P.to]].forEach(function (x) { var el = $(x[0]); if (el) { el.dataset.ymd = x[1] || today; el.value = tcalFmt(x[1] || today); } });
    var eb = $("#pp-amt"); if (eb) eb.innerHTML = '<svg><use href="#i-eye"/></svg>' + (PP.shown ? "Сховати суми" : "Показати суми");
  }
  function ppSave() { try { localStorage.setItem(PP_KEY, JSON.stringify(PP.period)); } catch (e) {} }

  function ppCard(l, v, sub, vc, tip) { return '<div class="pp-kpi" title="' + esc(tip || "") + '"><div class="pp-kpi-l">' + l + '</div><div class="pp-kpi-v ' + (vc || "") + '">' + v + "</div>" + (sub ? '<div class="pp-kpi-s">' + sub + "</div>" : "") + "</div>"; }
  function ppNum(v) { var n = Number(v || 0); return n % 1 ? n.toFixed(2) : String(n); }
  function ppInlineHTML(a) {
    a = a || {};
    var usd = function (v) { return '<b class="ppi-usd">$' + ppNum(v) + "</b>"; }, pct = function (v) { return '<b class="ppi-pct">' + ppNum(v) + "%</b>"; };
    var deal = a.mode === "pct" && a.margin_pct != null ? pct(a.margin_pct) + ' <span class="ppi-l" title="Вільна маржа (available): гаманець − маржа відкритих позицій + нереалізований збиток (нереалізований прибуток не враховується) — як на біржі">від вільних</span> ' + usd(a.available != null ? a.available : a.balance) + ' <span class="ppi-l">=</span> ' + usd(a.margin_usd) : usd(a.margin_usd);
    return '<span class="ppi-l">депозит</span> ' + usd(a.deposit) + ' <span class="ppi-sep">·</span> <span class="ppi-l">угода</span> ' + deal + ' <span class="ppi-l">×</span> <b class="ppi-lev">' + (a.leverage || 0) + "x</b>" + ' <span class="ppi-sep">·</span> <span class="ppi-l">комісія</span> ' + pct(a.fee_pct);
  }
  function ppRenderKpis(d, label) {
    var st = d.stats || {}, pa = d.account || {}, host = $("#pp-kpis");
    var since = st.pnl_since_from_usd != null ? st.pnl_since_from_usd : st.total_pnl_usd, base = (pa.closed_balance != null ? pa.closed_balance : (pa.balance || 0)) - (since || 0);
    var dp = base > 0 ? (st.total_pnl_usd || 0) / base * 100 : null;
    var rl = d.book === "real";
    var bal = rl
      ? ppCard("Баланс на біржі", pa.ok ? ppMoney(pa.equity) : "—", pa.ok ? (dp == null ? "гаманець " + ppMoney(pa.wallet) : '<span class="' + ppCls(dp) + '">' + ppPct(dp) + "</span> депозиту") + (pa.stale ? ' · <span class="muted">кеш</span>' : "") : esc(pa.reason || "біржа не віддала баланс"), "", "Equity рахунку UNIFIED (USDT) — з нереалізованим PnL. Дані біржі Bybit.")
      : ppCard("Тестовий баланс", ppMoney(pa.equity), dp == null ? "депозит " + ppMoney(pa.deposit) : '<span class="' + ppCls(dp) + '">' + ppPct(dp) + "</span> депозиту", "", "");
    var n = st.total_closed || 0;
    if (!n) { host.innerHTML = bal + '<div class="pp-empty"><span>' + (rl ? "Закритих реальних угод немає" : "Закритих тестових угод немає") + "</span> · <span>" + esc(label) + "</span></div>"; return; }
    var wr = st.win_rate || 0, pf = st.profit_factor;
    host.innerHTML = ppCard("Чистий P&amp;L", ppUsd(st.total_pnl_usd), '<span class="pp-up">' + ppUsd(st.gross_profit_usd) + '</span> · <span class="pp-dn">' + ppUsd(st.gross_loss_usd) + "</span>", PP.shown ? ppCls(st.total_pnl_usd) : "", "") + bal +
      ppCard("Відсоток успішних", wr + "%", n + ' угод · <span class="pp-up">' + (st.wins || 0) + ' W</span> · <span class="pp-dn">' + (st.losses || 0) + " L</span>" + (st.breakeven ? " · " + st.breakeven + " БЗ" : "") + '<div class="pp-bar"><i style="width:' + Math.max(0, Math.min(100, wr)) + '%"></i></div>', wr >= 50 ? "pp-up" : "pp-dn", "") +
      ppCard("Profit factor", pf == null ? (st.gross_profit_usd > 0 ? "∞" : "—") : Number(pf).toFixed(2), 'сер. <span class="pp-up">' + ppUsd(st.avg_win_usd) + '</span> / <span class="pp-dn">' + ppUsd(st.avg_loss_usd) + "</span>", pf == null ? (st.gross_profit_usd > 0 ? "pp-up" : "") : (pf >= 1 ? "pp-up" : "pp-dn"), "") +
      ppCard("Найкраща / найгірша", '<span class="' + (PP.shown ? ppCls(st.best_usd) : "") + '">' + ppUsd(st.best_usd) + "</span>", '<span class="' + ppCls(st.worst_usd) + '">' + ppUsd(st.worst_usd) + "</span> · сер. рух " + ppPct(st.avg_pnl_pct), "", "") +
      ppCard(st.source === "exchange" ? "Комісії (факт біржі)" : "Комісії (оцінка)", ppAmt("$" + Number(st.total_fees_usd || 0).toFixed(2)), "вхід + вихід" + (st.total_funding_usd ? " · фандинг " + ppAmt("$" + Number(st.total_funding_usd).toFixed(2)) : ""), "", "");
    var es = st.entry_score_breakdown, eh = $("#pp-es"), parts = [], NM = { good: "сильний", marginal: "середній", poor: "слабкий" };
    ["good", "marginal", "poor"].forEach(function (k) {
      var b = es && es[k]; if (!b || !b.count) return;
      parts.push("<span>" + NM[k] + ": " + b.count + ' (<b class="' + (b.win_rate >= 50 ? "pp-up" : "pp-dn") + '">' + b.win_rate + '% у плюсі</b>, <b class="' + ppCls(b.avg_pnl_pct) + '">сер. ' + ppPct(b.avg_pnl_pct) + "</b>)</span>");
    });
    if (eh) { eh.innerHTML = parts.length ? "Оцінка входу: " + parts.join("") : ""; eh.style.display = parts.length ? "" : "none"; }
  }
  // 🏦 22.12: рядок рахунку реальної книги і звірка «факт біржі ↔ бот»
  function ppInlineRealHTML(a) {
    a = a || {};
    var usd = function (v) { return '<b class="ppi-usd">' + ppMoney(v) + "</b>"; };
    if (!a.ok) return '<span class="ppi-l">' + esc(a.reason || "баланс біржі недоступний") + "</span>";
    return '<span class="ppi-l">гаманець</span> ' + usd(a.wallet) + ' <span class="ppi-sep">·</span> <span class="ppi-l">вільно</span> ' + usd(a.available) +
      (a.leverage ? ' <span class="ppi-sep">·</span> <span class="ppi-l">плече</span> <b class="ppi-lev">×' + esc(String(a.leverage)) + "</b>" : "") +
      (a.max_open ? ' <span class="ppi-sep">·</span> <span class="ppi-l">угод</span> <b>' + (a.open_n || 0) + " / " + esc(String(a.max_open)) + "</b>" : "");
  }
  function ppRenderRecon(d) {
    var el = $("#pp-recon"); if (!el) return;
    var rc = d && d.book === "real" ? d.recon : null, st = (d && d.stats) || {};
    if (!rc) { el.style.display = "none"; el.innerHTML = ""; return; }
    var h, usd = function (v) { v = Number(v || 0); return '<b class="' + (v > 0 ? "up" : v < 0 ? "dn" : "") + '">' + (PP.shown ? (v >= 0 ? "+" : "−") + "$" + Math.abs(v).toFixed(2) : "••••") + "</b>"; };
    if (rc.ok) {
      var dl = Number(rc.delta_usd || 0);
      h = '<span>Факт біржі Bybit: <b>' + (st.total_closed || 0) + "</b> угод" + (st.outside ? " · поза ботом " + st.outside : "") + "</span>" +
        "<span>бот: <b>" + (rc.bot_n || 0) + "</b> угод · " + usd(rc.bot_usd) + "</span>" +
        (Math.abs(dl) < 0.01 ? '<span class="pp-up">✓ збігається</span>' : "<span>Δ " + usd(dl) + "</span>") +
        (rc.stale ? '<span class="muted">кеш</span>' : "");
    } else {
      h = '<span class="muted">Факт біржі недоступний</span>' + (rc.reason ? '<span class="muted">' + esc(rc.reason) + "</span>" : "") + '<span class="muted">показано розрахунок бота</span>';
    }
    el.innerHTML = h; el.style.display = "";
  }
  var PP_ALERT = { ok: ["✓ OK", "ok"], against: ["⚠ ПРОТИ", "against"] };
  function ppTimer(t) { var s = Math.max(0, Math.floor(Date.now() / 1000 - t)), h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); var p = function (n) { return String(n).padStart(2, "0"); }; return (h >= 24 ? Math.floor(h / 24) + "д " + p(h % 24) : p(h)) + ":" + p(m) + ":" + p(s % 60); }
  function exhColor(x) { x = Math.max(0, Math.min(100, Number(x) || 0)); return x >= 100 ? "#f472b6" : (x >= 75 ? "#fb923c" : (x >= 50 ? "#facc15" : "#60a5fa")); }
  // 🎯 «Ціль» (дзеркало бота springFireCellHTML, 11.11): знаковий прогрес угоди до
  // цілі Пружини — смужка 0..100%, мінус = угода відхиляється від цілі.
  function ppExh(p) {
    var e = p.exh, f = p.spring_fire, fd = f && f.fired;
    if (!e) return "";
    var prog = (e.prog != null && isFinite(Number(e.prog))) ? Number(e.prog) : (Number(e.pct) || 0);
    var pct = Math.max(0, Math.min(100, prog)), vc = prog < 0 ? "dn" : "up";
    var tip = "Ціль (measured move) " + fmtPrice(e.target) + ": " + (prog >= 0 ? "пройдено +" : "просідання −") + Math.abs(Math.round(prog)) + "% шляху від входу";
    // 24.12: «Ціль» міряє РУХ ціни, PnL — нетто з комісіями; знак може різнитись, коли
    // рух малий (комісії ще не покриті) — тоді число приглушене і пояснене.
    var roi = p.pnl_net && p.pnl_net.roi_pct != null ? Number(p.pnl_net.roi_pct) : null;
    if (roi != null && Math.round(prog) !== 0 && (roi >= 0) !== (prog >= 0)) {
      vc = "mute";
      tip += prog > 0 ? "\nЦіна йде до цілі, але комісії ще не покриті — PnL поки в мінусі" : "\nЦіна нижче входу, PnL у плюсі завдяки частковій фіксації";
    }
    // 28.12: смуга як у таблиці фандінгу — градієнт на всю ширину, заповнення = пройдений шлях.
    var mk = (e.climax ? '<b class="pp-code" style="color:#f472b6" title="Climax-обсяг">CLX</b>' : "") + (fd && fd.side !== p.side ? '<b class="pp-blink pp-code" style="color:#f87171" title="Пружина спрацювала у протилежний бік">!</b>' : "") +
      (p.exh_trail && p.exh_trail.stop_px != null ? '<b class="pp-exh-st" title="Climax-трейл: стоп підтягнуто за кульмінацією">TR ' + fmtPrice(p.exh_trail.stop_px).replace("$", "") + "</b>" : "");
    return '<span class="pp-tgt" title="' + esc(tip) + '"><span class="pp-tgt-l">ціль</span><span class="pp-tgt-bar"><i style="width:' + pct.toFixed(1) + "%;background-size:" + (pct > 0 ? (10000 / pct).toFixed(1) : 100) + '% 100%"></i></span>' +
      '<b class="pp-tgt-v ' + vc + '">' + (prog >= 0 ? "+" : "−") + Math.abs(Math.round(prog)) + "%</b>" + mk + "</span>";
  }
  function ppLvl(v, done) { return !v ? '<span class="muted">—</span>' : fmtPrice(v).replace("$", "") + (done ? ' <span class="pp-up">✓</span>' : ""); }
  function ppPnlCols(pc, usd) { return '<span class="pp-pnl"><span class="pp-pnl-p" title="Рух ціни від входу (без плеча й комісій); поруч — нетто $ з комісіями">' + ppPct(pc) + "</span>" + (usd != null ? '<span class="pp-pnl-s">·</span><span class="pp-pnl-u"><b class="pp-usd ' + (Number(usd) >= 0 ? "up" : "dn") + '">' + ppUsd(usd) + "</b></span>" : "") + "</span>"; }
  // 15.11 — поля paper-таблиці ЯК У БОТІ: PnL у два рядки (рух % · нетто $ ·
  // ROI ×плече), OB 4H/1H у полі «Бік», 🚨 завжди з реальним станом SBR.
  function ppPnlCell(p, extra) {
    var pc = Number(p.pnl_pct || 0), n = p.pnl_net, z = p.paper_size || (p.leverage ? { lev: p.leverage, margin: n && n.margin_usd } : {});
    var tg = extra ? '<span class="pp-pnl-line pp-pnl-tgt">' + extra + "</span>" : "";
    if (!n) return '<td class="r pp-pnl2 ' + ppCls(pc) + '"><span class="pp-pnl-line">' + ppPct(pc) + "</span>" + tg + "</td>";
    var net = Number(n.net_usd || 0), mv = (pc >= 0 ? "+" : "−") + Math.abs(pc).toFixed(2) + "%";
    var roi = n.roi_pct != null ? (n.roi_pct >= 0 ? "+" : "−") + Math.abs(Number(n.roi_pct)).toFixed(2) + "%" : ppPct(pc);
    var usdT = function (v) { v = Number(v || 0); return (typeof PP === "undefined" || PP.shown) ? (v >= 0 ? "+" : "−") + "$" + Math.abs(v).toFixed(2) : "••••"; };
    var tip = "PnL з плечем ×" + (z.lev || n.lev || "?") + " і комісіями (" + n.fee_pct + "% / сторону)\nРух ціни (без плеча): " + mv + "\nМаржа $" + Number(z.margin || 0).toFixed(2) + " × " + (z.lev || "?") + "x\nБрутто: " + usdT(n.gross_usd) + "\nКомісії: −$" + Number(n.fees_usd || 0).toFixed(2) + " (вхід + вихід)" + (n.funding_usd != null ? "\nФандінг: " + (Number(n.funding_usd) > 0 ? "−" : "+") + "$" + Math.abs(Number(n.funding_usd)).toFixed(2) + (Number(n.funding_usd) > 0 ? " (сплачено)" : " (отримано)") : "") + "\nНетто, якщо закрити зараз: " + usdT(net) + " → ROI " + roi;
    return '<td class="r pp-pnl2 ' + ppCls(net) + '" title="' + esc(tip) + '">' +
      '<span class="pp-pnl-line pp-pnl-roi"><b>' + roi + "</b></span>" +
      '<span class="pp-pnl-line pp-pnl-main"><b class="pp-usd ' + (net >= 0 ? "up" : "dn") + '">' + ppUsd(net) + "</b>" +
      '<span class="pp-roi"><span>рух</span> ' + mv + (z.lev ? " ×" + z.lev : "") + "</span></span>" +
      (Math.abs(Number(n.funding_usd || 0)) >= 0.01 ? '<span class="pp-pnl-line pp-roi pp-fund" title="Фандінг за час угоди — уже враховано в нетто"><span>фандінг</span> ' + (Number(n.funding_usd) > 0 ? "−" : "+") + (PP.shown ? "$" + Math.abs(Number(n.funding_usd)).toFixed(2) : "••••") + "</span>" : "") + tg + "</td>";
  }
  function ppObMark(p, tf) {
    var o = p["ob" + tf], L = tf.toUpperCase();
    if (!o) return "";
    if (!o.bias) return '<span class="pp-ob" style="color:#6b7280;border-color:#4b5563" title="OB ' + L + ': активного order block немає">' + L + " —</span>";
    var bull = o.bias === "BULLISH", col = bull ? "#22c55e" : "#ef4444", agree = (bull && p.side === "LONG") || (!bull && p.side === "SHORT");
    var tip = "Останній OB " + L + ": " + (bull ? "BULLISH (LONG)" : "BEARISH (SHORT)") + (o.tag ? " · " + o.tag : "") + (o.bar_time ? " · свічка " + locDM(o.bar_time) + " " + locHM(o.bar_time) : "") + (agree ? " — у бік позиції" : " — проти позиції") + (o.restored ? " · ↻ з минулого запуску" : "");
    return '<span class="pp-ob" style="color:' + col + ";border-color:" + (agree ? col : "#fbbf24") + (o.restored ? ";opacity:.5" : "") + '" title="' + esc(tip) + '">' + L + (bull ? "▲" : "▼") + "</span>";
  }
  /* 24.12: «Стан» — що з угодою ЗАРАЗ (сервер: trade_state_view) + SBR */
  function ppStateChips(p) {
    var st = (p.state || []).slice().sort(function (a, b) { return (a.k === "ai" ? 1 : 0) - (b.k === "ai" ? 1 : 0); });
    return st.map(function (c) {
      return '<span class="pp-st ' + esc(c.cls || "mute") + '" title="' + esc(c.tip || "") + '">' + esc(c.text || "") + "</span>";
    }).join("");
  }
  function ppLvlBotChip(p) {
    var L = p && p.lvl, auto = p && p.manual_sl_src === "auto";
    if (L) ["sl", "tp1", "tp2", "stop"].forEach(function (k) {
      if (L[k] && L[k].src && L[k].src !== "user") auto = true;
    });
    return auto ? '<span class="pp-st pp-lvl-bot" title="SL / TP · Рівень виставив бот">бот</span>' : "";
  }
  function ppAlertCell(p) {
    var st = ppStateChips(p), sb = ppSbrChip(p), lb = ppLvlBotChip(p);
    if (!st && !sb && !lb) return '<td class="nw"><span class="muted">—</span></td>';
    return '<td class="pp-state"><div class="pp-st2">' + sb + lb + st + "</div></td>";
  }
  function ppSbrChip(p) {
    var h = ppSbrCell(p); var m = h.match(/^<td class="nw">([\s\S]*)<\/td>$/);
    h = m ? m[1] : h; return (h.indexOf(">—</span>") >= 0 || h.indexOf("без сигналу") >= 0) ? "" : h;
  }
  function ppSbrCell(p) {
    var t = p.sbr_trail;
    if (t && t.armed_px) {
      var armed = Number(t.armed_px), cur = Number(p.current_price) || armed, stop = Number(t.stop_px) || armed;
      var dist = armed > 0 ? (cur - armed) / armed * 100 * (p.side === "SHORT" ? -1 : 1) : 0;
      return '<td class="nw"><span class="pp-al pre" title="Зустрічний сигнал SBR — позицію ведемо трейлінг-стопом · стоп ' + esc(fmtPrice(stop)) + '">SBR ' + esc(t.tf || "") + " · SL " + fmtPrice(stop).replace("$", "") + ' <b class="' + ppCls(dist) + '">' + (dist >= 0 ? "+" : "−") + Math.abs(dist).toFixed(2) + "%</b></span></td>";
    }
    var m = p.mmd, a = m && m.alert;
    if (!a) return '<td class="nw"><span class="muted" title="SBR по інструменту ще не розраховано">—</span></td>';
    var al = PP_ALERT[a.level];
    if (al) return '<td class="nw"><span class="pp-al ' + al[1] + '" title="' + esc(a.text || "") + '">' + al[0] + (a.level === "against" && a.tf ? " " + esc(a.tf) : "") + "</span></td>";
    if (a.level === "pre" && a.side) {
      return '<td class="nw"><span class="pp-al pp-al-now ' + (a.side === "LONG" ? "pp-long" : "pp-short") + '" title="' + esc(a.text || "") + '">SBR ' + (a.side === "LONG" ? "▲ LONG" : "▼ SHORT") + (a.tf ? " " + esc(a.tf) : "") + "</span></td>";
    }
    return '<td class="nw"><span class="pp-al pp-al-now muted" title="' + esc(a.text || "активного сигналу SBR немає") + '">SBR · без сигналу</span></td>';
  }
  // 🎨 24.12: джерело рівня (те саме правило, що в боті: 🤖 бот блакитний · ✏️ ви бурштин · ⚖️ БЗ зелений)
  var LVL_SRC = {
    auto: ["бот", "lv-auto", "Рівень виставив бот"], user: ["ви", "lv-user", "Рівень виставили ви вручну"],
    be: ["БЗ", "lv-be", "Стоп перенесено в беззбиток (вхід + комісії)"], strategy: ["стратегія", "lv-strat", "Стратегічний рівень Trade Manager"],
    lock: ["фіксація", "lv-lock", "Фіксація прибутку ШІ — стоп підтягнуто в прибуток"], trail: ["трейл ШІ", "lv-trail", "Трейл прибутку ШІ — стоп іде за піком"],
    sbr_trail: ["трейл SBR", "lv-sbr", "Трейлінг-стоп за зустрічним сигналом SBR"], exh_trail: ["вершина", "lv-exh", "Відкат від вершини — стоп за кульмінацією"]
  };
  function lvlTag(l) {
    if (!l || !l.src || !LVL_SRC[l.src]) return "";
    var d = LVL_SRC[l.src], tip = d[2] + (l.by ? " · " + l.by : "") + (l.tf ? " · " + l.tf : "");
    return '<span class="lv-tag ' + d[1] + '" title="' + esc(tip) + '"><span>' + esc(d[0]) + "</span>" + (l.tf && l.src === "auto" ? " " + esc(l.tf) : "") + "</span>";
  }
  // Діючий стоп бота, тісніший за Manual SL: «🔒 40.408 · +0.96%» — видно, де угоду закриють зараз.
  function lvlStopLine(p) {
    var st = p && p.lvl && p.lvl.stop; if (!st || !st.px) return "";
    var d = LVL_SRC[st.src] || ["бот", "lv-auto", "Стоп веде бот"];
    var pct = st.pct != null ? ' <b class="' + (st.pct >= 0 ? "pp-up" : "pp-dn") + '">' + (st.pct >= 0 ? "+" : "−") + Math.abs(st.pct).toFixed(2) + "%</b>" : "";
    return '<div class="lv-stop ' + d[1] + '" title="' + esc(d[2] + " · діючий стоп: угоду закриє саме він (тісніший за Manual SL)") + '">' +
      "<span>" + esc(d[0]) + "</span> " + fmtPrice(st.px).replace("$", "") + pct + "</div>";
  }
  function lvlTp(p, k) { var l = p && p.lvl && p.lvl[k]; return l && l.px ? " " + lvlTag(l) : ""; }
  function lvlTpPx(p) { var l = p && p.lvl && p.lvl.tp2; return (l && l.px) || p.manual_tp; }
  function ppSlCell(p) {
    var L = (p.lvl && p.lvl.sl) || null, v = L ? L.px : p.manual_sl, stop = lvlStopLine(p);
    if (!v) return '<td class="r">' + (stop || '<span class="muted">—</span>') + "</td>";
    var tag = L ? " " + lvlTag(L) : (p.sl_breakeven ? ' <span class="pp-sltf be" title="Стоп перенесено в беззбиток (BE)">⚖️БЗ</span>'
      : (p.manual_sl_src === "auto" && p.manual_sl_tf ? ' <span class="pp-sltf" title="Стоп за структурою ' + esc(p.manual_sl_tf) + ' (виставив бот)">' + esc(p.manual_sl_tf) + "</span>" : ""));
    return '<td class="r pp-sl-price' + (stop ? " lv-over" : "") + '">' + fmtPrice(v).replace("$", "") + tag + stop + "</td>";
  }
  // ➕ Усереднення угоди за ⚠ сигналами аномалій (24.11) — дзеркало cabAvgMarkHTML бота.
  function ppAvgMark(p) {
    var n = Number((p && p.cab_avg_n) || 0);
    if (!n) return "";
    return '<span class="pp-avg" title="Усереднення (DCA): ' + n + ' докупівель з кращої ціни за сетапом аномалій · вихід закриває всю позицію">+' + n + "</span>";
  }
  function ppPeak(c) {
    var pk = c.peak_pnl_pct != null ? Number(c.peak_pnl_pct) : null;
    if (pk == null || !isFinite(pk)) return '<td class="r"><span class="muted">—</span></td>';
    var fin = c.pnl_pct != null ? Number(c.pnl_pct) : null;
    if (fin != null && fin > pk) pk = fin;
    var tip = "MFE — максимальний сприятливий рух від входу" + (fin != null ? " · віддано від піку " + Math.max(0, pk - fin).toFixed(2) + " п.п." : "");
    return '<td class="r ' + ppCls(pk) + '" title="' + esc(tip) + '">' + ppPct(pk) + "</td>";
  }
  // 🌐 15.12: тексти діалогів / повідомлень — тією самою мовою, що й сторінка.
  function trU(s) { try { return window.VSV_I18N && VSV_I18N.translate ? VSV_I18N.translate(s) : s; } catch (e) { return s; } }
  function utLvlPx(v) { var n = Number(v); return n > 0 ? fmtPrice(n).replace("$", "").replace(/,/g, "") : ""; }
  // ✏️ 15.12: поле рівня СВОЄЇ угоди (Enter / вихід з поля — зберегти, порожньо — зняти)
  function utLvlInput(p, book, key, val, done) {
    var L = p && p.lvl && p.lvl[key], tag = L && L.px && Number(L.px) === Number(val) ? lvlTag(L) : "";
    var under = key === "sl" ? lvlStopLine(p) : "";
    var extra = (tag ? '<div class="lv-under">' + tag + "</div>" : "") + under;
    if (done) return '<span class="ut-lvl-' + key + '">' + ppLvl(val, true) + "</span>" + extra;
    return utLvlField(p, book, key, val) + extra;
  }
  function utLvlField(p, book, key, val) {
    var v = utLvlPx(val), L = p && p.lvl && p.lvl[key], sc = L && L.src && v ? " lvs-" + L.src : "";
    return '<input type="text" inputmode="decimal" class="ut-lvl ut-lvl-' + key + sc + '" spellcheck="false" placeholder="—" data-utlvl="' + key +
      '" data-utsym="' + esc(p.symbol || "") + '" data-utbook="' + book + '" data-orig="' + esc(v) + '" value="' + esc(v) +
      '" title="Впишіть ціну і натисніть Enter · порожнє поле — зняти рівень">';
  }
  // 🤖 15.12: тумблер угоди — бот контролює (УВІМК) / лише ваші рівні (ВИМК, деф.)
  function utBotSw(p, book) {
    var on = !p.manual_mode;
    return '<label class="ut-sw" title="' + esc(on ? "Бот контролює угоду: усі правила виходу бота" : "Угода закривається лише за вашими рівнями (Manual SL / TP-1 / TP-2) або кнопкою ✕") + '">' +
      '<input type="checkbox" data-utbot="' + esc(p.symbol || "") + '" data-utbook="' + book + '"' + (on ? " checked" : "") + '><span class="ut-sw-k"></span></label>';
  }
  function utEditing(root) { var a = document.activeElement; return !!(a && a.classList && a.classList.contains("ut-lvl") && root && root.contains(a)); }
  var PP_PIN = '<span class="pp-pin" title="Ручне керування (Manual mode)">' + uiIcon("i-pencil") + "</span>";
  function ppCoinCell(p) {
    var pin = p.manual_mode || p.was_manual ? PP_PIN : "";
    return '<td class="sym pp-coin-cell"><span class="pp-coin">' +
      '<span class="pp-coin-pin">' + pin + '</span>' +
      '<span class="pp-coin-sig">' + signalIconHtml(p.opened_by) + '</span>' +
      '<span class="pp-coin-name">' + tvSym(p.symbol) + '</span>' +
      /* 29.12: мітка WL / SCAN — окремою колонкою ПІСЛЯ назви (раніше стояла в
         колонці значка 24px і наїжджала на назву монети). */
      '<span class="pp-coin-extra">' + ppAiSrcTag(p.ai_src) + ppAvgMark(p) + '</span></span></td>';
  }
  function ppFitTradeTable(id) {
    var w = $("#" + id); if (!w) return;
    /* Перерахунок висоти не має обнулювати перегляд: спочатку height/max-height
       тимчасово змінюються, тож знімок прокрутки потрібен до цього reset. */
    vsvPreserveScroll(w, function () {
      w.style.height = "auto"; w.style.maxHeight = "none";
      if (!w.getClientRects().length) return;
      var head = w.querySelector("thead"), rows = Array.from(w.querySelectorAll("tbody tr")).slice(0, 10);
      var h = head ? head.getBoundingClientRect().height : 0;
      rows.forEach(function (r) { h += r.getBoundingClientRect().height; });
      var horizontalBar = Math.max(0, w.offsetHeight - w.clientHeight);
      w.style.maxHeight = Math.max(42, Math.ceil(h + horizontalBar + 2)) + "px";
    });
  }
  function ppFitTradeTables() { ppFitTradeTable("pp-open-body"); ppFitTradeTable("pp-closed-body"); }
  window.addEventListener("resize", ppFitTradeTables);
  /* 30.12: адміністратор керує книгою бота, коли її відкриває термінал (права терміналу) */
  function ppAdmManage(bk) { var b = (typeof TERM !== "undefined" && TERM && TERM.books) || []; return b.indexOf(bk) >= 0; }
  /* ЧИСТА: шлях і тіло запиту дій над угодою. Адміністратор → торговий термінал
     (Trade Manager бота), користувач → власний Trade Manager. */
  function utActReq(kind, body, isAdm) {
    if (!isAdm) return { path: "/api/me/tm/" + kind, body: body };
    if (kind === "close") return { path: "/api/me/terminal/close", body: { symbol: body.symbol, book: body.book } };
    var b = { symbol: body.symbol, book: body.book };
    ["sl", "tp1", "tp2"].forEach(function (k) { if (body[k] !== undefined) b[k === "tp2" ? "tp" : k] = body[k] === "" ? 0 : Number(body[k]); });
    return { path: "/api/me/terminal/levels", body: b };
  }
  function ppRenderOpen(d) {
    // ✋ дії ➕ / ✕ — лише для ВЛАСНИХ тестових угод користувача (книга бота — перегляд)
    var bk = PP.book === "real" ? "real" : "paper";
    var act = !IW.isAdmin && (bk === "real" ? !!(UT.d && UT.d.has_key) : PP.src === "own"), th = $("#pp-open-act"), thb = $("#pp-open-bot");
    /* 30.12: адміністратор веде угоди БОТА (його книги) — рівні й ✕ через торговий термінал */
    var adm = !!IW.isAdmin && ppAdmManage(bk);
    /* Спільна 11-колонкова сітка для My / Bot / Real; права змінюють лише вміст комірок. */
    if (th) th.style.display = "";
    if (thb) thb.style.display = "";
    if ((act || adm) && utEditing($("#pp-open"))) return;   // не стираємо поле, яке зараз редагують
    var rows = d.positions || [], tb = $("#pp-open tbody"); $("#pp-open-n").textContent = rows.length;
    if (!rows.length) { vsvPreserveScroll(tb, function () { tb.innerHTML = '<tr><td colspan="11" class="muted">Відкритих угод немає</td></tr>'; ppFitTradeTable("pp-open-body"); }); return; }
    vsvPreserveScroll(tb, function () {
    tb.innerHTML = rows.map(function (p) {
      return '<tr data-chart-symbol="' + esc(p.symbol || "") + '" data-trade-side="' + esc(p.side || "") + '">' + ppCoinCell(p) +
        '<td class="nw pp-side-cell"><span class="trade-side-ob">' + ppObMark(p, "4h") + ppObMark(p, "1h") + '</span>' + tradeSideHtml(p.side) + ppTrendMark(p) + "</td>" +
        '<td class="r pp-ec"><span class="pp-ec-e" title="Ціна входу">' + fmtPrice(p.entry_price) + '</span><span class="pp-ec-n" title="Поточна ціна">' + fmtPrice(p.current_price) + "</span></td>" +
        ppPnlCell(p, ppExh(p)) + ppAlertCell(p) +
        (act || adm ? '<td class="r">' + utLvlInput(p, bk, "sl", p.manual_sl) + '</td><td class="r">' + utLvlInput(p, bk, "tp1", p.manual_tp1, p.tp1_done) +
          '</td><td class="r">' + utLvlInput(p, bk, "tp2", p.manual_tp) + "</td>"
          : ppSlCell(p) + '<td class="r pp-tp1-price">' + ppLvl(p.manual_tp1, p.tp1_done) + lvlTp(p, "tp1") + '</td><td class="r pp-tp-price">' + ppLvl(lvlTpPx(p), false) + lvlTp(p, "tp2") + "</td>") +
        '<td class="r pp-timer" data-since="' + Math.floor(p.opened_at || 0) + '">' + (p.opened_at ? ppTimer(p.opened_at) : "—") + "</td>" +
        '<td class="c pp-bot-cell">' + (act ? utBotSw(p, bk) : '<span class="ut-bot-view" title="Книга бота: керування доступне лише для перегляду">' + uiIcon("i-bot") + "</span>") + "</td>" +
        '<td class="r nw pp-actions">' + (act ? '<button type="button" class="tglink-btn ut-act" data-utadd="' + esc(p.symbol || "") + '" data-utbook="' + bk + '" title="Додати до угоди (розмір — як у нової)" aria-label="Додати до угоди">' + uiIcon("i-plus") + '</button> ' +
          '<button type="button" class="tglink-btn tr-del ut-act" data-utclose="' + esc(p.symbol || "") + '" data-utbook="' + bk + '" title="Закрити угоду" aria-label="Закрити угоду">' + uiIcon("i-x") + '</button>'
          : adm ? '<button type="button" class="tglink-btn tr-del ut-act" data-utclose="' + esc(p.symbol || "") + '" data-utbook="' + bk + '" title="Закрити угоду бота" aria-label="Закрити угоду">' + uiIcon("i-x") + '</button>'
          : '<span class="muted">—</span>') + "</td></tr>";
    }).join("");
    ppFitTradeTable("pp-open-body");
    });
  }
  // 28.12: ДЗЕРКАЛО detection/close_reasons.py (тест-замок звіряє з Python)
  var PP_REASON = {"manual": "Закрито вручну", "stop_loss": "Стоп-лос (стратегія)", "take_profit": "Тейк-профіт (стратегія)", "manual_sl": "Manual SL", "manual_tp": "Manual TP-2", "breakeven_close": "Беззбиток", "trailing_stop": "Трейлінг-стоп", "time_stop": "Вихід за часом", "xex_stop": "Тест-вихід: стоп", "xex_be": "Тест-вихід: беззбиток", "xex_trail": "Тест-вихід: трейл 15m", "xex_time": "Тест-вихід: 24 год", "xex_tp1": "Тест-вихід: 50 % на TP1", "bot_sl": "Програмний стоп бота", "bot_tp_trail": "Програмний трейл-TP бота", "pilot_target": "Автопілот: ціль досягнута", "exh_exit": "Відкат від вершини", "ai_trail_exit": "Трейл прибутку ШІ", "ai_lock_exit": "Фіксація прибутку ШІ", "ai_exit": "Вихід ШІ", "ai_pro_exit": "Професійний вихід ШІ", "qm_time": "QM: вихід за часом", "spring_fired_exit": "Пружина вистрілила", "sbr_exit": "Протилежний сигнал SBR", "sbr_trail_exit": "Трейл після сигналу SBR", "opposite_ob_exit": "Новий протилежний OB", "forecast_1h_exit": "Прогноз 1H проти", "forecast_4h_exit": "Прогноз 4H проти", "forecast_1h_confluence": "Прогноз 1H + розворот", "decision_exit": "Decision проти", "signal_exit_and": "Усі вердикти проти", "mm_flat_exit": "VSV LiQ: рівновага", "mm_against_exit": "VSV LiQ проти", "mm_below_min": "VSV нижче порога", "fuel_flipped": "VSV розвернувся", "fuel_faded": "VSV згас", "potential_reached": "Рух виснажився", "wait_verdict": "Вердикт WAIT", "btc_flip": "Розворот банера BTC", "auto_gate_wait": "Пауза Auto-gate", "htf_flip": "Розворот старшого TF", "reverse_smc": "Розворот структури", "ctr_reversal_after_peak": "Розворот після піку", "reverse_signal": "Протилежний сигнал (реверс)", "reverse_via_queue2": "Реверс через чергу", "mirror_close": "Дзеркало: бот закрив угоду", "external_close": "Закрито на біржі"};
  var PP_REASON_DETAIL = {"manual": "Угоду закрила людина (кнопка «Закрити»)", "stop_loss": "Ціна дійшла до стратегічного стоп-лосу Trade Manager", "take_profit": "Ціна дійшла до стратегічного тейк-профіту Trade Manager", "manual_sl": "Ціна дійшла до рівня Manual SL", "manual_tp": "Ціна дійшла до рівня Manual TP-2 — закрито залишок угоди", "breakeven_close": "Ціна повернулась до входу — закрито без збитку", "trailing_stop": "Ціна відкотилась від піку угоди на відстань трейлу", "time_stop": "Угода не дала результату за відведений час", "xex_stop": "Тестова угода: ціна дійшла до стопу (до беззбитку)", "xex_be": "Тестова угода: після +1R стоп стояв у беззбитку — ціна повернулась до входу", "xex_trail": "Тестова угода: після 50 % на TP1 решту закрив трейл під 6 закритими свічками 15m", "xex_time": "Тестова угода: минуло 24 год від входу — закрито за ціною", "xex_tp1": "Тестова угода: закрито 50 % позиції на +1.5R", "bot_sl": "Спрацював програмний стоп-лос бота (відсоток від входу)", "bot_tp_trail": "Програмний трейлінг тейк-профіт бота: відкат від піку", "pilot_target": "Ціна дійшла до цілі автопілота на графіку", "exh_exit": "Після сплеску «Виснаження» в бік угоди ціна відкотилась від вершини — прибуток зафіксовано", "ai_trail_exit": "Ціна відкотилась від піку угоди на відстань трейлу ШІ (не гірше беззбитку)", "ai_lock_exit": "Після піку угоди ціна відкотилась до зафіксованої частки прибутку", "ai_exit": "ШІ побачив зворотні процеси: кілька незалежних свідчень проти угоди", "ai_pro_exit": "Стоп / ціль плану, розворот 15m / 1h, віддача прибутку або часовий стоп", "qm_time": "Угода Quasimodo не дала ≥ 0.5R за відведену кількість свічок", "spring_fired_exit": "Пружина монети вистрілила після входу", "sbr_exit": "Після входу з’явився протилежний сигнал VSV-SBR", "sbr_trail_exit": "Після протилежного сигналу SBR ціна не продовжила угоду — спрацював трейл від ціни сигналу", "opposite_ob_exit": "З’явився новий протилежний Order Block (новіший за той, що був на вході)", "forecast_1h_exit": "Прогноз 1H розвернувся проти угоди", "forecast_4h_exit": "Прогноз 4H розвернувся проти угоди", "forecast_1h_confluence": "Прогноз 1H проти угоди і структура молодшого TF розвернулась", "decision_exit": "Decision Center рекомендує протилежний напрямок", "signal_exit_and": "Усі увімкнені вердикти виходу одночасно проти угоди", "mm_flat_exit": "VSV LiQ втратив напрямок (⚖ рівновага)", "mm_against_exit": "VSV LiQ розвернувся проти угоди", "mm_below_min": "Сила VSV впала нижче порога утримання", "fuel_flipped": "VSV розвернувся в протилежний бік", "fuel_faded": "VSV втратив напрямок", "potential_reached": "Потенціал руху вичерпано", "wait_verdict": "Сеанс перейшов у WAIT", "btc_flip": "Банер ₿ BTCUSDT розвернувся проти угоди", "auto_gate_wait": "Auto-gate перейшов у WAIT (немає узгодження таймфреймів)", "htf_flip": "Тренд старшого таймфрейму розвернувся проти угоди", "reverse_smc": "Структура SMC розвернулась (CHoCH проти угоди)", "ctr_reversal_after_peak": "Розворот циклу CTR після піку угоди з підтвердженням", "reverse_signal": "Прийшов протилежний сигнал входу — угоду закрито для реверсу", "reverse_via_queue2": "Протилежний сигнал пройшов чергу — угоду закрито для реверсу", "mirror_close": "Бот закрив свою угоду — копію закрито так само", "external_close": "Позицію закрито поза ботом (на біржі)"};
  // 🎯 «Досягнення вершини»: частка піку угоди, взята на виході (результат ÷ пік).
  function ppPeakShare(c) {
    if (!c || c.reason !== "exh_exit") return null;
    var pk = Number(c.peak_pnl_pct), fin = Number(c.pnl_pct);
    if (!isFinite(pk) || !isFinite(fin)) return null;
    if (fin > pk) pk = fin;
    if (!(pk > 0)) return null;
    return Math.max(0, Math.min(100, Math.round(fin / pk * 100)));
  }
  // 15.12: «Manual SL» — лише ручний стоп; бот / трейл / беззбиток — своїми словами
  // (sl_kind закритого запису — те саме правило, що в боті: trade_manager.sl_kind_of).
  var PP_SL_KIND = {"user": "Manual SL (ручний)", "auto": "Стоп-лос бота", "trail": "Трейлінг-стоп бота", "be": "Беззбиток після TP-1"};
  var PP_TP_SRC = {"auto": "TP-2 бота", "user": "Manual TP-2 (ручний)"};
  function ppReasonText(c) {
    if (c.partial) return "TP-1 · частина " + (Number(c.part_pct) || 50) + "% · угода відкрита";
    if (c.reason === "manual_sl" && PP_SL_KIND[c.sl_kind]) return PP_SL_KIND[c.sl_kind];
    if (c.reason === "manual_tp" && PP_TP_SRC[c.tp_src]) return PP_TP_SRC[c.tp_src];
    var bn = /^bos_(\d+)_partial$/.exec(String(c.reason || ""));
    if (bn) return "Частковий вихід BOS-" + bn[1];
    return PP_REASON[c.reason] || c.reason || "—";
  }
  // ✂️ 15.12: позначка часткових виходів у рядку угоди (TP-1 50% …)
  function ppPartsMark(c) {
    var n = Number(c.parts_n || 0); if (!n) return "";
    var tip = (c.parts || []).map(function (p) { return "✂️ " + (Number(p.pct) || 0) + "% · " + fmtPrice(p.px) + (p.net_usd != null ? " · " + ppUsd(p.net_usd) : ""); }).join("\n");
    return ' <span class="pp-parts" title="' + esc("Часткові виходи:\n" + tip) + '">✂️' + n + "</span>";
  }
  // 28.12: що САМЕ спрацювало — опис сервера (вердикт ШІ, TF сигналу…), інакше довідник
  function ppReasonTip(c) {
    if (c.partial) return "";
    var d = String(c.reason_detail || "").trim();
    if (!d || d === c.reason) d = PP_REASON_DETAIL[c.reason] || "";
    return d;
  }
  function ppReason(c) {
    var tip = ppReasonTip(c);
    var t = '<span class="pp-rsn"' + (tip ? ' title="' + esc(tip) + '"' : "") + ">" + esc(ppReasonText(c)) + "</span>" + ppPartsMark(c), v = ppPeakShare(c);
    if (v == null) return t;
    var pk = Math.max(Number(c.peak_pnl_pct), Number(c.pnl_pct)), give = Math.max(0, pk - Number(c.pnl_pct));
    return t + ' <b class="pp-share ' + (v >= 80 ? "hi" : v >= 50 ? "mid" : "lo") + '" title="Capture: зафіксовано ' + v + '% від MFE угоди">' + v + "%</b>"
      + (give > 0 ? ' <span class="muted">−' + give.toFixed(2) + "%</span>" : "");
  }
  function ppRenderClosed(d) {
    var rows = (d.closed_parts || []).concat(d.closed || []).sort(function (x, y) { return (y.closed_at || 0) - (x.closed_at || 0); }), tb = $("#pp-closed tbody"); $("#pp-closed-n").textContent = rows.length;
    var bk = PP.book === "real" ? "real" : "paper";
    var own = !IW.isAdmin && (bk === "real" ? !!(UT.d && UT.d.has_key) : PP.src === "own"), thd = $("#pp-closed-act"), clr = $("#pp-closed-clear");
    if (thd) thd.style.display = own ? "" : "none";
    if (clr) { clr.style.display = own && rows.length ? "" : "none"; clr.setAttribute("data-utbook", bk); }
    if (!rows.length) { vsvPreserveScroll(tb, function () { tb.innerHTML = '<tr><td colspan="' + (own ? 9 : 8) + '" class="muted">Закритих угод немає</td></tr>'; ppFitTradeTable("pp-closed-body"); }); return; }
    vsvPreserveScroll(tb, function () {
    tb.innerHTML = rows.map(function (c) {
      var pc = Number(c.pnl_pct || 0), t = new Date((c.closed_at || 0) * 1000), p2 = function (n) { return String(n).padStart(2, "0"); };
      return '<tr' + (c.partial ? ' class="pp-row-part"' : "") + ' data-chart-symbol="' + esc(c.symbol || "") + '" data-closed-trade="1" data-trade-side="' + esc(c.side || "") + '"><td><span class="dt-d">' + p2(t.getDate()) + "." + p2(t.getMonth() + 1) + "</span> <span class=\"dt-t\">" + p2(t.getHours()) + ":" + p2(t.getMinutes()) + "</span></td>" +
        ppCoinCell(c) + '<td class="trade-side-cell">' + tradeSideHtml(c.side) + "</td>" +
        '<td class="r">' + fmtPrice(c.entry_price) + '</td><td class="r">' + fmtPrice(c.exit_price) + "</td>" +
        '<td class="r ' + ppCls(c.net_usd != null ? c.net_usd : pc) + '">' + ppPnlCols(pc, c.net_usd) + "</td>" +
        ppPeak(c) +
        '<td style="font-family:var(--font)">' + ppReason(c) + "</td>" +
        (own ? '<td class="r">' + (c.partial ? "" : '<button type="button" class="tglink-btn tr-del ut-act" data-utdelc="' + esc(c.symbol || "") + '" data-utbook="' + bk + '" data-utc="' + esc(String(c.closed_at || "")) + '" title="Видалити запис" aria-label="Видалити запис">' + uiIcon("i-x") + '</button>') + "</td>" : "") + "</tr>";
    }).join("");
    ppFitTradeTable("pp-closed-body");
    });
  }
  function ppClosedApply() { var on = false; try { on = localStorage.getItem(PP_CL) === "1"; } catch (e) {} $("#pp-closed-body").style.display = on ? "" : "none"; $("#pp-closed-head").setAttribute("aria-expanded", on ? "true" : "false"); ppFitTradeTable("pp-closed-body"); }
  function loadPaper() {
    var card = $("#pp-card"); ppHeadPaint();
    var src = ppSrc();
    if (!card || PP.busy || !src) { if (card && !src) card.style.display = "none"; return Promise.resolve(null); }
    var r = ppRange(PP.period); if (!r) return Promise.resolve(null);
    var qa = [], book = PP.book;
    if (r.from != null) qa.push("from=" + r.from, "to=" + r.to);
    if (src === "own") qa.push("own=1");
    if (book === "real") qa.push("book=real");
    var xc = ppXcat(book); if (xc.length) qa.push("xcat=" + encodeURIComponent(xc.join(",")));
    var q = qa.length ? "?" + qa.join("&") : "";
    PP.busy = true;
    return api("/api/info/paper" + q).then(function (d) {
      if (book !== PP.book || (book !== "real" && src !== PP.src)) return d;   // книгу / джерело перемкнули під час запиту
      if (!d || !d.ok) {
        if (book === "real") { card.style.display = ""; var kp = $("#pp-kpis"); if (kp) kp.innerHTML = '<div class="pp-empty">' + esc((d && d.reason) || "Реальний рахунок недоступний") + "</div>"; return d; }
        card.style.display = "none"; return d;
      }
      if (book !== "real") PP.paperN = (d.positions || []).length;
      card.style.display = ""; var cs = (d.closed || []).length + "|" + ((d.closed || [])[0] || {}).closed_at;
      if (cs !== PP.closedSig) { PP.closedSig = cs; PP.daysAt = 0; }
      PP.last = d; PP.label = r.label; ppSync(); ppClosedApply(); ppCatsPaint(d); $("#pp-note").textContent = r.label;
      var sa = d.account || {}; $("#pp-inline").innerHTML = book === "real" ? ppInlineRealHTML(sa) : ppInlineHTML(sa); ppRenderKpis(d, r.label); ppRenderRecon(d); ppRenderOpen(d); ppRenderClosed(d);
      if ($("#ut-tabs")) utTabsPaint();
      return d;
    }).catch(function () { return null; }).then(function (result) { PP.busy = false; if (PP.again) { PP.again = false; loadPaper(); } return result; });
  }
  /* 🏷 28.12: фільтр P&L за видами угод — картинка виду + тумблер «враховувати».
     Види — лише ті, що є в обраному періоді (сервер: cats); вимкнені —
     ?xcat=…, сервер рахує картки, закриті й відкриті без них. Вибір — на книгу. */
  /* 28.12 (друга правка): вибір живе лише в памʼяті сторінки — на кожному
     відкритті сайту всі види увімкнені; старий збережений вибір стираємо. */
  var PP_XCAT = {};
  try { localStorage.removeItem("vsv_pp_xcat"); } catch (e) {}
  function ppXcat(book) { var v = PP_XCAT[book || "paper"]; return Array.isArray(v) ? v.slice(0, 40) : []; }
  function ppXcatSet(book, list) { PP_XCAT[book || "paper"] = (list || []).filter(function (x) { return typeof x === "string" && x; }); }
  /* 28.12: з якої Пружини відкрив ШІ — WL (🌀 WATCHLIST) / SCAN (🔭 скан біржі). */
  function ppAiSrcTag(src) {
    if (src === "wl") return '<span class="pp-src-tag s-wl" title="ШІ · Пружина WATCHLIST">WL</span>';
    if (src === "scan") return '<span class="pp-src-tag s-scan" title="ШІ · Пружина — скан біржі">SCAN</span>';
    return "";
  }
  function ppCatIcon(c) {
    if (c.key === "ai_wl" || c.key === "ai_scan") return signalIconHtml("ai") + ppAiSrcTag(c.key.slice(3)); var h = c.sample ? signalIconHtml(c.sample) : ""; return h || '<span class="signal-ic">' + uiIcon("i-qm-signal", "signal-ic-svg") + "</span>"; }
  function ppCatsPaint(d) {
    var el = $("#pp-cats"); if (!el) return;
    var cats = (d && d.cats) || [], off = ppXcat(PP.book);
    if (!cats.length) { el.style.display = "none"; el.innerHTML = ""; return; }
    var known = {}; cats.forEach(function (c) { known[c.key] = 1; });
    var offK = off.filter(function (k) { return known[k]; });
    var html = '<span class="pp-cats-l">Види угод</span>' + cats.map(function (c) {
      var on = offK.indexOf(c.key) < 0;
      var tip = (c.label || c.key) + " · закритих " + (c.n || 0) + (c.open ? " · відкритих " + c.open : "") + " · " + (on ? "враховується — клік: без цього виду" : "вимкнено — клік: врахувати");
      return '<button type="button" class="pp-cat' + (on ? " on" : "") + '" data-ppcat="' + esc(c.key) + '" title="' + esc(tip) + '" aria-pressed="' + (on ? "true" : "false") + '">' + ppCatIcon(c) + '<span class="pp-cat-n">' + (c.n || 0) + "</span>" + '<i class="pp-cat-sw" aria-hidden="true"></i></button>';
    }).join("");
    if (offK.length) html += '<button type="button" class="pp-cat-all" data-ppcatall="1" title="Врахувати всі види угод">Усі</button>';
    el.innerHTML = html; el.style.display = "";
  }
  function ppCatToggle(k) {
    var list = ppXcat(PP.book), i = list.indexOf(k);
    if (i >= 0) list.splice(i, 1); else list.push(k);
    ppXcatSet(PP.book, list);
    if (PP.last) ppCatsPaint(PP.last);
    if (PP.busy) PP.again = true; else loadPaper();
  }
  document.addEventListener("click", function (e) {
    if (!e.target.closest) return;
    var b = e.target.closest("[data-ppcat]");
    if (b) { ppCatToggle(b.getAttribute("data-ppcat")); return; }
    if (e.target.closest("[data-ppcatall]")) { ppXcatSet(PP.book, []); if (PP.last) ppCatsPaint(PP.last); if (PP.busy) PP.again = true; else loadPaper(); }
  });
  function ppRerender() { if (PP.last) { ppSync(); ppRenderKpis(PP.last, PP.label || ""); ppRenderRecon(PP.last); ppRenderOpen(PP.last); ppRenderClosed(PP.last); } }
  function ppOpenCal(inp) {
    var go = function () { tcalOpen(inp, PP.days, function (ymd) { PP.period[inp.dataset.k] = ymd; ppSave(); loadPaper(); }, PP.shown); };
    if (Date.now() - PP.daysAt < 10000) { go(); return; }
    var dq = [];
    if (ppSrc() === "own") dq.push("own=1");
    if (PP.book === "real") dq.push("book=real");
    api("/api/info/paper/days" + (dq.length ? "?" + dq.join("&") : "")).then(function (j) { if (j && j.ok) { PP.days = tcalBucket(j.items); PP.daysAt = Date.now(); } go(); }, go);
  }
  document.addEventListener("click", function (e) {
    if (!e.target.closest) return;
    var b = e.target.closest("#pp-period button[data-p]");
    if (b) { var P = PP.period, today = tcalYmd(new Date()); P.mode = b.getAttribute("data-p"); var bt = ppPeriodBoot(); if (P.mode === "day" && !P.day) P.day = bt.day; if (P.mode === "range") { if (!P.from) P.from = bt.from; if (!P.to) P.to = bt.to; } ppSave(); ppSync(); loadPaper(); return; }
    var di = e.target.closest(".pp-dateinp"); if (di) { ppOpenCal(di); return; }
    var ps = e.target.closest("[data-ppsrc]");
    if (ps) { PP.src = ps.getAttribute("data-ppsrc"); try { localStorage.setItem(PP_SRC, PP.src); } catch (x) {}
      PP.last = null; PP.closedSig = ""; PP.daysAt = 0; PP.busy = false; ppHeadPaint(); loadPaper(); return; }
    if (e.target.closest("#pp-amt")) { PP.shown = !PP.shown; try { localStorage.setItem(PP_AMT, PP.shown ? "1" : "0"); } catch (x) {} ppRerender(); return; }
    if (e.target.closest("#pp-closed-head") && !e.target.closest("[data-utclear],#pp-msg")) { var on = false; try { on = localStorage.getItem(PP_CL) === "1"; } catch (x) {} try { localStorage.setItem(PP_CL, on ? "0" : "1"); } catch (x) {} ppClosedApply(); }
  });
  setInterval(function () { document.querySelectorAll(".pp-timer[data-since]").forEach(function (el) { var t = Number(el.getAttribute("data-since")); if (t > 0) el.textContent = ppTimer(t); }); }, 1000);

  // 🛰 VSV SIGNALS (вимога 24.11): монети ОБОХ Пружин з найвищим VSV Score —
  // radar волатильності; 25.11 — ЙМОВІРНИЙ напрямок з фактичною точністю.
  var REC = { f: "all", grade: "all", rows: [], meta: {}, anOpen: {}, an: {} };
  var REC_F = ["all", "charged", "impulse", "ai"], REC_GRADES = ["A", "B", "C", "all"];
  try {
    var _rf = localStorage.getItem("vsv_rec_f"); if (REC_F.indexOf(_rf) >= 0) REC.f = _rf;
    var _rg = localStorage.getItem("vsv_rec_grade"); if (REC_GRADES.indexOf(_rg) >= 0) REC.grade = _rg;
  } catch (e) {}
  // ⚠️ НЕ перекладати тут (вимога 01.12): у DOM іде ЛИШЕ український вихідний текст,
  // переклад робить спостерігач i18n — він памʼятає джерело і перекладає заново на
  // КОЖНІЙ зміні мови. Готовий переклад у DOM ставав «джерелом» і після зміни мови
  // лишався старою мовою (англ./рос. рядки на українській сторінці).
  function recT(s) { return s; }
  function recPass(r, f) { return f === "all" || (f === "impulse" ? !!r.impulse : f === "ai" ? !!r.ai_ready : !r.impulse); }
  function recGradePass(r, grade) { return grade === "all" || String(r.grade || "C").toUpperCase() === grade; }
  var REC_PART_UA = { charge: "заряд", squeeze: "стиснення", volat: "низька волатильність", volume: "висихання обсягу", ai: "VSV·AI" };
  var REC_PART_W = { charge: 45, squeeze: 15, volat: 15, volume: 10, ai: 15 };
  function recScoreCol(v) { return v >= 80 ? "#00e676" : v >= 65 ? "#facc15" : "#94a3b8"; }
  function recScoreCell(r) {
    var v = Number(r.score);
    if (!isFinite(v)) return '<span class="muted">—</span>';
    var p = r.parts || {}, tip = ["VSV Score " + v.toFixed(0) + " · " + recT("клас") + " " + (r.grade || "") + " (" + recT(r.grade_ua || "") + " " + recT("готовність") + ")"];
    Object.keys(REC_PART_W).forEach(function (k) { if (p[k] != null) tip.push(recT(REC_PART_UA[k]) + " " + Number(p[k]).toFixed(0) + "% × " + REC_PART_W[k] + "%"); });
    var c = recScoreCol(v), score = Math.max(0, Math.min(100, v)).toFixed(0), grade = String(r.grade || "C").toUpperCase();
    return '<span class="rec-score g-' + esc(grade) + '" style="--score:' + score + ';--score-color:' + c + '" title="' + esc(tip.join("\n")) + '"><span class="rec-score-ring" role="img" aria-label="VSV Score ' + score + '"><i></i><b>' + v.toFixed(0) + '</b></span><span class="rec-grade g-' + esc(grade) + '">' + esc(grade) + '</span><span class="rec-score-spark" aria-hidden="true"><i></i><i></i><i></i></span></span>';
  }
  function recChargeCell(r) {
    var c = Number(r.charge); if (!isFinite(c)) return '<span class="muted">—</span>';
    var ci = Number(r.charge_in), d = isFinite(ci) ? c - ci : null;
    var dh = d != null && Math.abs(d) >= 0.5 ? ' <small class="' + (d > 0 ? "rec-up" : "rec-dn") + '">' + (d > 0 ? "+" : "−") + Math.abs(d).toFixed(0) + "</small>" : "";
    var tip = recT("Енергія стиснення «Пружини»") + (d != null ? " · " + recT("при потраплянні в список") + " " + ci.toFixed(0) : "");
    return '<span class="rec-chg" title="' + esc(tip) + '"><b style="color:' + exhColor(c) + '">' + c.toFixed(0) + "</b>" + dh + "</span>";
  }
  function recSqCell(r) {
    var n = Number(r.squeeze_bars);
    if (!isFinite(n) || n <= 0) return '<span class="muted" title="' + esc(recT("Зараз не в TTM squeeze")) + '">—</span>';
    var tip = recT("Смуги Боллінджера всередині каналу Кельтнера " + n + " год поспіль");
    return '<span class="' + (n >= 12 ? "rec-good" : "") + '" title="' + esc(tip) + '">' + n + " " + recT("год") + "</span>";
  }
  function recVolatCell(r) {
    var a = Number(r.atr_rank); if (!isFinite(a)) return '<span class="muted">—</span>';
    var tip = recT("Поточний ATR вищий за " + a.toFixed(0) + "% власної історії");
    return '<span class="' + (a <= 25 ? "rec-good" : a >= 75 ? "rec-hot" : "") + '" title="' + esc(tip) + '">ATR p' + a.toFixed(0) + "</span>";
  }
  function recVolCell(r) {
    var v = Number(r.vol_ratio); if (!isFinite(v)) return '<span class="muted">—</span>';
    var cls = v <= 0.75 ? "rec-good" : v >= 1.5 ? "rec-hot" : "", t = v <= 0.75 ? "обсяг висихає — ліквідність накопичується" : v >= 1.5 ? "обсяг вище середнього — учасники вже активні" : "обсяг близький до середнього";
    return '<span class="' + cls + '" title="' + esc(recT(t)) + '">×' + v.toFixed(2) + "</span>";
  }
  function recAmpCell(r) {
    var a = Number(r.amp_pct), b = Number(r.box_pct);
    if (!isFinite(a)) return isFinite(b) ? '<span title="' + esc(recT("Ширина 24-год діапазону")) + '">±' + b.toFixed(2) + "%</span>" : '<span class="muted">—</span>';
    var tip = recT("Measured move у будь-який бік") + (isFinite(b) ? " · " + recT("діапазон 24 год") + " " + b.toFixed(2) + "%" : "");
    return '<span title="' + esc(tip) + '">±' + a.toFixed(2) + "%</span>";
  }
  function recNoteHtml(txt) {
    return esc(txt)
      .replace(/🤖/g, function () { return vsvBrandImg("ai-brand rec-note-ic"); })
      .replace(/💥/g, '<img class="rec-note-ic" src="img/forecast-mark.svg" alt="Breakout">');
  }
  function recPhaseIcon(kind) {
    var body = kind === "impulse" || kind === "imp"
      ? '<path d="M3 17 9 11l4 3 8-9"/><path d="M15 5h6v6"/>'
      : kind === "charged" || kind === "sq"
        ? '<path d="M3 12h5m-2-2 2 2-2 2M21 12h-5m2-2-2 2 2 2M10 5v14M14 5v14"/>'
        : '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>';
    return '<svg class="vsv-phase-ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + body + '</svg>';
  }
  function recPhaseCell(r) {
    var ph = r.impulse ? ["imp", "Імпульс", "impulse"] : Number(r.charge) >= 65 ? ["sq", "Стиснення", "charged"] : ["acc", "Накопичення", "acc"];
    var notes = (r.notes || []).filter(function (x) { return x && x.indexOf("💥") !== 0; });
    var txt = notes.map(function (note) {
      return note.split(" · ").map(function (part) { return recT(part); }).join(" · ");
    }).join(" · ");
    return '<span class="rec-ph"><span class="rec-phase ' + ph[0] + '">' + recPhaseIcon(ph[2]) + '<span>' + esc(recT(ph[1])) + '</span></span><span class="rec-note" title="' + esc(txt) + '">' + recNoteHtml(txt) + "</span></span>";
  }
  // 🧭 Ймовірний напрямок (25.11): зведення доказів бота + впевненість моделі +
  // фактична точність журналу перевірки; 🔄 — напрямок нещодавно розвернувся.
  function recAccCol(a) { return a >= 60 ? "#00e676" : a >= 50 ? "#facc15" : "#ff4d5e"; }
  var IW_TITLE_USER = "";
  function setDocTitle() {
    if (!IW_TITLE_USER) return;
    var tr = (window.VSV_I18N && VSV_I18N.translate) ? VSV_I18N.translate : function (x) { return x; };
    document.title = IW_TITLE_USER + " - " + tr("Мій термінал");
  }
  document.addEventListener("vsv:language", setDocTitle);
  document.addEventListener("vsv:language", function () { try { if (IW.prim && IW.prim._req) IW.prim._req(); } catch (e) {} });
  function recDirCell(r) {
    var h = r.hint;
    if (!h) return '<span class="muted" title="' + esc(recT("Напрямок ще не порахований")) + '">—</span>';
    var tip = [], parts = h.parts || [];
    parts.forEach(function (e) {
      var s = Number(e.s) || 0;
      tip.push(recT(e.label) + ": " + recT(e.txt) + " (" + (s > 0 ? "▲ " : s < 0 ? "▼ " : "· ") + Math.abs(s * 100).toFixed(0) + "%, " + recT("вага") + " " + Math.round((Number(e.w) || 0) * 100) + "%)");
    });
    if (h.why) tip.push("→ " + recT(h.why));
    tip.push(recT("Оцінка напрямку оновлюється з новими ринковими даними. Хибний пробій, збір ліквідності, зміна order flow або імпульс BTC можуть скасувати поточний сценарій. Це ймовірнісна оцінка, а не гарантія чи рекомендація до входу; підтверджуйте власною структурою ринку та ризик-менеджментом."));
    var fl = h.flip ? '<small class="rec-flip" title="' + esc(recT("Напрямок розвернувся") + " " + locHM(h.flip.t)) + '">🔄 ' + recT("був") + " " + esc(h.flip.prev) + " · " + (h.flip.ago_min < 60 ? h.flip.ago_min + " " + recT("хв") : Math.floor(h.flip.ago_min / 60) + " " + recT("год")) + "</small>" : "";
    if (!h.side) return '<span class="rec-dir" title="' + esc(tip.join("\n")) + '"><span class="rec-dir-n">' + recT("⚖ не визначено") + '</span>' + fl + "</span>";
    var L = h.side === "LONG", a = h.acc || {}, acc;
    if (a.acc != null) {
      tip.push(recT("Точність") + ": " + a.acc + "% " + recT("із") + " " + a.n + " " + recT("перевірених") + (a.scope === "bucket" ? " (" + recT("впевненість") + " " + a.range + "%)" : " (" + recT("усі рядки") + ")") + " · 50% = " + recT("випадкове вгадування"));
      acc = '<small class="rec-acc">' + recT("точність") + ' <b style="color:' + recAccCol(Number(a.acc)) + '">' + Number(a.acc).toFixed(0) + "%</b> · " + a.n + "</small>";
    } else {
      tip.push(recT("Точність: збираємо статистику") + " — " + recT("перевірено") + " " + (a.n || 0) + " " + recT("з") + " " + (a.need || 20) + " " + recT("потрібних"));
      acc = '<small class="rec-acc muted">' + recT("точність: збираємо") + " " + (a.n || 0) + "/" + (a.need || 20) + "</small>";
    }
    return '<span class="rec-dir" title="' + esc(tip.join("\n")) + '"><span class="rec-dir-s ' + (L ? "l" : "s") + '">' + (L ? "▲ LONG" : "▼ SHORT") + ' <small title="' + esc(recT("Впевненість моделі")) + '">~' + Number(h.prob).toFixed(0) + "%</small></span>" + acc + fl + "</span>";
  }
  function recRow(r) {
    var ex = String(r.ex || (r.src === "scan" ? "binance" : "bybit")).toLowerCase();
    var exName = ex === "binance" ? "Binance" : "Bybit";
    var exTitle = esc(exName + " · " + recT(r.src === "scan" ? "скан біржі" : "WATCHLIST бота"));
    var inWl = (IW.wl || []).indexOf(String(r.symbol || "").toUpperCase()) >= 0;
    var icon = '<span class="rec-coin' + (inWl ? " in-wl" : "") + '" data-wladd="' + esc(r.symbol) + '" role="button" tabindex="0" title="' + esc(inWl ? "Уже у вашому WATCHLIST" : "Клік — додати до вашого WATCHLIST") + '">' + coinIcon(r.symbol) + '<span class="rec-ex" title="' + exTitle + '">' + (SPB_ICON[ex] || "") + "</span></span>";
    var nb = r.bybit === false ? ' <span class="rec-nb" title="' + esc(recT("Інструмент не торгується на Bybit")) + '">⚠</span>' : "";
    var aiCell = '<span class="rec-ai-slot">' + (r.ai_ready ? '<span class="rec-ai on" title="' + esc(recT("VSV·AI бачить сформований сетап") + (r.ai_scenario ? " · " + recT(r.ai_scenario) : "")) + '">' + AI_BRAND + "<b>" + recT("СЕТАП") + "</b></span>" : "") + "</span>";
    return '<tr class="rec-row' + (r.impulse ? " imp" : "") + (r.ai_ready ? " ai-pick" : "") + '" data-sym="' + esc(r.symbol) + '"><td class="sym"><span class="rec-symw">' + icon + '<span class="rec-sym">' + tvSym(r.symbol) + nb + "</span>" + aiCell + recSetBtn(r) + recAnBtn(r) + "</span></td><td>" + recDirCell(r) + "</td>" +
      '<td class="r">' + recScoreCell(r) + '</td><td class="r">' + recChargeCell(r) + '</td><td class="r">' + recSqCell(r) + '</td><td class="r">' + recVolatCell(r) +
      '</td><td class="r">' + recVolCell(r) + '</td><td class="r">' + recAmpCell(r) + "</td><td>" + recPhaseCell(r) + "</td></tr>";
  }

  // 🧠 VSV·AI · АНАЛІЗ МОНЕТИ (вимога 30.11): розгорнутий аналіз під рядком
  // VSV SIGNALS. Рахує бот (detection/vsv_analysis) і перераховує, поки монета
  // в таблиці; сторінка лише показує і дочитує свіже (позначка `an_t` рядка).
  function recAnBtn(r) {
    var on = !!REC.anOpen[r.symbol];
    return '<button type="button" class="rec-an-btn' + (on ? " on" : "") + '" data-an="' + esc(r.symbol) + '" aria-expanded="' + (on ? "true" : "false") + '" title="' + esc(recT("Аналіз VSV·AI: показники, сценарії LONG / SHORT, що підтвердить рух")) + '">🧠</button>';
  }
  /* 🪟 Аналіз — у ВІКНІ поверх сторінки (вимога 01.12): прочитав — закрив
     (✕, Esc або клік поза вікном). Відкрите вікно оновлюється разом із
     аналізом бота (`an_t` рядка). */
  function recAnModal() {
    var m = document.getElementById("rec-an-modal");
    if (m) return m;
    m = document.createElement("div");
    m.id = "rec-an-modal"; m.className = "rec-an-ovl"; m.hidden = true;
    m.innerHTML = '<div class="rec-an-dlg" role="dialog" aria-modal="true"><button type="button" class="rec-an-x" title="' + esc(recT("Закрити")) + '" aria-label="' + esc(recT("Закрити")) + '">✕</button><div class="rec-an-body"></div></div>';
    m.addEventListener("click", function (e) {
      if (e.target === m || (e.target.closest && e.target.closest(".rec-an-x"))) recAnClose();
    });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape" && !m.hidden) recAnClose(); });
    document.body.appendChild(m);
    return m;
  }
  function recAnPaint(sym) {
    var m = document.getElementById("rec-an-modal");
    if (!m || m.hidden || m.dataset.sym !== sym) return;
    var body = m.querySelector(".rec-an-body");
    vsvPreserveScroll(body, function () { body.innerHTML = recAnHTML(sym); });
  }
  function recAnClose() {
    var m = document.getElementById("rec-an-modal");
    if (m) { m.hidden = true; m.dataset.sym = ""; }
    REC.anOpen = {};
    document.body.classList.remove("rec-an-lock");
    recRender();
  }
  function recAnToggle(sym) {
    var m = recAnModal();
    REC.anOpen = {}; REC.anOpen[sym] = true;
    m.dataset.sym = sym; m.hidden = false;
    document.body.classList.add("rec-an-lock");
    recAnPaint(sym);
    m.querySelector(".rec-an-dlg").scrollTop = 0;
    recRender();
    recAnLoad(sym);
  }
  function recAnLoad(sym) {
    var c = REC.an[sym] || (REC.an[sym] = {});
    if (c.busy) return;
    c.busy = true;
    api("/api/info/vsv-analysis?symbol=" + encodeURIComponent(sym)).then(function (d) {
      c.d = d && d.ok ? d : null; c.err = d && !d.ok ? (d.error || "error") : null; c.at = Date.now();
    }).catch(function () { c.err = "net"; c.at = Date.now(); }).then(function () {
      c.busy = false;
      recAnPaint(sym);
    });
  }
  function recAnRefresh() {
    Object.keys(REC.anOpen).forEach(function (sym) {
      var c = REC.an[sym] || {}, row = (REC.rows || []).filter(function (r) { return r.symbol === sym; })[0];
      var srv = row && row.an_t ? Number(row.an_t) : 0, have = c.d ? Number(c.d.updated) || 0 : 0;
      if (!c.at || (srv && srv > have) || Date.now() - c.at > 60000) recAnLoad(sym);
    });
  }
  function recAnTone(t) { return t === "up" ? "up" : t === "dn" ? "dn" : "mid"; }
  function recAnUl(list) {
    return list && list.length ? "<ul>" + list.map(function (x) { return "<li>" + esc(x) + "</li>"; }).join("") + "</ul>" : "";
  }
  function recAnHTML(sym) {
    var c = REC.an[sym] || {};
    if (!c.d) return '<div class="rec-an muted">' + esc(c.err ? (c.err === "not_in_table" ? "Монети вже немає в таблиці VSV SIGNALS" : "Аналіз тимчасово недоступний") : "⏳ Аналіз готується…") + "</div>";
    var d = c.d, a = d.analysis || {}, rg = a.regime || {}, pr = a.prob || {}, cn = a.conclusion || {}, h = [];
    h.push('<div class="rec-an"><div class="rec-an-head"><b>🧠 ' + esc("Аналіз показників і прогноз руху ціни") + "</b> <span class=\"rec-an-sym\">" + esc(sym) + "</span>");
    h.push('<span class="rec-an-meta"><span>' + esc("оновлено") + "</span> <b>" + locHM(d.updated) + "</b> · <span>" + esc("оновлень") + "</span> <b>" + (d.n || 0) + "</b> · <span>" + esc("у таблиці з") + "</span> <b>" + locHM(d.first) + "</b></span></div>");
    var sp = a.summary_parts;
    h.push('<p class="rec-an-sum">' + (sp && sp.length ? sp.map(function (x, i) { return "<span>" + esc(x) + "</span>" + (i < sp.length - 2 ? ", " : i === sp.length - 2 ? " — " : ""); }).join("") : esc(a.summary || "")) + "</p>");
    h.push('<div class="rec-an-grid"><section><h4>' + esc("1. Аналіз показників") + '</h4><table class="rec-an-tbl"><thead><tr><th>' + esc("Показник") + "</th><th>" + esc("Значення") + "</th><th>" + esc("Що це означає") + "</th></tr></thead><tbody>");
    (a.metrics || []).forEach(function (m) {
      h.push("<tr><td>" + esc(m.name) + '</td><td class="v ' + recAnTone(m.tone) + '">' + esc(m.value) + "</td><td>" + esc(m.meaning) + "</td></tr>");
    });
    h.push("</tbody></table></section>");
    h.push("<section><h4>" + esc("2. Що відбувається на ринку") + "</h4><p><b>" + esc(rg.title || "") + "</b></p><p>" + esc(rg.lead || "") + "</p>" + recAnUl(rg.bullets) + '<p class="rec-an-view">' + esc(rg.view || "") + "</p></section></div>");
    h.push("<section><h4>" + esc("3. Який напрямок виглядає більш імовірним?") + '</h4><div class="rec-an-sides">');
    (a.sides || []).forEach(function (sd) {
      var L = sd.side === "LONG";
      h.push('<div class="rec-an-side ' + (L ? "l" : "s") + (sd.lead ? " lead" : "") + '"><h5>' + (L ? "▲ " : "▼ ") + esc(sd.title) + "</h5>" + recAnUl(sd.bullets) + "</div>");
    });
    h.push("</div></section>");
    var bar = function (cls, label, p) { return '<div class="rec-an-bar ' + cls + '"><span>' + esc(label) + "</span><b>" + Math.round(Number(p) || 0) + '%</b><i><em style="width:' + Math.max(0, Math.min(100, Number(p) || 0)) + '%"></em></i></div>'; };
    h.push("<section><h4>" + esc("4. Оцінка сценаріїв") + '</h4><div class="rec-an-fc"><div class="rec-an-fc-h">' + esc("Попередня оцінка") + "</div>" +
      (Number(pr.short) >= Number(pr.long) ? bar("s", "SHORT / рух вниз", pr.short) + bar("l", "LONG / рух вгору", pr.long) : bar("l", "LONG / рух вгору", pr.long) + bar("s", "SHORT / рух вниз", pr.short)) +
      '<div class="rec-an-fc-n">' + esc(pr.note || "") + "</div></div>");
    h.push("<p><b>" + esc("Що очікувати далі") + "</b><br>" + esc(a.expect || "") + "</p>");
    if ((a.scenarios || []).length) {
      h.push('<details class="rec-an-kb"><summary><span>' + esc("📚 Сценарії з бази VSV·AI, що збіглися") + ' <small>' + a.scenarios.length + '</small></span><span class="acc-caret" aria-hidden="true"><svg><use href="#i-chevron"/></svg></span></summary>');
      a.scenarios.forEach(function (sc) {
        h.push('<div class="rec-an-sc"><b>' + esc(sc.title) + '</b> <small class="w">' + Math.round((Number(sc.w) || 0) * 100) + "%</small><br>" + esc(sc.text) +
          '<br><small>✓ ' + esc(sc.confirm) + (sc.cancel && sc.cancel !== "—" ? " · ✗ " + esc(sc.cancel) : "") + "</small></div>");
      });
      h.push("</details>");
    }
    h.push("</section><section><h4>" + esc("5. Що буде підтвердженням руху") + '</h4><table class="rec-an-tbl"><thead><tr><th>' + esc("Сигнал") + "</th><th>" + esc("Інтерпретація") + "</th></tr></thead><tbody>");
    (a.confirm || []).forEach(function (x) { h.push("<tr><td>" + esc(x.signal) + "</td><td>" + esc(x.meaning) + "</td></tr>"); });
    h.push("</tbody></table></section>");
    h.push('<section class="rec-an-concl"><h4>' + esc("Висновок") + "</h4><p><b>" + esc(cn.head || "") + "</b></p><p>" + esc("Зараз я б:") + "</p>" + recAnUl(cn.bullets) + (cn.acc ? '<p class="rec-an-acc">' + esc(cn.acc) + "</p>" : "") + "</section>");
    if ((d.history || []).length) {
      h.push('<details class="rec-an-hist"><summary><span>' + esc("🔁 Що змінилось між аналізами") + ' <small>' + d.history.length + '</small></span><span class="acc-caret" aria-hidden="true"><svg><use href="#i-chevron"/></svg></span></summary>');
      d.history.forEach(function (x) { h.push('<div><small>' + locHM(x.t) + "</small> " + recAnUl(x.ch) + "</div>"); });
      h.push("</details>");
    }
    h.push('<p class="rec-an-note">' + esc(a.note || "") + "</p></div>");
    return h.join("");
  }
  function recRender() {
    var rows = REC.rows || [], n = {}, gradeRows = rows.filter(function (r) { return recGradePass(r, REC.grade); });
    REC_F.forEach(function (f) { n[f] = gradeRows.filter(function (r) { return recPass(r, f); }).length; });
    var lbl = { all: "Усі", charged: "Стиснення", impulse: "Імпульс", ai: "VSV·AI" };
    document.querySelectorAll("#rec-tabs button[data-d]").forEach(function (b) {
      var d = b.getAttribute("data-d"), icon = d === "charged" || d === "impulse" ? recPhaseIcon(d) : "";
      b.innerHTML = icon + '<span>' + esc(recT(lbl[d])) + " (" + (n[d] || 0) + ")</span>";
      b.classList.toggle("on", d === REC.f);
    });
    var grade = $("#rec-grade"); if (grade && grade.value !== REC.grade) grade.value = REC.grade;
    var vis = gradeRows.filter(function (r) { return recPass(r, REC.f); }), tb = $("#rec-tbl tbody");
    var empty = !rows.length ? "Зараз немає монет у фазі стиснення — список оновиться, щойно «Пружина» зарядиться" : !gradeRows.length ? "У цій вкладці немає монет обраного класу" : "У цій вкладці зараз немає монет";
    if (tb) {
      var oldIcons = {};
      tb.querySelectorAll(".coin-ic[data-coin]").forEach(function (el) { oldIcons[el.getAttribute("data-coin")] = el; });
      vsvPreserveScroll(tb, function () {
        tb.innerHTML = vis.length ? vis.map(function (r) { return recRow(r); }).join("") : '<tr><td colspan="9" class="muted rec-empty">' + recT(empty) + "</td></tr>";
        keepCoinIcons(tb, oldIcons);
      });
    }
    var c = (REC.meta || {}).counts || {}, rn = $("#rec-note");
    var da = (REC.meta || {}).dir_acc || {};
    if (rn) rn.title = da.acc != null ? "Фактична точність напрямку: " + da.acc + "% (✅ " + da.win + " · ❌ " + da.loss + " · без руху " + (da.flat || 0) + " · перевіряється " + (da.open || 0) + ")" : "Точність напрямку: збираємо статистику (" + (da.n || 0) + "/" + (da.min_n || 20) + ")";
    if (rn) rn.textContent = (c.total > rows.length ? "топ " + rows.length + " з " + c.total + " · " : "") + (da.acc != null ? "🧭 точність " + Number(da.acc).toFixed(0) + "% · " : "") + new Date().toLocaleTimeString(window.VSV_I18N ? window.VSV_I18N.locale() : "uk-UA", { hour: "2-digit", minute: "2-digit" });
  }
  // ⚖ Банер «SMC Forecast» (вимога 11.11): куди накручено пружину — 🔭 скан біржі
  // і 🌀 WATCHLIST, у відсотках і з таймером «відколи тримається напрямок».
  var SPB = { skew: 0, side: {}, booted: false };
  // Локальні векторні знаки бірж; зовнішні запити під час роботи не потрібні.
  var SPB_ICON = {
    binance: '<img class="exchange-logo binance-logo" src="img/binance.svg" alt="" aria-hidden="true">',
    bybit: '<img class="exchange-logo bybit-logo" src="img/bybit.svg" alt="" aria-hidden="true">'
  };
  // ⏱ Перекидний таймер (спільний для обох банерів): кожна цифра — окрема плитка.
  function spbParts(since) {
    var s = since > 0 ? Math.max(0, Math.floor(Date.now() / 1000 - SPB.skew - since)) : 0, d = Math.floor(s / 86400);
    var p = function (n) { return String(n).padStart(2, "0"); };
    return { d: d ? String(d) : "", t: p(Math.floor(s % 86400 / 3600)) + p(Math.floor(s % 3600 / 60)) + p(s % 60) };
  }
  function spbFlipHTML(since) {
    var x = spbParts(since), h = "", i;
    var tile = function (ch) { return '<span class="fl"><b>' + ch + "</b></span>"; };
    if (x.d) { h += '<span class="fl-g fl-day">'; for (i = 0; i < x.d.length; i++) h += tile(x.d[i]); h += '<em>д</em></span>'; }
    for (i = 0; i < 6; i++) { if (i === 2 || i === 4) h += '<i class="fl-sep">:</i>'; if (i % 2 === 0) h += '<span class="fl-g">'; h += tile(x.t[i]); if (i % 2 === 1) h += "</span>"; }
    return h;
  }
  function spbFlipTick(el) {
    var t = Number(el.getAttribute("data-since")); if (!(t > 0)) return;
    var x = spbParts(t), digits = (x.d + x.t).split(""), tiles = el.querySelectorAll(".fl b");
    if (tiles.length !== digits.length) { el.innerHTML = spbFlipHTML(t); return; }
    for (var i = 0; i < digits.length; i++) {
      if (tiles[i].textContent === digits[i]) continue;
      tiles[i].textContent = digits[i];
      var f = tiles[i].parentNode; f.classList.remove("flip"); void f.offsetWidth; f.classList.add("flip");
    }
  }
  // ⚡ Напруженість пружини (вимога 18.11): середній заряд усіх монет 0-100,
  // пороги — стани Пружини (⏳ ≥45 · 🌀 ≥65). Рахує бот (`tension`).
  function spbTension(b) {
    var t = Number(b && b.tension);
    if (!b || b.tension == null || !isFinite(t)) return "";
    var lv = t >= 65 ? "hi" : t >= 45 ? "mid" : "lo";
    var n = Math.max(0, Math.min(100, Math.round(t)));
    return '<span class="spb-ready ' + lv + '" role="img" aria-label="Readiness ' + n + ' percent">' +
      '<span class="spb-ready-ring" style="--p:' + n + '"><b>' + n + '<i>%</i></b></span>' +
      '<small>READINESS</small></span>';
  }
  function spbSide(b) {
    var icon = SPB_ICON[b.ex] || "", head = '<div class="spb-h">' + icon + '<span class="spb-lab">' + esc(b.label) + "</span>";
    if (!b.ok) return spbStub(b.key, b.ex, b.label, "НЕМАЄ ДАНИХ");
    var dir = b.lean === "LONG" || b.lean === "SHORT", pl = Math.max(0, Math.min(100, Number(b.prob_long) || 50)), ps = 100 - pl;
    var st = b.lean === "LONG" ? ['<span class="spb-dot up"></span>LONG', "up"] : (b.lean === "SHORT" ? ['<span class="spb-dot dn"></span>SHORT', "dn"] : ["⚖ " + (b.enough ? "РІВНОВАГА" : "НАКОПИЧЕННЯ"), "flat"]);
    var tip = "▲ LONG " + pl.toFixed(1) + "% · ▼ SHORT " + ps.toFixed(1) + "%";
    // Ширина кольору відповідає відсотку напрямку; центральний колір — колір LONG/SHORT.
    var right = b.ex === "bybit", longCol = "#08775b", shortCol = "#a92b3c";
    var innerLong = b.lean === "LONG", innerCol = innerLong ? longCol : shortCol, outerCol = innerLong ? shortCol : longCol;
    var innerPct = innerLong ? pl : ps, boundary = right ? innerPct : 100 - innerPct;
    var a = Math.max(0, boundary - 1.5).toFixed(1), z = Math.min(100, boundary + 1.5).toFixed(1);
    var grad = right
      ? "linear-gradient(90deg," + innerCol + " 0%," + innerCol + " " + a + "%," + outerCol + " " + z + "%," + outerCol + " 100%)"
      : "linear-gradient(90deg," + outerCol + " 0%," + outerCol + " " + a + "%," + innerCol + " " + z + "%," + innerCol + " 100%)";
    var longLabel = '<em class="r' + (pl >= ps ? " win" : "") + '">' + Math.round(pl) + "% ▲</em>", shortLabel = '<em class="l' + (ps > pl ? " win" : "") + '">▼ ' + Math.round(ps) + "%</em>";
    if (!right) { longLabel = '<em class="l' + (pl >= ps ? " win" : "") + '">▲ ' + Math.round(pl) + "%</em>"; shortLabel = '<em class="r' + (ps > pl ? " win" : "") + '">' + Math.round(ps) + "% ▼</em>"; }
    var labels = innerLong ? (right ? longLabel + shortLabel : shortLabel + longLabel) : (right ? shortLabel + longLabel : longLabel + shortLabel);
    return head + '<span class="spb-grp">' + spbTension(b) + '<span class="spb-st ' + st[1] + '">' + st[0] + "</span></span></div>" +
      '<div class="spb-bar' + (dir ? "" : " mute") + '" title="' + esc(tip) + '" style="background:' + grad + '">' + labels + "</div>";
  }
  /* 22.12: заглушка сторони банера — та сама розмітка й висота, що в живої. */
  /* 29.12: сторона БЕЗ даних — РІВНО та сама розмітка, що жива (кільце
     READINESS, чип статусу, смуга 50/50 із підписами), лише приглушена.
     Ні «скелета», ні порожнього місця: обидві сторони виглядають однаково. */
  function spbStub(key, ex, label, txt) {
    ex = ex || (key === "wl" ? "bybit" : "binance");
    var right = ex === "bybit";
    var ring = '<span class="spb-ready lo spb-ready-na" role="img" aria-label="Readiness —"><span class="spb-ready-ring" style="--p:0"><b>—</b></span><small>READINESS</small></span>';
    var lab = esc(label || (right ? "Bybit" : "Binance"));
    var em = right ? '<em class="l">▼ —</em><em class="r">— ▲</em>' : '<em class="l">▲ —</em><em class="r">— ▼</em>';
    return '<div class="spb-h">' + (SPB_ICON[ex] || "") + '<span class="spb-lab">' + lab + "</span>" +
      '<span class="spb-grp">' + ring + '<span class="spb-st flat spb-st-na">⏳ ' + esc(txt) + "</span></span></div>" +
      '<div class="spb-bar mute spb-bar-na" aria-hidden="true">' + em + "</div>";
  }
  function spbSkel(key) { return spbStub(key, null, null, "ЗАВАНТАЖЕННЯ"); }
  /* 22.12: останні банери — у браузері, щоб на старті показати їх ОДРАЗУ (сервер
     підтвердить / оновить за мить). Лише для того, хто їх уже бачив (є право). */
  var SPB_CACHE = "vsv_spb_v1", SPB_CACHE_MAX_MS = 30 * 60000;
  function spbCachePut(d) {
    try { localStorage.setItem(SPB_CACHE, JSON.stringify({ at: Date.now(), banners: d.banners || [], mm4: d.mm4 || null, ts: d.ts })); } catch (x) {}
  }
  function spbCacheGet() {
    try {
      var c = JSON.parse(localStorage.getItem(SPB_CACHE) || "null");
      if (c && c.banners && c.banners.length && Date.now() - Number(c.at || 0) < SPB_CACHE_MAX_MS) return c;
    } catch (x) {}
    return null;
  }
  function spbBoot() {
    if (SPB.booted) return; SPB.booted = true;
    var c = spbCacheGet();
    if (c) { SPB.bootCache = c; c.ok = true; c.cached = true; spbRender(c); }
  }
  var banBusy = false;
  function loadBanners() {
    if (banBusy || !pOk("sec_signals")) return Promise.resolve(null);
    banBusy = true;
    return api("/api/info/banners").then(function (d) {
      if (d && d.ok) { spbRender(d); spbCachePut(d); }
      return d;
    }).catch(function (e) {
      if (e && e.status === 403) SPB.denied = true;
      if (e && e.status === 403) { try { localStorage.removeItem(SPB_CACHE); } catch (x) {} SPB.side = {}; var c = $("#spb-card"); if (c) c.style.display = "none"; mm4Render(null); }
      return null;
    }).then(function (d) { banBusy = false; return d; });
  }
  /* 🔔 28.12: банер VSV-SBR одразу за «SIGNALS BOT» — вигляд чипа VSV · СИНХРОН */
  function sbrChipRender(it) {
    MM4_ICONS.sbr = '<path d="M6 8a6 6 0 1 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path class="mm4-signal" d="M10.3 21a1.9 1.9 0 0 0 3.4 0"/>';
    MM4_SHORT.sbr = "SBR";
    var seg = document.querySelector("#sig-show .sig-segment"); if (!seg) return;
    var el = $("#sig-sbr");
    if (!it) { if (el) el.remove(); return; }
    var h = mm4Chip({ key: "sbr", name: "SBR", on: it.on, data: it.data, dir: it.dir, pct: it.pct });
    h = h.replace('class="mm4-chip', 'id="sig-sbr" class="mm4-chip sig-sbr');
    if (el && el.outerHTML === h) return;
    if (el) el.outerHTML = h; else seg.insertAdjacentHTML("afterend", h);
  }
  function spbRender(d) {
    if (d && Object.prototype.hasOwnProperty.call(d, "sbr")) sbrChipRender(d.sbr);
    var card = $("#spb-card");
    /* The bot integrates the terminal without the InfoSite spring banner.
       Its two-row menu metrics still consume the same server payload. */
    if (!card) { mm4Render(d && d.mm4); return; }
    var bs = (d && d.banners) || [];
    if (!bs.length) { if (!SPB.side.scan && !SPB.side.wl) card.style.display = "none"; return; }
    if (d.ts && !d.cached) SPB.skew = Date.now() / 1000 - Number(d.ts);
    card.style.display = "";
    mm4Render(d.mm4);
    var by = {}; bs.forEach(function (b) { by[b.key] = b; });
    /* 27.12: що вже прийшло з СЕРВЕРА (не з кешу браузера) — для старту сторінки */
    if (!d.cached) { SPB.fresh = true; if (by.scan) SPB.gotScan = true; if (by.wl) SPB.gotWl = true; if (d.mm4) SPB.gotMm4 = true; }
    /* 22.12: сторона без даних більше НЕ стає порожнім місцем — лишається її
       останній відомий вигляд, а до першої відповіді стоїть заглушка тієї самої
       висоти (банер не «стрибає»). Перемальовуємо лише змінену сторону. */
    [["scan", "#spb-scan"], ["wl", "#spb-wl"]].forEach(function (k) {
      var el = $(k[1]); if (!el) return;
      var html = by[k[0]] ? spbSide(by[k[0]]) : (SPB.side[k[0]] || spbSkel(k[0]));
      if (by[k[0]]) SPB.side[k[0]] = html;
      if (el.getAttribute("data-h") !== html) { el.innerHTML = html; el.setAttribute("data-h", html); }
      el.style.visibility = "";
    });
    // ⏱ ОДИН таймер (вимога 11.11): відколи тримається спільний напрямок обох пружин.
    var tm = $("#spb-tm"), a = by.all || {};
    if (tm) {
      var lc = a.lean === "LONG" ? "up" : a.lean === "SHORT" ? "dn" : "flat";
      tm.className = "spb-tm " + lc;
      tm.title = "Спільний напрямок обох пружин: " + (a.lean === "LONG" ? "LONG" : a.lean === "SHORT" ? "SHORT" : "⚖ рівновага / розбіжність") + " — тримається стільки";
      if (a.since) { if (Number(tm.getAttribute("data-since")) !== Number(a.since) || !tm.querySelector(".fl")) { tm.setAttribute("data-since", a.since); tm.innerHTML = spbFlipHTML(a.since); } }
      else { tm.removeAttribute("data-since"); tm.innerHTML = '<span class="muted">—</span>'; }
    }
  }
  // 🧭 Компактне зведення чотирьох VSV-модулів у панелі меню.
  var MM4_SHORT = { "new": "Trend", "fc": "Local", "dec": "Decision", "rdy": "Готовність" };
  var MM4_ICONS = {
    total: '<path d="M4 17h3V9H4v8Zm6 0h4V4h-4v13Zm7 0h3v-6h-3v6Z"/><path class="mm4-signal" d="m3 6 5-3 5 4 7-5"/>',
    "new": '<path d="M3 17 9 8l4 4 8-9"/><path class="mm4-signal" d="M16 3h5v5"/>',
    fc: '<circle cx="12" cy="12" r="3"/><circle class="mm4-signal" cx="12" cy="12" r="8"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3"/>',
    dec: '<path d="M8 4a4 4 0 0 0-4 4v2a4 4 0 0 0 2 7v3h5V4H8Zm8 0a4 4 0 0 1 4 4v2a4 4 0 0 1-2 7v3h-5V4h3Z"/><path class="mm4-signal" d="M11 8h2m-2 4h2m-2 4h2"/>',
    rdy: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/><path class="mm4-signal" d="m16 3 1 2 2 1-2 1-1 2-1-2-2-1 2-1 1-2Z"/>',
    agree: '<path d="m12 2 2.4 5.2L20 8l-4 4 .9 5.8L12 15.2l-4.9 2.6L8 12 4 8l5.6-.8L12 2Z"/><path class="mm4-signal" d="m9 11 2 2 4-4"/>'
  };
  function mm4Icon(key) { return '<svg class="mm4-ic" viewBox="0 0 24 24" aria-hidden="true">' + (MM4_ICONS[key] || MM4_ICONS.total) + "</svg>"; }
  function mm4DirTxt(dir, pct) {
    var p = pct != null && isFinite(Number(pct)) ? " " + Number(pct).toFixed(0) + "%" : "";
    var body = '<span class="mm4-dir">' + (dir === "LONG" ? "▲ LONG" : dir === "SHORT" ? "▼ SHORT" : "⚖") + '</span><span class="mm4-pct">' + p + "</span>";
    return '<span class="mm4-v ' + (dir === "LONG" ? "up" : dir === "SHORT" ? "dn" : "flat") + '">' + body + "</span>";
  }
  function mm4Chip(it) {
    var nm = MM4_SHORT[it.key] || String(it.name || "").replace(/^VSV-?/, "VSV-"), tip = String(it.name || nm).replace(/VSV/g, "VSV") + " — ";
    if (!it.on) return '<span class="mm4-chip off" title="' + esc(tip + "блок вимкнено в боті — у зведенні не бере участі") + '">' + mm4Icon(it.key) + '<span class="mm4-name">' + esc(nm) + '</span><span class="mm4-v flat">вимк</span></span>';
    if (!it.data) return '<span class="mm4-chip off" title="' + esc(tip + "даних ще немає") + '">' + mm4Icon(it.key) + '<span class="mm4-name">' + esc(nm) + '</span><span class="mm4-v flat">—</span></span>';
    var cls = it.dir === "LONG" ? "up" : it.dir === "SHORT" ? "dn" : "flat", pct = Math.max(0, Math.min(100, Number(it.pct) || 0));
    /* Колір = РІВНО число в чипі (29.11): «▲ LONG 42%» — 42% ширини зелені
       праворуч, решта — нейтральна сіра. Протилежним кольором залишок НЕ
       фарбуємо: важіль 42% не означає «58% за SHORT». */
    var split = 100 - pct;
    tip += (it.dir === "LONG" ? "LONG" : it.dir === "SHORT" ? "SHORT" : "⚖ рівновага") + " · важіль " + (it.pct != null ? Number(it.pct).toFixed(0) + "%" : "—");
    return '<span class="mm4-chip ' + cls + '" style="--split:' + split.toFixed(1) + '%" title="' + esc(tip) + '">' + mm4Icon(it.key) + '<span class="mm4-name">' + esc(nm) + "</span>" + mm4DirTxt(it.dir, it.pct) + "</span>";
  }
  function mm4Render(m) {
    var box = $("#spb-mm4"), card = $("#spb-card"); if (!box) return;
    var items = (m && m.items) || [];
    if (!items.length) { box.hidden = true; box.innerHTML = ""; if (card) card.classList.remove("mm4-up", "mm4-dn"); return; }
    box.hidden = false;
    box.innerHTML = '<div class="mm4-row mm4-summary"><div class="mm4-total" title="VSV · СИНХРОН">' + mm4Icon("total") + '<span class="mm4-lbl">VSV · СИНХРОН</span></div></div>' +
      '<div class="mm4-row mm4-chips">' + items.map(mm4Chip).join("") + '</div>';
    if (card) { card.classList.toggle("mm4-up", m.agree === "LONG"); card.classList.toggle("mm4-dn", m.agree === "SHORT"); }
  }
  setInterval(function () { document.querySelectorAll(".spb-tm[data-since]").forEach(spbFlipTick); }, 1000);
  var recBusy = false;
  function loadRec() {
    var card = $("#rec-card"); if (!card || recBusy || !pOk("sec_signals")) return Promise.resolve(null);
    recBusy = true;
    return api("/api/info/recommended").then(function (d) {
      if (!d || !d.ok) { card.style.display = "none"; return d; }
      card.style.display = ""; REC.rows = d.rows || []; REC.meta = d; sigCountPaint(); recRender(); recSetupSync(REC.rows); spbRender(d); spbCachePut(d); recAnRefresh(); return d;
    }).catch(function () { return null; }).then(function (d) { recBusy = false; return d; });
  }
  document.addEventListener("click", function (e) {
    if (!e.target.closest) return;
    var ab = e.target.closest(".rec-an-btn[data-an]");
    if (ab) { recAnToggle(ab.getAttribute("data-an")); return; }
    var ib = e.target.closest("#rec-info-btn");
    if (ib) { var box = $("#rec-info"); if (box) { box.hidden = !box.hidden; ib.setAttribute("aria-expanded", box.hidden ? "false" : "true"); ib.classList.toggle("on", !box.hidden); } return; }
    var b = e.target.closest("#rec-tabs button[data-d]"); if (!b) return;
    REC.f = b.getAttribute("data-d"); try { localStorage.setItem("vsv_rec_f", REC.f); } catch (x) {} recRender();
  });
  document.addEventListener("change", function (e) {
    if (!e.target || e.target.id !== "rec-grade") return;
    var grade = String(e.target.value || "all").toUpperCase();
    REC.grade = grade === "ALL" ? "all" : (REC_GRADES.indexOf(grade) >= 0 ? grade : "all");
    try { localStorage.setItem("vsv_rec_grade", REC.grade); } catch (x) {}
    recRender();
  });
  document.addEventListener("vsv:language", function () { if (REC.rows.length) recRender(); });

  /* ── Вибір джерела сигналів: завжди активний лише один режим. ── */
  /* 15.12: третє джерело — VSV READY (сетапи банера готовності бота). */
  var SIG_KINDS = ["rdy", "qm", "vsv"];
  function sigOne(k) { var o = {}; SIG_KINDS.forEach(function (x) { o[x] = x === k; }); return o; }
  function sigPick(o) {   // ЧИСТА: {kind: bool} → обране джерело (одне)
    o = o || {};
    if (o.rdy === true && o.vsv !== true && o.qm !== true) return "rdy";
    if (o.qm === true && o.vsv !== true) return "qm";
    return "vsv";
  }
  var SIG_SHOW = sigOne("vsv");
  try { var _sk = localStorage.getItem("vsv_sig_source"); if (SIG_KINDS.indexOf(_sk) >= 0) SIG_SHOW = sigOne(_sk); } catch (e) {}
  /* Окрема видима кнопка згортає таблицю активного джерела, як accordion.
     Стан окремий для кожного джерела й не змінює серверні налаштування сигналів. */
  var SIG_FOLD_KEY = "vsv_sig_accordion_v1", SIG_FOLD = { vsv: false, qm: false, rdy: false };
  try {
    var _sf = JSON.parse(localStorage.getItem(SIG_FOLD_KEY) || "{}");
    SIG_KINDS.forEach(function (k) { SIG_FOLD[k] = !!(_sf && _sf[k]); });
  } catch (e) {}
  function sigFoldSave() { try { localStorage.setItem(SIG_FOLD_KEY, JSON.stringify(SIG_FOLD)); } catch (e) {} }
  function sigSectionCard(k) { return $(k === "vsv" ? "#rec-card" : k === "qm" ? "#qm-card" : "#rdy-card"); }
  /* 14.12: лічильники на перемикачі «Показувати сигнали» — лише коли сигнали є. */
  function sigCounts() {
    return { vsv: (REC && REC.rows) ? REC.rows.length : 0, qm: (QM && QM.rows) ? QM.rows.length : 0,
             rdy: (RDY && RDY.rows) ? rdyBanner(RDY.rows, (RDY.meta || {}).bias).length : 0 };
  }
  function sigCountPaint() {
    var n = sigCounts();
    document.querySelectorAll("#sig-show .sig-chip[data-sig]").forEach(function (b) {
      var k = b.getAttribute("data-sig"), v = n[k] || 0, el = b.querySelector(".sig-cnt");
      if (!v) { if (el) el.remove(); return; }
      if (!el) { el = document.createElement("b"); el.className = "sig-cnt"; el.setAttribute("data-i18n-ignore", ""); b.appendChild(el); }
      if (el.textContent !== String(v)) el.textContent = String(v);
    });
  }
  function sigShowApply() {
    var selected = sigPick(SIG_SHOW);
    SIG_SHOW = sigOne(selected);
    var bar = $("#sig-show"); if (bar) bar.hidden = !(PERMS && pOk("sec_signals"));
    document.querySelectorAll("#sig-show .sig-chip[data-sig]").forEach(function (b) {
      var k = b.getAttribute("data-sig"), on = k === selected, folded = on && !!SIG_FOLD[k];
      b.classList.toggle("on", on);
      b.classList.toggle("is-collapsed", folded);
      b.setAttribute("aria-checked", on ? "true" : "false");
      b.removeAttribute("aria-expanded");
      b.setAttribute("aria-controls", k === "vsv" ? "rec-card" : k === "qm" ? "qm-card" : "rdy-card");
      b.setAttribute("tabindex", on ? "0" : "-1");
    });
    var fold = $("#sig-fold-main"), body = $("#sig-show-body"), foldedNow = !!SIG_FOLD[selected];
    if (fold) {
      fold.setAttribute("aria-expanded", foldedNow ? "false" : "true");
      fold.setAttribute("aria-controls", "sig-show-body");
      fold.setAttribute("title", (foldedNow ? "Розгорнути" : "Згорнути") + " блок сигналів");
      fold.classList.toggle("is-collapsed", foldedNow);
    }
    if (body) body.hidden = foldedNow;
    if (bar) bar.classList.toggle("is-collapsed", foldedNow);
    var rc = $("#rec-card"), qc = $("#qm-card"), dc = $("#rdy-card");
    if (rc) rc.classList.toggle("sig-off", !SIG_SHOW.vsv || !!SIG_FOLD.vsv);
    if (qc) qc.classList.toggle("sig-off", !SIG_SHOW.qm || !!SIG_FOLD.qm);
    if (dc) dc.classList.toggle("sig-off", !SIG_SHOW.rdy || !!SIG_FOLD.rdy);
  }
  function sigFoldCleanup(card) {
    card.style.removeProperty("height"); card.style.removeProperty("overflow"); card.style.removeProperty("opacity");
  }
  function sigFoldTo(k, collapse) {
    var body = $("#sig-show-body");
    if (!body) { SIG_FOLD[k] = collapse; sigFoldSave(); sigShowApply(); return; }
    if (body._sigAnimation) { body._sigAnimation.cancel(); body._sigAnimation = null; sigFoldCleanup(body); }
    var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce || typeof body.animate !== "function") {
      SIG_FOLD[k] = collapse; sigFoldSave(); sigShowApply(); return;
    }
    if (collapse) {
      if (body.hidden) { SIG_FOLD[k] = true; sigFoldSave(); sigShowApply(); return; }
      var h0 = body.getBoundingClientRect().height;
      body.style.overflow = "hidden";
      var a0 = body.animate([{ height: h0 + "px", opacity: 1 }, { height: "0px", opacity: 0 }], { duration: 220, easing: "cubic-bezier(.4,0,.2,1)" });
      body._sigAnimation = a0;
      a0.onfinish = function () { body._sigAnimation = null; SIG_FOLD[k] = true; sigFoldSave(); sigShowApply(); sigFoldCleanup(body); };
      a0.oncancel = function () { body._sigAnimation = null; sigFoldCleanup(body); };
    } else {
      SIG_FOLD[k] = false; sigFoldSave(); sigShowApply();
      var h1 = body.scrollHeight;
      body.style.overflow = "hidden";
      var a1 = body.animate([{ height: "0px", opacity: 0 }, { height: h1 + "px", opacity: 1 }], { duration: 240, easing: "cubic-bezier(.4,0,.2,1)" });
      body._sigAnimation = a1;
      a1.onfinish = function () { body._sigAnimation = null; sigFoldCleanup(body); };
      a1.oncancel = function () { body._sigAnimation = null; sigFoldCleanup(body); };
    }
  }
  document.addEventListener("click", function (e) {
    var fold = e.target.closest ? e.target.closest("#sig-fold-main") : null;
    /* Сегмент джерел розміщений у шапці, проте не є тригером акордеона. */
    if (fold && e.target.closest(".sig-segment, #sig-sbr")) fold = null;
    if (fold) { var current = sigPick(SIG_SHOW); sigFoldTo(current, !SIG_FOLD[current]); return; }
    var b = e.target.closest ? e.target.closest("#sig-show .sig-chip[data-sig]") : null; if (!b) return;
    var k = SIG_KINDS.indexOf(b.getAttribute("data-sig")) >= 0 ? b.getAttribute("data-sig") : "vsv";
    if (sigPick(SIG_SHOW) === k) return;
    SIG_FOLD[k] = false; sigFoldSave();
    SIG_SHOW = sigOne(k);
    try { localStorage.setItem("vsv_sig_source", k); } catch (e) {}
    sigShowApply();
    if (k === "qm") loadQm();
    if (k === "rdy") loadRdy();
    saveMine({ sig_show: SIG_SHOW });
  });
  document.addEventListener("keydown", function (e) {
    var h = e.target.closest ? e.target.closest("#sig-fold-main") : null;
    if (!h || e.target.closest(".sig-segment") || (e.key !== "Enter" && e.key !== " ")) return;
    e.preventDefault();
    var current = sigPick(SIG_SHOW);
    sigFoldTo(current, !SIG_FOLD[current]);
  });
  document.addEventListener("keydown", function (e) {
    var b = e.target.closest ? e.target.closest("#sig-show .sig-chip[data-sig]") : null; if (!b) return;
    if (["ArrowLeft", "ArrowRight", "Home", "End"].indexOf(e.key) < 0) return;
    e.preventDefault();
    var i = SIG_KINDS.indexOf(b.getAttribute("data-sig")), L = SIG_KINDS.length;
    var next = e.key === "Home" ? SIG_KINDS[0] : e.key === "End" ? SIG_KINDS[L - 1] :
      SIG_KINDS[(i + (e.key === "ArrowLeft" ? L - 1 : 1)) % L];
    var target = document.querySelector('#sig-show .sig-chip[data-sig="' + next + '"]');
    if (target) { target.click(); target.focus(); }
  });

  /* ── 🔱 QUASIMODO (07.12): лише монети біля входу + дорожня карта на графіку ── */
  var QM = { rows: [], f: "all", meta: null, busy: false, map: "" };
  try { QM.f = localStorage.getItem("vsv_qm_f") || "all"; } catch (e) {}
  var QM_CACHE_KEY = "vsv_qm_roadmaps_v1", QM_CACHE_LIMIT = 40, QM_CACHE_MEM = {};
  function qmCacheRead() {
    var out = Object.assign({}, QM_CACHE_MEM);
    try {
      var saved = JSON.parse(localStorage.getItem(QM_CACHE_KEY) || "{}");
      if (saved && typeof saved === "object" && !Array.isArray(saved)) Object.assign(out, saved);
    } catch (e) {}
    return out;
  }
  function qmCachePut(rows, meta) {
    var cache = qmCacheRead(), now = Date.now(), changed = false;
    (rows || []).forEach(function (r) {
      if (!r || !r.symbol || !r.side || (!r.plan && !r.h1)) return;
      cache[String(r.symbol).toUpperCase() + "|" + r.side] = { row: r, tf: (meta || {}).tf || "1h", savedAt: now };
      changed = true;
    });
    if (!changed) return;
    Object.keys(cache).sort(function (a, b) { return (Number(cache[b].savedAt) || 0) - (Number(cache[a].savedAt) || 0); })
      .slice(QM_CACHE_LIMIT).forEach(function (k) { delete cache[k]; });
    QM_CACHE_MEM = cache;
    try { localStorage.setItem(QM_CACHE_KEY, JSON.stringify(cache)); } catch (e) {}
  }
  function qmCacheGet(sym, side) {
    sym = String(sym || "").toUpperCase(); side = String(side || "").toUpperCase();
    var cache = qmCacheRead(), exact = cache[sym + "|" + side];
    if (exact && exact.row) return exact;
    if (arguments[2]) return null;
    var keys = Object.keys(cache).filter(function (k) { return k.indexOf(sym + "|") === 0 && cache[k] && cache[k].row; });
    keys.sort(function (a, b) { return (Number(cache[b].savedAt) || 0) - (Number(cache[a].savedAt) || 0); });
    return keys.length ? cache[keys[0]] : null;
  }
  var QM_STAGES = ["potential", "sweep", "mss", "retest", "signal"];
  var QM_IC = { potential: "i-qm-h1", sweep: "i-qm-sweep", mss: "i-qm-mss", retest: "i-qm-retest", signal: "i-qm-signal" };
  var QM_CODE = { potential: "H1", sweep: "SW", mss: "MS", retest: "RT", signal: "QM" };
  var QM_UA = { potential: "зародження: плече H1 + L1", sweep: "sweep: ліквідність за H1 знято (голова)",
    mss: "MSS: закриття за L1 — структуру зламано", retest: "ретест зони QML", signal: "сигнал: реакцію на ретесті підтверджено" };
  var QM_ACT = { ok: ["i-check", "сетап актуальний", "pos"], late: ["i-clock-plain", "запізно", "warn"], nodata: ["i-info", "немає ціни", "muted"] };
  function qmFp(v) { return v == null || !isFinite(v) ? "—" : fmtPrice(Math.abs(Number(v))); }
  function qmPct(a, b) { return a && b ? ((b / a - 1) * 100) : null; }
  function qmPctTxt(a, b) { var p = qmPct(a, b); return p == null ? "" : (p >= 0 ? "+" : "") + p.toFixed(2) + "%"; }
  function qmSteps(r) {
    var t = {}; (r.history || []).forEach(function (h) { if (h && h.stage) t[h.stage] = h.t; });
    Object.keys(r.times || {}).forEach(function (k) { if (!(k in t)) t[k] = r.times[k]; });
    return '<span class="qm-steps">' + QM_STAGES.map(function (st, i) {
      var on = st in t, cur = r.stage === st;
      var tip = esc(QM_UA[st]) + (on && t[st] ? " · " + locFull(t[st]) : "");
      return '<span class="qm-step' + (on ? " on" : "") + (cur ? " cur" : "") + '" title="' + tip + '" role="img" aria-label="' + esc(QM_CODE[st] + ". " + QM_UA[st]) + '">' + uiIcon(QM_IC[st], "qm-step-ic") + "</span>" + (i < 4 ? '<i class="qm-ln' + (on ? " on" : "") + '"></i>' : "");
    }).join("") + "</span>";
  }
  /* 13.12: рішення бота по входу (ретест QML + останні VOB 15m / 5m) */
  var QM_DEC = { exec: ["i-check", "pos"], trigger: ["i-clock-plain", "warn"], retest: ["i-info", "muted"], notrade: ["i-info", "muted"], check: ["i-clock-plain", "muted"] };
  function qmAct(r) {
    if (r.dec && QM_DEC[r.dec.state]) {
      var dm = QM_DEC[r.dec.state];
      return '<span class="qm-act ' + dm[1] + '" title="' + esc(r.dec.why || r.dec.label) + '">' + uiIcon(dm[0], "qm-act-ic") + "<span>" + esc(r.dec.label) + "</span></span>" +
        '<br><small class="muted">' + qmFp(r.price) + (r.dec.state === "exec" && r.plan && r.plan.tp1_kind === "mid" ? " · TP1 ½" : "") + "</small>";
    }
    var a = r.act || {}, m = QM_ACT[a.state] || QM_ACT.nodata;
    var tip = (a.r_now != null ? "ціна від входу: " + (a.r_now >= 0 ? "+" : "") + a.r_now + "R" : "") +
      (a.rr_now != null ? " · якщо входити зараз: R:R до цілі " + a.rr_now : "") + (a.why ? " · " + a.why : "");
    return '<span class="qm-act ' + m[2] + '" title="' + esc(tip) + '">' + uiIcon(m[0], "qm-act-ic") + "<span>" + esc(m[1]) + "</span></span>" +
      '<br><small class="muted">' + qmFp(r.price) + (a.rr_now != null ? " · R:R " + a.rr_now : "") + "</small>";
  }
  /* 08.12: Score — той самий вигляд, що VSV SIGNALS (кільце + клас), розклад у підказці */
  var QM_PART_UA = { sweep: "Sweep ліквідності", mss: "MSS (сила зламу)", disp: "Імпульс", htf: "Старший TF", fvg: "FVG у зоні",
    pd: "Premium / Discount", ltf: "LTF-підтвердження", vol: "Обсяг", trend: "Попередній тренд", fresh: "Свіжий ретест" };
  function qmScoreCell(r) {
    var v = Number(r.score);
    if (!isFinite(v)) return '<span class="muted">—</span>';
    var p = r.parts || {}, tip = ["QM Score " + v.toFixed(0) + " · клас " + (r.grade || "")];
    Object.keys(QM_PART_UA).forEach(function (k) { if (p[k] != null) tip.push(QM_PART_UA[k] + ": " + p[k]); });
    var c = recScoreCol(v), score = Math.max(0, Math.min(100, v)).toFixed(0), grade = String(r.grade || "C").toUpperCase();
    return '<span class="rec-score g-' + esc(grade) + '" style="--score:' + score + ';--score-color:' + c + '" title="' + esc(tip.join("\n")) + '"><span class="rec-score-ring" role="img" aria-label="QM Score ' + score + '"><i></i><b>' + v.toFixed(0) + '</b></span><span class="rec-grade g-' + esc(grade) + '">' + esc(grade) + '</span><span class="rec-score-spark" aria-hidden="true"><i></i><i></i><i></i></span></span>';
  }
  /* 🧮 16.12: угода / сетап ↔ банер VSV-Trend — попередження «проти тренду» */
  function qmTrendBadge(t, dir, tip) {
    if (t !== "against" && t !== "with") return "";
    var d = String(dir || "").toUpperCase(), ag = t === "against";
    var title = (ag ? "Проти тренду VSV-Trend" : "За трендом VSV-Trend") + (d ? " (" + d + ")" : "") +
      (ag ? " — TP-1 ставиться на ½ шляху QML → точка 4, далі беззбиток і трейл" : "") + (tip ? "\n" + tip : "");
    return '<span class="qm-trend ' + (ag ? "ag" : "w") + '" title="' + esc(title) + '">' + (ag ? "⚠ проти тренду" : "✓ за трендом") + "</span>";
  }
  function qmTrendNowTxt(t) { return "Зараз: " + (t === "against" ? "проти тренду" : t === "with" ? "за трендом" : "тренд без напрямку"); }
  function qmTrendOfRow(r) {
    var t = r.trend || r.trend_now, d = r.trend ? r.trend_dir : r.trend_dir_now;
    return qmTrendBadge(t, d, r.trend && r.trend_now && r.trend_now !== r.trend ? qmTrendNowTxt(r.trend_now) : "");
  }
  /* угода QM у таблиці угод: проти тренду на вході АБО зараз → попередження */
  function ppTrendMark(p) {
    var q = p && p.qm_trend; if (!q) return "";
    var ag = q.open === "against" || q.now === "against";
    return qmTrendBadge(ag ? "against" : q.open, q.open === "against" ? q.open_dir : (q.now === "against" ? q.now_dir : q.open_dir),
      q.now && q.now !== q.open ? qmTrendNowTxt(q.now) : "");
  }
  function qmRow(r) {
    var p = r.plan || {}, sd = r.side === "LONG";
    var side = tradeSideHtml(r.side, true) + qmTrendOfRow(r);
    return '<tr class="qm-row ' + (sd ? "qm-long" : "qm-short") + '" data-qm="' + esc(r.symbol + "|" + r.side) + '" title="Подвійний клік — дорожня карта на графіку">' +
      '<td class="sym"><span class="rec-symw">' + coinIcon(r.symbol) + '<span class="rec-sym">' + tvSym(r.symbol) + "</span></span></td>" +
      "<td>" + side + "</td><td>" + qmSteps(r) + '<br><small class="muted">' + esc(r.stage_ua || "") + "</small></td>" +
      "<td>" + qmScoreCell(r) + "</td>" +
      "<td>" + (p.planned ? '<small class="muted">план </small>' : "") + qmFp(p.entry) + '<br><small class="muted">QML ' + qmFp(r.qml) + "</small></td>" +
      '<td class="neg">' + qmFp(p.sl) + '<br><small class="muted">' + (p.risk_pct != null ? "ризик " + p.risk_pct + "%" : "") + "</small></td>" +
      '<td class="pos" title="TP1 = точка 4 (екстремум імпульсу) — закриває 50% угоди; далі SL у беззбиток і трейлінг-стоп ШІ">' + qmFp(p.tp1) + '<br><small class="muted">' + esc(qmPctTxt(p.entry, p.tp1)) + (p.rr1 != null ? " · " + p.rr1 + "R" : "") + "</small></td>" +
      "<td>" + qmAct(r) + "</td></tr>";
  }
  function qmRender() {
    var rows = QM.rows || [], n = { all: rows.length, LONG: 0, SHORT: 0 };
    rows.forEach(function (r) { n[r.side] = (n[r.side] || 0) + 1; });
    var lbl = { all: "Усі", LONG: "LONG", SHORT: "SHORT" };
    document.querySelectorAll("#qm-tabs button[data-d]").forEach(function (b) {
      var d = b.getAttribute("data-d");
      var dot = d === "LONG" ? '<span class="dir-dot long" aria-hidden="true"></span>' : d === "SHORT" ? '<span class="dir-dot short" aria-hidden="true"></span>' : "";
      b.innerHTML = dot + esc(recT(lbl[d])) + " (" + (n[d] || 0) + ")"; b.classList.toggle("on", d === QM.f);
    });
    var vis = rows.filter(function (r) { return QM.f === "all" || r.side === QM.f; });
    var tb = $("#qm-body"); if (!tb) return;
    var m = QM.meta || {};
    vsvPreserveScroll(tb, function () {
      tb.innerHTML = vis.length ? vis.map(qmRow).join("") :
        '<tr><td colspan="8" class="muted">' + esc(m.enabled === false ? "Сканер Quasimodo вимкнено в боті" : "Зараз немає монет біля входу — показуємо лише сетапи, по яких бот ухвалює рішення про вхід") + "</td></tr>";
    });
    var note = $("#qm-note");
    if (note) note.textContent = m.tf ? "структура " + String(m.tf).toUpperCase() + " · ретест " + String(m.ltf || "").toUpperCase() : "";
  }
  // 🔔 07.12: QM «готовий до входу» → особисто в Telegram (prefs['info'].qm_tg)
  function qmTgPaint() {
    var b = $("#qm-tg-btn"); if (!b) return;
    var on = !!IW.qm_tg;
    b.classList.toggle("on", on); b.setAttribute("aria-pressed", on ? "true" : "false");
    b.innerHTML = '<svg aria-hidden="true"><use href="' + (on ? "#i-bell" : "#i-bell-off") + '"/></svg><span>Telegram</span>';
    b.title = recT(on ? "Сповіщення в Telegram увімкнено: QM готовий до входу" : "Сповіщення в Telegram: QM готовий до входу") +
      (on && IW.tg_linked === false ? "\n⚠ " + recT("Telegram не прив’язано") : "");
  }
  document.addEventListener("click", function (e) {
    var b = e.target.closest ? e.target.closest("#qm-tg-btn") : null; if (!b) return;
    IW.qm_tg = !IW.qm_tg; qmTgPaint(); saveMine({ qm_tg: IW.qm_tg });
  });
  function loadQm() {
    var card = $("#qm-card"); if (!card || QM.busy || !pOk("sec_signals")) return Promise.resolve(null);
    var showQm = SIG_SHOW.qm !== false;
    if (!showQm) card.style.display = "";
    QM.busy = true;
    return api("/api/info/qm").then(function (d) {
      if (!d || !d.ok) { if (showQm) card.style.display = "none"; return d; }
      QM.rows = d.rows || []; QM.meta = d; sigCountPaint(); renderTfBar();      // 14.12: лічильник + кнопка QM на графіку
      if (!showQm) return d;
      card.style.display = ""; qmCachePut(QM.rows, QM.meta); qmRender(); qmMapRefresh(); return d;
    }).catch(function () { return null; }).then(function (d) { QM.busy = false; return d; });
  }
  /* ЧИСТА: об'єкти дорожньої карти сетапу (існуючі інструменти малювання).
     → {items: [...trend/rect/hline/text], pos: {type, entry, stop, target, time, time2}} */
  function qmRoadmap(r, tfSec) {
    if (!r) return null;
    var p = r.plan || {}, sd = r.side === "LONG", col = sd ? "#00e676" : "#ff1744";
    var pt = function (x) { return x && x.t != null && x.p != null ? x : null; };
    var h1 = pt(r.h1), l1 = pt(r.l1), hd = pt(r.head), ms = pt(r.mss), items = [];
    var times = {}; (r.history || []).forEach(function (h) { if (h && h.stage) times[h.stage] = h.t; });
    Object.keys(r.times || {}).forEach(function (k) { if (!(k in times)) times[k] = r.times[k]; });
    var seg = function (a, b, lab, c) { if (a && b) items.push({ type: "trend", t1: a.t, p1: a.p, t2: b.t, p2: b.p, color: c, label: lab || undefined }); };
    seg(h1, l1, "", "#f5b83d");
    seg(l1, hd, "", "#2962ff");
    seg(hd, ms, "", col);
    var last = ms || hd || l1 || h1, tEnd = (times.signal || times.retest || (last && last.t) || 0) + (tfSec || 3600) * 6;
    if (r.zone && r.zone.length === 2 && h1) items.push({ type: "rect", t1: h1.t, p1: r.zone[0], t2: tEnd, p2: r.zone[1], color: "#35c5d3", label: "QML зона" });
    /* 07.12: підписи — «чипи» з напрямком від точки (над максимумом / під
       мінімумом); розкладку без накладань робить VSV_TOOLS (chart-tools).
       Сигнал окремим текстом не ставимо — його показує позиція Long/Short. */
    var up = sd ? "below" : "above", dn = sd ? "above" : "below";
    var txt = function (t, pr, s, c, dir) { if (t != null && pr != null) items.push({ type: "text", chip: 1, dir: dir, t1: t, p1: pr, text: s, color: c }); };
    if (h1) txt(h1.t, h1.p, "H1 · " + locHM(h1.t), "#f5b83d", up);
    if (l1) txt(l1.t, l1.p, "L1 · " + locHM(l1.t), "#f5b83d", dn);
    if (hd) txt(hd.t, hd.p, "SWEEP · голова · " + locHM(hd.t), "#2962ff", up);
    if (ms) txt(ms.t, ms.p, "MSS · злам L1 · " + locHM(ms.t), col, dn);
    if (times.retest && r.qml) txt(times.retest, r.qml, "Ретест · " + locHM(times.retest), "#35c5d3", up);
    if (p.tp1) items.push({ type: "hline", t1: (h1 || {}).t || 0, p1: p.tp1, color: "#00bcd4", label: p.tp1_kind === "mid" ? "TP1 · 50% — ½ QML→точка 4 (проти тренду)" : "TP1 · 50% — точка 4", dir: dn });
    /* 13.12: TP2 у QM не використовується — ціль позиції = TP1 (далі БЗ + трейл ШІ) */
    var tp2 = p.tp1 || p.tgt;
    var pos = null;
    if (p.entry && p.sl && tp2) {
      var t0 = times.signal || times.retest || (ms && ms.t) || (last && last.t);
      pos = { type: sd ? "long" : "short", entry: p.entry, stop: p.sl, target: tp2, time: t0, time2: t0 + (tfSec || 3600) * 24, tag: "qm" };
      // 🧮 16.12: сетап / угода ПРОТИ банера VSV-Trend — попередження над об'єктом позиції (pos.warn)
      if ((r.trend || r.trend_now) === "against") pos.warn = "ПРОТИ ТРЕНДУ VSV-Trend · TP1 ½";
    }
    return { items: items, pos: pos };
  }
  var QM_TF_SEC = { "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400 };
  function qmMapDraw(r, cachedTf) {
    var VT = window.VSV_TOOLS, VP = window.VSV_PRO;
    if (VP && VP.removeTag) VP.removeTag("qm");
    if (!r) { if (VT && VT.clearOverlay) VT.clearOverlay(); QM.map = ""; IW.show_qm = false; qmBtnPaint(); return; }
    var m = qmRoadmap(r, QM_TF_SEC[cachedTf || (QM.meta || {}).tf] || 3600); if (!m) return;
    if (VT && VT.setOverlay) VT.setOverlay(r.symbol, m.items, { lgKey: "qm", title: "🔱 Quasimodo · " + String(r.symbol).replace(/USDT$/, "") + " " + (r.side || "") });
    if (VP && VP.place && m.pos) { m.pos.symbol = r.symbol; VP.place(m.pos); }
    IW.show_qm = true; qmBtnPaint();
  }
  /* 21.12: уся історія патернів монети — одна накладка, позиції для патернів із входом */
  function qmMapDrawAll(sym, maps, tf) {
    var VT = window.VSV_TOOLS, VP = window.VSV_PRO, items = [], tfs = QM_TF_SEC[tf] || 3600;
    if (VP && VP.removeTag) VP.removeTag("qm");
    (maps || []).slice().sort(function (a, b) { return qmMapT(a) - qmMapT(b); }).forEach(function (r) {
      var m = qmRoadmap(r, tfs); if (!m) return;
      Array.prototype.push.apply(items, m.items);
      if (r.ended && r.why_ua && r.mss && r.mss.t) items.push({ type: "text", chip: 1, dir: r.side === "LONG" ? "above" : "below", t1: r.mss.t, p1: r.mss.p, text: "✕ " + r.why_ua, color: "#8a94a6" });
      if (VP && VP.place && m.pos) { m.pos.symbol = sym; VP.place(m.pos); }
    });
    if (VT && VT.setOverlay) VT.setOverlay(sym, items, { lgKey: "qm", title: "🔱 Quasimodo · історія " + String(sym).replace(/USDT$/, "") });
    QM.map = sym + "|ALL"; QM.mapSig = ""; IW.show_qm = true; qmBtnPaint();
  }
  function qmMapT(r) { var t = (r && r.times) || {}; return Number(t.mss || t.sweep || (r && r.mss && r.mss.t) || 0); }
  function qmMapRefresh() {
    if (!QM.map) return;
    if (curSym() !== QM.map.split("|")[0]) { qmMapDraw(null); return; }
    if (QM.map.split("|")[1] === "ALL") return;          // 21.12: історія — без перемальовування рядком
    var r = (QM.rows || []).filter(function (x) { return x.symbol + "|" + x.side === QM.map; })[0];
    if (r && JSON.stringify([r.stage, r.plan]) !== QM.mapSig) { QM.mapSig = JSON.stringify([r.stage, r.plan]); qmMapDraw(r); }
  }
  /* 13.12: карта QM із сервера (активні патерни + угоди з контекстом патерну) */
  /* ЧИСТА (16.12): яку карту малювати — спершу ВІДКРИТА угода цього боку, далі
     живий патерн цього боку, далі найновіша угода боку, інакше перша. */
  function qmPickMap(maps, side, strict) {
    maps = (maps || []).filter(Boolean); if (!maps.length) return null;
    var sd = function (x) { return !side || x.side === side; };
    return maps.filter(function (x) { return sd(x) && x.src === "trade" && x.open; })[0] ||
      maps.filter(function (x) { return sd(x) && x.src === "pattern"; })[0] ||
      maps.filter(sd)[0] || (strict ? null : maps[0]);
  }
  function qmOpenServer(sym, side, strict) {
    sym = String(sym || "").toUpperCase();
    return api("/api/info/qm-map?symbol=" + encodeURIComponent(sym)).then(function (d) {
      var maps = (d && d.maps) || []; if (!maps.length) return false;
      var r = qmPickMap(maps, side, strict); if (!r) return false;
      var key = r.symbol + "|" + r.side;
      qmCachePut([r], { tf: d.tf || r.tf });           // 16.12: кеш — завжди найсвіжіша карта
      QM.map = key; QM.mapSig = JSON.stringify([r.stage, r.plan]);
      setTimeout(function () { if (QM.map === key && curSym() === r.symbol) qmMapDraw(r, d.tf || r.tf); }, 60);
      return true;
    }).catch(function () { return false; });
  }
  /* 16.12: подвійний клік у таблиці угод — СПЕРШУ свіжа карта з сервера (живий
     патерн / контекст угоди); локальний кеш браузера — лише запасний варіант
     (раніше він ішов першим і малював старі об'єкти замість нових). */
  function qmOpenCached(sym, side) {
    if (!pOk("sec_signals")) return qmOpenLocal(sym, side);
    qmOpenServer(sym, side, true).then(function (ok) { if (!ok) qmOpenLocal(sym, side); });
    return true;
  }
  function qmOpenLocal(sym, side) {
    var cached = qmCacheGet(sym, side, !!side);       // 16.12: лише карта ЦЬОГО боку угоди
    if (!cached) return false;
    var r = cached.row, key = r.symbol + "|" + r.side;
    QM.map = key; QM.mapSig = JSON.stringify([r.stage, r.plan]);
    setTimeout(function () { if (QM.map === key && curSym() === r.symbol) qmMapDraw(r, cached.tf); }, 60);
    return true;
  }
  function qmOpen(key) {
    var r = (QM.rows || []).filter(function (x) { return x.symbol + "|" + x.side === key; })[0]; if (!r) return;
    qmCachePut([r], QM.meta);
    recOpenOnChart(r.symbol, "qm");
    QM.map = key; QM.mapSig = JSON.stringify([r.stage, r.plan]);
    setTimeout(function () { qmMapDraw(r, (QM.meta || {}).tf); }, 60);
  }
  document.addEventListener("dblclick", function (e) {
    var tr = e.target.closest ? e.target.closest("#qm-body tr[data-qm]") : null; if (!tr) return;
    if (e.target.closest("a,button")) return;
    e.preventDefault(); qmOpen(tr.getAttribute("data-qm"));
  });
  document.addEventListener("click", function (e) {
    if (!e.target.closest) return;
    var ib = e.target.closest("#qm-info-btn");
    if (ib) { var box = $("#qm-info"); if (box) { box.hidden = !box.hidden; ib.setAttribute("aria-expanded", box.hidden ? "false" : "true"); ib.classList.toggle("on", !box.hidden); } return; }
    var b = e.target.closest("#qm-tabs button[data-d]"); if (!b) return;
    QM.f = b.getAttribute("data-d"); try { localStorage.setItem("vsv_qm_f", QM.f); } catch (x) {} qmRender();
  });
  document.addEventListener("vsv:language", function () { if (QM.rows.length) qmRender(); });
  window.VSV_QM = { roadmap: qmRoadmap, openServer: qmOpenServer };

  /* ── 🎯 VSV READY (15.12): сетапи, що готуються до руху (банер готовності бота) ── */
  var RDY = { rows: [], meta: null, busy: false };
  /* ЧИСТА (15.12): лише монети в поточному напрямку банера готовності; банер без
     напрямку → нічого (вкладок Усі / LONG / SHORT / HOT більше немає). */
  function rdyBanner(rows, bias) {
    var dir = bias && bias.dir;
    if (dir !== "LONG" && dir !== "SHORT") return [];
    return (rows || []).filter(function (r) { return r && r.side === dir; });
  }
  var RDY_GRADE_COL = { "ВІДМІННИЙ": "#2dd4bf", "ХОРОШИЙ": "#4ade80", "СЕРЕДНІЙ": "#94a3b8" };
  function rdyScoreCell(r) {
    var v = Number(r.score); if (!isFinite(v)) return '<span class="muted">—</span>';
    var c = RDY_GRADE_COL[r.grade] || "#94a3b8", cls = String(r.cls || "C").toUpperCase();
    var sc = Math.max(0, Math.min(100, v)).toFixed(0);
    return '<span class="rec-score g-' + esc(cls) + '" style="--score:' + sc + ';--score-color:' + c + '" title="' + esc("Бал сетапу " + sc) + '">' +
      '<span class="rec-score-ring" role="img" aria-label="' + esc("Бал сетапу " + sc) + '"><i></i><b>' + sc + "</b></span>" +
      '<span class="rdy-grade" style="color:' + c + ';border-color:' + c + '">' + esc(r.grade || "") + "</span></span>";
  }
  function rdyLsCell(r) {
    var l = r.l == null ? null : Number(r.l), s = r.s == null ? null : Number(r.s);
    var bar = function (v, cls) { return '<span class="rdy-ls-bar ' + cls + '"><i style="width:' + Math.max(0, Math.min(100, v || 0)) + '%"></i></span>'; };
    return '<span class="rdy-ls"><span class="rdy-ls-r"><b class="pos">L</b>' + bar(l, "long") + '<span class="num">' + (l == null ? "—" : l) + "</span></span>" +
      '<span class="rdy-ls-r"><b class="neg">S</b>' + bar(s, "short") + '<span class="num">' + (s == null ? "—" : s) + "</span></span></span>";
  }
  function rdyFcCell(r) {
    var one = function (tf, v) {
      var cls = v === "LONG" ? "pos" : v === "SHORT" ? "neg" : "muted";
      var t = v === "LONG" ? "▲" : v === "SHORT" ? "▼" : v === "FLAT" ? "⚖" : "—";
      var agree = v && v === r.side;
      return '<span class="rdy-fc ' + cls + (agree ? " on" : "") + '">' + tf + " " + t + "</span>";
    };
    return one("1H", r.f1) + one("4H", r.f4);
  }
  function rdyRow(r) {
    var sd = r.side === "LONG", chg = r.chg == null ? null : Number(r.chg);
    var chgCls = chg == null ? "muted" : chg > 0 ? "pos" : chg < 0 ? "neg" : "muted";
    return '<tr class="qm-row rdy-row ' + (sd ? "qm-long" : "qm-short") + '" data-sym="' + esc(r.symbol) + '" title="Подвійний клік — відкрити на графіку">' +
      '<td class="sym"><span class="rec-symw">' + coinIcon(r.symbol) + '<span class="rec-sym">' + tvSym(r.symbol) + "</span></span></td>" +
      "<td>" + tradeSideHtml(r.side, true) + '<br><small class="muted">' + esc("перевага +" + (r.edge || 0) + " п.п.") + "</small></td>" +
      "<td>" + rdyScoreCell(r) + "</td><td>" + rdyLsCell(r) + "</td>" +
      '<td class="r pp-timer" data-since="' + Math.floor(r.since || 0) + '">' + (r.since ? ppTimer(r.since) : "—") + "</td>" +
      '<td class="r">' + qmFp(r.price) + '<br><small class="' + chgCls + '">' + (chg == null ? "—" : (chg > 0 ? "+" : "") + chg.toFixed(2) + "%") + "</small></td>" +
      "<td>" + rdyFcCell(r) + "</td></tr>";
  }
  function rdyRender() {
    var m = RDY.meta || {}, vis = rdyBanner(RDY.rows, m.bias);
    var tb = $("#rdy-body"); if (!tb) return;
    var bd = (m.bias || {}).dir, empty = m.enabled === false ? "Блок готовності вимкнено в боті" :
      (bd !== "LONG" && bd !== "SHORT") ? "Банер ринку без напрямку — сетапів за банером немає" : "Зараз немає сетапів, що готуються до руху";
    vsvPreserveScroll(tb, function () {
      tb.innerHTML = vis.length ? vis.map(rdyRow).join("") :
        '<tr><td colspan="7" class="muted">' + esc(empty) + "</td></tr>";
    });
    var bi = $("#rdy-bias");
    if (bi) bi.remove();   /* 28.12: банер «Ринок» прибрано */
    if (false) {
      var b = m.bias || {}, dir = b.dir;
      bi.className = "rdy-bias " + (dir === "LONG" ? "pos" : dir === "SHORT" ? "neg" : "muted");
      bi.title = recT("Напрямок банера готовності бота по всіх монетах");
      bi.innerHTML = '<span>' + esc("Ринок") + "</span> <b>" + (dir ? esc(dir) + "</b>" + (b.pct != null ? " " + Number(b.pct).toFixed(0) + "%" : "") : "⚖</b>");
    }
    var note = $("#rdy-note"), sc = m.scan || {};
    if (note) note.innerHTML = sc.ts ? "<span>" + esc("оновлено") + "</span> " + esc(locHM(sc.ts)) + (sc.interval_min ? " · <span>" + esc("кожні " + sc.interval_min + " хв") + "</span>" : "") : "";
  }
  function loadRdy() {
    var card = $("#rdy-card"); if (!card || RDY.busy || !pOk("sec_signals")) return Promise.resolve(null);
    RDY.busy = true;
    return api("/api/info/rdy").then(function (d) {
      if (!d || !d.ok) { if (SIG_SHOW.rdy) card.style.display = "none"; return d; }
      RDY.rows = d.rows || []; RDY.meta = d; card.style.display = ""; sigCountPaint();
      if (SIG_SHOW.rdy) rdyRender();
      return d;
    }).catch(function () { return null; }).then(function (d) { RDY.busy = false; return d; });
  }
  document.addEventListener("click", function (e) {
    if (!e.target.closest) return;
    var ib = e.target.closest("#rdy-info-btn");
    if (ib) { var box = $("#rdy-info"); if (box) { box.hidden = !box.hidden; ib.setAttribute("aria-expanded", box.hidden ? "false" : "true"); ib.classList.toggle("on", !box.hidden); } return; }
  });
  document.addEventListener("dblclick", function (e) {
    var tr = e.target.closest ? e.target.closest("#rdy-body tr[data-sym]") : null; if (!tr) return;
    if (e.target.closest("a,button")) return;
    e.preventDefault(); recOpenOnChart(tr.getAttribute("data-sym"), "rdy");
  });
  document.addEventListener("vsv:language", function () { if (RDY.rows.length) rdyRender(); });


  /* ── 🎢 23.12: Фаза імпульсу — етап пампу монети в таблиці Funding-моніторингу ── */
  var PMP_UA = { pre: ["i-clock-plain", "перед пампом", "warn"], ignite: ["i-pump", "старт пампу", "pos"], pump: ["i-trend", "памп іде", "pos"],
                 exhaust: ["i-flask", "виснаження", "neg"], drop: ["i-undo", "розворот", "muted"] };
  function fndPump(p) {
    var x = p && PMP_UA[p.stage];
    if (!x) return '<span class="muted" title="' + esc("Етапу пампу зараз немає") + '">—</span>';
    var v = (p.stage === "pre" || p.stage === "ignite") ? p.pre : p.exh;
    var tip = x[1] + ((p.parts || []).length ? " · " + p.parts.join(" · ") : "");
    var bar = v == null ? "" : '<span class="pmp-meter"><span class="pmp-bar ' + (p.stage === "pre" || p.stage === "ignite" ? "pre" : "exh") + '"><i style="width:' +
      Math.max(0, Math.min(100, Number(v) || 0)) + '%"></i></span><small class="num">' + Number(v).toFixed(0) + "</small></span>";
    return '<span class="pmp-stage ' + x[2] + '" title="' + esc(tip) + '">' + uiIcon(x[0], "pmp-ic") + "<span>" + esc(x[1]) + "</span></span>" + bar;
  }

  /* ── 💰 23.12: «Funding — моніторинг дисбалансу» на головній (дубль таблиці бота) ──
     Показ — за вибором у особистому кабінеті (`fund_show`, деф. вимк.). ✕ прибирає
     монету ЛИШЕ для цього користувача (`fund_hide`), у боті вона лишається. */
  var FND = { show: false, hide: [], rows: [], meta: null, busy: false, sig: "", open: new Set(), min: -1, thrOn: true, minEdit: false };
  var FND_ACC = "vsv_fnd_acc_open";
  function fndAccOpen() { try { return localStorage.getItem(FND_ACC) !== "0"; } catch (e) { return true; } }
  function fndAccApply() {
    var on = fndAccOpen(), body = $("#fnd-acc-body"), head = $("#fnd-head");
    if (body) body.style.display = on ? "" : "none";
    if (head) head.setAttribute("aria-expanded", on ? "true" : "false");
  }
  function fndAccToggle() { try { localStorage.setItem(FND_ACC, fndAccOpen() ? "0" : "1"); } catch (e) {} fndAccApply(); }
  var FND_STAGES = { watch: "👁 спостереження", accum: "📥 накопичення", pre: "⚡ перед-сигнал",
    entry: "🎯 вхід", brk: "📉 після зламу", pull: "↩ відкат", pentry: "⚡ вхід продовження",
    sqz: "🚀 після сквізу", sexh: "🔥 виснаження", sentry: "⚡ вхід на виснаженні",
    exit: "🏁 завершено", invalid: "✕ злам" };
  function fndN(x) { return x != null && isFinite(Number(x)) ? Number(x) : null; }
  function fndPct(v, d) {
    var n = fndN(v); if (n == null) return '<span class="muted">—</span>';
    return '<span class="' + (n > 0 ? "pos" : n < 0 ? "neg" : "muted") + '">' + (n > 0 ? "+" : "") + n.toFixed(d == null ? 2 : d) + "%</span>";
  }
  /* ЧИСТА: зміна за вікно; вікно ще не накрите історією → зміна від першого запису з тривалістю. */
  /* тривалість: до години — «N хв», далі «H год M хв» */
  function fndDur(sec) {
    var m = Math.round(Number(sec) / 60); if (!isFinite(m) || m < 0) return "";
    if (m < 60) return m + " хв";
    var h = Math.floor(m / 60), mm = m % 60;
    return mm ? h + " год " + mm + " хв" : h + " год";
  }
  function fndWin(v, v0, span, need, d) {
    if (fndN(v) != null) return fndPct(v, d);
    var sp = fndN(span);
    if (fndN(v0) != null && sp != null && sp >= 300 && sp < need)
      return '<span class="fnd-dim">' + fndPct(v0, d) + " <small>" + fndDur(sp) + "</small></span>";
    return '<span class="muted">—</span>';
  }
  function fndRate(v) { var n = fndN(v); return n == null ? "—" : (n > 0 ? "+" : "") + n.toFixed(3) + "%"; }
  function fndLeft(ms) {
    var s = Math.max(0, Math.floor((Number(ms) - Date.now()) / 1000));
    var p = function (n) { return String(n).padStart(2, "0"); };
    return p(Math.floor(s / 3600)) + ":" + p(Math.floor(s % 3600 / 60)) + ":" + p(s % 60);
  }
  /* 💰 23.12: етапи — кружечками, як у QM; основний сценарій і «після зламу» */
  var FND_PIPE = ["watch", "accum", "pre", "entry", "exit"], FND_PIPE_POST = ["brk", "pull", "pentry", "exit"];
  /* 🚀 23.12: «після сквізу» — вхід у бік натовпу на виснаженні руху */
  var FND_PIPE_SQZ = ["sqz", "sexh", "sentry", "exit"];
  var FND_IC = { watch: "i-eye", accum: "i-journal", pre: "i-clock-plain", entry: "i-check", exit: "i-flask",
    invalid: "i-x", brk: "i-trend", pull: "i-undo", pentry: "i-check", sqz: "i-pump", sexh: "i-clock-plain", sentry: "i-check" };
  var FND_UA = { watch: "спостереження", accum: "накопичення", pre: "перед-сигнал", entry: "вхід", exit: "завершено",
    invalid: "злам", brk: "після зламу", pull: "відкат", pentry: "вхід продовження",
    sqz: "після сквізу", sexh: "виснаження", sentry: "вхід на виснаженні" };
  function fndSteps(r) {
    var cur = r.stage, t = r.stage_t || {}, ST = r.sqz ? FND_PIPE_SQZ : (r.post ? FND_PIPE_POST : FND_PIPE);
    return '<span class="qm-steps fnd-steps">' + ST.map(function (k, i) {
      var inv = cur === "invalid" && k === "exit", on = t[k] != null || inv || k === cur, c = k === cur || inv;
      var tip = esc(FND_UA[inv ? "invalid" : k]) + (t[k] ? " · " + locFull(t[k]) : "");
      return '<span class="qm-step' + (on ? " on" : "") + (c ? " cur" : "") + (inv ? " inv" : "") + '" title="' + tip + '" role="img" aria-label="' + esc(FND_UA[inv ? "invalid" : k]) + '">' +
        uiIcon(FND_IC[inv ? "invalid" : k], "qm-step-ic") + "</span>" + (i < ST.length - 1 ? '<i class="qm-ln' + (t[ST[i + 1]] != null || ST[i + 1] === cur ? " on" : "") + '"></i>' : "");
    }).join("") + "</span>";
  }
  /* фандінг — як на сервері: зараз + зміна за 1 год, смуга 0 → максимум (риска — старт) */
  function fndFund(r) {
    var cur = fndN(r.rate), f0 = fndN(r.f0), fx = fndN(r.fmax), d1 = fndN(r.f_1h);
    var top = Math.max(Math.abs(fx || 0), Math.abs(cur || 0), Math.abs(f0 || 0), 1e-9);
    var w = function (v) { return v == null ? 0 : Math.max(0, Math.min(100, Math.abs(v) / top * 100)); };
    var cls = function (v) { return v == null ? "muted" : v < 0 ? "neg" : "pos"; };
    var tip = "Фандінг на старті " + fndRate(f0) + (r.f0_t ? " (" + locFull(r.f0_t) + ")" : "") + " · зараз " + fndRate(cur) +
      " · максимум " + fndRate(fx) + (r.fmax_t ? " (" + locFull(r.fmax_t) + ")" : "") +
      (d1 != null ? " · за 1 год " + (d1 > 0 ? "+" : "") + d1.toFixed(3) + " п.п." : "");
    return '<div class="fnd-fund" title="' + esc(tip) + '"><div class="fnd-fund-v"><b class="' + cls(cur) + '">' + fndRate(cur) + "</b>" +
      (d1 != null ? '<span class="fnd-fund-d">' + (d1 > 0 ? "+" : "") + d1.toFixed(3) + "</span>" : "") + "</div>" +
      '<div class="fnd-fund-bar"><i style="width:' + w(cur).toFixed(1) + '%"></i>' +
      (f0 != null ? '<s style="left:' + w(f0).toFixed(1) + '%"></s>' : "") + "</div>" +
      '<div class="fnd-fund-l"><span><span>старт</span> <b>' + fndRate(f0) + '</b></span><span><span>макс</span> <b class="fnd-fund-mx ' + cls(fx) + '">' + fndRate(fx) + "</b></span></div></div>";
  }
  /* бал — у вигляді VSV Score: кільце + клас */
  var FND_PART_UA = { funding: "фандінг", oi: "OI", ls: "L/S", price: "ціна / SMC", volume: "обсяг / тиск", liq: "ліквідації (оцінка)", basis: "базис" };
  function fndScore(r) {
    var v = fndN(r.score); if (v == null) return '<span class="muted fnd-why">ще рахується</span>';
    var grade = v >= 75 ? "A" : v >= 60 ? "B" : "C", c = v >= 75 ? "#00e676" : v >= 60 ? "#facc15" : "#94a3b8";
    var tip = ["Бал дисбалансу " + v.toFixed(0) + (r.band ? " · " + r.band : "")];
    Object.keys(r.parts || {}).forEach(function (k) { tip.push((FND_PART_UA[k] || k) + ": " + Math.round(Number(r.parts[k]) * 100) + "%"); });
    if ((r.missing || []).length) tip.push("немає даних: " + r.missing.map(function (k) { return FND_PART_UA[k] || k; }).join(", "));
    var sc = Math.max(0, Math.min(100, v)).toFixed(0);
    return '<span class="rec-score g-' + grade + '" style="--score:' + sc + ';--score-color:' + c + '" title="' + esc(tip.join("\n")) + '"><span class="rec-score-ring" role="img" aria-label="Score ' + sc + '"><i></i><b>' + v.toFixed(0) + '</b></span><span class="rec-grade g-' + grade + '">' + grade + '</span><span class="rec-score-spark" aria-hidden="true"><i></i><i></i><i></i></span></span>';
  }
  /* «Вхід (тінь)»: угоди ще немає → на що чекаємо */
  var FND_WAIT = {
    watch: ["i-eye", "чекаємо накопичення", "Фандінг уже екстремальний — чекаємо, коли натовп набиратиме позиції (OI росте, ціна йде за натовпом)"],
    accum: ["i-journal", "чекаємо виснаження", "Натовп набирає позиції — чекаємо, коли рух за натовпом видихнеться (немає нового екстремуму, OI перестає рости)"],
    pre: ["i-clock-plain", "чекаємо злам 15m", "Рух видихнувся — вхід лише на зламі структури 15m (MSS) проти натовпу"],
    brk: ["i-trend", "чекаємо відкат", "Дисбаланс знято без сквізу, ціна йде за натовпом — чекаємо відкат проти руху"],
    pull: ["i-undo", "чекаємо злам відкату", "Відкат є — вхід на закритті 15m за рівнем зламу відкату"],
    sqz: ["i-pump", "чекаємо виснаження", "Сквіз пройшов без нас — чекаємо, коли вершина перестане оновлюватись"],
    sexh: ["i-clock-plain", "чекаємо злам 15m", "Рух сквізу видихнувся — вхід на закритті 15m за рівнем зламу"],
    invalid: ["i-x", "сценарій зламано", "Дисбаланс зник без сигналу на вхід"],
    exit: ["i-flask", "завершено", "Сценарій завершено"]
  };
  function fndEntry(r) {
    var tr = r.trade;
    if (tr) {
      var rr = fndN(tr.r);
      return qmFp(tr.entry) + '<br><small class="' + (rr == null ? "muted" : rr >= 0 ? "pos" : "neg") + '">' +
        (rr == null ? "<span>тінь відкрита</span>" : (rr >= 0 ? "+" : "") + rr.toFixed(2) + "R") + "</small>";
    }
    var w = FND_WAIT[r.stage] || FND_WAIT.watch;
    return '<span class="fnd-wait" title="' + esc(w[2]) + '">' + uiIcon(w[0], "inline-ic") + "<span>" + esc(w[1]) + "</span></span>";
  }
  function fndWinTxt(v, v0, span, need, d) {
    var h = fndWin(v, v0, span, need, d);
    return h.indexOf("—") >= 0 && fndN(v) == null ? '<span class="muted fnd-why" title="Історії ще замало для цього вікна">збір</span>' : h;
  }
  /* 📈 графіки фандінгу / ціни / OI за 24 год — у випадаючому рядку (один клік) */
  function fndChart(P0, idx, col, title, fmt, zero) {
    var P = (P0 || []).map(function (p) { return [fndN(p[0]), fndN(p[idx])]; }).filter(function (p) { return p[0] != null && p[1] != null; });
    if (P.length < 3) return '<div class="fnd-ch"><div class="fnd-ch-h"><span>' + esc(title) + '</span></div><div class="fnd-ch-e">' + esc("набираємо історію") + "</div></div>";
    var W = 300, H = 64, L = 3, R = 3, T = 5, B = 5;
    var dlo = Math.min.apply(null, P.map(function (p) { return p[1]; })), dhi = Math.max.apply(null, P.map(function (p) { return p[1]; }));
    var lo = dlo, hi = dhi;
    if (zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    var flip = zero && fndFundFlip(P);
    var k = (hi - lo) || Math.abs(hi) || 1, t0 = P[0][0], t1 = P[P.length - 1][0], kt = (t1 - t0) || 1;
    var X = function (t) { return (L + (t - t0) / kt * (W - L - R)).toFixed(1); }, Y = function (y) { return (T + (flip ? (y - lo) : (hi - y)) / k * (H - T - B)).toFixed(1); };
    var pts = P.map(function (p) { return X(p[0]) + "," + Y(p[1]); }).join(" ");
    var z = zero && lo < 0 && hi > 0 ? '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(0) + '" y2="' + Y(0) + '" stroke="#4b5563" stroke-dasharray="3 3"/>' : "";
    var last = P[P.length - 1][1], first = P[0][1], ch = first ? (last - first) / Math.abs(first) * 100 : null;
    return '<div class="fnd-ch"><div class="fnd-ch-h"><span>' + esc(title) + '</span><b style="color:' + col + '">' + fmt(last) + "</b>" +
      (ch != null && isFinite(ch) && !zero ? '<span class="' + (ch >= 0 ? "pos" : "neg") + '">' + (ch >= 0 ? "+" : "") + ch.toFixed(2) + "%</span>" : "") + "</div>" +
      '<svg viewBox="0 0 ' + W + " " + H + '" width="100%" height="' + H + '" preserveAspectRatio="none">' + z +
      '<polyline points="' + pts + '" fill="none" stroke="' + col + '" stroke-width="1.4" vector-effect="non-scaling-stroke"/>' +
      '<circle cx="' + X(t1) + '" cy="' + Y(last) + '" r="2.4" fill="' + col + '"/></svg>' +
      (zero ? '<div class="fnd-ch-f"><span>' + locHM(t0) + " · <span>" + esc("пік") + "</span> " + fmt(fndFundEnds(P)[0]) + "</span><span><span>" + esc("найслабше") + "</span> " + fmt(fndFundEnds(P)[1]) + " · " + locHM(t1) + "</span></div></div>"
        : '<div class="fnd-ch-f"><span>' + locHM(t0) + " · min " + fmt(dlo) + "</span><span>max " + fmt(dhi) + " · " + locHM(t1) + "</span></div></div>");
  }
  // 22.12: фандінг — вісь за силою дисбалансу (негативний: глибше = вище); дзеркало fwFundFlip бота.
  function fndFundFlip(P) {
    var neg = 0, pos = 0;
    P.forEach(function (p) { if (p[1] < 0) neg += -p[1]; else pos += p[1]; });
    return neg > pos;
  }
  function fndFundEnds(P) {
    var flip = fndFundFlip(P), v = P.map(function (p) { return p[1]; });
    return flip ? [Math.min.apply(null, v), Math.max.apply(null, v)] : [Math.max.apply(null, v), Math.min.apply(null, v)];
  }
  function fndCharts(r) {
    var fr = function (v) { return (v > 0 ? "+" : "") + Number(v).toFixed(3) + "%"; };
    var fo = function (v) { return "$" + fmtVol(v); };
    return '<tr class="fnd-x" data-fndx="' + esc(r.symbol) + '"><td colspan="15"><div class="fnd-charts">' +
      fndChart(r.spark, 1, "#fbbf24", "Фандінг", fr, true) + fndChart(r.spark, 2, "#93c5fd", "Ціна", fmtPrice) +
      fndChart(r.spark, 3, "#a78bfa", "OI", fo) + "</div>" + fndSee(r) + '<div class="fnd-x-note muted">' + esc("за 24 год · подвійний клік по рядку — головний графік монети") + "</div></td></tr>";
  }
  /* 23.12: поля з таблиці бота — базис, натовп L/S, структура 15m, обсяг / тиск */
  function fndBasis(m) {
    var b = fndN(m.basis), d = fndN(m.basis_1h);
    if (b == null) return '<span class="muted fnd-why" title="Базис ще не порахований">збір</span>';
    return '<span title="' + esc("Базис: перп проти споту (mark − index)") + '">' + (b > 0 ? "+" : "") + b.toFixed(3) + "%</span>" +
      (d != null ? '<br><small title="' + esc("Зміна базису за 1 год") + '">' + fndPct(d, 3) + "</small>" : "");
  }
  function fndCrowd(r) {
    var b = fndN(r.ls_buy);
    if (b == null) return '<span class="muted fnd-why" title="' + esc("Співвідношення Long/Short ще не завантажене") + '">збір</span>';
    var sh = r.crowd === "SHORT" ? 1 - b : b;
    return '<span title="' + esc("Частка рахунків натовпу (Long/Short ratio Bybit)") + '">' + Math.round(sh * 100) + "%</span><br><small class=\"muted\">" + esc(r.crowd || "") + "</small>";
  }
  function fndMiniIcon(id) { return uiIcon(id, "fnd-ic"); }
  function fndPending(tip) {
    return '<span class="muted fnd-why fnd-pending" title="' + esc(tip || "Свічки 15m ще не завантажені") + '">' + fndMiniIcon("i-clock-plain") + "<span>15m</span></span>";
  }
  function fndStruct(r) {
    var short = r.side === "SHORT";
    if (r.sqz && r.sqz_v) {
      var q = r.sqz_v;
      if (fndN(q.ext) == null) return fndPending();
      var c = ['<span class="fnd-struct-line" title="' + esc(short ? "вершина сквізу (стоп — за нею)" : "дно сквізу (стоп — за ним)") + '">' + fndMiniIcon(short ? "i-long" : "i-short") + "<span>" + qmFp(q.ext) + " · " + (q.no_ext || 0) + " св.</span></span>"];
      if (fndN(q.pump_exh) != null) c.push('<span class="fnd-struct-line ' + (q.exh_src === "pump" ? "warn" : "muted") + '" title="' + esc("Фаза імпульсу: бал виснаження") + '">' + fndMiniIcon("i-pump") + "<span>" + Number(q.pump_exh).toFixed(0) + "</span></span>");
      c.push(q.mss ? '<span class="fnd-struct-line pos" title="' + esc("злам 15m за рівнем") + '">' + fndMiniIcon("i-check") + "<span>злам " + qmFp(q.mss_level) + "</span></span>"
        : '<span class="fnd-struct-line muted" title="' + esc("вхід — закриття 15m за рівнем зламу") + '">' + fndMiniIcon("i-qm-mss") + "<span>злам " + (fndN(q.mss_level) != null ? qmFp(q.mss_level) : "") + "</span></span>");
      return c.join("<br>");
    }
    if (r.post && r.post_v) {
      var v = r.post_v;
      if (fndN(v.ext) == null) return fndPending();
      var a = ['<span class="fnd-struct-line" title="' + esc("екстремум тренду після зламу") + '">' + fndMiniIcon(short ? "i-short" : "i-long") + "<span>" + qmFp(v.ext) + "</span></span>"];
      if (fndN(v.pull_hi) != null) a.push('<span class="fnd-struct-line warn" title="' + esc("вершина відкату (стоп — за нею)") + '">' + fndMiniIcon("i-undo") + "<span>" + qmFp(v.pull_hi) + "</span></span>");
      a.push(v.mss_t ? '<span class="fnd-struct-line pos" title="' + esc("злам відкату — закриття 15m за рівнем") + '">' + fndMiniIcon("i-check") + "<span>злам " + qmFp(v.level) + "</span></span>"
        : '<span class="fnd-struct-line muted" title="' + esc("вхід — закриття 15m за рівнем зламу відкату") + '">' + fndMiniIcon("i-qm-mss") + "<span>злам " + (fndN(v.level) != null ? qmFp(v.level) : "") + "</span></span>");
      return a.join("<br>");
    }
    var st = r.st || {};
    if (fndN(st.ext) == null) return fndPending("Свічки 15m ще не завантажені");
    var lo = r.side === "LONG";
    var b = ['<span class="fnd-struct-line" title="' + esc(lo ? "свічок 15m без нового мінімуму" : "свічок 15m без нового максимуму") + '">' + fndMiniIcon(lo ? "i-short" : "i-long") + "<span>" + (st.no_ext || 0) + " св.</span></span>"];
    if (st.sweep) b.push('<span class="fnd-struct-line warn" title="' + esc("зняття ліквідності за попереднім свінгом") + '">' + fndMiniIcon("i-path") + "<span>sweep</span></span>");
    b.push(st.mss ? '<span class="fnd-struct-line pos" title="' + esc("злам свінгу 15m (MSS)") + '">' + fndMiniIcon("i-check") + "<span>MSS</span></span>"
      : '<span class="fnd-struct-line muted" title="' + esc("MSS: закриття 15m за рівнем") + '">' + fndMiniIcon("i-qm-mss") + "<span>MSS " + (fndN(st.mss_level) != null ? qmFp(st.mss_level) : "") + "</span></span>");
    return b.slice(0, 2).join(" · ") + "<br><small>" + b.slice(2).join(" · ") + "</small>";
  }
  function fndVol(r) {
    var vx = fndN(r.vol_x), pr = fndN(r.press);
    if (vx == null && pr == null) return fndPending("Свічки 15m ще не завантажені");
    return '<span title="' + esc("Обсяг останньої свічки 15m від середнього") + '">' + (vx != null ? "×" + vx.toFixed(1) : "") + "</span>" +
      (pr != null ? '<br><small class="' + (pr > 0 ? "pos" : pr < 0 ? "neg" : "muted") + '" title="' + esc("Тиск свічок: + покупці, − продавці (оцінка)") + '">' + (pr > 0 ? "+" : "") + pr.toFixed(2) + "</small>" : "");
  }
  /* розгорнутий рядок: що бачить алгоритм + хронологія (як у боті) */
  var FND_NEXT = {
    watch: "далі — накопичення: фандінг екстремальний або гіршає, OI росте, ціна йде за натовпом",
    accum: "далі — перед-сигнал: ціна ≥ 3 свічки 15m не оновлює екстремум, OI / фандінг / базис розвертаються",
    pre: "далі — вхід: злам структури 15m (MSS) проти натовпу",
    entry: "тінь веде вхід до цілі 2R, стопу або зняття дисбалансу (до 24 год)",
    brk: "дисбаланс знято без сквізу — далі відкат проти тренду ≥ 1·ATR(15m)",
    pull: "далі — вхід продовження: закриття 15m за рівнем зламу відкату, стоп за вершиною відкату",
    pentry: "тінь веде вхід продовження до цілі 2R або стопу (до 24 год)",
    sqz: "сквіз пройшов без нас — далі виснаження: вершина ≥ 3 свічки 15m не оновлюється, Фаза імпульсу не каже «рух живий»",
    sexh: "далі — вхід на виснаженні: закриття 15m за рівнем зламу, стоп за вершиною сквізу",
    sentry: "тінь веде вхід на виснаженні до цілі 2R або стопу (до 24 год)"
  };
  function fndSee(r) {
    var m = r.m || {}, a = [];
    var crowd = '<span>Натовп</span> <b>' + esc(r.crowd || "") + "</b> · <span>фандінг</span> " + fndRate(r.rate);
    if (fndN(r.pctl) != null) crowd += " · <span>екстремальніший за</span> " + Math.round((1 - r.pctl) * 100) + "% <span>історії</span>";
    if (r.streak) crowd += " · " + r.streak + " <span>розрахунків поспіль</span>";
    a.push(crowd + " · <span>шукаємо</span> " + tradeSideHtml(r.side, true));
    if (r.sqz && r.sqz_v && fndN(r.sqz_v.move) != null)
      a.push("<span>Після сквізу: ціна від входу в моніторинг пішла проти натовпу на</span> " + fndPct(-r.sqz_v.move) + " <span>— шукаємо вхід на виснаженні руху</span>");
    if (r.post && r.post_v && fndN(r.post_v.move) != null)
      a.push("<span>Після зламу: ціна від входу в моніторинг</span> " + fndPct(r.post_v.move) + " <span>за натовпом — шукаємо вхід за трендом після відкату</span>");
    if (fndN(r.vol24h) != null) a.push("<span>Обіг 24 год</span> $" + fmtVol(r.vol24h));
    if (FND_NEXT[r.stage]) a.push("<span>" + esc(FND_NEXT[r.stage]) + "</span>");
    var ev = (r.events || []).slice().reverse().map(function (e) {
      return '<div class="fnd-ev"><span class="fnd-ev-t">' + (e.t ? locDM(e.t) + " " + locHM(e.t) : "") + "</span><b>" + esc(FND_UA[e.stage] || e.stage || "") + "</b>" +
        (e.why ? " <span>" + esc(e.why) + "</span>" : "") + "</div>";
    }).join("");
    return '<div class="fnd-see">' + a.map(function (x) { return "<div>• " + x + "</div>"; }).join("") + "</div>" +
      (ev ? '<div class="fnd-ev-h">' + esc("Хронологія") + "</div>" + ev : "");
  }
  function fndRow(r) {
    var m = r.m || {}, sd = r.side === "LONG", open = FND.open.has(r.symbol);
    return '<tr class="fnd-row st-' + esc(r.stage || "") + " " + (sd ? "qm-long" : "qm-short") + (open ? " open" : "") + '" data-sym="' + esc(r.symbol) + '">' +
      '<td class="sym"><span class="rec-symw"><span class="fnd-caret">' + uiIcon("i-chevron", "fnd-caret-ic") + "</span>" + coinIcon(r.symbol) + '<span class="rec-sym">' + tvSym(r.symbol) + "</span></span><br><small class=\"muted\">" +
        (r.sqz ? "<span>після сквізу</span>" : r.post ? "<span>після зламу</span>" : "<span>натовп</span> " + esc(r.crowd || "")) + " → " + tradeSideHtml(r.side, true) + "</small></td>" +
      "<td>" + fndSteps(r) + (r.repeat ? '<small class="warn fnd-repeat" title="Повтор сценарію">' + uiIcon("i-redo", "fnd-ic") + "<span>" + r.repeat + "</span></small>" : "") + '<br><small class="muted">' + esc(FND_UA[r.stage] || r.stage_ua || "") + "</small></td>" +
      "<td>" + fndFund(r) + "</td>" +
      '<td class="r"><span class="fnd-next" data-next="' + (Number(r.next_ms) || 0) + '">' + (r.next_ms ? fndLeft(r.next_ms) : "") + "</span></td>" +
      '<td class="r">' + fndWinTxt(m.oi_1h, m.oi_0, m.span, 3600, 1) + "<br><small>" + fndWinTxt(m.oi_4h, m.oi_1h != null ? m.oi_0 : null, m.span, 14400, 1) + "</small></td>" +
      '<td class="r">' + fndWinTxt(m.p_1h, m.p_0, m.span, 3600) + "<br><small>" + fndWinTxt(m.p_4h, m.p_1h != null ? m.p_0 : null, m.span, 14400) + "</small></td>" +
      '<td class="r">' + fndBasis(m) + "</td>" +
      '<td class="r">' + fndCrowd(r) + "</td>" +
      "<td>" + fndStruct(r) + "</td>" +
      '<td class="r">' + fndVol(r) + "</td>" +
      '<td class="r">' + fndScore(r) + "</td>" +
      "<td>" + fndPump(r.pump) + "</td>" +
      "<td>" + fndEntry(r) + "</td>" +
      '<td class="r pp-timer" data-since="' + Math.floor(r.since || 0) + '">' + (r.since ? ppTimer(r.since) : "") + "</td>" +
      '<td class="r"><button type="button" class="fnd-del" data-fndhide="' + esc(r.symbol) + '" title="Прибрати монету лише для себе (у боті вона лишається)" aria-label="Прибрати монету з моніторингу">' + uiIcon("i-x") + '</button></td></tr>' +
      (open ? fndCharts(r) : "");
  }
  function fndRender() {
    var card = $("#fnd-card"), tb = $("#fnd-body"); if (!card || !tb) return;
    var on = FND.show && pOk("sec_signals") && FND.meta;
    card.style.display = on ? "" : "none";
    var nav = $("#nav-funding"); if (nav) nav.hidden = !on;
    fndAccApply();
    if (!on) return;
    var m = FND.meta || {}, rows = FND.rows || [];
    var sig = JSON.stringify(rows.map(function (r) { return [r.symbol, r.stage, r.rate, r.fmax, r.next_ms, r.m, r.score, r.trade && [r.trade.entry, r.trade.r], r.since, r.repeat, r.f_1h, r.parts, r.pump && [r.pump.stage, r.pump.pre, r.pump.exh], FND.open.has(r.symbol) && r.spark]; })) + "|" + (m.enabled === false);
    if (sig !== FND.sig) {
      FND.sig = sig;
      vsvPreserveScroll(tb, function () {
        tb.innerHTML = rows.length ? rows.map(fndRow).join("") :
          '<tr><td colspan="15" class="muted">' + esc(m.enabled === false ? "Моніторинг фандінгу вимкнено в боті" : (Number(m.below_min) ? "Немає монет із фандінгом за вашим порогом" : "Зараз немає монет з екстремальним фандінгом")) + "</td></tr>";
      });
    }
    var note = $("#fnd-note");
    var bm = Number(m.below_min) || 0;
    if (note) note.innerHTML = "<span>" + esc("монет") + "</span> " + rows.length + (bm ? " · <span>" + esc("нижче порогу") + "</span> " + bm : "") + (m.ts ? " · <span>" + esc("оновлено") + "</span> " + esc(locHM(m.ts)) : "");
    fndMinPaint();
    var uh = $("#fnd-unhide"), n = (FND.hide || []).length;
    if (uh) { uh.style.display = n ? "" : "none"; uh.innerHTML = n ? "<span>" + esc("приховано") + "</span> " + n + " · <span>" + esc("показати всі") + "</span>" : ""; }
  }
  function loadFund() {
    if (!FND.show || !pOk("sec_signals")) { FND.meta = null; fndRender(); return Promise.resolve(null); }
    if (FND.busy) return Promise.resolve(null);
    FND.busy = true;
    return api("/api/info/funding").then(function (d) {
      if (d && d.ok) { FND.rows = d.rows || []; FND.meta = d; if (Array.isArray(d.hidden)) FND.hide = d.hidden; fndThrTake(d); }
      fndRender(); return d;
    }).catch(function () { return null; }).then(function (d) { FND.busy = false; return d; });
  }
  function fndApplyMine(d) {
    if (!d) return;
    var was = FND.show;
    FND.show = !!d.fund_show;
    if (Array.isArray(d.fund_hide)) FND.hide = d.fund_hide.slice();
    fndThrTake(d);
    if (FND.show && !was) loadFund(); else if (!FND.show) fndRender();
  }
  /* 💰 27.12: особистий поріг таблиці ЗІ ЗНАКОМ (деф. −1 %) + тумблер (деф. увімк.).
     −1 → лише монети з фандінгом −1 і далі (−1.1, −2…); +1 → +1 і вище; 0 — усі. */
  function fndThrTake(d) {
    if (!d) return;
    if (d.fund_thr != null && !FND.minEdit) FND.min = Number(d.fund_thr);
    if (d.fund_thr_on != null) FND.thrOn = !!d.fund_thr_on;
  }
  function fndMinNorm(v) {
    var x = parseFloat(String(v == null ? "" : v).replace(",", ".").replace("−", "-"));
    if (!isFinite(x)) return -1;
    return Math.max(-10, Math.min(10, Math.round(x * 10000) / 10000));
  }
  function fndMinPaint() {
    var el = $("#fnd-min"), tg = $("#fnd-thr-on");
    var on = FND.thrOn !== false, v = FND.min == null ? -1 : Number(FND.min);
    if (tg) { tg.setAttribute("aria-pressed", on ? "true" : "false"); tg.classList.toggle("on", on); }
    if (!el) return;
    var lb = el.closest(".fnd-min"); if (lb) { lb.classList.toggle("on", on && v !== 0); lb.classList.toggle("off", !on); }
    el.disabled = !on;
    if (FND.minEdit || document.activeElement === el) return;
    el.value = String(v);
  }
  function fndMinSave() {
    var el = $("#fnd-min"); if (!el) return;
    var v = fndMinNorm(el.value); FND.minEdit = false;
    if (v === Number(FND.min)) { fndMinPaint(); return; }
    FND.min = v; fndMinPaint();
    saveMine({ fund_thr: v }).then(function () { FND.sig = ""; loadFund(); });
  }
  function fndThrToggle() {
    FND.thrOn = FND.thrOn === false; fndMinPaint();
    saveMine({ fund_thr_on: FND.thrOn }).then(function () { FND.sig = ""; loadFund(); });
  }
  document.addEventListener("input", function (e) { if (e.target && e.target.id === "fnd-min") FND.minEdit = true; });
  document.addEventListener("change", function (e) { if (e.target && e.target.id === "fnd-min") fndMinSave(); });
  document.addEventListener("keydown", function (e) {
    if (!e.target || e.target.id !== "fnd-min") return;
    if (e.key === "Enter") { e.preventDefault(); e.target.blur(); }
    if (e.key === "Escape") { FND.minEdit = false; e.target.blur(); fndMinPaint(); }
  });
  setInterval(function () { document.querySelectorAll(".fnd-next[data-next]").forEach(function (el) { var v = Number(el.getAttribute("data-next")); if (v > 0) el.textContent = fndLeft(v); }); }, 1000);
  setInterval(function () { if (!document.hidden && FND.show) loadFund(); }, 15000);
  document.addEventListener("click", function (e) {
    if (!e.target.closest) return;
    var ah = e.target.closest("#fnd-head");
    if (ah && !e.target.closest("button,a,input,select,label")) { fndAccToggle(); return; }
    var ib = e.target.closest("#fnd-info-btn");
    if (ib) { var box = $("#fnd-info"); if (box) { box.hidden = !box.hidden; ib.setAttribute("aria-expanded", box.hidden ? "false" : "true"); ib.classList.toggle("on", !box.hidden); } return; }
    var del = e.target.closest("[data-fndhide]");
    if (del) {
      var S = del.getAttribute("data-fndhide");
      FND.rows = FND.rows.filter(function (r) { return r.symbol !== S; }); FND.sig = ""; fndRender();
      saveMine({ fund_hide: { symbol: S, on: true } }).then(function () { loadFund(); });
      return;
    }
    if (e.target.closest("#fnd-thr-on")) { fndThrToggle(); return; }
    if (e.target.closest("#fnd-unhide")) { saveMine({ fund_unhide_all: true }).then(function () { FND.sig = ""; loadFund(); }); }
  });
  document.addEventListener("keydown", function (e) {
    var h = e.target && e.target.closest ? e.target.closest("#fnd-head") : null;
    if (!h || e.target !== h || (e.key !== "Enter" && e.key !== " ")) return;
    e.preventDefault(); fndAccToggle();
  });
  /* один клік — графіки фандінгу (з затримкою, щоб подвійний клік не перемикав двічі), подвійний — головний графік */
  var fndClickT = null;
  document.addEventListener("click", function (e) {
    var tr = e.target.closest ? e.target.closest("#fnd-body tr.fnd-row[data-sym]") : null; if (!tr) return;
    if (e.target.closest("a,button,input,select")) return;
    var S = tr.getAttribute("data-sym");
    clearTimeout(fndClickT);
    fndClickT = setTimeout(function () { if (FND.open.has(S)) FND.open.delete(S); else FND.open.add(S); FND.sig = ""; fndRender(); }, 230);
  });
  document.addEventListener("dblclick", function (e) {
    var tr = e.target.closest ? e.target.closest("#fnd-body tr.fnd-row[data-sym]") : null; if (!tr) return;
    if (e.target.closest("a,button")) return;
    clearTimeout(fndClickT);
    e.preventDefault(); var S = tr.getAttribute("data-sym"); recOpenOnChart(S, "fund"); fmOpen(S);
  });
  document.addEventListener("vsv:language", function () { FND.sig = ""; fndRender(); });

  /* 🗺 24.12: КАРТА FUNDING-МОНІТОРИНГУ НА ГРАФІКУ (подвійний клік по монеті
     таблиці Funding). Крива фандінгу — окрема шкала внизу графіка, точки
     прив'язані до свічок; етапи (накопичення / виснаження / вхід / злам / сквіз /
     вихід) — підписи з часом і ціною; вхід — об'єкт Long/Short із SL і ціллю.
     Крива оновлюється, поки монета відкрита на графіку; інша монета → карту знято. */
  var FM = { sym: "", map: null, series: null, chart: null, zero: null, sig: "" };
  var FM_COL = { watch: "#8a94a6", accum: "#f5b83d", pre: "#ff9800", entry: "#00e676", exit: "#35c5d3",
    brk: "#ff5d5d", pull: "#f5b83d", pentry: "#ff1744", sqz: "#e040fb", sexh: "#ff9800", sentry: "#ff1744", invalid: "#8a94a6" };
  var FM_UA = { scan: "💰 зі сканера", watch: "👁 у моніторингу", accum: "📥 накопичення", pre: "⚡ виснаження",
    cand: "🎯 кандидат", entry: "🎯 вхід", exit: "🏁 вихід", brk: "📉 злам", pull: "↩ відкат", pentry: "⚡ вхід (продовження)",
    sqz: "🚀 сквіз", sexh: "🔥 виснаження", sentry: "⚡ вхід (на виснаженні)", invalid: "✕ злам" };
  /* ЧИСТА (24.12): крива фандінгу, ВМОНТОВАНА у свічки — значення на КОЖНІЙ свічці
     графіка: усередині свічки — останній семпл монітора; між семплами — останнє
     відоме значення; до семплів — історія розрахунків (ставка, розрахована в
     момент T, діяла протягом періоду, що закінчився в T). Свічки поза даними — без точки. */
  function fmCurve(curve, ohlc, hist) {
    if (!ohlc || !ohlc.length) return [];
    var pts = [];
    (curve || []).forEach(function (x) { var t = Number(x[0]), v = Number(x[1]); if (isFinite(t) && isFinite(v)) pts.push([t, v]); });
    pts.sort(function (a, b) { return a[0] - b[0]; });
    var hs = [];
    (hist || []).forEach(function (x) { var t = Number(x[0]), v = Number(x[1]); if (isFinite(t) && t > 0 && isFinite(v)) hs.push([t, v]); });
    hs.sort(function (a, b) { return a[0] - b[0]; });
    var step = 8 * 3600;
    if (hs.length > 1) { var ds = []; for (var k = 1; k < hs.length; k++) ds.push(hs[k][0] - hs[k - 1][0]); ds.sort(function (a, b) { return a - b; }); step = ds[Math.floor(ds.length / 2)] || step; }
    var s0 = pts.length ? pts[0][0] : Infinity, h0 = hs.length ? hs[0][0] - step : Infinity;
    var start = Math.min(s0, h0), out = [], j = 0, hj = 0, last = null, n = ohlc.length;
    for (var i = 0; i < n; i++) {
      var b0 = Number(ohlc[i].time), b1 = i + 1 < n ? Number(ohlc[i + 1].time) : Infinity, v = null;
      if (b1 <= start) continue;
      while (j < pts.length && pts[j][0] < b1) { v = pts[j][1]; j++; }
      if (v == null && b0 < s0 && hs.length) {
        while (hj < hs.length && hs[hj][0] <= b0) hj++;
        if (hj < hs.length) v = hs[hj][1];
      }
      if (v == null) v = last;
      if (v == null) continue;
      last = v; out.push({ time: b0, value: v });
    }
    return out;
  }
  function fmPxAt(t, ohlc) {
    if (!ohlc || !ohlc.length) return null;
    var bt = snapSec(t, ohlc);
    for (var i = ohlc.length - 1; i >= 0; i--) if (ohlc[i].time === bt) return ohlc[i].close;
    return null;
  }
  /* ЧИСТА: етапи й вхід → об'єкти накладки + позиція */
  function fmItems(m, ohlc) {
    var items = [], pos = null, seen = {};
    (m.events || []).forEach(function (ev) {
      if (!ev || !ev.t || ev.stage === "scan" && seen.scan) return;
      if (ev.stage === "exit" && m.trade && m.trade.exit_t) return;   // вихід угоди підписаний нижче (з R)
      var key = ev.stage + "|" + Math.round(ev.t / 60); if (seen[key]) return; seen[key] = 1; seen[ev.stage] = 1;
      var px = fmPxAt(ev.t, ohlc); if (px == null) return;
      var col = FM_COL[ev.stage] || "#8a94a6";
      var up = ["accum", "pre", "sqz", "sexh", "sentry"].indexOf(ev.stage) >= 0;
      items.push({ type: "text", chip: 1, dir: up ? "above" : "below", t1: ev.t, p1: px,
        text: (FM_UA[ev.stage] || ev.stage) + " · " + locHM(ev.t), color: col });
    });
    var tr = m.trade;
    if (tr && tr.entry && tr.sl && tr.tp && tr.t) {
      var sd = (m.side || tr.side) === "LONG";
      pos = { type: sd ? "long" : "short", entry: tr.entry, stop: tr.sl, target: tr.tp,
        time: tr.t, time2: tr.t + 900 * 24, tag: "fund", symbol: m.symbol };
      if (tr.exit && tr.exit_t) items.push({ type: "text", chip: 1, dir: sd ? "above" : "below", t1: tr.exit_t, p1: tr.exit,
        text: "🏁 вихід · " + (tr.r != null ? (tr.r >= 0 ? "+" : "") + Number(tr.r).toFixed(2) + "R" : "") + " · " + locHM(tr.exit_t), color: "#35c5d3" });
    }
    (m.shadow || []).forEach(function (x) {
      if (!x || !x.t || !x.entry || (tr && x.t === tr.t)) return;
      items.push({ type: "text", chip: 1, dir: x.side === "LONG" ? "below" : "above", t1: x.t, p1: x.entry,
        text: "🎯 вхід (тінь) · " + (x.r != null ? (x.r >= 0 ? "+" : "") + Number(x.r).toFixed(2) + "R" : "") + " · " + locHM(x.t), color: "#8a94a6" });
    });
    return { items: items, pos: pos };
  }
  function fmClear() {
    var VT = window.VSV_TOOLS, VP = window.VSV_PRO;
    if (FM.series && FM.chart === IW.chart) { try { IW.chart.removeSeries(FM.series); } catch (e) {} }
    FM.series = null; FM.chart = null; FM.zero = null;
    if (VP && VP.removeTag) VP.removeTag("fund");
    if (FM.sym && VT && VT.clearOverlay && !(typeof QM !== "undefined" && QM.map)) VT.clearOverlay();
    FM.sym = ""; FM.map = null; FM.sig = ""; FM.lbls = [];
    var fl = document.querySelector("#iw-box .fm-lbls"); if (fl) fl.remove();
  }
  function fmOpen(sym) {
    fmClear(); FM.sym = String(sym || "").toUpperCase(); if (!FM.sym) return;
    fmLoad();
  }
  function fmLoad() {
    if (!FM.sym) return;
    if (curSym() !== FM.sym) { fmClear(); return; }
    api("/api/info/fund-map?symbol=" + encodeURIComponent(FM.sym)).then(function (d) {
      if (!d || !d.ok || !d.map || curSym() !== FM.sym) return;
      FM.map = d.map; fmDraw();
    }).catch(function () {});
  }
  function fmFmt(v) { return v == null || !isFinite(v) ? "—" : (v >= 0 ? "+" : "") + Number(v).toFixed(3) + "%"; }
  /* смуга кривої — над панеллю «Обсяг», коли та увімкнена */
  function fmBand() {
    var vol = typeof VOL !== "undefined" && VOL.on;
    return vol ? { top: 0.6, bottom: 0.2 } : { top: 0.74, bottom: 0.03 };
  }
  function fmDraw() {
    var m = FM.map, c = IW.coin, ohlc = c && c.ohlc;
    if (!m || !IW.chart || !ohlc || !ohlc.length || curSym() !== FM.sym) { setTimeout(function () { if (FM.map) fmDraw(); }, 1500); return; }
    var pts = fmCurve(m.curve, ohlc, m.hist);
    if (!FM.series || FM.chart !== IW.chart) {
      FM.chart = IW.chart;
      var mk = IW.chart.addBaselineSeries || IW.chart.addLineSeries;
      FM.series = mk.call(IW.chart, { priceScaleId: "fund", baseValue: { type: "price", price: 0 },
        topLineColor: "#26a69a", topFillColor1: "rgba(38,166,154,0.28)", topFillColor2: "rgba(38,166,154,0.04)",
        bottomLineColor: "#ef5350", bottomFillColor1: "rgba(239,83,80,0.04)", bottomFillColor2: "rgba(239,83,80,0.28)",
        color: "#ffb74d", lineWidth: 2, lineType: 1,
        priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: true, title: "",
        priceFormat: { type: "custom", minMove: 0.0001, formatter: fmFmt } });
      FM.zero = FM.series.createPriceLine({ price: 0, color: "rgba(138,148,166,.6)", lineWidth: 1, lineStyle: 2, axisLabelVisible: false, title: "" });
    }
    try { IW.chart.priceScale("fund").applyOptions({ scaleMargins: fmBand(), visible: false }); } catch (e) {}
    try { FM.series.setData(pts); } catch (e) {}
    /* 24.12: на кривій — лише відсотки (старт і зараз) маленькими яскравими
       підписами; міток подій, легенди й підписів «старт / зараз» немає. */
    var f0 = m.f0 != null ? Number(m.f0) : (pts.length ? pts[0].value : null);
    var cur = (m.curve && m.curve.length) ? Number(m.curve[m.curve.length - 1][1]) : (pts.length ? pts[pts.length - 1].value : null);
    var t0 = m.promoted_at || m.added_at;
    FM.lbls = [];
    if (pts.length) {
      var at0 = t0 ? snapSec(t0, ohlc) : pts[0].time;
      if (at0 < pts[0].time) at0 = pts[0].time;
      var v0 = null; pts.forEach(function (p) { if (p.time <= at0) v0 = p.value; }); if (v0 == null) v0 = pts[0].value;
      FM.lbls.push({ time: at0, value: v0, text: fmFmt(f0), cls: "fm-l0" });
      var lt = pts[pts.length - 1].time;
      if (lt !== at0) FM.lbls.push({ time: lt, value: pts[pts.length - 1].value, text: fmFmt(cur), cls: "fm-l1" });
    }
    try { if (FM.series.setMarkers) FM.series.setMarkers([]); } catch (e) {}
    fmLblLoop();
    var sig = JSON.stringify([m.stage, m.trade && m.trade.t, m.trade && m.trade.exit_t, ohlc[0].time]);
    if (sig === FM.sig) return;
    FM.sig = sig;
    var r = fmItems(m, ohlc), VT = window.VSV_TOOLS, VP = window.VSV_PRO;
    if (VT && VT.clearOverlay && !(typeof QM !== "undefined" && QM.map)) VT.clearOverlay();
    if (VP && VP.removeTag) VP.removeTag("fund");
    if (VP && VP.place && r.pos) VP.place(r.pos);
  }
  /* підписи відсотків на кривій — HTML поверх графіка, щокадру за координатами */
  function fmLblLoop() {
    if (FM.raf) return;
    var step = function () {
      FM.raf = 0;
      var box = document.getElementById("iw-box"), lay = box && box.querySelector(".fm-lbls");
      if (!FM.series || !FM.lbls || !FM.lbls.length || !box || FM.chart !== IW.chart) { if (lay) lay.remove(); return; }
      if (!lay) { lay = document.createElement("div"); lay.className = "fm-lbls"; lay.setAttribute("data-i18n-ignore", ""); box.appendChild(lay); }
      var W = box.clientWidth - ((window.VSV_LIQ_W && window.VSV_LIQ_W()) || 0), html = "";
      FM.lbls.forEach(function (l) {
        var x = null, y = null;
        try { x = IW.chart.timeScale().timeToCoordinate(l.time); y = FM.series.priceToCoordinate(l.value); } catch (e) {}
        if (x == null || y == null || x < 0 || x > W) return;
        var pos = 'left:' + Math.round(x) + 'px;top:' + Math.round(y) + 'px';
        html += '<i class="fm-dot ' + l.cls + '" style="' + pos + '"></i><span class="fm-lbl ' + l.cls + '" style="' + pos + '">' + esc(l.text) + "</span>";
      });
      if (lay.innerHTML !== html) lay.innerHTML = html;
      FM.raf = requestAnimationFrame(step);
    };
    FM.raf = requestAnimationFrame(step);
  }

  /* ══ 📌 30.12: УГОДИ МОНЕТИ НА ГРАФІКУ ══════════════════════════════════
     Монета з відкритими або закритими угодами (тестова / реальна книга, які
     користувач має право бачити) → об'єкт LONG / SHORT з рівнями ВІДКРИТТЯ
     (SL · TP-1 · TP-2), свічки від входу до виходу — зелені, поки угода в
     плюсі, червоні — в мінусі, і маленькі позначки входу / TP-1 / виходу. */
  var TRM = { sym: "", rows: [], sig: "", at: 0, busy: false, raf: 0 };
  var TRM_UP = "#00bb7f", TRM_DN = "#fb2c36";   /* 30.12: біржові кольори свічок (як «Стандартні свічки») */
  function trmCols() {
    var dark = (document.documentElement.getAttribute("data-theme") || "dark") === "dark";
    return dark ? { up: "#00bb7f", dn: "#fb2c36" } : { up: "#26a69a", dn: "#ef5350" };
  }
  /* ЧИСТА: вікна угод [t0, t1] у часі свічок графіка → {side, entry}. */
  function trmWindows(rows, ohlc) {
    var out = [];
    if (!rows || !rows.length || !ohlc || !ohlc.length) return out;
    var tfs = ohlc.length > 1 ? (ohlc[1].time - ohlc[0].time) : 60, last = ohlc[ohlc.length - 1].time;
    rows.forEach(function (r) {
      if (!r || !r.entry || !r.opened_at) return;
      var a = Math.floor(r.opened_at / tfs) * tfs;
      var b = r.open ? last + tfs : Number(r.closed_at || 0);
      if (!b || b < a) return;
      out.push({ a: a, b: b, long: r.side === "LONG", entry: Number(r.entry) });
    });
    return out;
  }
  /* ЧИСТА: колір свічки угоди — за закриттям свічки відносно входу */
  function trmColorOf(bar, wins) {
    for (var i = 0; i < wins.length; i++) {
      var w = wins[i];
      if (bar.time < w.a || bar.time > w.b) continue;
      var up = w.long ? bar.close >= w.entry : bar.close <= w.entry, k = trmCols();
      return up ? k.up : k.dn;
    }
    return null;
  }
  function trmTint(o) {
    if (!TRM.rows.length || TRM.sym !== curSym() || !o || !o.length) return o;
    var wins = trmWindows(TRM.rows, o); if (!wins.length) return o;
    return o.map(function (b) {
      var col = trmColorOf(b, wins); if (!col) return b;
      return { time: b.time, open: b.open, high: b.high, low: b.low, close: b.close, color: col, wickColor: col, borderColor: col };
    });
  }
  function trmTintBar(bar) {
    var c = IW.coin; if (!TRM.rows.length || TRM.sym !== curSym() || !c || !c.ohlc) return bar;
    var col = trmColorOf(bar, trmWindows(TRM.rows, c.ohlc));
    return col ? Object.assign({}, bar, { color: col, wickColor: col, borderColor: col }) : bar;
  }
  function trmPct(v) { return v == null || !isFinite(v) ? "" : (v >= 0 ? "+" : "") + Number(v).toFixed(2) + "%"; }
  /* ЧИСТА: позначки угоди (30.12) — вхід ПІД свічкою, TP-1 і вихід — НАД свічкою.
     Малюються HTML-шаром (крапка одним кольором, відсоток — кольором результату). */
  function trmBarOf(t, ohlc) {
    var s0 = snapSec(t, ohlc);
    for (var i = ohlc.length - 1; i >= 0; i--) if (ohlc[i].time === s0) return ohlc[i];
    return null;
  }
  function trmMarks(rows, ohlc) {
    var out = [];
    if (!rows || !rows.length || !ohlc || !ohlc.length) return out;
    var first = ohlc[0].time;
    rows.forEach(function (r) {
      var lg = r.side === "LONG", t0 = Number(r.opened_at), b;
      if (t0 >= first && (b = trmBarOf(t0, ohlc))) out.push({ time: b.time, price: b.low, at: "below", kind: "entry", side: lg ? "up" : "dn",
        text: (lg ? "▲ LONG" : "▼ SHORT") + (r.book === "real" ? " · REAL" : "") });
      if (r.tp1_t && r.tp1_t >= first && (b = trmBarOf(r.tp1_t, ohlc))) out.push({ time: b.time, price: b.high, at: "above", kind: "fix", side: "", text: "TP-1" });
      if (!r.open && r.closed_at && r.closed_at >= first && (b = trmBarOf(r.closed_at, ohlc))) {
        var pnl = Number(r.pnl_pct);
        out.push({ time: b.time, price: b.high, at: "above", kind: "exit", side: pnl >= 0 ? "up" : "dn", text: trmPct(pnl) });
      }
    });
    return out;
  }
  function trmMarksMerge(base, ohlc) { return (base || []).slice(); }   /* позначки угод — HTML-шар, не маркери серії */
  function trmLblLoop() {
    if (TRM.raf) return;
    var step = function () {
      TRM.raf = 0;
      var box = document.getElementById("iw-box"), lay = box && box.querySelector(".trm-lbls"), c = IW.coin;
      if (!box || !TRM.rows.length || TRM.sym !== curSym() || !c || !c.ohlc || !IW.series) { if (lay) lay.remove(); return; }
      if (!lay) { lay = document.createElement("div"); lay.className = "trm-lbls"; lay.setAttribute("data-i18n-ignore", ""); box.appendChild(lay); }
      var W = box.clientWidth - ((window.VSV_LIQ_W && window.VSV_LIQ_W()) || 0), html = "";
      trmMarks(TRM.rows, c.ohlc).forEach(function (m) {
        var x = null, y = null;
        try { x = IW.chart.timeScale().timeToCoordinate(m.time); y = IW.series.priceToCoordinate(m.price); } catch (e) {}
        if (x == null || y == null || x < 0 || x > W) return;
        var col = m.side === "up" ? "#00e676" : (m.side === "dn" ? "#ff1744" : "#ffd54f");   /* яскраві підписи; крапки фіксацій — жовті */
        html += '<div class="trm-m ' + m.kind + ' ' + m.at + '" style="left:' + Math.round(x) + 'px;top:' + Math.round(y) + 'px">' +
          (m.kind === "entry" ? '<b style="color:' + col + '">' + esc(m.text) + '</b>'
            : '<i class="trm-dot"></i><b style="color:' + col + '">' + esc(m.text) + '</b>') + '</div>';
      });
      if (lay.innerHTML !== html) lay.innerHTML = html;
      TRM.raf = requestAnimationFrame(step);
    };
    TRM.raf = requestAnimationFrame(step);
  }
  function trmPos(r, ohlc) {
    var lg = r.side === "LONG", e = Number(r.entry);
    var tfs = ohlc && ohlc.length > 1 ? ohlc[1].time - ohlc[0].time : 3600;
    var t2 = r.open ? (ohlc && ohlc.length ? ohlc[ohlc.length - 1].time : r.opened_at) + tfs * 6 : Number(r.closed_at);
    if (t2 - r.opened_at < tfs * 3) t2 = r.opened_at + tfs * 3;
    var tgt = r.tp2 || r.tp1, sl = r.sl;   /* 30.12: рівня немає → його й не малюємо */
    return { type: lg ? "long" : "short", entry: e,
      target: tgt || e * (lg ? 1.0001 : 0.9999), stop: sl || e * (lg ? 0.9999 : 1.0001),
      noTarget: !tgt, noStop: !sl, tp1: r.tp2 && r.tp1 ? r.tp1 : null,
      names: { entry: (lg ? "LONG" : "SHORT") + (r.book === "real" ? " · реальна" : " · тестова") + " · вхід", target: r.tp2 ? "TP-2" : "TP-1", stop: "SL" },
      time: r.opened_at, time2: t2, tag: "trade", symbol: TRM.sym, style: { showLabels: true } };
  }
  function trmClear() {
    var VP = window.VSV_PRO; if (VP && VP.removeTag) VP.removeTag("trade");
    var had = TRM.rows.length;
    TRM.rows = []; TRM.sig = "";
    if (had) trmRepaint();
  }
  function trmRepaint() {
    var c = IW.coin; if (!IW.series || !c || !c.ohlc || !c.ohlc.length) return;
    var vr = null; try { vr = IW.chart.timeScale().getVisibleLogicalRange(); } catch (e) {}
    try { IW.series.setData(trmTint(c.ohlc)); IW.lastT = c.ohlc[c.ohlc.length - 1].time; } catch (e) {}
    try { IW.series.setMarkers(trmMarksMerge(IW.structMarks || [], c.ohlc)); } catch (e) {}
    trmLblLoop();
    if (vr) { try { IW.chart.timeScale().setVisibleLogicalRange(vr); } catch (e) {} }
  }
  function trmDraw() {
    var c = IW.coin, VP = window.VSV_PRO;
    if (!c || !c.ohlc || !c.ohlc.length || c.symbol !== TRM.sym) return;
    var sig = JSON.stringify([TRM.rows.map(function (r) { return [r.opened_at, r.closed_at, r.sl, r.tp1, r.tp2, r.tp1_t, !!r.manage]; }), c.tf, c.ohlc[0].time]);
    if (sig === TRM.sig) return;
    TRM.sig = sig;
    if (VP && VP.removeTag) VP.removeTag("trade");
    /* відкрита угода, яку можна вести (manage) — її лінії малює торгова панель
       (перетягування SL / TP-1 / TP-2, ✕ закрити); статичний об'єкт не ставимо */
    if (VP && VP.place) TRM.rows.forEach(function (r) { if (!(r.open && r.manage)) VP.place(trmPos(r, c.ohlc)); });
    trmRepaint();
  }
  function trmLoad() {
    var sym = curSym();
    if (!sym || TRM.busy || !pOk("sec_terminal") || isStock(sym)) { if (!sym || sym !== TRM.sym) trmClear(); return; }
    if (sym !== TRM.sym) { trmClear(); TRM.sym = sym; }
    TRM.busy = true; TRM.at = Date.now();
    api("/api/info/trade-map?symbol=" + encodeURIComponent(sym)).then(function (d) {
      TRM.busy = false;
      if (!d || !d.ok || curSym() !== sym) return;
      var rows = d.trades || [];
      if (!rows.length) { if (TRM.rows.length) trmClear(); TRM.sym = sym; return; }
      TRM.rows = rows; trmDraw();
    }).catch(function () { TRM.busy = false; });
  }
  setInterval(function () {
    if (document.hidden) return;
    var sym = curSym();
    if (sym !== TRM.sym) { trmLoad(); return; }
    if (IW.coin && IW.coin.symbol === TRM.sym && TRM.rows.length) trmDraw();
    if (Date.now() - TRM.at > (TRM.rows.some(function (r) { return r.open; }) ? 20000 : 60000)) trmLoad();
  }, 2000);
  setInterval(function () { if (FM.sym && curSym() !== FM.sym) fmClear(); }, 2000);
  setInterval(function () { if (FM.sym && !document.hidden) fmLoad(); }, 30000);

  /* 🏷 07.12: права смуга, куди підписи карти не заходять — профіль
     ліквідності (коли увімкнений) + шкала цін. */
  window.VSV_LIQ_W = function () {
    var ps = 0; try { ps = IW.chart.priceScale("right").width() || 0; } catch (e) {}
    return ((typeof LQ !== "undefined" && LQ.on) ? (window._vsvLiqCss || 0) : 0) + ps;
  };

  var DENY_TXT = {
    blocked: "⛔ Ваш акаунт заблоковано адміністратором — доступ до кабінету закрито.",
    expired: "⏳ Строк вашого доступу завершився — зверніться до адміністратора для продовження.",
    not_active: "⏳ Акаунт очікує схвалення адміністратора."
  };
  function showData(ok, code) {
    var hero = $("#auth-hero"); if (hero) hero.style.display = ok ? "none" : "";
    var dn = $("#auth-deny"); if (dn) { dn.textContent = (!ok && DENY_TXT[code]) || ""; dn.style.display = (!ok && DENY_TXT[code]) ? "" : "none"; }
    var lay = $("#iw-layout"); if (lay) lay.style.display = ok ? "" : "none";
    if (!ok) { var n = $("#notify-card"); if (n) n.style.display = "none"; }
    if (!ok) { var pc = $("#pp-card"); if (pc) pc.style.display = "none"; }
    if (!ok) { var rc = $("#rec-card"); if (rc) rc.style.display = "none"; }
    if (!ok) { var dc = $("#rdy-card"); if (dc) dc.style.display = "none"; }
    if (!ok) { var fc = $("#fnd-card"); if (fc) fc.style.display = "none"; }
    if (!ok) { var sb = $("#spb-card"); if (sb) sb.style.display = "none"; }
    var tb = $(".topbar"); if (tb) tb.style.display = ok ? "" : "none";
  }

  var appRevealed = false, bootTimer = null, BOOT_COIN_MAX = 12000, BOOT_RETRY_MS = 1500;
  /* 28.12: банери з кешу браузера, свіжіші за BOOT_BANNER_CACHE_MS, вважаються
     готовими: вигляд той самий, сервер лише оновить числа (без «стрибків»). */
  var BOOT_BANNER_CACHE_MS = 10 * 60 * 1000;
  function revealApp() {
    if (appRevealed) return Promise.resolve();
    var language = window.VSV_I18N && window.VSV_I18N.ready ? window.VSV_I18N.ready : Promise.resolve();
    var version = window.VSV_VERSION_SYNC && window.VSV_VERSION_SYNC.ready ? window.VSV_VERSION_SYNC.ready : Promise.resolve();
    var fonts = document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve();
    var loaded = document.readyState === "complete" ? Promise.resolve() : new Promise(function (resolve) {
      window.addEventListener("load", resolve, { once: true });
    });
    return Promise.all([
      loaded,
      Promise.resolve(language).catch(function () { return null; }),
      Promise.resolve(version).catch(function () { return null; }),
      Promise.resolve(fonts).catch(function () { return null; })
    ]).then(function () {
      return new Promise(function (resolve) {
        requestAnimationFrame(function () { requestAnimationFrame(resolve); });
      });
    }).then(function () {
      if (appRevealed) return;
      appRevealed = true;
      document.body.classList.add("app-ready");
      document.documentElement.classList.remove("vsv-boot");
      document.dispatchEvent(new CustomEvent("vsv:terminal-ready"));
    });
  }

  /* 14.12: старт — щойно на графіку є СВІЧКИ. Шари (OB / VOB / HH-HL / SBR /
     обсяг) сервер рахує ОДНИМ фоновим потоком на всіх користувачів; після
     рестарту бота це хвилини, і раніше LOADING чекав їх усіх. Тепер вони
     домальовуються самі (статус «⏳ рахується» у куті графіка). */
  function initialCoinReady() {
    if (!pOk("sec_terminal") || !curSym()) return true;
    var c = IW.coin;
    return !!(c && c.ok && (c.ohlc || []).length && IW.series);
  }
  function waitInitialCoin() {
    return new Promise(function (resolve, reject) {
      var lastTry = 0, done = false;
      function finish(fn, value) { if (done) return; done = true; fn(value); }
      var t0 = Date.now();
      function tick() {
        if (done) return;
        if (initialCoinReady()) { finish(resolve); return; }
        /* свічок немає довше BOOT_COIN_MAX — відкриваємо сторінку без графіка
           (він домалюється наступним опитуванням), а не тримаємо LOADING */
        if (Date.now() - t0 > BOOT_COIN_MAX) { finish(resolve); return; }
        var now = Date.now();
        if (!coinBusy && now - lastTry >= BOOT_RETRY_MS) {
          lastTry = now;
          loadCoin(false, true).catch(function (e) { finish(reject, e); });
        }
        if (!done) setTimeout(tick, 150);
      }
      tick();
    });
  }

  /* 27.12: сторінку відкриваємо, коли з СЕРВЕРА прийшли всі банери (обидві
     сторони VSV Forecast і VSV · СИНХРОН) — інакше вони «стрибали» вже на
     відкритій сторінці. Немає права / банер вимкнено → не чекаємо; сервер
     мовчить довше BOOT_BANNER_MAX — відкриваємо з тим, що є. */
  var BOOT_BANNER_MAX = 12000;
  function bannersReady() {
    if (!pOk("sec_signals") || SPB.denied || !$("#spb-card")) return true;
    if (SPB.fresh && SPB.gotScan && SPB.gotWl) return true;
    var c = SPB.bootCache;
    return !!(c && Date.now() - Number(c.at || 0) < BOOT_BANNER_CACHE_MS && spbHasBoth(c));
  }
  function spbHasBoth(c) {
    var k = {}; ((c && c.banners) || []).forEach(function (b) { k[b && b.key] = 1; });
    return !!(k.scan && k.wl);
  }
  function waitBanners() {
    return new Promise(function (resolve) {
      var t0 = Date.now(), lastTry = Date.now();
      (function tick() {
        if (bannersReady() || Date.now() - t0 > BOOT_BANNER_MAX) { resolve(); return; }
        if (Date.now() - lastTry >= BOOT_RETRY_MS) { lastTry = Date.now(); loadBanners(); }
        setTimeout(tick, 120);
      })();
    });
  }

  /* 02.12: поки свічка йде живим потоком біржі, графік (структура, OB/VOB…) опитуємо раз на 30с, а не щокроку. */
  function coinDue() { return !(IW.live && IW.live.ok && IW.live.ok()) || !IW.coinAt || Date.now() - IW.coinAt >= COIN_LIVE_MS; }
  function syncMarket() { return Promise.all([loadRows(), coinDue() ? loadCoin(false) : Promise.resolve(null), loadPaper()]); }
  function syncProfile() { return Promise.all([loadMine().catch(function () { return null; }), refreshAuth()]); }
  function syncAccount() { return Promise.all([refreshNotify(), refreshTrade()]); }
  function syncAll() {
    if (document.hidden) return Promise.resolve([]);
    return Promise.all([syncMarket(), loadRec(), loadQm(), loadRdy(), syncProfile(), syncAccount(), loadUniverse()]);
  }

  var started = false;
  function startSync() {
    if (started) return;
    started = true;
    setInterval(function () { if (!document.hidden) syncMarket(); }, REFRESH);
    setInterval(function () { if (!document.hidden) loadRec(); }, REC_MS);
    setInterval(function () { if (!document.hidden) loadQm(); }, QM_MS);
    setInterval(function () { if (!document.hidden) loadRdy(); }, QM_MS);
    setInterval(function () { if (!document.hidden) syncProfile(); }, PROFILE_MS);
    setInterval(function () { if (!document.hidden) syncAccount(); }, ACCOUNT_MS);
    setInterval(function () { if (!document.hidden) loadUniverse(); }, UNIVERSE_MS);
    document.addEventListener("visibilitychange", function () { if (!document.hidden) syncAll(); });
    window.addEventListener("online", function () { syncAll(); });
  }

  function boot() {
    if (bootTimer) { clearTimeout(bootTimer); bootTimer = null; }
    loadMine().then(function () {
      showData(true); setConn("ok", "онлайн");
      var first = !started;
      startSync();
      if (first) syncAccount();
      spbBoot(); loadBanners();
      /* 28.12: старт НЕ чекає таблиць (список, P&L, сигнали, QM, READY) — вони
         домальовуються вже на відкритій сторінці і розмітку вище не зсувають.
         Чекаємо лише графік і банери, і ПАРАЛЕЛЬНО (раніше — одне за одним,
         та ще й після найповільнішого з усіх запитів). */
      [loadUniverse, loadRows, loadPaper, loadRec, loadQm, loadRdy].forEach(function (f) { try { f(); } catch (x) {} });
      var c0 = loadCoin(true).catch(function () { return null; });
      return Promise.all([c0.then(waitInitialCoin), waitBanners()]).then(revealApp);
    }).catch(function (e) {
      if (e && (e.status === 401 || e.status === 403)) {
        var deny = e.status === 403 && DENY_TXT[e.code];
        if (getTok()) setTok("");
        showData(false, deny ? e.code : "");
        setConn(deny ? "err" : "wait", deny ? "доступ закрито" : "потрібен вхід");
        return revealApp();
      }
      /* Неготову сторінку не відкриваємо: LOADING лишається до успішного
         повного циклу, а сервер повторно опитується без перезавантаження. */
      setConn("err", "бот недоступний");
      bootTimer = setTimeout(boot, 4000);
      return null;
    });
  }

  (function fixChrome() {
    var imgs = document.querySelectorAll(".brand-mark img, .hero-mark img, .foot-brand img");
    for (var i = 0; i < imgs.length; i++) {
      (function (img) {
        img.onerror = function () {
          if (!img._triedBot && BASE) { img._triedBot = true; img.src = BASE + "/favicon.ico"; return; }
          img.onerror = null; img.style.display = "none";
          var d = img.nextElementSibling; if (d && d.classList && d.classList.contains("dot")) d.style.display = "inline-block";
        };
        img.src = vsvLogoSrc();
      })(imgs[i]);
    }
    var lg = $("#hero-login"); if (lg) lg.href = botUrl("/info-login");
    var rg = $("#hero-register"); if (rg) { rg.href = BOT_LINK || botUrl("/register"); if (BOT_LINK) { rg.target = "_blank"; rg.rel = "noopener"; } }
    var bl = $("#hero-bot"); if (bl) bl.style.display = "none";
  })();

  document.addEventListener("click", function (e) { var lo = e.target.closest ? e.target.closest(".lo") : null; if (lo) { e.preventDefault(); logout(); } });

  setConn("wait", "підключення…");
  boot();

  // ХУК ДЛЯ CHART-PRO.JS (доступ до внутрішніх змінних)
  /* ✏️ 01.12: сховище малюнків для chart-tools — сервер (/api/me/drawings, окремо для
     кожного користувача). Немає входу → null (малюнки лишаються локальними). */
  function drawLoad() {
    if (!pOk("sec_terminal")) return Promise.resolve(null);
    return api("/api/me/drawings").then(function (d) { return d && d.ok ? (d.draw || {}) : null; }).catch(function () { return null; });
  }
  function drawSave(sym, items) {
    return apiPost("/api/me/drawings", { symbol: sym, items: items || [] }).then(function (d) {
      if (d && !d.ok && d.error) iwMsg(d.error, true);
      return d;
    }).catch(function () { return null; });
  }
  /* 01.12: МАЛЮНКИ ПРИВʼЯЗАНІ ДО ЧАСУ, а не до номера свічки. Логічний індекс
     на іншому TF / після догрузки історії вказує на ІНШУ свічку, тож точка
     «з'їжджала». Як у TradingView: точка = (час, ціна); центр свічки i =
     її час відкриття t_i, між свічками — лінійно: час t ↔ логічний
     i + (t − t_i)/крок (за межами даних — продовження з кроком крайньої
     свічки). Тож на будь-якому TF і масштабі точка стоїть рівно в тому
     моменті й на тій ціні, куди її поставили, а при звуженні / розширенні
     графіка обʼєкт звужується / розширюється разом із ним. */
  var VSV_TIME = (function () {
    var cache = { key: "", times: [] };
    function times(iw) {
      var o = (iw && iw.coin && iw.coin.ohlc) || [], n = o.length;
      var key = n ? n + "|" + o[0].time + "|" + o[n - 1].time : "";
      if (key !== cache.key) { cache.key = key; cache.times = o.map(function (b) { return Number(b.time); }); }
      return cache.times;
    }
    function stepAt(tt, i) {
      var n = tt.length;
      if (n < 2) return 60;
      if (i <= 0) return Math.max(1, tt[1] - tt[0]);
      if (i >= n - 1) return Math.max(1, tt[n - 1] - tt[n - 2]);
      return Math.max(1, tt[i + 1] - tt[i]);
    }
    function t2l(iw, t) {
      var tt = times(iw), n = tt.length;
      t = Number(t);
      if (!n || !isFinite(t)) return null;
      if (t < tt[0]) return (t - tt[0]) / stepAt(tt, 0);
      if (t >= tt[n - 1]) return n - 1 + (t - tt[n - 1]) / stepAt(tt, n - 1);
      var lo = 0, hi = n - 1;
      while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (tt[mid] <= t) lo = mid; else hi = mid; }
      return lo + (t - tt[lo]) / (tt[lo + 1] - tt[lo]);
    }
    function l2t(iw, l) {
      var tt = times(iw), n = tt.length;
      l = Number(l);
      if (!n || !isFinite(l)) return null;
      var k = l, i = Math.floor(k);
      if (i < 0) return tt[0] + k * stepAt(tt, 0);
      if (i >= n - 1) return tt[n - 1] + (k - (n - 1)) * stepAt(tt, n - 1);
      return tt[i] + (k - i) * (tt[i + 1] - tt[i]);
    }
    /* Бібліотека рахує лише ЦІЛІ логічні індекси (дробовий → 0, а клік
       округлює до свічки), тож дробову частину інтерполюємо самі — інакше
       точка «прилипала» б до центру свічки, а не стояла там, де поставили. */
    function l2x(iw, l) {
      var ts = iw.chart.timeScale();
      if (!ts.logicalToCoordinate) return null;
      var i = Math.floor(l), f = l - i, a = ts.logicalToCoordinate(i);
      if (a == null) return null;
      if (!f) return a;
      var b = ts.logicalToCoordinate(i + 1);
      return b == null ? a : a + f * (b - a);
    }
    function x2l(iw, px) {
      var ts = iw.chart.timeScale();
      if (!ts.coordinateToLogical) return null;
      var l0 = ts.coordinateToLogical(px);
      if (l0 == null) return null;
      var a = ts.logicalToCoordinate(l0), b = ts.logicalToCoordinate(l0 + 1);
      if (a == null || b == null || b === a) return l0;
      return l0 + (px - a) / (b - a);
    }
    function x(iw, t) {
      if (!iw || !iw.chart) return null;
      var l = t2l(iw, t);
      if (l == null) return null;
      var v = l2x(iw, l);
      return v != null ? v : iw.chart.timeScale().timeToCoordinate(t);
    }
    function at(iw, px) {
      if (!iw || !iw.chart) return null;
      var l = x2l(iw, px);
      return l == null ? null : l2t(iw, l);
    }
    /* 02.12: «підпис відображення» графіка — змінюється при БУДЬ-ЯКІЙ зміні шкал
       (прокрутка, зум, колесо над шкалою цін, автомасштаб, лог-шкала, розмір).
       Малюнки й позиції перевіряють його щокадру і перемальовуються в тому ж кадрі. */
    function sig(iw) {
      if (!iw || !iw.chart || !iw.series) return "";
      var ts = iw.chart.timeScale(), r = null, h = 0, w = 0, el = document.getElementById("iw-box");
      try { r = ts.getVisibleLogicalRange(); } catch (e) {}
      if (el) { h = el.clientHeight; w = el.clientWidth; }
      var p0 = iw.series.coordinateToPrice(0), p1 = iw.series.coordinateToPrice(h / 2), p2 = iw.series.coordinateToPrice(h || 100);
      var n = iw.coin && iw.coin.ohlc ? iw.coin.ohlc.length : 0;
      return [r ? r.from.toFixed(4) : "", r ? r.to.toFixed(4) : "", p0, p1, p2, w, h, n].join("|");
    }
    return { t2l: t2l, l2t: l2t, x: x, at: at, x2l: x2l, l2x: l2x, sig: sig };
  })();
  window.VSV_TIME = VSV_TIME;

  window.VSV_HOOK = { get IW() { return IW; }, applyCandles: applyCandlePalette, volume: volToggle,
    curSym: function () { return curSym(); }, fmtTime: locFull, drawLoad: drawLoad, drawSave: drawSave,
    term: function () { return TERM; }, termOpen: termOpen,
    /* 📈 16.12: торгова панель графіка (trade-panel.js) */
    api: api, apiPostJ: apiPostJ, fmtPrice: fmtPrice, toast: recToast, esc: esc, uiIcon: uiIcon,
    termLoad: termLoad, refreshUt: function () { try { refreshUt(); } catch (e) {} } };
})();
/* 24.12: тумблер «Легенда на графіку» на панелях QUASIMODO і FUNDING (деф. вимк) —
   керує легендою карти, яку малює подвійний клік по рядку. Вибір — localStorage vsv_lg_<qm|fund>. */
(function () {
  function on(k) { try { return localStorage.getItem("vsv_lg_" + k) === "1"; } catch (e) { return false; } }
  function paint() {
    document.querySelectorAll("[data-lgtoggle]").forEach(function (b) {
      var v = on(b.getAttribute("data-lgtoggle"));
      b.classList.toggle("on", v); b.setAttribute("aria-pressed", v ? "true" : "false");
    });
  }
  document.addEventListener("click", function (e) {
    var b = e.target.closest ? e.target.closest("[data-lgtoggle]") : null; if (!b) return;
    var k = b.getAttribute("data-lgtoggle");
    try { localStorage.setItem("vsv_lg_" + k, on(k) ? "0" : "1"); } catch (er) {}
    paint();
    if (window.VSV_TOOLS && VSV_TOOLS.legendRefresh) VSV_TOOLS.legendRefresh();
  });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", paint); else paint();
})();
