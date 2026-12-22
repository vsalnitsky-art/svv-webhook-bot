/* 🕒 22.12: індикатор «Sessions [SVV]» — 1:1 порт Pine-скрипту користувача
   (Sessions [SVV] / LuxAlgo Sessions): діапазони сесій, трендова лінія, Mean,
   VWAP, Max/Min, дашборд, роздільники сесій і днів — з тими самими налаштуваннями.

   Часові пояси. Оригінал задає сесії у «UTC ± N» (або в поясі біржі) — тоді вони
   не рухаються разом із переходом на літній / зимовий час. Тут додано режим
   «Авто» (за замовчуванням): КОЖНА сесія живе у СВОЄМУ поясі (Нью-Йорк, Лондон,
   Токіо, Сідней), тож DST кожного міста враховується сам. На графіку все
   малюється за абсолютним часом, а шкала графіка підписана годинником ПК
   клієнта — тобто синхронізація з комп'ютером відбувається автоматично.
   Вимкнути «Авто» → рівно оригінальна поведінка (UTC ± N / пояс біржі).

   Розрахунок — ЧИСТА функція `sesCompute(bars, cfg, sym)` (по барах, як Pine),
   малювання — канва поверх графіка, без мережі. */
(function () {
  "use strict";
  var STORE = "vsv_sessions_v1";
  var ZONES = ["America/New_York", "Europe/London", "Asia/Tokyo", "Australia/Sydney",
    "Europe/Berlin", "Europe/Paris", "Europe/Moscow", "Asia/Hong_Kong", "Asia/Shanghai",
    "Asia/Singapore", "Asia/Dubai", "America/Chicago", "America/Los_Angeles", "UTC"];
  var DEF = {
    on: false,
    sessions: [
      { show: true, txt: "New York", ses: "1300-2200", loc: "0800-1700", tz: "America/New_York", css: "#ff5d00", range: true, tl: false, avg: false, vwap: false, maxmin: false },
      { show: true, txt: "London", ses: "0700-1600", loc: "0700-1600", tz: "Europe/London", css: "#2157f3", range: true, tl: false, avg: false, vwap: false, maxmin: false },
      { show: true, txt: "Tokyo", ses: "0000-0900", loc: "0900-1800", tz: "Asia/Tokyo", css: "#e91e63", range: true, tl: false, avg: false, vwap: false, maxmin: false },
      { show: true, txt: "Sydney", ses: "2100-0600", loc: "0800-1700", tz: "Australia/Sydney", css: "#ffeb3b", range: true, tl: false, avg: false, vwap: false, maxmin: false }
    ],
    auto: true, tz_incr: 0, use_exchange: false,
    bg_transp: 90, show_outline: true, show_txt: true,
    show_dash: false, advanced_dash: false, dash_loc: "Top Right", text_size: "Small",
    show_ses_div: false, show_day_div: true
  };
  var DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

  function clone(o) { return JSON.parse(JSON.stringify(o)); }
  function norm(raw) {
    var c = clone(DEF), r = raw && typeof raw === "object" ? raw : {};
    Object.keys(DEF).forEach(function (k) {
      if (k === "sessions" || r[k] === undefined) return;
      if (typeof DEF[k] === "boolean") c[k] = !!r[k];
      else if (typeof DEF[k] === "number") { var n = Number(r[k]); if (isFinite(n)) c[k] = n; }
      else c[k] = String(r[k]);
    });
    c.tz_incr = Math.max(-12, Math.min(14, Math.round(c.tz_incr)));
    c.bg_transp = Math.max(0, Math.min(100, c.bg_transp));
    if (["Top Right", "Bottom Right", "Bottom Left"].indexOf(c.dash_loc) < 0) c.dash_loc = "Top Right";
    if (["Tiny", "Small", "Normal"].indexOf(c.text_size) < 0) c.text_size = "Small";
    (Array.isArray(r.sessions) ? r.sessions : []).slice(0, 4).forEach(function (s, i) {
      var d = c.sessions[i];
      if (!s || typeof s !== "object") return;
      ["show", "range", "tl", "avg", "vwap", "maxmin"].forEach(function (k) { if (s[k] !== undefined) d[k] = !!s[k]; });
      if (typeof s.txt === "string") d.txt = s.txt.slice(0, 40);
      if (parseSes(s.ses)) d.ses = s.ses;
      if (parseSes(s.loc)) d.loc = s.loc;
      if (typeof s.tz === "string" && validTz(s.tz)) d.tz = s.tz;
      if (/^#[0-9a-f]{6}$/i.test(s.css || "")) d.css = s.css;
    });
    return c;
  }
  function load() { try { return norm(JSON.parse(localStorage.getItem(STORE) || "null")); } catch (e) { return norm(null); } }
  function save() { try { localStorage.setItem(STORE, JSON.stringify(CFG)); } catch (e) {} }
  var CFG = load();

  /* ── Час ─────────────────────────────────────────────────────────────── */
  function parseSes(s) {
    var m = /^(\d{2})(\d{2})-(\d{2})(\d{2})$/.exec(String(s || ""));
    if (!m) return null;
    var a = +m[1] * 60 + +m[2], b = +m[3] * 60 + +m[4];
    if (+m[1] > 24 || +m[3] > 24 || +m[2] > 59 || +m[4] > 59) return null;
    return [a % 1440, b % 1440];
  }
  var FMT = {}, MINC = {};
  function validTz(tz) { try { new Intl.DateTimeFormat("en-US", { timeZone: tz }); return true; } catch (e) { return false; } }
  function fmt(tz) {
    if (!FMT[tz]) FMT[tz] = new Intl.DateTimeFormat("en-US", { timeZone: tz, hourCycle: "h23", weekday: "short", hour: "2-digit", minute: "2-digit" });
    return FMT[tz];
  }
  var WD = { Sun: 0, Mon: 1, Tue: 2, Wed: 3, Thu: 4, Fri: 5, Sat: 6 };
  /* {min: хвилина доби, day: день тижня 0..6} у поясі. `tz` — IANA-назва або
     число (фіксований зсув у годинах, як «UTC+N» у Pine). */
  function local(t, tz) {
    if (typeof tz === "number") {
      var d = new Date((t + tz * 3600) * 1000);
      return { min: d.getUTCHours() * 60 + d.getUTCMinutes(), day: d.getUTCDay() };
    }
    if (tz === "PC") { var p = new Date(t * 1000); return { min: p.getHours() * 60 + p.getMinutes(), day: p.getDay() }; }
    var c = MINC[tz] || (MINC[tz] = {}), hit = c[t];
    if (hit) return hit;
    var parts = fmt(tz).formatToParts(new Date(t * 1000)), o = {};
    parts.forEach(function (x) { o[x.type] = x.value; });
    hit = { min: (+o.hour % 24) * 60 + +o.minute, day: WD[o.weekday] };
    c[t] = hit;
    return hit;
  }
  function inWindow(min, w) {
    if (!w) return false;
    if (w[0] === w[1]) return true;
    return w[0] < w[1] ? (min >= w[0] && min < w[1]) : (min >= w[0] || min < w[1]);
  }
  function exchTz(sym) { return /\.FX$/i.test(String(sym || "")) ? "America/New_York" : "UTC"; }
  /* Пояс і вікно сесії за режимом. */
  function sesZone(s, cfg, sym) {
    if (cfg.auto) return { tz: s.tz, w: parseSes(s.loc) };
    return { tz: cfg.use_exchange ? exchTz(sym) : cfg.tz_incr, w: parseSes(s.ses) };
  }

  /* ── Розрахунок (порт Pine, бар за баром) ─────────────────────────────── */
  function sesCompute(bars, cfg, sym) {
    var n = bars.length, out = { sess: [], dayDiv: [], dash: null };
    var dayTz = cfg.auto ? "PC" : exchTz(sym);
    for (var k = 0; k < 4; k++) {
      var s = cfg.sessions[k], z = sesZone(s, cfg, sym);
      var is = new Array(n);
      for (var i = 0; i < n; i++) is[i] = inWindow(local(bars[i].time, z.tz).min, z.w) ? 1 : 0;
      var r = { is: is, boxes: [], tls: [], avgs: [], vwap: new Array(n), max: new Array(n), min: new Array(n),
        r2: NaN, stdev: NaN, den: NaN, css: s.css, txt: s.txt, s: s };
      // get_range
      var bx = null, t0 = 0, mx = n ? bars[0].high : NaN, mn = n ? bars[0].low : NaN;
      // get_linreg
      var lr = { len: 1, cwma: NaN, csma: NaN, csma2: NaN, y1: NaN, y2: NaN };
      var tl = null, al = null;
      // get_avg
      var av = { len: 1, csma: NaN, sma: NaN };
      // get_vwap
      var num = NaN, den = NaN;
      for (i = 0; i < n; i++) {
        var b = bars[i], cur = is[i], prv = i ? is[i - 1] : null;
        var start = prv !== null && cur > prv, cont = prv !== null && cur && cur === prv;
        if (s.show && s.range) {
          if (start) {
            t0 = b.time; mx = b.high; mn = b.low;
            bx = { i0: i, i1: i, top: mx, bot: mn, t0: t0, tl: t0 };
            r.boxes.push(bx);
          }
          if (cont) {
            mx = Math.max(b.high, mx); mn = Math.min(b.low, mn);
            if (bx) { bx.top = mx; bx.i1 = i; bx.bot = mn; bx.tl = Math.floor((t0 + b.time) / 2); }
          }
          r.max[i] = cur ? NaN : mx; r.min[i] = cur ? NaN : mn;
        }
        if (s.show && (s.tl || cfg.advanced_dash)) {
          if (start) { lr.len = 1; lr.cwma = b.close; lr.csma = b.close; lr.csma2 = b.close * b.close; }
          if (cont) {
            lr.len += 1; lr.csma += b.close; lr.csma2 += b.close * b.close; lr.cwma += b.close * lr.len;
            var sma = lr.csma / lr.len, wma = lr.cwma / (lr.len * (lr.len + 1) / 2);
            var cov = (wma - sma) * (lr.len + 1) / 2;
            r.stdev = Math.sqrt(lr.csma2 / lr.len - sma * sma);
            r.r2 = cov / (r.stdev * (Math.sqrt(lr.len * lr.len - 1) / (2 * Math.sqrt(3))));
            lr.y1 = 4 * sma - 3 * wma; lr.y2 = 3 * wma - 2 * sma;
          }
          if (s.tl) {
            if (start) { tl = { i0: i, i1: i, y1: b.close, y2: b.close }; r.tls.push(tl); }
            if (cont && tl) { tl.y1 = lr.y1; tl.i1 = i; tl.y2 = lr.y2; }
          }
        }
        if (s.show && s.avg) {
          if (start) { av.len = 1; av.csma = b.close; }
          if (cont) { av.len += 1; av.csma += b.close; av.sma = av.csma / av.len; }
          if (start) { al = { i0: i, i1: i, y1: b.close, y2: b.close }; r.avgs.push(al); }
          if (cont && al) { al.y1 = av.sma; al.i1 = i; al.y2 = av.sma; }
        }
        if (s.show && (s.vwap || cfg.advanced_dash)) {
          var vol = Number(b.volume) || 0;
          if (start) { num = b.close * vol; den = vol; }
          else if (cont) { num += b.close * vol; den += vol; }
          else num = NaN;
          if (s.vwap) r.vwap[i] = num / den;
          r.den = den;
        }
      }
      out.sess.push(r);
    }
    if (cfg.show_day_div) {
      var pd = null;
      for (i = 0; i < n; i++) {
        var dw = local(bars[i].time, dayTz).day;
        if (pd !== null && dw !== pd) out.dayDiv.push({ i: i, day: dw });
        pd = dw;
      }
    }
    return out;
  }

  /* ── Малювання ───────────────────────────────────────────────────────── */
  var R = { cv: null, dash: null, key: "", data: null, sig: "", raf: 0, iw: null };
  function iwNow() { return window.VSV_HOOK && window.VSV_HOOK.IW; }
  function curSym(iw) { return iw ? (iw.view || iw.sel || "") : ""; }
  function rgba(hex, a) {
    var h = String(hex || "#888888").replace("#", "");
    return "rgba(" + parseInt(h.slice(0, 2), 16) + "," + parseInt(h.slice(2, 4), 16) + "," + parseInt(h.slice(4, 6), 16) + "," + a + ")";
  }
  function ensureLayer() {
    var box = document.getElementById("iw-box");
    if (!box) return null;
    if (!R.cv || R.cv.parentNode !== box) {
      R.cv = document.createElement("canvas");
      R.cv.className = "tv-sessions";
      R.cv.setAttribute("aria-hidden", "true");
      box.appendChild(R.cv);
    }
    return box;
  }
  function removeLayer() {
    if (R.cv && R.cv.parentNode) R.cv.parentNode.removeChild(R.cv);
    if (R.dash && R.dash.parentNode) R.dash.parentNode.removeChild(R.dash);
    R.cv = null; R.dash = null; R.sig = "";
  }
  function dataKey(iw) {
    var o = iw && iw.coin && iw.coin.ohlc || [], n = o.length, l = o[n - 1] || {};
    return [curSym(iw), n, n ? o[0].time : "", l.time, l.close, l.high, l.low, l.volume, JSON.stringify(CFG)].join("|");
  }
  function xOf(iw, i) {
    var o = iw.coin.ohlc;
    if (window.VSV_TIME) return VSV_TIME.x(iw, o[i].time);
    return iw.chart.timeScale().timeToCoordinate(o[i].time);
  }
  function xAtTime(iw, t) { return window.VSV_TIME ? VSV_TIME.x(iw, t) : iw.chart.timeScale().timeToCoordinate(t); }
  function yOf(iw, p) { return isFinite(p) ? iw.series.priceToCoordinate(p) : null; }
  function draw() {
    var iw = iwNow();
    if (!CFG.on || !iw || !iw.chart || !iw.series || !iw.coin || !(iw.coin.ohlc || []).length) { removeLayer(); return; }
    var box = ensureLayer();
    if (!box) return;
    var k = dataKey(iw);
    if (k !== R.key) { R.key = k; R.data = sesCompute(iw.coin.ohlc, CFG, curSym(iw)); }
    var D = R.data, ts = iw.chart.timeScale();
    var W = ts.width(), H = Math.max(0, box.clientHeight - (ts.height ? ts.height() : 28));
    var dpr = window.devicePixelRatio || 1, cv = R.cv;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      cv.style.width = W + "px"; cv.style.height = H + "px";
    }
    var c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    c.save(); c.beginPath(); c.rect(0, 0, W, H); c.clip();
    var vr = null; try { vr = ts.getVisibleLogicalRange(); } catch (e) {}
    var i0 = vr ? Math.max(0, Math.floor(vr.from) - 2) : 0, i1 = vr ? Math.min(iw.coin.ohlc.length - 1, Math.ceil(vr.to) + 2) : iw.coin.ohlc.length - 1;
    var fs = { Tiny: 9, Small: 10, Normal: 12 };
    // 1) Діапазони сесій (box + підпис)
    D.sess.forEach(function (r) {
      var s = r.s;
      r.boxes.forEach(function (bx) {
        if (bx.i1 < i0 || bx.i0 > i1) return;
        var xa = xOf(iw, bx.i0), xb = xOf(iw, bx.i1), ya = yOf(iw, bx.top), yb = yOf(iw, bx.bot);
        if (xa == null || xb == null || ya == null || yb == null) return;
        c.fillStyle = rgba(s.css, (100 - CFG.bg_transp) / 100);
        c.fillRect(xa, ya, xb - xa, yb - ya);
        if (CFG.show_outline) { c.strokeStyle = s.css; c.lineWidth = 1; c.setLineDash([1, 2]); c.strokeRect(xa + .5, ya + .5, xb - xa, yb - ya); c.setLineDash([]); }
        if (CFG.show_txt) {
          var xl = xAtTime(iw, bx.tl);
          if (xl != null) { c.fillStyle = s.css; c.font = "9px Inter, sans-serif"; c.textAlign = "center"; c.textBaseline = "bottom"; c.fillText(s.txt, xl, ya - 3); }
        }
      });
    });
    // 2) Трендові лінії та Mean
    function seg(ln, css) {
      if (ln.i1 < i0 || ln.i0 > i1) return;
      var xa = xOf(iw, ln.i0), xb = xOf(iw, ln.i1), ya = yOf(iw, ln.y1), yb = yOf(iw, ln.y2);
      if (xa == null || xb == null || ya == null || yb == null) return;
      c.strokeStyle = css; c.lineWidth = 1; c.beginPath(); c.moveTo(xa, ya); c.lineTo(xb, yb); c.stroke();
    }
    D.sess.forEach(function (r) { r.tls.forEach(function (l) { seg(l, r.s.css); }); r.avgs.forEach(function (l) { seg(l, r.s.css); }); });
    // 3) VWAP і Max/Min — plot.style_linebr (розрив на na)
    function plotBr(arr, css) {
      c.strokeStyle = css; c.lineWidth = 1; c.beginPath();
      var pen = false;
      for (var i = i0; i <= i1; i++) {
        var v = arr[i];
        if (v === undefined || !isFinite(v)) { pen = false; continue; }
        var x = xOf(iw, i), y = yOf(iw, v);
        if (x == null || y == null) { pen = false; continue; }
        if (pen) c.lineTo(x, y); else c.moveTo(x, y);
        pen = true;
      }
      c.stroke();
    }
    D.sess.forEach(function (r) {
      if (r.s.show && r.s.range && r.s.maxmin) { plotBr(r.max, r.s.css); plotBr(r.min, r.s.css); }
      if (r.s.show && r.s.vwap) plotBr(r.vwap, r.s.css);
    });
    // 4) Роздільник сесій (location.bottom)
    if (CFG.show_ses_div) {
      c.textAlign = "center"; c.font = "9px Inter, sans-serif";
      D.sess.forEach(function (r) {
        if (!r.s.show) return;
        c.fillStyle = r.s.css;
        for (var i = Math.max(i0, 1); i <= i1; i++) {
          var x = xOf(iw, i);
          if (x == null) continue;
          if (r.is[i]) { c.textBaseline = "bottom"; c.fillText(".", x, H - 2); }
          if (r.is[i] !== r.is[i - 1]) { c.textBaseline = "bottom"; c.fillText("❚", x, H - 10); }
        }
      });
    }
    // 5) Денний роздільник (line extend.both, dashed, gray + назва дня зверху)
    if (CFG.show_day_div) {
      D.dayDiv.forEach(function (d) {
        if (d.i < i0 || d.i > i1) return;
        var x = xOf(iw, d.i);
        if (x == null) return;
        c.strokeStyle = "#787b86"; c.lineWidth = 1; c.setLineDash([4, 4]);
        c.beginPath(); c.moveTo(Math.round(x) + .5, 0); c.lineTo(Math.round(x) + .5, H); c.stroke(); c.setLineDash([]);
        c.fillStyle = "#787b86"; c.font = "9px Inter, sans-serif"; c.textAlign = "center"; c.textBaseline = "top";
        c.fillText(DAYS[d.day], x, 4);
      });
    }
    c.restore();
    dashboard(box, D, fs);
  }
  /* Дашборд — table.new(5×6), як в оригіналі (тексти англійською, без перекладу). */
  function fmtNum(v, d) { return isFinite(v) ? Number(v).toFixed(d).replace(/\.?0+$/, "") || "0" : "NaN"; }
  function fmtVol(v) {
    if (!isFinite(v)) return "NaN";
    var a = Math.abs(v), u = [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "K"]];
    for (var i = 0; i < u.length; i++) if (a >= u[i][0]) return (v / u[i][0]).toFixed(3).replace(/\.?0+$/, "") + u[i][1];
    return fmtNum(v, 3);
  }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"']/g, function (m) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]; }); }
  function dashboard(box, D, fs) {
    var adv = CFG.advanced_dash, any = CFG.show_dash || adv;
    if (!any) { if (R.dash && R.dash.parentNode) R.dash.parentNode.removeChild(R.dash); R.dash = null; return; }
    if (!R.dash || R.dash.parentNode !== box) {
      R.dash = document.createElement("div");
      R.dash.className = "tv-ses-dash";
      R.dash.setAttribute("data-i18n-ignore", "");
      box.appendChild(R.dash);
    }
    var cells = {};
    function put(col, row, txt, css, bg) { cells[col + ":" + row] = { t: txt, c: css || "#ffffff", bg: bg || "" }; }
    if (CFG.show_dash) {
      put(0, 0, "LuxAlgo");
      D.sess.forEach(function (r, k) {
        put(0, 2 + k, r.s.txt, r.s.css);
        var on = r.is[r.is.length - 1];
        put(1, 2 + k, on ? "Active" : "Innactive", "#ffffff", on ? "#089981" : "#f23645");
      });
      if (adv) ["Session", "Status", "Trend", "Volume", "σ"].forEach(function (h, col) { put(col, 1, h); });
    }
    if (adv) D.sess.forEach(function (r, k) {
      if (!r.s.show) return;
      put(2, 2 + k, fmtNum(r.r2, 2), "#ffffff", r.r2 > 0 ? "#089981" : "#f23645");
      put(4, 2 + k, fmtNum(r.stdev, 4));
      put(3, 2 + k, fmtVol(r.den));
    });
    var pos = CFG.dash_loc === "Bottom Left" ? "bl" : CFG.dash_loc === "Bottom Right" ? "br" : "tr";
    var size = fs[CFG.text_size] || 10, html = '<table class="tv-ses-tbl pos-' + pos + '" style="font-size:' + size + 'px">';
    for (var row = 0; row < 6; row++) {
      var line = "", empty = true;
      if (row === 0 && cells["0:0"]) { html += '<tr><td colspan="5" style="color:#fff">' + esc(cells["0:0"].t) + "</td></tr>"; continue; }
      for (var col = 0; col < 5; col++) {
        var x = cells[col + ":" + row];
        if (x) empty = false;
        line += x ? '<td style="color:' + x.c + (x.bg ? ";background:" + x.bg : "") + '">' + esc(x.t) + "</td>" : "<td></td>";
      }
      if (!empty) html += "<tr>" + line + "</tr>";
    }
    html += "</table>";
    if (R.dash.innerHTML !== html) R.dash.innerHTML = html;
    var ts = iwNow().chart.timeScale();
    R.dash.style.right = pos === "bl" ? "" : (box.clientWidth - ts.width() + 6) + "px";
    R.dash.style.left = pos === "bl" ? "6px" : "";
    R.dash.style.top = pos === "tr" ? "6px" : "";
    R.dash.style.bottom = pos === "tr" ? "" : ((ts.height ? ts.height() : 28) + 6) + "px";
  }
  function loop() {
    R.raf = 0;
    if (!CFG.on) { removeLayer(); return; }
    var iw = iwNow();
    var sig = (window.VSV_TIME && iw ? VSV_TIME.sig(iw) : "") + "|" + dataKey(iw);
    if (sig !== R.sig) { R.sig = sig; try { draw(); } catch (e) {} }
    if (!document.hidden) R.raf = requestAnimationFrame(loop);
    else setTimeout(function () { if (!R.raf) R.raf = requestAnimationFrame(loop); }, 1000);
  }
  function kick() { R.sig = ""; if (!R.raf && CFG.on) R.raf = requestAnimationFrame(loop); if (!CFG.on) removeLayer(); }

  /* ── Налаштування (той самий набір, що в Pine) ───────────────────────── */
  var UI = null;
  function hm(v) { var w = parseSes(v) || [0, 0]; function f(m) { return String(Math.floor(m / 60)).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0"); } return [f(w[0]), f(w[1])]; }
  function chk(v) { return v ? " checked" : ""; }
  function sel(a, b) { return String(a) === String(b) ? " selected" : ""; }
  function sesBlock(s, k) {
    var L = ["A", "B", "C", "D"][k], u = hm(s.ses), l = hm(s.loc);
    return '<div class="fib-section-title">Сесія ' + L + '</div>' +
      '<div class="ses-row"><label class="fib-check"><input type="checkbox" data-ses="' + k + ':show"' + chk(s.show) + '><span></span></label>' +
      '<input type="text" class="ses-name" data-ses="' + k + ':txt" value="' + esc(s.txt) + '" maxlength="40" aria-label="Назва сесії">' +
      '<span class="ses-hours ses-utc"><input type="text" inputmode="numeric" maxlength="5" placeholder="HH:MM" class="ses-time" data-ses="' + k + ':ses0" value="' + u[0] + '"> — <input type="text" inputmode="numeric" maxlength="5" placeholder="HH:MM" class="ses-time" data-ses="' + k + ':ses1" value="' + u[1] + '"></span>' +
      '<span class="ses-hours ses-loc"><input type="text" inputmode="numeric" maxlength="5" placeholder="HH:MM" class="ses-time" data-ses="' + k + ':loc0" value="' + l[0] + '"> — <input type="text" inputmode="numeric" maxlength="5" placeholder="HH:MM" class="ses-time" data-ses="' + k + ':loc1" value="' + l[1] + '">' +
      '<select data-ses="' + k + ':tz" aria-label="Часовий пояс сесії">' + ZONES.map(function (z) { return '<option value="' + z + '"' + sel(s.tz, z) + ">" + z + "</option>"; }).join("") + "</select></span>" +
      '<input type="color" data-ses="' + k + ':css" value="' + s.css + '" aria-label="Колір сесії"></div>' +
      '<div class="ses-row ses-ov">' + [["range", "Range"], ["tl", "Trendline"], ["avg", "Mean"], ["vwap", "VWAP"], ["maxmin", "Max/Min"]].map(function (a) {
        return '<label class="fib-check"><input type="checkbox" data-ses="' + k + ":" + a[0] + '"' + chk(s[a[0]]) + "><span>" + a[1] + "</span></label>";
      }).join("") + "</div>";
  }
  function dlgHTML() {
    var c = CFG;
    return '<div class="fib-dialog ses-dialog" role="dialog" aria-modal="true" aria-labelledby="ses-dlg-title">' +
      '<div class="fib-dialog-head"><div><svg><use href="#i-sliders"/></svg><h2 id="ses-dlg-title">Sessions [SVV]</h2></div><button type="button" class="fib-dialog-x" data-ses-act="cancel" aria-label="Закрити">×</button></div>' +
      '<div class="fib-dialog-body ses-body">' +
      c.sessions.map(sesBlock).join("") +
      '<div class="fib-section-title">Часовий пояс</div>' +
      '<label class="fib-check"><input type="checkbox" data-sesg="auto"' + chk(c.auto) + '><span>Авто: кожна сесія у своєму часовому поясі (літній / зимовий час враховується) · шкала графіка — за годинником вашого ПК</span></label>' +
      '<div class="ses-row ses-utc-only"><label class="fib-field">UTC (+/-)<input type="number" min="-12" max="14" step="1" data-sesg="tz_incr" value="' + c.tz_incr + '"></label>' +
      '<label class="fib-check"><input type="checkbox" data-sesg="use_exchange"' + chk(c.use_exchange) + '><span>Use Exchange Timezone</span></label></div>' +
      '<div class="fib-section-title">Діапазони</div>' +
      '<label class="fib-range">Прозорість заливки діапазону <output data-ses-out>' + c.bg_transp + '</output><input type="range" min="0" max="100" step="1" data-sesg="bg_transp" value="' + c.bg_transp + '"></label>' +
      '<label class="fib-check"><input type="checkbox" data-sesg="show_outline"' + chk(c.show_outline) + '><span>Контур діапазону</span></label>' +
      '<label class="fib-check"><input type="checkbox" data-sesg="show_txt"' + chk(c.show_txt) + '><span>Підпис діапазону</span></label>' +
      '<div class="fib-section-title">Дашборд</div>' +
      '<label class="fib-check"><input type="checkbox" data-sesg="show_dash"' + chk(c.show_dash) + '><span>Показувати дашборд</span></label>' +
      '<label class="fib-check"><input type="checkbox" data-sesg="advanced_dash"' + chk(c.advanced_dash) + '><span>Розширений дашборд</span></label>' +
      '<div class="ses-row"><label class="fib-field">Розташування<select data-sesg="dash_loc">' +
      [["Top Right", "Угорі праворуч"], ["Bottom Right", "Унизу праворуч"], ["Bottom Left", "Унизу ліворуч"]].map(function (a) { return '<option value="' + a[0] + '"' + sel(c.dash_loc, a[0]) + ">" + a[1] + "</option>"; }).join("") +
      '</select></label><label class="fib-field">Розмір<select data-sesg="text_size">' +
      [["Tiny", "Дуже малий"], ["Small", "Малий"], ["Normal", "Звичайний"]].map(function (a) { return '<option value="' + a[0] + '"' + sel(c.text_size, a[0]) + ">" + a[1] + "</option>"; }).join("") +
      "</select></label></div>" +
      '<div class="fib-section-title">Роздільники</div>' +
      '<label class="fib-check"><input type="checkbox" data-sesg="show_ses_div"' + chk(c.show_ses_div) + '><span>Роздільник сесій</span></label>' +
      '<label class="fib-check"><input type="checkbox" data-sesg="show_day_div"' + chk(c.show_day_div) + '><span>Денний роздільник</span></label>' +
      "</div>" +
      '<div class="fib-dialog-foot"><div class="fib-template-actions"><button type="button" data-ses-act="reset">Скинути</button></div>' +
      '<div class="fib-dialog-actions"><button type="button" data-ses-act="cancel">Відміна</button><button type="button" class="primary" data-ses-act="ok">OK</button></div></div></div>';
  }
  function readDlg(root) {
    var c = clone(CFG);
    root.querySelectorAll("[data-ses]").forEach(function (n) {
      var p = n.getAttribute("data-ses").split(":"), s = c.sessions[+p[0]], key = p[1];
      if (n.type === "checkbox") s[key] = n.checked;
      else if (key === "txt") s.txt = n.value.slice(0, 40);
      else if (key === "css") s.css = n.value;
      else if (key === "tz") s.tz = n.value;
    });
    c.sessions.forEach(function (s, k) {
      function v(nm) { var e = root.querySelector('[data-ses="' + k + ":" + nm + '"]'); var m = e && /^(\d{1,2}):?(\d{2})$/.exec(e.value.trim()); return m && +m[1] < 24 && +m[2] < 60 ? String(m[1]).padStart(2, "0") + m[2] : null; }
      if (v("ses0") && v("ses1")) s.ses = v("ses0") + "-" + v("ses1");
      if (v("loc0") && v("loc1")) s.loc = v("loc0") + "-" + v("loc1");
    });
    root.querySelectorAll("[data-sesg]").forEach(function (n) {
      var key = n.getAttribute("data-sesg");
      c[key] = n.type === "checkbox" ? n.checked : n.value;
    });
    return norm(c);
  }
  function syncDlg(root) {
    var auto = !!(root.querySelector('[data-sesg="auto"]') || {}).checked;
    var dl = root.querySelector(".ses-dialog"); if (dl) dl.classList.toggle("ses-auto", auto);
    var o = root.querySelector("[data-ses-out]"), r = root.querySelector('[data-sesg="bg_transp"]');
    if (o && r) o.textContent = r.value;
  }
  function closeDlg(restore) {
    if (!UI) return;
    if (restore) { CFG = UI.before; kick(); }
    if (UI.el && UI.el.parentNode) UI.el.parentNode.removeChild(UI.el);
    UI = null;
  }
  function openDlg() {
    closeDlg(false);
    var back = document.createElement("div");
    back.className = "fib-settings-backdrop";
    back.innerHTML = dlgHTML();
    document.body.appendChild(back);
    if (window.VSV_TOOLS && VSV_TOOLS.makeDialogDraggable) VSV_TOOLS.makeDialogDraggable(back);
    UI = { el: back, before: clone(CFG) };
    syncDlg(back);
    function preview() { syncDlg(back); var on = CFG.on; CFG = readDlg(back); CFG.on = on; kick(); }
    back.addEventListener("input", preview);
    back.addEventListener("change", preview);
    back.addEventListener("pointerdown", function (e) { e.stopPropagation(); if (e.target === back) closeDlg(true); });
    back.addEventListener("click", function (e) {
      var b = e.target.closest("[data-ses-act]");
      if (!b) return;
      var a = b.getAttribute("data-ses-act");
      if (a === "cancel") closeDlg(true);
      else if (a === "ok") { save(); closeDlg(false); }
      else if (a === "reset") { var on = CFG.on, before = UI.before; CFG = clone(DEF); CFG.on = on; closeDlg(false); openDlg(); UI.before = before; kick(); }
    });
    back.addEventListener("keydown", function (e) { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeDlg(true); } });
  }

  /* ── Меню «Індикатори» ───────────────────────────────────────────────── */
  function bindMenu() {
    var cb = document.querySelector("[data-sessions-on]"), gear = document.querySelector("[data-sessions-cfg]");
    if (cb) {
      cb.checked = !!CFG.on;
      cb.addEventListener("change", function () { CFG.on = cb.checked; save(); kick(); });
    }
    if (gear) gear.addEventListener("click", function (e) { e.preventDefault(); e.stopPropagation(); openDlg(); });
    document.addEventListener("visibilitychange", function () { if (!document.hidden) kick(); });
    kick();
  }
  window.VSV_SESSIONS = { compute: sesCompute, norm: norm, parseSes: parseSes, local: local, inWindow: inWindow, DEF: DEF, open: openDlg, redraw: kick, get cfg() { return CFG; } };
  if (typeof document === "undefined") return;
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bindMenu); else bindMenu();
})();
