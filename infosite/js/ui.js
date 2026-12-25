/* Workspace-level navigation, identity preview and keyboard accessibility. */
(function () {
  "use strict";

  var search = document.getElementById("site-search");
  if (search) search.addEventListener("click", function () {
    var input = document.getElementById("iw-add-in");
    if (!input) return;
    input.scrollIntoView({ behavior: "smooth", block: "center" });
    setTimeout(function () { input.focus(); }, 220);
  });

  function mainNavTarget(href) {
    if (!/^#(iw-layout|sig-show|fnd-card|pp-card)$/.test(href || "")) return null;
    var target = document.getElementById(href.slice(1));
    /* Коли P&L вбудований у Trade Manager, навігація веде до видимої шапки
       саме цього контейнера. Стан і вибір рахунку змінює наявний app.js. */
    if (href === "#pp-card" && target && target.classList.contains("pp-docked")) {
      target = document.getElementById("trade-card");
    }
    return target;
  }

  function mainHeaderSpace() {
    var bar = document.querySelector(".topbar");
    return (bar ? bar.getBoundingClientRect().height : 0) + 12;
  }

  document.querySelectorAll(".main-nav a").forEach(function (a) {
    a.addEventListener("click", function (e) {
      document.querySelectorAll(".main-nav a").forEach(function (x) { x.classList.remove("active"); });
      a.classList.add("active");
      var href = a.getAttribute("href") || "";
      if (!mainNavTarget(href)) return;
      e.preventDefault();
      /* app.js спочатку застосовує наявну P&L / Trade Manager поведінку;
         наступний кадр уже позиціонує саме видимий верхній край блока. */
      setTimeout(function () {
        var target = mainNavTarget(href);
        if (!target) return;
        var top = target.getBoundingClientRect().top + (window.pageYOffset || document.documentElement.scrollTop || 0) - mainHeaderSpace();
        var reduced = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
        window.scrollTo({ top: Math.max(0, top), behavior: reduced ? "auto" : "smooth" });
      }, 0);
    });
  });

  ["pp-closed-head", "trade-head", "notify-head"].forEach(function (id) {
    var el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("keydown", function (e) {
      /* Enter / Space на вкладці або кнопці очищення належить самому контролу,
         а не акордеону, у шапці якого він розміщений. */
      if (e.target !== el) return;
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.click(); }
    });
  });

  /* Стабільна вертикальна прокрутка таблиць: індикатор існує лише навпроти
     тіла рядків, а оригінальні scrollTop / scrollLeft не змінюються. */
  var tableScrollUIEnabled = !!(window.CSS && CSS.supports && CSS.supports("selector(::-webkit-scrollbar)"));
  var tableScrollItems = [];
  var tableScrollFrame = 0;
  var TABLE_RAIL_MIN = 16;

  function paintTableScrollItem(item) {
    var wrap = item.wrap, head = wrap.querySelector("table > thead");
    if (!wrap.isConnected || !head || !wrap.getClientRects().length) { item.rail.hidden = true; return; }
    var rect = wrap.getBoundingClientRect();
    var headHeight = Math.ceil(head.getBoundingClientRect().height);
    var horizontalBar = Math.max(0, wrap.offsetHeight - wrap.clientHeight - wrap.clientTop - 1);
    var top = rect.top + wrap.clientTop + headHeight;
    var height = wrap.clientHeight - headHeight - horizontalBar;
    var bottom = top + height;
    var max = Math.max(0, wrap.scrollHeight - wrap.clientHeight);
    /* 22.12: мікро-переповнення (0…4px — пульсуючі значки / кільця рядка, transform
       рахується в scrollable overflow) смугу НЕ показує — інакше вона блимала на
       кожному кадрі анімації. Показуємо лише справжню прокрутку (≥ TABLE_RAIL_MIN). */
    if (max < TABLE_RAIL_MIN || headHeight <= 0 || height < 24 || bottom <= 0 || top >= window.innerHeight || rect.width < 30) {
      item.rail.hidden = true;
      return;
    }
    var bodyClient = Math.max(1, height);
    var bodyScroll = Math.max(bodyClient + 1, wrap.scrollHeight - headHeight);
    var thumbHeight = Math.max(22, Math.min(height, height * bodyClient / bodyScroll));
    var ratio = Math.max(0, Math.min(1, wrap.scrollTop / max));
    item.bodyHeight = height;
    item.thumbHeight = thumbHeight;
    item.maxScroll = max;
    item.rail.hidden = false;
    item.rail.style.top = top + "px";
    item.rail.style.left = (rect.right - 8) + "px";
    item.rail.style.height = height + "px";
    item.thumb.style.height = thumbHeight + "px";
    item.thumb.style.transform = "translateY(" + (ratio * (height - thumbHeight)) + "px)";
    item.rail.setAttribute("aria-valuemax", String(Math.round(max)));
    item.rail.setAttribute("aria-valuenow", String(Math.round(wrap.scrollTop)));
  }

  function queueTableScrollUI() {
    if (tableScrollFrame) return;
    tableScrollFrame = requestAnimationFrame(function () {
      tableScrollFrame = 0;
      tableScrollItems.forEach(paintTableScrollItem);
    });
  }

  function scrollTableToPointer(item, clientY) {
    var railRect = item.rail.getBoundingClientRect();
    var range = item.bodyHeight - item.thumbHeight;
    var y = clientY - railRect.top - item.dragOffset;
    item.wrap.scrollTop = range > 0 ? Math.max(0, Math.min(item.maxScroll, y / range * item.maxScroll)) : 0;
    paintTableScrollItem(item);
  }

  function tableScrollKey(wrap) {
    if (wrap.id) return "#" + wrap.id;
    var owner = wrap.parentElement;
    while (owner && owner !== document.body && (!owner.id || /^ut-log-events-/.test(owner.id))) owner = owner.parentElement;
    var cls = ["pp-wrap", "rec-wrap", "qm-wrap", "tr-wrap", "ut-log-scroll"].filter(function (name) {
      return wrap.classList.contains(name);
    })[0] || "table";
    var scope = owner && owner.id ? "#" + owner.id : "body";
    var rows = owner ? Array.prototype.slice.call(owner.querySelectorAll("." + cls)) : [];
    return scope + "|" + cls + "|" + Math.max(0, rows.indexOf(wrap));
  }

  function bindTableScrollWrap(item) {
    var wrap = item.wrap, head = wrap.querySelector("table > thead");
    if (item.boundWrap !== wrap) {
      wrap.addEventListener("pointerenter", function () { paintTableScrollItem(item); }, { passive: true });
      item.boundWrap = wrap;
    }
    if (window.ResizeObserver && (item.observedWrap !== wrap || item.observedHead !== head)) {
      if (item.observer) item.observer.disconnect();
      item.observer = new ResizeObserver(queueTableScrollUI);
      item.observer.observe(wrap);
      if (head) item.observer.observe(head);
      item.observedWrap = wrap;
      item.observedHead = head;
    }
  }

  function makeTableScrollItem(wrap, key) {
    var rail = document.createElement("div");
    var thumb = document.createElement("div");
    rail.className = "vsv-table-rail";
    thumb.className = "vsv-table-thumb";
    rail.appendChild(thumb);
    rail.hidden = true;
    rail.tabIndex = 0;
    rail.setAttribute("role", "scrollbar");
    rail.setAttribute("aria-orientation", "vertical");
    rail.setAttribute("aria-label", "Прокрутка таблиці");
    rail.setAttribute("aria-valuemin", "0");
    if (wrap.id) rail.setAttribute("aria-controls", wrap.id);
    document.body.appendChild(rail);
    wrap.setAttribute("data-vsv-table-scroll-ui", "");
    var item = { key: key, wrap: wrap, rail: rail, thumb: thumb, bodyHeight: 1, thumbHeight: 1, maxScroll: 0, dragOffset: 0, dragging: false };

    rail.addEventListener("pointerdown", function (e) {
      if (e.button !== 0) return;
      var thumbRect = thumb.getBoundingClientRect();
      item.dragOffset = e.target === thumb ? e.clientY - thumbRect.top : item.thumbHeight / 2;
      item.dragging = true;
      try { rail.setPointerCapture(e.pointerId); } catch (x) {}
      scrollTableToPointer(item, e.clientY);
      e.preventDefault();
    });
    rail.addEventListener("pointermove", function (e) {
      if (!item.dragging) return;
      scrollTableToPointer(item, e.clientY);
      e.preventDefault();
    });
    ["pointerup", "pointercancel", "lostpointercapture"].forEach(function (name) {
      rail.addEventListener(name, function () { item.dragging = false; });
    });
    rail.addEventListener("keydown", function (e) {
      var current = item.wrap;
      var max = Math.max(0, current.scrollHeight - current.clientHeight), next = current.scrollTop;
      if (e.key === "ArrowDown") next += 40;
      else if (e.key === "ArrowUp") next -= 40;
      else if (e.key === "PageDown") next += current.clientHeight * 0.85;
      else if (e.key === "PageUp") next -= current.clientHeight * 0.85;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = max;
      else return;
      e.preventDefault();
      current.scrollTop = Math.max(0, Math.min(max, next));
      paintTableScrollItem(item);
    });
    bindTableScrollWrap(item);
    wrap.__vsvTableScrollItem = item;
    tableScrollItems.push(item);
    paintTableScrollItem(item);
  }

  function syncTableScrollUI() {
    if (!tableScrollUIEnabled) return;
    var found = Object.create(null), duplicates = Object.create(null);
    document.querySelectorAll(".pp-wrap,.rec-wrap,.qm-wrap,.tr-wrap,.ut-log-scroll").forEach(function (wrap) {
      if (!wrap.querySelector("table > thead")) return;
      var base = tableScrollKey(wrap), key = base;
      duplicates[base] = (duplicates[base] || 0) + 1;
      if (duplicates[base] > 1) key += "|" + duplicates[base];
      found[key] = wrap;
      var item = null;
      for (var i = 0; i < tableScrollItems.length; i++) {
        if (tableScrollItems[i].key === key) { item = tableScrollItems[i]; break; }
      }
      if (item) {
        if (item.wrap !== wrap) {
          item.wrap = wrap;
          wrap.setAttribute("data-vsv-table-scroll-ui", "");
          wrap.__vsvTableScrollItem = item;
          item.dragging = false;
        }
        bindTableScrollWrap(item);
      } else makeTableScrollItem(wrap, key);
    });
    tableScrollItems = tableScrollItems.filter(function (item) {
      if (found[item.key]) return true;
      item.rail.remove();
      if (item.observer) item.observer.disconnect();
      return false;
    });
    queueTableScrollUI();
  }

  if (tableScrollUIEnabled) {
    syncTableScrollUI();
    window.addEventListener("resize", syncTableScrollUI, { passive: true });
    window.addEventListener("scroll", queueTableScrollUI, true);
    if (window.MutationObserver) {
      new MutationObserver(syncTableScrollUI).observe(document.body, { childList: true, subtree: true });
    }
  }

  // 14.12: варіант лого обирається ЛИШЕ на сервері бота (/api/site/logo);
  // інфосайт тільки читає його. localStorage — кеш, щоб не блимало при старті.
  var logoAssets = {
    vector: "img/logo-vector.svg?v=325",
    pulse: "img/logo-pulse.svg?v=325",
    vertex: "img/logo-vertex.svg?v=325"
  };

  function selectedLogo() {
    var name = document.documentElement.getAttribute("data-logo") || "vector";
    try { name = localStorage.getItem("vsv_logo_variant") || name; } catch (e) {}
    return logoAssets[name] ? name : "vector";
  }

  function paintLogo(name, save) {
    if (!logoAssets[name]) name = "vector";
    var src = logoAssets[name];
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      src = src.replace(".svg?", "-static.svg?");
    }
    window.VSV_LOGO_SRC = src;
    document.documentElement.setAttribute("data-logo", name);
    document.querySelectorAll(".brand-mark img, .hero-mark img, .foot-brand img, .boot-mark img, .chart-loading img, .ai-brand, .vsv-tag img").forEach(function (img) {
      if (img.getAttribute("src") !== src) img.setAttribute("src", src);
    });
    var favicon = document.getElementById("site-favicon");
    if (favicon) favicon.setAttribute("href", src);
    if (save) { try { localStorage.setItem("vsv_logo_variant", name); } catch (e) {} }
    document.dispatchEvent(new CustomEvent("vsv:logo", { detail: { name: name, src: src } }));
  }

  function serverLogo() {
    var cfg = window.INFOSITE_CONFIG || {};
    var base = (cfg.BOT_API_BASE || "").replace(/\/+$/, "") || window.location.origin;
    try {
      fetch(base + "/api/site/logo", { cache: "no-store", credentials: "omit" })
        .then(function (r) { return r.json(); })
        .then(function (d) { if (d && logoAssets[d.variant]) paintLogo(d.variant, true); })
        .catch(function () {});
    } catch (e) {}
  }
  serverLogo();
  setInterval(serverLogo, 10 * 60 * 1000);

  var logoMotionQuery = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  if (logoMotionQuery) {
    var syncLogoMotion = function () { paintLogo(selectedLogo(), false); };
    if (logoMotionQuery.addEventListener) logoMotionQuery.addEventListener("change", syncLogoMotion);
    else if (logoMotionQuery.addListener) logoMotionQuery.addListener(syncLogoMotion);
  }

  paintLogo(selectedLogo(), false);

  if (window.VSV_DEMO) setTimeout(function () {
    var c = document.getElementById("conn");
    if (c) {
      c.className = "conn conn--wait";
      c.textContent = "● демо-дані";
      c.title = "Демонстраційні дані. Для живого API приберіть ?demo=1 з адреси.";
    }
  }, 180);
})();
