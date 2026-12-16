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

  document.querySelectorAll(".main-nav a").forEach(function (a) {
    a.addEventListener("click", function () {
      document.querySelectorAll(".main-nav a").forEach(function (x) { x.classList.remove("active"); });
      a.classList.add("active");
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
