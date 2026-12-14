/* 13.12: вибір фірмового лого. 14.12: вибір — ЛИШЕ тут, на сервері бота, і
   зберігається в БД (/api/site/logo, пише лише адміністратор); інфосайт його
   тільки читає. localStorage — кеш, щоб лого не блимало до відповіді сервера. */
(function () {
  var ASSETS = { vector: "/info/img/logo-vector.svg?v=325", pulse: "/info/img/logo-pulse.svg?v=325", vertex: "/info/img/logo-vertex.svg?v=325" };
  var NAMES = { vector: ["Sentinel", "Броньований стратег"], pulse: ["Nexus", "Технологічне ядро"], vertex: ["Forge", "Графітовий механізм"] };
  var SEL = ".brand-mark img, .topbar .brand img, .brandlogo, .ai-brand, .vsv-brand, .vsv-logo-img";
  function reduced() { return !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches); }
  function current() {
    var n = "vector";
    try { n = localStorage.getItem("vsv_logo_variant") || n; } catch (e) {}
    return ASSETS[n] ? n : "vector";
  }
  function srcOf(n) { var s = ASSETS[n] || ASSETS.vector; return reduced() ? s.replace(".svg?", "-static.svg?") : s; }
  function paint(n, save) {
    if (!ASSETS[n]) n = "vector";
    var src = srcOf(n);
    window.VSV_LOGO_SRC = src;
    document.documentElement.setAttribute("data-logo", n);
    var imgs = document.querySelectorAll(SEL);
    for (var i = 0; i < imgs.length; i++) if (imgs[i].getAttribute("src") !== src) imgs[i].setAttribute("src", src);
    var ico = document.querySelectorAll('link[rel="icon"], link[rel="apple-touch-icon"]');
    for (var j = 0; j < ico.length; j++) { ico[j].setAttribute("type", "image/svg+xml"); ico[j].setAttribute("href", src); }
    var opts = document.querySelectorAll(".vsv-logo-opt");
    for (var k = 0; k < opts.length; k++) {
      var on = opts[k].getAttribute("data-logo") === n;
      opts[k].classList.toggle("on", on);
      opts[k].setAttribute("aria-checked", on ? "true" : "false");
    }
    if (save) { try { localStorage.setItem("vsv_logo_variant", n); } catch (e) {} }
    if (save === "server") serverSave(n);
    try { document.dispatchEvent(new CustomEvent("vsv:logo", { detail: { name: n, src: src } })); } catch (e) {}
  }
  function serverSave(n) {
    try {
      fetch("/api/site/logo", { method: "POST", credentials: "same-origin",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ variant: n }) })
        .then(function (r) { if (!r.ok) serverLoad(); }).catch(function () {});
    } catch (e) {}
  }
  function serverLoad() {
    try {
      fetch("/api/site/logo", { credentials: "same-origin", cache: "no-store" })
        .then(function (r) { return r.json(); })
        .then(function (d) { if (d && ASSETS[d.variant] && d.variant !== current()) paint(d.variant, true); })
        .catch(function () {});
    } catch (e) {}
  }
  function picker() {
    var slot = document.getElementById("top-language");
    if (!slot || document.getElementById("vsv-logo-btn")) return;
    var wrap = document.createElement("div");
    wrap.className = "vsv-logo-wrap";
    var html = '<button id="vsv-logo-btn" type="button" class="vsv-logo-btn" title="Варіанти логотипа VSV" aria-expanded="false">' +
      '<img class="vsv-logo-img" alt="VSV"></button><div class="vsv-logo-pop" hidden role="radiogroup" aria-label="Варіанти логотипа VSV">' +
      '<div class="vsv-logo-head"><b>Фірмовий знак</b><small>Оберіть стиль логотипа</small></div>';
    for (var n in ASSETS) html += '<button type="button" class="vsv-logo-opt" role="radio" data-logo="' + n + '"><span class="pv"><img src="' + srcOf(n) + '" alt=""></span><span><b>' + NAMES[n][0] + '</b><small>' + NAMES[n][1] + '</small></span><i></i></button>';
    wrap.innerHTML = html + "</div>";
    slot.parentNode.insertBefore(wrap, slot);
    var btn = wrap.querySelector("#vsv-logo-btn"), pop = wrap.querySelector(".vsv-logo-pop");
    btn.addEventListener("click", function (e) { e.stopPropagation(); pop.hidden = !pop.hidden; btn.setAttribute("aria-expanded", pop.hidden ? "false" : "true"); });
    wrap.addEventListener("click", function (e) {
      var o = e.target.closest ? e.target.closest(".vsv-logo-opt") : null;
      if (o) { paint(o.getAttribute("data-logo"), "server"); pop.hidden = true; btn.setAttribute("aria-expanded", "false"); }
    });
    document.addEventListener("click", function (e) { if (!pop.hidden && !wrap.contains(e.target)) { pop.hidden = true; btn.setAttribute("aria-expanded", "false"); } });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape" && !pop.hidden) { pop.hidden = true; btn.setAttribute("aria-expanded", "false"); } });
  }
  function boot() { picker(); paint(current(), false); serverLoad(); }
  window.VSV_LOGO = { paint: paint, current: current, src: function () { return srcOf(current()); } };
  window.VSV_LOGO_SRC = srcOf(current());
  window.addEventListener("storage", function (e) { if (e.key === "vsv_logo_variant") paint(current(), false); });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
  // елементи, які сторінка дописує пізніше (таблиці ШІ тощо) — перефарбувати
  setInterval(function () { paint(current(), false); }, 4000);
})();
