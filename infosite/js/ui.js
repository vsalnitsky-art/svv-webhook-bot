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

  ["pp-closed-head", "notify-head"].forEach(function (id) {
    var el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.click(); }
    });
  });

  var logoButton = document.getElementById("logo-style-btn");
  var logoPicker = document.getElementById("logo-picker");
  var logoOptions = Array.prototype.slice.call(document.querySelectorAll(".logo-option[data-logo]"));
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
    logoOptions.forEach(function (option) {
      var optionName = option.getAttribute("data-logo");
      var preview = option.querySelector(".logo-preview img");
      if (preview && logoAssets[optionName]) {
        var previewSrc = logoAssets[optionName];
        if (src.indexOf("-static.svg?") >= 0) previewSrc = previewSrc.replace(".svg?", "-static.svg?");
        if (preview.getAttribute("src") !== previewSrc) preview.setAttribute("src", previewSrc);
      }
      var on = optionName === name;
      option.classList.toggle("on", on);
      option.setAttribute("aria-checked", on ? "true" : "false");
      option.setAttribute("tabindex", on ? "0" : "-1");
    });
    if (save) { try { localStorage.setItem("vsv_logo_variant", name); } catch (e) {} }
    document.dispatchEvent(new CustomEvent("vsv:logo", { detail: { name: name, src: src } }));
  }

  function closeLogoPicker(returnFocus) {
    if (!logoPicker || !logoButton) return;
    logoPicker.hidden = true;
    logoButton.setAttribute("aria-expanded", "false");
    logoButton.classList.remove("on");
    if (returnFocus) logoButton.focus();
  }

  if (logoButton && logoPicker) {
    logoButton.addEventListener("click", function () {
      var opening = logoPicker.hidden;
      if (!opening) { closeLogoPicker(false); return; }
      logoPicker.hidden = false;
      logoButton.setAttribute("aria-expanded", "true");
      logoButton.classList.add("on");
      var current = logoPicker.querySelector('.logo-option[data-logo="' + selectedLogo() + '"]');
      if (current) current.focus();
    });

    logoOptions.forEach(function (option) {
      option.addEventListener("click", function () { paintLogo(option.getAttribute("data-logo"), true); });
      option.addEventListener("keydown", function (e) {
        var index = logoOptions.indexOf(option), next = -1;
        if (e.key === "ArrowDown" || e.key === "ArrowRight") next = (index + 1) % logoOptions.length;
        if (e.key === "ArrowUp" || e.key === "ArrowLeft") next = (index - 1 + logoOptions.length) % logoOptions.length;
        if (e.key === "Home") next = 0;
        if (e.key === "End") next = logoOptions.length - 1;
        if (next >= 0) {
          e.preventDefault();
          logoOptions[next].click();
          logoOptions[next].focus();
        }
      });
    });

    document.addEventListener("click", function (e) {
      if (!logoPicker.hidden && !e.target.closest(".logo-picker-wrap")) closeLogoPicker(false);
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && !logoPicker.hidden) { e.preventDefault(); closeLogoPicker(true); }
    });
  }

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
