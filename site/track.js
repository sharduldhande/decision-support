// Visitor analytics on top of Google Analytics page views: which site a visitor
// came from, how long each section is on screen, and which buttons they use.
// The same file is served on decisionsupport.sharduldhande.com ("basic") and
// aws.sharduldhande.com ("aws").
(function () {
  function send(name, params) {
    if (typeof window.gtag === "function") window.gtag("event", name, params);
  }
  var site = location.hostname.indexOf("aws.") === 0 ? "aws" : "basic";

  // Moving between the two sites, either way and however they got there:
  // a cookie shared by both subdomains remembers the last one opened.
  var last = document.cookie.match(/(?:^|; )ds_site=(\w+)/);
  if (last && last[1] !== site) send("site_switch", { from_site: last[1], to_site: site });
  var shared = /(^|\.)sharduldhande\.com$/.test(location.hostname) ? "; domain=.sharduldhande.com" : "";
  document.cookie = "ds_site=" + site + shared + "; path=/; max-age=31536000; SameSite=Lax; Secure";

  // Time per section. Each second the tab is visible and the visitor has been
  // active in the last minute, a section counts if it fills at least a third
  // of the window or is entirely on screen.
  var sections = Array.prototype.slice.call(document.querySelectorAll("header.sign, section[id]"));
  var unsent = {};
  var lastActive = Date.now();
  ["scroll", "pointermove", "pointerdown", "keydown", "touchstart"].forEach(function (t) {
    addEventListener(t, function () { lastActive = Date.now(); }, { passive: true });
  });

  setInterval(function () {
    if (document.visibilityState !== "visible" || Date.now() - lastActive > 60000) return;
    var vh = innerHeight;
    sections.forEach(function (el) {
      var r = el.getBoundingClientRect();
      var shown = Math.min(r.bottom, vh) - Math.max(r.top, 0);
      if (shown <= 0) return;
      if (shown >= vh / 3 || shown >= r.height - 1) {
        var name = el.id || "intro";
        unsent[name] = (unsent[name] || 0) + 1;
      }
    });
  }, 1000);

  // Sent when the tab is hidden or closed, and every minute while it is open.
  function flush() {
    Object.keys(unsent).forEach(function (name) {
      if (unsent[name] >= 2) send("section_time", { section: name, seconds: unsent[name], site: site });
    });
    unsent = {};
  }
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "hidden") flush();
  });
  addEventListener("pagehide", flush);
  setInterval(flush, 60000);

  // In-page navigation. Runs (sample vs. own PDF) are tracked in app.js.
  document.addEventListener("click", function (e) {
    var el = e.target.closest && e.target.closest("a[href^='#']");
    if (el) send("section_nav", { section: el.getAttribute("href").slice(1), site: site });
  });
  document.addEventListener("change", function (e) {
    if (e.target.type === "file" && e.target.files && e.target.files.length) send("choose_pdf", { site: site });
  });
})();
