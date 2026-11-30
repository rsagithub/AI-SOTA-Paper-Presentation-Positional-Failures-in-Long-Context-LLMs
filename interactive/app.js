/* Context Rot Lab: all numbers live in data.js (with table citations). */
(function () {
  "use strict";

  var D = window.CRE;
  var TABS = ["move", "filler", "probe", "product"];
  var HEART = "♥︎";
  var STAR = "★";

  function fresh() {
    return {
      move:    { model: "mimo", length: "64K", revealed: false, guess: 50, guessAt: null },
      filler:  { model: "mimo", filler: "neutral", revealed: false, guess: 50, guessAt: null },
      probe:   { model: "mimo", revealed: false, guess: 50, guessAt: null },
      product: { pick: null, revealed: false }
    };
  }
  var S = fresh();

  /* ---------- helpers ---------- */
  function $(sel, root) { return (root || document).querySelector(sel); }
  function $$(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }
  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function settingKey(tab) {
    var st = S[tab];
    if (tab === "move") return st.model + "|" + st.length;
    if (tab === "filler") return st.model + "|" + st.filler;
    return st.model;
  }

  /* Prompt map: n filler blocks with the problem inserted per layout.
     widthPct sets the bar's length so longer prompts look longer. */
  function promptMap(n, fillerKey, layout, widthPct, fillerTip, targetTip) {
    var map = el("div", "map");
    var strip = el("div", "strip");
    strip.style.width = widthPct + "%";
    var at = {
      end: [n],
      start: [0],
      middle: [n / 2],
      twice: [Math.round(n / 3), Math.round((2 * n) / 3)],
      dup: [n / 2, n]
    }[layout];
    for (var i = 0; i <= n; i++) {
      for (var k = 0; k < at.length; k++) {
        if (at[k] === i) {
          var t = el("div", "tgt", '<span class="tstar sym">' + STAR + "</span>");
          t.title = targetTip || "The problem";
          strip.appendChild(t);
        }
      }
      if (i < n) {
        var b = el("div", "blk f-" + fillerKey);
        b.title = fillerTip || D.fillers[fillerKey].tip;
        strip.appendChild(b);
      }
    }
    map.appendChild(strip);
    return map;
  }

  function pills(container, options, current, onPick) {
    container.innerHTML = "";
    options.forEach(function (opt) {
      var on = opt[0] === current;
      var b = el("button", "pill" + (on ? " on" : ""), opt[1]);
      b.type = "button";
      b.setAttribute("aria-pressed", on ? "true" : "false");
      b.addEventListener("click", function () { onPick(opt[0]); });
      container.appendChild(b);
    });
  }
  function modelPills(root, tab) {
    pills($('[data-key="model"]', root), D.models.map(function (m) { return [m.id, m.name]; }),
      S[tab].model, function (v) { S[tab].model = v; render(); });
  }

  function legend(container, items) {
    container.innerHTML = items.map(function (it) {
      return '<span class="lg"><i class="sw ' + it[0] + '"></i>' + it[1] + "</span>";
    }).join("");
  }

  function scoreShown(v, guess) {
    var s = el("div", "score");
    var html = "<b>" + v + "%</b><span>" + v / 2 + " of 50</span>";
    if (guess != null) html += '<span class="g"><span class="sym">' + HEART + "</span> Your prediction: " + guess + "%</span>";
    s.appendChild(el("div", "score-num", html));
    var track = el("div", "track");
    var fill = el("div", "fill");
    fill.style.width = v + "%";
    track.appendChild(fill);
    if (guess != null) {
      var m = el("span", "mark sym", HEART);
      m.style.left = guess + "%";
      m.title = "Your prediction: " + guess + "%";
      track.appendChild(m);
    }
    s.appendChild(track);
    return s;
  }

  function scoreHidden() {
    var s = el("div", "score");
    s.appendChild(el("div", "score-num", "<b>?</b>"));
    s.appendChild(el("div", "track"));
    return s;
  }

  function guessBox(tab) {
    var st = S[tab];
    var g = el("div", "guess");
    g.innerHTML =
      '<div class="guess-top"><span>Your prediction</span><output>' + st.guess + "%</output></div>" +
      '<div class="guess-row"><input type="range" min="0" max="100" step="2" value="' + st.guess +
      '" aria-label="Your prediction, in percent"><button class="reveal" type="button">Reveal <span class="sym">✦</span></button></div>';
    var range = $("input", g);
    var out = $("output", g);
    range.addEventListener("input", function () {
      st.guess = Number(range.value);
      out.textContent = range.value + "%";
    });
    $("button", g).addEventListener("click", function () {
      st.revealed = true;
      st.guessAt = settingKey(tab);
      render();
    });
    return g;
  }

  function dropChip(d) {
    var txt = d === 0 ? "Same as at the end"
      : Math.abs(d) + (Math.abs(d) === 1 ? " point " : " points ") + (d > 0 ? "higher" : "lower") + " than at the end";
    return el("span", "drop" + (d <= -10 ? " bad" : ""), txt);
  }

  function row(label, mapEl, scoreEl, drop) {
    var r = el("div", "row");
    var l = el("div", "rlabel", "<span>" + label + "</span>");
    if (drop != null) l.appendChild(dropChip(drop));
    r.appendChild(l);
    r.appendChild(mapEl);
    r.appendChild(scoreEl);
    return r;
  }

  function guessIfHere(tab) {
    return S[tab].guessAt === settingKey(tab) ? S[tab].guess : null;
  }

  function setTakeaways(root, show) {
    $$(".takeaway", root).forEach(function (t) { t.hidden = !show; });
  }

  var LONG_NOTE = " At 64,000 tokens, DeepSeek-V3.2 received a shorter filler of 60,000 tokens so that it had room for its reasoning output.";

  /* ---------- tab 1: move it ---------- */
  function renderMove() {
    var st = S.move, root = $("#panel-move");
    modelPills(root, "move");
    pills($('[data-key="length"]', root), [["8K", "8,000"], ["32K", "32,000"], ["64K", "64,000"]],
      st.length, function (v) { st.length = v; render(); });

    var d = D.move[st.model][st.length];
    var k = st.model === "deepseek" && st.length === "64K" ? 60 : parseInt(st.length, 10);
    $(".src-note", root).textContent = k === 60 ? LONG_NOTE : "";
    legend($(".legend", root), [["sw-tgt", "The problem"], ["f-ws", D.fillers.ws.name]]);

    var rows = $(".rows", root);
    rows.innerHTML = "";
    var w = (k / 64) * 100;
    rows.appendChild(row("At the end", promptMap(k, "ws", "end", w), scoreShown(d.end)));
    rows.appendChild(row("In the middle", promptMap(k, "ws", "middle", w),
      st.revealed ? scoreShown(d.middle, guessIfHere("move")) : guessBox("move"),
      st.revealed ? d.middle - d.end : null));
    setTakeaways(root, st.revealed);
  }

  /* ---------- tab 2: what's around it ---------- */
  function renderFiller() {
    var st = S.filler, root = $("#panel-filler");
    modelPills(root, "filler");
    pills($('[data-key="filler"]', root), ["ws", "qo", "neutral"].map(function (f) { return [f, D.fillers[f].name]; }),
      st.filler, function (v) { st.filler = v; render(); });

    var d = D.filler[st.model][st.filler];
    var k = st.model === "deepseek" ? 60 : 64;
    $(".src-note", root).textContent = k === 60 ? LONG_NOTE : "";
    legend($(".legend", root), [["sw-tgt", "The problem"], ["f-" + st.filler, D.fillers[st.filler].name]]);

    var rows = $(".rows", root);
    rows.innerHTML = "";
    var w = (k / 64) * 100;
    rows.appendChild(row("At the end", promptMap(k, st.filler, "end", w), scoreShown(d.end)));
    rows.appendChild(row("In the middle", promptMap(k, st.filler, "middle", w),
      st.revealed ? scoreShown(d.middle, guessIfHere("filler")) : guessBox("filler"),
      st.revealed ? d.middle - d.end : null));
    setTakeaways(root, st.revealed);
  }

  /* ---------- tab 3: math or the spot? ---------- */
  function renderProbe() {
    var st = S.probe, root = $("#panel-probe");
    modelPills(root, "probe");

    var d = D.probe[st.model], f = d.filler;
    legend($(".legend", root), [["sw-tgt", "The problem"], ["f-" + f, D.fillers[f].name + " (the filler that lowered this model's score the most)"]]);

    var rows = $(".rows", root);
    rows.innerHTML = "";
    var n = 16;
    rows.appendChild(row("At the end", promptMap(n, f, "end", 100), scoreShown(d.end)));
    rows.appendChild(row("In the middle", promptMap(n, f, "middle", 100), scoreShown(d.middle), d.middle - d.end));
    rows.appendChild(row("Twice in the middle", promptMap(n, f, "twice", 100),
      st.revealed ? scoreShown(d.twice) : scoreHidden(),
      st.revealed ? d.twice - d.end : null));
    rows.appendChild(row("In the middle and at the end", promptMap(n, f, "dup", 100),
      st.revealed ? scoreShown(d.dup, guessIfHere("probe")) : guessBox("probe"),
      st.revealed ? d.dup - d.end : null));
    setTakeaways(root, st.revealed);
  }

  /* ---------- tab 4: which product breaks first? ---------- */
  var PRODUCT_TIPS = {
    A: { filler: "Other practice problems", target: "Problem 50" },
    B: { filler: "Code and logs", target: "The task" },
    C: { filler: "Help pages with questions and answers", target: "The customer's question" }
  };

  function renderProduct() {
    var st = S.product, root = $("#panel-product");
    legend($(".legend", root), [
      ["sw-tgt", "The problem, task, or question"],
      ["f-qo", "Unanswered math problems"],
      ["f-neutral", "Code and logs"],
      ["f-ws", "Questions and answers"]
    ]);

    var wrap = $(".products", root);
    wrap.innerHTML = "";
    D.products.forEach(function (p) {
      var picked = st.pick === p.id;
      var c = el("article", "pcard" + (picked ? " picked" : "") + (st.revealed ? " tone-" + p.tone : ""));
      c.tabIndex = 0;
      c.setAttribute("role", "button");
      c.setAttribute("aria-pressed", picked ? "true" : "false");
      c.innerHTML =
        '<div class="pc-top"><span class="letter">' + p.id + "</span><h2>" + p.name + "</h2>" +
        (picked ? '<span class="pick"><span class="sym">' + HEART + "</span> Your choice</span>" : "") + "</div>" +
        '<p class="pdesc">' + p.desc + "</p>";
      var tips = PRODUCT_TIPS[p.id];
      c.appendChild(promptMap(p.tokens, p.filler, p.layout, (p.tokens / 60) * 100, tips.filler, tips.target));
      c.appendChild(el("div", "chips", p.chips.map(function (x) { return '<span class="chip">' + x + "</span>"; }).join("")));
      if (st.revealed) {
        c.appendChild(el("div", "verdict",
          '<span class="badge ' + p.tone + '">' + p.verdict + "</span><ul>" +
          p.evidence.map(function (e) { return "<li>" + e + "</li>"; }).join("") + "</ul>"));
      }
      function pick() { st.pick = p.id; render(); var again = $('.pcard[aria-pressed="true"]', wrap); if (again) again.focus(); }
      c.addEventListener("click", pick);
      c.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); }
      });
      wrap.appendChild(c);
    });

    $("[data-reveal-products]", root).hidden = st.revealed;
  }

  /* ---------- tabs + render ---------- */
  function render() {
    renderMove();
    renderFiller();
    renderProbe();
    renderProduct();
  }

  function showTab(t) {
    if (TABS.indexOf(t) < 0) t = "move";
    $$(".tab").forEach(function (b) {
      var on = b.getAttribute("data-tab") === t;
      b.classList.toggle("on", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    TABS.forEach(function (id) { $("#panel-" + id).hidden = id !== t; });
  }

  $$(".tab").forEach(function (b) {
    b.addEventListener("click", function () { location.hash = b.getAttribute("data-tab"); });
  });
  window.addEventListener("hashchange", function () { showTab(location.hash.slice(1)); });

  $("[data-reveal-products]").addEventListener("click", function () {
    S.product.revealed = true;
    render();
  });
  $(".reset").addEventListener("click", function () {
    S = fresh();
    render();
  });

  render();
  showTab(location.hash.slice(1));
})();
