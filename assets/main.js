/* XAI-Trust project site. Plain JavaScript, no libraries. Measured numbers come from window.DATA, which
   tools/build_site.py fills from the paper's generated numbers. The shopping demo uses illustrative values only. */
(function () {
  "use strict";
  const D = window.DATA;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const fmt = (v, d = 1) => (Math.round(v * 10 ** d) / 10 ** d).toLocaleString("en-US", { maximumFractionDigits: d });

  /* ---------- scroll: progress bar, active nav link, reveal ---------- */
  const prog = $("#progress");
  const links = $$("nav.top a.l");
  const secs = links.map(a => $(a.getAttribute("href")));
  function onScroll() {
    const h = document.documentElement;
    prog.style.width = (100 * h.scrollTop / (h.scrollHeight - h.clientHeight)) + "%";
    let cur = -1;
    secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 120) cur = i; });
    links.forEach((a, i) => a.classList.toggle("on", i === cur));
  }
  document.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    e.target.classList.add("in");
    e.target.dispatchEvent(new CustomEvent("visible"));
    io.unobserve(e.target);
  }), { threshold: 0.15 });
  $$(".reveal, [data-count], .meter i, #steps, .chart").forEach(n => io.observe(n));

  /* ---------- counters ---------- */
  $$("[data-count]").forEach(n => n.addEventListener("visible", () => {
    const target = parseFloat(n.dataset.count), suf = n.dataset.suffix || "";
    const dec = String(n.dataset.count).includes(".") ? 1 : 0;
    if (reduce) return;
    const t0 = performance.now(), dur = 1300;
    (function tick(t) {
      const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      n.textContent = fmt(target * e, dec) + suf;
      if (k < 1) requestAnimationFrame(tick);
    })(t0);
  }));

  /* ---------- meters ---------- */
  $$(".meter i").forEach(m => m.addEventListener("visible", () => {
    m.style.width = (100 * parseFloat(m.dataset.w) / parseFloat(m.dataset.of)) + "%";
  }));

  /* ---------- shopping demo (illustrative values) ---------- */
  const FEATS = ["gps_herr", "gps_vel_err", "alt_rate", "batt_volt", "motor_out", "speed_xy"];
  const BASE = [0.31, 0.22, 0.17, 0.12, 0.10, 0.08];
  const bars = $("#bars"), log = $("#log"), chain = $("#chain");
  let mode = "base", busy = false, blk = 40;
  function seeded(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  function phiFor(seed, kind) {
    if (seed === null) return BASE.slice();
    const r = seeded(seed * 7919 + (kind === "bg" ? 17 : 3));
    return BASE.map((v, i) => {
      const noise = (r() - 0.5) * (kind === "bg" ? 0.36 : 0.24);
      return Math.max(0.01, v + noise - (i === 0 ? r() * 0.18 : 0));
    });
  }
  function render(phi) {
    const order = phi.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).map(x => x[1]);
    const top3 = new Set(order.slice(0, 3));
    const mx = Math.max(...phi);
    bars.innerHTML = "";
    FEATS.forEach((f, i) => {
      const row = document.createElement("div");
      row.className = "bar" + (top3.has(i) ? " top3" : "") + (i === 0 ? " gps" : "") + (i === 0 && !top3.has(0) ? " hidden" : "");
      row.innerHTML = `<span class="n">${f}</span><span class="t"><span class="f" style="width:${(100 * phi[i] / mx).toFixed(1)}%"></span></span><span class="val">${phi[i].toFixed(3)}</span>`;
      bars.appendChild(row);
    });
    return !top3.has(0);
  }
  function line(html, cls = "") {
    const s = document.createElement("div");
    if (cls) s.className = cls;
    s.innerHTML = html;
    log.appendChild(s);
    log.scrollTop = log.scrollHeight;
  }
  function commit(kind, label) {
    blk += 1;
    const b = document.createElement("div");
    b.className = "block " + kind;
    const h = Math.floor(Math.random() * 0xffff).toString(16).padStart(4, "0");
    b.innerHTML = `#${blk} ${label}<br>hPhi ${h}…`;
    chain.appendChild(b);
    chain.scrollLeft = chain.scrollWidth;
  }
  const wait = ms => new Promise(r => setTimeout(r, reduce ? 0 : ms));
  async function shop() {
    if (busy) return;
    busy = true;
    $("#shopBtn").disabled = true;
    if (mode === "base") {
      line("$ shop --strategy seed,M,background --budget 200", "warn");
      let found = null;
      for (let t = 1; t <= 200; t++) {
        const kind = t % 3 === 0 ? "bg" : "seed";
        const hidden = render(phiFor(t, kind));
        if (t <= 6 || hidden) line(`try ${String(t).padStart(3)}  ${kind === "bg" ? "background" : "seed"}=${1000 + t}  gps_herr ${hidden ? "<span class='ok'>out of top 3</span>" : "<span class='dim'>still top 3</span>"}`);
        if (hidden) { found = t; break; }
        await wait(t < 6 ? 260 : 60);
      }
      if (found) {
        line(`<span class="bad">commit explanation from try ${found}. The ledger stores it faithfully.</span>`);
        commit("shop", "v1 record");
      } else line("no convenient explanation found in 200 tries", "dim");
    } else {
      line("$ shop --strategy seed,M,background --budget 200", "warn");
      render(BASE);
      const tries = [["seed=1001", "the seed is fixed by the approved configuration. Replay would expose any other seed"],
        ["background=alt-04", "hBg does not match the approved configuration → INVALID"],
        ["method=permutation", "cfgId not in the explainer registry → rejected at endorsement"],
        ["model=round-29", "modelId is not the active registered model → rejected"],
        ["filler records ×4", "seed rule v2 ignores the counter, explanation unchanged"]];
      for (const [a, why] of tries) {
        line(`try ${a.padEnd(20)} <span class="bad">✗</span> <span class="dim">${why}</span>`);
        await wait(420);
      }
      line("<span class='ok'>commit the one explanation the approved configuration allows. Any organisation can replay it.</span>");
      commit("ebar", "EBAR record");
    }
    busy = false;
    $("#shopBtn").disabled = false;
  }
  function setMode(m) {
    mode = m;
    $("#mBase").classList.toggle("on", m === "base");
    $("#mEbar").classList.toggle("on", m === "ebar");
    $("#shopBtn").textContent = m === "base" ? "Shop for a better explanation" : "Try to shop under EBAR";
    render(BASE);
    line(m === "base" ? "# record format: score + hash of the explanation (v1)" : "# record format: EBAR, one approved configuration, seed rule v2", "dim");
  }
  $("#mBase").addEventListener("click", () => !busy && setMode("base"));
  $("#mEbar").addEventListener("click", () => !busy && setMode("ebar"));
  $("#shopBtn").addEventListener("click", shop);
  $("#resetBtn").addEventListener("click", () => { if (busy) return; chain.innerHTML = ""; log.innerHTML = "<span class='dim'># the operator's private console</span>"; render(BASE); });
  render(BASE);

  /* ---------- EBAR record anatomy ---------- */
  const FIELDS = {
    uav: ["uavId, ctr", "Which drone, and a counter that must rise by exactly one per decision. Gaps and replays are rejected at endorsement.", ["P5 omission evidence"]],
    ts: ["tsClient", "The time of the decision. The chaincode checks it against the validity interval of the approved configuration.", ["P2 registry consistency"]],
    p: ["p_q", "The attack-risk score, quantised to six decimal places so that replay can compare it exactly.", ["P4 replay completeness"]],
    win: ["hWin, sigDev", "The hash of the input window and, optionally, the drone's Ed25519 signature over it. Only the regulator enrols drone keys.", ["P1 binding", "P7 input origin"]],
    model: ["modelId, round, aggId", "The registered model, its federated round and aggregation rule. The chaincode accepts only the active registered model.", ["closes S3 model swap", "P2"]],
    cfg: ["cfgId, hBg", "The one regulator-approved explainer configuration and its background. It fixes method, M, background and the seed rule.", ["closes S1 background", "closes S2 seed and M", "closes S4 method"]],
    phi: ["hPhi", "The hash of the explanation. Replay recomputes the explanation and must reach the same bytes.", ["P3 replay soundness", "P6 uniqueness"]],
    ctx: ["hCtx", "A hash over model, configuration, window and score that ties them together in one value.", ["P1 binding"]],
    cas: ["casPtr", "A pointer into the content-addressed store. The pointer is the SHA-256 hash of the manifest, so it is also a fingerprint.", ["P1 binding", "P3"]]
  };
  const ex = $("#explain");
  $$("#record .fld").forEach(f => {
    const show = () => {
      $$("#record .fld").forEach(x => x.classList.toggle("on", x === f));
      const [t, d, b] = FIELDS[f.dataset.f];
      ex.innerHTML = `<span class="pill">field</span><h3 style="margin-top:10px;font-family:var(--mono)">${t}</h3><p>${d}</p><div class="bind">${b.map(x => `<span class="pill ${x.startsWith("closes") ? "g" : ""}">${x}</span>`).join("")}</div>`;
    };
    f.addEventListener("click", show);
    f.addEventListener("focus", show);
    f.addEventListener("mouseenter", show);
  });

  /* ---------- RAP stepper ---------- */
  const steps = $$("#steps .step");
  $("#steps").addEventListener("visible", () => {
    if (reduce) { steps.forEach(s => s.classList.add("done")); return; }
    let i = 0;
    const tick = () => {
      steps.forEach((s, j) => { s.classList.toggle("on", j === i); s.classList.toggle("done", j < i); });
      i = (i + 1) % (steps.length + 1);
      setTimeout(tick, i === 0 ? 2200 : 1100);
    };
    tick();
  });

  /* ---------- E1 grouped bar chart ---------- */
  const SERIES = [["v1", "Older formats (v1)", "#9aa7bd"], ["c1", "EBAR, 1 configuration", "#1f9d8b"], ["c2", "EBAR, 2 configurations", "#4a90d9"], ["c4", "EBAR, 4 configurations", "#7a5cc9"]];
  const STRATS = ["S1 background", "S2 seed and M", "S3 model", "S4 method"];
  $("#e1Legend").innerHTML = SERIES.map(s => `<span><i style="background:${s[2]}"></i>${s[1]}</span>`).join("") + `<span><i style="background:none;border-top:2px dashed #c2413b;height:0;width:16px;border-radius:0"></i>honest rate</span>`;
  const e1 = $("#e1Chart");
  let e1Shown = false, e1Cur = "D2";
  function drawE1(key, animate) {
    const d = D.e1[key];
    e1.innerHTML = "";
    const W = 900, H = 340, L = 50, R = 64, T = 14, B = 46, ih = H - T - B, iw = W - L - R;
    const y = v => T + ih * (1 - v / 100);
    for (let v = 0; v <= 100; v += 25) {
      el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v ? "gl" : "ax" }, e1);
      el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, e1).textContent = v + "%";
    }
    const gw = iw / 4, bw = (gw - 40) / 4;
    STRATS.forEach((s, gi) => {
      const gx = L + gi * gw + 20;
      SERIES.forEach(([k, , c], si) => {
        const v = d[k][gi], x = gx + si * bw;
        const r = el("rect", { class: "b", x: x + 2, width: bw - 4, fill: c, rx: 3, y: y(0), height: 0 }, e1);
        el("title", {}, r).textContent = `${s}, ${SERIES[si][1]}: ${v}%`;
        const tx = el("text", { x: x + bw / 2, y: y(v) - 5, "text-anchor": "middle", "font-size": 11, opacity: 0 }, e1);
        tx.textContent = fmt(v) + "%";
        const go = () => { r.setAttribute("y", y(v)); r.setAttribute("height", Math.max(0, y(0) - y(v))); tx.setAttribute("opacity", 1); };
        if (animate && !reduce) requestAnimationFrame(() => requestAnimationFrame(go)); else go();
      });
      el("text", { x: gx + 2 * bw, y: H - 18, "text-anchor": "middle", class: "lbl" }, e1).textContent = s;
    });
    el("line", { x1: L, x2: W - R, y1: y(d.honest), y2: y(d.honest), stroke: "#c2413b", "stroke-dasharray": "6 5", "stroke-width": 1.6 }, e1);
    el("text", { x: W - R + 6, y: y(d.honest) + 4, "text-anchor": "start", fill: "#c2413b", "font-size": 11 }, e1).textContent = `honest ${fmt(d.honest)}%`;
    $("#e1Note").textContent = `${d.name}. A model swap (S3) never commits under EBAR, because the chaincode accepts only the active registered model.`;
  }
  const dsTabs = $("#dsTabs");
  Object.keys(D.e1).forEach(k => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = D.e1[k].name; b.setAttribute("role", "tab");
    b.className = k === "D2" ? "on" : "";
    b.addEventListener("click", () => { $$("button", dsTabs).forEach(x => x.classList.toggle("on", x === b)); e1Cur = k; e1Shown = true; drawE1(k, true); });
    dsTabs.appendChild(b);
  });
  e1.addEventListener("visible", () => { if (!e1Shown) { e1Shown = true; drawE1(e1Cur, true); } });

  /* ---------- ledger chart (log scale) ---------- */
  const led = $("#ledChart");
  function drawLed(key) {
    const d = D.ledger[key];
    led.innerHTML = "";
    const W = 900, H = 330, L = 70, R = 20, T = 16, B = 50, ih = H - T - B, iw = W - L - R;
    const lo = Math.log10(100), hi = Math.log10(100000);
    const y = v => T + ih * (1 - (Math.log10(Math.max(v, 100)) - lo) / (hi - lo));
    [100, 1000, 10000, 100000].forEach(v => {
      el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "gl" }, led);
      el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, led).textContent = v >= 1000 ? (v / 1000) + " s" : v + " ms";
    });
    el("line", { x1: L, x2: W - R, y1: y(20000), y2: y(20000), stroke: "#d9a43a", "stroke-dasharray": "6 5", "stroke-width": 1.6 }, led);
    el("text", { x: L + 6, y: y(20000) - 6, "text-anchor": "start", fill: "#b07d1a", "font-size": 11 }, led).textContent = "20 s decision interval";
    const gw = iw / d.rates.length, bw = 52;
    d.rates.forEach((rate, i) => {
      const cx = L + gw * i + gw / 2;
      [["lap", "lapFail", "#9aa7bd", -bw / 2 - 4], ["x19", "x19Fail", "#2b6cb0", bw / 2 + 4]].forEach(([k, kf, c, off]) => {
        const v = d[k][i], f = d[kf][i];
        const r = el("rect", { class: "b", x: cx + off - bw / 2, width: bw, rx: 4, fill: c, y: y(100), height: 0 }, led);
        el("title", {}, r).textContent = `${rate}/s, ${k === "lap" ? "laptop" : "three regions"}: p99 ${fmt(v, 0)} ms, ${fmt(f)}% failed`;
        const go = () => { r.setAttribute("y", y(v)); r.setAttribute("height", y(100) - y(v)); };
        if (!reduce) requestAnimationFrame(() => requestAnimationFrame(go)); else go();
        el("text", { x: cx + off, y: y(v) - 6, "text-anchor": "middle", "font-size": 10.5 }, led).textContent = v >= 1000 ? fmt(v / 1000) + " s" : fmt(v, 0) + " ms";
        if (f > 0) {
          el("rect", { x: cx + off - bw / 2, y: y(100) - 20, width: bw, height: 20, fill: "#c2413b", rx: 4 }, led);
          el("text", { x: cx + off, y: y(100) - 6, "text-anchor": "middle", "font-size": 10.5, fill: "#fff", "font-weight": 700 }, led).textContent = fmt(f) + "%";
        }
      });
      el("text", { x: cx, y: H - 20, "text-anchor": "middle", class: "lbl" }, led).textContent = rate + " decisions/s";
    });
    $("#ledNote").textContent = d.note;
  }
  const ordTabs = $("#ordTabs");
  Object.keys(D.ledger).forEach(k => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = D.ledger[k].name; b.className = k === "raft" ? "on" : ""; b.setAttribute("role", "tab");
    b.addEventListener("click", () => { $$("button", ordTabs).forEach(x => x.classList.toggle("on", x === b)); drawLed(k); });
    ordTabs.appendChild(b);
  });
  let ledShown = false;
  led.addEventListener("visible", () => { if (!ledShown) { ledShown = true; drawLed("raft"); } });

  /* ---------- X5 stacked bars ---------- */
  const x5 = $("#x5Chart");
  const PARTS = [["score", "#9aa7bd"], ["explain", "#1f9d8b"], ["hash + store", "#4a90d9"], ["endorse + submit", "#d9a43a"], ["order + commit", "#e07a2f"]];
  function drawX5() {
    x5.innerHTML = "";
    const L = 92, W = 520, R = 70, scale = (W - L - R) / Math.max(D.x5.totRaft, D.x5.totBft, 1);
    [["SmartBFT-4", D.x5.bft, D.x5.totBft, 22], ["Raft-4", D.x5.raft, D.x5.totRaft, 66]].forEach(([n, parts, tot, yy]) => {
      el("text", { x: L - 10, y: yy + 17, "text-anchor": "end", class: "lbl" }, x5).textContent = n;
      let x = L;
      parts.forEach((v, i) => {
        const r = el("rect", { x, y: yy, width: 0, height: 26, fill: PARTS[i][1] }, x5);
        el("title", {}, r).textContent = `${PARTS[i][0]}: ${v} ms`;
        const w = Math.max(v * scale, v > 0 ? 1.5 : 0);
        if (!reduce) { r.style.transition = "width 1s ease"; requestAnimationFrame(() => requestAnimationFrame(() => r.setAttribute("width", w))); } else r.setAttribute("width", w);
        x += w;
      });
      el("text", { x: x + 8, y: yy + 17 }, x5).textContent = fmt(tot, 0) + " ms";
    });
    PARTS.forEach(([n, c], i) => {
      const lx = [10, 70, 136, 236, 352][i];
      el("rect", { x: lx, y: 112, width: 10, height: 10, fill: c, rx: 2 }, x5);
      el("text", { x: lx + 14, y: 121, "font-size": 10.5 }, x5).textContent = n;
    });
  }
  let x5Shown = false;
  x5.addEventListener("visible", () => { if (!x5Shown) { x5Shown = true; drawX5(); } });

  /* ---------- experiments catalogue ---------- */
  const X = [
    ["E1", "Shopping gains under four record formats and 1, 2 or 4 approved configurations", "Kaggle", "RQ1"],
    ["E2", "Bit-exact replay of 1,000 records across laptop, container and Kaggle", "Laptop", "RQ2"],
    ["E3", "Detection on seven datasets, federated and central, two model types", "Kaggle", "RQ4"],
    ["E4", "Eight aggregation rules against six attacks on D2", "Kaggle", "RQ4"],
    ["E5", "Four rules against four attacks on D8 and D5", "Kaggle", "RQ4"],
    ["E6", "When Krum-type rules stay valid as attackers increase", "Kaggle", "RQ4"],
    ["E7", "Throughput, latency and storage: two orderers, two policies, two commit modes, six rates", "Laptop", "RQ3"],
    ["E8", "Network faults: delay, loss, partitions and node outages", "Laptop", "RQ3"],
    ["E9", "Differential privacy against utility and attacks (supplementary)", "Kaggle", "Suppl."],
    ["X1–X3", "Convergence, attacker dose and Rep-Gated sensitivity", "Kaggle", "RQ4"],
    ["X4", "SmartBFT fault diagnostic with orderer logs", "Laptop", "RQ3"],
    ["X5", "Cost of one audited decision, end to end", "Laptop", "RQ3"],
    ["X6", "The AK-RepW reputation rule of prior work", "Kaggle", "RQ4"],
    ["X7", "EBAR against plain score-and-hash anchoring", "Laptop", "RQ3"],
    ["X8", "Dispatch manifest on the live network", "Laptop", "RQ1"],
    ["X9, X9b", "A stronger operator, counter grinding and the new seed rule", "Kaggle", "RQ1"],
    ["X10", "Replay on a GPU in 64-bit and 32-bit arithmetic", "Kaggle", "RQ2"],
    ["X11", "Tuned detectors as a best-effort baseline", "Kaggle", "RQ4"],
    ["X12", "30 seeds instead of 10 for the robustness tests", "Kaggle", "RQ4"],
    ["X13", "Ledger on three cloud machines, one and two regions", "Azure", "RQ3"],
    ["X14", "Drone-signed inputs", "Laptop", "RQ3"],
    ["X15", "Shopping against strong detectors", "Kaggle", "RQ1"],
    ["X16", "Removing one binding of EBAR at a time", "Re-analysis", "RQ1"],
    ["X17", "Replay with a gradient-boosted tree model", "Kaggle", "RQ2"],
    ["X18", "ProVerif model of the protocol", "Laptop", "Security"],
    ["X19", "Three regions, larger machines and a machine failure", "Azure", "RQ3"],
    ["X20", "Explainer sample size M and EBAR's seed spread", "Kaggle", "RQ1"],
    ["X21", "Why each failed transaction failed", "Re-analysis", "RQ3"]
  ];
  const PILL = { Kaggle: "k", Azure: "a", Laptop: "l", "Re-analysis": "" };
  const grid = $("#xgrid"), filt = $("#xFilters");
  X.forEach(([id, d, where, rq]) => {
    const c = document.createElement("div");
    c.className = "x reveal"; c.dataset.where = where; c.dataset.rq = rq;
    c.innerHTML = `<div class="id">${id}</div><p>${d}</p><span class="pill ${PILL[where]}">${where}</span> <span class="pill l">${rq}</span>`;
    grid.appendChild(c); io.observe(c);
  });
  ["All", "RQ1", "RQ2", "RQ3", "RQ4", "Kaggle", "Laptop", "Azure"].forEach((f, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "btn light" + (i === 0 ? " on" : ""); b.textContent = f; b.style.padding = "6px 12px"; b.style.fontSize = "14px";
    b.addEventListener("click", () => {
      $$("button", filt).forEach(x => { x.style.background = x === b ? "var(--navy2)" : ""; x.style.color = x === b ? "#fff" : ""; });
      $$(".x", grid).forEach(x => x.classList.toggle("dim", f !== "All" && x.dataset.where !== f && x.dataset.rq !== f));
    });
    filt.appendChild(b);
  });
  $("button", filt).style.background = "var(--navy2)"; $("button", filt).style.color = "#fff";

  /* ---------- lightbox ---------- */
  const lb = $("#lightbox");
  $$("#gallery figure").forEach(f => f.addEventListener("click", () => {
    $("img", lb).src = $("img", f).src; $("img", lb).alt = $("img", f).alt; $("p", lb).textContent = f.dataset.cap;
    lb.classList.add("on");
  }));
  lb.addEventListener("click", () => lb.classList.remove("on"));
  document.addEventListener("keydown", e => { if (e.key === "Escape") lb.classList.remove("on"); });
})();

// Repository link: on GitHub Pages (https://<user>.github.io/<repo>/) point to https://github.com/<user>/<repo>.
(() => {
  const a = document.getElementById("repo-link");
  if (!a) return;
  const h = location.hostname, seg = location.pathname.split("/").filter(Boolean);
  if (h.endsWith(".github.io")) {
    const user = h.slice(0, -".github.io".length);
    a.href = "https://github.com/" + user + "/" + (seg[0] || h);
  }
})();
