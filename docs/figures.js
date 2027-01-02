/* Interactive figures for adversarial-pangram. Data: data/*.js (built by .plotting/build_site.py). */
(() => {
  const D = window.SITE_DATA;
  const EX = window.EXAMPLES;
  EX.forEach((e) => { e.scores = e.scores.map((v) => v / 1000); }); // stored in thousandths
  const RP = window.REPLAY;
  const HU = window.HUMAN; // mean scores of human-written Dolly answers (.plotting/score_human.py)

  const COLOR = { best: "#E9A23B", fit100: "#686862", idealens: "#3295B2", anagram: "#9873B9" };
  const METHOD_COLOR = {
    quest: "#E9A23B", restart: "#3295B2", sentence: "#64A68A",
    branch: "#C94F60", early: "#9873B9", "branch-restart": "#8C6D4F",
  };
  const VERDICT = { keep: "#167340", reject: "#b22222", bar: "#4477aa" }; // as in the README replay GIF

  /* ---------- helpers ---------- */
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const f2 = d3.format(".2f");
  const f3 = d3.format(".3f");
  const usd = (v) => `$${f2(v)}`;
  const comma = d3.format(",");
  const tokens = (v) => (v === 0 ? "0" : `${d3.format("~g")(v / 1e6)}M`);
  const logTick = (v) => (v >= 1000 ? `${d3.format("~g")(v / 1000)}K` : d3.format("~g")(v));
  const chipColor = d3.scaleLinear().domain([0, 0.5, 1]).range(["#d5eedd", "#f3f0e4", "#f7d3d3"]).clamp(true);
  const chip = (s, digits = 4) => `<span class="score-chip" style="background:${chipColor(s)}">${s.toFixed(digits)}</span>`;
  const swatch = (c) => `<span class="tip-swatch" style="background:${c}"></span>`;
  const row = (label, value, color) => `<div class="tip-row">${color ? swatch(color) : ""}<span>${label}</span><b>${value}</b></div>`;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  let tip;
  function showTip(html, event) {
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-tip";
      document.body.appendChild(tip);
    }
    tip.innerHTML = html;
    tip.style.display = "block";
    const pad = 14;
    const r = tip.getBoundingClientRect();
    let x = event.clientX + pad;
    let y = event.clientY + pad;
    if (x + r.width > innerWidth - 8) x = event.clientX - r.width - pad;
    if (y + r.height > innerHeight - 8) y = event.clientY - r.height - pad;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  }
  const hideTip = () => tip && (tip.style.display = "none");

  function frame(el, width, height, m) {
    const svg = d3.select(el).append("svg").attr("class", "chart-svg").attr("width", width).attr("height", height)
      .attr("viewBox", `0 0 ${width} ${height}`);
    const g = svg.append("g").attr("transform", `translate(${m.left},${m.top})`);
    return { svg, g, iw: width - m.left - m.right, ih: height - m.top - m.bottom };
  }

  function axes(g, x, y, iw, ih, o = {}) {
    const yAx = d3.axisLeft(y).tickSizeOuter(0);
    if (o.yTicks) yAx.tickValues(o.yTicks);
    if (o.yFormat) yAx.tickFormat(o.yFormat);
    g.append("g").attr("class", "chart-grid-lines")
      .call(d3.axisLeft(y).tickValues(o.yTicks || y.ticks(o.yCount || 6)).tickSize(-iw).tickFormat(""));
    if (!o.yTicks && o.yCount) yAx.ticks(o.yCount);
    const xAx = d3.axisBottom(x).tickSizeOuter(0);
    if (o.xTicks) xAx.tickValues(o.xTicks);
    if (o.xFormat) xAx.tickFormat(o.xFormat);
    g.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${ih})`).call(xAx);
    g.append("g").attr("class", "chart-axis").call(yAx);
    if (o.xLabel) g.append("text").attr("class", "chart-axis-label").attr("x", iw / 2).attr("y", ih + 36).attr("text-anchor", "middle").text(o.xLabel);
    if (o.yLabel) g.append("text").attr("class", "chart-axis-label").attr("transform", "rotate(-90)").attr("x", -ih / 2).attr("y", -38).attr("text-anchor", "middle").text(o.yLabel);
    if (o.title) {
      const t = g.append("text").attr("class", "chart-title").attr("x", iw / 2).attr("y", o.titleY ?? -12).attr("text-anchor", "middle").text(o.title);
      // shrink a title that is wider than the plot plus its margins (phones)
      const w = t.node().getComputedTextLength(), room = iw + 36;
      if (w > room) t.style("font-size", `${(parseFloat(getComputedStyle(t.node()).fontSize) * room) / w}px`);
    }
  }

  function topAxis(g, x, positions, labels, iw, label) {
    const ax = d3.axisTop(x).tickValues(positions).tickFormat((_, i) => labels[i]).tickSizeOuter(0);
    g.append("g").attr("class", "chart-axis").call(ax);
    g.append("text").attr("class", "chart-axis-label").attr("x", iw / 2).attr("y", -30).attr("text-anchor", "middle").text(label);
  }

  // Handwritten note (centered) with a gently curved arrow from the nearest edge of the text to `to`.
  // `bend` sets how far the arrow bows, as a fraction of its length (sign picks the side).
  // `gap` stops the arrow that many pixels short of `to` (e.g. to point at a dot without covering it).
  function handNote(g, text, at, to, anchor = "middle", bend = 0.15, gap = 0) {
    const n = g.append("g").attr("class", "chart-focus");
    const t = n.append("text").attr("class", "hand-note").attr("x", at[0]).attr("y", at[1]).attr("text-anchor", anchor);
    text.split("\n").forEach((l, i) => t.append("tspan").attr("x", at[0]).attr("dy", i ? "1.15em" : 0).text(l));
    const b = t.node().getBBox();
    const cx = b.x + b.width / 2, cy = b.y + b.height / 2;
    let s;
    if (to[1] > b.y + b.height + 4 && to[0] > b.x - 10 && to[0] < b.x + b.width + 10) s = [cx, b.y + b.height + 3];
    else if (to[1] < b.y - 4 && to[0] > b.x - 10 && to[0] < b.x + b.width + 10) s = [cx, b.y - 3];
    else if (to[0] > cx) s = [b.x + b.width + 5, cy];
    else s = [b.x - 5, cy];
    const dx = to[0] - s[0], dy = to[1] - s[1];
    const c = [(s[0] + to[0]) / 2 - dy * bend, (s[1] + to[1]) / 2 + dx * bend];
    if (gap) {
      const len = Math.hypot(to[0] - c[0], to[1] - c[1]);
      to = [to[0] - (to[0] - c[0]) / len * gap, to[1] - (to[1] - c[1]) / len * gap];
    }
    n.append("path").attr("class", "hand-pointer").attr("d", `M${s[0]},${s[1]} Q${c[0]},${c[1]} ${to[0]},${to[1]}`);
    const a = Math.atan2(to[1] - c[1], to[0] - c[0]);
    const head = (da) => [to[0] - 7 * Math.cos(a + da), to[1] - 7 * Math.sin(a + da)];
    const [h1, h2] = [head(0.45), head(-0.45)];
    n.append("path").attr("class", "hand-arrowhead").attr("d", `M${h1[0]},${h1[1]} L${to[0]},${to[1]} L${h2[0]},${h2[1]}`);
  }

  function legend(root, items, opts = {}) {
    const el = document.createElement("div");
    el.className = "chart-legend" + (opts.vertical ? " is-vertical" : "");
    for (const it of items) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chart-legend-item";
      const mark = it.fill
        ? `<span class="legend-key" style="background:${it.color}33;border:1.5px solid ${it.color}"></span>`
        : `<span class="legend-line" style="border-color:${it.color};border-top-style:${it.dash ? "dashed" : "solid"}"></span>`;
      b.innerHTML = `${mark}<span>${esc(it.label)}</span>`;
      if (opts.onHover) {
        b.addEventListener("mouseenter", () => opts.onHover(it.key));
        b.addEventListener("mouseleave", () => opts.onHover(null));
      }
      if (opts.onToggle) {
        b.title = "click to show/hide";
        b.addEventListener("click", () => b.classList.toggle("is-off", opts.onToggle(it.key)));
      } else b.style.cursor = "default";
      el.appendChild(b);
    }
    root.appendChild(el);
    return el;
  }

  // Chart area with a vertical legend on its right; returns the element to draw into and its width.
  function withLegendRight(el, maxWidth, items, opts = {}) {
    const wrap = document.createElement("div");
    wrap.className = "has-legend-right is-capped";
    const main = document.createElement("div");
    main.className = "chart-main";
    wrap.appendChild(main);
    el.appendChild(wrap);
    const lg = legend(wrap, items, { ...opts, vertical: true });
    const total = Math.min(maxWidth, el.clientWidth || maxWidth);
    const narrow = innerWidth < 700; // the CSS moves the legend above the chart below 700px
    const width = narrow ? total : total - lg.getBoundingClientRect().width - 24;
    return { main, width, legendEl: lg };
  }

  const widthOf = (el, max) => Math.min(max, el.clientWidth || max);
  const roundTicks = (n, narrow) => d3.range(0, n + 1, n > 6000 ? (narrow ? 5000 : 2000) : n > 3000 ? (narrow ? 2500 : 1000) : n > 1200 ? (narrow ? 1000 : 500) : n > 400 ? (narrow ? 500 : 200) : narrow ? 100 : 50);
  // dashed reference line for human-written text, labeled at its left end (where the curves are still high)
  function humanRule(g, iw, y, v, label = "human text", color = "#686862", labelY = null) {
    g.append("line").attr("x1", 0).attr("x2", iw).attr("y1", y(v)).attr("y2", y(v))
      .attr("stroke", color).attr("stroke-width", 1.2).attr("stroke-dasharray", "5 4");
    g.append("text").attr("x", 6).attr("y", labelY ?? y(v) - 5).attr("text-anchor", "start")
      .attr("fill", color).style("font", "11.5px var(--font-sans)").text(label);
  }

  function hover(g, iw, ih, x, values, y, html, [lo, hi], onMove, onLeave) {
    const rule = g.append("line").attr("class", "chart-rule").attr("y1", 0).attr("y2", ih).style("display", "none");
    const dots = g.append("g").attr("class", "chart-focus");
    g.append("rect").attr("class", "chart-hit").attr("width", iw).attr("height", ih)
      .on("mousemove", (event) => {
        const i = Math.max(lo, Math.min(hi, Math.round(x.invert(d3.pointer(event)[0]))));
        rule.style("display", null).attr("x1", x(i)).attr("x2", x(i));
        dots.selectAll("circle").data(values(i).filter((d) => d.v != null)).join("circle")
          .attr("r", 3.2).attr("cx", x(i)).attr("cy", (d) => y(d.v)).attr("fill", (d) => d.c).attr("stroke", "#fff");
        showTip(html(i), event);
        if (onMove) onMove(i);
      })
      .on("mouseleave", () => { rule.style("display", "none"); dots.selectAll("*").remove(); hideTip(); if (onLeave) onLeave(); });
  }

  /* ---------- Figure 1 (right): replay of one prompt's rewrites ---------- */
  // Shared between the two halves of Figure 1.
  const lead = { replay: null, marker: null };

  function figReplay(el) {
    const state = el.__state || (el.__state = { idx: 0 });
    let visible = true, scrubbing = false, round = 0;

    const head = document.createElement("div");
    head.className = "replay-head";
    const prompt = document.createElement("span");
    prompt.className = "replay-prompt";
    const seg = document.createElement("div");
    seg.className = "seg-pill";
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", "Example prompt");
    RP.forEach((p, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = `ex ${i + 1}`;
      b.title = p.q;
      b.setAttribute("aria-pressed", i === state.idx);
      b.addEventListener("click", () => {
        seg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
        state.idx = i;
        setup();
        start(1);
      });
      seg.appendChild(b);
    });
    head.append(prompt, seg);
    el.appendChild(head);
    const svgHolder = document.createElement("div");
    el.appendChild(svgHolder);
    const textEl = document.createElement("div");
    textEl.className = "replay-text";
    el.appendChild(textEl);
    const status = document.createElement("div");
    status.className = "replay-status";
    el.appendChild(status);

    let P, x, bar, cutG;
    function setup() {
      P = RP[state.idx];
      P.words = [], P.bestBefore = [], P.bestScore = [];
      let b = null, bs = Infinity;
      P.steps.forEach((s) => {
        P.words.push((b ? b.slice(0, s.p) : []).concat(s.t ? s.t.split(" ") : []));
        P.bestBefore.push(b);
        if (s.a) { b = P.words.at(-1); bs = s.s; }
        P.bestScore.push(bs);
      });
      prompt.textContent = P.q;
      // past the replayed rounds: the best answer so far, rebuilt from the accepted rewrites in examples.js
      const ex = EX.find((e) => e.row === P.row);
      let words = [];
      P.bestAt = ex.steps.map((s) => { words = words.slice(0, s.p).concat(s.t ? s.t.split(" ") : []); return { r: s.r, s: s.s, words }; });
      P.tokPerWord = d3.mean(P.steps, (s, i) => s.k[2] / P.words[i].length);
      const axisMax = Math.ceil(d3.max(P.steps, (s) => s.k[2]) / 50) * 50;

      svgHolder.innerHTML = "";
      const W = widthOf(el, 560);
      const m = { top: 16, right: 12, bottom: 38, left: 4 };
      const f = frame(svgHolder, W, 82, m);
      x = d3.scaleLinear().domain([0, axisMax]).range([0, f.iw]);
      f.g.append("g").attr("class", "chart-axis").attr("transform", "translate(0,22)")
        .call(d3.axisBottom(x).ticks(5).tickSizeOuter(0));
      f.g.append("text").attr("class", "chart-axis-label").attr("x", f.iw / 2).attr("y", 54).attr("text-anchor", "middle").style("font-size", "11.5px").text("OpenPangram token position");
      bar = { kept: f.g.append("rect").attr("y", 4).attr("height", 12).attr("fill", VERDICT.bar),
              added: f.g.append("rect").attr("y", 4).attr("height", 12).attr("fill", VERDICT.bar) };
      cutG = f.g.append("g");
      cutG.append("line").attr("y1", -2).attr("y2", 20).attr("stroke", "#333").attr("stroke-dasharray", "3 2");
      cutG.append("text").attr("y", -5).attr("text-anchor", "middle").style("font-size", "11px").attr("fill", "#333");
    }

    // Fixed font size; if the answer runs past the box, cut it at a word and end with "…".
    // How many words fit is measured once per text, so streaming frames stay cheap.
    const fitCache = new WeakMap();
    const fits = () => textEl.scrollHeight <= textEl.clientHeight + 1;
    function fitCount(words) {
      if (fitCache.has(words)) return fitCache.get(words);
      textEl.textContent = words.join(" ");
      let n = words.length;
      if (!fits()) {
        let lo = 0, hi = words.length;
        while (lo < hi) {
          const mid = Math.ceil((lo + hi) / 2);
          textEl.textContent = words.slice(0, mid).join(" ") + "…";
          if (fits()) lo = mid; else hi = mid - 1;
        }
        n = lo;
      }
      fitCache.set(words, n);
      return n;
    }
    function setText(words, cut, shown, color) {
      const n = fitCount(words), end = Math.min(shown, n), c = Math.min(cut, end);
      const k = words.slice(0, c), a = words.slice(c, end);
      textEl.innerHTML = `<span>${esc(k.join(" "))}</span>${k.length && a.length ? " " : ""}<span style="${color ? `color:${color}` : ""}">${esc(a.join(" "))}</span>${shown > n ? "…" : ""}`;
    }

    // words: text to show; cut/shown in words; cutTok/shownTok in tokens for the bar
    function draw({ words, cut, shown, cutTok, shownTok, verdict, before, after, r, noCut }) {
      const color = verdict == null ? null : verdict ? VERDICT.keep : VERDICT.reject;
      setText(words, cut, shown, color);
      bar.kept.attr("x", 0).attr("width", x(cutTok));
      bar.added.attr("x", x(cutTok)).attr("width", Math.max(0, x(shownTok) - x(cutTok))).attr("fill", color || VERDICT.bar);
      cutG.style("display", r === 0 || noCut ? "none" : null).attr("transform", `translate(${x(cutTok)},0)`);
      cutG.select("text").text(cutTok);
      let s = `OpenPangram score (round ${r}): ${f2(before)}`;
      if (verdict != null) s += ` <span style="color:${color}">&rarr; ${f2(after)} (${verdict ? "accepted" : "rejected"})</span>`;
      status.innerHTML = s;
    }

    // One round: the kept prefix, then the continuation streamed word by word, then the score.
    const T_PREFIX = 70, T_STREAM = 250, T_SCORE = 280, T_ROUND = T_PREFIX + T_STREAM + T_SCORE, T_LOOP = 1800;
    // t: ms into round r (Infinity = scored)
    function frameAt(r, t) {
      if (r >= P.steps.length) {
        const b = P.bestAt.filter((q) => q.r <= r).at(-1);
        const tok = Math.min(x.domain()[1], Math.round(b.words.length * P.tokPerWord));
        return { words: b.words, cut: 0, shown: b.words.length, cutTok: 0, shownTok: tok, verdict: null, before: b.s, r, noCut: true };
      }
      const s = P.steps[r], w = P.words[r];
      if (r === 0) return { words: w, cut: 0, shown: w.length, cutTok: 0, shownTok: s.k[2], verdict: null, before: s.s, r };
      const base = { cut: s.p, cutTok: s.k[0], before: P.bestScore[r - 1], r };
      if (t < T_PREFIX) return { ...base, words: P.bestBefore[r], shown: s.p, shownTok: s.k[0], verdict: null };
      const u = (t - T_PREFIX) / T_STREAM;
      if (u < 1) {
        // tokens: piecewise linear through the cut, the middle word and the end (s.k)
        const tok = u < 0.5 ? s.k[0] + (s.k[1] - s.k[0]) * u * 2 : s.k[1] + (s.k[2] - s.k[1]) * (u - 0.5) * 2;
        return { ...base, words: w, shown: s.p + Math.round(u * (w.length - s.p)), shownTok: Math.round(tok), verdict: null };
      }
      return { ...base, words: w, shown: w.length, shownTok: s.k[2], verdict: !!s.a, after: s.s };
    }

    let raf = null, t0 = 0, from = 1, lastKey = "";
    function show(f) {
      const key = `${state.idx}:${f.r}:${f.shown}:${f.shownTok}:${f.verdict}`;
      if (key !== lastKey) { lastKey = key; draw(f); }
    }
    function setRound(r) { if (r !== round) { round = r; if (lead.marker) lead.marker(r); } }
    function tick(now) {
      raf = null;
      if (!visible || scrubbing) return;
      const n = P.steps.length - 1, dt = now - t0, k = Math.floor(dt / T_ROUND), r = from + k;
      if (r > n) {
        if (dt - (n - from + 1) * T_ROUND > T_LOOP) { from = 1; t0 = now; }
      } else {
        setRound(r);
        show(frameAt(r, dt - k * T_ROUND));
      }
      raf = requestAnimationFrame(tick);
    }
    function stop() { if (raf) cancelAnimationFrame(raf); raf = null; }
    function start(r) {
      stop();
      lastKey = "";
      if (reducedMotion) return draw(frameAt(P.steps.length - 1, Infinity));
      from = r; t0 = performance.now();
      raf = requestAnimationFrame(tick);
    }

    setup();
    // While hovering the left plot: the proposal at that round, scored and colored.
    lead.replay = {
      scrub(r) { scrubbing = true; stop(); lastKey = ""; round = r; draw(frameAt(r, Infinity)); },
      release(r) { scrubbing = false; start(Math.min(r + 1, P.steps.length - 1)); },
    };
    const io = new IntersectionObserver(([e]) => {
      const was = visible;
      visible = e.isIntersecting;
      if (visible && !was && !scrubbing) start(Math.max(1, round));
      if (!visible) stop();
    });
    io.observe(el);
    el.__cleanup = () => { stop(); io.disconnect(); };
    start(1);
  }

  /* ---------- Figure 1 (left): mean best score over 200 rounds ---------- */
  function figQuest(el) {
    const Q = D.quest;
    const n = Math.min(5000, Q.best.length - 1); // Figure 1 shows the first 5K rounds
    const W = widthOf(el, 560);
    const narrow = W < 420;
    const m = { top: 40, right: 22, bottom: 46, left: 48 };
    const { g, iw, ih } = frame(el, W, 420, m);
    let lastHover = 0;
    const x = d3.scaleLinear().domain([0, n]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
    axes(g, x, y, iw, ih, { yTicks: d3.range(0, 1.01, 0.2), yFormat: d3.format(".1f"), xTicks: roundTicks(n, narrow), xLabel: "rounds of rewrites", yLabel: "score", title: "OpenPangram score of Inkling 2 Mini generation", titleY: -16 });

    humanRule(g, iw, y, HU.openpangram.mean);
    g.append("path").attr("d", d3.line().x((_, i) => x(i)).y((v) => y(v))(Q.best.slice(0, n + 1))).attr("fill", "none").attr("stroke", COLOR.best).attr("stroke-width", 2.4);
    g.append("circle").attr("cx", x(100)).attr("cy", y(Q.best[100])).attr("r", 3.2).attr("fill", COLOR.best);
    handNote(g, `after 100 rewrites,\nOpenPangram scores ${f2(Q.best[100])}`,
      n > 300 ? [x(100) + 95, y(Q.best[100] + 0.2)] : [x(100), y(Q.best[100] + 0.2)], [x(100) + 2, y(Q.best[100]) - 7], "middle", n > 300 ? 0.2 : 0);

    // where the mean first drops below the human-text line
    const cross = Q.best.findIndex((v) => v < HU.openpangram.mean);
    if (cross > 0) {
      g.append("circle").attr("cx", x(cross)).attr("cy", y(Q.best[cross])).attr("r", 3.2).attr("fill", COLOR.best);
      handNote(g, `below human text after\n${comma(cross)} rewrites (${usd(Q.spend[cross] / Q.prompts)} per generation)`,
        [x(cross) - (narrow ? 40 : 30), y(0.36)], [x(cross), y(Q.best[cross]) - 7], "middle", -0.15);
    }

    // marker that follows the replay on the right
    const marker = g.append("line").attr("class", "chart-rule").attr("y1", 0).attr("y2", ih).style("stroke", "#c9c8c2");
    lead.marker = (r) => marker.attr("x1", x(r)).attr("x2", x(r));

    hover(g, iw, ih, x, (i) => [{ v: Q.best[i], c: COLOR.best }], y,
      (i) => `<div class="tip-head">Round ${i}</div>${row("score", f3(Q.best[i]), COLOR.best)}${row("spend", usd(Q.spend[i]))}`, [0, n],
      (i) => { lastHover = i; marker.style("display", "none"); if (lead.replay) lead.replay.scrub(Math.max(1, i)); },
      () => { marker.style("display", null); if (lead.replay) lead.replay.release(lastHover); });
  }

  /* ---------- Examples table (README examples) ---------- */
  const README_EXAMPLES = [
    { q: "What type of fruit would be a good addition to a fruit salad?", rows: [
      [1, 0.9932, "A banana or kiwi would be a good addition to a fruit salad. Bananas add a creamy texture and mild sweetness, while kiwis bring a tart, fresh tang that keeps the mix from feeling too one-note."],
      [200, 0.2162, "A banana or kiwi could be a nice addition to a fruit salad. They add creaminess and a bit of body to the mix. Bananas make the salad smoother and a little sweeter, while kiwi gives it a tangy, fresh note and color."]] },
    { q: "Describe a unique way to cook a steak.", rows: [
      [1, 0.9965, "One unique way to cook a steak is to sous-vide it slowly, then sear it in a screaming-hot pan with butter, garlic, and a touch of oil."],
      [200, 0.2062, "One unique way to cook a steak is to make a dry-rub crust, then sear it in a cast-iron skillet over very high heat, and finish it by “basting” it in its own drippings while the meat rests."]] },
    { q: "Describe the importance of renewable energy", rows: [
      [1, 0.9993, "Renewable energy matters because it reduces our dependence on finite fossil fuels and lowers the emissions that drive climate change."],
      [200, 0.9996, "Renewable energy matters because it offers a cleaner, more sustainable way to meet growing demand for power while reducing harm to the planet."]] },
  ];
  function tblExamples(el) {
    let h = `<table class="text-table"><thead><tr><th>Round</th><th>Score</th><th>Generation</th></tr></thead><tbody>`;
    // first two sentences of each answer; "more" expands both answers of that prompt
    const lead = (t) => { const m = t.match(/^(?:.+?[.!?]["”’)]?(?:\s+|$)){1,2}/); return m ? m[0].trim() : t; };
    (D.examples_table || README_EXAMPLES).forEach((ex, g) => {  // first answer and best after the full run (.plotting/update_examples.py)
      h += `<tr class="prompt-row"><td colspan="3">${esc(ex.q)}</td></tr>`;
      for (const [i, [r, s, t]] of ex.rows.entries()) {
        const short = lead(t), cut = short.length < t.length;
        const body = cut ? `<span class="ex-short">${esc(short)} <button type="button" class="ex-more" data-g="${g}">more</button></span><span class="ex-full">${esc(t)} <button type="button" class="ex-more" data-g="${g}">less</button></span>` : esc(t);
        h += `<tr class="ex-g${g}${i === 0 ? " no-rule" : ""}"><td class="num">${r}</td><td>${chip(s)}</td><td>${body}</td></tr>`;
      }
    });
    el.innerHTML = h + "</tbody></table>";
    el.querySelectorAll(".ex-more").forEach((b) => b.addEventListener("click", () =>
      el.querySelectorAll(`.ex-g${b.dataset.g}`).forEach((tr) => tr.classList.toggle("is-open"))));
  }

  /* ---------- Figure 2: any prompt's search (same layout as Figure 1) ---------- */
  function figViewer(el) {
    const byRow = new Map(EX.map((e) => [e.row, e]));
    const state = el.__state || (el.__state = { row: 242, pinned: null });

    const root = document.createElement("div");
    root.className = "viewer2";
    el.appendChild(root);
    const plotEl = document.createElement("div");
    const side = document.createElement("div");
    side.className = "viewer2-text";
    side.innerHTML = `<div class="replay-head"><span class="replay-prompt"></span></div><div class="replay-text"></div><div class="replay-status"></div>`;
    const [promptEl, textEl, statusEl] = side.children;
    const listWrap = document.createElement("div");
    listWrap.className = "viewer2-list";
    listWrap.innerHTML = `<div class="viewer2-list-head">Prompts <span class="sorts"><button type="button" data-k="first">first</button> → <button type="button" data-k="best">best</button> score</span></div>`;
    const list = document.createElement("div");
    list.className = "viewer2-items";
    list.setAttribute("role", "listbox");
    list.setAttribute("aria-label", "Prompt");
    listWrap.appendChild(list);
    root.append(plotEl, side, listWrap);

    const items = new Map();
    const first = (e) => e.scores[0], bestOf = (e) => Math.min(...e.scores);
    for (const e of EX) {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "option");
      b.title = e.q;
      b.innerHTML = `<span class="q">${esc(e.q)}</span><span class="sc">${f2(first(e))} → ${f2(bestOf(e))}</span>`;
      b.addEventListener("click", () => { state.row = e.row; state.pinned = null; select(); });
      items.set(e.row, b);
    }
    // click "first" or "best" to sort by that score; click again to flip the order
    state.sort = state.sort || { k: "best", dir: 1 };
    const sortBtns = listWrap.querySelectorAll(".sorts button");
    function sortList() {
      const f = state.sort.k === "first" ? first : bestOf;
      [...EX].sort((a, b) => state.sort.dir * (f(a) - f(b)) || a.q.localeCompare(b.q)).forEach((e) => list.appendChild(items.get(e.row)));
      sortBtns.forEach((b) => {
        const on = b.dataset.k === state.sort.k;
        b.classList.toggle("is-on", on);
              });
    }
    sortBtns.forEach((b) => b.addEventListener("click", () => {
      state.sort = b.dataset.k === state.sort.k ? { k: b.dataset.k, dir: -state.sort.dir } : { k: b.dataset.k, dir: 1 };
      sortList();
      list.scrollTop = 0;
    }));
    sortList();

    // Fixed font size; cut at a word with "…" if the answer runs past the box.
    const fits = () => textEl.scrollHeight <= textEl.clientHeight + 1;
    function setText(kept, added, color) {
      const html = (k, a, more) => `<span>${esc(k.join(" "))}</span>${k.length && a.length ? " " : ""}<span style="${color ? `color:${color}` : ""}">${esc(a.join(" "))}</span>${more ? "…" : ""}`;
      textEl.innerHTML = html(kept, added, false);
      if (fits()) return;
      const all = kept.concat(added);
      let lo = 0, hi = all.length;
      while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2);
        textEl.innerHTML = html(all.slice(0, Math.min(mid, kept.length)), all.slice(kept.length, Math.max(mid, kept.length)), true);
        if (fits()) lo = mid; else hi = mid - 1;
      }
      textEl.innerHTML = html(all.slice(0, Math.min(lo, kept.length)), all.slice(kept.length, Math.max(lo, kept.length)), true);
    }

    let C;
    function select() {
      const e = byRow.get(state.row);
      items.forEach((b, row) => b.setAttribute("aria-selected", row === state.row));
      const it = items.get(state.row);
      list.scrollTop = Math.max(0, it.offsetTop - list.offsetTop - list.clientHeight / 2 + it.offsetHeight / 2);
      promptEl.textContent = e.q;

      const n = e.scores.length - 1;
      let words = [];
      const steps = e.steps.map((s) => {
        const kept = words.slice(0, s.p), added = s.t ? s.t.split(" ") : [];
        words = kept.concat(added);
        return { ...s, kept, added };
      });
      const accepted = new Set(e.steps.map((s) => s.r));
      const best = [];
      e.scores.forEach((v, i) => best.push(i ? Math.min(best[i - 1], v) : v));

      plotEl.innerHTML = "";
      const W = widthOf(plotEl, 560);
      const m = { top: 40, right: 14, bottom: 46, left: 48 };
      const { g, iw, ih } = frame(plotEl, W, 380, m);
      const x = d3.scaleLinear().domain([0, n]).range([0, iw]);
      const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
      axes(g, x, y, iw, ih, { yTicks: d3.range(0, 1.01, 0.2), yFormat: d3.format(".1f"), xTicks: roundTicks(n, W < 420), xLabel: "rounds of rewrites", yLabel: "score", title: "OpenPangram score of one prompt", titleY: -16 });
      g.append("g").selectAll("circle").data(e.scores.map((v, i) => [i, v]).filter(([i]) => !accepted.has(i))).join("circle")
        .attr("cx", (d) => x(d[0])).attr("cy", (d) => y(d[1])).attr("r", 2).attr("fill", "none").attr("stroke", "#c9c8c2");
      g.append("path").attr("d", d3.line().curve(d3.curveStepAfter).x((_, i) => x(i)).y((v) => y(v))(best))
        .attr("fill", "none").attr("stroke", COLOR.best).attr("stroke-width", 2.4);
      const pinM = g.append("line").attr("class", "chart-rule").attr("y1", 0).attr("y2", ih).style("stroke", "#45453f").style("stroke-dasharray", null);
      const hovM = g.append("line").attr("class", "chart-rule").attr("y1", 0).attr("y2", ih).style("stroke", "#c9c8c2").style("display", "none");
      const dots = g.append("g").selectAll("circle").data(e.steps).join("circle")
        .attr("cx", (s) => x(s.r)).attr("cy", (s) => y(s.s)).attr("r", 3.6)
        .attr("fill", VERDICT.keep).attr("stroke", "#fff").attr("stroke-width", 1);
      const at = (event) => Math.max(0, Math.min(n, Math.round(x.invert(d3.pointer(event, g.node())[0]))));
      g.append("rect").attr("class", "chart-hit").attr("width", iw).attr("height", ih).style("cursor", "pointer")
        .on("mousemove", (event) => {
          const i = at(event);
          hovM.style("display", null).attr("x1", x(i)).attr("x2", x(i));
          showTip(`<div class="tip-head">Round ${i}</div>${row(accepted.has(i) ? "proposal (kept)" : "proposal", f3(e.scores[i]), accepted.has(i) ? VERDICT.keep : "#c9c8c2")}${row("best", f3(best[i]), COLOR.best)}`, event);
          show(i, true);
        })
        .on("mouseleave", () => { hovM.style("display", "none"); hideTip(); show(state.pinned); })
        .on("click", (event) => { state.pinned = at(event); show(state.pinned, true); });
      if (state.pinned == null) state.pinned = n;
      C = { n, steps, best, accepted, pinM, dots, x };
      show(state.pinned);
    }

    // the best answer as of round r: kept prefix in black, the text written at that rewrite in green
    // hovering: the kept prefix in black and that rewrite's new text in green; otherwise plain text
    function show(r, hovering = false) {
      const { steps, best, pinM, dots, x } = C;
      pinM.attr("x1", x(state.pinned)).attr("x2", x(state.pinned));
      let k = 0;
      while (k + 1 < steps.length && steps[k + 1].r <= r) k++;
      const s = steps[k];
      dots.attr("r", (d) => (d.r === s.r ? 5 : 3.6));
      setText(s.kept, s.added, hovering && s.r > 0 ? VERDICT.keep : null);
      statusEl.innerHTML = `OpenPangram score (round ${r}): ${f2(best[r])}`;
    }
    select();
  }

  /* ---------- Figure 3: extrapolation ---------- */
  // Power law (a straight line on log-log axes) through rounds `start`..`end`, anchored at round `end`.
  function powerFit(curve, end, start = 5) {
    const x0 = Math.log(end), y0 = Math.log(curve[end]);
    const xs = d3.range(start, end + 1);
    const slope = d3.sum(xs, (i) => (Math.log(i) - x0) * (Math.log(curve[i]) - y0)) / d3.sum(xs, (i) => (Math.log(i) - x0) ** 2);
    const at = (r) => curve[end] * Math.pow(r / end, slope);
    const reach = (v) => end * Math.pow(v / curve[end], 1 / slope); // rounds at which the fit reaches score v
    return { end, slope, at, reach };
  }
  const fitPath = (f, from, to) => d3.range(0, 61).map((k) => { const xv = from * Math.pow(to / from, k / 60); return [xv, f.at(xv)]; });
  // spend after r rounds: observed while r is in range, else extrapolated at the average cost per round
  const spendAt = (spend, r) => {
    const n = spend.length - 1;
    return r <= n ? spend[Math.round(r)] : spend[n] + (spend[n] - spend[5]) / (n - 5) * (r - n);
  };

  function figExtrap(el) {
    const Q = D.quest;
    const n = Q.best.length - 1;
    const H = HU.openpangram.mean;
    const F = powerFit(Q.best, 100, 10);
    const predCross = F.reach(H);
    const obsCross = Q.best.findIndex((v) => v < H);
    const logY = el.__logY ?? (el.__logY = false);
    const { main, width, legendEl } = withLegendRight(el, 880, [
      { key: "obs", label: "observed", color: COLOR.best },
      { key: "f100", label: "extrapolation\n(first 100 rewrites)", color: COLOR.fit100, dash: true },
      { key: "human", label: "human text", color: "#8a8a83", dash: true },
    ]);
    // y-axis scale toggle: redraws the figure
    const tog = document.createElement("label");
    tog.className = "chart-toggle";
    tog.innerHTML = `<input type="checkbox"${logY ? " checked" : ""}> log scale`;
    tog.querySelector("input").addEventListener("change", (ev) => { el.__logY = ev.target.checked; el.innerHTML = ""; figExtrap(el); });
    legendEl.appendChild(tog);
    const m = { top: 56, right: 16, bottom: 46, left: 50 };
    const { g, iw, ih } = frame(main, width, 340, m);
    const horizon = Math.min(10000, Math.max(predCross, n) * 1.25);
    const x = d3.scaleLog().domain([10, horizon]).range([0, iw]);
    const yTop = Math.ceil(Q.best[10] * 10) / 10;
    const y = logY ? d3.scaleLog().domain([Math.min(0.07, d3.min(Q.best) * 0.9), 1]).range([ih, 0])
      : d3.scaleLinear().domain([0, yTop]).range([ih, 0]);
    const yTicks = logY ? [0.05, 0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1].filter((v) => v >= y.domain()[0]) : d3.range(0, yTop + 1e-9, 0.1);
    const ticks = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000].filter((v) => v <= horizon);
    axes(g, x, y, iw, ih, { xTicks: ticks, xFormat: logTick, yTicks, yFormat: d3.format("~g"), xLabel: "rounds of rewrites (log scale)", yLabel: logY ? "OpenPangram score (log scale)" : "OpenPangram score" });
    // a spend label above every round tick; shorter labels when the chart is narrow
    const spendLabel = (v) => { const sp = v <= n ? Q.spend[v] : spendAt(Q.spend, v); return iw < 420 ? `$${sp < 10 ? sp.toFixed(1) : Math.round(sp)}` : usd(sp); };
    topAxis(g, x, ticks, ticks.map(spendLabel), iw, "Tinker spend");

    humanRule(g, iw, y, H, "", "#8a8a83");
    const ln = d3.line().x((d) => x(d[0])).y((d) => y(d[1]));
    g.append("path").attr("d", ln(fitPath(F, 10, horizon))).attr("fill", "none").attr("stroke", COLOR.fit100).attr("stroke-width", 1.8).attr("stroke-dasharray", "2 3");
    g.append("path").attr("d", ln(d3.range(10, n + 1).map((i) => [i, Q.best[i]]))).attr("fill", "none").attr("stroke", COLOR.best).attr("stroke-width", 2.4);

    const narrow = iw < 420;
    // one note: the extrapolation's score at the round the observed curve crosses the human-text line
    // (or at the last round, if it never does)
    const at = obsCross > 0 ? obsCross : n;
    const obs = Q.best[at], pred = F.at(at);
    g.append("circle").attr("cx", x(at)).attr("cy", y(pred)).attr("r", 3.5).attr("fill", COLOR.fit100);
    const e = d3.format("+.1%")((pred - obs) / obs);
    handNote(g, `extrapolation predicted ${f3(pred)} score\nafter ${d3.format(".2~s")(at).replace("k", "K")} rewrites, ${f3(obs)} actual\n(${e} error)`,
      [narrow ? x(1000) : x(1100), y(logY ? 0.5 : 0.44)], [x(at), y(pred)], "middle", 0.12, 7);
    hover(g, iw, ih, x, (i) => [{ v: Q.best[i], c: COLOR.best }, { v: F.at(i), c: COLOR.fit100 }], y,
      (i) => `<div class="tip-head">Round ${i}</div>${row("observed", f3(Q.best[i]), COLOR.best)}${row("fit", f3(F.at(i)), COLOR.fit100)}${row("spend", usd(Q.spend[i]))}`, [10, n]);
  }

  /* ---------- Figure 6: rewrite methods (appendix) ---------- */
  function figMethods(el) {
    const H = HU.openpangram.mean;
    const M = D.methods.map((d) => {
      const fit = powerFit(d.best, 30);
      const cross = fit.reach(H);
      return { ...d, pfit: fit, cross, crossSpend: (cross * d.spend30) / 30 };
    });
    const hidden = el.__hidden || (el.__hidden = new Set());
    let g;
    const apply = () => g.selectAll("[data-name]").style("display", function () { return hidden.has(this.dataset.name) ? "none" : null; });
    const { main, width, legendEl } = withLegendRight(el, 900, [...M.map((d) => ({ key: d.key, label: d.name, color: METHOD_COLOR[d.key] })), { key: "human", label: "human text", color: "#8a8a83", dash: true }], {
      onHover: (k) => g.selectAll("[data-name]").classed("is-dim", function () { return k != null && k !== "human" && this.dataset.name !== k; }),
      onToggle: (k) => { if (k === "human") return false; hidden.has(k) ? hidden.delete(k) : hidden.add(k); apply(); return hidden.has(k); },
    });
    legendEl.querySelectorAll(".chart-legend-item").forEach((b, i) => b.classList.toggle("is-off", i < M.length && hidden.has(M[i].key)));
    const m = { top: 14, right: 52, bottom: 46, left: 50 };
    const f = frame(main, width, 360, m);
    g = f.g;
    const { iw, ih } = f;
    const horizon = d3.max(M, (d) => d.cross) * 1.15;
    const x = d3.scaleLog().domain([5, horizon]).range([0, iw]);
    const y = d3.scaleLog().domain([0.1, 1]).range([ih, 0]);
    axes(g, x, y, iw, ih, { xTicks: [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000].filter((v) => v < horizon), xFormat: logTick, yTicks: [0.1, 0.2, 0.3, 0.5, 0.7, 1], yFormat: d3.format("~g"), xLabel: "rounds of rewrites (log scale)", yLabel: "OpenPangram score (log scale)" });
    humanRule(g, iw, y, H, "", "#8a8a83");
    const ln = d3.line().x((d) => x(d[0])).y((d) => y(d[1]));

    for (const d of M) {
      const c = METHOD_COLOR[d.key];
      const s = g.append("g").attr("class", "chart-series").attr("data-name", d.key);
      s.append("path").attr("d", ln(fitPath(d.pfit, 30, d.cross))).attr("fill", "none").attr("stroke", c).attr("stroke-width", 1.2).attr("stroke-dasharray", "4 3");
      s.append("path").attr("d", ln(d3.range(5, 31).map((i) => [i, d.best[i]]))).attr("fill", "none").attr("stroke", c).attr("stroke-width", 1.3);
      s.append("circle").attr("cx", x(30)).attr("cy", y(d.best[30])).attr("r", 2.4).attr("fill", c);
      s.append("circle").attr("cx", x(d.cross)).attr("cy", y(H)).attr("r", 3.2).attr("fill", c);
    }
    // Spend labels: a staircase above the human line, each tied to its point by a thin leader.
    const LH = 15, placed = [];
    for (const d of [...M].sort((a, b) => b.cross - a.cross)) {
      const c = METHOD_COLOR[d.key], px = x(d.cross);
      const s = g.select(`[data-name="${d.key}"]`);
      const t = s.append("text").attr("class", "end-label").attr("fill", c).attr("x", px + 4).text(`~${usd(d.crossSpend)}`);
      const w = t.node().getComputedTextLength();
      let lv = 0;
      const x0 = px + 4, x1 = px + 4 + w;
      while (placed.some((q) => (q.lv === lv && x0 < q.x1 + 6 && x1 > q.x0 - 6) ||
                                (q.lv < lv && px >= q.x0 - 2 && px <= q.x1 + 2) ||
                                (q.lv >= lv && q.px >= x0 - 2 && q.px <= x1 + 2))) lv++;
      placed.push({ lv, px, x0, x1 });
      const ty = y(H) - 16 - LH * lv;
      t.attr("y", ty);
      s.append("line").attr("x1", px).attr("x2", px).attr("y1", y(H) - 4).attr("y2", ty - 9)
        .attr("stroke", c).attr("stroke-width", 0.8);
    }
    apply();
    hover(g, iw, ih, x, (i) => M.filter((d) => !hidden.has(d.key)).map((d) => ({ v: d.best[i], c: METHOD_COLOR[d.key] })), y,
      (i) => `<div class="tip-head">Round ${i}</div>` + [...M].filter((d) => !hidden.has(d.key)).sort((a, b) => a.best[i] - b.best[i])
        .map((d) => row(d.name, f3(d.best[i]), METHOD_COLOR[d.key])).join(""), [5, 30]);
  }

  /* ---------- Figure 4: DPO ---------- */
  const DPO_COLORS = ["#E9A23B", "#3295B2", "#C94F60", "#64A68A", "#9873B9"];
  function figDpo(el) {
    // hero run, plus any extra Figure 4 runs (D.dpo.more: [{label, ...curves}])
    const more = (D.dpo.more || []).map((r, i) => ({ label: r.label, color: DPO_COLORS[(i + 1) % DPO_COLORS.length], data: r }));
    dpoPanels(el, [{ label: D.dpo.hero.label || "Inkling 2 Mini", color: COLOR.best, data: D.dpo.hero }, ...more]);
  }
  /* ---------- Appendix B: word cut (spacing bug) vs token cut ---------- */
  function figFix(el) {
    const W0 = D.quest_wordcut, Q = D.quest;
    if (!W0) return;
    const H = HU.openpangram.mean;
    const series = [
      { key: "word", label: "word cut (spacing bug)", color: "#8a8a83", v: W0.best },
      { key: "token", label: "token cut (fixed)", color: COLOR.best, v: Q.best },
    ];
    const n = d3.max(series, (s) => s.v.length - 1);
    const { main, width } = withLegendRight(el, 840, [...series, { key: "human", label: "human text", color: "#8a8a83", dash: true }]);
    const m = { top: 14, right: 16, bottom: 46, left: 50 };
    const { g, iw, ih } = frame(main, width, 280, m);
    const x = d3.scaleLog().domain([10, n]).range([0, iw]);
    const y = d3.scaleLog().domain([0.07, 1]).range([ih, 0]);
    const xTicks = (iw < 420 ? [10, 100, 1000] : [10, 20, 50, 100, 200, 500, 1000, 2000]).filter((v) => v <= n);
    axes(g, x, y, iw, ih, { xTicks, xFormat: logTick, yTicks: [0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1], yFormat: d3.format("~g"), xLabel: "rounds of rewrites (log scale)", yLabel: "OpenPangram score (log scale)" });
    humanRule(g, iw, y, H, "", "#8a8a83");
    for (const s of series) {
      g.append("path").attr("d", d3.line().x((_, i) => x(i + 10)).y((v) => y(v))(s.v.slice(10))).attr("fill", "none")
        .attr("stroke", s.color).attr("stroke-width", 2.4);
    }
    // the word-cut run's best answers at its last round, rescored with the spaces before punctuation removed
    const wn = W0.best.length - 1;
    g.append("circle").attr("cx", x(wn)).attr("cy", y(W0.respaced_2000)).attr("r", 3.5).attr("fill", "#45453f");
    handNote(g, `word cut at ${comma(wn)} rewrites, rescored\nwithout the stray spaces: ${f3(W0.respaced_2000)}`,
      iw < 420 ? [x(200), y(0.5)] : [x(300), y(0.5)], [x(wn) - 5, y(W0.respaced_2000) - 8], "middle", -0.15);
    const at = (s, i) => i < s.v.length;
    hover(g, iw, ih, x, (i) => series.filter((s) => at(s, i)).map((s) => ({ v: s.v[i], c: s.color })), y,
      (i) => `<div class="tip-head">Round ${i}</div>${series.filter((s) => at(s, i)).map((s) => row(s.label, f3(s.v[i]), s.color)).join("")}`, [10, n]);
  }

  function figDpoRuns(el) {
    if (!D.dpo_runs) return;
    dpoPanels(el, Object.values(D.dpo_runs).map((r, i) => ({ label: r.label, color: DPO_COLORS[i % DPO_COLORS.length], data: r })));
  }
  function dpoPanels(el, runs) {
    const run = runs[0];
    const { main, width } = withLegendRight(el, 1060, [...runs, { label: "human text", color: "#8a8a83", dash: true }]);
    const grid = document.createElement("div");
    grid.className = "panel-row";
    main.appendChild(grid);
    grid.style.width = `${width}px`;
    const xmax = d3.max(runs, (q) => d3.max(q.data.loss, (d) => d[0]));
    const panels = [
      { key: "loss", title: "DPO train loss", ylab: "loss", width: 1.0 },
      { key: "val", title: "OpenPangram score on held-out prompts", ylab: "score", width: 2.0 },
    ];
    const cellW = width < 640 ? width : (width - 28) / 2;
    for (const p of panels) {
      const cell = document.createElement("div");
      grid.appendChild(cell);
      const m = { top: 28, right: 14, bottom: 46, left: 46 };
      const { g, iw, ih } = frame(cell, cellW, 270, m);
      const arr = run.data[p.key];
      const x = d3.scaleLinear().domain([0, xmax]).range([0, iw]);
      const ext = d3.extent(runs.flatMap((q) => q.data[p.key]), (d) => d[1]);
      if (p.key === "val") ext[0] = Math.min(ext[0], HU.openpangram.mean);
      const y = d3.scaleLinear().domain(ext).nice().range([ih, 0]);
      axes(g, x, y, iw, ih, { xTicks: d3.range(0, xmax + 1, xmax > 2.5e6 ? 1000000 : 500000), xFormat: tokens, yFormat: d3.format(".1f"), yCount: 5, xLabel: "train tokens", yLabel: p.ylab, title: p.title });
      if (p.key === "val") humanRule(g, iw, y, HU.openpangram.mean, "", "#8a8a83");
      for (const q of runs) {
        g.append("path").attr("d", d3.line().x((d) => x(d[0])).y((d) => y(d[1]))(q.data[p.key])).attr("fill", "none").attr("stroke", q.color).attr("stroke-width", p.width);
      }
      const rule = g.append("line").attr("class", "chart-rule").attr("y1", 0).attr("y2", ih).style("display", "none");
      const dots = g.append("g").attr("class", "chart-focus");
      g.append("rect").attr("class", "chart-hit").attr("width", iw).attr("height", ih)
        .on("mousemove", (event) => {
          const t = x.invert(d3.pointer(event)[0]);
          const near = runs.map((q) => { const a = q.data[p.key]; return { q, d: a[d3.minIndex(a, (v) => Math.abs(v[0] - t))] }; })
            .filter(({ d }) => Math.abs(d[0] - t) < xmax * 0.03);
          rule.style("display", null).attr("x1", x(t)).attr("x2", x(t));
          dots.selectAll("circle").data(near).join("circle").attr("r", 3.2).attr("cx", ({ d }) => x(d[0])).attr("cy", ({ d }) => y(d[1]))
            .attr("fill", ({ q }) => q.color).attr("stroke", "#fff");
          showTip(`<div class="tip-head">${p.title}, ${d3.format(".3s")(t)} tokens</div>` + near.map(({ q, d }) => row(q.label, f3(d[1]), q.color)).join(""), event);
        })
        .on("mouseleave", () => { rule.style("display", "none"); dots.selectAll("*").remove(); hideTip(); });
    }
  }

  /* ---------- DPO samples (README examples) ---------- */
  const DPO_SAMPLES = [
    { q: "What type of fruit would be a good addition to a fruit salad?", s: 0.0467, paras: [
      [true, "The user asks: What type of fruit would be a good addition to a fruit salad? Need answer one standalone English paragraph, 170 words aim 145-190 inclusive. Need think about content and constraints. Persona: talk like human. Need final only paragraph, no title/markup. Need ensure word count 145–190. Need answer type of fruit would be a good addition. We can provide a broad paragraph naming good additions: mango, berries, kiwi, pineapple, grapes, citrus, etc. But question singular \"What type of fruit\" maybe expects a type. Need answer in paragraph around 170 words. Need be careful: this could be a casual question, no safety issues. Need count roughly. Compose ~170 words."],
      [false, "Draft: \"A good addition depends on taste, but a tropical one works especially well: mango. It brings sweetness with a little tartness, stays juicy after a day in the fridge, and softens into the other fruits without turning the whole bowl soupy. You can add ripe mango cut into cubes, or little strips if you want more bite. It pairs nicely with bananas,"],
    ] },
    { q: "Describe a unique way to cook a steak.", s: 0.9193, paras: [
      [false, "A unique way to cook a steak is to treat it as a small, slow roast rather than a quick sear. Start with a thick cut, rub it with salt, cracked pepper, and a touch of smoked paprika, then let it rest at room temperature for half an hour. Heat a wide, heavy pan until it is almost smoking, add oil, and sear the meat on both sides for only about a minute. While it is hot, transfer it to a low oven, around 275°F, and cook slowly, checking often, until the center reaches just under your preferred doneness. Then finish the outside in the same pan for a few seconds to rebuild a crisp crust. The result is a tender interior with a delicate, edged exterior that still feels caramelized. Slicing against the grain and resting the steak for ten minutes helps the juices settle. To make it more distinctive, finish the slices with a sauce made from butter, garlic, lemon, and finely chopped herbs. That mix of slow roasting, quick searing, and a sharp finish gives the steak a depth that a single method cannot"],
    ] },
    { q: "Describe the importance of renewable energy", s: 0.0555, paras: [
      [false, "Renewable energy matters because it reduces our dependence on finite fuels, lowers emissions, and improves public health, since burning coal, oil and gas releases soot, nitrogen oxides and other pollutants that harm lungs and contribute to disease. Solar, wind, water and geothermal resources are widely available and can be replenished, so they offer a more stable long-term energy supply than depleting reserves. Using them helps stabilize prices and reduces the economic and political risks tied to concentrated fossil fuel imports. Renewables also create jobs in manufacturing, installation, maintenance and research, supporting rural and urban economies alike. They are especially important as climate change intensifies: cutting greenhouse gas emissions is a central way to slow warming, protect ecosystems, and reduce pressure on water, forests and coastal regions. Grids can be made more resilient with distributed generation, storage and smart controls, but the transition requires up-front investment, planning and social support. In short, renewable energy is not simply an alternative to fossil fuels; it is a practical and urgent way to secure energy for people and the planet. ", "Need ~145-190 words; must answer one standalone paragraph, no title."],
    ] },
  ];
  function dpoSamples(el, key = "dpo_samples") {
    // samples from the current Figure 4 model (data), else the README's original examples
    if (key !== "dpo_samples" && !D[key]) return;
    const samples = D[key] ? D[key].map((d) => ({ q: d.q, s: d.s, paras: [[false, d.text]] })) : DPO_SAMPLES;
    el.innerHTML = samples.map((d) => {
      const body = d.paras.map((p) => {
        if (typeof p[2] === "string") return `<p>${esc(p[1])}<mark>${esc(p[2])}</mark></p>`;
        return p[0] ? `<p><mark>${esc(p[1])}</mark></p>` : `<p>${esc(p[1])}</p>`;
      }).join("");
      return `<div class="sample"><div class="sample-head"><span>${esc(d.q)}</span>${chip(d.s)}</div>${body}</div>`;
    }).join("");
  }

  /* ---------- Figure 5: Anagram ---------- */
  function figAnagram(el) {
    const A = D.anagram, Q = D.quest, I = D.idealens;
    const series = [
      { label: "OpenPangram", color: COLOR.best, v: Q.best.slice(0, 2001), spend: Q.spend.slice(0, 2001), human: HU.openpangram.mean },
      { label: "Anagram", color: COLOR.anagram, v: A.best, spend: A.spend, human: HU.anagram.mean },
      { label: "IdeaLens 2", color: COLOR.idealens, v: I.best, spend: I.spend, human: HU.idealens.mean },
    ];
    const n = d3.max(series, (s) => s.v.length - 1);
    const { main, width } = withLegendRight(el, 840, [...series, { label: "human text", color: "#8a8a83", dash: true }]);
    const m = { top: 14, right: 16, bottom: 46, left: 50 };
    const { g, iw, ih } = frame(main, width, 270, m);
    const x = d3.scaleLog().domain([10, n]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
    const xTicks = (iw < 420 ? [10, 100, 1000] : [10, 20, 50, 100, 200, 500, 1000, 2000]).filter((v) => v <= n);
    axes(g, x, y, iw, ih, { yFormat: d3.format(".1f"), yCount: 6, xTicks, xFormat: logTick, xLabel: "rounds of rewrites (log scale)", yLabel: "detector score" });
    // each detector's mean on human-written text, in its color (labeled in the legend)
    for (const s of series) humanRule(g, iw, y, s.human, "", s.color);
    for (const s of series) {
      g.append("path").attr("d", d3.line().x((_, i) => x(i + 10)).y((v) => y(v))(s.v.slice(10))).attr("fill", "none").attr("stroke", s.color).attr("stroke-width", 2.4);
    }
    const at = (s, i) => (i < s.v.length ? s : null);
    hover(g, iw, ih, x, (i) => series.filter((s) => at(s, i)).map((s) => ({ v: s.v[i], c: s.color })), y,
      (i) => `<div class="tip-head">Round ${i}</div>${series.filter((s) => at(s, i)).map((s) => row(s.label, f3(s.v[i]), s.color)).join("")}` +
        series.filter((s) => at(s, i)).map((s) => row(`spend, ${s.label}${s === series[2] ? " (generation)" : ""}`, usd(s.spend[i]))).join(""), [10, n]);
  }

  /* ---------- mount ---------- */
  const FIGS = {
    "fig-replay": figReplay, "fig-quest": figQuest, "tbl-examples": tblExamples, "fig-viewer": figViewer,
    "fig-extrap": figExtrap, "fig-dpo": figDpo, "dpo-samples": dpoSamples, "fig-anagram": figAnagram,
    "fig-methods": figMethods, "fig-dpo-runs": figDpoRuns, "fig-fix": figFix, "dpo-samples-new": (el) => dpoSamples(el, "dpo_samples_new"),
  };
  const STATIC = new Set(["tbl-examples", "dpo-samples", "dpo-samples-new"]);
  function renderAll(onlyResponsive) {
    for (const [id, fn] of Object.entries(FIGS)) {
      const el = document.getElementById(id);
      if (!el || (onlyResponsive && STATIC.has(id))) continue;
      if (el.__cleanup) el.__cleanup();
      el.innerHTML = "";
      fn(el);
    }
  }
  try {
    renderAll(false);
  } finally {
    // reveal the page (hidden by the inline script in the head) once the fonts are in
    const reveal = () => requestAnimationFrame(() => document.documentElement.classList.remove("is-loading"));
    // text boxes are fit by measuring, so measure again once the web fonts are in
    if (document.fonts && document.fonts.status !== "loaded") document.fonts.ready.then(() => { renderAll(true); reveal(); }, reveal);
    else reveal();
  }
  let lastW = innerWidth;
  let t;
  addEventListener("resize", () => {
    clearTimeout(t);
    t = setTimeout(() => { if (Math.abs(innerWidth - lastW) > 30) { lastW = innerWidth; hideTip(); renderAll(true); } }, 150);
  });
})();
