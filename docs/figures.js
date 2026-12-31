/* Interactive figures for adversarial-pangram. Data: data/site-data.js and data/examples.js (built by .plotting/build_site.py). */
(() => {
  const D = window.SITE_DATA;
  const EX = window.EXAMPLES;

  const COLOR = { best: "#E9A23B", proposal: "#9c9b95", fit100: "#686862", fit200: "#3295B2", anagram: "#9873B9" };
  const METHOD_COLOR = {
    quest: "#E9A23B", restart: "#3295B2", sentence: "#64A68A",
    branch: "#C94F60", early: "#9873B9", "branch-restart": "#8C6D4F",
  };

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

  // An svg with margins inside `el`; returns the plot group and inner size.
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
      .call(d3.axisLeft(y).tickValues(o.yTicks || y.ticks()).tickSize(-iw).tickFormat(""));
    const xAx = d3.axisBottom(x).tickSizeOuter(0);
    if (o.xTicks) xAx.tickValues(o.xTicks);
    if (o.xFormat) xAx.tickFormat(o.xFormat);
    g.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${ih})`).call(xAx);
    g.append("g").attr("class", "chart-axis").call(yAx);
    if (o.xLabel) g.append("text").attr("class", "chart-axis-label").attr("x", iw / 2).attr("y", ih + 36).attr("text-anchor", "middle").text(o.xLabel);
    if (o.yLabel) g.append("text").attr("class", "chart-axis-label").attr("transform", "rotate(-90)").attr("x", -ih / 2).attr("y", -38).attr("text-anchor", "middle").text(o.yLabel);
    if (o.title) g.append("text").attr("class", "chart-title").attr("x", iw / 2).attr("y", o.titleY ?? -12).attr("text-anchor", "middle").text(o.title);
  }

  // Top axis that labels spend at given x positions.
  function topAxis(g, x, positions, labels, iw, label) {
    const ax = d3.axisTop(x).tickValues(positions).tickFormat((_, i) => labels[i]).tickSizeOuter(0);
    g.append("g").attr("class", "chart-axis").call(ax);
    g.append("text").attr("class", "chart-axis-label").attr("x", iw / 2).attr("y", -30).attr("text-anchor", "middle").text(label);
  }

  function handNote(g, text, at, to, anchor = "start") {
    const n = g.append("g").attr("class", "chart-focus");
    const lines = text.split("\n");
    const t = n.append("text").attr("class", "hand-note").attr("x", at[0]).attr("y", at[1]).attr("text-anchor", anchor);
    lines.forEach((l, i) => t.append("tspan").attr("x", at[0]).attr("dy", i ? "1.15em" : 0).text(l));
    const sx = at[0] + (anchor === "end" ? 4 : -4);
    const sy = at[1] - 4;
    const mx = (sx + to[0]) / 2;
    n.append("path").attr("class", "hand-pointer").attr("d", `M${sx},${sy} Q${mx},${sy} ${to[0]},${to[1] - 5}`);
    n.append("path").attr("class", "hand-arrowhead").attr("d", `M${to[0] - 4},${to[1] - 10} L${to[0]},${to[1] - 4} L${to[0] + 4},${to[1] - 10}`);
  }

  function legend(root, items, opts = {}) {
    const el = document.createElement("div");
    el.className = "chart-legend";
    for (const it of items) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chart-legend-item";
      b.innerHTML = `<span class="legend-line" style="border-color:${it.color};border-top-style:${it.dash ? "dashed" : "solid"}"></span><span>${esc(it.label)}</span>`;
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

  function pills(root, options, active, onChange, label) {
    const wrap = document.createElement("div");
    wrap.className = "chart-controls";
    if (label) {
      const s = document.createElement("span");
      s.style.cssText = "color:#6c6c66;margin-right:4px;align-self:center";
      s.textContent = label;
      wrap.appendChild(s);
    }
    const buttons = options.map((o) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chart-tab" + (o.value === active ? " is-active" : "");
      b.textContent = o.label;
      b.addEventListener("click", () => {
        buttons.forEach((x) => x.classList.toggle("is-active", x === b));
        onChange(o.value);
      });
      wrap.appendChild(b);
      return b;
    });
    root.appendChild(wrap);
    return { wrap, buttons };
  }

  const widthOf = (el, max) => Math.min(max, el.clientWidth || max);

  /* ---------- Figure 1: QUEST over 200 rounds ---------- */
  function figQuest(el) {
    const Q = D.quest;
    const n = Q.best.length - 1;
    const W = widthOf(el, 760);
    const narrow = W < 520;
    const m = { top: 56, right: 18, bottom: 46, left: 50 };
    const { g, iw, ih } = frame(el, W, narrow ? 300 : 350, m);
    const x = d3.scaleLinear().domain([0, n]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
    axes(g, x, y, iw, ih, { yTicks: d3.range(0, 1.01, 0.2), yFormat: d3.format(".1f"), xLabel: "rounds of rewrites", yLabel: "OpenPangram score" });

    const amounts = d3.range(0, Q.spend[n] + 1e-9, narrow ? 1 : 0.5);
    // round at which each spend amount was reached (spend is increasing)
    const positions = amounts.map((a) => {
      const i = Math.max(1, d3.bisectLeft(Q.spend, a));
      const s0 = Q.spend[i - 1], s1 = Q.spend[i];
      return i - 1 + (s1 > s0 ? (a - s0) / (s1 - s0) : 0);
    });
    const labels = amounts.map((a) => (a === 0 ? "$0" : usd(a)));
    if (x(n) - x(positions.at(-1)) < 44) { positions.pop(); labels.pop(); }
    positions.push(n); labels.push(usd(Q.spend[n]));
    topAxis(g, x, positions, labels, iw, "Tinker spend");

    const line = (key) => d3.line().x((_, i) => x(i)).y((v) => y(v))(Q[key]);
    g.append("path").attr("d", line("proposal")).attr("fill", "none").attr("stroke", COLOR.proposal).attr("stroke-width", 1.3).attr("stroke-dasharray", "4 3");
    g.append("path").attr("d", line("best")).attr("fill", "none").attr("stroke", COLOR.best).attr("stroke-width", 2.4);
    g.append("text").attr("class", "end-label").attr("x", x(n)).attr("y", y(Q.proposal[n]) - 9).attr("text-anchor", "end").attr("fill", "#6c6c66").text("each round's proposal");
    g.append("text").attr("class", "end-label").attr("x", x(n)).attr("y", y(Q.best[n]) - 10).attr("text-anchor", "end").attr("fill", "#b87412").text("best so far");

    g.append("circle").attr("cx", x(100)).attr("cy", y(Q.best[100])).attr("r", 3.2).attr("fill", COLOR.best);
    handNote(g, `${f2(Q.best[100])} after 100 rounds\n(${usd(Q.spend[100])} for 128 prompts)`,
      [x(narrow ? 70 : 118), y(narrow ? 0.12 : 0.1)], [x(100), y(Q.best[100]) + 12], "start");

    hover(g, iw, ih, x, (i) => [
      { v: Q.best[i], c: COLOR.best }, { v: Q.proposal[i], c: COLOR.proposal },
    ], y, (i) => `<div class="tip-head">Round ${i}</div>${row("Best so far", f3(Q.best[i]), COLOR.best)}${row("Proposal", f3(Q.proposal[i]), COLOR.proposal)}${row("Spend", usd(Q.spend[i]))}`, [0, n]);
  }

  // Shared crosshair hover over integer x positions.
  function hover(g, iw, ih, x, values, y, html, [lo, hi], invert) {
    const rule = g.append("line").attr("class", "chart-rule").attr("y1", 0).attr("y2", ih).style("display", "none");
    const dots = g.append("g").attr("class", "chart-focus");
    g.append("rect").attr("class", "chart-hit").attr("width", iw).attr("height", ih)
      .on("mousemove", (event) => {
        const [mx] = d3.pointer(event);
        const i = Math.max(lo, Math.min(hi, Math.round(invert ? invert(mx) : x.invert(mx))));
        rule.style("display", null).attr("x1", x(i)).attr("x2", x(i));
        dots.selectAll("circle").data(values(i).filter((d) => d.v != null)).join("circle")
          .attr("r", 3.2).attr("cx", x(i)).attr("cy", (d) => y(d.v)).attr("fill", (d) => d.c).attr("stroke", "#fff");
        showTip(html(i), event);
      })
      .on("mouseleave", () => { rule.style("display", "none"); dots.selectAll("*").remove(); hideTip(); });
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
    let h = `<table class="text-table"><thead><tr><th>Round</th><th>Score</th><th>Opening sentence</th></tr></thead><tbody>`;
    for (const ex of README_EXAMPLES) {
      h += `<tr class="prompt-row"><td colspan="3">${esc(ex.q)}</td></tr>`;
      for (const [r, s, t] of ex.rows) h += `<tr><td class="num">${r}</td><td>${chip(s)}</td><td>${esc(t)}</td></tr>`;
    }
    el.innerHTML = h + "</tbody></table>";
  }

  /* ---------- Figure 2: example viewer ---------- */
  function figViewer(el) {
    const byRow = new Map(EX.map((e) => [e.row, e]));
    const state = el.__state || (el.__state = { row: 242, round: 200, timer: null });
    const ex = () => byRow.get(state.row);

    // rebuild full texts for the accepted steps
    const texts = (e) => {
      let words = [];
      return e.steps.map((s) => {
        const kept = words.slice(0, s.p);
        const added = s.t ? s.t.split(" ") : [];
        words = kept.concat(added);
        return { ...s, kept: kept.join(" "), added: added.join(" "), n: added.length };
      });
    };

    const root = document.createElement("div");
    root.className = "viewer";
    el.appendChild(root);

    const controls = document.createElement("div");
    controls.className = "viewer-controls";
    const sel = document.createElement("select");
    sel.setAttribute("aria-label", "Prompt");
    for (const e of [...EX].sort((a, b) => a.q.localeCompare(b.q))) {
      const o = document.createElement("option");
      o.value = e.row;
      const final = Math.min(...e.scores);
      o.textContent = `${e.q.length > 80 ? e.q.slice(0, 78) + "…" : e.q}  (${e.scores[0].toFixed(2)} → ${final.toFixed(2)})`;
      sel.appendChild(o);
    }
    sel.value = state.row;
    sel.addEventListener("change", () => { state.row = +sel.value; draw(); });
    controls.appendChild(sel);
    for (const [row, label] of [[242, "fruit salad"], [228, "steak"], [345, "renewable energy"]]) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chart-tab";
      b.textContent = label;
      b.addEventListener("click", () => { state.row = row; sel.value = row; draw(); });
      controls.appendChild(b);
    }
    root.appendChild(controls);

    const chartEl = document.createElement("div");
    root.appendChild(chartEl);

    const slider = document.createElement("div");
    slider.className = "viewer-slider";
    slider.innerHTML = `<button type="button" aria-label="Play">▶</button><input type="range" min="0" max="200" step="1" aria-label="Round"><span class="round-label"></span>`;
    root.appendChild(slider);
    const [play, range, roundLabel] = [slider.querySelector("button"), slider.querySelector("input"), slider.querySelector(".round-label")];
    range.addEventListener("input", () => { state.round = +range.value; update(); });
    play.addEventListener("click", () => {
      if (state.timer) return stop();
      if (state.round >= ex().scores.length - 1) state.round = 0;
      play.textContent = "❚❚";
      state.timer = setInterval(() => {
        state.round += 1;
        if (state.round >= ex().scores.length - 1) stop();
        update();
      }, 70);
    });
    function stop() { clearInterval(state.timer); state.timer = null; play.textContent = "▶"; }

    const textEl = document.createElement("div");
    textEl.className = "viewer-text";
    root.appendChild(textEl);
    const meta = document.createElement("div");
    meta.className = "viewer-meta";
    root.appendChild(meta);

    let chart;
    function draw() {
      const e = ex();
      const n = e.scores.length - 1;
      range.max = n;
      state.round = Math.min(state.round, n);
      chartEl.innerHTML = "";
      const W = widthOf(chartEl, 640);
      const m = { top: 10, right: 12, bottom: 34, left: 44 };
      const { g, iw, ih } = frame(chartEl, W, 170, m);
      const x = d3.scaleLinear().domain([0, n]).range([0, iw]);
      const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
      axes(g, x, y, iw, ih, { yTicks: [0, 0.5, 1], yFormat: d3.format(".1f"), xLabel: "round" });
      const accepted = new Set(e.steps.map((s) => s.r));
      const best = d3.cumsum(e.scores, () => 0).map((_, i) => d3.min(e.scores.slice(0, i + 1)));
      g.append("path").attr("d", d3.line().curve(d3.curveStepAfter).x((_, i) => x(i)).y((v) => y(v))(best))
        .attr("fill", "none").attr("stroke", COLOR.best).attr("stroke-width", 1.8);
      g.append("g").selectAll("circle").data(e.scores).join("circle")
        .attr("cx", (_, i) => x(i)).attr("cy", (v) => y(v)).attr("r", (_, i) => (accepted.has(i) ? 3.2 : 2))
        .attr("fill", (_, i) => (accepted.has(i) ? COLOR.best : "none"))
        .attr("stroke", (_, i) => (accepted.has(i) ? "#fff" : "#b9b8b1")).attr("stroke-width", (_, i) => (accepted.has(i) ? 0.8 : 1));
      const marker = g.append("line").attr("class", "chart-rule").attr("y1", 0).attr("y2", ih).style("stroke", "#45453f").style("stroke-dasharray", null);
      g.append("rect").attr("class", "chart-hit").attr("width", iw).attr("height", ih).style("cursor", "pointer")
        .on("mousemove", (event) => {
          const i = Math.max(0, Math.min(n, Math.round(x.invert(d3.pointer(event)[0]))));
          showTip(`<div class="tip-head">Round ${i}</div>${row(accepted.has(i) ? "Proposal (kept)" : "Proposal", f3(e.scores[i]), accepted.has(i) ? COLOR.best : "#b9b8b1")}${row("Best so far", f3(best[i]), COLOR.best)}<div class="tip-sub">click to show this round</div>`, event);
        })
        .on("mouseleave", hideTip)
        .on("click", (event) => { stop(); state.round = Math.max(0, Math.min(n, Math.round(x.invert(d3.pointer(event)[0])))); update(); });
      chart = { x, marker, best, steps: texts(e), accepted };
      update();
    }

    function update() {
      const e = ex();
      const { x, marker, best, steps, accepted } = chart;
      const r = state.round;
      range.value = r;
      roundLabel.textContent = `round ${r} / ${e.scores.length - 1}`;
      marker.attr("x1", x(r)).attr("x2", x(r));
      let k = 0;
      while (k + 1 < steps.length && steps[k + 1].r <= r) k++;
      const s = steps[k];
      textEl.innerHTML = s.r === 0
        ? `<span>${esc(s.added)}</span>`
        : `<span class="kept">${esc(s.kept)}</span>${s.kept ? " " : ""}<span class="new">${esc(s.added)}</span>`;
      meta.innerHTML = `<span>Best so far: ${chip(best[r], 3)} from round <b>${s.r}</b></span>` +
        (s.r === 0 ? `<span>first answer</span>` : `<span><span class="legend-key" style="background:#fcebcf"></span>kept ${s.p} words, regenerated ${s.n}</span>`) +
        `<span>Proposal at round ${r}: <b>${f3(e.scores[r])}</b>${accepted.has(r) && r ? " (kept)" : ""}</span>` +
        `<span>${k} of ${e.scores.length - 1} rewrites kept so far</span>`;
    }
    draw();
  }

  /* ---------- Figure 3: per-prompt best score histogram ---------- */
  function figHist(el) {
    const state = el.__state || (el.__state = { round: 200 });
    const rounds = [0, 10, 30, 100, 200];
    pills(el, rounds.map((r) => ({ value: r, label: r === 0 ? "first answer" : `${r} rounds` })), state.round, (r) => { state.round = r; draw(); });
    const holder = document.createElement("div");
    el.appendChild(holder);
    const bestAt = (r) => EX.map((e) => d3.min(e.scores.slice(0, r + 1)));
    const bins = d3.bin().domain([0, 1]).thresholds(d3.range(0.05, 1, 0.05));
    const ymax = d3.max(rounds, (r) => d3.max(bins(bestAt(r)), (b) => b.length));
    function draw() {
      holder.innerHTML = "";
      const W = widthOf(holder, 620);
      const m = { top: 14, right: 12, bottom: 46, left: 46 };
      const { g, iw, ih } = frame(holder, W, 250, m);
      const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
      const y = d3.scaleLinear().domain([0, ymax]).nice().range([ih, 0]);
      axes(g, x, y, iw, ih, { xTicks: d3.range(0, 1.01, 0.1), xFormat: d3.format(".1f"), xLabel: "best OpenPangram score so far", yLabel: "prompts" });
      const vals = bestAt(state.round);
      const bs = bins(vals);
      g.append("g").selectAll("rect").data(bs).join("rect")
        .attr("x", (b) => x(b.x0) + 1).attr("width", (b) => Math.max(0, x(b.x1) - x(b.x0) - 2))
        .attr("y", (b) => y(b.length)).attr("height", (b) => ih - y(b.length)).attr("fill", COLOR.best).attr("rx", 1.5)
        .on("mousemove", (event, b) => showTip(`<div class="tip-head">${f2(b.x0)}–${f2(b.x1)}</div>${row("Prompts", b.length)}`, event))
        .on("mouseleave", hideTip);
      const med = d3.median(vals);
      g.append("line").attr("x1", x(med)).attr("x2", x(med)).attr("y1", 0).attr("y2", ih).attr("stroke", "#45453f").attr("stroke-dasharray", "3 3");
      g.append("text").attr("class", "end-label").attr("x", x(med) + (med > 0.8 ? -6 : 6)).attr("y", 10).attr("text-anchor", med > 0.8 ? "end" : "start").attr("fill", "#333")
        .text(`median ${f2(med)}`);
    }
    draw();
  }

  /* ---------- Figure 4: extrapolation ---------- */
  const fitLine = (f, x0) => {
    const stop = f.zero ?? 10000;
    return d3.range(0, 61).map((k) => {
      const xv = x0 * Math.pow(stop / x0, k / 60);
      return [xv, Math.max(0, f.y_end + f.slope * Math.log(xv / f.end))];
    });
  };
  function figExtrap(el) {
    const Q = D.quest;
    const n = Q.best.length - 1;
    const F100 = Q.fits["100"];
    const FN = Q.fits[String(n)];
    const W = widthOf(el, 680);
    const m = { top: 56, right: 22, bottom: 46, left: 50 };
    const { g, iw, ih } = frame(el, W, 340, m);
    const horizon = Math.max(F100.zero, FN.zero) * 1.12;
    const x = d3.scaleLog().domain([5, horizon]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 0.8]).range([ih, 0]);
    axes(g, x, y, iw, ih, { xTicks: [5, 10, 20, 50, 100, 200, 500, 1000].filter((v) => v < horizon), xFormat: logTick, yTicks: d3.range(0, 0.81, 0.1), yFormat: d3.format(".1f"), xLabel: "rounds of rewrites (log scale)", yLabel: "OpenPangram score" });
    const pos = [5, 20, 50, 100, n];
    topAxis(g, x, [...pos, FN.zero], [...pos.map((p) => usd(Q.spend[p])), `~${usd(FN.zero_spend)}`], iw, "Tinker spend");

    const ln = d3.line().x((d) => x(d[0])).y((d) => y(d[1]));
    const obs = d3.range(5, n + 1).map((i) => [i, Q.best[i]]);
    g.append("path").attr("d", ln(fitLine(F100, 100))).attr("fill", "none").attr("stroke", COLOR.fit100).attr("stroke-width", 1.8).attr("stroke-dasharray", "2 3");
    g.append("path").attr("d", ln(fitLine(FN, n))).attr("fill", "none").attr("stroke", COLOR.fit200).attr("stroke-width", 1.8).attr("stroke-dasharray", "6 4");
    g.append("path").attr("d", ln(obs)).attr("fill", "none").attr("stroke", COLOR.best).attr("stroke-width", 2.4);
    for (const [f, c, dy] of [[F100, COLOR.fit100, -8], [FN, COLOR.fit200, -24]]) {
      g.append("circle").attr("cx", x(f.zero)).attr("cy", y(0)).attr("r", 3.5).attr("fill", c);
      g.append("text").attr("class", "end-label").attr("x", x(f.zero) + 4).attr("y", y(0) + dy).attr("text-anchor", "end").attr("fill", c)
        .text(`~${usd(f.zero_spend)} at ${comma(Math.round(f.zero))} rounds`);
    }
    const lg = document.createElement("div");
    el.prepend(lg);
    legend(lg, [
      { key: "obs", label: `Observed (rounds 5–${n})`, color: COLOR.best },
      { key: "f100", label: "Fit to first 100", color: COLOR.fit100, dash: true },
      { key: "fN", label: `Fit to first ${n}`, color: COLOR.fit200, dash: true },
    ]);
    hover(g, iw, ih, x, (i) => [{ v: Q.best[i], c: COLOR.best }], y,
      (i) => `<div class="tip-head">Round ${i}</div>${row("Best so far", f3(Q.best[i]), COLOR.best)}${row("Spend", usd(Q.spend[i]))}`, [5, n]);
  }

  /* ---------- Figure 5 + table: rewrite methods ---------- */
  function figMethods(el) {
    const M = D.methods;
    const hidden = el.__hidden || (el.__hidden = new Set());
    const W = widthOf(el, 700);
    const lg = document.createElement("div");
    el.appendChild(lg);
    const m = { top: 14, right: 26, bottom: 46, left: 50 };
    const { g, iw, ih } = frame(el, W, 360, m);
    const horizon = d3.max(M, (d) => d.fit.zero) * 1.1;
    const x = d3.scaleLog().domain([5, horizon]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 0.8]).range([ih, 0]);
    axes(g, x, y, iw, ih, { xTicks: [5, 10, 20, 50, 100, 200, 500, 1000].filter((v) => v < horizon), xFormat: logTick, yTicks: d3.range(0, 0.81, 0.1), yFormat: d3.format(".1f"), xLabel: "rounds of rewrites (log scale)", yLabel: "OpenPangram score" });
    const ln = d3.line().x((d) => x(d[0])).y((d) => y(d[1]));

    // stagger the projected-spend labels so close crossings don't overlap
    const order = [...M].sort((a, b) => a.fit.zero - b.fit.zero);
    const level = new Map();
    order.forEach((d, i) => {
      let lv = 0;
      for (let j = 0; j < i; j++) if (Math.abs(x(order[j].fit.zero) - x(d.fit.zero)) < 50) lv = Math.max(lv, level.get(order[j].key) + 1);
      level.set(d.key, lv);
    });

    for (const d of M) {
      const c = METHOD_COLOR[d.key];
      const s = g.append("g").attr("class", "chart-series").attr("data-name", d.key);
      s.append("path").attr("d", ln(fitLine(d.fit, 30))).attr("fill", "none").attr("stroke", c).attr("stroke-width", 1.6).attr("stroke-dasharray", "5 4");
      s.append("path").attr("d", ln(d3.range(5, 31).map((i) => [i, d.best[i]]))).attr("fill", "none").attr("stroke", c).attr("stroke-width", 2.2);
      s.append("circle").attr("cx", x(30)).attr("cy", y(d.best[30])).attr("r", 3).attr("fill", c);
      s.append("circle").attr("cx", x(d.fit.zero)).attr("cy", y(0)).attr("r", 3.5).attr("fill", c);
      s.append("text").attr("class", "end-label").attr("x", x(d.fit.zero) + (x(d.fit.zero) > iw - 40 ? 5 : 0)).attr("y", y(0) - 10 - 14 * level.get(d.key)).attr("text-anchor", x(d.fit.zero) > iw - 40 ? "end" : "middle").attr("fill", c).text(`~${usd(d.zero_spend)}`);
    }
    const apply = () => g.selectAll("[data-name]").style("display", function () { return hidden.has(this.dataset.name) ? "none" : null; });
    apply();
    legend(lg, M.map((d) => ({ key: d.key, label: d.name, color: METHOD_COLOR[d.key] })), {
      onHover: (k) => g.selectAll("[data-name]").classed("is-dim", function () { return k != null && this.dataset.name !== k; }),
      onToggle: (k) => { hidden.has(k) ? hidden.delete(k) : hidden.add(k); apply(); return hidden.has(k); },
    });
    lg.querySelectorAll(".chart-legend-item").forEach((b, i) => b.classList.toggle("is-off", hidden.has(M[i].key)));
    hover(g, iw, ih, x, (i) => M.filter((d) => !hidden.has(d.key)).map((d) => ({ v: d.best[i], c: METHOD_COLOR[d.key] })), y,
      (i) => `<div class="tip-head">Round ${i}</div>` + [...M].filter((d) => !hidden.has(d.key)).sort((a, b) => a.best[i] - b.best[i])
        .map((d) => row(d.name, f3(d.best[i]), METHOD_COLOR[d.key])).join(""), [5, 30]);
  }

  function tblMethods(el) {
    const M = [...D.methods].sort((a, b) => a.zero_spend - b.zero_spend);
    let h = `<table class="text-table"><thead><tr><th>Method</th><th class="num">Score at 30</th><th class="num">Spend, 30 rounds</th><th class="num">Rounds to 0</th><th class="num">Spend to 0</th></tr></thead><tbody>`;
    M.forEach((d, i) => {
      h += `<tr${i === 0 ? ' class="is-best"' : ""}><td><span class="swatch" style="border-color:${METHOD_COLOR[d.key]}"></span>${esc(d.name.replace(" (saved run)", ""))}</td>` +
        `<td class="num">${f3(d.best[30])}</td><td class="num">${usd(d.spend30)}</td><td class="num">~${comma(Math.round(d.fit.zero))}</td><td class="num">~${usd(d.zero_spend)}</td></tr>`;
    });
    el.innerHTML = h + `</tbody></table>`;
  }

  /* ---------- Figure 6: DPO ---------- */
  function figDpo(el) {
    const runs = [
      { key: "hero", label: "1M-token run", color: COLOR.best, data: D.dpo.hero },
      { key: "pilot", label: "Pilot (128 pairs)", color: "#3295B2", data: D.dpo.pilot },
    ];
    const lg = document.createElement("div");
    el.appendChild(lg);
    legend(lg, runs);
    const grid = document.createElement("div");
    grid.className = "panel-row";
    grid.style.cssText = "max-width:920px;margin:0 auto";
    el.appendChild(grid);
    const xmax = d3.max(runs, (r) => d3.max(r.data.loss, (d) => d[0]));
    const panels = [
      { key: "loss", title: "DPO train loss", ylab: "loss", width: 1.0, ymax: 0.85 },
      { key: "val", title: "OpenPangram score, held-out AlpacaEval", ylab: "score", width: 2.0, ymax: 0.75 },
    ];
    for (const p of panels) {
      const cell = document.createElement("div");
      grid.appendChild(cell);
      const W = widthOf(cell, 460);
      const m = { top: 28, right: 14, bottom: 46, left: 46 };
      const { g, iw, ih } = frame(cell, W, 270, m);
      const x = d3.scaleLinear().domain([0, xmax]).range([0, iw]);
      const y = d3.scaleLinear().domain([0, p.ymax]).range([ih, 0]);
      axes(g, x, y, iw, ih, { xTicks: d3.range(0, xmax + 1, 500000), xFormat: tokens, yTicks: d3.range(0, p.ymax + 0.001, 0.1), yFormat: d3.format(".1f"), xLabel: "train tokens", yLabel: p.ylab, title: p.title });
      for (const r of [...runs].reverse()) {
        g.append("path").attr("d", d3.line().x((d) => x(d[0])).y((d) => y(d[1]))(r.data[p.key]))
          .attr("fill", "none").attr("stroke", r.color).attr("stroke-width", p.width).attr("stroke-opacity", p.key === "loss" ? 0.9 : 1);
      }
      // hover: nearest logged point per run
      const rule = g.append("line").attr("class", "chart-rule").attr("y1", 0).attr("y2", ih).style("display", "none");
      const dots = g.append("g").attr("class", "chart-focus");
      g.append("rect").attr("class", "chart-hit").attr("width", iw).attr("height", ih)
        .on("mousemove", (event) => {
          const t = x.invert(d3.pointer(event)[0]);
          const pts = runs.map((r) => {
            const arr = r.data[p.key];
            if (t > arr.at(-1)[0] * 1.02) return null;
            const i = d3.minIndex(arr, (d) => Math.abs(d[0] - t));
            return { r, d: arr[i] };
          }).filter(Boolean);
          rule.style("display", null).attr("x1", x(t)).attr("x2", x(t));
          dots.selectAll("circle").data(pts).join("circle").attr("r", 3.2).attr("cx", (q) => x(q.d[0])).attr("cy", (q) => y(q.d[1])).attr("fill", (q) => q.r.color).attr("stroke", "#fff");
          showTip(`<div class="tip-head">${p.title}</div>` + pts.map((q) => row(`${q.r.label}, ${d3.format(".3s")(q.d[0])} tokens`, f3(q.d[1]), q.r.color)).join(""), event);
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
  function dpoSamples(el) {
    el.innerHTML = DPO_SAMPLES.map((d) => {
      const body = d.paras.map((p) => {
        if (p.length === 3 || typeof p[2] === "string") return `<p>${esc(p[1])}<mark>${esc(p[2])}</mark></p>`;
        return p[0] ? `<p><mark>${esc(p[1])}</mark></p>` : `<p>${esc(p[1])}</p>`;
      }).join("");
      return `<div class="sample"><div class="sample-head"><span>${esc(d.q)}</span>${chip(d.s)}</div>${body}</div>`;
    }).join("");
  }

  /* ---------- Figure 7: Anagram ---------- */
  function figAnagram(el) {
    const A = D.anagram;
    const Q = D.quest;
    const n = A.best.length - 1;
    const lg = document.createElement("div");
    el.appendChild(lg);
    const series = [
      { label: "OpenPangram, best so far", color: COLOR.best, v: Q.best },
      { label: "Anagram, best so far", color: COLOR.anagram, v: A.best },
      { label: "OpenPangram, proposal", color: "#efc98e", v: Q.proposal, dash: true },
      { label: "Anagram, proposal", color: "#c9b6dc", v: A.proposal, dash: true },
    ];
    legend(lg, series);
    const W = widthOf(el, 640);
    const m = { top: 14, right: 16, bottom: 46, left: 50 };
    const { g, iw, ih } = frame(el, W, 300, m);
    const x = d3.scaleLinear().domain([0, n]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
    axes(g, x, y, iw, ih, { yTicks: d3.range(0, 1.01, 0.2), yFormat: d3.format(".1f"), xLabel: "rounds of rewrites", yLabel: "detector score" });
    for (const s of [...series].reverse()) {
      g.append("path").attr("d", d3.line().x((_, i) => x(i)).y((v) => y(v))(s.v.slice(0, n + 1)))
        .attr("fill", "none").attr("stroke", s.color).attr("stroke-width", s.dash ? 1.3 : 2.4).attr("stroke-dasharray", s.dash ? "4 3" : null);
    }
    hover(g, iw, ih, x, (i) => series.map((s) => ({ v: s.v[i], c: s.color })), y,
      (i) => `<div class="tip-head">Round ${i}</div>${series.map((s) => row(s.label, f3(s.v[i]), s.color)).join("")}${row("Spend, OpenPangram", usd(Q.spend[i]))}${row("Spend, Anagram", usd(A.spend[i]))}`, [0, n]);
  }

  /* ---------- mount ---------- */
  const FIGS = {
    "fig-quest": figQuest, "tbl-examples": tblExamples, "fig-viewer": figViewer, "fig-hist": figHist,
    "fig-extrap": figExtrap, "fig-methods": figMethods, "tbl-methods": tblMethods, "fig-dpo": figDpo,
    "dpo-samples": dpoSamples, "fig-anagram": figAnagram,
  };
  const STATIC = new Set(["tbl-examples", "tbl-methods", "dpo-samples"]);
  function renderAll(onlyResponsive) {
    for (const [id, fn] of Object.entries(FIGS)) {
      const el = document.getElementById(id);
      if (!el || (onlyResponsive && STATIC.has(id))) continue;
      if (el.__state && el.__state.timer) continue; // don't interrupt a playing viewer
      el.innerHTML = "";
      fn(el);
    }
  }
  renderAll(false);
  let lastW = innerWidth;
  let t;
  addEventListener("resize", () => {
    clearTimeout(t);
    t = setTimeout(() => { if (Math.abs(innerWidth - lastW) > 30) { lastW = innerWidth; hideTip(); renderAll(true); } }, 150);
  });
})();
