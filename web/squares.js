// Squares stacks view (Ren et al., IEEE TVCG 2017), reimplemented in D3 v7,
// plus the Triage Squares cause-aware extension.
//
// Baseline encoding (one column per class, score bins on the vertical axis):
//   right of a class's axis : instances PREDICTED as this class (p == col)
//       solid   = correct prediction (y == p), coloured by the true class
//       striped = false positive  (y != p), coloured by the true class y
//   left of a class's axis  : false negatives, i.e. instances LABELLED as this class
//       but predicted as something else (y == col, p != col); outlined in the
//       colour of the predicted class p
//   vertical position = bin of the score of the predicted class (s)
//   width of a group  = its count (linear, or square root as an option)
//   inside a bin, errors sit next to the axis and correct predictions further out.
// Clicking a group lists its instances in the linked table.
//
// Cause-aware extension (only when the data has a `cause` per error, i.e. CIFAR-10).
// Hue and texture of the main view are NOT changed; causes use lightness, position
// and interaction only:
//   - a three-segment grey bar under each column: share of the column's errors
//     (right side, p == col) per cause; dark = label error, mid = ambiguous,
//     light = model weakness (residual)
//   - clicking a segment keeps those errors (and the matching outlines on the left of
//     the other columns) and fades everything else; the table lists them
//   - inside a bin, errors are ordered by cause: label error next to the axis,
//     then ambiguous, then model weakness
//   - the table shows thumbnails, the judge's view (CLIP zero-shot scores, or the neighbour
//     vote for v1) and 10-bar mini charts of the class scores; clicking a row opens a
//     detail card: image, the classifier's scores, and the judge's evidence
//
// Input JSON: {classes, params, items: [{i, y, p, s, probs?, zs?, cause?, a_y?, a_p?, nbrs?}]}
//   zs = CLIP zero-shot scores (v2 judge); nbrs = neighbour indices (v1 judge);
//   a_y / a_p = the judge's support for the label / the prediction (a_p = suspicion)

const Squares = (() => {
  const BINS = 10;
  // ColorBrewer Paired, as in the original paper for 6-12 classes (Ren et al., Sec. 4.2).
  const PALETTE = d3.schemePaired;
  const CAUSES = ["label", "ambiguous", "model"];
  const CAUSE_NAME = { label: "suspected label error", ambiguous: "ambiguous", model: "model weakness (residual)" };
  const CAUSE_SHORT = { label: "suspected label error", ambiguous: "ambiguous", model: "model weakness" };
  const CAUSE_TOTAL_NAME = { label: "suspected label errors", ambiguous: "ambiguous", model: "model weakness" };
  const CAUSE_GREY = { label: "#3f3f3c", ambiguous: "#8a8984", model: "#cfcdc4" };
  const CAUSE_RANK = { label: 0, ambiguous: 1, model: 2 };
  const C_PRED = "#d9534f", C_LABEL = "#3e6fb0", C_OTHER = "#b8bcc4";

  const binOf = s => Math.min(BINS - 1, Math.max(0, Math.floor(s * BINS)));
  const kindLabel = { tp: "Correct", fp: "False positive", fn: "False negative" };
  const hasCauses = data => data.items.some(d => d.cause);

  // ---------------------------------------------------------------- data -> groups
  // With byCause, error groups are split further by cause (needed for ordering and
  // highlighting by cause); correct predictions are never split.
  function buildGroups(data, byCause = false) {
    const C = data.classes.length;
    const groups = [];
    const causeKey = d => (byCause && d.y !== d.p ? d.cause || "" : "");
    const right = d3.group(data.items, d => d.p, d => binOf(d.s), d => d.y, causeKey);
    for (const [col, byBin] of right)
      for (const [bin, byY] of byBin)
        for (const [y, byC] of byY)
          for (const [cause, items] of byC)
            groups.push({ side: "right", col, bin, cls: y, cause, kind: y === col ? "tp" : "fp", items });
    const errors = data.items.filter(d => d.y !== d.p);
    const left = d3.group(errors, d => d.y, d => binOf(d.s), d => d.p, causeKey);
    for (const [col, byBin] of left)
      for (const [bin, byP] of byBin)
        for (const [p, byC] of byP)
          for (const [cause, items] of byC)
            groups.push({ side: "left", col, bin, cls: p, cause, kind: "fn", items });

    const stats = d3.range(C).map(c => {
      const tp = data.items.filter(d => d.p === c && d.y === c).length;
      const predicted = data.items.filter(d => d.p === c).length;
      const actual = data.items.filter(d => d.y === c).length;
      return { precision: predicted ? tp / predicted : 0, recall: actual ? tp / actual : 0 };
    });
    // per column: errors predicted as this class (right side), counted by cause
    const causeCounts = d3.range(C).map(c => {
      const cnt = { label: 0, ambiguous: 0, model: 0 };
      errors.forEach(d => { if (d.p === c && d.cause in cnt) cnt[d.cause]++; });
      return cnt;
    });
    const accuracy = data.items.filter(d => d.y === d.p).length / data.items.length;
    return { groups, stats, causeCounts, accuracy };
  }

  // stack order inside one bin: errors next to the axis, correct predictions outside.
  // Errors: by cause (cause-aware view) and then by class index.
  function stackOrder(byCause) {
    return (a, b) => {
      if (a.kind === "tp" && b.kind !== "tp") return 1;
      if (b.kind === "tp" && a.kind !== "tp") return -1;
      if (byCause && a.cause !== b.cause) return (CAUSE_RANK[a.cause] ?? 9) - (CAUSE_RANK[b.cause] ?? 9);
      return a.cls - b.cls;
    };
  }

  function maxStack(groups, f) {
    const sums = d3.rollup(groups, v => d3.sum(v, g => f(g.items.length)),
                           g => `${g.side}|${g.col}|${g.bin}`);
    let right = 0, left = 0;
    for (const [k, v] of sums) k.startsWith("right") ? (right = Math.max(right, v)) : (left = Math.max(left, v));
    return { right, left };
  }

  // does a group belong to the focused (column, cause)?  Right side of that column,
  // or the matching outlines on the left of the other columns (predicted as that column).
  const inFocus = (g, focus) => !!focus && g.kind !== "tp" && g.cause === focus.cause &&
    ((g.side === "right" && g.col === focus.col) || (g.side === "left" && g.cls === focus.col));

  // ---------------------------------------------------------------- one panel
  function drawPanel(host, panel, opts) {
    const { data, title, id } = panel;
    const causeView = opts.causeView && hasCauses(data);
    const built = buildGroups(data, causeView);
    panel.built = built;
    const { groups, stats, causeCounts, accuracy } = built;
    const C = data.classes.length;
    const color = c => PALETTE[c % PALETTE.length];

    const width = Math.max(720, host.node().clientWidth);
    const m = { top: 62, right: 12, bottom: causeView ? 64 : 16, left: 44 };
    const colW = (width - m.left - m.right) / C;
    const binH = opts.binHeight;
    const plotH = binH * BINS;
    const axisFrac = 0.36;
    const leftW = colW * axisFrac - 4;
    const rightW = colW * (1 - axisFrac) - 8;
    const axisX = c => m.left + c * colW + colW * axisFrac;
    const binY = b => m.top + (BINS - 1 - b) * binH;

    const f = opts.scale === "sqrt" ? Math.sqrt : n => n;
    const unit = Math.min(rightW / opts.maxStack.right, leftW / Math.max(opts.maxStack.left, 1e-9));
    const widthOf = n => Math.max(opts.minWidth, f(n) * unit);

    host.append("div").attr("class", "panel-title")
      .html(`<b>${title}</b> <span>accuracy ${accuracy.toFixed(3)} · n = ${data.items.length}` +
            (data.params ? ` · judge: ${data.params.estimator === "knn" || data.params.k ? `CLIP ${data.params.k}-NN vote` : "CLIP zero-shot"}, τ = ${data.params.tau}` : "") +
            (causeView ? " · " + CAUSES.map(k => {
              const n = d3.sum(causeCounts, cnt => cnt[k]);
              return `<i class="sw" style="background:${CAUSE_GREY[k]}"></i>${n} ${CAUSE_TOTAL_NAME[k]}`;
            }).join(" · ") : "") + `</span>`);
    const svg = host.append("svg").attr("width", width).attr("height", m.top + plotH + m.bottom);

    const defs = svg.append("defs");
    d3.range(C).forEach(c => {
      const pat = defs.append("pattern").attr("id", `${id}-stripe-${c}`)
        .attr("patternUnits", "userSpaceOnUse").attr("width", 4).attr("height", 4)
        .attr("patternTransform", "rotate(45)");
      pat.append("rect").attr("width", 4).attr("height", 4).attr("fill", color(c)).attr("fill-opacity", 0.18);
      pat.append("line").attr("x1", 0).attr("y1", 0).attr("x2", 0).attr("y2", 4)
        .attr("stroke", color(c)).attr("stroke-width", 2.2);
    });

    const y = d3.scaleLinear().domain([0, 1]).range([m.top + plotH, m.top]);
    svg.append("g").attr("class", "score-axis").attr("transform", `translate(${m.left - 6},0)`)
      .call(d3.axisLeft(y).ticks(5).tickSize(3));
    svg.append("g").attr("class", "bin-guides").selectAll("line").data(d3.range(1, BINS)).join("line")
      .attr("x1", m.left).attr("x2", width - m.right)
      .attr("y1", b => y(b / BINS)).attr("y2", b => y(b / BINS));

    const head = svg.append("g").selectAll("g").data(d3.range(C)).join("g");
    head.append("rect").attr("x", c => axisX(c) - 5).attr("y", 12).attr("width", 10).attr("height", 10)
      .attr("fill", c => color(c));
    head.append("text").attr("class", "col-name").attr("x", c => axisX(c) + 9).attr("y", 21)
      .text(c => data.classes[c]);
    head.append("text").attr("class", "col-stat").attr("x", c => axisX(c)).attr("y", 40)
      .attr("text-anchor", "middle")
      .text(c => `P ${stats[c].precision.toFixed(2)} · R ${stats[c].recall.toFixed(2)}`);
    svg.append("g").selectAll("line").data(d3.range(C)).join("line").attr("class", "class-axis")
      .attr("x1", c => axisX(c)).attr("x2", c => axisX(c)).attr("y1", m.top - 6).attr("y2", m.top + plotH);

    const laid = [];
    const order = stackOrder(causeView);
    for (const [, bucket] of d3.group(groups, g => g.side, g => g.col, g => g.bin).entries()) {
      for (const [, byBin] of bucket) for (const [, gs] of byBin) {
        gs.sort(order);
        let offset = 0;
        for (const g of gs) {
          const w = widthOf(g.items.length);
          const x0 = g.side === "right" ? axisX(g.col) + 1 + offset : axisX(g.col) - 1 - offset - w;
          laid.push({ ...g, x: x0, w, yTop: binY(g.bin) + 2, h: binH - 4 });
          offset += w;
        }
      }
    }
    const cell = svg.append("g").attr("class", "cells");
    const rects = cell.selectAll("rect").data(laid).join("rect")
      .attr("class", g => `cell ${g.kind}`)
      .attr("x", g => g.x).attr("y", g => g.yTop).attr("width", g => g.w).attr("height", g => g.h)
      .attr("fill", g => g.kind === "tp" ? color(g.cls) : g.kind === "fp" ? `url(#${id}-stripe-${g.cls})` : "#fff")
      .attr("stroke", g => g.kind === "fn" ? color(g.cls) : g.kind === "fp" ? color(g.cls) : "none")
      .attr("stroke-width", g => g.kind === "fn" ? 1.6 : 0.8)
      .on("mousemove", (ev, g) => opts.tooltip.show(ev, tooltipHtml(g, data)))
      .on("mouseleave", () => opts.tooltip.hide())
      .on("click", (ev, g) => { ev.stopPropagation(); opts.onSelect(panel, { type: "group", g }); });
    svg.on("click", () => opts.onSelect(panel, null));
    panel.rects = rects;

    // ---- cause bars under the columns
    if (causeView) {
      const barW = colW - 14, barY = m.top + plotH + 10, barH = 11;
      const bars = svg.append("g").attr("class", "cause-bars");
      d3.range(C).forEach(c => {
        const cnt = causeCounts[c], tot = d3.sum(CAUSES, k => cnt[k]);
        // one model: share of the column's errors; comparing models: count, on a scale shared by all panels
        const scaleTot = opts.causeMax || tot;
        const x0 = m.left + c * colW + 7;
        let x = x0;
        bars.append("rect").attr("class", "cause-track").attr("x", x0).attr("y", barY)
          .attr("width", barW).attr("height", barH);
        CAUSES.forEach(k => {
          if (!cnt[k]) return;
          const w = barW * cnt[k] / scaleTot;
          bars.append("rect").datum({ col: c, cause: k })
            .attr("class", "cause-seg").attr("x", x).attr("y", barY).attr("width", w).attr("height", barH)
            .attr("fill", CAUSE_GREY[k]).attr("tabindex", 0).attr("role", "button")
            .attr("aria-label", `${data.classes[c]}: ${cnt[k]} ${CAUSE_NAME[k]}`)
            .on("mousemove", ev => opts.tooltip.show(ev,
              `<b>${data.classes[c]}</b> · predicted as ${data.classes[c]} but labelled otherwise<br>` +
              `${cnt[k]} of ${tot} errors: ${CAUSE_NAME[k]}<br><i>click to highlight</i>`))
            .on("mouseleave", () => opts.tooltip.hide())
            .on("click", (ev, d) => { ev.stopPropagation(); opts.onSelect(panel, { type: "cause", ...d }); })
            .on("keydown", (ev, d) => {
              if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); opts.onSelect(panel, { type: "cause", ...d }); }
            });
          x += w;
        });
        bars.append("text").attr("class", "cause-count").attr("x", x0).attr("y", barY + barH + 13)
          .text(`${cnt.label} · ${cnt.ambiguous} · ${cnt.model}`);
      });
      panel.segs = bars.selectAll("rect.cause-seg");
    } else panel.segs = null;
  }

  function tooltipHtml(g, data) {
    const n = g.items.length, cls = data.classes;
    const lo = (g.bin / BINS).toFixed(1), hi = ((g.bin + 1) / BINS).toFixed(1);
    const what = g.kind === "tp" ? `label = prediction = ${cls[g.col]}`
      : g.kind === "fp" ? `predicted ${cls[g.col]}, labeled ${cls[g.cls]}`
      : `labeled ${cls[g.col]}, predicted ${cls[g.cls]}`;
    const cause = g.cause ? `<br>cause: ${CAUSE_NAME[g.cause]}` : "";
    return `<b>${kindLabel[g.kind]}</b> · ${n} instance${n === 1 ? "" : "s"}<br>${what}<br>score ${lo}–${hi}${cause}`;
  }

  // ---------------------------------------------------------------- linked table
  const spriteCss = (sprite, i, px) => ({
    "background-image": `url(${sprite.url})`,
    "background-size": `${sprite.cols * px}px auto`,
    "background-position": `-${(i % sprite.cols) * px}px -${Math.floor(i / sprite.cols) * px}px`,
  });
  const thumb = (sel, sprite, i, px) => {
    const t = sel.append("div").attr("class", "thumb").style("width", `${px}px`).style("height", `${px}px`);
    Object.entries(spriteCss(sprite, i, px)).forEach(([k, v]) => t.style(k, v));
    return t;
  };

  const suspicion = d => d.a_p ?? d.f_p;     // f_p: older v1 exports

  function judgeSummary(d, data) {
    if (d.zs) {
      const top = d.zs.map((v, c) => ({ c, v })).sort((x, z) => z.v - x.v).slice(0, 2);
      return top.map(r => `${data.classes[r.c]} ${r.v.toFixed(2)}`).join(" · ");
    }
    return voteSummary(d, data);
  }

  function voteSummary(d, data) {
    if (!d.nbrs) return "";
    const byId = data.byId;
    const cnt = d3.rollups(d.nbrs, v => v.length, j => byId.get(j).y).sort((a, b) => b[1] - a[1]);
    return cnt.slice(0, 3).map(([c, n]) => `${n} ${data.classes[c]}`).join(" · ") + (cnt.length > 3 ? " · …" : "");
  }

  function miniBars(td, d, vec = d.probs) {
    const W = 5, H = 22, gap = 1;
    const svg = td.append("svg").attr("class", "mini").attr("width", vec.length * (W + gap)).attr("height", H);
    svg.selectAll("rect").data(vec).join("rect")
      .attr("x", (v, c) => c * (W + gap)).attr("width", W)
      .attr("y", v => H - Math.max(1, v * H)).attr("height", v => Math.max(1, v * H))
      .attr("fill", (v, c) => c === d.p ? C_PRED : c === d.y ? C_LABEL : C_OTHER);
  }

  function detailCard(host, d, data, opts) {
    const cls = data.classes;
    const triage = !!opts.causeView;
    const card = host.append("div").attr("class", triage ? "dcard" : "dcard two");
    // 1 · image
    const c1 = card.append("div").attr("class", "dcol");
    c1.append("p").attr("class", "dlbl").text("Image");
    thumb(c1, opts.sprite, d.i, 128).classed("big", true);
    c1.append("p").attr("class", "dmeta").html(
      `#${d.i}<br>label <b style="color:${C_LABEL}">${cls[d.y]}</b><br>prediction <b style="color:${C_PRED}">${cls[d.p]}</b>` +
      (triage && d.cause ? `<br>cause: <b>${CAUSE_NAME[d.cause]}</b>` : ""));
    // 2 · the classifier's scores
    scoreBars(card.append("div").attr("class", "dcol"), d, d.probs, "Classifier scores (model being diagnosed)", cls, null);
    if (!triage) return;
    // 3 · the judge's evidence
    const c3 = card.append("div").attr("class", "dcol");
    if (d.zs) {
      scoreBars(c3, d, d.zs, "CLIP zero-shot scores (independent judge)", cls, opts.tau);
      if (d.cause) c3.append("p").attr("class", "dnote").text(
        d.cause === "label" ? `CLIP gives the prediction ≥ τ: it sides with the model, not the label.`
        : d.cause === "model" ? `CLIP gives the label ≥ τ: the label looks right, the model is wrong.`
        : (() => {
            const third = d.zs.map((v, c) => ({ c, v })).filter(r => r.c !== d.y && r.c !== d.p)
                              .sort((a, b) => b.v - a.v)[0];
            return third && third.v >= opts.tau
              ? `CLIP favours a third class, ${cls[third.c]} (${third.v.toFixed(2)}): neither the label nor the prediction fits.`
              : `Neither label nor prediction reaches τ in CLIP: the judge is unsure.`;
          })());
    } else if (d.nbrs) {
      c3.append("p").attr("class", "dlbl").html(
        `${d.nbrs.length} nearest neighbours (CLIP), most similar first · support: label ${(d.a_y ?? d.f_y).toFixed(1)}, prediction ${suspicion(d).toFixed(1)}`);
      const grid = c3.append("div").attr("class", "nbgrid");
      d.nbrs.forEach(j => {
        const nb = data.byId.get(j);
        const col = nb.y === d.p ? C_PRED : nb.y === d.y ? C_LABEL : C_OTHER;
        const cellDiv = grid.append("div").attr("class", "nb");
        thumb(cellDiv, opts.sprite, j, 48).style("border-color", col);
        cellDiv.append("span").text(cls[nb.y]).style("color", nb.y === d.p || nb.y === d.y ? col : null);
      });
      c3.append("p").attr("class", "dnote").html(
        `border = neighbour's label: <b style="color:${C_PRED}">same as prediction</b> · ` +
        `<b style="color:${C_LABEL}">same as given label</b> · grey = other`);
    } else c3.append("p").attr("class", "dlbl").text("Correct prediction: no cause assigned.");
  }

  // horizontal bars: top classes with a visible score (at most 4) plus the given label always;
  // optional dashed line at tau
  function scoreBars(host, d, vec, title, cls, tau) {
    host.append("p").attr("class", "dlbl").text(title);
    const ranked = vec.map((v, c) => ({ c, v })).sort((a, b) => b.v - a.v);
    // the given label and the prediction are always shown (the rule reads exactly these two);
    // the remaining rows go to the highest-scoring other classes with a visible score
    const must = ranked.filter(r => r.c === d.y || r.c === d.p);
    const others = ranked.filter(r => r.c !== d.y && r.c !== d.p && r.v >= 0.01).slice(0, Math.max(0, 4 - must.length));
    const shown = [...must, ...others].sort((a, b) => b.v - a.v);
    const rest = d3.sum(ranked.filter(r => !shown.includes(r)), r => r.v);
    const box = host.append("div").attr("class", "bars");
    const row = box.selectAll("div.bar").data(shown).join("div").attr("class", "bar");
    row.append("span").attr("class", "bname").text(r => cls[r.c]);
    row.append("span").attr("class", "btrack").append("span").attr("class", "bfill")
      .style("width", r => `${Math.max(0.5, r.v * 100)}%`)
      .style("background", r => r.c === d.p ? C_PRED : r.c === d.y ? C_LABEL : C_OTHER);
    row.append("span").attr("class", "bval").text(r => r.v.toFixed(2));
    if (shown.length < ranked.length)
      box.append("div").attr("class", "bar muted").html(
        `<span class="bname">other ${ranked.length - shown.length}</span><span></span><span class="bval">${rest.toFixed(2)}</span>`);
    if (tau != null)
      box.append("div").attr("class", "tau").style("--tau", tau).append("span").text(`τ = ${tau}`);
    host.append("p").attr("class", "dnote").html(
      `<i class="sw" style="background:${C_PRED}"></i>prediction <i class="sw" style="background:${C_LABEL}"></i>given label`);
  }

  function renderTable(host, panel, sel, opts, state) {
    host.selectAll("*").remove();
    if (!sel) {
      host.append("p").attr("class", "hint").text(
        hasCauses(panel.data) && opts.causeView
          ? "Click a box, or a segment of the grey cause bar under a column, to list its instances here."
          : "Click any box to list its instances here.");
      return;
    }
    const { data } = panel, cls = data.classes;
    let items, caption;
    if (sel.type === "group") {
      items = sel.g.items;
      caption = `${panel.title} · ${tooltipHtml(sel.g, data).replace(/<br>/g, " · ")}`;
    } else {
      items = data.items.filter(d => d.y !== d.p && d.p === sel.col && d.cause === sel.cause);
      caption = `${panel.title} · predicted <b>${cls[sel.col]}</b>, labelled otherwise · cause: <b>${CAUSE_NAME[sel.cause]}</b> · ${items.length} instances`;
    }
    const withCause = opts.causeView && items.some(d => d.cause);
    const sortBy = withCause ? state.sortBy : "score";
    const rows = [...items].sort(sortBy === "suspicion"
      ? (a, b) => (suspicion(b) ?? -1) - (suspicion(a) ?? -1) || b.s - a.s
      : (a, b) => b.s - a.s);

    const bar = host.append("div").attr("class", "table-head");
    bar.append("p").attr("class", "table-caption").html(
      caption + (rows.length > opts.maxRows ? ` · showing the first ${opts.maxRows}` : ""));
    if (withCause) {
      const sw = bar.append("div").attr("class", "seg-toggle");
      sw.append("span").attr("class", "lbl").text("Sort by");
      const seg = sw.append("div").attr("class", "seg");
      [["suspicion", "Suspicion", "CLIP's score for the predicted class, highest first: the errors most likely to be label errors come first"],
       ["score", "Classifier score", "The model's own score, highest first: the most confident mistakes come first (the original Squares order)"]]
        .forEach(([k, txt, tip]) =>
        seg.append("button").attr("type", "button").attr("title", tip).attr("aria-pressed", sortBy === k).text(txt)
          .on("click", () => { state.sortBy = k; state.openRow = null; renderTable(host, panel, sel, opts, state); }));
    }

    const hasZs = withCause && items.some(d => d.zs);
    const cols = ["#", ...(opts.sprite ? ["image"] : []), "label", "prediction", "score",
                  ...(withCause ? ["cause", hasZs ? "CLIP top 2" : "neighbour vote", "suspicion"] : []),
                  ...(items.some(d => d.probs) ? ["classifier scores"] : []),
                  ...(hasZs ? ["CLIP scores"] : [])];
    const table = host.append("table");
    table.append("thead").append("tr").selectAll("th").data(cols).join("th").text(d => d);
    const tbody = table.append("tbody");
    rows.slice(0, opts.maxRows).forEach(d => {
      const tr = tbody.append("tr").attr("class", "row").classed("open", state.openRow === d.i);
      tr.append("td").text(d.i);
      if (opts.sprite) thumb(tr.append("td"), opts.sprite, d.i, 32);
      tr.append("td").text(cls[d.y]);
      tr.append("td").text(cls[d.p]);
      tr.append("td").text(d.s.toFixed(3));
      if (withCause) {
        tr.append("td").html(d.cause
          ? `<i class="sw" style="background:${CAUSE_GREY[d.cause]}"></i>${CAUSE_SHORT[d.cause]}` : "");
        tr.append("td").attr("class", "vote").text(d.cause ? judgeSummary(d, data) : "");
        tr.append("td").text(suspicion(d) != null ? suspicion(d).toFixed(2) : "");
      }
      if (d.probs) miniBars(tr.append("td"), d);
      if (hasZs) { const td = tr.append("td"); if (d.zs) miniBars(td, d, d.zs); }
      if (opts.sprite) {
        tr.style("cursor", "pointer").on("click", () => {
          state.openRow = state.openRow === d.i ? null : d.i;
          renderTable(host, panel, sel, opts, state);
        });
        if (state.openRow === d.i)
          detailCard(tbody.append("tr").attr("class", "detail").append("td").attr("colspan", cols.length), d, data, opts);
      }
    });
  }

  // ---------------------------------------------------------------- consistency check
  function counts(data) {
    const { groups } = buildGroups(data);
    return data.classes.map((name, c) => {
      const sum = (side, kind) => d3.sum(groups.filter(g => g.col === c && g.side === side && g.kind === kind),
                                         g => g.items.length);
      return { class: name, TP: sum("right", "tp"), FP: sum("right", "fp"), FN: sum("left", "fn") };
    });
  }

  // ---------------------------------------------------------------- public
  async function render(root, panelsSpec, options = {}) {
    const opts = { scale: "linear", binHeight: 24, minWidth: 1.5, maxRows: 200, sprite: null,
                   causeView: true, ...options };
    const container = d3.select(root);
    const loaded = await Promise.all(panelsSpec.map(async (p, k) => {
      let data;
      try { data = await d3.json(p.file); } catch (e) { console.warn(`skipping ${p.file}: ${e.message}`); return null; }
      if (data.params && data.params.tau != null) opts.tau = data.params.tau;
      data.byId = new Map(data.items.map(d => [d.i, d]));
      return { ...p, id: `panel${k}`, data };
    }));
    const panels = loaded.filter(Boolean);
    if (!panels.length) throw new Error("no data file could be loaded");

    panels.forEach(p => { console.log(`Counts drawn for ${p.title}:`); console.table(counts(p.data)); });

    const tooltip = (() => {
      const tip = d3.select("body").selectAll("div.sq-tooltip").data([0]).join("div").attr("class", "sq-tooltip");
      return {
        show: (ev, html) => {
          tip.html(html).style("opacity", 1);
          const { width: tw, height: th } = tip.node().getBoundingClientRect();
          const x = ev.clientX + 14 + tw > window.innerWidth ? ev.clientX - 14 - tw : ev.clientX + 14;
          const y = ev.clientY + 14 + th > window.innerHeight ? ev.clientY - 14 - th : ev.clientY + 14;
          tip.style("left", `${x}px`).style("top", `${y}px`);
        },
        hide: () => tip.style("opacity", 0),
      };
    })();

    const state = { sortBy: "suspicion", openRow: null };
    let selected = null;   // {panel, sel}
    function applySelection(tableHost) {
      panels.forEach(p => {
        if (!p.rects) return;
        const s = selected && selected.panel === p ? selected.sel : null;
        const other = selected && selected.panel !== p;
        p.rects.classed("dim", g => other || (!!s && (s.type === "group" ? g !== s.g : !inFocus(g, s))))
               .classed("selected", g => !!s && s.type === "group" && g === s.g);
        if (p.segs) p.segs.classed("dim", d => other || (!!s && s.type === "cause" && !(d.col === s.col && d.cause === s.cause)))
                          .classed("selected", d => !!s && s.type === "cause" && d.col === s.col && d.cause === s.cause);
      });
      renderTable(tableHost, selected ? selected.panel : panels[0], selected && selected.sel, opts, state);
    }
    function draw() {
      container.selectAll("*").remove();
      const f = opts.scale === "sqrt" ? Math.sqrt : n => n;
      const ms = panels.map(p => maxStack(buildGroups(p.data, opts.causeView && hasCauses(p.data)).groups, f));
      const maxStackAll = { right: d3.max(ms, d => d.right), left: d3.max(ms, d => d.left) };
      // comparison: the largest column error count over all panels sets one width scale for the cause bars
      const causeMax = panels.length > 1 ? d3.max(panels, p => d3.max(buildGroups(p.data, true).causeCounts,
        cnt => d3.sum(CAUSES, k => cnt[k]))) || null : null;
      const views = container.append("div").attr("class", "views");
      const tableHost = container.append("div").attr("class", "instance-table");
      const sameSel = (a, b) => a && b && a.type === b.type &&
        (a.type === "group" ? a.g === b.g : a.col === b.col && a.cause === b.cause);
      const onSelect = (panel, sel) => {
        // clicking the same cause segment again clears the highlight
        selected = sel && !(selected && selected.panel === panel && sel.type === "cause" && sameSel(sel, selected.sel))
          ? { panel, sel } : null;
        state.openRow = null;
        applySelection(tableHost);
      };
      panels.forEach(p => drawPanel(views.append("div").attr("class", "panel"), p,
        { ...opts, maxStack: maxStackAll, causeMax, tooltip, onSelect }));
      selected = null;
      applySelection(tableHost);
    }
    draw();
    let t;
    window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(draw, 150); });
    return {
      setScale: s => { opts.scale = s; draw(); },
      setCauseView: v => { opts.causeView = v; draw(); },
      hasCauses: () => panels.some(p => hasCauses(p.data)),
    };
  }

  return { render, binOf, counts, CAUSE_GREY, CAUSE_NAME };
})();
