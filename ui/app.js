(() => {
  const COLORS = {
    bm25: "#0f766e",
    light: "#1d4ed8",
    heavy: "#b45309",
    oracle: "#475569",
    adaptive: "#0f172a",
    adaptive_tfidf: "#0284c7",
  };
  const LABELS = {
    bm25: "BM25",
    light: "Light (MiniLM-L6)",
    heavy: "Heavy (BGE-v2-m3)",
    oracle: "Oracle",
    adaptive_bert: "Adaptive BERT",
    adaptive_tfidf: "Adaptive TF-IDF",
  };

  let ARTIFACTS = null;
  let ROUTER_VIEW = "bert";
  let EXP_OFFSET = 0;
  const EXP_LIMIT = 25;

  const $ = (sel) => document.querySelector(sel);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Interactive tooltip helper for all SVG charts
  const tooltipEl = $("#chart-tooltip");
  function bindChartTooltips(root) {
    if (!tooltipEl || !root) return;
    root.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mouseenter", (ev) => {
        tooltipEl.textContent = el.getAttribute("data-tip");
        tooltipEl.classList.remove("hidden");
        positionTip(ev);
      });
      el.addEventListener("mousemove", positionTip);
      el.addEventListener("mouseleave", () => tooltipEl.classList.add("hidden"));
    });
  }
  function positionTip(ev) {
    const pad = 12;
    const x = Math.min(window.innerWidth - 230, ev.clientX + pad);
    const y = Math.max(10, ev.clientY - 46);
    tooltipEl.style.left = `${x}px`;
    tooltipEl.style.top = `${y}px`;
  }

  // Tab navigation
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      $(`#tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "explorer" && !$("#exp-table tbody").children.length) loadLabels();
    });
  });

  // Router toggle on dashboard
  document.querySelectorAll("#router-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#router-toggle button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ROUTER_VIEW = btn.dataset.router;
      renderDashboard();
    });
  });

  async function init() {
    try {
      const res = await fetch("/api/ui/artifacts");
      ARTIFACTS = await res.json();
      const rt = ARTIFACTS.runtime;
      const artBadge = $("#artifact-badge");
      artBadge.innerHTML = `<span class="status-dot"></span>${ARTIFACTS.has_eval ? "Saved Artifact" : "نتیجه یافت نشد"}`;
      artBadge.className = ARTIFACTS.has_eval ? "badge badge-saved" : "badge badge-zero";
      $("#runtime-badge").textContent = `${rt.router_loaded ? rt.router_type : rt.fallback_strategy} · ${rt.documents_indexed} docs`;
      renderDashboard();
      renderRunsList();
    } catch (err) {
      $("#kpi-grid").innerHTML = `<div class="alert alert-error span-all">خطا در ارتباط با سرویس: ${esc(err.message)}</div>`;
    }
  }

  function strategyRows() {
    const ev = ARTIFACTS.eval;
    const bEv = ev.bert_summary?.selected_test_evaluation;
    const tEv = ev.tfidf_summary?.selected_test_evaluation;
    const base = (bEv || tEv).strategies;
    const oracleDist = (bEv || tEv).oracle_distribution;
    const rows = [
      { key: "bm25", label: LABELS.bm25, color: COLORS.bm25, ...base.bm25, dist: { bm25: 323, light: 0, heavy: 0 } },
      { key: "light", label: LABELS.light, color: COLORS.light, ...base.light, dist: { bm25: 0, light: 323, heavy: 0 } },
      { key: "heavy", label: LABELS.heavy, color: COLORS.heavy, ...base.heavy, dist: { bm25: 0, light: 0, heavy: 323 } },
      { key: "oracle", label: LABELS.oracle, color: COLORS.oracle, ...base.oracle, dist: oracleDist },
    ];
    if ((ROUTER_VIEW === "bert" || ROUTER_VIEW === "both") && bEv) {
      rows.push({
        key: "adaptive_bert",
        label: `${LABELS.adaptive_bert} (seed ${ev.bert_summary.selected_seed_by_dev})`,
        color: COLORS.adaptive,
        ...bEv.strategies.adaptive,
        dist: bEv.adaptive_distribution,
        acc: bEv.router_accuracy_vs_oracle,
        highlight: true,
      });
    }
    if ((ROUTER_VIEW === "tfidf" || ROUTER_VIEW === "both") && tEv) {
      rows.push({
        key: "adaptive_tfidf",
        label: `${LABELS.adaptive_tfidf} (seed ${ev.tfidf_summary.selected_seed_by_dev})`,
        color: COLORS.adaptive_tfidf,
        ...tEv.strategies.adaptive,
        dist: tEv.adaptive_distribution,
        acc: tEv.router_accuracy_vs_oracle,
        highlight: true,
      });
    }
    return rows;
  }

  function renderDashboard() {
    if (!ARTIFACTS?.has_eval) {
      $("#kpi-grid").innerHTML = `<div class="alert alert-warn span-all">فایل <code>results/nfcorpus_eval.json</code> پیدا نشد.</div>`;
      return;
    }
    const ev = ARTIFACTS.eval;
    const prov = ARTIFACTS.provenance;
    const bEv = ev.bert_summary?.selected_test_evaluation;
    const tEv = ev.tfidf_summary?.selected_test_evaluation;
    const activeEv = ROUTER_VIEW === "tfidf" ? tEv : (bEv || tEv);
    const activeName = ROUTER_VIEW === "tfidf" ? "TF-IDF" : "BERT";
    const heavyMed = activeEv.strategies.heavy.median_latency_ms;
    const adaptMed = activeEv.strategies.adaptive.median_latency_ms;
    const heavyMean = activeEv.strategies.heavy.mean_latency_ms;
    const adaptMean = activeEv.strategies.adaptive.mean_latency_ms;
    const speedup = heavyMed / Math.max(adaptMed, 1e-6);
    const meanSpeedup = heavyMean / Math.max(adaptMean, 1e-6);

    if (prov) {
      $("#dashboard-meta").textContent = `${prov.device} · fp16=${prov.models?.heavy?.fp16} · λ=${prov.lambda_cost}`;
    }

    $("#kpi-grid").innerHTML = `
      <div class="kpi kpi-hero">
        <div class="kpi-top">
          <span class="kpi-label">کاهش تأخیر میانه (${activeName} vs Heavy)</span>
        </div>
        <div class="kpi-value" dir="ltr">${speedup.toFixed(1)}×</div>
        <div class="kpi-sub" dir="ltr">${heavyMed.toFixed(1)} → ${adaptMed.toFixed(2)} ms (${meanSpeedup.toFixed(1)}× mean)</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">کیفیت nDCG@10 روتر ${activeName}</span>
        </div>
        <div class="kpi-value" dir="ltr">${activeEv.strategies.adaptive["ndcg@10"].toFixed(4)}</div>
        <div class="kpi-sub" dir="ltr">BM25 ${activeEv.strategies.bm25["ndcg@10"].toFixed(4)} · Heavy ${activeEv.strategies.heavy["ndcg@10"].toFixed(4)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">دقت پیش‌بینی نسبت به Oracle</span>
        </div>
        <div class="kpi-value" dir="ltr">${(activeEv.router_accuracy_vs_oracle * 100).toFixed(1)}%</div>
        <div class="kpi-sub" dir="ltr">Router overhead: ${activeEv.router_mean_overhead_ms.toFixed(3)} ms</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">مقیاس ارزیابی رسمی NFCorpus</span>
        </div>
        <div class="kpi-value" dir="ltr">${(ev.splits.train + ev.splits.dev + ev.splits.test).toLocaleString("en-US")}</div>
        <div class="kpi-sub" dir="ltr">train ${ev.splits.train} · dev ${ev.splits.dev} · test ${ev.splits.test}</div>
      </div>
    `;

    const rows = strategyRows();
    $("#strategy-table tbody").innerHTML = rows
      .map(
        (r) => `
      <tr class="${r.highlight ? "highlight" : ""}">
        <td>
          <span class="badge" style="background:${r.color}14;color:${r.color};border:1px solid ${r.color}38">
            <span class="status-dot"></span>${esc(r.label)}
          </span>
        </td>
        <td class="mono" dir="ltr"><strong>${r["ndcg@10"].toFixed(4)}</strong></td>
        <td class="mono" dir="ltr">${r["mrr@10"].toFixed(4)}</td>
        <td class="mono" dir="ltr">${r.mean_latency_ms.toFixed(3)}</td>
        <td class="mono" dir="ltr">${r.median_latency_ms.toFixed(3)}</td>
        <td class="mono" dir="ltr"><strong>${(heavyMed / Math.max(r.median_latency_ms, 1e-6)).toFixed(1)}×</strong></td>
        <td class="mono" dir="ltr">${r.dist.bm25} / ${r.dist.light} / ${r.dist.heavy}${r.acc != null ? ` · acc ${(r.acc * 100).toFixed(1)}%` : ""}</td>
      </tr>
    `
      )
      .join("");

    const notes = [];
    if (ev.tfidf_summary)
      notes.push(
        `TF-IDF (5 seeds): nDCG@10 = ${ev.tfidf_summary.test_adaptive_ndcg10_mean} ± ${ev.tfidf_summary.test_adaptive_ndcg10_std} | acc = ${ev.tfidf_summary.test_accuracy_mean} ± ${ev.tfidf_summary.test_accuracy_std}`
      );
    if (ev.bert_summary)
      notes.push(
        `BERT (3 seeds, ${ev.bert_summary.epochs} epochs): nDCG@10 = ${ev.bert_summary.test_adaptive_ndcg10_mean} ± ${ev.bert_summary.test_adaptive_ndcg10_std} | acc = ${ev.bert_summary.test_accuracy_mean} ± ${ev.bert_summary.test_accuracy_std}`
      );
    $("#multiseed-note").textContent = notes.join("   ·   ");

    drawQualityChart(rows);
    drawLatencyChart(rows);
    drawRoutesChart(rows);
    drawParetoChart(rows);
    renderSignificance(activeEv, activeName);
    renderLambdaSweep(ev.lambda_sweep_tfidf_seed0);
  }

  function shortLabel(key) {
    if (key === "adaptive_bert") return "BERT";
    if (key === "adaptive_tfidf") return "TF-IDF";
    return key.toUpperCase();
  }

  function drawQualityChart(rows) {
    const W = 540, H = 230, padL = 44, padB = 42, padT = 22, padR = 16;
    const iw = W - padL - padR, ih = H - padT - padB;
    const maxV = 0.72;
    const gw = iw / rows.length, bw = Math.min(24, gw * 0.32);
    let svg = `<svg viewBox="0 0 ${W} ${H}" dir="ltr">`;
    [0, 0.2, 0.4, 0.6].forEach((t) => {
      const y = padT + ih - (t / maxV) * ih;
      svg += `<line x1="${padL}" x2="${W - padR}" y1="${y}" y2="${y}" stroke="#e2e6ec" stroke-dasharray="3 3"/>`;
      svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#64748b">${t.toFixed(1)}</text>`;
    });
    rows.forEach((r, i) => {
      const cx = padL + gw * i + gw / 2;
      const h1 = (r["ndcg@10"] / maxV) * ih;
      const h2 = (r["mrr@10"] / maxV) * ih;
      const tip = `${r.label}\nnDCG@10: ${r["ndcg@10"].toFixed(4)}\nMRR@10: ${r["mrr@10"].toFixed(4)}`;
      svg += `<g class="svg-interactive" data-tip="${esc(tip)}">`;
      svg += `<rect x="${cx - bw - 2}" y="${padT + ih - h1}" width="${bw}" height="${h1}" rx="4" fill="${r.color}"/>`;
      svg += `<rect x="${cx + 2}" y="${padT + ih - h2}" width="${bw}" height="${h2}" rx="4" fill="${r.color}" fill-opacity="0.34"/>`;
      svg += `<text x="${cx - bw / 2 - 2}" y="${padT + ih - h1 - 5}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600" fill="#0c1222">${r["ndcg@10"].toFixed(3)}</text>`;
      svg += `<text x="${cx + bw / 2 + 2}" y="${padT + ih - h2 - 5}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" fill="#5b6576">${r["mrr@10"].toFixed(3)}</text>`;
      svg += `<text x="${cx}" y="${H - 18}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" fill="#0c1222">${shortLabel(r.key)}</text>`;
      svg += `</g>`;
    });
    svg += `</svg>`;
    const host = $("#chart-quality");
    host.innerHTML = svg;
    bindChartTooltips(host);
  }

  function drawLatencyChart(rows) {
    const W = 540, H = 230, padL = 48, padB = 42, padT = 22, padR = 16;
    const iw = W - padL - padR, ih = H - padT - padB;
    const logMin = -1.5, logMax = 3.0;
    const mapY = (v) => padT + ih - ((Math.log10(Math.max(v, 0.032)) - logMin) / (logMax - logMin)) * ih;
    const gw = iw / rows.length, bw = Math.min(24, gw * 0.32);
    let svg = `<svg viewBox="0 0 ${W} ${H}" dir="ltr">`;
    [0.1, 1, 10, 100, 1000].forEach((t) => {
      const y = mapY(t);
      svg += `<line x1="${padL}" x2="${W - padR}" y1="${y}" y2="${y}" stroke="#e2e6ec" stroke-dasharray="3 3"/>`;
      svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#64748b">${t}</text>`;
    });
    rows.forEach((r, i) => {
      const cx = padL + gw * i + gw / 2;
      const yMed = mapY(r.median_latency_ms), yMean = mapY(r.mean_latency_ms);
      const tip = `${r.label}\nMedian: ${r.median_latency_ms.toFixed(3)} ms\nMean: ${r.mean_latency_ms.toFixed(3)} ms`;
      svg += `<g class="svg-interactive" data-tip="${esc(tip)}">`;
      svg += `<rect x="${cx - bw - 2}" y="${yMed}" width="${bw}" height="${Math.max(3, padT + ih - yMed)}" rx="4" fill="${r.color}"/>`;
      svg += `<rect x="${cx + 2}" y="${yMean}" width="${bw}" height="${Math.max(3, padT + ih - yMean)}" rx="4" fill="${r.color}" fill-opacity="0.34"/>`;
      svg += `<text x="${cx}" y="${H - 18}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" fill="#0c1222">${shortLabel(r.key)}</text>`;
      svg += `</g>`;
    });
    svg += `</svg>`;
    const host = $("#chart-latency");
    host.innerHTML = svg;
    bindChartTooltips(host);
  }

  function drawRoutesChart(rows) {
    const filtered = rows.filter((r) => ["oracle", "adaptive_bert", "adaptive_tfidf"].includes(r.key));
    const W = 540, H = 200, padL = 104, padR = 18, padT = 16;
    const iw = W - padL - padR;
    let svg = `<svg viewBox="0 0 ${W} ${H}" dir="ltr">`;
    filtered.forEach((r, i) => {
      const y = padT + i * 50;
      const tot = r.dist.bm25 + r.dist.light + r.dist.heavy;
      const w0 = (r.dist.bm25 / tot) * iw;
      const w1 = (r.dist.light / tot) * iw;
      const w2 = (r.dist.heavy / tot) * iw;
      const p0 = Math.round((r.dist.bm25 / tot) * 100);
      const p1 = Math.round((r.dist.light / tot) * 100);
      const p2 = Math.round((r.dist.heavy / tot) * 100);
      const lbl = r.key === "oracle" ? "Oracle" : r.key === "adaptive_bert" ? "BERT Router" : "TF-IDF Router";
      const tip = `${lbl}\nBM25: ${r.dist.bm25} (${p0}%)\nLight: ${r.dist.light} (${p1}%)\nHeavy: ${r.dist.heavy} (${p2}%)`;
      svg += `<g class="svg-interactive" data-tip="${esc(tip)}">`;
      svg += `<text x="${padL - 10}" y="${y + 19}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#0c1222">${lbl}</text>`;
      svg += `<clipPath id="rc-${i}"><rect x="${padL}" y="${y + 4}" width="${iw}" height="24" rx="6"/></clipPath>`;
      svg += `<g clip-path="url(#rc-${i})">`;
      svg += `<rect x="${padL}" y="${y + 4}" width="${w0}" height="24" fill="${COLORS.bm25}"/>`;
      svg += `<rect x="${padL + w0}" y="${y + 4}" width="${w1}" height="24" fill="${COLORS.light}"/>`;
      svg += `<rect x="${padL + w0 + w1}" y="${y + 4}" width="${w2}" height="24" fill="${COLORS.heavy}"/>`;
      svg += `</g>`;
      svg += `<text x="${padL + w0 / 2}" y="${y + 20}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="#fff">${p0}%</text>`;
      if (w1 > 30) svg += `<text x="${padL + w0 + w1 / 2}" y="${y + 20}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="#fff">${p1}%</text>`;
      if (w2 > 24) svg += `<text x="${padL + w0 + w1 + w2 / 2}" y="${y + 20}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="#fff">${p2}%</text>`;
      svg += `</g>`;
    });
    svg += `<g transform="translate(${padL}, ${H - 12})" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#374151">`;
    svg += `<rect x="0" y="-8" width="9" height="9" rx="2" fill="${COLORS.bm25}"/><text x="14" y="0">BM25</text>`;
    svg += `<rect x="72" y="-8" width="9" height="9" rx="2" fill="${COLORS.light}"/><text x="86" y="0">Light (MiniLM)</text>`;
    svg += `<rect x="206" y="-8" width="9" height="9" rx="2" fill="${COLORS.heavy}"/><text x="220" y="0">Heavy (BGE)</text>`;
    svg += `</g></svg>`;
    const host = $("#chart-routes");
    host.innerHTML = svg;
    bindChartTooltips(host);
  }

  function drawParetoChart(rows) {
    const W = 540, H = 200, padL = 50, padB = 34, padT = 18, padR = 26;
    const iw = W - padL - padR, ih = H - padT - padB;
    const minY = 0.315, maxY = 0.39;
    const maxX = 530;
    let svg = `<svg viewBox="0 0 ${W} ${H}" dir="ltr">`;
    // Subtle optimal quadrant highlight (top-left)
    svg += `<rect x="${padL}" y="${padT}" width="${iw * 0.28}" height="${ih * 0.65}" rx="6" fill="#eff6ff" fill-opacity="0.65"/>`;
    [0.32, 0.34, 0.36, 0.38].forEach((t) => {
      const y = padT + ih - ((t - minY) / (maxY - minY)) * ih;
      svg += `<line x1="${padL}" x2="${W - padR}" y1="${y}" y2="${y}" stroke="#e2e6ec" stroke-dasharray="3 3"/>`;
      svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#64748b">${t.toFixed(2)}</text>`;
    });
    rows.forEach((r) => {
      const x = padL + (r.mean_latency_ms / maxX) * iw;
      const y = padT + ih - ((r["ndcg@10"] - minY) / (maxY - minY)) * ih;
      const tip = `${r.label}\nnDCG@10: ${r["ndcg@10"].toFixed(4)}\nMean latency: ${r.mean_latency_ms.toFixed(2)} ms\nMedian: ${r.median_latency_ms.toFixed(2)} ms`;
      svg += `<g class="svg-interactive" data-tip="${esc(tip)}">`;
      if (r.key === "adaptive_bert") {
        svg += `<circle cx="${x}" cy="${y}" r="11" fill="${COLORS.light}" fill-opacity="0.16"/>`;
      }
      svg += `<circle cx="${x}" cy="${y}" r="${r.highlight ? 7 : 6}" fill="${r.color}" stroke="#ffffff" stroke-width="2"/>`;
      const name = shortLabel(r.key);
      const tx = x > W - 95 ? x - 11 : x + 10;
      const anchor = x > W - 95 ? "end" : "start";
      svg += `<text x="${tx}" y="${y + 4}" text-anchor="${anchor}" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" fill="#0c1222">${name}</text>`;
      svg += `</g>`;
    });
    svg += `<text x="${padL + iw / 2}" y="${H - 6}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#64748b">Mean Latency (ms) · Top-Left = Optimal Zone</text></svg>`;
    const host = $("#chart-pareto");
    host.innerHTML = svg;
    bindChartTooltips(host);
  }

  function renderSignificance(ev, label) {
    const sig = ev.significance_vs_adaptive_ndcg10 || {};
    $("#significance-panel").innerHTML = Object.entries(sig)
      .map(([k, s]) => {
        const isSig = s.wilcoxon_p < 0.05;
        const sigTag = isSig
          ? `<span class="badge badge-saved">معنادار (p &lt; 0.05)</span>`
          : `<span class="badge badge-neutral">غیرمعنادار</span>`;
        return `<div class="sig-item">
          <div class="sig-head"><span>${label} در برابر ${k.toUpperCase()}</span>${sigTag}</div>
          <div class="mono small" dir="ltr">Δ=${s.mean_diff >= 0 ? "+" : ""}${s.mean_diff.toFixed(5)} · 95% CI [${s.bootstrap_95ci[0].toFixed(4)}, ${s.bootstrap_95ci[1].toFixed(4)}] · boot p=${s.bootstrap_p.toFixed(4)} · wilcox p=${s.wilcoxon_p.toFixed(5)}</div>
        </div>`;
      })
      .join("");
  }

  function renderLambdaSweep(sweep) {
    if (!sweep) return;
    $("#lambda-table tbody").innerHTML = Object.entries(sweep)
      .map(
        ([lam, d]) => `
      <tr class="${Number(lam) === 0.05 ? "highlight" : ""}">
        <td class="mono" dir="ltr"><strong>${lam}</strong></td>
        <td class="mono" dir="ltr">${d.train_label_dist.bm25} / ${d.train_label_dist.light} / ${d.train_label_dist.heavy}</td>
        <td class="mono" dir="ltr">${d.oracle["ndcg@10"].toFixed(4)}</td>
        <td class="mono" dir="ltr">${d.adaptive["ndcg@10"].toFixed(4)}</td>
        <td class="mono" dir="ltr">${d.adaptive.median_latency_ms.toFixed(3)}</td>
        <td class="mono" dir="ltr">${(d.accuracy_vs_oracle * 100).toFixed(1)}%</td>
      </tr>
    `
      )
      .join("");
  }

  // Live trace playground
  document.querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => {
      $("#query-input").value = c.dataset.q;
      runTrace();
    });
  });
  $("#trace-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runTrace();
  });

  async function runTrace() {
    const errBox = $("#trace-error");
    errBox.classList.add("hidden");
    const body = {
      query: $("#query-input").value.trim(),
      strategy: $("#strategy-select").value,
      top_k: Number($("#topk-input").value) || 5,
      include_answer: $("#answer-check").checked,
    };
    const btn = $("#run-trace-btn");
    const origHTML = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = "در حال اجرا...";
    try {
      const res = await fetch("/api/ui/trace", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      $("#trace-empty")?.classList.add("hidden");
      renderTrace(data);
    } catch (err) {
      errBox.textContent = `خطا در اجرا: ${err.message}`;
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.innerHTML = origHTML;
    }
  }

  function renderTrace(t) {
    $("#trace-output").classList.remove("hidden");
    const zBanner = $("#zero-cand-banner");
    if (t.retrieval.zero_candidates) {
      zBanner.innerHTML = `<strong>هشدار صفر کاندیدا:</strong> بازیابی BM25 برای این کوئری هیچ سندی نیافت (نمونه شناخته‌شده: <code dir="ltr">PLAIN-1098 / eggnog</code>). مرحله بازرتبه‌بندی برای جلوگیری از هزینه بی‌ثمر رد شد.`;
      zBanner.classList.remove("hidden");
    } else {
      zBanner.classList.add("hidden");
    }

    $("#trace-header-pills").innerHTML = `
      <span class="badge badge-live"><span class="status-dot"></span>Live Run</span>
      ${t.query_id ? `<span class="badge badge-neutral mono" dir="ltr">${esc(t.query_id)}</span>` : ""}
      <span class="badge badge-${t.routing.strategy}">${esc(t.routing.strategy.toUpperCase())} (${esc(t.routing.source)})</span>
      <span class="badge badge-neutral mono" dir="ltr">Total: ${t.total_ms.toFixed(2)} ms</span>
    `;

    const stages = [
      { label: `BM25 (${t.retrieval.candidate_count} کاندیدا)`, ms: t.retrieval.bm25_ms, color: COLORS.bm25 },
      { label: `Router (${t.routing.router_type || t.routing.source})`, ms: t.routing.route_ms, color: COLORS.adaptive },
      { label: `Reranker (${t.routing.strategy})`, ms: t.reranking.rerank_ms, color: t.routing.strategy === "heavy" ? COLORS.heavy : COLORS.light },
    ];
    if (t.generation.enabled) stages.push({ label: `Generator (${t.generation.generator})`, ms: t.generation.gen_ms, color: COLORS.oracle });
    const total = Math.max(stages.reduce((a, b) => a + b.ms, 0), 0.001);
    let cursor = 0;
    $("#waterfall").innerHTML = stages
      .map((st) => {
        const leftPct = (cursor / total) * 100;
        const wPct = Math.max(1.4, (st.ms / total) * 100);
        cursor += st.ms;
        return `<div class="wf-row">
          <span class="wf-label">${esc(st.label)}</span>
          <div class="wf-track" dir="ltr"><div class="wf-bar" style="left:${leftPct.toFixed(2)}%;width:${Math.min(100 - leftPct, wPct).toFixed(2)}%;background:${st.color}"></div></div>
          <span class="mono" dir="ltr" style="text-align:left">${st.ms.toFixed(3)} ms</span>
        </div>`;
      })
      .join("");

    const probs = t.routing.probabilities;
    $("#trace-routing").innerHTML = probs
      ? ["bm25", "light", "heavy"]
          .map(
            (k) => `
          <div class="prob-row">
            <span class="mono">${k}</span>
            <div class="prob-track" dir="ltr"><div class="prob-fill" style="width:${(probs[k] * 100).toFixed(1)}%;background:${COLORS[k]}"></div></div>
            <span class="mono" dir="ltr">${(probs[k] * 100).toFixed(1)}%</span>
          </div>`
          )
          .join("")
      : `<p class="muted small">استراتژی به‌صورت دستی (<code dir="ltr">${esc(t.routing.source)}</code>) انتخاب شده است.</p>`;

    $("#trace-reranker").innerHTML = `
      <div class="meta-item">بک‌اند<strong dir="ltr">${esc(t.reranking.backend)}</strong></div>
      <div class="meta-item">مدل فعال<strong dir="ltr">${esc(t.reranking.model)}</strong></div>
      <div class="meta-item">تنظیمات اجرا<strong dir="ltr">fp16=${t.reranking.fp16} · bs=${t.reranking.batch_size}</strong></div>
      <div class="meta-item">سقف توکن<strong dir="ltr">${t.reranking.max_length}</strong></div>
    `;

    const sm = t.saved_match;
    if (sm) {
      $("#trace-saved-match").innerHTML = `
        <p class="small" style="margin:0 0 10px">تطابق با <span class="badge badge-saved">Saved Artifact</span> · <code dir="ltr">${esc(sm.split)} / ${esc(sm.qid)}</code> · برچسب Oracle: <span class="badge badge-${sm.best_model}">${sm.best_model}</span></p>
        <table class="data-table compact">
          <thead><tr><th>روش</th><th>nDCG@10</th><th>MRR@10</th><th>utility</th><th>ms</th></tr></thead>
          <tbody>${["bm25", "light", "heavy"]
            .map(
              (s) => `
            <tr class="${s === sm.best_model ? "highlight" : ""}">
              <td class="mono">${s}</td>
              <td class="mono" dir="ltr">${sm.metrics[s]["ndcg@10"].toFixed(4)}</td>
              <td class="mono" dir="ltr">${sm.metrics[s]["mrr@10"].toFixed(4)}</td>
              <td class="mono" dir="ltr">${sm.metrics[s].utility.toFixed(4)}</td>
              <td class="mono" dir="ltr">${sm.metrics[s].latency_ms.toFixed(2)}</td>
            </tr>`
            )
            .join("")}
          </tbody>
        </table>`;
    } else {
      $("#trace-saved-match").innerHTML = `<p class="muted small">این کوئری در برچسب‌های ذخیره‌شده NFCorpus یافت نشد (اجرای آزاد روی شاخص فعال).</p>`;
    }

    if (t.generation.enabled) {
      $("#answer-card").classList.remove("hidden");
      $("#gen-badge").textContent = `${t.generation.generator} · ${t.generation.gen_ms.toFixed(2)} ms`;
      $("#trace-answer").textContent = t.generation.answer || "";
    } else {
      $("#answer-card").classList.add("hidden");
    }

    $("#trace-hits").innerHTML = t.hits.length
      ? t.hits
          .map(
            (h) => `
          <div class="hit-item">
            <div class="hit-head">
              <span style="display:inline-flex;align-items:center;gap:8px;flex-wrap:wrap">
                <span class="rank-chip">#${h.rank}</span>
                <code dir="ltr">${esc(h.doc_id)}</code>
                <strong>${esc(h.title || "(بدون عنوان)")}</strong>
              </span>
              <span class="mono small muted" dir="ltr">score=${h.score.toFixed(4)} · bm25=${h.bm25_score.toFixed(4)}</span>
            </div>
            <p class="hit-text">${esc(h.text.slice(0, 320))}${h.text.length > 320 ? "..." : ""}</p>
          </div>`
          )
          .join("")
      : `<p class="muted">هیچ سندی برگردانده نشد.</p>`;
  }

  // Label Explorer
  $("#exp-apply").addEventListener("click", () => { EXP_OFFSET = 0; loadLabels(); });
  $("#exp-split").addEventListener("change", () => { EXP_OFFSET = 0; loadLabels(); });
  $("#exp-filter").addEventListener("change", () => { EXP_OFFSET = 0; loadLabels(); });
  $("#exp-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); EXP_OFFSET = 0; loadLabels(); }
  });
  $("#exp-prev").addEventListener("click", () => { EXP_OFFSET = Math.max(0, EXP_OFFSET - EXP_LIMIT); loadLabels(); });
  $("#exp-next").addEventListener("click", () => { EXP_OFFSET += EXP_LIMIT; loadLabels(); });

  async function loadLabels() {
    const split = $("#exp-split").value;
    const filter = $("#exp-filter").value;
    const q = encodeURIComponent($("#exp-search").value.trim());
    const res = await fetch(`/api/ui/labels?split=${split}&filter=${filter}&limit=${EXP_LIMIT}&offset=${EXP_OFFSET}&q=${q}`);
    const data = await res.json();
    $("#exp-count").textContent = `${data.total.toLocaleString("en-US")} نتیجه یافت شد`;
    const from = data.total ? data.offset + 1 : 0;
    const to = Math.min(data.offset + data.limit, data.total);
    $("#exp-page").textContent = `${from}–${to} / ${data.total}`;
    $("#exp-prev").disabled = EXP_OFFSET === 0;
    $("#exp-next").disabled = EXP_OFFSET + EXP_LIMIT >= data.total;
    $("#exp-table tbody").innerHTML = data.rows
      .map(
        (r) => `
      <tr>
        <td class="mono" dir="ltr">${esc(r.qid)}${r.zero_candidates ? ` <span class="badge badge-zero">0 cand</span>` : ""}</td>
        <td dir="ltr" style="text-align:left">${esc(r.query)}</td>
        <td><span class="badge badge-${r.best_model}">${r.best_model}</span></td>
        <td class="mono" dir="ltr">${r.best_utility.toFixed(4)}</td>
        <td class="mono" dir="ltr">${r.bm25_ndcg.toFixed(2)} / ${r.light_ndcg.toFixed(2)} / ${r.heavy_ndcg.toFixed(2)}</td>
        <td class="mono" dir="ltr">${r.bm25_latency_ms.toFixed(1)} / ${r.light_latency_ms.toFixed(1)} / ${r.heavy_latency_ms.toFixed(1)}</td>
        <td><button type="button" class="btn btn-secondary btn-sm send-q" data-q="${esc(r.query)}">ردیابی</button></td>
      </tr>
    `
      )
      .join("");
    document.querySelectorAll(".send-q").forEach((b) => {
      b.addEventListener("click", () => {
        $("#query-input").value = b.dataset.q;
        document.querySelector('[data-tab="playground"]').click();
        runTrace();
      });
    });
  }

  // Guarded Re-run
  $("#rerun-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const st = $("#rr-status"), out = $("#rr-output");
    st.className = "alert hidden";
    out.classList.add("hidden");
    const submitBtn = $("#rr-submit");
    submitBtn.disabled = true;
    submitBtn.textContent = "در حال اجرا...";
    try {
      const payload = {
        confirm: $("#rr-confirm").checked,
        split: $("#rr-split").value,
        limit: $("#rr-limit").value ? Number($("#rr-limit").value) : null,
        lambda_cost: Number($("#rr-lambda").value),
        min_confidence: Number($("#rr-conf").value),
        label: $("#rr-label").value.trim(),
      };
      const res = await fetch("/api/ui/rerun", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        st.textContent = data.detail || `خطا HTTP ${res.status}`;
        st.className = "alert alert-error";
        return;
      }
      st.textContent = `اجرای جدید با موفقیت ذخیره شد: ${data.output_file}`;
      st.className = "alert alert-ok";
      out.textContent = JSON.stringify(data.evaluation, null, 2);
      out.classList.remove("hidden");
      await init();
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "اجرای بازآزمایی";
    }
  });

  function renderRunsList() {
    const runs = ARTIFACTS?.ui_runs || [];
    if (!runs.length) {
      $("#ui-runs-list").textContent = "هنوز اجرای جدیدی ثبت نشده است.";
      return;
    }
    $("#ui-runs-list").innerHTML = runs
      .map(
        (r) => `
      <div class="sig-item">
        <div class="sig-head"><span class="mono" dir="ltr">${esc(r.file)}</span><span class="badge badge-live">${esc(r.split)} · n=${r.n_queries}</span></div>
        <div class="mono small" dir="ltr">λ=${r.lambda_cost} · label="${esc(r.label)}" · ${esc(r.timestamp_utc)}</div>
      </div>`
      )
      .join("");
  }

  init();
})();
