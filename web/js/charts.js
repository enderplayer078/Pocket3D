// Interactive Data-Driven SVG Charts parsed directly from showcase_data.json
// Clean editorial hairlines, tabular-nums, hover crosshairs & tooltips.

function showTip(tipEl, boxEl, clientX, clientY, html) {
  tipEl.innerHTML = html;
  tipEl.style.opacity = "1";
  const rect = boxEl.getBoundingClientRect();
  let left = clientX - rect.left + 12;
  let top = clientY - rect.top - 12;
  const tw = tipEl.offsetWidth || 180;
  if (left + tw > rect.width - 8) left = clientX - rect.left - tw - 12;
  if (top < 6) top = 6;
  tipEl.style.left = `${Math.max(6, left)}px`;
  tipEl.style.top = `${top}px`;
}

function hideTip(tipEl) {
  tipEl.style.opacity = "0";
}

export function renderHeroSpark(containerEl, progression) {
  const W = 476, H = 198, padL = 38, padR = 38, padT = 22, padB = 42;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const stepX = innerW / (progression.length - 1);
  const HERO_SHORT = ["P1 Base", "P2 LoRA", "P3 SFT", "P3 GRPO", "P4 k=1", "P4 Loop"];

  const pts = progression.map((p, i) => ({
    x: padL + i * stepX,
    y: padT + innerH * (1 - p.glb / 100),
    heroLbl: HERO_SHORT[i] || p.short,
    ...p,
  }));

  const areaD = `M ${pts[0].x} ${padT + innerH} ` +
    pts.map((p) => `L ${p.x} ${p.y}`).join(" ") +
    ` L ${pts[pts.length - 1].x} ${padT + innerH} Z`;
  const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ");

  const gridLines = [0, 25, 50, 75, 100].map((val) => {
    const y = padT + innerH * (1 - val / 100);
    return `
      <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2ddd3" stroke-dasharray="${val === 0 ? "" : "3 3"}"/>
      <text x="${padL - 8}" y="${y + 3.5}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#6e6c66">${val}%</text>`;
  }).join("");

  const dots = pts.map((p, i) => {
    const isFinal = i === pts.length - 1;
    const isGrpo = i === 3;
    const fill = isFinal ? "#0f766e" : (isGrpo ? "#4338ca" : "#ffffff");
    const stroke = isFinal ? "#0f766e" : (isGrpo ? "#4338ca" : "#57534e");
    return `
      <circle cx="${p.x}" cy="${p.y}" r="${isFinal ? 5.5 : 4.2}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>
      <text x="${p.x}" y="${p.y - 10}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="${isFinal ? "#0f766e" : "#18181b"}">${p.glb}%</text>
      <text x="${p.x}" y="${H - 20}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.2" fill="#4a4945">${p.heroLbl}</text>
      <text x="${p.x}" y="${H - 8}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.2" fill="#6e6c66">${p.vram_gib.toFixed(1)}G</text>`;
  }).join("");

  containerEl.innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="4-Phase GLB Build Pass progression from 0% to 80%">
      <defs>
        <linearGradient id="heroGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#0f766e" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#0f766e" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      ${gridLines}
      <path d="${areaD}" fill="url(#heroGrad)"/>
      <path d="${lineD}" fill="none" stroke="#0f766e" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
      ${dots}
    </svg>`;
}

export function initProgressionChart(data) {
  const box = document.getElementById("chart-progression");
  const tip = document.getElementById("tip-progression");
  const switcher = document.getElementById("prog-metric-switch");
  let metric = "glb";

  const META = {
    glb:    { label: "Executable .glb Build Pass (%)", max: 100, unit: "%", color: "#0f766e" },
    reward: { label: "Mean Automated Verifier Reward (x100)", max: 100, unit: "", color: "#d97706" },
    syntax: { label: "Python AST Syntax Pass (%)", max: 100, unit: "%", color: "#4338ca" },
    vram_gib: { label: "Peak GPU / Metal Memory (GiB)", max: 12, unit: " GiB", color: "#57534e" },
  };

  function draw() {
    const rows = data.progression_simready10;
    const cfg = META[metric];
    const W = 560, H = 290, padL = 48, padR = 18, padT = 26, padB = 56;
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;
    const slotW = innerW / rows.length;
    const barW = Math.min(48, slotW * 0.56);

    const ticks = cfg.max === 100 ? [0, 25, 50, 75, 100] : [0, 3, 6, 9, 12];
    const grid = ticks.map((t) => {
      const y = padT + innerH * (1 - t / cfg.max);
      return `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2ddd3" stroke-dasharray="${t === 0 ? "" : "3 3"}"/>
        <text x="${padL - 8}" y="${y + 3.5}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#6e6c66">${t}${cfg.unit}</text>`;
    }).join("");

    const bars = rows.map((r, i) => {
      const val = r[metric] ?? 0;
      const h = (val / cfg.max) * innerH;
      const x = padL + i * slotW + (slotW - barW) / 2;
      const y = padT + innerH - h;
      const isHighlight = r.id === "p4_loop";
      const fill = isHighlight ? "#0f766e" : (r.id === "p3_grpo" ? "#15803d" : cfg.color);
      const opacity = isHighlight || r.id === "p3_grpo" ? 1 : 0.72;
      const rtShort = r.runtime.includes("Local") ? "Local M4" : "Colab L4";
      return `
        <g class="bar-hit" data-idx="${i}" style="cursor:pointer">
          <rect x="${x}" y="${y}" width="${barW}" height="${Math.max(h, 2)}" rx="4" fill="${fill}" fill-opacity="${opacity}"/>
          <text x="${x + barW / 2}" y="${y - 6}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#18181b">${metric === "vram_gib" ? val.toFixed(2) : val.toFixed(0)}${cfg.unit}</text>
          <text x="${x + barW / 2}" y="${H - 32}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="600" fill="#18181b">${r.short}</text>
          <text x="${x + barW / 2}" y="${H - 17}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.8" fill="#6e6c66">${rtShort}</text>
        </g>`;
    }).join("");

    box.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${grid}${bars}</svg>`;
    box.querySelectorAll(".bar-hit").forEach((el) => {
      const r = rows[Number(el.getAttribute("data-idx"))];
      el.addEventListener("mousemove", (ev) => {
        showTip(
          tip,
          box.parentElement,
          ev.clientX,
          ev.clientY,
          `<strong>${r.stage}</strong> (${r.runtime})<br>GLB Pass: ${r.glb}% · Syntax: ${r.syntax}%<br>Reward: ${(r.reward / 100).toFixed(3)} · Peak RAM: ${r.vram_gib} GiB`
        );
      });
      el.addEventListener("mouseleave", () => hideTip(tip));
    });
  }

  switcher.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      metric = b.getAttribute("data-metric");
      switcher.querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
      draw();
    });
  });

  draw();
}

export function renderDumbbellChart(data) {
  const box = document.getElementById("chart-dumbbell");
  const tip = document.getElementById("tip-dumbbell");
  const items = data.gallery;
  const SHORT_NAMES = {
    "simready-kitchenware_spatula_h01": "Kitchen Spatula (H01)",
    "simready-food_beverage_beerBottle_h01": "Glass Beer Bottle (H01)",
    "simready-consumable_lubricant_grease_white_lithium_a01": "Lithium Grease Tube",
    "simready-kitchenware_spatula_i02": "Kitchen Spatula (I02)",
    "simready-decor_candle_d01": "Pillar Candle (D01)",
    "simready-decor_candle_h01": "Pillar Candle (H01)",
    "simready-testingTool_multimeter_c01": "Digital Multimeter (C01)",
    "simready-kitchenware_spoon_k01": "Serving Spoon (K01)",
    "simready-tool_hammer_a03": "Hand Hammer (A03)",
    "simready-suspension_strut_assembly_b01": "Suspension Strut (B01)",
  };
  const W = 560, rowH = 26, padL = 174, padR = 46, padT = 22, padB = 28;
  const H = padT + items.length * rowH + padB;
  const innerW = W - padL - padR;

  const grid = [0, 0.25, 0.5, 0.75, 1.0].map((v) => {
    const x = padL + v * innerW;
    return `
      <line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#e2ddd3" stroke-dasharray="${v === 0 ? "" : "3 3"}"/>
      <text x="${x}" y="${H - 10}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#6e6c66">${v.toFixed(2)}</text>`;
  }).join("");

  const rows = items.map((it, idx) => {
    const y = padT + idx * rowH + rowH / 2;
    const p1 = it.p4_summary.pass1_composite;
    const best = it.p4_summary.best_composite;
    const x1 = padL + p1 * innerW;
    const x2 = padL + best * innerW;
    const col = !it.p4_summary.best_ok ? "#b91c1c" : (it.p4_summary.improved ? "#0f766e" : "#4338ca");
    const tag = it.p4_summary.best_ok ? `try#${it.p4_summary.best_try}` : "fail";
    const lbl = SHORT_NAMES[it.id] || it.name;
    return `
      <g class="db-row" data-idx="${idx}" style="cursor:pointer">
        <rect x="0" y="${y - 11}" width="${W}" height="22" fill="transparent"/>
        <text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-family="IBM Plex Sans Thai, Inter, sans-serif" font-size="11" font-weight="500" fill="#18181b">${lbl}</text>
        <line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="${col}" stroke-width="2.6" stroke-linecap="round"/>
        <circle cx="${x1}" cy="${y}" r="4" fill="#ffffff" stroke="#78716c" stroke-width="1.8"/>
        <circle cx="${x2}" cy="${y}" r="5" fill="${col}"/>
        <text x="${Math.max(x1, x2) + 9}" y="${y + 3.5}" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600" fill="${col}">${tag}</text>
      </g>`;
  }).join("");

  box.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${grid}${rows}</svg>`;
  box.querySelectorAll(".db-row").forEach((el) => {
    const it = items[Number(el.getAttribute("data-idx"))];
    const p = it.p4_summary;
    el.addEventListener("mousemove", (ev) => {
      showTip(
        tip,
        box.parentElement,
        ev.clientX,
        ev.clientY,
        `<strong>${it.name}</strong><br>Pass 1 Composite: ${p.pass1_composite.toFixed(2)} -> Best: ${p.best_composite.toFixed(2)}<br>Status: ${p.best_ok ? `PASS (Try #${p.best_try})` : "FAIL"}`
      );
    });
    el.addEventListener("mouseleave", () => hideTip(tip));
  });
}

export function initPhase2LossChart(data) {
  const box = document.getElementById("chart-p2-loss");
  const tip = document.getElementById("tip-p2-loss");
  const curves = data.phase2.loss_curves;
  const SERIES = [
    { key: "rslora", label: "rsLoRA (0.4485 · Winner)", color: "#0f766e", width: 2.8 },
    { key: "lora",   label: "LoRA BF16 (0.5214)", color: "#4338ca", width: 2.1 },
    { key: "qlora",  label: "QLoRA 4-bit NF4 (0.5279)", color: "#d97706", width: 2.1 },
  ];

  const W = 560, H = 285, padL = 46, padR = 20, padT = 24, padB = 38;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const maxStep = 150, minY = 0.35, maxY = 1.30;
  const sx = (s) => padL + (s / maxStep) * innerW;
  const sy = (v) => padT + innerH * (1 - (v - minY) / (maxY - minY));

  const yTicks = [0.4, 0.6, 0.8, 1.0, 1.2];
  const grid = yTicks.map((v) => `
    <line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" stroke="#e2ddd3" stroke-dasharray="3 3"/>
    <text x="${padL - 8}" y="${sy(v) + 3.5}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#6e6c66">${v.toFixed(1)}</text>
  `).join("") + [0, 30, 60, 90, 120, 150].map((st) => `
    <text x="${sx(st)}" y="${H - 12}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#6e6c66">step ${st}</text>
  `).join("");

  const paths = SERIES.map((sr) => {
    const pts = curves[sr.key] || [];
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.step)} ${sy(p.loss)}`).join(" ");
    const last = pts[pts.length - 1];
    return `
      <path d="${d}" fill="none" stroke="${sr.color}" stroke-width="${sr.width}" stroke-linecap="round" stroke-linejoin="round"/>
      ${last ? `<circle cx="${sx(last.step)}" cy="${sy(last.loss)}" r="4" fill="${sr.color}"/>` : ""}`;
  }).join("");

  // DoRA NaN honest marker
  const doraBadge = `
    <rect x="${padL + 10}" y="${padT + 4}" width="218" height="22" rx="4" fill="#fee2e2" stroke="#fecaca"/>
    <text x="${padL + 18}" y="${padT + 18.5}" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#b91c1c">DoRA BF16: NaN (0/150 steps diverged)</text>`;

  // Hover hit bands per logged step
  const steps = curves.rslora.map((p) => p.step);
  const hits = steps.map((st, idx) => `
    <rect class="p2-hit" data-idx="${idx}" x="${sx(st) - 12}" y="${padT}" width="24" height="${innerH}" fill="transparent" style="cursor:crosshair"/>
  `).join("");

  box.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${grid}${paths}${doraBadge}<line id="p2-cross" x1="0" y1="${padT}" x2="0" y2="${padT + innerH}" stroke="#18181b" stroke-dasharray="2 2" opacity="0"/>${hits}</svg>`;
  const cross = box.querySelector("#p2-cross");

  box.querySelectorAll(".p2-hit").forEach((el) => {
    const idx = Number(el.getAttribute("data-idx"));
    el.addEventListener("mousemove", (ev) => {
      const r = curves.rslora[idx];
      const l = curves.lora[idx];
      const q = curves.qlora[idx];
      cross.setAttribute("x1", sx(r.step));
      cross.setAttribute("x2", sx(r.step));
      cross.setAttribute("opacity", "0.45");
      showTip(
        tip,
        box.parentElement,
        ev.clientX,
        ev.clientY,
        `<strong>Optimizer Step ${r.step}</strong><br>rsLoRA: ${r.loss.toFixed(4)}<br>LoRA: ${l.loss.toFixed(4)}<br>QLoRA: ${q.loss.toFixed(4)}`
      );
    });
    el.addEventListener("mouseleave", () => {
      cross.setAttribute("opacity", "0");
      hideTip(tip);
    });
  });
}

export function initPhase3GrpoChart(data) {
  const box = document.getElementById("chart-p3-grpo");
  const tip = document.getElementById("tip-p3-grpo");
  const curve = data.phase3.rl_curve;

  const W = 580, H = 290, padL = 46, padR = 44, padT = 24, padB = 38;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const sx = (st) => padL + ((st - 1) / 49) * innerW;
  const syR = (r) => padT + innerH * (1 - r);
  const syKL = (kl) => padT + innerH * (1 - Math.min(kl / 0.35, 1));

  const grid = [0, 0.25, 0.5, 0.75, 1.0].map((v) => `
    <line x1="${padL}" y1="${syR(v)}" x2="${W - padR}" y2="${syR(v)}" stroke="#e2ddd3" stroke-dasharray="${v === 0 ? "" : "3 3"}"/>
    <text x="${padL - 8}" y="${syR(v) + 3.5}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#6e6c66">${v.toFixed(2)}</text>
  `).join("") + [1, 10, 20, 30, 40, 50].map((st) => `
    <text x="${sx(st)}" y="${H - 12}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#6e6c66">step ${st}</text>
  `).join("");

  // SFT Val baseline reference line (0.170)
  const sftRef = `
    <line x1="${padL}" y1="${syR(0.17)}" x2="${W - padR}" y2="${syR(0.17)}" stroke="#4338ca" stroke-width="1.5" stroke-dasharray="5 4"/>
    <text x="${W - padR - 4}" y="${syR(0.17) - 5}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" font-weight="600" fill="#4338ca">SFT Val Baseline (0.170)</text>`;

  const rawD = curve.map((c, i) => `${i === 0 ? "M" : "L"} ${sx(c.step)} ${syR(c.mean_reward)}`).join(" ");
  const maD = curve.map((c, i) => `${i === 0 ? "M" : "L"} ${sx(c.step)} ${syR(c.ma10_reward)}`).join(" ");
  const klD = curve.map((c, i) => `${i === 0 ? "M" : "L"} ${sx(c.step)} ${syKL(c.kl_div)}`).join(" ");

  const skippedDots = curve
    .filter((c) => !c.updated)
    .map((c) => `<circle cx="${sx(c.step)}" cy="${syR(c.ma10_reward)}" r="3.8" fill="#fef3c7" stroke="#b45309" stroke-width="1.6"/>`)
    .join("");

  const hits = curve.map((c, i) => `
    <rect class="p3-hit" data-idx="${i}" x="${sx(c.step) - 5.5}" y="${padT}" width="11" height="${innerH}" fill="transparent" style="cursor:crosshair"/>
  `).join("");

  box.innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}">
      ${grid}
      ${sftRef}
      <path d="${rawD}" fill="none" stroke="#0f766e" stroke-opacity="0.26" stroke-width="1.4"/>
      <path d="${klD}" fill="none" stroke="#0284c7" stroke-opacity="0.72" stroke-width="1.6" stroke-dasharray="4 3"/>
      <path d="${maD}" fill="none" stroke="#0f766e" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      ${skippedDots}
      <line id="p3-cross" x1="0" y1="${padT}" x2="0" y2="${padT + innerH}" stroke="#18181b" stroke-dasharray="2 2" opacity="0"/>
      ${hits}
    </svg>`;

  const cross = box.querySelector("#p3-cross");
  box.querySelectorAll(".p3-hit").forEach((el) => {
    const c = curve[Number(el.getAttribute("data-idx"))];
    el.addEventListener("mousemove", (ev) => {
      cross.setAttribute("x1", sx(c.step));
      cross.setAttribute("x2", sx(c.step));
      cross.setAttribute("opacity", "0.45");
      showTip(
        tip,
        box.parentElement,
        ev.clientX,
        ev.clientY,
        `<strong>GRPO Step ${c.step}/50</strong> · ${c.prompt_id.replace("simready-", "")}<br>Reward: ${c.mean_reward.toFixed(3)} · MA10: <strong>${c.ma10_reward.toFixed(3)}</strong><br>GLB Pass (G=4): ${(c.glb_pass_rate * 100).toFixed(0)}% · KL: ${c.kl_div.toFixed(4)} ${c.updated ? "" : "(zero-var skipped)"}`
      );
    });
    el.addEventListener("mouseleave", () => {
      cross.setAttribute("opacity", "0");
      hideTip(tip);
    });
  });
}
