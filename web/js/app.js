// Main orchestrator for Pocket3D Phase 5 Interactive Showcase

import { applyLanguage } from "./i18n.js";
import { initLiveStudio } from "./live_studio.js";
import { initStatechart } from "./statechart.js";
import { initComparator3D } from "./viewer3d.js";
import {
  renderHeroSpark,
  initProgressionChart,
  renderDumbbellChart,
  initPhase2LossChart,
  initPhase3GrpoChart,
} from "./charts.js";

let currentLang = "en";
let globalData = null;
let liveController = null;
let scController = null;
let cmpController = null;

function getLang() {
  return currentLang;
}

function openLightbox(imgSrc, caption) {
  const lb = document.getElementById("lightbox");
  document.getElementById("lightbox-img").src = imgSrc;
  document.getElementById("lightbox-title").textContent = caption || "";
  lb.classList.add("open");
}

function closeLightbox() {
  document.getElementById("lightbox").classList.remove("open");
}

function renderPhase2Table(data) {
  const tbody = document.getElementById("tbl-p2-body");
  const abl = data.phase2.ablations;
  const LABELS = {
    base_untuned: "Untuned Base (BF16)",
    lora: "LoRA (5-gram guard)",
    lora_greedy_archived: "LoRA (Greedy · First .glb)",
    qlora: "QLoRA (4-bit NF4)",
    dora: "DoRA (use_dora BF16)",
    rslora: "rsLoRA (alpha / sqrt(r))",
  };
  tbody.innerHTML = abl
    .map((r) => {
      const isFail = r.variant === "dora";
      const isWin = r.variant === "rslora";
      const cls = isFail ? "fail-row" : (isWin ? "highlight-row" : "");
      const lossStr = r.final_loss != null ? r.final_loss.toFixed(4) : (isFail ? "NaN (0/150)" : "—");
      const timeStr = r.train_seconds > 0 ? `${(r.train_seconds / 60).toFixed(1)}m` : "—";
      return `
        <tr class="${cls}">
          <td><strong>${LABELS[r.variant] || r.variant}</strong></td>
          <td class="num">${r.peak_vram_gib.toFixed(2)} GiB</td>
          <td class="num">${timeStr}</td>
          <td class="num">${lossStr}</td>
          <td class="num">${(r.simready_10.syntax_pass_rate * 100).toFixed(0)}%</td>
          <td class="num">${(r.simready_10.glb_build_pass_rate * 100).toFixed(0)}%</td>
          <td class="num">${r.overall_20.mean_gen_sec.toFixed(1)}s</td>
        </tr>`;
    })
    .join("");
}

function renderRetentionTable(data) {
  const tbody = document.getElementById("tbl-retention-body");
  tbody.innerHTML = data.phase3.retention_audit
    .map((r) => {
      const isCaught = r.verdict.includes("Caught");
      const isBorder = r.verdict.includes("Borderline");
      const tone = isCaught ? "danger" : (isBorder ? "warn" : "emerald");
      return `
        <tr class="${isCaught ? "fail-row" : ""}">
          <td><strong>${r.sample}</strong></td>
          <td class="num">${r.vis_sim_grpo.toFixed(3)}</td>
          <td class="num">${r.vis_sim_base.toFixed(3)}</td>
          <td class="num">${r.jev_acc_grpo.toFixed(3)}</td>
          <td class="num">${r.jev_prx_grpo.toFixed(3)}</td>
          <td><span class="tag tag-${tone}">${r.verdict}</span></td>
        </tr>`;
    })
    .join("");
}

function renderPhase4Table(data) {
  const tbody = document.getElementById("tbl-p4-body");
  tbody.innerHTML = data.gallery
    .map((g) => {
      const p = g.p4_summary;
      const bestAtt = (p.attempts || [])[p.best_try - 1] || {};
      const v = bestAtt.verify || {};
      const c = bestAtt.critic || {};
      const statusTag = p.best_ok
        ? `<span class="tag tag-${p.early_exited ? "indigo" : "emerald"}">${p.early_exited ? "Early Exit #1" : `PASS #${p.best_try}`}</span>`
        : `<span class="tag tag-danger">FAIL</span>`;
      return `
        <tr class="${p.improved && p.best_ok ? "highlight-row" : (!p.best_ok ? "fail-row" : "")}">
          <td><strong>${g.name}</strong></td>
          <td>${statusTag}</td>
          <td class="num">${p.pass1_composite.toFixed(2)} -> <strong>${p.best_composite.toFixed(2)}</strong></td>
          <td class="num">${v.mesh_count ?? 0} / ${(v.faces ?? 0).toLocaleString()}</td>
          <td class="num">${c.visual_sim_256d != null ? c.visual_sim_256d.toFixed(3) : "—"}</td>
          <td class="num">${c.p_accurate_multipart != null ? c.p_accurate_multipart.toFixed(3) : "—"}</td>
          <td class="mono" style="font-size:11.5px;color:var(--ink-secondary)">${(bestAtt.strategy || "—").replace(/_/g, " ")}</td>
        </tr>`;
    })
    .join("");
}

function renderFiguresGrid(data) {
  const grid = document.getElementById("figures-grid");
  const TITLES = {
    phase4_progression_across_phases: "Phase 4 · Full 4-Phase Progression (0% -> 80%)",
    phase4_visual_critic_and_loop: "Phase 4 · Self-Correction & WePM E+J Visual Critic",
    phase3_grpo_reward_curve: "Phase 3 · GRPO-RLVR Reward & On-Policy GLB Curve",
    phase3_sft_vs_grpo_eval: "Phase 3 · SFT Baseline vs GRPO-RLVR Held-Out Eval",
    phase3_kl_and_hacking_monitor: "Phase 3 · Schulman k3 KL Stability & Hacking Monitor",
    phase2_loss_curves: "Phase 2 · Fair 4-Way LoRA Loss Curves (rsLoRA Wins)",
    phase2_ablation_comparison: "Phase 2 · LoRA vs QLoRA vs DoRA vs rsLoRA Eval",
    phase2_vram_speed_tradeoff: "Phase 2 · Peak VRAM vs Loss & Decoding Latency",
    phase1_rag_retrieval: "Phase 1 · Local 3D Asset RAG (256-d vs 2048-d MRL)",
    phase1_baseline_eval: "Phase 1 · Untuned Base Zero-Shot vs 1-Shot RAG",
  };
  const order = Object.keys(TITLES);
  grid.innerHTML = order
    .filter((k) => data.figures[k])
    .map(
      (k) => `
      <div class="fig-card" data-fig="${data.figures[k]}" data-cap="${TITLES[k]}">
        <img src="${data.figures[k]}" alt="${TITLES[k]}" loading="lazy"/>
        <div class="fig-caption">${TITLES[k]}</div>
      </div>`
    )
    .join("");

  grid.querySelectorAll(".fig-card").forEach((el) => {
    el.addEventListener("click", () => {
      openLightbox(el.getAttribute("data-fig"), el.getAttribute("data-cap"));
    });
  });
}

function renderFailures(data) {
  const lang = getLang();
  const grid = document.getElementById("failure-grid");
  const lblSym = lang === "th" ? "อาการที่พบ" : "Symptom";
  const lblCause = lang === "th" ? "สาเหตุต้นตอ" : "Root Cause";
  const lblFix = lang === "th" ? "วิธีแก้ & ผลลัพธ์" : "Resolution";

  grid.innerHTML = data.honest_failures
    .map((f) => {
      const cls = f.id === "F05" ? "is-breakthrough" : (f.id === "F02" ? "is-critical" : "");
      const tagTone = f.id === "F05" ? "teal" : (f.id === "F02" ? "danger" : "warn");
      return `
        <article class="failure-card ${cls}">
          <div class="failure-head">
            <h3 class="failure-title">${lang === "th" ? f.title_th : f.title_en}</h3>
            <span class="tag tag-${tagTone}">${f.id} · ${f.phase}</span>
          </div>
          <dl class="failure-dl">
            <dt>${lblSym}</dt><dd>${lang === "th" ? f.symptom_th : f.symptom_en}</dd>
            <dt>${lblCause}</dt><dd>${lang === "th" ? f.root_cause_th : f.root_cause_en}</dd>
            <dt>${lblFix}</dt><dd>${lang === "th" ? f.fix_th : f.fix_en}</dd>
          </dl>
        </article>`;
    })
    .join("");
}

function initTabs() {
  const btns = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  btns.forEach((b) => {
    b.addEventListener("click", () => {
      const target = b.getAttribute("data-tab");
      btns.forEach((x) => x.classList.toggle("active", x === b));
      panels.forEach((p) => p.classList.toggle("active", p.id === target));
    });
  });
}

function initLangSwitch() {
  document.querySelectorAll(".lang-btn").forEach((b) => {
    b.addEventListener("click", () => {
      currentLang = b.getAttribute("data-lang");
      document.querySelectorAll(".lang-btn").forEach((x) => x.classList.toggle("active", x === b));
      applyLanguage(currentLang);
      if (globalData) renderFailures(globalData);
      if (liveController) liveController.refreshLanguage();
      if (scController) scController.refreshLanguage();
      if (cmpController) cmpController.refreshLanguage();
    });
  });
}

async function boot() {
  const res = await fetch("./data/showcase_data.json");
  globalData = await res.json();

  renderHeroSpark(document.getElementById("hero-spark"), globalData.progression_simready10);
  liveController = initLiveStudio(getLang, openLightbox);
  scController = initStatechart(globalData, getLang, openLightbox);
  cmpController = initComparator3D(globalData, getLang, openLightbox);

  initProgressionChart(globalData);
  renderDumbbellChart(globalData);
  renderPhase4Table(globalData);

  initPhase2LossChart(globalData);
  renderPhase2Table(globalData);

  initPhase3GrpoChart(globalData);
  renderRetentionTable(globalData);

  renderFiguresGrid(globalData);
  renderFailures(globalData);

  initTabs();
  initLangSwitch();
  applyLanguage(currentLang);

  // Lightbox dismissal
  document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
  document.getElementById("lightbox").addEventListener("click", (e) => {
    if (e.target.id === "lightbox") closeLightbox();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });
}

boot().catch((err) => {
  console.error("Pocket3D Showcase boot error:", err);
});
