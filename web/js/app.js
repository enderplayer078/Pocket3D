// Main orchestrator for Pocket3D Showcase v10 (Phases 1–23 · E01–E23)

import { applyLanguage } from "./i18n.js";
import { initLiveStudio } from "./live_studio.js";
import { initStatechart } from "./statechart.js";
import { initComparator3D } from "./viewer3d.js";
import {
  renderHeroSpark,
  renderV5MatchedChart,
  renderV5LossChart,
  renderPhase7ShootoutChart,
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

function renderV5QuantTable(data) {
  const tbody = document.getElementById("tbl-v5-quant-body");
  if (!tbody || !data.phase10_v5?.quantization_discovery) return;
  tbody.innerHTML = data.phase10_v5.quantization_discovery
    .map((q) => {
      const isWin = q.status === "winner";
      const pctBar = Math.min(100, q.signal_loss_pct / 2.2);
      const fill = isWin ? "#0f766e" : "#b91c1c";
      const badge = isWin
        ? `<span class="tag tag-emerald">${q.signal_loss_pct === 0 ? "0.0% Exact!" : "14x Cleaner"}</span>`
        : `<span class="tag tag-danger">${q.signal_loss_pct.toFixed(1)}% Erased</span>`;
      return `
        <tr class="${isWin ? "highlight-row" : "fail-row"}">
          <td><strong>${q.model}</strong></td>
          <td>${q.mode}</td>
          <td class="num">${q.mean_delta.toFixed(6)}</td>
          <td class="num">${q.quant_err.toFixed(6)}</td>
          <td>
            <div class="quant-bar-wrap">
              <div class="quant-bar-track"><div class="quant-bar-fill" style="width:${Math.max(2, pctBar)}%;background:${fill}"></div></div>
              <span class="mono" style="font-size:11.5px;font-weight:700;color:${fill}">${q.err_to_delta.toFixed(3)}x</span>
            </div>
          </td>
          <td class="num">${q.peak_ram_gib.toFixed(2)} GiB</td>
          <td>${badge}</td>
        </tr>`;
    })
    .join("");
}

function renderV5BenchmarkTable(data) {
  const tbody = document.getElementById("tbl-v5-bench-body");
  if (!tbody || !data.phase10_v5) return;

  const PRETTY = {
    ultraball_v5: ["Ultra Ball (2D Image)", "Matched-5", "Connected H-crown 10/10 (colors 1-click swap)"],
    pokeball_v5: ["Pokéball (2D Icon)", "Matched-5", "0/6 fail -> 10/10 studio-grade match"],
    retro_camera_v5: ["Retro Leica Camera (TH)", "Matched-5", "10/10 Leica rangefinder proportions"],
    desk_lamp_v5: ["Architect Desk Lamp (TH)", "Matched-5", "Fixed 52.5mm floating donut -> 0.0mm gooseneck"],
    headphones_v5: ["Over-Ear Headphones (TH)", "Matched-5", "Honest fail: pk.leather_arch SFT loop (P11 GRPO)"],
    ood_vintage_teapot: ["Vintage Teapot (TH)", "Unseen OOD-5", "True zero-shot generalization (gold spout/lid/handle)"],
    ood_trophy_cup: ["Trophy Cup (TH)", "Unseen OOD-5", "Partial zero-shot (pedestal + bowl + twin handles)"],
    ood_studio_mic: ["Studio Condenser Mic (TH)", "Unseen OOD-5", "Partial zero-shot (base + brass stand + mic body)"],
    ood_space_rocket: ["Space Rocket (TH)", "Unseen OOD-5", "Honest far-OOD collapse toward camera block"],
    ood_simready_hammer: ["SimReady Hammer (2D Img)", "Unseen OOD-5", "Honest fail: 107.4mm detached claws (caught!)"],
  };

  const matchedRows = (data.phase10_v5.matched_5 || []).map((r) => {
    const [label, suite, verdict] = PRETTY[r.item_id] || [r.item_id, "Matched-5", ""];
    const ok = r.v5_ok;
    const cls = !ok ? "fail-row" : (r.v5_composite >= 0.999 ? "highlight-row" : "");
    return `
      <tr class="${cls}">
        <td><strong>${label}</strong></td>
        <td><span class="tag tag-teal">${suite}</span></td>
        <td class="num">${r.untuned_composite.toFixed(2)} &rarr; <strong>${r.v5_composite.toFixed(2)}</strong></td>
        <td class="num">${ok ? `<span class="tag tag-emerald">${r.v5_gap_mm.toFixed(1)} mm</span>` : `<span class="tag tag-danger">FAIL</span>`}</td>
        <td class="num">${r.v5_meshes} / ${r.v5_faces.toLocaleString()}</td>
        <td class="num">${r.v5_vis_sim != null ? r.v5_vis_sim.toFixed(3) : "—"}</td>
        <td class="num">${r.v5_peak_gib.toFixed(2)}G / ${r.v5_seconds.toFixed(0)}s</td>
        <td style="font-size:12.2px;color:var(--ink-secondary)">${verdict}</td>
      </tr>`;
  });

  const oodRows = (data.phase10_v5.unseen_ood_5 || []).map((r) => {
    const [label, suite, verdict] = PRETTY[r.item_id] || [r.item_id, "Unseen OOD-5", ""];
    const connBadge = r.connected_ok
      ? `<span class="tag tag-emerald">${r.max_part_gap_mm.toFixed(1)} mm</span>`
      : `<span class="tag tag-danger">${r.max_part_gap_mm.toFixed(1)} mm</span>`;
    const cls = !r.connected_ok ? "fail-row" : (r.composite >= 0.90 ? "highlight-row" : "");
    return `
      <tr class="${cls}">
        <td><strong>${label}</strong></td>
        <td><span class="tag tag-indigo">${suite}</span></td>
        <td class="num">Zero-Shot &rarr; <strong>${r.composite.toFixed(2)}</strong></td>
        <td class="num">${connBadge}</td>
        <td class="num">${r.meshes} / ${r.faces.toLocaleString()}</td>
        <td class="num">${r.vis_sim != null ? r.vis_sim.toFixed(3) : "—"}</td>
        <td class="num">${r.peak_gib.toFixed(2)}G / ${r.seconds.toFixed(0)}s</td>
        <td style="font-size:12.2px;color:var(--ink-secondary)">${verdict}</td>
      </tr>`;
  });

  tbody.innerHTML = [...matchedRows, ...oodRows].join("");
}

function renderV5AuditGrids(data) {
  const wrap = document.getElementById("v5-audit-strip");
  if (!wrap || !data.figures) return;
  const cards = [
    {
      key: "e07_matched5_grid",
      title: "E07 Suite 1 · Matched-5 Track A v5 Visual Audit (4/5 at C=1.000 · 0.0mm Gap)",
      badge: "Click to Zoom",
    },
    {
      key: "e07_unseen_ood5_grid",
      title: "E07 Suite 2 · Strictly Held-Out Zero-Shot Unseen OOD-5 (Teapot C=0.944!)",
      badge: "Honest OOD Audit",
    },
  ].filter((c) => data.figures[c.key]);

  wrap.innerHTML = cards
    .map(
      (c) => `
      <div class="v5-audit-card" data-fig="${data.figures[c.key]}" data-cap="${c.title}">
        <img src="${data.figures[c.key]}" alt="${c.title}" loading="lazy"/>
        <div class="v5-audit-cap">
          <strong>${c.title}</strong>
          <span class="tag tag-teal">${c.badge}</span>
        </div>
      </div>`
    )
    .join("");
  wrap.querySelectorAll(".v5-audit-card").forEach((el) => {
    el.addEventListener("click", () => openLightbox(el.getAttribute("data-fig"), el.getAttribute("data-cap")));
  });
}

function renderPhase7CrossTable(data) {
  const tbody = document.getElementById("tbl-p7-cross-body");
  const s10 = data.phase7?.approach_b_and_cross_paradigm?.summary_simready10;
  if (!tbody || !s10) return;
  const rows = [
    ["WePM-4B-SFT Closed-Loop (Code-to-3D)", "Code-to-3D (sand3d)", s10.wepm4b_sft_cl, "highlight-row"],
    ["WePM-4B-v2 GRPO Closed-Loop (Code-to-3D)", "Code-to-3D (sand3d)", s10.wepm4b_v2_cl, ""],
    ["TripoSR (MPS mc=256 · Vertex Color)", "Feed-Forward LRM Mesh", s10.triposr, ""],
    ["Hunyuan3D-2mini-turbo (5-Step FlashVDM)", "Flow DiT Clay Mesh", s10.hunyuan3d, "highlight-row"],
  ];
  tbody.innerHTML = rows
    .map(
      ([name, paradigm, r, cls]) => `
      <tr class="${cls}">
        <td><strong>${name}</strong></td>
        <td style="font-size:12.5px;color:var(--ink-secondary)">${paradigm}</td>
        <td class="num"><strong>${(r.pass_rate * 100).toFixed(0)}%</strong> (${r.pass_count}/10)</td>
        <td class="num">${r.mean_visual_sim_256d.toFixed(3)}</td>
        <td class="num">${r.mean_jev_p_acc.toFixed(3)}</td>
        <td class="num"><strong>${r.mean_composite.toFixed(3)}</strong></td>
        <td class="num">${r.mean_latency_s.toFixed(1)}s</td>
        <td class="num">${r.peak_memory_gib.toFixed(2)} GiB</td>
        <td class="num">${r.mean_glb_kb.toFixed(0)} KB</td>
        <td class="num"><strong>${r.mean_parametric_sliders.toFixed(1)}</strong></td>
      </tr>`
    )
    .join("");
}

function renderPhase6Table(data) {
  const tbody = document.getElementById("tbl-p6-body");
  const p6 = data.phase6;
  if (!tbody || !p6) return;
  const rows = [
    {
      name: "WePM-4B Base (Untuned · Local M4 CL)",
      split: "SimReady-10 (Local)",
      pass: `${(p6.local_4b_base_closed_loop.summary.closed_loop_glb_pass_rate * 100).toFixed(0)}% (2/10)`,
      vis: p6.local_4b_base_closed_loop.summary.mean_visual_sim_built.toFixed(3),
      jev: p6.local_4b_base_closed_loop.summary.mean_jev_accurate_built.toFixed(3),
      comp: p6.local_4b_base_closed_loop.summary.closed_loop_mean_composite.toFixed(3),
      ram: `${p6.local_4b_base_closed_loop.peak_memory_gib.toFixed(2)} GiB`,
      note: "0% Pass@1 -> 20% CL baseline",
      cls: "fail-row",
    },
    {
      name: "WePM-4B-SFT (rsLoRA r=32 · Cloud A100 Pass@1)",
      split: "Overall-26 (Cloud)",
      pass: `${(p6.cloud_sft_v2_4b_rslora.eval.overall.glb_build_pass_rate * 100).toFixed(1)}% (20/26)`,
      vis: p6.cloud_sft_v2_4b_rslora.eval.simready_10.mean_visual_sim_built.toFixed(3),
      jev: p6.cloud_sft_v2_4b_rslora.eval.simready_10.mean_jev_acc_built.toFixed(3),
      comp: "—",
      ram: `${p6.cloud_sft_v2_4b_rslora.peak_vram_gib.toFixed(2)} GiB`,
      note: "CAD-10 90% · Sharpest multi-part shape (475 tok)",
      cls: "",
    },
    {
      name: "WePM-4B-GRPO-v2 (480 Cycles Rollouts · Cloud Pass@1)",
      split: "Overall-26 (Cloud)",
      pass: `${(p6.cloud_grpo_v2_4b_visual.eval.overall.glb_build_pass_rate * 100).toFixed(1)}% (23/26)`,
      vis: p6.cloud_grpo_v2_4b_visual.eval.simready_10.mean_visual_sim_built.toFixed(3),
      jev: p6.cloud_grpo_v2_4b_visual.eval.simready_10.mean_jev_acc_built.toFixed(3),
      comp: "—",
      ram: `${p6.cloud_grpo_v2_4b_visual.peak_vram_gib.toFixed(2)} GiB`,
      note: "SimReady-10 90% Pass@1 · 2nd-order conservative collapse (-28% tok)",
      cls: "",
    },
    {
      name: "WePM-4B-SFT + Local M4 Closed-Loop (Champion!)",
      split: "SimReady-10 (Local)",
      pass: "100% (10/10)",
      vis: p6.local_4b_sft_closed_loop.summary.mean_visual_sim_built.toFixed(3),
      jev: p6.local_4b_sft_closed_loop.summary.mean_jev_accurate_built.toFixed(3),
      comp: p6.local_4b_sft_closed_loop.summary.closed_loop_mean_composite.toFixed(3),
      ram: `${p6.local_4b_sft_closed_loop.peak_memory_gib.toFixed(2)} GiB`,
      note: "10/10 early exits, 91.7s avg, 0 proxy flags — beat GRPO on every metric!",
      cls: "highlight-row",
    },
    {
      name: "WePM-4B-GRPO-v2 + Local M4 Closed-Loop",
      split: "SimReady-10 (Local)",
      pass: "100% (10/10)",
      vis: p6.local_4b_grpo_closed_loop.summary.mean_visual_sim_built.toFixed(3),
      jev: p6.local_4b_grpo_closed_loop.summary.mean_jev_accurate_built.toFixed(3),
      comp: p6.local_4b_grpo_closed_loop.summary.closed_loop_mean_composite.toFixed(3),
      ram: `${p6.local_4b_grpo_closed_loop.peak_memory_gib.toFixed(2)} GiB`,
      note: "90% Pass@1 -> 100% CL, lower detail (416 avg faces vs 9,694 for SFT)",
      cls: "",
    },
  ];
  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr class="${r.cls}">
        <td><strong>${r.name}</strong></td>
        <td style="font-size:12px;color:var(--ink-secondary)">${r.split}</td>
        <td class="num"><strong>${r.pass}</strong></td>
        <td class="num">${r.vis}</td>
        <td class="num">${r.jev}</td>
        <td class="num"><strong>${r.comp}</strong></td>
        <td class="num">${r.ram}</td>
        <td style="font-size:12.2px;color:var(--ink-secondary)">${r.note}</td>
      </tr>`
    )
    .join("");
}

function renderPhase2Table(data) {
  const tbody = document.getElementById("tbl-p2-body");
  if (!tbody) return;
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
  if (!tbody) return;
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
  const items = data.simready_gallery || data.gallery.filter((g) => g.category === "simready10");
  if (!tbody || !items) return;
  tbody.innerHTML = items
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
          <td class="num">${p.pass1_composite.toFixed(2)} &rarr; <strong>${p.best_composite.toFixed(2)}</strong></td>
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
  if (!grid) return;
  const EXTRA_FIGS = {
    e33_pbr_v2_cycles_agx_master: ["./assets/figures/e33_pbr_v2_cycles_agx_master.png", "E33 True 3D PBR v2 Cycles AgX Master · [0.00 Colab U] Full-Scene Winding-Invariant 3D AO + Curvature + Marigold-Normals RNM + glTF occlusionTexture (0/4→4/4), −46.4% Open Holes Sealed, 4/4 NIM 120B Wins, Honest F27 & F28"],
    e34_bestofn_and_360_repaint_master: ["./assets/figures/e34_bestofn_and_360_repaint_master.png", "E34 Best-of-3 Judge, 3-Way Backbone Auto-Selector & 360° Repaint · [0.00 Colab U] 3/3 (100%) Oracle Backbone Match (Vespa→TRELLIS, PCB/Robot→TripoSG), Best-of-3 2D (+0.0554 PCB), 360° Repaint 3/3 Gate PASS & Front MAE 0.42–0.75/255"],
    e30_e32_v12_nvidia_nim_suite: ["./assets/figures/e30_e32_v12_nvidia_nim_suite.png", "E30–E32 Pocket3D v12 NVIDIA NIM Frontier Suite · [0.00 Colab Units · 197.60 U Preserved] E30 8/8 (100%) Blind A/B & SigLIP ρ=0.7724 (F26), E31 Local 4B Beats 7.5×–30× Cloud & 25,600× Faster Thai ASR (F25), & E32 Opt-In NIM Architecture + Secret Gate"],
    e30_blind_judge_correlation: ["./assets/figures/e30_blind_judge_correlation.png", "E30 Strict-Blind 3-Tier VLM Judge · [0.00 Colab Units · 19 Singles + 8 A/B Pairs] 8/8 (100%) Randomized A/B Alignment (seed=42), Frozen SigLIP-224 Spearman ρ=0.7724, & Honest F26 NIM Vision 503 + −0.914 pt Stricter Bias"],
    e31_local_vs_cloud_pareto: ["./assets/figures/e31_local_vs_cloud_pareto.png", "E31 Local M4 ($0 Offline) vs NVIDIA NIM Cloud Frontier Pareto · [156 NIM Calls · 0.00 Colab U] WePM-4B-WiSE25 (0.8757) beats 7.5× Cloud 30B (0.8364), WiSE45 Recolor (0.9542) beats 30× Cloud 120B (0.9299), & Local E21b Thai ASR (4.17% CER @ 0.037ms) crushes Cloud 30B (9.29% @ 948ms)"],
    e28_e29_v115_cloud_frontier_suite: ["./assets/figures/e28_e29_v115_cloud_frontier_suite.png", "E28–E29 Pocket3D v11.5 Cloud Frontier Suite · [2.40 Total Colab Units · Active=0] TRELLIS 1.2B (8/8 PASS · 3/3 Hybrid PBR), BPT 8K Artist Retopo (3/4 · −85% to −99%) & UniRig Neural Skeletons (4/4 · Zero-Code Hot-Swap)"],
    e28_hybrid_cloud_geom_local_pbr_cycles_agx: ["./assets/figures/e28_hybrid_cloud_geom_local_pbr_cycles_agx.png", "E28 Hybrid Proof · [0 Extra Colab Units · Cycles AgX] Colab TRELLIS 1.2B 360° Geometry Upgraded Locally via E16 SAM2 + E19 Delight PBR (Vespa 4p/12img, PCB 4p/12img, Box 2p/6img · 3/3 Strict PBR PASS)"],
    e28_colab_trellis_vs_local_m4_cycles_agx_master: ["./assets/figures/e28_colab_trellis_vs_local_m4_cycles_agx_master.png", "E28 8-Object Head-to-Head · [0.97 Colab Units · Cycles AgX] Local M4 Pocket3D vs Colab T4 MIT TRELLIS-image-large 1.2B (6/8 Cloud wins, 1 mixed, 1 Local M4 win)"],
    e29_bpt_unirig_master_cycles_agx: ["./assets/figures/e29_bpt_unirig_master_cycles_agx.png", "E29 Master · [1.43 Colab Units · Cycles AgX] Colab MIT BPT 8K Artist Retopology (Robot 2,422f, Box 708f, Umbrella 656f) & MIT UniRig Neural Skeletons (4/4) vs Local M4 E24/E22"],
    e24_e27_v11_frontier_suite: ["./assets/figures/e24_e27_v11_frontier_suite.png", "E24–E27 Pocket3D v11 Frontier Suite · [0 Colab Units · M4 16 GB · Cycles AgX] 6K Baked Retopo (−89.1%, 0 Defects), Hero Room Fusion (3/3), 200-Run Noise ASR + 3-Turn Voice & Exploded/SLERP Pack"],
    e24_retopo_and_triposg_pbr_master: ["./assets/figures/e24_retopo_and_triposg_pbr_master.png", "E24 Game-Ready 6K Retopo & TripoSG v11 PBR · [Cycles AgX 32 spp] Dense 55K vs Naive 6K vs E24 Baked 6K (−89.1%, 0 defects) + TripoSG SAM2+E19 PBR (6/6 Gate PASS)"],
    e25_hero_room_fusion_cycles_agx: ["./assets/figures/e25_hero_room_fusion_cycles_agx.png", "E25 Track A↔B Hero Asset-in-Room Fusion · [Cycles AgX 48 spp · 0 Col.] Garage+Vespa (9.3), Studio+KB/PCB (9.2) & Bedroom+Rig Robot (9.2)"],
    e26_asr_robustness_curves: ["./assets/figures/e26_asr_robustness_curves.png", "E26 Part A (E21c) Acoustic & Mic ASR Robustness · [200 Inferences × 5 Conditions] OpenThai2.1+E21b (4.17%→17.24%) & PoopeyASR+E21b (4/5 CAD flat across all 5)"],
    e26_voice_dialogue_3turn_cycles: ["./assets/figures/e26_voice_dialogue_3turn_cycles.png", "E26 Part B Stateful 3-Turn Thai Voice-Edit Vespa · [Cycles AgX] Turn 1 Create Mint → Turn 2 Ferrari Red (0% spillover) → Turn 3 Auto-Rig Steer+Bank (3/3 PASS)"],
    e27_master_exploded_and_locomotion_cycles_agx: ["./assets/figures/e27_master_exploded_and_locomotion_cycles_agx.png", "E27 Exploded-View PBR Reels & SLERP Engine Pack · [Cycles AgX] 4-Object Technical Disassembly (0 overlaps) & 6-Frame Quaternion-SLERP Transition (minZ=0.000m · 6/6 Gate PASS)"],
    e23_nextgen_3d_cycles_agx_master: ["./assets/figures/e23_nextgen_3d_cycles_agx_master.png", "E23 Next-Gen 3D Backbone Pilot · [0 Colab Units · M4 16 GB · Cycles AgX] TripoSG 1.5B + 2048px UV (PCB 0.931 IoU, Robot 0.889 IoU) vs PartCrafter (Honest F22) vs v10 Baseline"],
    e20_extended_3themes_cycles_agx: ["./assets/figures/e20_extended_3themes_cycles_agx.png", "E20 Track B 7-Theme Bilingual Thai/EN Expansion · [Cycles AgX 48 spp · 0 Col.] Native Thai Prompts: Bedroom v2 (9.1), Cafe v2 (9.2) & Studio v2 (9.1)"],
    e19_e22_v10_multimodal_suite: ["./assets/figures/e19_e22_v10_multimodal_suite.png", "E19–E22 Pocket3D v10 · [0 Colab Units · M4 16 GB] Marigold-IID Delight PBR (−41.9% Glare), Track B Room v2 (3/3 R=1.00), Bilingual ASR Pareto (9.91%→4.17% CER) & Zero-CUDA Auto-Rig (6/6 · minZ=0.000m)"],
    e19_4obj_cycles_agx_master: ["./assets/figures/e19_4obj_cycles_agx_master.png", "E19 Intrinsic Delighting PBR · [Marigold-IID FP16 · Cycles AgX] Baseline E17 vs Cand A (Delight+E17) vs Cand B (IID R/M Clamped Fusion) across 4 Objects (0 Regressions)"],
    e19_mv_zero123plus_feasibility: ["./assets/figures/e19_mv_zero123plus_feasibility.png", "E19 Bounded MV Feasibility · [Zero123++ v1.2 · 13.71 GiB · 240–335s] Coherent 6-View Tuk-Tuk (ΔE=3.63), honest M4 16 GB budget boundary"],
    e20_before_vs_after_contact_sheet: ["./assets/figures/e20_before_vs_after_contact_sheet.png", "E20 Track B Room v2 · [Cycles AgX 48 spp · 60 CC0 + Orient-Anything 4/4 + SigLIP 15/15] Before Phase 8 vs After v2 Library (9.1), Classroom (9.0) & Garage (9.2)"],
    e22_rigging_master_cycles_agx: ["./assets/figures/e22_rigging_master_cycles_agx.png", "E22 Zero-CUDA Auto-Rigging · [Blender 5.2.5 bpy · 0 NaN · minZ=0.000m] Multi-Frame Cycles AgX Strips for Umbrella, Wooden Box, Vespa & 21-Bone Robot Hero (Wave + Walk + Bones)"],
    e15_e18_v98_quality_suite: ["./assets/figures/e15_e18_v98_quality_suite.png", "E15–E18 Pocket3D v9.8 · [0 Colab Units · M4 16 GB] 2mv Ablation (F18), SAM 2.1 Multi-Mesh (9.7/9.2/8.9), True glTF 2.0 PBR Cycles AgX (7.55→8.93) & 2.11× UV Cache"],
    e17_vespa_pbr_ab: ["./assets/figures/e17_vespa_pbr_ab.png", "E17 True glTF 2.0 PBR · [Real Cycles AgX A/B] Vespa Mint Lacquer + Chrome + Satin Leather (7.4→9.2/10 · +1.8)"],
    e17_pcb_pbr_ab: ["./assets/figures/e17_pcb_pbr_ab.png", "E17 True glTF 2.0 PBR · [Real Cycles AgX A/B] PCB 3D Copper-Trace Normal Relief + Metallic Caps (7.6→9.1/10 · +1.5)"],
    e16_umbrella_sam2_debug: ["./assets/figures/e16_umbrella_sam2_debug.png", "E16 SAM 2.1 Calibrated Multi-Mesh · [149 MB MPS] All-Black Umbrella Split into Canopy / Metal Shaft / J-Handle (9.7/10)"],
    e16_keyboard_sam2_debug: ["./assets/figures/e16_keyboard_sam2_debug.png", "E16 SAM 2.1 Calibrated Multi-Mesh · [149 MB MPS] All-Black Keyboard Keycap Deck vs Matte Chassis (9.2/10)"],
    e15_pcb_2mv_4view: ["./assets/figures/e15_pcb_2mv_4view.png", "E15 Hunyuan3D-2mv-turbo · [4.6 GB MPS · 6.17 GiB] Multi-View 3D Green PCB (8.9/10, beats 2mini 8.2)"],
    e15_tuktuk_2mv_4view: ["./assets/figures/e15_tuktuk_2mv_4view.png", "E15 Honest Negative F18 · [Hunyuan3D-2mv-turbo · 7.17 GiB] Synthetic Multi-View Pillar Fracture on Tuk-Tuk (6.0 vs Single-View 8.2)"],
    e13_e14_quality_benchmark: ["./assets/figures/e13_e14_quality_benchmark.png", "E13–E14 · [0 Colab Units · M4 16 GB] Thin-Part Rescue (Umbrella 4.5→8.9, Keyboard 6.4→8.5) & 0.6B vs 1.1B Scaling (PCB 9.1/10)"],
    e13_umbrella_4view: ["./assets/figures/e13_umbrella_4view.png", "E13 Shadow-Proof Thin-Part Rescue · [2mini 0.6B · 5.7 GiB] Umbrella Full 299mm Shaft & J-Handle Restored (4.5→8.9/10)"],
    e13_keyboard_4view: ["./assets/figures/e13_keyboard_4view.png", "E13 Auto-Leveling + 2048px UV · [2mini 0.6B · 5.7 GiB] Keyboard Auto-Leveled 38.3°→0° Dead-Flat + Crisp Keycaps (6.4→8.5/10)"],
    e14_pcb_v2_4view: ["./assets/figures/e14_pcb_v2_4view.png", "E14 Flagship 1.1B · [Hunyuan3D-2.0-turbo · 6.2 GiB M4] Green PCB Ruler-Flat FR-4 & Separated Capacitors (8.2→9.1/10)"],
    e12_multimesh_f16_fix: ["./assets/figures/e12_multimesh_f16_fix.png", "E12 Auto Multi-Mesh · [0 Colab Units · 0.30–0.48s M4 CPU] Solves F16 (Vespa 4.8→8.4/10) + Text-Only Thai Box (9.0/10) & PCB (8.2/10)"],
    e12_vespa_recolor: ["./assets/figures/e12_vespa_recolor_4view.png", "E12 Multi-Mesh Recolor · [5 Sub-Meshes · 0.95s] Vespa Red Body + Matte-Black Seat + Clean Chrome/Tires (8.4/10 · Solves F16)"],
    e12_box_th: ["./assets/figures/e12_box_th_4view.png", "E12 Router v9.6 + Multi-Mesh · [100% Local AI · Zero Ref Image] Pure Thai 'กล่อง' Wooden Chest (9.0/10 · 2 Sub-Meshes)"],
    e12_pcb_th: ["./assets/figures/e12_pcb_th_4view.png", "E12 Router v9.6 + Multi-Mesh · [100% Local AI · Zero Ref Image] Pure Thai 'แผงวงจร' Green PCB (8.2/10 · 2 Sub-Meshes)"],
    e11_wise_ft_pareto: ["./assets/figures/e11_wise_ft_pareto.png", "E11 WePM-4B WiSE-FT · [5.58 Colab Units + 0-Unit Sweep] 7-Model Zero-Glossary Ablation & Pareto Curve (0.876 Mean · 1.67% Leak)"],
    e11_iron_th_zerogloss: ["./assets/figures/e11_iron_th_zerogloss_4view.png", "E11 WePM-4B WiSE25 · [100% Local AI · Zero Glossary] Pure Thai 'เตารีด' Steam Iron (8.7/10 vs Ironing Board / Ladder)"],
    e11_recolor_elephant: ["./assets/figures/e11_recolor_elephant_neg_th_4view.png", "E11 WePM-4B WiSE45 · [100% Local AI · 0.566s] Negative-Constraint Thai Recolor: Sky Blue Body Keeping Pink Ears (8.4/10)"],
    e10_hybrid_vs_blind7b: ["./assets/figures/e10_hybrid_vs_blind7b.png", "E10 Pocket3D v9 · [100% Local AI] Blind 7B (1.4/10) vs Smooth UV (8.94) & Direct Voxel (8.66)"],
    e10_v9_thai_cactus_tuktuk: ["./assets/figures/e10_v9_thai_cactus_tuktuk.png", "E10 Pocket3D v9 · [100% Local AI] Pure Thai Cactus (8.5/10) & Thai Tuk-Tuk (9.0/10)"],
    e10_v95_multiview_bookshelf_apple: ["./assets/figures/e10_v95_multiview_bookshelf_apple.png", "E10 v9.5 · [100% Local AI] Leak-Proof Multi-View UV: Bookshelf (3.5→9.0) & Apple (4.5→9.2)"],
    e10_live_recolor_before_after: ["./assets/figures/e10_live_recolor_before_after.png", "E10 v9.5 · [100% Local AI] Live Thai/EN Natural-Language CIELAB 3D Recolor (<0.55s)"],
    e10_v95_robot_apose_rig_ready: ["./assets/figures/e10_v95_robot_apose_rig_ready.png", "E10 v9.5 · [100% Local AI] Zero-Click Auto A-Pose Robot (0.0% Non-Manifold, 16K Rig-Ready FBX)"],
    e10_v95_fan_before_after: ["./assets/figures/e10_v95_fan_before_after.png", "E10 v9.5 · [100% Local AI] Concrete Thai 3D Expansion Fix ('พัดลม' Yellow Flower → Electric Fan)"],
    e09_v8_grpo_7b_en_grid: ["./assets/figures/e09_v8_grpo_7b_en_grid.png", "E09 PocketVoxel v8 · [Raw 7B Negative Result F13] 20-Object Blind-Label QA = 2.22/10"],
    e09_v8_grpo_7b_5obj_th_grid: ["./assets/figures/e09_v8_grpo_7b_5obj_th_grid.png", "E09 PocketVoxel v8 · [Raw 7B Negative Result F13] Pure Thai Blind-Label QA = 2.60/10"],
  };
  const TITLES = {
    e07_matched5_grid: "E07 Track A v5 · [100% Local AI] Matched-5 Visual Audit (4/5 at C=1.000 · 0.0mm Gap)",
    e07_unseen_ood5_grid: "E07 Track A v5 · [100% Local AI] Strictly Held-Out Zero-Shot Unseen OOD-5 Audit",
    archetype_geometry_audit_grid: "E07 Dataset · [Hand-Authored Training Templates — NOT LLM Zero-Shot] 31 Blender-Verified Archetypes",
    phase7_approach_a_shootout: "E06 Phase 7 · Approach A Shootout (Qwen2.5-Coder-7B 100% Wins)",
    phase7_approach_a_visual_grid: "E06 Phase 7 · From-Scratch vs Retrieve-then-Edit Thai Furniture Grid",
    phase7_cross_paradigm_comparison: "E06 Phase 7 · Code-to-3D vs TripoSR vs Hunyuan3D-2mini-turbo",
    phase7_cross_paradigm_visual_matrix: "E06 Phase 7 · Cross-Paradigm Visual Audit Matrix (Table, Pokéball, SimReady)",
    phase6_scaling_2b_vs_4b: "E05 Phase 6 · Scaling WePM-2B -> WePM-4B (100% Local M4 CL)",
    phase6_domain_breakdown_26: "E05 Phase 6 · Multi-Domain 26-Asset Eval (SimReady + CAD + OOD)",
    phase6_grpo_v2_dynamics: "E05 Phase 6 · Visual-GRPO v2 Training Dynamics & 2nd-Order Collapse",
    phase4_progression_across_phases: "E04 Phase 4 · Full 4-Phase Progression (0% -> 80%)",
    phase4_visual_critic_and_loop: "E04 Phase 4 · Self-Correction & WePM E+J Visual Critic",
    phase3_grpo_reward_curve: "E03 Phase 3 · GRPO-RLVR Reward & On-Policy GLB Curve",
    phase3_sft_vs_grpo_eval: "E03 Phase 3 · SFT Baseline vs GRPO-RLVR Held-Out Eval",
    phase3_kl_and_hacking_monitor: "E03 Phase 3 · Schulman k3 KL Stability & Hacking Monitor",
    phase2_loss_curves: "E02 Phase 2 · Fair 4-Way LoRA Loss Curves (rsLoRA Wins)",
    phase2_ablation_comparison: "E02 Phase 2 · LoRA vs QLoRA vs DoRA vs rsLoRA Eval",
    phase2_vram_speed_tradeoff: "E02 Phase 2 · Peak VRAM vs Loss & Decoding Latency",
    phase1_rag_retrieval: "E01 Phase 1 · Local 3D Asset RAG (256-d vs 2048-d MRL)",
    phase1_baseline_eval: "E01 Phase 1 · Untuned Base Zero-Shot vs 1-Shot RAG",
  };
  const cards = [
    ...Object.values(EXTRA_FIGS).map(([src, cap]) => ({ src, cap })),
    ...Object.keys(TITLES)
      .filter((k) => data.figures[k])
      .map((k) => ({ src: data.figures[k], cap: TITLES[k] })),
  ];
  grid.innerHTML = cards
    .map(
      ({ src, cap }) => `
      <div class="fig-card" data-fig="${src}" data-cap="${cap}">
        <img src="${src}" alt="${cap}" loading="lazy"/>
        <div class="fig-caption">${cap}</div>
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
  if (!grid) return;
  const lblSym = lang === "th" ? "อาการที่พบ" : "Symptom";
  const lblCause = lang === "th" ? "สาเหตุต้นตอ" : "Root Cause";
  const lblFix = lang === "th" ? "วิธีแก้ & ผลลัพธ์" : "Resolution";

  const EXTRA_FAILS = [
    {
      id: "F28",
      phase: "E33 · Visual Cycles AgX Catch on Smooth Curved AI Shells",
      tone: "warn",
      title_en: "Smooth-Shell Fragmented-UV AO/RNM Micro-Speckles Masked by Proxy Metrics (F28)",
      title_th: "จุดละเอียดบนผิวโค้งเรียบจาก UV แตกย่อยที่ตัวเลข Proxy มองข้ามแต่ตาเปล่าจับได้ใน Cycles AgX (F28)",
      symptom_en: "While E33 Full-Scene 3D AO + Marigold-Normals RNM cleanly boosted hard-surface electronics (PCB, Keyboard) and won 4/4 NIM 120B blind A/B, direct visual inspection of smooth curved AI shells (Vespa fairing, Umbrella canopy) caught subtle micro-speckles from fragmented xatlas micro-island tangent discontinuities and double-wall thin-shell AO.",
      symptom_th: "แม้ E33 จะช่วยให้ PCB และ Keyboard คมและมีเงาซอกลึกขึ้นชัดเจนพร้อมชนะ NIM 120B 4/4 แต่การตรวจภาพ Cycles AgX ด้วยตาเปล่าพบจุดละเอียดจาง ๆ บนผิวโค้งเรียบของ Vespa และร่มจาก UV แตกย่อย",
      root_cause_en: "AI marching-cubes meshes carry 33–47% inverted-winding faces under doubleSided shading and tiny xatlas UV islands whose tangent handedness flips across smooth lacquer/fabric surfaces; proxy metrics misread those speckles as higher edge sharpness.",
      root_cause_th: "เมชจาก AI มีหน้าสามเหลี่ยมกลับทิศ 33–47% และเกาะ UV ขนาดเล็กที่แกน tangent กลับทิศบนผิวเรียบ ทำให้ตัวเลข edge p90 เข้าใจผิดว่าเป็นรายละเอียดเพิ่ม",
      fix_en: "Solved via Winding-Invariant Double-Sided AO `max(AO_out, AO_in)`, post-bake `--inner-cap`, MedianFilter(3) spike clamping, and adaptive gating (full AO+RNM on hard-surface electronics, pure glTF occlusionTexture on smooth lacquer/fabric).",
      fix_th: "แก้ด้วย Double-Sided AO `max(AO_out, AO_in)`, ย้าย `--inner-cap` ไปทำหลังอบ AO, กรอง spike ด้วย MedianFilter(3) และแยกเปิด Full AO+RNM เฉพาะงาน Hard-Surface",
    },
    {
      id: "F27",
      phase: "E33 · Native Blender QuadriFlow vs Voxel Quads & E24 Decimate",
      tone: "info",
      title_en: "Blender QuadriFlow Rejects Multi-Component / High-Genus AI Meshes (F27)",
      title_th: "Blender QuadriFlow ปฏิเสธเมช AI แบบหลายชิ้นส่วนและมีรูพรุน (F27)",
      symptom_en: "Native `bpy.ops.object.quadriflow_remesh` produces 100% clean quads on simple genus-0 primitives (Suzanne 481/481) yet deterministically returns `CANCELLED` on multi-part AI meshes (Vespa, PCB, Umbrella) even after Voxel Remesh manifoldization.",
      symptom_th: "QuadriFlow ในตัว Blender ทำงานได้ 100% บนทรงเดี่ยว (Suzanne 481/481) แต่คืน `CANCELLED` บนเมช AI หลายชิ้น/มีรู (Vespa, PCB, Umbrella) แม้จะผ่าน Voxel Remesh แล้ว",
      root_cause_en: "QuadriFlow's global cross-field solver requires a single low-genus manifold shell without tiny disconnected islands or multi-hole thin frames.",
      root_cause_th: "ตัวคำนวณ cross-field ของ QuadriFlow ต้องการพื้นผิวเดี่ยวที่ไม่มีรูเล็กหรือหลายชิ้นแยกกัน",
      fix_en: "Documented honestly: Blender Voxel Remesh delivers 100.0% watertight quads in 0.44–0.54s (0.22–0.51% RMS), while E24 Cycles High→Low Decimate + MikkTSpace Normal Bake remains 6–35× tighter (0.015–0.072% RMS) and preserves multi-part SAM 2.1 materials.",
      fix_th: "บันทึกผลตรงไปตรงมา: Voxel Remesh ได้ 100.0% Quads ใน 0.44–0.54s (RMS 0.22–0.51%) ส่วน E24 Decimate+Cycles Bake ยังแม่นกว่า 6–35× และคงชิ้นส่วน SAM 2.1 ครบ",
    },
    {
      id: "F26",
      phase: "E30 & E32 · Honest NIM Cloud Outage & Single-Frame Calibration Audit",
      tone: "warn",
      title_en: "Hosted NVIDIA NIM image_url HTTP 503 Safety-Screening Outage & −0.914 pt Stricter Single-Frame Judge Bias (F26)",
      title_th: "เซิร์ฟเวอร์ NVIDIA NIM image_url คืน HTTP 503 จาก Safety Screening และอคติตรวจภาพเดี่ยวเข้มกว่า −0.914 คะแนน (F26)",
      symptom_en: "During E30 strict-blind auditing on `nvidia/nemotron-3.5-super-vl-120b-a12b`, text-only reasoning requests succeeded cleanly (HTTP 200, 1,460 ms), but multimodal `image_url` data URIs failed with HTTP 503 (`content safety screening is temporarily unavailable`, 455 ms). Furthermore, single-frame blind rubric scoring showed a −0.914 pt mean bias vs multi-view recorded QA (7.729 vs 8.643, MAE 1.029, 9 genuine disagreements critiquing flat matte sheen under neutral studio light).",
      symptom_th: "ระหว่างการประเมินแบบปิดป้าย E30 บน `nvidia/nemotron-3.5-super-vl-120b-a12b` การส่งข้อความล้วนผ่าน HTTP 200 (1,460 ms) แต่การแนบภาพ `image_url` คืน HTTP 503 (`content safety screening is temporarily unavailable`) และคะแนนภาพเดี่ยวเข้มกว่าคะแนนหลายมุมเดิมเฉลี่ย −0.914 คะแนน (7.729 vs 8.643, 9 จุดเห็นต่างเรื่องผิวแมตต์ใต้แสงสตูดิโอ)",
      root_cause_en: "Cloud-hosted VLM safety-screening middleware can fail independently of the core reasoning model (proving why local-first evaluation matters), and single-frame neutral lighting hides specular response visible across 4-view turntables.",
      root_cause_th: "ชั้นคัดกรองความปลอดภัยภาพบนคลาวด์สามารถล่มแยกจากโมเดลหลักได้ (ตอกย้ำความจำเป็นของระบบ Local-First) และภาพเดี่ยวแสงเรียบมองเห็นความเงา PBR ได้น้อยกว่าการหมุน 4 มุม",
      fix_en: "SOLVED cleanly in E30 & E32: built a deterministic 3-tier blind stack (Frozen Base WePM-4B pixel inspector + Frozen SigLIP-224 + Live NIM 120B rubric) achieving 8/8 (100%) randomized blind A/B alignment (seed=42) & SigLIP ρ=0.7724, and wired automatic F26 local-telemetry + 120B rubric fallback directly into `POST /api/vlm-critique`!",
      fix_th: "แก้ขาดใน E30 & E32: สร้างระบบประเมินปิดป้าย 3 ชั้น (WePM-4B เดิม + SigLIP-224 + NIM 120B) ทำ A/B ตรงกัน 8/8 (100%) และ SigLIP ρ=0.7724 พร้อมใส่ระบบ F26 Fallback อัตโนมัติลงใน `POST /api/vlm-critique` ของ Live Studio!",
    },
    {
      id: "F25",
      phase: "E31 · Honest Diagnostic Negative (Cloud Omni-30B Thai ASR)",
      tone: "danger",
      title_en: "NVIDIA Nemotron-3-Nano-Omni-30B English-Only Acoustic Bias & Thai Reasoning-Token Exhaustion (F25)",
      title_th: "NVIDIA Nemotron-3-Nano-Omni-30B อคติเสียงภาษาอังกฤษและผลาญ Reasoning Token หมดบนเสียงไทย (F25)",
      symptom_en: "Probing hosted `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` with OpenAI `input_audio` WAV base64 achieved 0.0% CER (4.71s) on English `u17_vespa_en.wav`, yet failed 100% on Thai `u01_vespa_th.wav` ('สร้างรถเวสป้าสีเขียวมิ้นต์'): it acoustically misheard Thai as English phonetics ('Sun Rod was busy here, mean...') and exhausted its entire 1,536/1,536 reasoning-token budget (`finish_reason='length'`, `content=''` after 17.95s).",
      symptom_th: "การทดสอบ `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` ผ่าน `input_audio` WAV ทำ CER 0.0% (4.71 วิ) บนภาษาอังกฤษ `u17_vespa_en.wav` แต่ล้มเหลว 100% บนเสียงไทย `u01_vespa_th.wav`: แปลงเสียงไทยเป็นคำอังกฤษ ('Sun Rod was busy here, mean...') แล้ววนคิดจนหมด 1,536/1,536 โทเคน (`content=''` หลัง 17.95 วิ)",
      root_cause_en: "English-dominant omni-modal audio encoders lack Thai tonal phoneme coverage, causing reasoning-enabled decoders to spiral trying to reconcile nonsensical English phonetic transcriptions until hitting `max_tokens`.",
      root_cause_th: "เอนโค้ดเดอร์เสียงของโมเดลคลาวด์เน้นภาษาอังกฤษและขาดข้อมูลเสียงวรรณยุกต์ไทย ทำให้ชั้น reasoning วนแก้ความหมายจนเต็มโควตาโทเคน",
      fix_en: "Proves why Pocket3D's 100% offline local Thai stack (`OpenThai2.1-MLX` + `E21b`: 4.17% CER @ 0.037 ms, 25,600× faster than Cloud 30B post-correction; `PoopeyASR INT8` 7.04% CER @ 45.8 ms) remains strictly mandatory for Thai/Isan! Kept `nvidia_omni_30b` purely as an opt-in English-capable provider on `ASR_REGISTRY`.",
      fix_th: "พิสูจน์ชัดว่าระบบเสียงไทยออฟไลน์บน M4 (`OpenThai2.1-MLX` + `E21b`: CER 4.17% ที่ 0.037 ms เร็วกว่าคลาวด์ 30B ถึง 25,600 เท่า และ `PoopeyASR` 45.8 ms) ยังจำเป็นขาดไม่ได้สำหรับไทย/อีสาน คง `nvidia_omni_30b` เป็นตัวเลือกเสริมภาษาอังกฤษบน `ASR_REGISTRY` เท่านั้น",
    },
    {
      id: "F24",
      phase: "E28–E29 · Honest Cloud Frontier Capacity & Py3.13/CUDA 13.0 Engineering",
      tone: "warn",
      title_en: "Colab Pro A100/L4 HTTP 503 Capacity, Py3.13/CU13 spconv Wheel Gap, BPT T4 Timeout & UniRig pyrender Skin Block (F24)",
      title_th: "Colab Pro A100/L4 คืนค่า HTTP 503, spconv ไร้ wheel บน Py3.13/CU13, BPT หมดเวลาบน T4 และ UniRig ติด pyrender (F24)",
      symptom_en: "During E28–E29 on Colab Pro (asia-southeast1, Python 3.13.18 + PyTorch 2.14.1+cu130), A100/L4/G4 returned HTTP 503 (H100 entitlement-rejected), blocking TRELLIS.2-4B (>=24 GB VRAM, SM>=8.0, gated RMBG-2.0/DINOv3). On T4 High-RAM (14.56 GB, SM 7.5), spconv/cumm lacked cp313 wheels, BPT 8K hit >420s timeout on hollow 55K-face Vespa, and UniRig generate_skin.sh crashed with ModuleNotFoundError: pyrender.",
      symptom_th: "ในการทดลอง E28–E29 บน Colab Pro (asia-southeast1 · Python 3.13.18 + CUDA 13.0) การขอ A100/L4/G4 คืนค่า HTTP 503 ทำให้รัน TRELLIS.2-4B (>=24 GB, SM>=8.0) ไม่ได้ ส่วนบน T4 High-RAM พบว่า spconv ไม่มี wheel สำหรับ Py3.13, BPT 8K หมดเวลา (>420 วิ) บนเวสป้ากลวง 55K faces และ UniRig generate_skin.sh ติด ModuleNotFoundError: pyrender",
      root_cause_en: "Regional cloud GPU scarcity + rapid Colab migration to Python 3.13 / CUDA 13.0 outpaced binary CUDA wheels (spconv, torch_scatter, flash_attn, pyrender), while autoregressive 8K mesh decoding on T4 FP16 scales poorly on complex hollow multi-part scooters.",
      root_cause_th: "ข้อจำกัดคิว GPU รายภูมิภาคและการอัปเกรด Colab สู่ Python 3.13/CUDA 13.0 เร็วกว่าชุด wheel ไบนารี รวมถึงการถอดรหัสเมช 8K แบบทีละโทเคนบน T4 ช้ามากบนรูปทรงกลวงหลายชิ้นส่วน",
      fix_en: "SOLVED with zero wasted Units (2.40 total U, 197.60 left, Active=0): (1) Cleanly pivoted E28 to MIT TRELLIS-image-large 1.2B + pure-PyTorch CUDA SubMConv3d shim → 8/8 PASS + 3/3 Cloud-Geom+Local-PBR Hybrids; (2) Shipped pure-PyTorch GPU shims + DeepSpeed unpickle stub for E29 BPT 8K (3/4 PASS: Robot 2,422f, Box 708f, Umbrella 656f) and UniRig (4/4 genuine skeletons bound locally to 4/4 --require-rig PASS + 0.14s zero-code hot-swap) while documenting every cloud vs local tradeoff honestly!",
      fix_th: "แก้เกมโดยไม่เสีย Compute Units เปล่า (ใช้รวมเพียง 2.40 U จาก 200.00 U): (1) ปรับแผน E28 สู่ MIT TRELLIS 1.2B + pure-PyTorch CUDA SubMConv3d shim → ผ่าน 8/8 + ลูกผสม Cloud+Local PBR 3/3; (2) ทำ GPU shims สำหรับ E29 BPT 8K (ผ่าน 3/4: Robot 2,422f, Box 708f, Umbrella 656f) และ UniRig (โครงกระดูก 4/4 + skin บน M4 ผ่าน --require-rig 4/4 + สลับโมดูลไร้แก้โค้ด 0.14 วิ) พร้อมเทียบจุดแข็ง Local vs Cloud อย่างตรงไปตรงมา!",
    },
    {
      id: "F23",
      phase: "E24 · Honest Retopology Probe (TreeMeshGPT → Cycles Baker)",
      tone: "teal",
      title_en: "Autoregressive Mesh Retopo (TreeMeshGPT) Destroys PBR & Parts and Runs 5–14× Slower on M4 MPS (F23)",
      title_th: "โมเดลเจนเมชแบบ Autoregressive (TreeMeshGPT) ทำลาย PBR/ชิ้นส่วน และช้ากว่า 5–14 เท่าบน M4 MPS (F23)",
      symptom_en: "Auditing sail-sg/TreeMeshGPT (CVPR 2025, MIT, 420.5M params, 5.05–5.07 GB Google Drive checkpoints) revealed hardcoded `.cuda()`, `@autocast('cuda')`, and open3d/pyvista blockers; our live PyTorch MPS KV-cache microbenchmark measured 32.0 tok/s (1.85 GiB RSS + 3.14 GiB MPS), implying >=171.9s lower bound for 5,500 faces (>=343.8s for 11,000) — while outputting untextured quantized triangles (128³/512³) that erase E16 SAM2 multi-mesh parts and E17/E19 PBR maps.",
      symptom_th: "จากการตรวจโค้ดและไมโครเบนช์มาร์ก TreeMeshGPT (CVPR 2025, 420.5M พารามิเตอร์, ไฟล์ 5.05–5.07 GB บน Google Drive) พบบล็อกเกอร์ `.cuda()` และรันบน M4 MPS ได้ 32.0 tok/s (>=171.9 วิสำหรับ 5,500 faces) อีกทั้งผลลัพธ์เป็นสามเหลี่ยมไร้สีแบบ Quantized ที่ลบชิ้นส่วน SAM2 และแผนที่ PBR ทิ้งทั้งหมด",
      root_cause_en: "Point-cloud-conditioned autoregressive triangle generators discard input UV atlases, PBR textures, and multi-mesh part boundaries by design, and sequential per-face token decoding is bottlenecked by memory bandwidth on consumer M4.",
      root_cause_th: "โมเดลสร้างเมชทีละหน้าจาก Point Cloud ละทิ้ง UV/PBR และขอบเขตชิ้นส่วนเดิมโดยธรรมชาติ รวมถึงต้องถอดรหัสทีละโทเคนซึ่งช้ามากบน M4",
      fix_en: "SOLVED in E24 (`src/mesh_3d/retopology_engine.py`): built a Zero-CUDA Blender 5.2.5 High→Low Retopology + 2048px Cycles Normal/Albedo/ORM Baker (12.2–37.4s/asset) achieving −89.09% face reduction (55K→6K), 0 topology defects (vs 1,149–1,934 torn wire edges in Naive Decimate), 0.015–0.072% RMS error, 100% SAM2 multi-mesh + PBR preservation, and 6/6 strict `asset_quality_gate.py` PASS!",
      fix_th: "แก้ขาดใน E24 (`src/mesh_3d/retopology_engine.py`): สร้างระบบลดโพลีกอนระดับเกม 0-CUDA + อบแผนที่ Normal 2048px / Albedo / ORM ด้วย Blender 5.2.5 Cycles (12.2–37.4 วิ/ชิ้น) ลดหน้าได้ −89.09% (55K→6K), 0 บั๊ก (เทียบกับ 1,149–1,934 ขอบขาดใน Naive Decimate), RMS 0.015–0.072%, คงชิ้นส่วน SAM2 + PBR 100% และผ่าน QA Gate 6/6!",
    },
    {
      id: "F22",
      phase: "E23 · Honest Diagnostic Negative (Next-Gen 3D Pilot)",
      tone: "warn",
      title_en: "PartCrafter 512-Token Dominant-Slot Collapse (98.0–98.7% Faces in 1 Slot) & Flat PCB OOD Shredding on M4 (F22)",
      title_th: "PartCrafter 512 โทเคนยุบชิ้นส่วนลงสล็อตเดียว 98.0–98.7% และแผ่น PCB แตกกระจายบน M4 (F22)",
      symptom_en: "After solving 4 real Apple Silicon MPS porting bugs (diffusers 0.43 LayerNorm, zero-CUDA torch_cluster stub, exact narrow-band SDF zero-crossing, DiT CPU offload keeping peak RAM <=7.91 GiB), PartCrafter (wgsxm/PartCrafter, NeurIPS 2025, MIT) ran cleanly on Vespa, Robot & PCB (374–549s) — yet collapsed 98.0–98.7% of faces into a single dominant part on Vespa/Robot and shredded flat PCB geometry (18,174 faces).",
      symptom_th: "หลังแก้ 4 บั๊กสำคัญในการรันบน Apple Silicon MPS (diffusers 0.43, torch_cluster, SDF zero-crossing, DiT CPU offload คุม RAM <=7.91 GiB) โมเดล PartCrafter รันผ่านครบ Vespa/Robot/PCB (374–549 วิ) แต่ 98.0–98.7% ของเมชไปกองอยู่ในสล็อตเดียว และแผ่น PCB แบนแตกเหลือ 18,174 faces",
      root_cause_en: "PartCrafter's compositional part-attention was trained primarily on multi-object indoor furniture at 1024–2048 tokens/part; constrained to 512 tokens/part on single vehicles/characters/flat PCBs on 16 GB M4, non-primary slots collapse into tiny satellite fragments.",
      root_cause_th: "PartCrafter ถูกเทรนหลักบนฉากเฟอร์นิเจอร์หลายชิ้นที่ความละเอียด 1024–2048 โทเคน/ชิ้น เมื่อบีบเหลือ 512 โทเคนบนรถ/หุ่นยนต์/แผงวงจรแผ่นแบน สล็อตรองจึงยุบเป็นเศษชิ้นเล็ก ๆ",
      fix_en: "Documented honestly as F22: even though PartCrafter's native multi-part Vespa GLB plugged zero-change into E22 local_prop_articulator (5 bones, 0 NaN), we keep E16 SAM 2.1 + aligned_uv_auto as M4 default, ship TripoSG 1.5B (PCB 0.931 IoU, Robot 0.889 IoU) as an opt-in CORE3D_REGISTRY precision provider, and defer 1024–2048 tok PartCrafter / Hi3DGen to Colab Pro A100/L4 in v11.",
      fix_th: "รายงานผลลบตรงไปตรงมาเป็น F22: แม้ Vespa 4 ชิ้นจาก PartCrafter จะเสียบเข้า E22 local_prop_articulator ได้โดยไม่แก้โค้ดเลย (5 กระดูก, 0 NaN) แต่เราคง E16 SAM 2.1 + aligned_uv_auto เป็นค่าหลักบน M4 และเปิด TripoSG 1.5B (PCB 0.931 IoU) เป็นตัวเลือกเสริมความละเอียดสูงใน CORE3D_REGISTRY ส่วน PartCrafter 1024–2048 tok และ Hi3DGen ส่งต่อให้ Colab Pro A100/L4 ใน v11",
    },
    {
      id: "F21",
      phase: "E21 → E21b · Solved via HITL + Thai 3D Post-Correction",
      tone: "teal",
      title_en: "Thai Phonetic Minimal-Pair Error Propagation ('โต๊ะไม้โอ๊ค' → 'ต้นไม้โอ๊ก') & Thonburian EN Collapse (F21)",
      title_th: "เสียงคำพ้องไทยเพี้ยนลามเข้าโมเดล 3D ('โต๊ะไม้โอ๊ค' → 'ต้นไม้โอ๊ก') & Thonburian วนลูปภาษาอังกฤษ (F21)",
      symptom_en: "In 20-utterance bilingual ASR + E2E Voice→3D testing (OpenThai2.1 MLX 9.91% CER; 20/20 Intent, 10/10 Route, 10/10 Pose & JSON), EVERY Thai ASR misheard 'โต๊ะไม้โอ๊ค' (oak table) as 'ต้นไม้โอ๊ก' (oak tree), dropping asset-type accuracy to 9/10 (90%). Meanwhile, monolingual Thonburian Whisper suffered catastrophic Thai repetition loops on English prompts under bilingual auto (EN CER 272.58%).",
      symptom_th: "ในการทดสอบเสียง 20 ประโยค ไทย/อังกฤษ/อีสาน (OpenThai2.1 MLX CER 9.91%; Intent 20/20, Route 10/10, JSON 10/10) โมเดล ASR ไทยทุกตัวฟังคำว่า 'โต๊ะไม้โอ๊ค' เพี้ยนเป็น 'ต้นไม้โอ๊ก' จน WePM-4B ออกแบบต้นไม้แทนโต๊ะ (Asset-Type 9/10) และ Thonburian Whisper วนลูปคำไทยบนประโยคอังกฤษ (EN CER 272.58%)",
      root_cause_en: "Single coda minimal-pair confusion ([toʔ-máj] vs [tôn-máj]) in fast Thai speech cannot be recovered downstream once handed blindly to 3D generation; monolingual Thai-only Whisper decoders lose English alignment under auto-language decoding.",
      root_cause_th: "เสียงพยัญชนะสะกดที่ใกล้เคียงกันมากในภาษาไทยพูดเร็ว ('โต๊ะไม้' vs 'ต้นไม้') เมื่อส่งตรงเข้า Pipeline 3D โดยไม่ตรวจทานจะเปลี่ยนชนิดวัตถุทั้งชิ้น ส่วน Thonburian ถูกเทรนเฉพาะภาษาไทยจึงเสียสมดุลในโหมดสองภาษา",
      fix_en: "SOLVED via two layers: (1) Mandatory HITL editable transcript box in Live Studio (`POST /api/voice-to-3d`); (2) Pure-stdlib `E21b` Thai 3D Post-Correction (`thai_3d_postprocessor.py`, <0.04 ms/clip, 0 GPU): cut OpenThai2.1 CER `9.91% → 4.17%`, PoopeyASR CER `17.66% → 7.04%` & CAD dims `0% → 80%`, lifted live WePM-4B Asset-Type `90% → 100%` (`10/10`), with `12/12` (100%) anti-regression pass on genuine plant/tree prompts!",
      fix_th: "แก้ขาด 2 ชั้น: (1) กล่องยืนยัน/แก้ไขข้อความก่อนปั้นใน Live Studio (`POST /api/voice-to-3d`) และ (2) ตัวแก้คำศัพท์ 3D ไทย `E21b` (`thai_3d_postprocessor.py`, <0.04 ms, 0 GPU): ลด CER ของ OpenThai2.1 จาก `9.91% → 4.17%`, PoopeyASR จาก `17.66% → 7.04%`, ดัน WePM-4B Asset-Type เป็น `100%` (`10/10`) โดยไม่แก้ทับคำว่าต้นไม้/กระบองเพชรจริง (`12/12` PASS)!",
    },
    {
      id: "F20",
      phase: "E20 & E22 · Solved via Cycles AgX Visual Audit",
      tone: "teal",
      title_en: "2D Spatial Proxy Blindness (R=1.000 Hiding Z-Fighting & Reversed Laptops) & Fused-Shell Wheel Tearing (F20)",
      title_th: "ตัวเลข 2D Spatial R=1.000 มองไม่เห็นผนังซ้อน/แล็ปท็อปหันหลัง & ล้อเชื่อมติดฉีกขาดตอนหมุน (F20)",
      symptom_en: "In E20 v1, rooms passing R_spatial=1.000 with 0 collisions still exhibited coplanar library baseboard z-fighting, offset compressor tanks, and reversed classroom student laptops under Cycles AgX; in E22 v1, spinning fused single-shell Hunyuan3D Vespa wheels (414 split seam edges, 83.3% rear cowling occlusion) exposed hollow shell cuts.",
      symptom_th: "ใน E20 v1 ห้องที่ได้คะแนน R_spatial=1.000 และชน 0 ชิ้นยังพบอาการบัวผนังห้องสมุดซ้อนดำ ถังปั๊มลมเยื้องแกน และแล็ปท็อปนักเรียนหันหลังเมื่อเรนเดอร์ Cycles AgX จริง ส่วนใน E22 v1 การหมุนล้อเวสป้าที่เชื่อมติดตัวถัง (414 ขอบตัด) ทำให้เห็นรูกลวงใต้บังโคลน",
      root_cause_en: "Pure 2D bounding-box / numeric QA proxies cannot observe coplanar shading artifacts, child-prop facing semantics, or fused single-shell topology behind solid wheel cowlings.",
      root_cause_th: "ตัวตรวจเชิงตัวเลข 2D/AABB ไม่สามารถเห็นการซ้อนทับของระนาบแสงเงา ทิศทางหน้าจอของพร็อพบนโต๊ะ หรือโครงเมชเปลือกเดียวที่ล้อเชื่อมติดบังโคลนได้",
      fix_en: "SOLVED via mandatory real Cycles AgX inspection: E20 v2 fixed all 5 defects (Library 9.1, Classroom 9.0, Garage 9.2/10, 51–63 mm world-AABB wall margins); E22 v3 added automatic fused-shell seam detection (`split_seam_edges>120`) switching fused scooters to tear-free handlebar steer (±28°) + cornering bank (±7°) with minZ=0.000m.",
      fix_th: "แก้ขาดด้วยการตรวจภาพ Blender Cycles AgX ทุกชิ้น: E20 v2 แก้ครบทั้ง 5 จุด (Library 9.1, Classroom 9.0, Garage 9.2/10, ห่างผนังจริง 51–63 mm) และ E22 v3 เพิ่มตัวตรวจเมชล้อเชื่อมติด (`split_seam_edges>120`) สลับเป็นท่าเลี้ยวแฮนด์ ±28° + เอียงโค้ง ±7° ไร้รอยฉีกและแตะพื้น minZ=0.000m",
    },
    {
      id: "F19",
      phase: "E19 · Solved via E16 Semantic Dielectric Clamping",
      tone: "teal",
      title_en: "Indoor-Trained Marigold-IID Over-Predicts Metallicity (0.60–0.85) on Isolated Studio Dielectrics (F19)",
      title_th: "Marigold-IID ที่เทรนจากภาพห้องในร่มทายค่าโลหะเกินจริง (0.60–0.85) บนผิวด้านของวัตถุ 3D (F19)",
      symptom_en: "Applying raw `prs-eth/marigold-iid-appearance-v1-1` (FP16, 2.58 GB) to isolated studio 3D assets predicted extreme metallicity on pure dielectrics: black PBT keycaps m=0.848, Vespa rubber tires m=0.798, brown leather seat m=0.714, PCB fiberglass mask m=0.669, and matte nylon umbrella canopy m=0.599 — plus v1 re-classification drifted the chrome headlight (ΔE=7.73).",
      symptom_th: "เมื่อนำ `prs-eth/marigold-iid-appearance-v1-1` มาแยกแผนที่ PBR ตรง ๆ บนวัตถุ 3D โมเดลทายค่าโลหะสูงผิดปกติบนผิวด้านทุกชิ้น: ปุ่มคีย์บอร์ด PBT m=0.848, ล้อยาง m=0.798, เบาะหนัง m=0.714, แผง PCB m=0.669 และผ้าร่มไนลอน m=0.599",
      root_cause_en: "Marigold-IID was trained on InteriorVerse indoor room scenes where dark studio reflections mimic bare metal; studio-isolated dark polymers/rubber sit out-of-distribution (OOD) for unconstrained metallic heads.",
      root_cause_th: "Marigold-IID ถูกเทรนจากชุดข้อมูลห้องภายใน InteriorVerse จึงตีความพื้นผิวสีเข้มที่มีไฮไลต์สตูดิโอว่าเป็นโลหะมันวาว (OOD Domain Shift)",
      fix_en: "SOLVED in E19 v2 (`fuse_intrinsic_pbr_maps`): froze E16 pre-delight semantic classes and clamped learned R/M strictly inside physical dielectric/metallic envelopes (keycaps m=0.000, seat m=0.001, tires m=0.020, chrome headlight ΔE 7.73→0.78) → 0 regressions across 4/4 objects with −41.9% Vespa seat glare & −30.1% PCB IC glare!",
      fix_th: "แก้ขาดใน E19 v2 (`fuse_intrinsic_pbr_maps`): ล็อกหมวดวัสดุจาก E16 ก่อนลบเงาและบีบค่า Metallic/Roughness ให้อยู่ในกรอบฟิสิกส์จริง (ปุ่มคีย์บอร์ด m=0.000, เบาะ m=0.001, ยาง m=0.020, ไฟหน้าโครเมียม ΔE 7.73→0.78) → 0 Regression ทั้ง 4 ชิ้น พร้อมลดเงาสะท้อนเบาะเวสป้า −41.9% และชิป PCB −30.1%!",
    },
    {
      id: "F18",
      phase: "E15 · Honest Diagnostic Negative",
      tone: "warn",
      title_en: "Synthetic Multi-View Cross-View Conflict & Thin-Frame Fracture in Hunyuan3D-2mv-turbo (F18)",
      title_th: "ภาพหลายมุมที่เจนสังเคราะห์เหลื่อมกันทำให้ Hunyuan3D-2mv เกิดเศษลอยและเสาโครงบางแตกหัก (F18)",
      symptom_en: "Controlled 3-view (front+left+back) Hunyuan3D-2mv-turbo ablation on M4 (6.17–7.76 GiB, ~191s/mesh) scored 7.33/10 vs Single-View 8.63/10 (-1.30): Vespa grew a floating black debris lump (7.1 vs 8.6) and Tuk-Tuk roof pillars snapped into dangling strips (6.0 vs 8.2), though planar PCB stayed strong (8.9 vs 9.1).",
      symptom_th: "การทดสอบ Hunyuan3D-2mv-turbo จากภาพ 3 มุม (front+left+back บน M4 6.17–7.76 GiB, ~191 วิ/ชิ้น) ได้เฉลี่ย 7.33/10 แพ้ Single-View 8.63/10 (-1.30): เวสป้าเกิดก้อนดำลอย (7.1 vs 8.6) และเสาหลังคาตุ๊กตุ๊กแตกห้อย (6.0 vs 8.2) แม้แผงวงจร PCB ยังดี (8.9 vs 9.1)",
      root_cause_en: "Strict multi-view shape DiTs assume exact calibrated turntable correspondences; tiny silhouette/proportion drift across synthetic Z-Image-Turbo img2img views creates conflicting cross-view attention that ghosts chunks and tears thin open frames.",
      root_cause_th: "โมเดล Multi-View 3D DiT ต้องการภาพหลายมุมที่ตรงสัดส่วนเป๊ะแบบกล้องหมุนจริง เมื่อป้อนภาพสังเคราะห์จาก 2D img2img ที่เหลื่อมกันเพียงเล็กน้อย ทำให้ความสนใจข้ามมุมขัดแย้งกันจนฉีกโครงบาง ๆ",
      fix_en: "Documented honestly as F18: kept Single-View E18 Smart Auto-Router (2mini+E13 ↔ 1.1B) as Pocket3D v9.8 default (applying multi-view 2D painting only to Z-buffered UV texture fusion), and reserved Hunyuan3D-2mv-turbo (aligned_uv_mv) strictly as an Advanced option for real multi-camera photos.",
      fix_th: "รายงานตรงไปตรงมาเป็นข้อค้นพบ F18: คง Single-View E18 Smart Auto-Router (สลับ 2mini+E13 ↔ 1.1B) เป็นค่าเริ่มต้นของ Pocket3D v9.8 และเก็บ Hunyuan3D-2mv-turbo ไว้ในเมนู Advanced สำหรับชุดภาพถ่ายหลายมุมจริงเท่านั้น",
    },
    {
      id: "F17",
      phase: "E13 · Solved via Shadow-Proof Rescue",
      tone: "teal",
      title_en: "Double Thin-Structure Amputation & Naive White-Key Cast-Shadow Slab Trap (F17)",
      title_th: "บั๊ก 2 ชั้นตัดก้านร่มหายเกลี้ยง & กับดักแผ่นเงาพื้นสีเทาเมื่อทำ White-Key แบบหยาบ (F17)",
      symptom_en: "On live unseen 'umbrella', the 2D reference had a crisp shaft & J-handle, yet the 3D mesh came out amputated (height 312mm → 128.7mm, 4.5/10). Adding naive white-key rescue restored the umbrella (8.9/10) but sculpted the keyboard's soft gray floor shadow as a physical 3D floor plate (5.8/10).",
      symptom_th: "ตอนทดสอบสดคำว่า 'umbrella' ภาพ 2D มีก้านและด้ามจับครบ แต่โมเดล 3D โดนตัดเหลือแค่หัวร่ม (ความสูง 312→128.7mm, 4.5/10) พอแก้ด้วย White-Key แบบหยาบ ร่มกลับมาครบ (8.9/10) แต่คีย์บอร์ดดันปั้นเงาพื้นสีเทาอ่อนกลายเป็นแผ่นพลาสติกใต้เครื่อง (5.8/10)",
      root_cause_en: "1) rembg (u2net) erased 83% of the thin black shaft (2,054 → 352 px); 2) silhouette_texture.py's legacy ≥70% largest-component filter deleted the detached lower handle; 3) naive white-key dist>22 grabbed soft neutral-gray floor shadows (gray 180–242, chroma <12).",
      root_cause_th: "1) u2net ลบพิกเซลด้ามร่มบาง ๆ ทิ้ง 83% (2,054→352 px); 2) ตัวกรอง largest ≥ 70% ใน silhouette_texture.py ลบชิ้นส่วนด้ามร่มทิ้ง; 3) White-Key dist>22 ไปดึงเงาพื้นสีเทาอ่อน (gray 180–242, chroma <12) เข้ามาด้วย",
      fix_en: "SOLVED in E13 (0 Colab Units): Built Shadow-Proof Thin-Structure Rescue (u2net union ONLY solid dark gray<145 or chromatic chroma>20 foreground), Micro-Dust-Only filtering (keep ≥0.4% parts), Auto Flat-Base Ground-Leveling (38.3°→0°), Octree 320 & 2048px UV → Umbrella 4.5→8.9/10 & Keyboard 6.4→8.5/10!",
      fix_th: "แก้ขาดแล้วใน E13 (0 Colab Units): สร้าง Shadow-Proof Thin-Structure Rescue (ดึงเฉพาะส่วนมืด gray<145 หรือมีสี chroma>20 กันเงาพื้นเทาอ่อน 100%) + เลิกตัดชิ้นส่วนเกิน 0.4% + Auto Ground-Leveling (หมุนคีย์บอร์ดเอียง 38.3° วางราบ 0°) + Octree 320 + UV 2048px → ร่มพุ่ง 4.5→8.9/10 และคีย์บอร์ดพุ่ง 6.4→8.5/10!",
    },
    {
      id: "F15",
      phase: "E11 · Solved via WiSE-FT",
      tone: "teal",
      title_en: "Closed-Set Vocabulary Overfitting Under Full-Strength LoRA (λ=1.0)",
      title_th: "ภาวะ Closed-Set Overfitting เมื่อใช้ LoRA เต็มกำลัง (λ=1.0) บนคำไทยนอกคลัง",
      symptom_en: "While rsLoRA r=32 SFT (val_loss=0.074) boosted Task B CIELAB Recolor (0.770 → 0.924), OOD Thai nouns in Thai3D-Hard-25 dropped 88% → 60% (7 trap hits: 'พัดลม' snapped to training 'พัดสาน', 'กระบองเพชร' → 'กระบองไม้', 'ม้านั่ง' → 'ม้าน้ำ').",
      symptom_th: "แม้ rsLoRA r=32 SFT (val_loss=0.074) จะดัน Recolor พุ่ง (0.770 → 0.924) แต่คำไทย OOD ในชุดทดสอบปิดตายตกจาก 88% → 60% (เกิด 7 traps เช่น 'พัดลม' ไปทับ 'พัดสาน', 'กระบองเพชร' ไปทับ 'กระบองไม้')",
      root_cause_en: "2 full epochs of r=32 rsLoRA pushed weights too far from WePM-4B's open-world bilingual prior, collapsing unseen Thai prefixes onto the 128 memorized training templates (and saturating in-distribution GRPO reward to 1.000).",
      root_cause_th: "การเทรน 2 epoch เต็มดึงเวตออกห่างจากคลังคำศัพท์เปิดกว้างเดิมของ WePM-4B ทำให้คำไทยที่ไม่เคยเห็นถูกดูดเข้าหา 128 แม่แบบที่จำได้ (และทำให้รางวัล GRPO บนชุดเทรนเต็ม 1.000)",
      fix_en: "Applied 0-Unit WiSE-FT weight-space interpolation (W_base + λ·ΔW, CVPR 2022) across λ∈{0.0,0.25,0.45,0.60,1.0}: WiSE25 (λ=0.25) achieved best overall 0.876 (92% Route, 1.67% Leak — 14× lower!) & WiSE45 (λ=0.45) hit 98.1% Recolor F1!",
      fix_th: "แก้ด้วย WiSE-FT Weight Interpolation (W_base + λ·ΔW, CVPR 2022 · ใช้ 0 Colab Units): WiSE25 (λ=0.25) คว้าแชมป์รวม 0.876 (Route 92%, Leakage 1.67% ลด 14 เท่า!) และ WiSE45 (λ=0.45) ทำ Recolor F1 สูงสุด 98.1%!",
    },
    {
      id: "F16",
      phase: "E11 → E12 · Solved via Multi-Mesh",
      tone: "teal",
      title_en: "Single-UV CIELAB Color Spillover-vs-Dropout Tradeoff on Overlapping Shades",
      title_th: "ข้อจำกัดการทับซ้อนช่วงสี CIELAB บน Single-UV เมื่อเงาเข้มชนสีโลหะ/เบาะ (F16)",
      symptom_en: "Even when WiSE45 planned 6/6 exact clusters (F1=1.000, 0% VLM leakage) on Vespa multi-part recolor, wide σ_ab=22 spilled red onto chrome/headlight/seat (4.8/10); tightening σ_ab cleaned chrome/headlight (5.8/10) but dropped shadowed mint patches out of the mask.",
      symptom_th: "แม้ WiSE45 จะเลือก 6/6 คลัสเตอร์ถูก 100% บนเวสป้า แต่รัศมี Gaussian กว้าง (σ_ab=22) ทำให้สีแดงล้นเปื้อนไฟหน้า/โครเมียม (4.8/10) และพอบีบรัศมีแคบลง ไฟหน้าสะอาดขึ้น (5.8/10) แต่เงามิ้นต์บางส่วนหลุดจากมาสก์",
      root_cause_en: "On a single baked UV atlas, dark shadowed mint paint (#314640) shares the same low-chroma CIELAB neighborhood as chrome highlights and dark brown seat pixels, so pixel-color masking alone cannot separate distinct physical parts.",
      root_cause_th: "บน UV แผ่นเดียว สีเขียวมิ้นต์ในเงามืด (#314640) อยู่ใกล้ช่วงสี CIELAB เดียวกับโครเมียมและเบาะน้ำตาลเข้ม ทำให้การแบ่งด้วยสีพิกเซลล้วนแยกชิ้นส่วนที่สีใกล้กันได้ไม่ขาด",
      fix_en: "SOLVED in E12 (0 Colab Units, 0.30–0.48s M4 CPU): Built Welded-Manifold Shadow-Invariant CIELAB + Crease-Aware 3D Potts MRF (part_segmenter.py) that auto-splits 1-mesh .glb into K isolated Multi-Mesh sub-meshes with separate PBR textures. Part-Exact Recolor boosted Vespa 4.8 → 5.8 → 8.4/10 (+2.6 pts, matte-black seat, zero chrome/tire bleed, 0.95s + Voxel sync)!",
      fix_th: "แก้ขาดแล้วใน E12 (0 Colab Units · 0.30–0.48 วิบน M4 CPU): พัฒนา Welded-Manifold CIELAB + Crease-Aware 3D Potts MRF (part_segmenter.py) แยก 1-mesh เป็น Multi-Mesh แยกวัสดุอัตโนมัติ แล้วเปลี่ยนสีเฉพาะชิ้นส่วน ดันคะแนน Vespa พุ่ง 4.8 → 5.8 → 8.4/10 (+2.6 คะแนน เบาะดำด้าน ไฟหน้าโครเมียม/ล้อยางสะอาดกริบใน 0.95 วิ)!",
    },
    {
      id: "F13",
      phase: "E09 · Negative Result",
      tone: "danger",
      title_en: "Fundamental Spatial Hallucination Ceiling of Blind 7B Text→3D Code",
      title_th: "เพดานเชิงโครงสร้างของ Blind 7B Text→3D Code (E09 Negative Result)",
      symptom_en: "Despite fixing SigLIP reward alignment (Spearman ρ: -0.009 → +0.852) and reaching 90% compile / 91.7% Zero-Shot Pass@1, blind-label human QA scored only 2.22/10 (17/20 unseen shapes were unrecognizable blobs).",
      symptom_th: "แม้ตัวเลข Proxy จะพุ่ง (Spearman ρ: -0.009 → +0.852, Compile 90%) แต่เมื่อตรวจตาเปล่าแบบปิดป้ายชื่อจริงได้เพียง 2.22/10 (17/20 ชิ้นดูไม่ออกว่าเป็นอะไร)",
      root_cause_en: "Single-pass 7B LLMs cannot mentally project complex 3D non-convex coordinates from memory without visual grounding; pretty training-set grids (iconic_16) were hand-authored templates, not zero-shot 7B outputs.",
      root_cause_th: "โมเดล 7B แบบทายพิกัด (x,y,z) จากความจำตรง ๆ ไม่สามารถวางโครงสร้าง 3D ซับซ้อนที่มองไม่เห็นได้ (ภาพสวยตอนแรกคือชุดต้นแบบที่เขียนมือ ไม่ใช่ผล Zero-Shot 7B)",
      fix_en: "Pivoted to Pocket3D v9.5 Hybrid Neural-Symbolic Studio (WePM-4B Thai Architect → Z-Image-Turbo → Hunyuan3D + Multi-View UV + 0.27s Direct Voxel), leaping 1.4/10 → 8.94/10 with 0 Colab Units!",
      fix_th: "เปลี่ยนสถาปัตยกรรมสู่ Pocket3D v9.5 Hybrid (WePM-4B → Z-Image → Hunyuan3D + Multi-View UV + 0.27s Direct Voxel) พลิกคุณภาพจาก 1.4 → 8.94/10 โดยไม่ใช้ Colab Units!",
    },
    {
      id: "F14",
      phase: "E10 · Resolved in v9.5",
      tone: "teal",
      title_en: "Single-View UV Open-Bay White Leak, Homonym Traps & Back Smear",
      title_th: "ฉากหลังขาวรั่วเข้าช่องโปร่ง, คำกำกวมภาษาไทย ('พัดลม'→ดอกไม้) และสีซึมด้านหลัง",
      symptom_en: "Bookshelf open bays absorbed #FFFFFF studio background; Apple back showed harmonic smearing; 1-word Thai 'พัดลม' became a yellow flower; rembg cut out white robot visor.",
      symptom_th: "ชั้นหนังสือติดสีขาวจากช่องโปร่ง, แอปเปิ้ลด้านหลังเหมือนปาดสี, คำไทย 'พัดลม' ออกเป็นดอกไม้สีเหลือง และ rembg เจาะหน้ากากขาวหุ่นยนต์ทิ้ง",
      root_cause_en: "Single-view UV had no interior-void filter, no Back/Top views, and WePM-4B wasted prompt tokens on boilerplate instead of concrete physical 3D parts.",
      root_cause_th: "UV มุมเดียวขาดตัวแยกช่องโปร่งฉากขาว/ไม่มีภาพด้านหลังจริง และ WePM-4B แปลแค่คำสั้น ๆ 'a fan' แทนที่จะอธิบายโครงสร้างพัดลม",
      fix_en: "Built v9.5 Interior-Hole Stripper + rembg binary_fill_holes rescue + Multi-View (Front+Back+Top) Z-Image img2img UV fusion + Concrete 3D Prompting: Bookshelf 3.5→9.0, Apple 4.5→9.2, Fan 0→8.5, Robot visor rescued (IoU 0.876)!",
      fix_th: "อัปเกรดเป็น v9.5 ตัดช่องโปร่งฉากขาว + กู้พื้นผิวขาว 3D + วาด Multi-View Back/Top จริง + แตกโครงสร้างชิ้นส่วน 3D: ชั้นหนังสือ 3.5→9.0, แอปเปิ้ล 4.5→9.2, พัดลม 0→8.5, หน้ากากหุ่นยนต์ครบ!",
    },
  ];
  const allFails = [...EXTRA_FAILS, ...(data.honest_failures || [])];
  grid.innerHTML = allFails
    .map((f) => {
      const tagTone = f.tone || (f.id === "F05" ? "teal" : (f.id === "F02" ? "danger" : "warn"));
      const cls = tagTone === "teal" ? "is-breakthrough" : (tagTone === "danger" ? "is-critical" : "");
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
  const res = await fetch(`./data/showcase_data.json?v=${Date.now()}`);
  globalData = await res.json();

  renderHeroSpark(document.getElementById("hero-spark"), globalData.progression_simready10);
  liveController = initLiveStudio(getLang, openLightbox, () => {
    if (cmpController) cmpController.refreshLanguage();
  });
  scController = initStatechart(globalData, getLang, openLightbox);
  cmpController = initComparator3D(
    globalData,
    getLang,
    openLightbox,
    (recipe) => {
      if (liveController && liveController.loadExternalRecipe) {
        liveController.loadExternalRecipe(recipe);
      }
    },
    () => Boolean(liveController && liveController.isOnline && liveController.isOnline())
  );

  // Track A v5 (E07)
  renderV5MatchedChart(globalData);
  renderV5LossChart(globalData);
  renderV5QuantTable(globalData);
  renderV5BenchmarkTable(globalData);
  renderV5AuditGrids(globalData);

  // Phase 7 (E06)
  renderPhase7ShootoutChart(globalData);
  renderPhase7CrossTable(globalData);

  // Phase 6 (E05) & Full Progression
  initProgressionChart(globalData);
  renderPhase6Table(globalData);

  // Phase 4 (E04)
  renderDumbbellChart(globalData);
  renderPhase4Table(globalData);

  // Phase 2-3 (E02-E03)
  initPhase2LossChart(globalData);
  renderPhase2Table(globalData);
  initPhase3GrpoChart(globalData);
  renderRetentionTable(globalData);

  // All Figures & Honest Failures (F01-F10)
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
  console.error("Pocket3D Showcase v2 boot error:", err);
});
