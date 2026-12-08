// Phase 8 — Live Local Parametric 3D Studio + RAG-Remix + Local M4 AI Generator
// Reuses vendored Three.js StudioViewport for live ~50-150ms parametric .glb rebuilds.

import { StudioViewport } from "./viewer3d.js";

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function initLiveStudio(getLang, openLightbox) {
  const stageEl = document.getElementById("live-stage");
  const statusEl = document.getElementById("live-stage-status");
  if (!stageEl || !statusEl) return null;

  const vp = new StudioViewport(stageEl, statusEl);
  let prevTime = performance.now();
  function animate(now) {
    const dt = Math.min((now - prevTime) / 1000, 0.1);
    prevTime = now;
    vp.tick(dt);
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);

  // State
  let apiOnline = false;
  let serverStatus = null;
  let presets = [];
  let activePreset = null;
  let baseCode = "";
  let currentCode = "";
  let currentParams = [];
  let overrides = {};
  let currentGlbUrl = null;
  let rebuildTimer = null;
  let rebuildSeq = 0;
  let activeBenchTab = "tune"; // "tune" | "rag" | "gen"
  let ragMode = "fast"; // "fast" | "neural"
  let ragLastHits = [];
  let uploadedImageB64 = null;
  let activeJobTimer = null;
  let historyItems = [];

  // DOM refs
  const offlineBanner = document.getElementById("live-offline-banner");
  const enginePill = document.getElementById("live-engine-pill");
  const presetStrip = document.getElementById("live-preset-strip");
  const presetDesc = document.getElementById("live-preset-desc");
  const slidersWrap = document.getElementById("live-sliders-wrap");
  const codeEditor = document.getElementById("live-code-editor");
  const codeWrap = document.getElementById("live-code-wrap");
  const errorBox = document.getElementById("live-error-box");
  const telBuildMs = document.getElementById("live-tel-ms");
  const telMeshes = document.getElementById("live-tel-meshes");
  const telFaces = document.getElementById("live-tel-faces");
  const telExtents = document.getElementById("live-tel-extents");
  const btnDownloadGlb = document.getElementById("live-btn-dl-glb");
  const btnDownloadPy = document.getElementById("live-btn-dl-py");

  // RAG DOM refs
  const ragInput = document.getElementById("live-rag-input");
  const ragBtnSearch = document.getElementById("live-rag-search-btn");
  const ragResultsEl = document.getElementById("live-rag-results");
  const ragStatusEl = document.getElementById("live-rag-status");

  // AI Gen DOM refs
  const genModelSelect = document.getElementById("live-gen-model");
  const genItersSelect = document.getElementById("live-gen-iters");
  const genPromptInput = document.getElementById("live-gen-prompt");
  const genFileInput = document.getElementById("live-gen-file");
  const genDropzone = document.getElementById("live-gen-dropzone");
  const genPreviewWrap = document.getElementById("live-gen-img-preview-wrap");
  const genPreviewImg = document.getElementById("live-gen-img-preview");
  const genClearImgBtn = document.getElementById("live-gen-clear-img");
  const genStartBtn = document.getElementById("live-gen-start-btn");
  const genProgressCard = document.getElementById("live-gen-progress");

  // History DOM refs
  const historyCountEl = document.getElementById("live-history-count");
  const historyListEl = document.getElementById("live-history-list");
  const historyRefreshBtn = document.getElementById("live-btn-refresh-history");

  function setError(msg) {
    if (!msg) {
      errorBox.style.display = "none";
      errorBox.textContent = "";
    } else {
      errorBox.style.display = "block";
      errorBox.textContent = msg;
    }
  }

  function updateEnginePill(busy = false) {
    const th = getLang() === "th";
    if (!apiOnline) {
      enginePill.className = "tag tag-warn";
      enginePill.textContent = th ? "โหมดอ่านอย่างเดียว (เปิดด้วย serve.py)" : "Static Mode (run serve.py)";
      return;
    }
    if (busy) {
      enginePill.className = "tag tag-indigo";
      enginePill.textContent = th ? "กำลังคอมไพล์ 3D..." : "Compiling .glb...";
      return;
    }
    const warm = serverStatus && serverStatus.warm_blender_ready;
    enginePill.className = "tag tag-emerald";
    enginePill.textContent = warm
      ? (th ? "Blender พร้อม (~0.1 วิ)" : "Warm Blender Ready (~0.1s)")
      : (th ? "Studio API พร้อม" : "Live Studio API Ready");
  }

  function renderTelemetry(res) {
    if (!res || !res.ok) return;
    telBuildMs.textContent = res.build_ms != null ? `${Math.round(res.build_ms)} ms` : "—";
    telMeshes.textContent = res.mesh_count != null ? String(res.mesh_count) : "—";
    telFaces.textContent = res.faces != null ? Number(res.faces).toLocaleString() : "—";
    if (Array.isArray(res.extents_mm) && res.extents_mm.length === 3) {
      telExtents.textContent = `${res.extents_mm[0]} × ${res.extents_mm[1]} × ${res.extents_mm[2]} mm`;
    } else {
      telExtents.textContent = "—";
    }
  }

  async function runRebuild({ codeToBuild, paramOverrides = null, preserveRotation = true } = {}) {
    if (!apiOnline) return;
    const mySeq = ++rebuildSeq;
    updateEnginePill(true);
    setError("");
    if (!preserveRotation) {
      statusEl.textContent = getLang() === "th" ? "กำลังคอมไพล์โมเดล 3D..." : "Compiling 3D mesh...";
      statusEl.style.display = "flex";
    }
    try {
      const resp = await fetch("/api/rebuild", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          code: codeToBuild ?? baseCode,
          overrides: paramOverrides ?? overrides,
        }),
      });
      const data = await resp.json();
      if (mySeq !== rebuildSeq) return;
      updateEnginePill(false);
      if (!data.ok) {
        setError(data.error || "Build failed");
        return;
      }
      currentCode = data.code || codeToBuild || baseCode;
      codeEditor.value = currentCode;
      currentGlbUrl = data.glb_url;
      btnDownloadGlb.disabled = !currentGlbUrl;
      renderTelemetry(data);
      if (serverStatus) serverStatus.warm_blender_ready = true;
      updateEnginePill(false);
      await vp.loadGLB(data.glb_url, { preserveRotation });
    } catch (err) {
      if (mySeq !== rebuildSeq) return;
      updateEnginePill(false);
      setError(`Network/Server error: ${err.message}`);
    }
  }

  function scheduleRebuild() {
    if (rebuildTimer) clearTimeout(rebuildTimer);
    rebuildTimer = setTimeout(() => {
      runRebuild({ codeToBuild: baseCode, paramOverrides: overrides, preserveRotation: true });
    }, 150);
  }

  function renderSliders(params) {
    currentParams = params || [];
    const th = getLang() === "th";
    if (!currentParams.length) {
      slidersWrap.innerHTML = `<p class="live-empty-note">${
        th
          ? "ไม่พบตัวแปรตัวเลขหรือสีในโค้ดนี้ — กดเปิดแก้ไขโค้ด Python ด้านล่างได้โดยตรง"
          : "No numeric or color parameters detected — open the Python code editor below to edit directly."
      }</p>`;
      return;
    }

    const nums = currentParams.filter((p) => p.kind === "number");
    const mats = currentParams.filter((p) => p.kind === "material" || p.kind === "color");

    let html = "";
    if (nums.length) {
      html += `<div class="param-section-label">${
        th ? `ปรับขนาดและสัดส่วน (${nums.length})` : `Dimensions & Geometry (${nums.length})`
      }</div><div class="param-grid">`;
      for (const p of nums) {
        const val = overrides[p.id] !== undefined ? overrides[p.id] : p.value;
        html += `
          <div class="param-row">
            <div class="param-head">
              <span class="param-label"><strong>${escapeHtml(p.label)}</strong> <small>${escapeHtml(p.group)}</small></span>
              <span class="param-val tabular" data-val-for="${escapeHtml(p.id)}">${escapeHtml(val)}</span>
            </div>
            <input
              type="range"
              class="param-slider"
              data-param-id="${escapeHtml(p.id)}"
              data-is-int="${p.is_int ? "1" : "0"}"
              min="${p.min}"
              max="${p.max}"
              step="${p.step}"
              value="${val}"
              aria-label="${escapeHtml(p.group + " " + p.label)}"
            />
          </div>`;
      }
      html += `</div>`;
    }

    if (mats.length) {
      // Group materials + colors by part name
      const byPart = new Map();
      for (const m of mats) {
        if (!byPart.has(m.group)) byPart.set(m.group, {});
        byPart.get(m.group)[m.kind] = m;
      }
      html += `<div class="param-section-label" style="margin-top:14px">${
        th ? `วัสดุและสีพื้นผิว (${byPart.size} ชิ้นส่วน)` : `Materials & Colors (${byPart.size} Parts)`
      }</div><div class="mat-grid">`;
      for (const [partName, pair] of byPart.entries()) {
        const matP = pair.material;
        const colP = pair.color;
        const curMat = matP ? (overrides[matP.id] ?? matP.value) : null;
        const curCol = colP ? (overrides[colP.id] ?? colP.value) : null;
        html += `<div class="mat-row">
          <span class="mat-part-name">${escapeHtml(partName)}</span>
          <div class="mat-controls">`;
        if (matP) {
          html += `<select class="mat-select" data-param-id="${escapeHtml(matP.id)}" aria-label="${escapeHtml(partName)} material">
            ${(matP.options || [])
              .map((opt) => `<option value="${escapeHtml(opt)}" ${opt === curMat ? "selected" : ""}>${escapeHtml(opt)}</option>`)
              .join("")}
          </select>`;
        }
        if (colP) {
          html += `<label class="color-chip" title="${escapeHtml(partName)} color">
            <input type="color" class="color-input" data-param-id="${escapeHtml(colP.id)}" value="${escapeHtml(curCol)}" />
            <span class="mono color-hex" data-val-for="${escapeHtml(colP.id)}">${escapeHtml(curCol)}</span>
          </label>`;
        }
        html += `</div></div>`;
      }
      html += `</div>`;
    }

    slidersWrap.innerHTML = html;

    // Bind live events
    slidersWrap.querySelectorAll(".param-slider").forEach((inp) => {
      inp.addEventListener("input", () => {
        const pid = inp.getAttribute("data-param-id");
        const isInt = inp.getAttribute("data-is-int") === "1";
        const num = isInt ? parseInt(inp.value, 10) : parseFloat(inp.value);
        overrides[pid] = num;
        const valEl = slidersWrap.querySelector(`[data-val-for="${CSS.escape(pid)}"]`);
        if (valEl) valEl.textContent = String(num);
        scheduleRebuild();
      });
    });

    slidersWrap.querySelectorAll(".mat-select").forEach((sel) => {
      sel.addEventListener("change", () => {
        const pid = sel.getAttribute("data-param-id");
        overrides[pid] = sel.value;
        scheduleRebuild();
      });
    });

    slidersWrap.querySelectorAll(".color-input").forEach((inp) => {
      inp.addEventListener("input", () => {
        const pid = inp.getAttribute("data-param-id");
        overrides[pid] = inp.value;
        const valEl = slidersWrap.querySelector(`[data-val-for="${CSS.escape(pid)}"]`);
        if (valEl) valEl.textContent = inp.value;
        scheduleRebuild();
      });
    });
  }

  async function loadRecipe({ id, name_en, name_th, desc_en, desc_th, code, params }, { switchToTune = false } = {}) {
    activePreset = { id, name_en, name_th, desc_en, desc_th };
    baseCode = code;
    currentCode = code;
    overrides = {};
    codeEditor.value = code;
    updatePresetHighlight();
    updatePresetDesc();

    let resolvedParams = params;
    if (!resolvedParams && apiOnline) {
      const r = await fetch("/api/parse-params", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code }),
      });
      const pd = await r.json();
      resolvedParams = pd.params || [];
    }
    renderSliders(resolvedParams || []);
    if (switchToTune) setBenchTab("tune");
    await runRebuild({ codeToBuild: baseCode, paramOverrides: {}, preserveRotation: false });
  }

  function updatePresetHighlight() {
    if (!presetStrip) return;
    presetStrip.querySelectorAll(".preset-pill").forEach((btn) => {
      btn.classList.toggle("active", activePreset && btn.getAttribute("data-preset-id") === activePreset.id);
    });
  }

  function updatePresetDesc() {
    if (!presetDesc || !activePreset) return;
    const th = getLang() === "th";
    presetDesc.textContent = th ? (activePreset.desc_th || activePreset.desc_en || "") : (activePreset.desc_en || "");
  }

  function renderPresets() {
    const th = getLang() === "th";
    presetStrip.innerHTML = presets
      .map((p) => {
        const active = activePreset && activePreset.id === p.id ? "active" : "";
        const lbl = th ? p.name_th : p.name_en;
        const badge = p.category === "starter" ? "★" : "●";
        return `<button class="preset-pill ${active}" data-preset-id="${escapeHtml(p.id)}" title="${escapeHtml(p.family)}">
          <span class="preset-dot">${badge}</span>
          <span>${escapeHtml(lbl)}</span>
        </button>`;
      })
      .join("");

    presetStrip.querySelectorAll(".preset-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.getAttribute("data-preset-id");
        const found = presets.find((x) => x.id === pid);
        if (found) loadRecipe(found);
      });
    });
    updatePresetDesc();
  }

  // ------------------------------------------------------------------ Bench Tabs
  function setBenchTab(tabKey) {
    activeBenchTab = tabKey;
    document.querySelectorAll(".bench-tab-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-bench-tab") === tabKey);
    });
    document.querySelectorAll(".bench-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `bench-panel-${tabKey}`);
    });
    if (tabKey === "rag" && ragLastHits.length === 0 && apiOnline) {
      runRagSearch("");
    }
    if (tabKey === "history" && apiOnline) {
      fetchHistory();
    }
  }

  // ------------------------------------------------------------------ Persistent Generated History
  async function fetchHistory() {
    if (!apiOnline) return;
    try {
      const resp = await fetch("/api/history");
      const data = await resp.json();
      if (data.ok) {
        historyItems = data.items || [];
        if (historyCountEl) historyCountEl.textContent = String(historyItems.length);
        renderHistory();
      }
    } catch (err) {
      console.error("History fetch error:", err);
    }
  }

  function renderHistory() {
    if (!historyListEl) return;
    const th = getLang() === "th";
    if (!historyItems.length) {
      historyListEl.innerHTML = `<div class="live-empty-note" style="padding:16px;border:1px dashed var(--rule-strong);border-radius:8px;text-align:center">
        ${
          th
            ? "ยังไม่มีงานที่ AI ปั้นเก็บไว้ — ลองไปที่แท็บ \"3. AI ปั้นสด\" เพื่อสร้างโมเดลแรกบน M4 ได้เลยครับ"
            : "No saved AI generations yet — open tab \"3. AI Gen\" to create your first local M4 3D model."
        }
      </div>`;
      return;
    }

    historyListEl.innerHTML = historyItems
      .map((item, idx) => {
        const passTag = item.best_build_ok
          ? `<span class="tag tag-emerald">PASS · C=${item.best_composite.toFixed(2)} · ${item.mesh_count}m / ${item.faces.toLocaleString()}f</span>`
          : `<span class="tag tag-warn">FAIL · R=${item.best_reward.toFixed(2)}</span>`;
        const thumbs = `
          <div class="hist-thumbs">
            ${
              item.input_image_url
                ? `<div class="hist-thumb-slot" data-hist-lightbox="${escapeHtml(item.input_image_url)}" data-hist-cap="${escapeHtml(item.prompt)} (Input 2D)">
                    <img src="${escapeHtml(item.input_image_url)}" alt="Input 2D" loading="lazy" />
                    <span class="hist-thumb-lbl">${th ? "ภาพต้นฉบับ" : "Input 2D"}</span>
                  </div>`
                : ""
            }
            ${
              item.render_url
                ? `<div class="hist-thumb-slot" data-hist-lightbox="${escapeHtml(item.render_url)}" data-hist-cap="${escapeHtml(item.prompt)} (4-View Render)">
                    <img src="${escapeHtml(item.render_url)}" alt="4-View Render" loading="lazy" />
                    <span class="hist-thumb-lbl">4-View 3D</span>
                  </div>`
                : `<div class="hist-thumb-slot hist-thumb-empty"><span>${th ? "ไม่มีภาพเรนเดอร์" : "No render"}</span></div>`
            }
          </div>`;

        return `
          <article class="hist-card">
            <div class="hist-card-head">
              <div class="hist-title-col">
                <strong class="hist-title" title="${escapeHtml(item.prompt)}">${escapeHtml(item.prompt)}</strong>
                <span class="mono hist-meta">${escapeHtml(item.model)} · ${escapeHtml(item.created_at)} · ${item.total_seconds.toFixed(1)}s</span>
              </div>
              <button class="hist-del-btn" data-hist-del="${escapeHtml(item.job_id)}" title="${th ? "ลบรายการนี้" : "Delete"}">&times;</button>
            </div>
            ${thumbs}
            <div class="hist-status-row">${passTag}</div>
            <div class="hist-actions">
              <button class="btn btn-sm btn-primary" data-hist-load="${idx}" ${!item.glb_url && !item.code ? "disabled" : ""}>
                ${th ? "โหลดขึ้นเวที 3D & สไลเดอร์" : "Load in 3D & Sliders"}
              </button>
              ${
                item.glb_url
                  ? `<a class="btn btn-sm" href="${escapeHtml(item.glb_url)}" download="${escapeHtml(item.job_id)}.glb">.glb</a>`
                  : ""
              }
            </div>
          </article>`;
      })
      .join("");

    historyListEl.querySelectorAll("[data-hist-lightbox]").forEach((el) => {
      el.addEventListener("click", () => {
        openLightbox(el.getAttribute("data-hist-lightbox"), el.getAttribute("data-hist-cap"));
      });
    });

    historyListEl.querySelectorAll("[data-hist-load]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const item = historyItems[parseInt(btn.getAttribute("data-hist-load"), 10)];
        if (!item) return;
        activePreset = {
          id: item.job_id,
          name_en: `History: ${item.prompt}`,
          name_th: `ประวัติ: ${item.prompt}`,
          desc_en: `Generated locally with ${item.model} (${item.total_seconds.toFixed(1)}s, C=${item.best_composite.toFixed(2)}). Edit sliders or Python code below!`,
          desc_th: `สร้างด้วย ${item.model} บนเครื่อง (${item.total_seconds.toFixed(1)} วิ, C=${item.best_composite.toFixed(2)}) — ปรับสไลเดอร์หรือแก้โค้ดต่อได้ทันที!`,
        };
        baseCode = item.code || "";
        currentCode = baseCode;
        overrides = {};
        codeEditor.value = baseCode;
        updatePresetHighlight();
        updatePresetDesc();
        renderSliders(item.params || []);
        setError("");
        if (item.glb_url) {
          currentGlbUrl = item.glb_url;
          btnDownloadGlb.disabled = false;
          telBuildMs.textContent = `${item.total_seconds.toFixed(1)}s AI`;
          telMeshes.textContent = String(item.mesh_count || "—");
          telFaces.textContent = item.faces ? item.faces.toLocaleString() : "—";
          telExtents.textContent = "Loaded from History";
          await vp.loadGLB(item.glb_url, { preserveRotation: false });
        } else if (baseCode) {
          await runRebuild({ codeToBuild: baseCode, paramOverrides: {}, preserveRotation: false });
        }
      });
    });

    historyListEl.querySelectorAll("[data-hist-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const jid = btn.getAttribute("data-hist-del");
        await fetch("/api/history/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_id: jid }),
        });
        await fetchHistory();
      });
    });
  }

  // ------------------------------------------------------------------ RAG-Remix
  async function runRagSearch(queryText) {
    if (!apiOnline) return;
    const th = getLang() === "th";
    ragBtnSearch.disabled = true;
    ragStatusEl.textContent =
      ragMode === "neural"
        ? (th ? "กำลังค้นหาด้วย WePM-4B Mode E 256-d บน M4 (~8–12 วิ)..." : "Embedding query with local WePM-4B Mode E 256-d (~8-12s)...")
        : (th ? "กำลังค้นหาคลัง 3D 120 ชิ้น..." : "Searching 120 local 3D recipes...");

    try {
      const resp = await fetch("/api/rag-search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: queryText, top_k: 8, mode: ragMode }),
      });
      const data = await resp.json();
      ragBtnSearch.disabled = false;
      if (!data.ok) {
        ragStatusEl.textContent = data.error || "RAG search failed";
        return;
      }
      ragLastHits = data.hits || [];
      if (data.mode === "neural_256d") {
        ragStatusEl.textContent = th
          ? `Mode E (${data.model}) พบ ${ragLastHits.length} ชิ้นใน ${data.elapsed_s} วิ (${data.peak_memory_gib} GiB RAM)`
          : `Mode E (${data.model}): ${ragLastHits.length} matches in ${data.elapsed_s}s (${data.peak_memory_gib} GiB RAM)`;
      } else if (data.fallback) {
        ragStatusEl.textContent = th
          ? "ไม่พบคำตรงตัว — แสดงตัวแทนหลากหลายหมวดหมู่แทน (ลองสลับเป็นโหมด Neural 256-d ได้ครับ)"
          : "No exact keyword hit — showing diverse categories (try Neural 256-d mode for semantic search).";
      } else {
        ragStatusEl.textContent = th
          ? `พบ ${ragLastHits.length} สูตรจากคลัง 120 ชิ้น (กด "โหลดและปรับแต่ง" เพื่อดึงเข้าสไลเดอร์ทันที)`
          : `Found ${ragLastHits.length} recipes from 120 indexed assets — click Load & Remix to edit sliders live.`;
      }
      renderRagHits();
    } catch (err) {
      ragBtnSearch.disabled = false;
      ragStatusEl.textContent = `Search error: ${err.message}`;
    }
  }

  function renderRagHits() {
    const th = getLang() === "th";
    if (!ragLastHits.length) {
      ragResultsEl.innerHTML = "";
      return;
    }
    ragResultsEl.innerHTML = ragLastHits
      .map(
        (h, i) => `
      <div class="rag-card">
        <div class="rag-thumb-box">
          ${h.thumb_url ? `<img src="${escapeHtml(h.thumb_url)}" alt="${escapeHtml(h.name)}" loading="lazy" />` : `<div class="rag-thumb-ph">3D</div>`}
          <span class="rag-score tabular">${Math.round((h.similarity || 0) * 100)}%</span>
        </div>
        <div class="rag-card-body">
          <div class="rag-card-title" title="${escapeHtml(h.name)}">${escapeHtml(h.name)}</div>
          <div class="rag-card-meta">
            <span class="tag tag-neutral">${escapeHtml(h.family)}</span>
            <span class="mono" style="font-size:11px;color:var(--ink-muted)">${h.params_count} params</span>
          </div>
          <button class="btn btn-sm btn-primary rag-load-btn" data-rag-idx="${i}">
            ${th ? "โหลดและปรับแต่ง (Remix)" : "Load & Remix"}
          </button>
        </div>
      </div>`
      )
      .join("");

    ragResultsEl.querySelectorAll(".rag-load-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.getAttribute("data-rag-idx"), 10);
        const hit = ragLastHits[idx];
        if (!hit || !hit.code) return;
        loadRecipe(
          {
            id: hit.id,
            name_en: hit.name,
            name_th: hit.name,
            desc_en: `Remixed from local 3D Asset RAG (${hit.family}, ${hit.params_count} auto-detected controls).`,
            desc_th: `ดึงมาจากคลัง 3D Asset RAG (${hit.family}, พบ ${hit.params_count} ตัวแปรปรับขนาด/สีสด)`,
            code: hit.code,
          },
          { switchToTune: true }
        );
      });
    });
  }

  // ------------------------------------------------------------------ Local AI Generate
  function renderModelsDropdown() {
    if (!serverStatus || !serverStatus.models) return;
    const th = getLang() === "th";
    const curVal = genModelSelect.value;
    genModelSelect.innerHTML = serverStatus.models
      .map((m) => {
        const lbl = `${th ? m.label_th : m.label_en} · ${m.badge}`;
        const sel = curVal ? (m.id === curVal ? "selected" : "") : (m.is_default ? "selected" : "");
        return `<option value="${escapeHtml(m.id)}" ${sel}>${escapeHtml(lbl)}</option>`;
      })
      .join("");
  }

  function renderJobProgress(job) {
    const th = getLang() === "th";
    genProgressCard.style.display = "block";
    if (job.status === "error") {
      genProgressCard.innerHTML = `
        <div class="gen-prog-head">
          <span class="tag tag-danger">${th ? "เกิดข้อผิดพลาด" : "Error"}</span>
        </div>
        <p class="gen-prog-msg">${escapeHtml(job.error || "Unknown error")}</p>`;
      return;
    }

    const step = job.step || 1;
    const total = job.total_steps || 4;
    const pct = Math.min(100, Math.round((step / total) * 100));
    const stageText = th ? (job.stage_th || job.stage_en) : (job.stage_en || "");

    let attemptsHtml = "";
    if (Array.isArray(job.attempts) && job.attempts.length) {
      attemptsHtml = `<div class="gen-attempts-list">
        ${job.attempts
          .map((a) => {
            const cls = a.build_ok ? "tag-emerald" : "tag-warn";
            const status = a.build_ok
              ? `PASS · ${a.mesh_count}m / ${a.faces}f · C=${a.composite.toFixed(2)}`
              : `RETRY · ${escapeHtml((a.error || "failed").slice(0, 58))}`;
            return `<div class="gen-attempt-row">
              <span class="mono" style="font-size:11px">#${a.attempt} (${a.gen_seconds}s)</span>
              <span class="tag ${cls}">${status}</span>
            </div>`;
          })
          .join("")}
      </div>`;
    }

    let actionRow = "";
    if (job.status === "done") {
      actionRow = `<div class="gen-done-meta">
        <span><strong>${escapeHtml(job.model || "")}</strong> · ${job.total_seconds}s · ${job.peak_memory_gib} GiB Metal RAM</span>
        ${
          job.render_url
            ? `<button class="btn btn-sm" id="live-gen-open-4view">${th ? "ดูภาพ 4-View" : "Open 4-View"}</button>`
            : ""
        }
      </div>`;
    }

    genProgressCard.innerHTML = `
      <div class="gen-prog-head">
        <span class="tag ${job.status === "done" ? (job.best_build_ok ? "tag-emerald" : "tag-warn") : "tag-indigo"}">
          ${job.status === "done" ? (th ? "เสร็จสิ้น" : "Completed") : (th ? `ขั้นที่ ${step}/${total}` : `Step ${step}/${total}`)}
        </span>
        <span class="mono" style="font-size:11px;color:var(--ink-muted)">${pct}%</span>
      </div>
      <div class="gen-bar-track"><div class="gen-bar-fill" style="width:${pct}%"></div></div>
      <p class="gen-prog-msg">${escapeHtml(stageText)}</p>
      ${attemptsHtml}
      ${actionRow}
    `;

    const btn4v = document.getElementById("live-gen-open-4view");
    if (btn4v && job.render_url) {
      btn4v.addEventListener("click", () => openLightbox(job.render_url, `Local M4 Generated · ${job.model}`));
    }
  }

  async function startLocalGeneration() {
    if (!apiOnline) return;
    const prompt = (genPromptInput.value || "").trim();
    if (!prompt && !uploadedImageB64) {
      setError(getLang() === "th" ? "กรุณาพิมพ์คำอธิบายวัตถุหรืออัปโหลดภาพ 2D ก่อนครับ" : "Please enter an object description or upload a 2D image first.");
      return;
    }
    setError("");
    genStartBtn.disabled = true;
    try {
      const resp = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prompt || "3D object from image",
          image_b64: uploadedImageB64,
          model_id: genModelSelect.value,
          max_iters: parseInt(genItersSelect.value || "3", 10),
        }),
      });
      const startData = await resp.json();
      if (!startData.ok) {
        genStartBtn.disabled = false;
        setError(startData.error || "Failed to start generation job.");
        return;
      }
      const jobId = startData.job_id;
      renderJobProgress({ status: "running", step: 1, total_steps: 4, stage_en: "Starting local M4 MLX studio...", stage_th: "กำลังเริ่มระบบ Local M4 MLX..." });

      if (activeJobTimer) clearInterval(activeJobTimer);
      activeJobTimer = setInterval(async () => {
        try {
          const jr = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
          const job = await jr.json();
          renderJobProgress(job);
          if (job.status === "done" || job.status === "error") {
            clearInterval(activeJobTimer);
            activeJobTimer = null;
            genStartBtn.disabled = false;
            if (job.status === "done" && job.code) {
              activePreset = {
                id: jobId,
                name_en: `AI Generated: ${prompt || "Image"}`,
                name_th: `AI สร้างสด: ${prompt || "จากภาพ"}`,
                desc_en: `Generated locally on M4 (${job.model}) in ${job.total_seconds}s — edit sliders or code below!`,
                desc_th: `สร้างสดออฟไลน์บน M4 (${job.model}) ใน ${job.total_seconds} วิ — ปรับสไลเดอร์หรือแก้โค้ดต่อได้ทันที!`,
              };
              baseCode = job.code;
              currentCode = job.code;
              overrides = {};
              codeEditor.value = job.code;
              renderSliders(job.params || []);
              updatePresetHighlight();
              updatePresetDesc();
              if (job.glb_url) {
                currentGlbUrl = job.glb_url;
                btnDownloadGlb.disabled = false;
                await vp.loadGLB(job.glb_url, { preserveRotation: false });
              }
            }
            fetchHistory();
          }
        } catch (pollErr) {
          console.error("Job poll error:", pollErr);
        }
      }, 1400);
    } catch (err) {
      genStartBtn.disabled = false;
      setError(`Generation error: ${err.message}`);
    }
  }

  function handleImageFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = () => {
      uploadedImageB64 = reader.result;
      genPreviewImg.src = uploadedImageB64;
      genPreviewWrap.style.display = "flex";
    };
    reader.readAsDataURL(file);
  }

  // ------------------------------------------------------------------ Wire Toolbar & Controls
  document.querySelectorAll("[data-live-mat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.getAttribute("data-live-mat");
      vp.setMode(m);
      document.querySelectorAll("[data-live-mat]").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  const btnSpin = document.getElementById("live-btn-spin");
  btnSpin.addEventListener("click", () => {
    vp.autoSpin = !vp.autoSpin;
    btnSpin.classList.toggle("active", vp.autoSpin);
  });

  document.getElementById("live-btn-reset-cam").addEventListener("click", () => vp.resetCamera());

  const btnToggleCode = document.getElementById("live-btn-toggle-code");
  btnToggleCode.addEventListener("click", () => {
    const open = codeWrap.classList.toggle("open");
    btnToggleCode.classList.toggle("active", open);
  });

  document.getElementById("live-btn-compile-code").addEventListener("click", async () => {
    const edited = codeEditor.value;
    baseCode = edited;
    overrides = {};
    const pr = await fetch("/api/parse-params", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: edited }),
    }).then((r) => r.json());
    if (pr.ok) renderSliders(pr.params || []);
    await runRebuild({ codeToBuild: edited, paramOverrides: {}, preserveRotation: true });
  });

  document.getElementById("live-btn-reset-params").addEventListener("click", () => {
    overrides = {};
    renderSliders(currentParams);
    runRebuild({ codeToBuild: baseCode, paramOverrides: {}, preserveRotation: true });
  });

  btnDownloadGlb.addEventListener("click", () => {
    if (!currentGlbUrl) return;
    const a = document.createElement("a");
    a.href = currentGlbUrl;
    a.download = `${(activePreset?.id || "pocket3d_model").replace(/[^a-z0-9_-]/gi, "_")}.glb`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  });

  btnDownloadPy.addEventListener("click", () => {
    if (!currentCode) return;
    const blob = new Blob([currentCode], { type: "text/x-python;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(activePreset?.id || "pocket3d_model").replace(/[^a-z0-9_-]/gi, "_")}.py`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });

  document.querySelectorAll(".bench-tab-btn").forEach((b) => {
    b.addEventListener("click", () => setBenchTab(b.getAttribute("data-bench-tab")));
  });

  // RAG events
  ragBtnSearch.addEventListener("click", () => runRagSearch(ragInput.value));
  ragInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runRagSearch(ragInput.value);
  });
  document.querySelectorAll("[data-rag-mode]").forEach((b) => {
    b.addEventListener("click", () => {
      ragMode = b.getAttribute("data-rag-mode");
      document.querySelectorAll("[data-rag-mode]").forEach((x) => x.classList.toggle("active", x === b));
    });
  });
  document.querySelectorAll("[data-rag-chip]").forEach((c) => {
    c.addEventListener("click", () => {
      ragInput.value = c.getAttribute("data-rag-chip");
      runRagSearch(ragInput.value);
    });
  });

  // AI Gen events
  genStartBtn.addEventListener("click", startLocalGeneration);
  genDropzone.addEventListener("click", () => genFileInput.click());
  genFileInput.addEventListener("change", () => {
    if (genFileInput.files && genFileInput.files[0]) handleImageFile(genFileInput.files[0]);
  });
  genDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    genDropzone.classList.add("drag-over");
  });
  genDropzone.addEventListener("dragleave", () => genDropzone.classList.remove("drag-over"));
  genDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    genDropzone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleImageFile(e.dataTransfer.files[0]);
  });
  genClearImgBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    uploadedImageB64 = null;
    genFileInput.value = "";
    genPreviewWrap.style.display = "none";
  });

  // History events
  if (historyRefreshBtn) {
    historyRefreshBtn.addEventListener("click", fetchHistory);
  }

  // ------------------------------------------------------------------ Initial Boot
  async function connectBackend() {
    try {
      const resp = await fetch("/api/status");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      serverStatus = await resp.json();
      apiOnline = Boolean(serverStatus && serverStatus.live_api);
      offlineBanner.style.display = apiOnline ? "none" : "flex";
      updateEnginePill(false);
      renderModelsDropdown();

      const preResp = await fetch("/api/presets");
      const preData = await preResp.json();
      presets = preData.presets || [];
      renderPresets();
      fetchHistory();
      if (presets.length) {
        await loadRecipe(presets[0]);
      }
    } catch (_err) {
      apiOnline = false;
      offlineBanner.style.display = "flex";
      updateEnginePill(false);
      statusEl.textContent = "Run `python3 web/serve.py` for Live Rebuild";
    }
  }

  connectBackend();

  return {
    refreshLanguage() {
      updateEnginePill(false);
      renderPresets();
      renderSliders(currentParams);
      renderRagHits();
      renderModelsDropdown();
      renderHistory();
    },
  };
}
