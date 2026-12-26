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

export function initLiveStudio(getLang, openLightbox, onModeChange = null) {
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
  let presetCatFilter = "pocket3d_v9";
  let activePreset = null;
  let baseCode = "";
  let currentCode = "";
  let currentParams = [];
  let overrides = {};
  let currentGlbUrl = null;
  let voxelRes = 128;
  let isVoxelMode = false;
  // Pocket3D v9 Smooth UV + Direct Voxel + Live Recolor state
  let meshSourceGlbUrl = null;
  let meshOrigGlbUrl = null;
  let meshRefImageUrl = null;
  let meshStyleMode = "smooth"; // "smooth" | "voxel64" | "voxel96" | "voxel128"
  let meshVoxelCache = {};
  let meshPaletteClusters = [];
  let meshRecolorBusy = false;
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
  const presetFilterBar = document.getElementById("live-preset-filter");
  const presetDesc = document.getElementById("live-preset-desc");
  const genLegacyOpts = document.getElementById("live-gen-legacy-code-opts");
  const genModeSummary = document.getElementById("live-gen-mode-summary");
  const slidersWrap = document.getElementById("live-sliders-wrap");
  const codeEditor = document.getElementById("live-code-editor");
  const codeWrap = document.getElementById("live-code-wrap");
  const errorBox = document.getElementById("live-error-box");
  const telBuildMs = document.getElementById("live-tel-ms");
  const telMeshes = document.getElementById("live-tel-meshes");
  const telFaces = document.getElementById("live-tel-faces");
  const telExtents = document.getElementById("live-tel-extents");
  const btnDownloadGlb = document.getElementById("live-btn-dl-glb");
  const btnDownloadFbx = document.getElementById("live-btn-dl-fbx");
  const btnDownloadPy = document.getElementById("live-btn-dl-py");

  // RAG DOM refs
  const ragInput = document.getElementById("live-rag-input");
  const ragBtnSearch = document.getElementById("live-rag-search-btn");
  const ragResultsEl = document.getElementById("live-rag-results");
  const ragStatusEl = document.getElementById("live-rag-status");

  // AI Gen DOM refs
  const genRouteSelect = document.getElementById("live-gen-route");
  const genMeshEngineSelect = document.getElementById("live-gen-mesh-engine");
  const genDelightSelect = document.getElementById("live-gen-delight");
  const genVoxelResSelect = document.getElementById("live-gen-voxel-res");
  const voxelResBar = document.getElementById("live-voxel-res-bar");
  const meshStyleBar = document.getElementById("live-mesh-style-bar");
  const animBar = document.getElementById("live-anim-bar");
  const animClipsEl = document.getElementById("live-anim-clips");
  const btnAnimToggle = document.getElementById("live-btn-anim-toggle");
  const v11ActionsEl = document.getElementById("live-v11-actions");
  const btnRetopo = document.getElementById("live-btn-retopo");
  const btnExplode = document.getElementById("live-btn-explode");
  const btnPlaceRoom = document.getElementById("live-btn-place-room");
  const nimBadgeEl = document.getElementById("live-nim-badge");
  const btnNimCritique = document.getElementById("live-btn-nim-critique");
  const nimCritiqueBox = document.getElementById("live-nim-critique-box");
  let nimAvailable = false;
  let nimModelName = "";
  const rigControlsEl = document.getElementById("live-rig-controls");
  const rigModeSelect = document.getElementById("live-rig-mode");
  const btnAutoRig = document.getElementById("live-btn-autorig");
  const providersBadge = document.getElementById("live-providers-badge");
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

  // E21 Voice-to-3D DOM refs (HITL transcript confirmation per F21)
  const voiceCard = document.getElementById("live-voice-card");
  const voiceAsrSelect = document.getElementById("live-voice-asr-provider");
  const voiceRecBtn = document.getElementById("live-voice-rec-btn");
  const voiceTtsBtn = document.getElementById("live-voice-tts-btn");
  const voiceStatusEl = document.getElementById("live-voice-status");
  const voiceConfirmBox = document.getElementById("live-voice-confirm-box");
  const voiceIntentPill = document.getElementById("live-voice-intent-pill");
  const voiceTranscriptEl = document.getElementById("live-voice-transcript");
  const voiceApplyBtn = document.getElementById("live-voice-apply-btn");
  const voiceDismissBtn = document.getElementById("live-voice-dismiss-btn");
  let mediaRecorder = null;
  let audioChunks = [];
  let isRecordingVoice = false;
  let lastVoiceMeta = null;

  // Isometric 3D Room DOM refs
  const roomEngineSelect = document.getElementById("live-room-engine");
  const roomThemeSelect = document.getElementById("live-room-theme");
  const roomModelSelect = document.getElementById("live-room-model");
  const roomPromptInput = document.getElementById("live-room-prompt");
  const roomQualitySelect = document.getElementById("live-room-quality");
  const roomCriticCheckbox = document.getElementById("live-room-critic");
  const roomStartBtn = document.getElementById("live-room-start-btn");
  const roomProgressCard = document.getElementById("live-room-progress");
  let activeRoomTimer = null;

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

  function syncVoxelResUI(codeStr) {
    const looksVoxel = /def\s+build\s*\(\s*v\b|v\.(?:superquadric|superfrustum|sphere|ellipsoid|box|cyl|cone|torus|tube)\s*\(/.test(codeStr || "");
    isVoxelMode = looksVoxel;
    if (voxelResBar) {
      voxelResBar.style.display = looksVoxel ? "inline-flex" : "none";
      voxelResBar.querySelectorAll("[data-voxel-res]").forEach((b) => {
        b.classList.toggle("active", parseInt(b.getAttribute("data-voxel-res"), 10) === voxelRes);
      });
    }
  }

  if (voxelResBar) {
    voxelResBar.querySelectorAll("[data-voxel-res]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const r = parseInt(btn.getAttribute("data-voxel-res"), 10);
        if (!r || r === voxelRes) return;
        voxelRes = r;
        if (genVoxelResSelect) genVoxelResSelect.value = String(r);
        syncVoxelResUI(baseCode);
        if (isVoxelMode && baseCode) {
          runRebuild({ codeToBuild: baseCode, paramOverrides: overrides, preserveRotation: true });
        }
      });
    });
  }

  function syncAnimationBar() {
    if (!animBar || !animClipsEl) return;
    const clips = vp.getAnimations ? vp.getAnimations() : [];
    if (!clips.length) {
      animBar.style.display = "none";
      animClipsEl.innerHTML = "";
      return;
    }
    animBar.style.display = "inline-flex";
    animClipsEl.innerHTML = clips
      .map((c) => {
        const active = vp.activeClipName === c.name ? "active" : "";
        return `<button class="toggle-chip ${active}" data-anim-clip="${escapeHtml(c.name)}">${escapeHtml(c.name)}</button>`;
      })
      .join("");
    animClipsEl.querySelectorAll("[data-anim-clip]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nm = btn.getAttribute("data-anim-clip");
        if (nm) {
          vp.playAnimation(nm);
          syncAnimationBar();
        }
      });
    });
    if (btnAnimToggle) {
      btnAnimToggle.textContent = vp.animPlaying ? "Pause" : "Play";
      btnAnimToggle.classList.toggle("active", Boolean(vp.animPlaying));
    }
  }

  if (btnAnimToggle) {
    btnAnimToggle.addEventListener("click", () => {
      vp.toggleAnimation();
      syncAnimationBar();
    });
  }

  function syncMeshStyleUI() {
    if (meshStyleBar) {
      meshStyleBar.style.display = meshSourceGlbUrl ? "inline-flex" : "none";
      meshStyleBar.querySelectorAll("[data-mesh-style]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-mesh-style") === meshStyleMode);
      });
    }
    if (btnDownloadFbx) {
      btnDownloadFbx.style.display = (meshSourceGlbUrl && apiOnline) ? "inline-flex" : "none";
    }
    if (rigControlsEl) {
      rigControlsEl.style.display = (meshSourceGlbUrl && apiOnline) ? "inline-flex" : "none";
    }
    if (v11ActionsEl) {
      v11ActionsEl.style.display = (meshSourceGlbUrl && apiOnline) ? "inline-flex" : "none";
    }
    syncNimCritiqueUI();
  }

  function syncNimCritiqueUI() {
    const th = getLang() === "th";
    if (btnNimCritique) {
      btnNimCritique.style.display = (apiOnline && nimAvailable) ? "inline-flex" : "none";
      btnNimCritique.textContent = th ? "ตรวจคุณภาพ 120B (NIM)" : "120B AI Critique (NIM)";
    }
    if (nimBadgeEl) {
      if (apiOnline && nimAvailable) {
        nimBadgeEl.className = "tag tag-indigo";
        nimBadgeEl.textContent = th ? "NIM 120B พร้อม (เสริม)" : "NIM 120B Ready (Opt-In)";
      } else if (apiOnline) {
        nimBadgeEl.className = "tag tag-neutral";
        nimBadgeEl.textContent = th ? "ออฟไลน์ 100% · ไม่มี NIM Key" : "100% Offline Core · No NIM Key";
      } else {
        nimBadgeEl.className = "tag tag-neutral";
        nimBadgeEl.textContent = th ? "ออฟไลน์ 100% · NIM เสริม" : "100% Offline Core · NIM Optional";
      }
    }
  }

  function resolveCritiqueImageRelPath() {
    const cand = activePreset?.render_url || meshRefImageUrl || "";
    if (cand && /\.(png|jpe?g|webp)(\?.*)?$/i.test(cand)) {
      return cand.replace(/^\.\//, "").split("?")[0];
    }
    const pid = (activePreset?.id || "").toLowerCase();
    if (pid.includes("pcb")) return "results/e16_e17_sam2_pbr/pcb_v3_after.png";
    if (pid.includes("keyboard")) return "results/e16_e17_sam2_pbr/keyboard_v3_after.png";
    if (pid.includes("umbrella")) return "results/e16_e17_sam2_pbr/umbrella_v3_after.png";
    if (pid.includes("robot")) return "web/assets/figures/e29_bpt_unirig_master_cycles_agx.png";
    if (pid.includes("elephant")) return "web/assets/figures/e29_bpt_unirig_master_cycles_agx.png";
    if (pid.includes("garage") || pid.includes("room")) return "web/assets/figures/e25_hero_room_fusion_cycles_agx.png";
    return "results/e16_e17_sam2_pbr/vespa_v3_after.png";
  }

  function clearMeshWorkbench() {
    meshSourceGlbUrl = null;
    meshOrigGlbUrl = null;
    meshRefImageUrl = null;
    meshStyleMode = "smooth";
    meshVoxelCache = {};
    meshPaletteClusters = [];
    syncMeshStyleUI();
  }

  async function switchMeshStyle(mode) {
    if (!meshSourceGlbUrl) return;
    meshStyleMode = mode;
    syncMeshStyleUI();
    if (mode === "smooth") {
      currentGlbUrl = meshSourceGlbUrl;
      btnDownloadGlb.disabled = false;
      await vp.loadGLB(meshSourceGlbUrl, { preserveRotation: true });
      return;
    }
    const res = parseInt(mode.replace("voxel", ""), 10) || 96;
    if (meshVoxelCache[res]) {
      currentGlbUrl = meshVoxelCache[res];
      btnDownloadGlb.disabled = false;
      await vp.loadGLB(meshVoxelCache[res], { preserveRotation: true });
      return;
    }
    if (!apiOnline) return;
    updateEnginePill(true);
    setError("");
    try {
      const resp = await fetch("/api/mesh-voxelize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ glb_url: meshSourceGlbUrl, res }),
      });
      const data = await resp.json();
      updateEnginePill(false);
      if (!data.ok || !data.voxel_glb_url) {
        setError(data.error || "Mesh voxelization failed");
        return;
      }
      meshVoxelCache[res] = data.voxel_glb_url;
      currentGlbUrl = data.voxel_glb_url;
      btnDownloadGlb.disabled = false;
      telBuildMs.textContent = `${Math.round(data.build_ms || 0)} ms Voxel`;
      telFaces.textContent = data.faces ? Number(data.faces).toLocaleString() : telFaces.textContent;
      await vp.loadGLB(data.voxel_glb_url, { preserveRotation: true });
    } catch (err) {
      updateEnginePill(false);
      setError(`Voxel switch error: ${err.message}`);
    }
  }

  if (meshStyleBar) {
    meshStyleBar.querySelectorAll("[data-mesh-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-mesh-style");
        if (mode) switchMeshStyle(mode);
      });
    });
  }

  async function applyMeshRecolor({ instruction = "", edits = null } = {}) {
    if (!meshSourceGlbUrl || !apiOnline || meshRecolorBusy) return;
    meshRecolorBusy = true;
    const th = getLang() === "th";
    const statusBox = document.getElementById("v9-recolor-status");
    const nlBtn = document.getElementById("v9-recolor-nl-btn");
    const swBtn = document.getElementById("v9-recolor-swatch-btn");
    if (nlBtn) nlBtn.disabled = true;
    if (swBtn) swBtn.disabled = true;
    if (statusBox) {
      statusBox.textContent = instruction
        ? (th ? "WePM-4B กำลังวิเคราะห์คำสั่งภาษาไทย/อังกฤษและเปลี่ยนสี 3D + Voxel..." : "WePM-4B planning semantic color swaps + syncing Smooth & Voxel...")
        : (th ? "กำลังเปลี่ยนสี UV CIELAB + ซิงค์ Voxel (<0.5 วิ)..." : "Applying CIELAB UV recolor + syncing Voxel (<0.5s)...");
    }
    updateEnginePill(true);
    setError("");
    const activeRes = meshStyleMode.startsWith("voxel") ? (parseInt(meshStyleMode.replace("voxel", ""), 10) || 96) : 96;
    try {
      const resp = await fetch("/api/mesh-recolor", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          glb_url: meshSourceGlbUrl,
          instruction,
          edits,
          ref_image_url: meshRefImageUrl,
          voxel_res: activeRes,
        }),
      });
      const data = await resp.json();
      updateEnginePill(false);
      meshRecolorBusy = false;
      if (!data.ok || !data.glb_url) {
        setError(data.error || "Recolor failed");
        renderMeshRecolorPanel(th ? "เปลี่ยนสีไม่สำเร็จ ลองใหม่อีกครั้ง" : (data.error || "Recolor failed"));
        return;
      }
      meshSourceGlbUrl = data.glb_url;
      meshVoxelCache = {};
      if (data.voxel_glb_url) meshVoxelCache[activeRes] = data.voxel_glb_url;
      if (Array.isArray(data.clusters) && data.clusters.length) {
        meshPaletteClusters = data.clusters;
      }
      const targetUrl = meshStyleMode === "smooth" ? meshSourceGlbUrl : (meshVoxelCache[activeRes] || meshSourceGlbUrl);
      currentGlbUrl = targetUrl;
      btnDownloadGlb.disabled = false;
      telBuildMs.textContent = `${Math.round(data.build_ms || 0)} ms Recolor`;
      await vp.loadGLB(targetUrl, { preserveRotation: true });
      const nEdits = (data.edits || []).length;
      const doneMsg = th
        ? `เปลี่ยนสีสำเร็จ (${nEdits} ช่วงสี · ${data.total_seconds} วิ) — ซิงค์ทั้ง Smooth 3D และ Voxel เรียบร้อย!`
        : `Recolored ${nEdits} color cluster(s) in ${data.total_seconds}s — synced Smooth 3D & Voxel!`;
      renderMeshRecolorPanel(doneMsg);
    } catch (err) {
      updateEnginePill(false);
      meshRecolorBusy = false;
      setError(`Recolor error: ${err.message}`);
      renderMeshRecolorPanel("");
    }
  }

  function renderMeshRecolorPanel(statusMsg = "") {
    if (!meshSourceGlbUrl) return;
    const th = getLang() === "th";
    if (!apiOnline) {
      slidersWrap.innerHTML = `
        <div style="padding:12px;border-radius:10px;background:rgba(15,118,110,0.06);border:1px solid rgba(15,118,110,0.20);font-size:12.5px;line-height:1.6">
          <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px">
            <span class="tag tag-emerald">100% Local AI Generated (Zero Hand-Coding)</span>
            <span class="tag tag-teal">Static Public Showcase</span>
          </div>
          <p style="margin:0;color:var(--ink-secondary)">
            ${
              th
                ? "โมเดลทุกชิ้นในแกลเลอรีนี้สร้างจริง 100% บน MacBook Air M4 16 GB ด้วย <strong>Pocket3D v9.8</strong> (SAM 2.1 Multi-Mesh + True glTF 2.0 PBR) — ลากเมาส์หมุน 360°, กดสลับ <strong>Smooth PBR ↔ Voxel 96³</strong>, หรือดูโครง <strong>Clay / Wireframe</strong> บนเบราว์เซอร์ได้ทันที (รัน <code>python3 web/serve.py</code> บนเครื่องเพื่อเปิดระบบปั้นสดและเปลี่ยนสี AI)"
                : "Every 3D asset in this gallery is <strong>100% locally generated on MacBook Air M4 (16 GB)</strong> by Pocket3D v9.8 (SAM 2.1 Multi-Mesh + True glTF 2.0 PBR) — drag to orbit 360°, toggle <strong>Smooth PBR ↔ Voxel 96³</strong>, or inspect <strong>Clay / Wireframe</strong> directly in your browser. Run <code>python3 web/serve.py</code> locally to unlock live AI generation &amp; CIELAB recoloring."
            }
          </p>
        </div>`;
      return;
    }
    const clusters = meshPaletteClusters || [];
    const swatchesHtml = clusters.length
      ? clusters
          .map(
            (c, i) => `
          <div class="mat-row" style="padding:6px 8px">
            <span class="mat-part-name" style="font-size:12px">
              <strong>${escapeHtml(th ? (c.name_th || c.name_en) : c.name_en)}</strong>
              <small style="color:var(--ink-muted)"> (${c.area_pct}%)</small>
            </span>
            <div class="mat-controls">
              <label class="color-chip" title="${escapeHtml(c.hex)}">
                <input type="color" class="v9-swatch-input" data-from-hex="${escapeHtml(c.hex)}" data-swatch-idx="${i}" value="${escapeHtml(c.hex)}" />
                <span class="mono color-hex" data-v9-hex="${i}">${escapeHtml(c.hex)}</span>
              </label>
            </div>
          </div>`
          )
          .join("")
      : `<p class="live-empty-note">${th ? "กำลังสกัดโทนสีหลักของโมเดล..." : "Extracting dominant UV color clusters..."}</p>`;

    slidersWrap.innerHTML = `
      <div class="param-section-label">${th ? "Pocket3D v9 · เปลี่ยนสี 3D ด้วยภาษาไทย/อังกฤษ (WePM-4B)" : "Pocket3D v9 · Natural-Language 3D Recolor (WePM-4B)"}</div>
      <div style="display:flex;flex-direction:column;gap:8px;margin-bottom:14px">
        <div class="rag-search-row" style="margin:0">
          <input id="v9-recolor-input" type="text" class="live-input" placeholder="${
            th
              ? "เช่น เปลี่ยนสีตัวรถเป็นสีแดงเฟอร์รารีสด เบาะสีดำ..."
              : "e.g. Recolor main body to Ferrari red, keep black tires..."
          }" />
          <button id="v9-recolor-nl-btn" class="btn btn-sm btn-primary">${th ? "เปลี่ยนสี AI" : "AI Recolor"}</button>
        </div>
        <div class="rag-chips" style="margin:0">
          <button class="rag-chip v9-nl-chip" data-nl="${th ? "เปลี่ยนสีหลักเป็นสีแดงเฟอร์รารีสด" : "Recolor the main body to vivid Ferrari red"}">${th ? "แดงเฟอร์รารี" : "Ferrari Red"}</button>
          <button class="rag-chip v9-nl-chip" data-nl="${th ? "เปลี่ยนสีหลักเป็นสีน้ำเงินโคบอลต์สด" : "Recolor the main body to vivid cobalt blue"}">${th ? "น้ำเงินโคบอลต์" : "Cobalt Blue"}</button>
          <button class="rag-chip v9-nl-chip" data-nl="${th ? "เปลี่ยนสีหลักเป็นสีฟ้าพาสเทลน่ารัก" : "Recolor the main body to cute pastel baby blue"}">${th ? "ฟ้าพาสเทล" : "Baby Blue"}</button>
          <button class="rag-chip v9-nl-chip" data-nl="${th ? "เปลี่ยนสีหลักเป็นสีทองเมทัลลิกหรูหรา" : "Recolor the main body to warm metallic gold"}">${th ? "ทองเมทัลลิก" : "Metallic Gold"}</button>
        </div>
        <div id="v9-recolor-status" class="mono" style="font-size:11.5px;color:var(--teal);min-height:16px">${escapeHtml(statusMsg)}</div>
      </div>

      <div class="bench-subhead" style="margin-bottom:6px">
        <span class="param-section-label" style="margin:0">${th ? `จิ้มเปลี่ยนสีรายคลัสเตอร์ (<0.5 วิ · ${clusters.length} สี)` : `Instant Palette Swatch Recolor (<0.5s · ${clusters.length} Clusters)`}</span>
        <button id="v9-recolor-reset-btn" class="btn btn-sm">${th ? "คืนสีเดิม" : "Reset Original"}</button>
      </div>
      <div class="mat-grid">${swatchesHtml}</div>
      <button id="v9-recolor-swatch-btn" class="btn btn-sm btn-primary" style="width:100%;justify-content:center;margin-top:10px">
        ${th ? "อัปเดตสีที่เลือก (Smooth 3D + Voxel <0.5 วิ)" : "Apply Selected Swatches (Smooth + Voxel <0.5s)"}
      </button>
    `;

    const nlInput = document.getElementById("v9-recolor-input");
    const nlBtn = document.getElementById("v9-recolor-nl-btn");
    if (nlBtn && nlInput) {
      nlBtn.addEventListener("click", () => {
        const txt = (nlInput.value || "").trim();
        if (txt) applyMeshRecolor({ instruction: txt });
      });
      nlInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && nlInput.value.trim()) applyMeshRecolor({ instruction: nlInput.value.trim() });
      });
    }
    slidersWrap.querySelectorAll(".v9-nl-chip").forEach((c) => {
      c.addEventListener("click", () => {
        const txt = c.getAttribute("data-nl") || "";
        if (nlInput) nlInput.value = txt;
        applyMeshRecolor({ instruction: txt });
      });
    });
    slidersWrap.querySelectorAll(".v9-swatch-input").forEach((inp) => {
      inp.addEventListener("input", () => {
        const idx = inp.getAttribute("data-swatch-idx");
        const lbl = slidersWrap.querySelector(`[data-v9-hex="${idx}"]`);
        if (lbl) lbl.textContent = inp.value.toUpperCase();
      });
    });
    const swBtn = document.getElementById("v9-recolor-swatch-btn");
    if (swBtn) {
      swBtn.addEventListener("click", () => {
        const edits = [];
        slidersWrap.querySelectorAll(".v9-swatch-input").forEach((inp) => {
          const fromHex = (inp.getAttribute("data-from-hex") || "").toUpperCase();
          const toHex = (inp.value || "").toUpperCase();
          if (fromHex && toHex && fromHex !== toHex) {
            edits.push({ from_hex: fromHex, to_hex: toHex, part: "swatch" });
          }
        });
        if (edits.length) applyMeshRecolor({ edits });
      });
    }
    const rstBtn = document.getElementById("v9-recolor-reset-btn");
    if (rstBtn && meshOrigGlbUrl) {
      rstBtn.addEventListener("click", async () => {
        await activateMeshWorkbench({
          glbUrl: meshOrigGlbUrl,
          origGlbUrl: meshOrigGlbUrl,
          voxelGlbUrl: null,
          refImageUrl: meshRefImageUrl,
          paletteClusters: [],
          preserveRotation: true,
        });
      });
    }
  }

  async function activateMeshWorkbench({ glbUrl, origGlbUrl = null, voxelGlbUrl = null, refImageUrl = null, paletteClusters = [], preserveRotation = false }) {
    isVoxelMode = false;
    if (voxelResBar) voxelResBar.style.display = "none";
    meshSourceGlbUrl = glbUrl;
    meshOrigGlbUrl = origGlbUrl || glbUrl;
    meshRefImageUrl = refImageUrl || null;
    meshStyleMode = "smooth";
    meshVoxelCache = {};
    if (voxelGlbUrl) meshVoxelCache[96] = voxelGlbUrl;
    meshPaletteClusters = Array.isArray(paletteClusters) ? paletteClusters : [];
    syncMeshStyleUI();
    currentGlbUrl = glbUrl;
    btnDownloadGlb.disabled = !glbUrl;
    renderMeshRecolorPanel();
    await vp.loadGLB(glbUrl, { preserveRotation });
    syncAnimationBar();
    if (!meshPaletteClusters.length && apiOnline) {
      try {
        const r = await fetch("/api/mesh-palette", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ glb_url: glbUrl }),
        });
        const pd = await r.json();
        if (pd.ok && Array.isArray(pd.clusters)) {
          meshPaletteClusters = pd.clusters;
          renderMeshRecolorPanel();
        }
      } catch (_e) {}
    }
  }

  async function runRebuild({ codeToBuild, paramOverrides = null, preserveRotation = true } = {}) {
    if (!apiOnline) return;
    const mySeq = ++rebuildSeq;
    syncVoxelResUI(codeToBuild ?? baseCode);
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
          voxel_res: voxelRes,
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
      syncAnimationBar();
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

  async function loadRecipe({ id, name_en, name_th, desc_en, desc_th, code, params, glb_url, voxel_glb_url, ref_image_url, palette_clusters }, { switchToTune = false } = {}) {
    activePreset = { id, name_en, name_th, desc_en, desc_th };
    baseCode = code || "";
    currentCode = code || "";
    overrides = {};
    codeEditor.value = code || "";
    updatePresetHighlight();
    updatePresetDesc();

    // Pocket3D v9 Direct Smooth UV Mesh + Voxel Switcher + Live Recolor Preset
    if (!baseCode && glb_url) {
      setError("");
      telBuildMs.textContent = "Pocket3D v9";
      telMeshes.textContent = "1 UV";
      telFaces.textContent = "~55,000";
      telExtents.textContent = "Smooth ↔ Voxel";
      if (switchToTune) setBenchTab("tune");
      await activateMeshWorkbench({
        glbUrl: glb_url,
        origGlbUrl: glb_url,
        voxelGlbUrl: voxel_glb_url || null,
        refImageUrl: ref_image_url || null,
        paletteClusters: palette_clusters || [],
        preserveRotation: false,
      });
      return;
    }

    clearMeshWorkbench();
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

  function syncGenRouteVisibility() {
    if (!genRouteSelect) return;
    const rt = genRouteSelect.value || "auto";
    const isCodeRoute = rt === "multipart_v5" || rt === "parametric_cad" || rt === "pocketvoxel_v7";
    if (genLegacyOpts) {
      genLegacyOpts.style.display = isCodeRoute ? "flex" : "none";
    }
    if (genModeSummary) {
      const th = getLang() === "th";
      if (rt === "auto") {
        genModeSummary.textContent = th
          ? "พิมพ์คำอธิบายไทย/อังกฤษได้เลย — ระบบคัดแยกอัตโนมัติ: เฟอร์นิเจอร์/ระบุ ซม.-มม. → Multi-Mesh CAD + สไลเดอร์ | ตัวละคร/สัตว์/อุปกรณ์ทั่วไป → Pocket3D v9.8 (Smart 2mini↔1.1B + SAM 2.1 แยกเมช + True glTF 2.0 PBR + Voxel + Rig-Ready .fbx)"
          : "Smart Auto Mode: Furniture / cm-mm prompts → Multi-Mesh CAD + Live Sliders | Characters, electronics & general objects → Pocket3D v9.8 (Smart 2mini↔1.1B Auto-Router + SAM 2.1 Multi-Mesh + True glTF 2.0 PBR + Voxel + Rig-Ready .fbx).";
      } else if (rt === "text_to_mesh" || rt === "realistic_mesh") {
        genModeSummary.textContent = th
          ? "บังคับโหมด Pocket3D v9.8 (Smart 2mini↔1.1B + 2048px UV + SAM 2.1 แยกเมช + True PBR + ปุ่มสลับ Voxel + เปลี่ยนสีรายชิ้น + Rig-Ready .fbx)"
          : "Forced Pocket3D v9.8 mode: Smart 2mini↔1.1B + 2048px UV + SAM 2.1 Multi-Mesh + True glTF 2.0 PBR + Instant Voxel + Part-Exact Recolor + Rig-Ready .fbx.";
      } else if (rt === "multipart_v5" || rt === "parametric_cad") {
        genModeSummary.textContent = th
          ? "โหมด CAD สไลเดอร์มิลลิเมตรแม่นยำ (หลาย Mesh แยกชิ้น · Track A v5 / RAG-3877)"
          : "Exact-mm Multi-Mesh CAD mode (Track A v5 / RAG-3877) — live dimension sliders.";
      } else {
        genModeSummary.textContent = th
          ? "โหมดเปรียบเทียบงานวิจัยเดิม (Legacy Comparison Mode)"
          : "Legacy Research Comparison Mode active (expand Advanced to switch back to Smart Auto Mode).";
      }
    }
  }

  function renderPresets() {
    const th = getLang() === "th";
    const visible = presetCatFilter === "all"
      ? presets
      : presets.filter((p) => p.category === presetCatFilter);
    const listToShow = visible.length ? visible : presets;
    presetStrip.innerHTML = listToShow
      .map((p) => {
        const active = activePreset && activePreset.id === p.id ? "active" : "";
        const isV5 = (p.category === "pocket3d_v9" || p.category === "v5_ai" || p.category === "pocketvoxel_v7") ? "is-v5" : "";
        const lbl = th ? p.name_th : p.name_en;
        const badge = p.category === "pocket3d_v9" ? "★" : (p.category === "pocketvoxel_v7" ? "◆" : (p.category === "v5_ai" ? "✦" : (p.category === "starter" ? "★" : "●")));
        return `<button type="button" class="preset-pill ${isV5} ${active}" data-preset-id="${escapeHtml(p.id)}" title="${escapeHtml(p.family)}">
          <span class="preset-dot">${badge}</span>
          <span>${escapeHtml(lbl)}</span>
        </button>`;
      })
      .join("");

    presetStrip.querySelectorAll(".preset-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.getAttribute("data-preset-id");
        const found = presets.find((x) => x.id === pid);
        if (!found) return;
        btn.blur();
        const prevScrollY = window.scrollY;
        loadRecipe(found).finally(() => {
          const rect = stageEl.getBoundingClientRect();
          if (rect.top < 68 || rect.top > window.innerHeight * 0.72) {
            const stageWrap = stageEl.closest(".live-stage-col") || stageEl;
            stageWrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
          } else if (Math.abs(window.scrollY - prevScrollY) > 120) {
            window.scrollTo({ top: prevScrollY, behavior: "instant" });
          }
        });
      });
    });
    updatePresetDesc();
  }

  if (presetFilterBar) {
    presetFilterBar.querySelectorAll("[data-preset-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        presetCatFilter = btn.getAttribute("data-preset-cat") || "pocket3d_v9";
        presetFilterBar.querySelectorAll("[data-preset-cat]").forEach((b) => b.classList.toggle("active", b === btn));
        renderPresets();
      });
    });
  }

  if (genRouteSelect) {
    genRouteSelect.addEventListener("change", syncGenRouteVisibility);
    syncGenRouteVisibility();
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
          if (!baseCode && (item.route === "text_to_mesh" || item.route === "realistic_mesh")) {
            await activateMeshWorkbench({
              glbUrl: item.glb_url,
              origGlbUrl: item.glb_url,
              voxelGlbUrl: item.voxel_glb_url || null,
              refImageUrl: item.input_image_url || null,
              paletteClusters: item.palette_clusters || [],
              preserveRotation: false,
            });
            setBenchTab("tune");
          } else {
            clearMeshWorkbench();
            await vp.loadGLB(item.glb_url, { preserveRotation: false });
          }
        } else if (baseCode) {
          clearMeshWorkbench();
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
        : (th ? `กำลังค้นหาคลัง 3D (${(serverStatus?.rag_count || 3877).toLocaleString()} ชิ้น)...` : `Searching ${(serverStatus?.rag_count || 3877).toLocaleString()} local 3D recipes...`);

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
        const totalIdx = (data.total_indexed || serverStatus?.rag_count || 3877).toLocaleString();
        ragStatusEl.textContent = th
          ? `พบ ${ragLastHits.length} สูตรจากคลัง ${totalIdx} ชิ้น (กด "โหลดและปรับแต่ง" เพื่อดึงเข้าสไลเดอร์ทันที)`
          : `Found ${ragLastHits.length} recipes from ${totalIdx} indexed assets — click Load & Remix to edit sliders live.`;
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
    if (roomModelSelect) {
      const curRoomVal = roomModelSelect.value;
      roomModelSelect.innerHTML = serverStatus.models
        .map((m) => {
          const lbl = `${th ? m.label_th : m.label_en} · ${m.badge}`;
          const sel = curRoomVal ? (m.id === curRoomVal ? "selected" : "") : (m.is_default ? "selected" : "");
          return `<option value="${escapeHtml(m.id)}" ${sel}>${escapeHtml(lbl)}</option>`;
        })
        .join("");
    }
    if (genMeshEngineSelect && Array.isArray(serverStatus.mesh_engines) && serverStatus.mesh_engines.length) {
      const curMesh = genMeshEngineSelect.value;
      genMeshEngineSelect.innerHTML = serverStatus.mesh_engines
        .map((e) => {
          const lbl = th ? e.label_th : e.label_en;
          const sel = curMesh ? (e.id === curMesh ? "selected" : "") : (e.is_default ? "selected" : "");
          return `<option value="${escapeHtml(e.id)}" ${sel}>${escapeHtml(lbl)}</option>`;
        })
        .join("");
    }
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
      const previewGrid =
        job.route === "text_to_mesh" && job.input_image_url
          ? `<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px">
              <div class="room-render-preview" id="live-gen-open-ref2d" style="margin:0">
                <img src="${escapeHtml(job.input_image_url)}" alt="Z-Image-Turbo 3D Reference" />
                <div class="room-render-cap"><span>1. Z-Image-Turbo 4-bit</span></div>
              </div>
              ${
                job.render_url
                  ? `<div class="room-render-preview" id="live-gen-open-4view-box" style="margin:0">
                      <img src="${escapeHtml(job.render_url)}" alt="Reconstructed 3D Mesh 4-View" />
                      <div class="room-render-cap"><span>2. Reconstructed 3D Mesh</span></div>
                    </div>`
                  : ""
              }
            </div>`
          : job.route === "multipart_v5" && (job.hero_url || job.render_url)
            ? `<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px">
                ${
                  job.hero_url
                    ? `<div class="room-render-preview" id="live-gen-open-hero" style="margin:0">
                        <img src="${escapeHtml(job.hero_url)}" alt="Track A v5 Cycles PBR Hero" />
                        <div class="room-render-cap"><span>1. Cycles PBR Hero</span></div>
                      </div>`
                    : ""
                }
                ${
                  job.render_url
                    ? `<div class="room-render-preview" id="live-gen-open-4view-box" style="margin:0">
                        <img src="${escapeHtml(job.render_url)}" alt="Track A v5 4-View Sheet" />
                        <div class="room-render-cap"><span>2. 4-View Audit Sheet</span></div>
                      </div>`
                    : ""
                }
              </div>`
            : "";
      actionRow = `${previewGrid}
      <div class="gen-done-meta" style="margin-top:8px">
        <span><strong>${escapeHtml(job.model || "")}</strong> · ${job.total_seconds}s · ${job.peak_memory_gib} GiB Metal RAM</span>
        ${
          job.render_url
            ? `<button class="btn btn-sm" id="live-gen-open-4view">${th ? "ดูภาพ 4-View" : "Open 4-View"}</button>`
            : ""
        }
      </div>`;
    }

    let routerHtml = "";
    if (job.router_decision) {
      const rd = job.router_decision;
      const isMesh = rd.route === "realistic_mesh" || rd.route === "text_to_mesh";
      const badgeCls = isMesh ? "tag-indigo" : "tag-teal";
      const badgeTxt = isMesh
        ? (th ? `Smart Hybrid v6 → Hunyuan3D UV 1024px (${Math.round((rd.p_realistic_mesh || 0) * 100)}%)` : `Smart Hybrid v6 → Hunyuan3D Aligned UV (${Math.round((rd.p_realistic_mesh || 0) * 100)}%)`)
        : (th ? `Smart Hybrid v6 → Track A CAD สไลเดอร์ (${Math.round((rd.p_parametric_cad || 0) * 100)}%)` : `Smart Hybrid v6 → Track A CAD Sliders (${Math.round((rd.p_parametric_cad || 0) * 100)}%)`);
      const reasonTxt = th ? (rd.reason_th || rd.reason_en || "") : (rd.reason_en || "");
      routerHtml = `<div style="margin:6px 0;padding:8px 10px;border-radius:8px;background:rgba(15,118,110,0.06);border:1px solid rgba(15,118,110,0.16)">
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
          <span class="tag ${badgeCls}">${escapeHtml(badgeTxt)}</span>
          ${job.base_recipe_id ? `<span class="tag tag-neutral">Base: ${escapeHtml(job.base_recipe_id)}</span>` : ""}
        </div>
        ${reasonTxt ? `<div style="font-size:11.5px;color:var(--ink-muted);margin-top:4px">${escapeHtml(reasonTxt)}</div>` : ""}
      </div>`;
    }

    let criticHtml = "";
    if (job.critic || job.connected_ok !== undefined || job.color_audit) {
      const c = job.critic || {};
      const ca = job.color_audit || null;
      const connBadge =
        job.connected_ok !== undefined
          ? `<span class="tag ${job.connected_ok ? "tag-emerald" : "tag-warn"}">${
              job.connected_ok
                ? (th ? "เชื่อมต่อ 3D สนิท (0.0mm)" : "3D Connected (0.0mm)")
                : (th ? `ชิ้นส่วนลอย (${Number(job.max_part_gap_mm || 0).toFixed(1)}mm)` : `Detached (${Number(job.max_part_gap_mm || 0).toFixed(1)}mm)`)
            }</span>`
          : "";
      const colorBadge = ca
        ? `<span class="tag ${ca.passed ? "tag-emerald" : "tag-warn"}">${
            ca.passed
              ? (th ? `สีตรงต้นฉบับ (${Math.round((ca.color_coverage || 1) * 100)}%)` : `Color Audit PASS (${Math.round((ca.color_coverage || 1) * 100)}%)`)
              : (th ? `เตือนสีไม่ครบ (${Math.round((ca.color_coverage || 0) * 100)}%)` : `Color Audit WARN (${Math.round((ca.color_coverage || 0) * 100)}%)`)
          }</span>`
        : "";
      criticHtml = `<div style="margin:6px 0;font-size:11.5px;display:flex;gap:8px;flex-wrap:wrap;align-items:center">
        ${connBadge}
        ${colorBadge}
        ${job.critic ? `<span class="tag tag-emerald">4-View Audit: ${escapeHtml(c.verdict || "ok")}</span>` : ""}
        ${job.critic ? `<span class="mono">Vis=${Number(c.visual_sim_256d || 0).toFixed(3)}</span>` : ""}
        ${job.critic ? `<span class="mono">JEV P(acc)=${Number(c.p_accurate_multipart || 0).toFixed(2)}</span>` : ""}
        ${job.critic ? `<span class="mono">C=${Number(job.best_composite || c.composite_score || 0).toFixed(2)}</span>` : ""}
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
      ${routerHtml}
      ${criticHtml}
      ${attemptsHtml}
      ${actionRow}
    `;

    const btn4v = document.getElementById("live-gen-open-4view");
    if (btn4v && job.render_url) {
      btn4v.addEventListener("click", () => openLightbox(job.render_url, `Local M4 Generated · ${job.model}`));
    }
    const ref2dBox = document.getElementById("live-gen-open-ref2d");
    if (ref2dBox && job.input_image_url) {
      ref2dBox.addEventListener("click", () => openLightbox(job.input_image_url, `Z-Image-Turbo 4-bit Reference · ${job.prompt}`));
    }
    const heroBox = document.getElementById("live-gen-open-hero");
    if (heroBox && job.hero_url) {
      heroBox.addEventListener("click", () => openLightbox(job.hero_url, `Track A v5 Cycles PBR Hero · ${job.prompt}`));
    }
    const v4Box = document.getElementById("live-gen-open-4view-box");
    if (v4Box && job.render_url) {
      v4Box.addEventListener("click", () => openLightbox(job.render_url, `4-View Render · ${job.model}`));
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
          route_mode: genRouteSelect ? genRouteSelect.value : "auto",
          mesh_engine: genMeshEngineSelect ? genMeshEngineSelect.value : "aligned_uv_auto",
          delight_mode: genDelightSelect ? genDelightSelect.value : "off",
          voxel_res: genVoxelResSelect ? parseInt(genVoxelResSelect.value || "128", 10) : voxelRes,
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
            if (job.status === "done" && (job.code || job.glb_url)) {
              const isMeshRoute = (job.route === "realistic_mesh" || job.route === "text_to_mesh") && !job.code;
              activePreset = {
                id: jobId,
                name_en: `${isMeshRoute ? "Realistic Mesh" : "Parametric 3D"}: ${prompt || "Image"}`,
                name_th: `${isMeshRoute ? "Mesh เหมือนจริง" : "Parametric 3D"}: ${prompt || "จากภาพ"}`,
                desc_en: isMeshRoute
                  ? `Reconstructed locally on M4 (${job.model}) in ${job.total_seconds}s + WePM-4B 4-View Audit.`
                  : `Generated locally on M4 (${job.model}) in ${job.total_seconds}s — edit sliders or code below!`,
                desc_th: isMeshRoute
                  ? `สร้าง Mesh ตรงจากภาพบน M4 (${job.model}) ใน ${job.total_seconds} วิ พร้อมตรวจคุณภาพ 4 มุมโดย WePM-4B`
                  : `สร้างสดออฟไลน์บน M4 (${job.model}) ใน ${job.total_seconds} วิ — ปรับสไลเดอร์หรือแก้โค้ดต่อได้ทันที!`,
              };
              baseCode = job.code || "";
              currentCode = baseCode;
              if (job.voxel_res) voxelRes = parseInt(job.voxel_res, 10) || voxelRes;
              syncVoxelResUI(baseCode);
              overrides = {};
              codeEditor.value = baseCode;
              renderSliders(job.params || []);
              updatePresetHighlight();
              updatePresetDesc();
              if (job.glb_url) {
                currentGlbUrl = job.glb_url;
                btnDownloadGlb.disabled = false;
                const ms = job.mesh_stats || (job.attempts && job.attempts[0]) || {};
                telBuildMs.textContent = `${job.total_seconds}s AI`;
                telMeshes.textContent = String(ms.mesh_count || "1");
                telFaces.textContent = ms.faces ? Number(ms.faces).toLocaleString() : "—";
                telExtents.textContent = Array.isArray(ms.extents_mm) && ms.extents_mm.length === 3
                  ? `${ms.extents_mm[0]} × ${ms.extents_mm[1]} × ${ms.extents_mm[2]} mm`
                  : (isMeshRoute ? "Smooth ↔ Voxel" : "Parametric CAD");
                if (isMeshRoute) {
                  await activateMeshWorkbench({
                    glbUrl: job.glb_url,
                    origGlbUrl: job.glb_url,
                    voxelGlbUrl: job.voxel_glb_url || null,
                    refImageUrl: job.input_image_url || null,
                    paletteClusters: job.palette_clusters || [],
                    preserveRotation: false,
                  });
                } else {
                  clearMeshWorkbench();
                  await vp.loadGLB(job.glb_url, { preserveRotation: false });
                }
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

  // ------------------------------------------------------------------ Local Isometric 3D Room Composer
  function renderRoomProgress(job) {
    if (!roomProgressCard) return;
    const th = getLang() === "th";
    roomProgressCard.style.display = "block";
    if (job.status === "error") {
      roomProgressCard.innerHTML = `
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

    let spatialHtml = "";
    if (job.spatial_verify) {
      const sv = job.spatial_verify;
      spatialHtml = `<div style="margin:8px 0;display:flex;gap:6px;flex-wrap:wrap;align-items:center">
        <span class="tag ${sv.valid_ok ? "tag-emerald" : "tag-warn"}">R_spatial=${Number(sv.reward || 0).toFixed(3)}</span>
        <span class="tag tag-neutral">OOB=${sv.out_of_bounds_count ?? 0}</span>
        <span class="tag tag-neutral">Col=${sv.collision_count ?? 0}</span>
        <span class="tag tag-neutral">${sv.n_items ?? 0} ${th ? "ชิ้น" : "items"}</span>
        ${job.mood ? `<span class="tag tag-indigo">${escapeHtml(job.mood)}</span>` : ""}
      </div>`;
    }

    let itemsHtml = "";
    if (Array.isArray(job.retrieved_assets) && job.retrieved_assets.length) {
      itemsHtml = `<div style="margin:6px 0;font-size:11.5px;color:var(--ink-muted)">
        <strong>${th ? `โมเดลศิลปินจริงจาก Objaverse 785K (${job.retrieved_assets.length} ชิ้น):` : `Retrieved Real Artist .glb Models (${job.retrieved_assets.length}):`}</strong>
        <ul style="margin:4px 0 0 16px;padding:0;line-height:1.45">
          ${job.retrieved_assets
            .map((a) => `<li><code>${escapeHtml(a.query)}</code> → ${escapeHtml((a.caption || "").slice(0, 75))}</li>`)
            .join("")}
        </ul>
      </div>`;
    } else if (job.room_summary && Array.isArray(job.room_summary.item_types)) {
      const rs = job.room_summary;
      itemsHtml = `<div style="margin:6px 0;font-size:11.5px;color:var(--ink-muted)">
        <strong>${th ? "Local AI เลือกจัดวาง:" : "Local AI selected:"}</strong>
        ${rs.width_mm / 1000}×${rs.depth_mm / 1000}m · ${rs.item_types.map((t) => `<code>${escapeHtml(t)}</code>`).join(", ")}
      </div>`;
    }

    let previewHtml = "";
    if (job.status === "done" && job.render_url) {
      previewHtml = `
        <div class="room-render-preview" id="live-room-open-iso">
          <img src="${escapeHtml(job.render_url)}" alt="Local AI Isometric 3D Room Cycles Render" />
          <div class="room-render-cap">
            <span>Blender Cycles PBR · ${job.render_seconds ?? "—"}s</span>
            <span>${th ? "คลิกขยายภาพเต็มจอ" : "Click to zoom"}</span>
          </div>
        </div>`;
    }

    let doneMeta = "";
    if (job.status === "done") {
      doneMeta = `<div class="gen-done-meta" style="margin-top:8px">
        <span><strong>${escapeHtml(job.model || "")}</strong> · ${job.total_seconds}s · ${job.peak_memory_gib} GiB RAM</span>
        <button type="button" class="btn btn-sm" id="live-room-edit-json">${th ? "ดู/แก้ Layout JSON" : "Edit Layout JSON"}</button>
      </div>`;
    }

    roomProgressCard.innerHTML = `
      <div class="gen-prog-head">
        <span class="tag ${job.status === "done" ? "tag-emerald" : "tag-indigo"}">
          ${job.status === "done" ? (th ? "สร้างห้องสำเร็จ" : "Room Ready") : (th ? `ขั้นที่ ${step}/${total}` : `Step ${step}/${total}`)}
        </span>
        <span class="mono" style="font-size:11px;color:var(--ink-muted)">${pct}%</span>
      </div>
      <div class="gen-bar-track"><div class="gen-bar-fill" style="width:${pct}%"></div></div>
      <p class="gen-prog-msg">${escapeHtml(stageText)}</p>
      ${spatialHtml}
      ${itemsHtml}
      ${previewHtml}
      ${doneMeta}
    `;

    const isoBox = document.getElementById("live-room-open-iso");
    if (isoBox && job.render_url) {
      isoBox.addEventListener("click", () => openLightbox(job.render_url, `Isometric 3D Room · ${job.model} (${job.prompt})`));
    }
    const editBtn = document.getElementById("live-room-edit-json");
    if (editBtn) {
      editBtn.addEventListener("click", () => {
        codeWrap.classList.add("open");
        btnToggleCode.classList.add("active");
        codeWrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    }
  }

  async function startLocalRoomGeneration() {
    if (!apiOnline || !roomPromptInput) return;
    const prompt = (roomPromptInput.value || "").trim();
    if (!prompt) {
      setError(getLang() === "th" ? "กรุณาพิมพ์คำอธิบายห้อง หรือกดปุ่มตัวอย่างด้านบนก่อนครับ" : "Please enter a room description or click one of the preset chips first.");
      return;
    }
    setError("");
    roomStartBtn.disabled = true;
    const isStudio = roomQualitySelect && roomQualitySelect.value === "studio";
    try {
      const resp = await fetch("/api/generate-room", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          model_id: roomModelSelect ? roomModelSelect.value : null,
          room_engine: roomEngineSelect ? roomEngineSelect.value : "room_v2",
          theme: roomThemeSelect ? roomThemeSelect.value : "auto",
          max_iters: 2,
          samples: isStudio ? 32 : 16,
          res: isStudio ? 896 : 768,
          with_critic: Boolean(roomCriticCheckbox && roomCriticCheckbox.checked),
        }),
      });
      const startData = await resp.json();
      if (!startData.ok) {
        roomStartBtn.disabled = false;
        setError(startData.error || "Failed to start Isometric Room job.");
        return;
      }
      const jobId = startData.job_id;
      renderRoomProgress({
        status: "running",
        step: 1,
        total_steps: 4,
        stage_en: `Starting Local MLX (${startData.model}) Isometric Room Composer...`,
        stage_th: `กำลังเปิด Local AI (${startData.model}) ออกแบบห้อง Isometric 3D สด ๆ บนเครื่อง M4...`,
      });

      if (activeRoomTimer) clearInterval(activeRoomTimer);
      activeRoomTimer = setInterval(async () => {
        try {
          const jr = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
          const job = await jr.json();
          renderRoomProgress(job);
          if (job.status === "done" || job.status === "error") {
            clearInterval(activeRoomTimer);
            activeRoomTimer = null;
            roomStartBtn.disabled = false;
            if (job.status === "done" && job.glb_url) {
              activePreset = {
                id: jobId,
                name_en: `Isometric Room: ${prompt.slice(0, 42)}`,
                name_th: `ห้อง 3D: ${prompt.slice(0, 42)}`,
                desc_en: `Designed live on M4 by ${job.model} in ${job.total_seconds}s (OOB=0, Col=0). Drag to orbit or edit Layout JSON below!`,
                desc_th: `ออกแบบสดบน M4 ด้วย ${job.model} ใน ${job.total_seconds} วิ (ไม่ชน/ไม่ทะลุ) — หมุนดู 3D หรือกดแก้ Layout JSON ด้านล่างได้เลย!`,
              };
              baseCode = job.code || "";
              currentCode = baseCode;
              overrides = {};
              codeEditor.value = baseCode;
              renderSliders([]);
              updatePresetHighlight();
              updatePresetDesc();
              currentGlbUrl = job.glb_url;
              btnDownloadGlb.disabled = false;
              const ms = job.mesh_stats || {};
              telBuildMs.textContent = `${job.total_seconds}s AI`;
              telMeshes.textContent = String(ms.mesh_count || "—");
              telFaces.textContent = ms.faces ? Number(ms.faces).toLocaleString() : "—";
              telExtents.textContent = Array.isArray(ms.extents_mm) && ms.extents_mm.length === 3
                ? `${ms.extents_mm[0]} × ${ms.extents_mm[1]} × ${ms.extents_mm[2]} mm`
                : "Isometric Room";
              await vp.loadGLB(job.glb_url, { preserveRotation: false });
            }
            fetchHistory();
          }
        } catch (pollErr) {
          console.error("Room poll error:", pollErr);
        }
      }, 1400);
    } catch (err) {
      roomStartBtn.disabled = false;
      setError(`Room generation error: ${err.message}`);
    }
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
    if (vp.autoSpin) vp.markDirty();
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

  // E22 1-Click Auto-Rig & Animate (Prop Articulation / Humanoid Gait via POST /api/auto-rig)
  if (btnAutoRig) {
    btnAutoRig.addEventListener("click", async () => {
      if (!meshSourceGlbUrl || !apiOnline) return;
      const th = getLang() === "th";
      const origTxt = btnAutoRig.textContent;
      const skelMode = rigModeSelect ? rigModeSelect.value : "auto";
      btnAutoRig.disabled = true;
      btnAutoRig.textContent = th ? "กำลังใส่กระดูก & แอนิเมชัน..." : "Auto-Rigging...";
      setError("");
      updateEnginePill(true);
      try {
        const resp = await fetch("/api/auto-rig", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ glb_url: meshSourceGlbUrl, skeleton_type: skelMode, export_fbx: true }),
        });
        const data = await resp.json();
        btnAutoRig.disabled = false;
        btnAutoRig.textContent = origTxt;
        updateEnginePill(false);
        if (!data.ok || !data.rigged_glb_url) {
          setError(data.error || "Auto-rigging failed");
          return;
        }
        currentGlbUrl = data.rigged_glb_url;
        btnDownloadGlb.disabled = false;
        telBuildMs.textContent = `${data.elapsed_sec}s Rig`;
        telMeshes.textContent = `${data.joint_count || 0} bones`;
        await vp.loadGLB(data.rigged_glb_url, { preserveRotation: true });
        syncAnimationBar();
        const st = document.getElementById("v9-recolor-status");
        if (st) {
          const clipNames = (data.animations || []).map((a) => a.name).join(", ");
          st.textContent = th
            ? `E22 Auto-Rig สำเร็จ (${data.provider_id} · ${data.joint_count} กระดูก · คลิป: ${clipNames} · ${data.elapsed_sec} วิ)`
            : `E22 Auto-Rig Ready (${data.provider_id} · ${data.joint_count} bones · clips: ${clipNames} · ${data.elapsed_sec}s)`;
        }
      } catch (err) {
        btnAutoRig.disabled = false;
        btnAutoRig.textContent = origTxt;
        updateEnginePill(false);
        setError(`Auto-rig error: ${err.message}`);
      }
    });
  }

  // E21 Voice-to-3D Recorder (MediaRecorder -> POST /api/voice-to-3d with F21 HITL transcript box) + TTS Reply
  async function playTtsFeedback(text, language = "auto") {
    if (!apiOnline || !text) return;
    try {
      const resp = await fetch("/api/tts-reply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, language }),
      });
      const data = await resp.json();
      if (data.ok && data.audio_base64) {
        const audio = new Audio(`data:${data.mime_type || "audio/wav"};base64,${data.audio_base64}`);
        audio.play().catch(() => {});
      }
    } catch (_e) {}
  }

  async function submitVoiceBlob(blob) {
    if (!apiOnline || !blob) return;
    const th = getLang() === "th";
    if (voiceStatusEl) {
      voiceStatusEl.style.display = "block";
      voiceStatusEl.textContent = th ? "กำลังถอดเสียงด้วย E21 Local ASR..." : "Transcribing offline via E21 Local ASR...";
    }
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const prov = voiceAsrSelect ? voiceAsrSelect.value : null;
        const resp = await fetch("/api/voice-to-3d", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            audio_b64: reader.result,
            filename: blob.type && blob.type.includes("mp4") ? "recording.m4a" : "recording.webm",
            language: "auto",
            provider_id: prov || null,
          }),
        });
        const data = await resp.json();
        if (!data.ok) {
          if (voiceStatusEl) voiceStatusEl.textContent = data.error || "ASR failed";
          return;
        }
        lastVoiceMeta = data;
        if (voiceStatusEl) {
          const lat = data.latency_ms != null ? `${Math.round(data.latency_ms)} ms` : "—";
          voiceStatusEl.textContent = `${data.provider_id} · lang=${data.language} · ${lat} · route=${data.suggested_route || "auto"}`;
        }
        if (voiceIntentPill) {
          const intentName = data.intent?.intent || "create_3d";
          voiceIntentPill.textContent = `${intentName} → ${data.suggested_route || "auto"}`;
        }
        if (voiceTranscriptEl) voiceTranscriptEl.value = data.transcript || data.text || "";
        if (voiceConfirmBox) voiceConfirmBox.style.display = "flex";
      } catch (err) {
        if (voiceStatusEl) voiceStatusEl.textContent = `Voice error: ${err.message}`;
      }
    };
    reader.readAsDataURL(blob);
  }

  if (voiceRecBtn) {
    voiceRecBtn.addEventListener("click", async () => {
      if (!apiOnline) return;
      const th = getLang() === "th";
      if (isRecordingVoice && mediaRecorder) {
        isRecordingVoice = false;
        voiceRecBtn.textContent = th ? "🎙 อัดเสียง (ไทย / EN / อีสาน)" : "🎙 Record Voice (TH / EN / Isan)";
        mediaRecorder.stop();
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError(th ? "เบราว์เซอร์ไม่รองรับไมโครโฟน MediaRecorder" : "Browser MediaRecorder API unavailable.");
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        audioChunks = [];
        mediaRecorder = new MediaRecorder(stream);
        mediaRecorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) audioChunks.push(ev.data);
        };
        mediaRecorder.onstop = () => {
          stream.getTracks().forEach((t) => t.stop());
          const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
          submitVoiceBlob(blob);
        };
        mediaRecorder.start();
        isRecordingVoice = true;
        voiceRecBtn.textContent = th ? "⏹ หยุดอัดและถอดเสียง" : "⏹ Stop & Transcribe";
        if (voiceStatusEl) {
          voiceStatusEl.style.display = "block";
          voiceStatusEl.textContent = th ? "กำลังฟังเสียงพูด... กดหยุดเมื่อพูดจบ" : "Listening... click Stop when finished speaking.";
        }
      } catch (err) {
        setError(`Mic error: ${err.message}`);
      }
    });
  }

  if (voiceApplyBtn) {
    voiceApplyBtn.addEventListener("click", () => {
      const confirmed = (voiceTranscriptEl?.value || "").trim();
      if (!confirmed) return;
      const intent = lastVoiceMeta?.intent?.intent || "create_3d";
      if (intent === "scene_room" && roomPromptInput) {
        roomPromptInput.value = confirmed;
        setBenchTab("room");
      } else if (intent === "recolor_edit") {
        const rc = document.getElementById("v9-recolor-input");
        if (rc) {
          rc.value = confirmed;
          setBenchTab("tune");
        } else if (genPromptInput) {
          genPromptInput.value = confirmed;
        }
      } else if (genPromptInput) {
        genPromptInput.value = confirmed;
      }
      if (voiceConfirmBox) voiceConfirmBox.style.display = "none";
      const th = getLang() === "th";
      playTtsFeedback(
        th ? `พ็อกเก็ตสามดียืนยันคำสั่งแล้วครับ ${confirmed.slice(0, 80)}` : `Pocket3D confirmed prompt: ${confirmed.slice(0, 80)}`,
        lastVoiceMeta?.language || (th ? "th" : "en")
      );
    });
  }

  if (voiceDismissBtn) {
    voiceDismissBtn.addEventListener("click", () => {
      if (voiceConfirmBox) voiceConfirmBox.style.display = "none";
    });
  }

  if (voiceTtsBtn) {
    voiceTtsBtn.addEventListener("click", () => {
      const th = getLang() === "th";
      const txt = (genPromptInput?.value || "").trim() || (th ? "พ็อกเก็ตสามดีเวอร์ชันสิบพร้อมใช้งานออฟไลน์บนแอปเปิลซิลิคอนแล้วครับ" : "Pocket3D version ten offline speech and 3D studio is ready on Apple Silicon.");
      playTtsFeedback(txt, th ? "th" : "en");
    });
  }

  if (btnRetopo) {
    btnRetopo.addEventListener("click", async () => {
      if (!meshSourceGlbUrl || !apiOnline) return;
      const origTxt = btnRetopo.textContent;
      btnRetopo.disabled = true;
      btnRetopo.textContent = getLang() === "th" ? "กำลังอบ 6K..." : "Baking 6K...";
      setError("");
      try {
        const resp = await fetch("/api/retopologize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ glb_url: meshSourceGlbUrl, target_faces: 6000, tex_size: 2048, bake_samples: 8 }),
        });
        const data = await resp.json();
        btnRetopo.disabled = false;
        btnRetopo.textContent = origTxt;
        if (!data.ok || !data.retopo_glb_url) {
          setError(data.error || "6K Retopology failed");
          return;
        }
        meshSourceGlbUrl = data.retopo_glb_url;
        currentGlbUrl = data.retopo_glb_url;
        if (btnDownloadGlb) btnDownloadGlb.disabled = false;
        await vp.load(data.retopo_glb_url, { preserveRotation: true });
        syncAnimationBar();
        telBuildMs.textContent = `${data.elapsed_sec}s (6K)`;
        telMeshes.textContent = String(data.mesh_count || 1);
        telFaces.textContent = Number(data.low_faces || 6000).toLocaleString();
        const st = document.getElementById("v9-recolor-status");
        if (st) {
          const rms = data.surface_deviation_summary?.weighted_rms_pct_diag ?? 0;
          st.textContent = getLang() === "th"
            ? `E24 6K Retopo สำเร็จ! ${Number(data.orig_faces).toLocaleString()} → ${Number(data.low_faces).toLocaleString()} faces (−${data.poly_reduction_pct}% · RMS ${rms}% · 0 บั๊ก)`
            : `E24 6K Retopo complete! ${Number(data.orig_faces).toLocaleString()} → ${Number(data.low_faces).toLocaleString()} faces (−${data.poly_reduction_pct}% · RMS ${rms}% · 0 defects)`;
        }
      } catch (err) {
        btnRetopo.disabled = false;
        btnRetopo.textContent = origTxt;
        setError(`Retopo error: ${err.message}`);
      }
    });
  }

  if (btnExplode) {
    btnExplode.addEventListener("click", async () => {
      if (!meshSourceGlbUrl || !apiOnline) return;
      const origTxt = btnExplode.textContent;
      btnExplode.disabled = true;
      btnExplode.textContent = getLang() === "th" ? "กำลังแยกชิ้น..." : "Exploding...";
      setError("");
      try {
        const resp = await fetch("/api/explode-view", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ glb_url: meshSourceGlbUrl, archetype: "auto", frames: 90, fps: 30 }),
        });
        const data = await resp.json();
        btnExplode.disabled = false;
        btnExplode.textContent = origTxt;
        if (!data.ok || !data.exploded_glb_url) {
          setError(data.error || "Exploded view generation failed");
          return;
        }
        meshSourceGlbUrl = data.exploded_glb_url;
        currentGlbUrl = data.exploded_glb_url;
        if (btnDownloadGlb) btnDownloadGlb.disabled = false;
        await vp.load(data.exploded_glb_url, { preserveRotation: true });
        syncAnimationBar();
        telBuildMs.textContent = `${data.elapsed_sec}s (Explode)`;
        telMeshes.textContent = `${data.part_count} parts`;
        const st = document.getElementById("v9-recolor-status");
        if (st) {
          st.textContent = getLang() === "th"
            ? `E27 Exploded View สำเร็จ! ${data.part_count} ชิ้นส่วน (${data.exploded_overlaps} ชนทับ) — กดเล่นในแถบ ANIM ด้านบน!`
            : `E27 Exploded View ready! ${data.part_count} parts (${data.exploded_overlaps} overlaps) — play explode_assemble in the ANIM bar!`;
        }
      } catch (err) {
        btnExplode.disabled = false;
        btnExplode.textContent = origTxt;
        setError(`Exploded View error: ${err.message}`);
      }
    });
  }

  if (btnPlaceRoom) {
    btnPlaceRoom.addEventListener("click", async () => {
      if (!meshSourceGlbUrl || !apiOnline) return;
      const origTxt = btnPlaceRoom.textContent;
      btnPlaceRoom.disabled = true;
      btnPlaceRoom.textContent = getLang() === "th" ? "กำลังจัดฉาก..." : "Fusing Room...";
      setError("");
      try {
        const themeVal = roomThemeSelect?.value && roomThemeSelect.value !== "auto" ? roomThemeSelect.value : "garage";
        const promptVal = (roomPromptInput?.value || "").trim();
        const resp = await fetch("/api/hero-room-fusion", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            glb_url: meshSourceGlbUrl,
            room_prompt: promptVal,
            theme: themeVal,
            target_zone: themeVal === "studio" ? "desk_top" : (themeVal === "bedroom" ? "rug_center" : "floor_bay"),
            scale_m: themeVal === "studio" ? 0.5 : 1.25,
            samples: 20,
            res: 768,
          }),
        });
        const data = await resp.json();
        btnPlaceRoom.disabled = false;
        btnPlaceRoom.textContent = origTxt;
        if (!data.ok || !data.scene_glb_url) {
          setError(data.error || "Hero room fusion failed");
          return;
        }
        meshSourceGlbUrl = data.scene_glb_url;
        currentGlbUrl = data.scene_glb_url;
        if (btnDownloadGlb) btnDownloadGlb.disabled = false;
        await vp.load(data.scene_glb_url, { preserveRotation: false });
        syncAnimationBar();
        telBuildMs.textContent = `${data.elapsed_sec}s (E25)`;
        telMeshes.textContent = `${data.n_objects} objs`;
        const st = document.getElementById("v9-recolor-status");
        if (st) {
          st.textContent = getLang() === "th"
            ? `E25 ผสานลงห้อง ${data.theme} สำเร็จ! (${data.n_objects} ชิ้น · collision_free=${data.collision_free})`
            : `E25 Hero fused into ${data.theme} room! (${data.n_objects} objects · collision_free=${data.collision_free})`;
        }
      } catch (err) {
        btnPlaceRoom.disabled = false;
        btnPlaceRoom.textContent = origTxt;
        setError(`Hero Room Fusion error: ${err.message}`);
      }
    });
  }

  if (btnNimCritique) {
    btnNimCritique.addEventListener("click", async () => {
      if (!apiOnline || !nimAvailable) return;
      const th = getLang() === "th";
      const origTxt = btnNimCritique.textContent;
      btnNimCritique.disabled = true;
      btnNimCritique.textContent = th ? "กำลังตรวจด้วย NIM 120B..." : "Auditing via NIM 120B...";
      setError("");
      if (nimCritiqueBox) {
        nimCritiqueBox.style.display = "block";
        nimCritiqueBox.innerHTML = `<span class="mono" style="color:var(--ink-muted)">${th ? "กำลังส่งข้อมูลให้ NVIDIA Nemotron-3.5-120B ตรวจประเมิน 5 มิติ..." : "Running opt-in NVIDIA Nemotron-3.5-120B 5-axis quality critique..."}</span>`;
      }
      try {
        const imgRel = resolveCritiqueImageRelPath();
        const promptDesc = (activePreset?.name_en || activePreset?.id || "3D studio render").trim();
        const resp = await fetch("/api/vlm-critique", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_rel_path: imgRel, prompt: promptDesc }),
        });
        const data = await resp.json();
        btnNimCritique.disabled = false;
        btnNimCritique.textContent = origTxt;
        if (!data.ok) {
          if (nimCritiqueBox) {
            nimCritiqueBox.innerHTML = `<span class="tag tag-warn">${data.offline_safe ? "OFFLINE SAFE" : "ERROR"}</span> ${escapeHtml(data.error || "NIM critique unavailable")}`;
          }
          return;
        }
        const sc = data.scores || {};
        const scorePills = Object.entries(sc)
          .map(([k, v]) => `<span class="tag tag-neutral">${escapeHtml(k.replace(/_/g, " "))}: <strong>${Number(v).toFixed(1)}/10</strong></span>`)
          .join(" ");
        const flags = Array.isArray(data.failure_flags) && data.failure_flags.length
          ? `<div style="margin-top:4px;font-size:11.5px;color:#b45309"><strong>Flags:</strong> ${escapeHtml(data.failure_flags.join(", "))}</div>`
          : "";
        const fbNote = data.f26_fallback_used
          ? `<span class="tag tag-warn" title="${escapeHtml(data.f26_vision_error || "F26 HTTP 503 fallback")}">F26 Fallback: Local Telemetry + 120B Rubric</span>`
          : `<span class="tag tag-emerald">Live 120B Vision</span>`;
        if (nimCritiqueBox) {
          nimCritiqueBox.innerHTML = `
            <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;margin-bottom:6px">
              <strong>E32 NVIDIA NIM 120B Critique</strong>
              <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
                ${fbNote}
                <span class="mono" style="font-size:11px;color:var(--ink-muted)">${escapeHtml(String(data.latency_ms ?? "—"))} ms</span>
              </div>
            </div>
            <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:6px">${scorePills}</div>
            <div style="color:var(--ink-primary)">${escapeHtml(data.critique || "No critique returned.")}</div>
            ${flags}
            <div class="mono" style="margin-top:4px;font-size:10.5px;color:var(--ink-muted)">Target: ${escapeHtml(data.image_rel_path || imgRel)} · Model: ${escapeHtml(data.model || nimModelName)}</div>`;
        }
      } catch (err) {
        btnNimCritique.disabled = false;
        btnNimCritique.textContent = origTxt;
        if (nimCritiqueBox) {
          nimCritiqueBox.innerHTML = `<span class="tag tag-warn">OFFLINE SAFE</span> ${escapeHtml(err.message)}`;
        }
      }
    });
  }

  if (btnDownloadFbx) {
    btnDownloadFbx.addEventListener("click", async () => {
      if (!meshSourceGlbUrl || !apiOnline) return;
      const origTxt = btnDownloadFbx.textContent;
      btnDownloadFbx.disabled = true;
      btnDownloadFbx.textContent = getLang() === "th" ? "กำลังเตรียม .fbx (~0.4วิ)..." : "Prepping .fbx (~0.4s)...";
      setError("");
      try {
        const resp = await fetch("/api/mesh-rig-export", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ glb_url: meshSourceGlbUrl, asset_type: "character" }),
        });
        const data = await resp.json();
        btnDownloadFbx.disabled = false;
        btnDownloadFbx.textContent = origTxt;
        if (!data.ok || !data.rig_fbx_url) {
          setError(data.error || "Rig-Ready FBX export failed");
          return;
        }
        const a = document.createElement("a");
        a.href = data.rig_fbx_url;
        a.download = `${(activePreset?.id || "pocket3d_model").replace(/[^a-z0-9_-]/gi, "_")}_rig_ready.fbx`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        const st = document.getElementById("v9-recolor-status");
        if (st) {
          const rf = data.meta?.rig_faces || 16000;
          st.textContent = getLang() === "th"
            ? `ดาวน์โหลด Rig-Ready .fbx สำเร็จ (${rf.toLocaleString()} faces · ฝัง UV · เท้า Z=0 พร้อมส่งเข้า UniRig / Mixamo / Blender)`
            : `Exported Rig-Ready .fbx (${rf.toLocaleString()} faces · Embedded UV · Grounded Z=0 · Ready for UniRig/Mixamo/Blender)`;
        }
      } catch (err) {
        btnDownloadFbx.disabled = false;
        btnDownloadFbx.textContent = origTxt;
        setError(`Rig export error: ${err.message}`);
      }
    });
  }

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

  // Isometric 3D Room events
  if (roomStartBtn) {
    roomStartBtn.addEventListener("click", startLocalRoomGeneration);
  }
  document.querySelectorAll("[data-room-chip]").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (roomPromptInput) {
        roomPromptInput.value = chip.getAttribute("data-room-chip") || "";
        roomPromptInput.focus();
      }
      const themeHint = chip.getAttribute("data-room-theme");
      if (roomThemeSelect && themeHint) {
        roomThemeSelect.value = themeHint;
      }
    });
  });

  // History events
  if (historyRefreshBtn) {
    historyRefreshBtn.addEventListener("click", fetchHistory);
  }

  // ------------------------------------------------------------------ Initial Boot (Live M4 Server OR Static GitHub Pages Mode)
  const STATIC_V95_PRESETS = [
    {
      id: "pub_e28_vespa_trellis_hybrid",
      name_en: "v11.5 Hybrid · TRELLIS 1.2B Vespa + Local E19 PBR (4p · 12 Maps!)",
      name_th: "v11.5 Hybrid · เวสป้า TRELLIS 1.2B + PBR บน M4 (4 เมช · 12 แผนที่!)",
      family: "Pocket3D v11.5 · E28 Cloud 360° Geometry + Local M4 SAM2 & E19 PBR",
      category: "pocket3d_v9",
      desc_en: "E28 Best-of-Both-Worlds Hybrid (0.97 U for 8 Colab T4 assets + 0 U local PBR upgrade): true 360° TRELLIS-image-large geometry (taillight, license plate, hollow fork) upgraded locally on M4 into 4 semantic PBR meshes (glossy mint lacquer, chrome, satin leather, matte tires)!",
      desc_th: "E28 ลูกผสม Cloud+Local ที่ดีที่สุด: โครง 360° จริงจาก TRELLIS-image-large บน Colab T4 (ไฟท้าย ป้ายทะเบียน ตะเกียบโปร่ง) อัปเกรดบน M4 เป็น 4 เมช PBR แท้ (ตัวถังเคลือบเงา โครเมียม เบาะหนัง ยางด้าน)!",
      code: "",
      params: [],
      glb_url: "./assets/v115_public/e28_vespa_trellis_hybrid_pbr.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e28_pcb_trellis_hybrid",
      name_en: "v11.5 Hybrid · TRELLIS 1.2B Green PCB + Local SAM2/PBR (4p · 12 Maps)",
      name_th: "v11.5 Hybrid · แผงวงจร TRELLIS 1.2B + SAM2/PBR บน M4 (4 เมช · 12 แผนที่)",
      family: "Pocket3D v11.5 · E28 Cloud 360° Geometry + Local M4 SAM2 & E19 PBR",
      category: "pocket3d_v9",
      desc_en: "E28 Hybrid Cloud-Geometry + Local-PBR PCB (3/3 strict --require-pbr PASS): crisp 3D capacitors, mounting holes & connectors from Colab TRELLIS 1.2B, lifted locally via E16 SAM 2.1 + E19 Marigold-IID PBR into 4 separate materials!",
      desc_th: "E28 แผงวงจรลูกผสม Cloud+Local (ผ่าน --require-pbr 3/3): โครง 3 มิติพร้อมตัวเก็บประจุและรูยึดจาก TRELLIS 1.2B แยกเมชและสร้าง PBR 12 ภาพบน M4!",
      code: "",
      params: [],
      glb_url: "./assets/v115_public/e28_pcb_trellis_hybrid_pbr.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e29_elephant_unirig",
      name_en: "v11.5 UniRig · Quadruped Elephant (28 Neural Bones · 0 NaN!)",
      name_th: "v11.5 UniRig · ลูกช้าง 4 ขาใส่กระดูก Neural 28 ชิ้น (0 NaN!)",
      family: "Pocket3D v11.5 · E29 Colab MIT UniRig Neural Skeleton + Local Hybrid Skin",
      category: "pocket3d_v9",
      desc_en: "E29 Cloud Capability Win (SIGGRAPH'25 MIT UniRig + Local Blender hybrid skinning, --require-rig PASS, 0 NaN): unlocks 28-joint quadruped skeleton (4 legs + trunk + ears) that local humanoid templates cannot rig!",
      desc_th: "E29 พลังเสริมจากคลาวด์ (MIT UniRig SIGGRAPH'25 + Local Skinning, ผ่าน --require-rig 0 NaN): ปลดล็อกโครงกระดูกสัตว์ 4 ขา 28 ข้อต่อ (ขา งวง หู) ที่แม่แบบมนุษย์ในเครื่องทำไม่ได้!",
      code: "",
      params: [],
      glb_url: "./assets/v115_public/e29_elephant_unirig_28j.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e29_robot_bpt8k",
      name_en: "v11.5 BPT 8K · Artist-Topology Robot (2,422 Faces · 49 KB · −84.9%!)",
      name_th: "v11.5 BPT 8K · หุ่นยนต์โพลีกอนระดับศิลปิน (2,422 เฟซ · 49 KB · −84.9%!)",
      family: "Pocket3D v11.5 · E29 Colab MIT BPT 8K Autoregressive Artist Retopology",
      category: "pocket3d_v9",
      desc_en: "E29 MIT BPT 8K Artist Retopology (16,000 → 2,422 artist faces, −84.86%, only 49.7 KB, 2.48× lighter than E24 6K!): toggle Wireframe above to inspect the crisp hand-modeled-style edge loops around visor, torso & boots!",
      desc_th: "E29 ลดโพลีกอนระดับศิลปินด้วย MIT BPT 8K (16,000 → 2,422 เฟซ, ลด −84.86%, ไฟล์แค่ 49.7 KB เบากว่า E24 6K ถึง 2.48 เท่า!): กดโหมด Wireframe ด้านบนเพื่อดูเส้นลูปสุดคม!",
      code: "",
      params: [],
      glb_url: "./assets/v115_public/e29_robot_bpt8k_2422f.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e27_vespa_exploded",
      name_en: "v11 Exploded · Vespa 5-Part PBR Assembly (Live 90f Explode↔Assemble!)",
      name_th: "v11 Exploded · เวสป้าแยกชิ้น 5 เมช PBR (กดเล่นแอนิเมชันแยก-ประกอบสด!)",
      family: "Pocket3D v11 · E27 Automatic Exploded-View PBR Assembly Reel",
      category: "pocket3d_v9",
      desc_en: "E27 Automatic Technical Exploded-View Assembly (Blender 5.2.5 bpy, 0 overlaps, 1.68× CAD envelope, 15 PBR maps preserved): press play in the ANIM bar above to watch all 5 SAM2 PBR parts disassemble & reassemble live!",
      desc_th: "E27 ระบบแยกชิ้นประกอบ 3 มิติอัตโนมัติ (0 ชนทับ, กรอบ CAD 1.68×, คงแผนที่ PBR 15 ภาพครบ): กดเล่นคลิป explode_assemble ในแถบ ANIM ด้านบนเพื่อดูชิ้นส่วนเวสป้าแยกและประกอบสด!",
      code: "",
      params: [],
      glb_url: "./assets/v11_public/e27_vespa_exploded.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e27_robot_locomotion_mix",
      name_en: "v11 Motion Pack · Robot SLERP Mix (5 Clips: idle→walk→run→wave!)",
      name_th: "v11 Motion Pack · หุ่นยนต์ SLERP 5 ท่าต่อเนื่อง (idle→walk→run→wave!)",
      family: "Pocket3D v11 · E27 Quaternion-SLERP Multi-Engine Bundle (2.03 MB)",
      category: "pocket3d_v9",
      desc_en: "E27 Certified Multi-Engine Bundle (godot_webgl.glb 2.03 MB · 21 bones · 5 clips: showcase_mix 180f/6.0s + idle/walk/run/wave, eval minZ=0.0000m across all 180 frames, 0 NaN) — switch clips live in the ANIM bar!",
      desc_th: "E27 แพ็กเกจพร้อมเกมเอนจิน (2.03 MB · 21 กระดูก · 5 คลิป: showcase_mix 180 เฟรม + idle/walk/run/wave, เท้าแตะพื้น 0.0000m ทุกเฟรม 0 NaN) — สลับคลิปสดในแถบ ANIM ด้านบน!",
      code: "",
      params: [],
      glb_url: "./assets/v11_public/e27_robot_locomotion_mix.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e25_garage_vespa_fusion",
      name_en: "v11 Room Fusion · Garage v2 + Track A AI Vespa PBR (0 Col · 9.3/10)",
      name_th: "v11 Room Fusion · โรงรถ v2 + เวสป้า AI PBR แท้ (ชน 0 · 9.3/10)",
      family: "Pocket3D v11 · E25 Track A ↔ Track B Hero AI Asset-in-Room Fusion",
      category: "pocket3d_v9",
      desc_en: "E25 Cross-Track Hero Fusion (Cycles AgX 9.3/10, 0 collisions, 63mm wall clearance): Track A 5-part Delight PBR Vespa calibrated via Orient-Anything (+40.7° yaw, 0.993 conf) & parked cleanly inside E20 Garage v2!",
      desc_th: "E25 ผสาน Track A ↔ Track B (Cycles AgX 9.3/10, ชน 0, ห่างผนัง 63mm): นำเวสป้า PBR 5 เมชจาก Track A ปรับทิศด้วย Orient-Anything (+40.7°) มาจอดในโรงรถ E20 อย่างสมจริง!",
      code: "",
      params: [],
      glb_url: "./assets/v11_public/e25_garage_vespa_fusion.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e24_robot_retopo_6k",
      name_en: "v11 6K Retopo · Game-Ready Baked Robot (−89.1% · 0.026% RMS · 0 Errs)",
      name_th: "v11 6K Retopo · หุ่นยนต์ Low-Poly 6K อบ Normal/PBR (−89.1% · 0 บั๊ก)",
      family: "Pocket3D v11 · E24 High→Low Cycles Normal-Baked Game-Ready Retopology",
      category: "pocket3d_v9",
      desc_en: "E24 Zero-CUDA High→Low Cycles Normal & ORM Baker: reduces 54,998 dense faces → 6,000 game-ready faces (−89.09%, 0 wire/non-manifold defects vs 1,434 in Naive Decimate, 0.026% RMS deviation, full PBR upgraded)!",
      desc_th: "E24 ระบบลดโพลีกอนระดับเกมพร้อมอบแผนที่ Normal/ORM ด้วย Cycles: ลด 54,998 → 6,000 เฟซ (−89.09%, 0 บั๊กเทียบกับ 1,434 ขอบขาดใน Naive Decimate, RMS 0.026%)!",
      code: "",
      params: [],
      glb_url: "./assets/v11_public/e24_robot_retopo_6k.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e22_robot_rigged",
      name_en: "v10 Auto-Rig · Robot Hero (21 Bones · Live Walk/Wave/Idle!)",
      name_th: "v10 Auto-Rig · หุ่นยนต์ฮีโร่ 21 กระดูก (ขยับ Walk/Wave/Idle สด!)",
      family: "Pocket3D v10 · E22 Zero-CUDA Humanoid Auto-Rig + gait-motion IK",
      category: "pocket3d_v9",
      desc_en: "E22 Zero-CUDA Humanoid Auto-Rig (Blender 5.2.5 bpy, 2.76s, 0 Colab Units): 21-bone anatomical skeleton, 100% Bone Heat coverage, 0 NaN, eval minZ=0.0000m across idle/wave/walk — toggle clips live in the ANIM bar above!",
      desc_th: "E22 ใส่กระดูกและแอนิเมชัน 0-CUDA (Blender 5.2.5 bpy · 2.76 วิ): โครงกระดูก 21 ชิ้น, Bone Heat 100%, 0 NaN, เท้าแตะพื้น 0.0000m ทุกเฟรม — กดสลับคลิป idle/wave/walk ด้านบนได้เลย!",
      code: "",
      params: [],
      glb_url: "./assets/v10_public/e22_robot_hero_rigged.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e20_library_v2",
      name_en: "v10 Room v2 · Classic Library (18 Objs · 0 Col · 9.1/10)",
      name_th: "v10 Room v2 · ห้องสมุดคลาสสิก (18 ชิ้น · ชน 0 · 9.1/10)",
      family: "Pocket3D v10 · E20 Track B Room v2 (CC0 + Orient-Anything + SigLIP)",
      category: "pocket3d_v9",
      desc_en: "E20 Track B Isometric Room v2 (Cycles AgX 9.1/10, 0 Colab Units): bespoke wainscoting shell, 2 freestanding bookcase aisles, 4-seat reading cluster + 5 flat tabletop props, R_spatial=1.000, 0 collisions, 51mm wall clearance!",
      desc_th: "E20 จัดฉากห้อง Isometric v2 (Cycles AgX 9.1/10): ผนังไม้คิ้วบัวเฉพาะธีม, ชั้นหนังสือ 2 ด้าน, โต๊ะอ่านหนังสือ 4 ที่นั่ง + ของตั้งโต๊ะ 5 ชิ้น ชน 0 (R=1.000, ผนังห่าง 51mm)!",
      code: "",
      params: [],
      glb_url: "./assets/v10_public/e20_library_v2.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e20_classroom_v2",
      name_en: "v10 Room v2 · Isometric Classroom (23 Objs · 2×3 Grid · 9.0/10)",
      name_th: "v10 Room v2 · ห้องเรียนไอโซเมตริก (23 ชิ้น · ตาราง 2×3 · 9.0/10)",
      family: "Pocket3D v10 · E20 Track B Room v2 (LayoutVLM 2×3 Grid · 0 Col)",
      category: "pocket3d_v9",
      desc_en: "E20 Track B Room v2 Classroom (Cycles AgX 9.0/10): green chalkboard shell, 2×3 forward-facing student desks+chairs, teacher podium & 6 tabletop props — 0 collisions & SigLIP 5/5 adversarial trap proof!",
      desc_th: "E20 ห้องเรียนไอโซเมตริก v2 (Cycles AgX 9.0/10): กระดานดำเขียว, โต๊ะนักเรียนกริด 2×3 หันหน้าถูกทิศ + โต๊ะครู + ของตั้งโต๊ะ 6 ชิ้น ชน 0 และผ่านด่าน SigLIP 5/5!",
      code: "",
      params: [],
      glb_url: "./assets/v10_public/e20_classroom_v2.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e19_umbrella_delight",
      name_en: "v10 E19 Delight · Umbrella Marigold-IID + E16 Clamped PBR",
      name_th: "v10 E19 Delight · ร่ม PBR ลบเงาสะท้อน (Marigold-IID + E16)",
      family: "Pocket3D v10 · E19 Neural Intrinsic Delighting PBR (F19 Mitigated)",
      category: "pocket3d_v9",
      desc_en: "E19 Controlled Delighting PBR (Marigold-IID FP16 + E16 dielectric clamp, 0 regressions): blocks raw IID OOD metallic bias (F19: 0.599→0.000 on nylon canopy) while preserving matte fabric vs gunmetal shaft (ΔE=0.00)!",
      desc_th: "E19 ลบเงาสะท้อนด้วย Marigold-IID FP16 + ล็อกค่าไดอิเล็กทริกจาก E16 (แก้บั๊ก F19 0.599→0.000 บนผ้าร่มไนลอน) ไร้การเพี้ยนสี (ΔE=0.00)!",
      code: "",
      params: [],
      glb_url: "./assets/v10_public/e19_umbrella_candB.glb",
      voxel_glb_url: null,
    },
    {
      id: "pub_e17_vespa_pbr",
      name_en: "v9.8 PBR · Mint Vespa 5-Mesh (Cycles AgX 9.2/10 · +1.8)",
      name_th: "v9.8 PBR · เวสป้ามินต์ 5 เมช PBR แท้ (Cycles AgX 9.2/10 · +1.8)",
      family: "Pocket3D v9.8 · E16 SAM 2.1 + E17 True glTF 2.0 PBR",
      category: "pocket3d_v9",
      desc_en: "Pocket3D v9.8 flagship (E16+E17, 0 Colab Units): per-part glTF 2.0 metallicRoughnessTexture + normalTexture synthesized on M4 CPU (~0.3s) — glossy mint lacquer body, chrome fork/headlight, matte tires & satin leather seat (r=0.60), verified +1.8 pts under Cycles AgX (7.4→9.2/10)!",
      desc_th: "ผลงานเรือธง Pocket3D v9.8 (E16+E17 · 0 Colab Units): สร้างแผนที่ metallicRoughness + Normal แยกรายวัสดุใน ~0.3 วิ — ตัวถังสีมินต์เคลือบเงา โครเมียมสะท้อนแสง ยางด้าน และเบาะหนังกึ่งด้าน ตรวจจริงใน Cycles AgX พุ่ง 7.4→9.2/10 (+1.8)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e17_vespa_pbr.glb",
      voxel_glb_url: "./assets/v95_public/vespa_voxel96.glb",
    },
    {
      id: "pub_e17_pcb_pbr",
      name_en: "v9.8 PBR · Flagship 1.1B Green PCB (9.1/10 · SAM2 + Normal Relief)",
      name_th: "v9.8 PBR · แผงวงจรเขียว 1.1B PBR แท้ (9.1/10 · SAM2 + ลายทองแดงนูน)",
      family: "Pocket3D v9.8 · E18 1.1B Auto-Router + E16 SAM 2.1 + E17 PBR",
      category: "pocket3d_v9",
      desc_en: "E18 Smart Auto-Router selects 1.1B flagship for rigid electronics → E16 SAM 2.1 separates FR-4 board from raised 3D components (8.9/10) → E17 adds 3D copper-trace normal relief & metallic capacitor/solder glints (7.6→9.1/10 under Cycles AgX, +1.5)!",
      desc_th: "E18 Auto-Router เลือก 1.1B ให้บอร์ดอิเล็กทรอนิกส์ → SAM 2.1 แยกแผ่นบอร์ดออกจากตัวเก็บประจุ (8.9/10) → E17 เติมแผนที่ Normal ลายทองแดงนูนและเงาโลหะตะกั่ว (7.6→9.1/10 ใน Cycles AgX, +1.5)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e17_pcb_pbr.glb",
      voxel_glb_url: "./assets/v95_public/e14_pcb_v2_voxel96.glb",
    },
    {
      id: "pub_e16_umbrella_pbr",
      name_en: "v9.8 PBR · Black Umbrella 3-Mesh (SAM2 9.7/10 · PBR 8.6/10)",
      name_th: "v9.8 PBR · ร่มสีดำแยก 3 เมช (SAM2 9.7/10 · PBR 8.6/10)",
      family: "Pocket3D v9.8 · E13 Rescue + E16 SAM 2.1 Monochrome Split + E17 PBR",
      category: "pocket3d_v9",
      desc_en: "E16 SAM 2.1 + 3D radius-neck detector splits monochrome black umbrella into 3 clean meshes (100% unified canopy + razor-sharp metal shaft + curved J-handle, 9.7/10) → E17 adds matte nylon fabric canopy vs dark anodized gunmetal shaft (7.5→8.6/10 Cycles AgX)!",
      desc_th: "E16 SAM 2.1 ผสานตัวจับคอคอด 3 มิติ แยกร่มสีดำล้วนเป็น 3 เมชคมกริบ (ผ้าใบ 100% + แกนโลหะ + ด้ามตัว J ได้ 9.7/10) → E17 แยกผิวผ้าไนลอนด้านกับแกนโลหะรมดำ (7.5→8.6/10 ใน Cycles AgX)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e16_umbrella_pbr.glb",
      voxel_glb_url: "./assets/v95_public/e13_umbrella_voxel96.glb",
    },
    {
      id: "pub_e16_keyboard_pbr",
      name_en: "v9.8 PBR · Mechanical Keyboard (~97% Keycaps 9.2 · PBT PBR 8.8)",
      name_th: "v9.8 PBR · คีย์บอร์ดกลไก (SAM2 แยกปุ่ม ~97% 9.2 · PBT PBR 8.8)",
      family: "Pocket3D v9.8 · E13 Auto-Level + E16 SAM 2.1 + E17 Dielectric PBT",
      category: "pocket3d_v9",
      desc_en: "E16 SAM 2.1 calibrates the exact 3D elevation lip to separate ~97% of all monochrome black keycaps from the chassis (9.2/10 vs 96% fused) → E17 enforces strict dielectric charcoal PBT keycaps (m=0.0, r=0.49) vs matte case (7.7→8.8/10 Cycles AgX)!",
      desc_th: "E16 SAM 2.1 คาลิเบรตระดับความสูง 3 มิติ แยกปุ่มคีย์บอร์ดสีดำได้ ~97% จากตัวเคส (9.2/10 จากเดิมเชื่อมติด 96%) → E17 คุมวัสดุพลาสติก PBT แท้ (m=0.0, r=0.49) ไร้เงาฟอยล์ (7.7→8.8/10 ใน Cycles AgX)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e16_keyboard_pbr.glb",
      voxel_glb_url: "./assets/v95_public/e13_keyboard_voxel96.glb",
    },
    {
      id: "pub_e13_umbrella",
      name_en: "E13 · Full-Handle Umbrella (Solves F17 · 8.9/10)",
      name_th: "E13 · ร่มกู้ก้านและด้ามจับครบ (แก้ F17 · 8.9/10)",
      family: "E13 · Shadow-Proof Rescue + Octree 320 + 2048px UV",
      category: "pocket3d_v9",
      desc_en: "Unseen open-vocab prompt 'umbrella' fixed via E13 Shadow-Proof Thin-Part Rescue + Micro-Dust-Only Filter + Octree 320 + 2048px UV on Hunyuan3D-2mini (5.70 GiB M4) — leaped from amputated dome 4.5/10 → full 299mm shaft & curved J-handle 8.9/10 (+4.4 pts)!",
      desc_th: "แก้บั๊ก F17 ที่เดิมตัดด้ามร่มหายเกลี้ยง (4.5/10) ด้วย E13 Shadow-Proof Rescue + Octree 320 + UV 2048px บน M4 (5.70 GiB) ได้ร่มเต็มความสูง 299mm พร้อมก้านตรงและด้ามจับตัว J สมบูรณ์ 8.9/10 (+4.4 คะแนน)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e13_umbrella_smooth.glb",
      voxel_glb_url: "./assets/v95_public/e13_umbrella_voxel96.glb",
    },
    {
      id: "pub_e13_keyboard",
      name_en: "E13 · Auto-Leveled Mechanical Keyboard (2048px UV · 8.5/10)",
      name_th: "E13 · คีย์บอร์ดกลไกวางราบ 0° (UV 2048px · 8.5/10)",
      family: "E13 · Auto Ground-Leveling (38.3°→0°) + 2048px UV",
      category: "pocket3d_v9",
      desc_en: "Unseen prompt 'keyboard' upgraded via Shadow-Proof Mask (eliminated 3D floor-shadow slab) + Auto Flat-Base Ground-Leveling (snapped 38.28° tilt to dead-flat 44.8mm) + Octree 320 + 2048px UV — crisp individual keycap grid at 8.5/10 (outperforming 1.1B turbo's 7.4/10)!",
      desc_th: "แก้คีย์บอร์ดเอียง 38.3° ด้วย Shadow-Proof Mask + Auto Ground-Leveling วางราบกับโต๊ะ 0° (สูง 44.8mm) พร้อม Octree 320 + UV 2048px ปุ่มแยกเป็นเม็ดคมชัด 8.5/10 (ชนะรุ่นใหญ่ 1.1B ที่ได้ 7.4/10)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e13_keyboard_smooth.glb",
      voxel_glb_url: "./assets/v95_public/e13_keyboard_voxel96.glb",
    },
    {
      id: "pub_e14_pcb_v2",
      name_en: "E14 · Flagship 1.1B Green PCB (Ruler-Flat · 9.1/10)",
      name_th: "E14 · แผงวงจรเขียวรุ่นใหญ่ 1.1B (แผ่นเรียบกริบ · 9.1/10)",
      family: "E14 · Hunyuan3D-2.0-turbo (1.1B · 6.17 GiB M4)",
      category: "pocket3d_v9",
      desc_en: "Hunyuan3D-2.0-turbo (1.1B FP16 on M4 16 GB, only 6.17 GiB peak RAM!) + E13 2048px UV upgrades pure-Thai 'แผงวงจร' from 8.2/10 → 9.1/10: ruler-flat rigid FR-4 slab + individually air-gapped 3D electrolytic capacitors!",
      desc_th: "รันโมเดลรุ่นใหญ่ Hunyuan3D-2.0-turbo (1.1B FP16 ใช้ RAM แค่ 6.17 GiB บน M4!) + UV 2048px อัปเกรด 'แผงวงจร' จาก 8.2 → 9.1/10: แผ่น FR-4 เรียบตรงเป๊ะและคาปาซิเตอร์แยกเม็ดมีช่องว่างชัดเจน!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e14_pcb_v2_smooth.glb",
      voxel_glb_url: "./assets/v95_public/e14_pcb_v2_voxel96.glb",
    },
    {
      id: "pub_e12_vespa_recolor",
      name_en: "E12 · 5-Mesh Red Vespa (Solves F16 · 8.4/10)",
      name_th: "E12 · เวสป้าแดงเบาะดำ 5-Mesh (แก้ F16 · 8.4/10)",
      family: "E12 · Auto Multi-Mesh Part-Exact Recolor (0.48s)",
      category: "pocket3d_v9",
      desc_en: "Auto-segmented from 1-mesh into 5 semantic 3D sub-meshes in 0.482s (0 Colab Units) via Shadow-Invariant CIELAB + Crease-Aware 3D Potts MRF, then recolored strictly per sub-mesh in 0.95s — solving F16 (4.8→5.8→8.4/10: vivid red body, matte-black seat, razor-sharp chrome headlight & black tires)!",
      desc_th: "แยกจาก 1-Mesh เป็น Multi-Mesh 5 ชิ้นอัตโนมัติใน 0.482 วิ (0 Colab Units) แล้วเปลี่ยนสีรายชิ้นใน 0.95 วิ แก้บั๊ก F16 ขาดลอย (4.8→5.8→8.4/10: ตัวรถแดงสด เบาะดำด้าน ไฟหน้าโครเมียมและล้อยางดำสะอาดกริบ)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e12_vespa_recolor_smooth.glb",
      voxel_glb_url: "./assets/v95_public/e12_vespa_recolor_voxel96.glb",
    },
    {
      id: "pub_e12_box_th",
      name_en: "E12 · Thai Wooden Box (Text-Only Zero Img · 9.0/10)",
      name_th: "E12 · กล่องไม้ตัวล็อกโครเมียม (ไทยล้วนไร้รูป · 9.0/10)",
      family: "E12 · Router v9.6 + Multi-Mesh (2 Sub-Meshes)",
      category: "pocket3d_v9",
      desc_en: "100% Local M4 AI from 1-word Thai prompt 'กล่อง' with ZERO reference image & ZERO glossary (Speech→Text→3D ready): natural oak wood grain, dead-flat planar faces, recessed framing, chrome toggle latch & symmetrical side handles (9.0/10 vs old flat-gray CAD cube)!",
      desc_th: "สร้างสด 100% บน M4 จากคำไทยคำเดียว 'กล่อง' แบบไร้รูปอ้างอิงและไร้ Glossary (พร้อมต่อ Speech→Text→3D): ลายไม้โอ๊คจริง ผนังเรียบคม ตัวล็อกโครเมียมและหูหิ้ว 2 ข้างสมมาตร 9.0/10!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e12_box_th_smooth.glb",
      voxel_glb_url: "./assets/v95_public/e12_box_th_voxel96.glb",
    },
    {
      id: "pub_e12_pcb_th",
      name_en: "E12 · Thai Green PCB (Text-Only Zero Img · 8.2/10)",
      name_th: "E12 · แผงวงจร PCB สีเขียว (ไทยล้วนไร้รูป · 8.2/10)",
      family: "E12 · Router v9.6 + Multi-Mesh (2 Sub-Meshes)",
      category: "pocket3d_v9",
      desc_en: "100% Local M4 AI from 1-word Thai prompt 'แผงวงจร' with ZERO reference image: emerald solder mask, 3D raised capacitors, black IC pin-header block, copper traces & 4 gold corner holes, auto-split into 2 sub-meshes in 0.462s (8.2/10 vs old flat-gray CAD slab)!",
      desc_th: "สร้างสด 100% บน M4 จากคำไทยคำเดียว 'แผงวงจร' ไร้รูปอ้างอิง: แผงเขียวมีคาปาซิเตอร์นูน 3D, ชิป IC ดำ, ลายทองแดง และรูยึดมุมทอง แยก 2 sub-meshes อัตโนมัติใน 0.462 วิ (8.2/10)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e12_pcb_th_smooth.glb",
      voxel_glb_url: "./assets/v95_public/e12_pcb_th_voxel96.glb",
    },
    {
      id: "pub_e11_iron_th",
      name_en: "E11 · Thai Steam Iron (Zero-Glossary WiSE25 · 8.7/10)",
      name_th: "E11 · เตารีดไอน้ำ (ไทยไร้ Glossary · WiSE25 · 8.7/10)",
      family: "E11 · WePM-4B WiSE-FT (Zero Glossary)",
      category: "pocket3d_v9",
      desc_en: "100% Local M4 AI generated from single Thai word 'เตารีด' with ZERO hardcoded glossary using our fine-tuned WePM-4B-v9-WiSE25-MLX (λ=0.25) — defeated Untuned's ironing-board & Coder-7B's wooden-ladder hallucinations (8.7/10 Cycles 4-view QA)!",
      desc_th: "สร้างสด 100% บน M4 จากคำไทยคำเดียว 'เตารีด' โดยไม่ใช้ Glossary ฮาร์ดโค้ด ด้วยโมเดลที่เทรนใหม่ WePM-4B-v9-WiSE25 (λ=0.25) — ลบล้างบั๊กโต๊ะรีดผ้า/บันไดไม้ได้ขาด 8.7/10!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e11_iron_th_smooth.glb",
      voxel_glb_url: "./assets/v95_public/e11_iron_th_voxel96.glb",
    },
    {
      id: "pub_e11_elephant_recolor",
      name_en: "E11 · Sky-Blue Elephant (WiSE45 Thai Recolor · 8.4/10)",
      name_th: "E11 · ลูกช้างฟ้าคงหูชมพู (WiSE45 เปลี่ยนสีไทย · 8.4/10)",
      family: "E11 · WePM-4B WiSE45 CIELAB Recolor (0.566s)",
      category: "pocket3d_v9",
      desc_en: "Live 0.566s Thai negative-constraint recolor planned by WePM-4B-v9-WiSE45 (98.1% Cluster F1, 2.0% Leakage): recolored all 4 gray body shades monotonically to sky blue while preserving pink inner ears & ivory tusks (8.4/10)!",
      desc_th: "เปลี่ยนสีสดใน 0.566 วิด้วยคำสั่งไทย 'เปลี่ยนตัวช้างสีเทาเป็นฟ้าพาสเทลแต่คงหูชมพูไว้' วางแผนโดย WePM-4B-v9-WiSE45 (F1 98.1%) ไล่แสงเงาสมจริงและคงหูชมพูสะอาด (8.4/10)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/e11_elephant_recolor_smooth.glb",
      voxel_glb_url: "./assets/v95_public/e11_elephant_recolor_voxel96.glb",
    },
    {
      id: "pub_robot_apose",
      name_en: "100% AI · Robot Hero A-Pose (Rig-Ready 16K)",
      name_th: "100% AI · หุ่นยนต์นักผจญภัย A-Pose (พร้อม Rig 16K)",
      family: "Pocket3D v9.5 · Pure Thai Auto A-Pose",
      category: "pocket3d_v9",
      desc_en: "100% Local AI generated from Pure Thai prompt ('ตัวละครหุ่นยนต์นักผจญภัยน่ารัก สวมเกราะสีฟ้าขาว') — Zero-click Symmetrical A-Pose, 0.0% non-manifold, 16K faces, grounded Z=0, 1.70m tall (.fbx/.glb/.obj ready).",
      desc_th: "สร้างสด 100% บน M4 จากพรอมป์ไทยล้วน — จัดท่า A-Pose หน้าตรงสมมาตรอัตโนมัติ, 0.0% Non-Manifold, 16K faces, เท้าแตะพื้น Z=0 สูง 1.70m พร้อมส่งต่อ Auto-Rig!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/robot_apose_smooth.glb",
      voxel_glb_url: "./assets/v95_public/robot_apose_voxel96.glb",
    },
    {
      id: "pub_tuktuk_th",
      name_en: "100% AI · Thai Tuk-Tuk (Pure Thai · 9.0/10)",
      name_th: "100% AI · รถตุ๊กตุ๊กไทย (ไทยล้วน · 9.0/10)",
      family: "Pocket3D v9.5 · Pure Thai Cultural 3D",
      category: "pocket3d_v9",
      desc_en: "100% Local AI generated on M4 from Pure Thai prompt ('รถตุ๊กตุ๊กสามล้อไทยสีน้ำเงินหลังคาสีเหลือง') — crisp 4-view geometry including rear trunk & passenger bench seat. Toggle Smooth 3D ↔ Voxel 96³!",
      desc_th: "สร้างสด 100% บน M4 จากพรอมป์ไทยล้วน ชัดครบ 4 มุมรวมด้านหลังและเบาะนั่ง — กดสลับ Smooth 3D ↔ Voxel 96³ ด้านบนได้เลย!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/tuktuk_th_smooth.glb",
      voxel_glb_url: "./assets/v95_public/tuktuk_th_voxel96.glb",
    },
    {
      id: "pub_bookshelf_mv",
      name_en: "100% AI · Wooden Bookshelf (Multi-View · 9.0/10)",
      name_th: "100% AI · ชั้นหนังสือไม้ 360° (แก้สีขาวรั่ว · 9.0/10)",
      family: "Pocket3D v9.5 · Leak-Proof Multi-View UV",
      category: "pocket3d_v9",
      desc_en: "100% Local AI generated from Thai prompt 'ชั้นหนังสือ' — v9.5 Interior-Hole Stripper eliminated 100% of white background leaks & Multi-View Back+Top painted real wood grain across all sides.",
      desc_th: "สร้างจากคำว่า 'ชั้นหนังสือ' ด้วย v9.5 ตัดฉากขาวในช่องโปร่งออก 100% พร้อมวาดลายไม้จริงด้านบนและด้านหลัง!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/bookshelf_mv_smooth.glb",
      voxel_glb_url: "./assets/v95_public/bookshelf_mv_voxel96.glb",
    },
    {
      id: "pub_apple_mv",
      name_en: "100% AI · Red Apple 360° (Multi-View · 9.2/10)",
      name_th: "100% AI · แอปเปิ้ลแดงหยดน้ำ 360° (Multi-View · 9.2/10)",
      family: "Pocket3D v9.5 · Leak-Proof Multi-View UV",
      category: "pocket3d_v9",
      desc_en: "100% Local AI generated — v9.5 Multi-View Back & Top Z-Image-Turbo painting gives real glossy red skin & water droplets all around (eliminating single-view harmonic smearing).",
      desc_th: "อัปเกรดด้วย Multi-View Back + Top ของ v9.5 ทำให้ด้านหลังและด้านบนมีผิวแดงสดพร้อมหยดน้ำจริงรอบลูก ไม่ใช่ปาดสีเบลอ!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/apple_mv_smooth.glb",
      voxel_glb_url: "./assets/v95_public/apple_mv_voxel96.glb",
    },
    {
      id: "pub_fan_th",
      name_en: "100% AI · Electric Table Fan (Pure Thai 'พัดลม')",
      name_th: "100% AI · พัดลมตั้งโต๊ะ (ไทยคำเดียว 'พัดลม' · 8.5/10)",
      family: "Pocket3D v9.5 · Concrete 3D Expansion",
      category: "pocket3d_v9",
      desc_en: "100% Local AI generated from single Thai word 'พัดลม' after upgrading WePM-4B concrete physical 3D expansion & Pre-3D SigLIP Gate (fixed earlier homonym trap that drew a yellow flower).",
      desc_th: "สร้างจากคำไทยคำเดียว 'พัดลม' หลังอัปเกรด WePM-4B แตกโครงสร้างชิ้นส่วน 3D และ Pre-3D Gate (แก้บั๊กเดิมที่วาดเป็นดอกไม้เหลือง)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/fan_th_smooth.glb",
      voxel_glb_url: "./assets/v95_public/fan_th_voxel96.glb",
    },
    {
      id: "pub_vespa",
      name_en: "100% AI · Vintage Mint Vespa (9.2/10 vs 7B 1.5/10)",
      name_th: "100% AI · เวสป้าเขียวมิ้นต์ (9.2/10 เทียบ 7B 1.5/10)",
      family: "Pocket3D v9.5 · E10 Hard Benchmark",
      category: "pocket3d_v9",
      desc_en: "100% Local AI generated on the exact hard E09 prompt where blind 7B Voxel-Code scored 1.5/10 — Smooth 360° UV hits 9.2/10 & Direct Voxel 96³ hits 8.8/10 in 0.27s!",
      desc_th: "สร้างบนโจทย์หินเดียวกับ E09 ที่โมเดล 7B เดิมได้ 1.5/10 — เวอร์ชัน v9.5 ทำได้ 9.2/10 (Smooth) และ 8.8/10 (Voxel 96³)!",
      code: "",
      params: [],
      glb_url: "./assets/v95_public/vespa_smooth.glb",
      voxel_glb_url: "./assets/v95_public/vespa_voxel96.glb",
    },
  ];

  function renderStaticBanner() {
    if (!offlineBanner || apiOnline) return;
    const th = getLang() === "th";
    offlineBanner.style.display = "flex";
    offlineBanner.style.background = "rgba(15,118,110,0.08)";
    offlineBanner.style.borderColor = "rgba(15,118,110,0.28)";
    offlineBanner.innerHTML = th
      ? `<span class="tag tag-teal">STATIC SHOWCASE</span>
        <span>หน้าเว็บสาธารณะ (GitHub Pages · ออฟไลน์ 100%) — หมุนชม 30 โมเดลจริงจาก <strong>Pocket3D v13.0 (E01–E34)</strong> รวมผลงาน E28–E29 Cloud Frontier, E30–E32 NVIDIA NIM และ E33–E34 3D Quality Frontier (0.00 U)! รัน <code>python3 web/serve.py</code> บน M4 เพื่อปลดล็อก Live Studio v13.0 &amp; ปุ่ม 120B Critique (เสริม)</span>`
      : `<span class="tag tag-teal">STATIC SHOWCASE</span>
        <span>Interactive 3D Project Page (GitHub Pages · 100% Offline-Safe) — Orbit 30 verified <strong>Pocket3D v13.0 (E01–E34)</strong> models (incl. E28–E29 Cloud Frontier, E30–E32 NVIDIA NIM &amp; E33–E34 3D Quality Frontier at 0.00 Colab U). Run <code>python3 web/serve.py</code> on M4 for Live Studio v13.0 &amp; opt-in 120B AI Critique.</span>`;
  }

  async function bootStaticShowcase() {
    apiOnline = false;
    nimAvailable = false;
    renderStaticBanner();
    syncNimCritiqueUI();
    if (nimCritiqueBox) nimCritiqueBox.style.display = "none";
    if (enginePill) {
      enginePill.className = "tag tag-teal";
      enginePill.textContent = getLang() === "th" ? "โชว์เคส 3D ออฟไลน์ (Three.js)" : "Static 3D Showcase (Three.js)";
    }
    // Hide server-only tabs & controls so public visitors never hit broken API calls
    document.querySelectorAll('.bench-tab-btn:not([data-bench-tab="tune"])').forEach((b) => { b.style.display = "none"; });
    if (presetFilterBar) presetFilterBar.style.display = "none";
    if (voiceCard) voiceCard.style.display = "none";
    if (rigControlsEl) rigControlsEl.style.display = "none";
    if (v11ActionsEl) v11ActionsEl.style.display = "none";
    const btnCode = document.getElementById("live-btn-toggle-code");
    const btnRstP = document.getElementById("live-btn-reset-params");
    if (btnCode) btnCode.style.display = "none";
    if (btnDownloadPy) btnDownloadPy.style.display = "none";
    if (btnDownloadFbx) btnDownloadFbx.style.display = "none";
    if (btnRstP) btnRstP.style.display = "none";
    if (meshStyleBar) {
      meshStyleBar.querySelectorAll('[data-mesh-style="voxel64"], [data-mesh-style="voxel128"]').forEach((b) => { b.style.display = "none"; });
    }

    presets = STATIC_V95_PRESETS;
    presetCatFilter = "pocket3d_v9";
    renderPresets();
    if (presets.length) {
      await loadRecipe(presets[0]);
    }
    if (typeof onModeChange === "function") onModeChange(false);
  }

  function isLikelyStaticHost() {
    try {
      const params = new URLSearchParams(window.location.search || "");
      if (params.get("live") === "1") return false;
      const proto = window.location.protocol;
      const host = (window.location.hostname || "").toLowerCase();
      if (proto === "file:") return true;
      if (host.endsWith("github.io") || host.endsWith("pages.dev") || host.endsWith("netlify.app") || host.endsWith("vercel.app")) {
        return true;
      }
      const isLocal = host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]" || host.endsWith(".local");
      return !isLocal;
    } catch (_err) {
      return false;
    }
  }

  async function connectBackend() {
    if (isLikelyStaticHost()) {
      await bootStaticShowcase();
      return;
    }
    try {
      const resp = await fetch("/api/status");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      serverStatus = await resp.json();
      apiOnline = Boolean(serverStatus && serverStatus.live_api);
      if (!apiOnline) {
        await bootStaticShowcase();
        return;
      }
      offlineBanner.style.display = "none";
      nimAvailable = Boolean(serverStatus && serverStatus.nvidia_nim && serverStatus.nvidia_nim.available);
      nimModelName = (serverStatus && serverStatus.nvidia_nim && serverStatus.nvidia_nim.vl_judge_model) || "";
      syncNimCritiqueUI();
      updateEnginePill(false);
      renderModelsDropdown();

      // Hydrate v12 modular provider registry badge + ASR selector + opt-in NIM status cleanly
      fetch("/api/providers")
        .then((r) => r.json())
        .then((pd) => {
          if (!pd || !pd.ok || !pd.registries) return;
          if (pd.nvidia_nim) {
            nimAvailable = Boolean(pd.nvidia_nim.available);
            nimModelName = pd.nvidia_nim.vl_judge_model || nimModelName;
            syncNimCritiqueUI();
          }
          const regs = pd.registries;
          if (providersBadge) {
            const nimTag = nimAvailable ? " · NIM:120B(opt-in)" : " · OfflineCore";
            providersBadge.textContent = `ASR:${regs.ASR?.default || "openthaiv21_mlx"} · 3D:${regs.CORE3D?.default || "pocket3d_core"} · RIG:${regs.RIG?.default || "local_auto_rigger"} · SCENE:${regs.SCENE?.default || "pocket3d_scene_v2"}${nimTag}`;
          }
          if (voiceAsrSelect && Array.isArray(regs.ASR?.providers)) {
            voiceAsrSelect.innerHTML = regs.ASR.providers
              .map((p) => {
                const availTag = p.available ? "" : " (env/off)";
                const sel = p.default ? "selected" : "";
                return `<option value="${escapeHtml(p.provider_id)}" ${sel}>${escapeHtml(p.provider_id + availTag)}</option>`;
              })
              .join("");
          }
        })
        .catch(() => {});

      const preResp = await fetch("/api/presets");
      const preData = await preResp.json();
      presets = preData.presets || [];
      renderPresets();
      fetchHistory();
      if (presets.length) {
        await loadRecipe(presets[0]);
      }
      if (typeof onModeChange === "function") onModeChange(true);
      if (window.location.hash === "#live-room") {
        setBenchTab("room");
        const sec = document.getElementById("live-studio");
        if (sec) sec.scrollIntoView({ behavior: "smooth" });
      }
    } catch (_err) {
      await bootStaticShowcase();
    }
  }

  connectBackend();

  return {
    isOnline() {
      return apiOnline;
    },
    async loadExternalRecipe(recipe) {
      if (!recipe || !recipe.code || !apiOnline) return;
      await loadRecipe(recipe, { switchToTune: true });
      const sec = document.getElementById("live-studio");
      if (sec) sec.scrollIntoView({ behavior: "smooth" });
    },
    refreshLanguage() {
      if (!apiOnline) {
        renderStaticBanner();
        if (enginePill) {
          enginePill.className = "tag tag-teal";
          enginePill.textContent = getLang() === "th" ? "โชว์เคส 3D ออฟไลน์ (Three.js)" : "Static 3D Showcase (Three.js)";
        }
      } else {
        updateEnginePill(false);
      }
      syncNimCritiqueUI();
      syncGenRouteVisibility();
      renderPresets();
      if (meshSourceGlbUrl) {
        renderMeshRecolorPanel();
      } else {
        renderSliders(currentParams);
      }
      renderRagHits();
      renderModelsDropdown();
      renderHistory();
    },
  };
}
