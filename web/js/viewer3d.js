// Dual Synchronized Three.js Studio 3D Comparator (Offline Vendored ESM)
// Features: RoomEnvironment PBR, ACESFilmicToneMapping, Synced OrbitControls,
// Clay / PBR / Wireframe material modes, auto-normalization, and live telemetry.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import * as SkeletonUtils from "three/addons/utils/SkeletonUtils.js";

const loader = new GLTFLoader();
const glbCache = new Map();

export class StudioViewport {
  constructor(containerEl, statusEl) {
    this.container = containerEl;
    this.statusEl = statusEl;
    this.scene = new THREE.Scene();

    const w = Math.max(containerEl.clientWidth, 300);
    const h = Math.max(containerEl.clientHeight, 260);

    this.camera = new THREE.PerspectiveCamera(34, w / h, 0.05, 50);
    this.camera.position.set(2.35, 1.75, 2.55);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "default" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.90;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.container.appendChild(this.renderer.domElement);

    // Studio IBL via procedural RoomEnvironment (zero external HDRI needed)
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.65;
    pmrem.dispose();

    // Crisp 3-point drafting studio lighting with sculptural shadow contrast
    const hemi = new THREE.HemisphereLight(0xfefcf8, 0x9c9689, 0.58);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfffaf0, 1.05);
    key.position.set(4.5, 6.2, 3.8);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0xbfd8f5, 0.55);
    rim.position.set(-4.2, 2.8, -3.6);
    this.scene.add(rim);

    // Architectural drafting pedestal grid
    const grid = new THREE.GridHelper(3.4, 17, 0xb8b1a3, 0xd8d2c6);
    grid.position.y = -0.002;
    this.scene.add(grid);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.target.set(0, 0.48, 0);
    this.controls.minDistance = 0.9;
    this.controls.maxDistance = 8.0;
    this.controls.update();

    this.modelRoot = new THREE.Group();
    this.scene.add(this.modelRoot);

    this.clayMat = new THREE.MeshStandardMaterial({
      color: 0x949894,
      roughness: 0.58,
      metalness: 0.08,
      side: THREE.DoubleSide,
    });
    this.originalMats = new Map();
    this.mode = "pbr";
    this.autoSpin = true;
    this._loadSeq = 0;
    this.mixer = null;
    this.clips = [];
    this.activeAction = null;
    this.activeClipName = null;
    this.animPlaying = false;
    this.wireHiMat = new THREE.MeshBasicMaterial({
      color: 0x0f766e,
      wireframe: true,
      transparent: true,
      opacity: 0.15,
      depthWrite: false,
    });
    this.wireLoMat = new THREE.MeshBasicMaterial({
      color: 0x0f766e,
      wireframe: true,
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
    });

    // Smart WebGL Sleep & Render-on-Demand state (prevents idle GPU/CPU drain on fanless MacBook Air)
    this.isVisible = true;
    this._dirty = true;
    this._interacting = false;
    this._dampingFrames = 0;
    this._spinAccum = 0;

    this.controls.addEventListener("start", () => {
      this._interacting = true;
      this._dirty = true;
    });
    this.controls.addEventListener("end", () => {
      this._interacting = false;
      this._dampingFrames = 28;
      this._dirty = true;
    });
    this.controls.addEventListener("change", () => {
      this._dirty = true;
    });

    if (typeof IntersectionObserver !== "undefined") {
      this.io = new IntersectionObserver(
        (entries) => {
          const vis = entries.some((e) => e.isIntersecting);
          this.isVisible = vis;
          if (vis) this._dirty = true;
        },
        { threshold: 0.01 }
      );
      this.io.observe(this.container);
    }

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && this.isVisible) this._dirty = true;
    });

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(this.container);
  }

  markDirty() {
    this._dirty = true;
  }

  resize() {
    const w = Math.max(this.container.clientWidth, 100);
    const h = Math.max(this.container.clientHeight, 100);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this._dirty = true;
  }

  resetCamera() {
    this.camera.position.set(2.35, 1.75, 2.55);
    this.controls.target.set(0, 0.48, 0);
    this.controls.update();
    this._dirty = true;
  }

  setMode(mode) {
    this.mode = mode;
    this.modelRoot.traverse((obj) => {
      if (!obj.isMesh) return;
      if (mode === "clay") {
        obj.material = this.clayMat;
        obj.material.wireframe = false;
      } else if (mode === "wire") {
        const g = obj.geometry;
        const tris = g ? (g.index ? g.index.count / 3 : (g.attributes.position ? g.attributes.position.count / 3 : 0)) : 0;
        obj.material = tris > 12000 ? this.wireHiMat : this.wireLoMat;
      } else {
        const orig = this.originalMats.get(obj.uuid);
        if (orig) obj.material = orig;
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => { if (m) m.wireframe = false; });
      }
    });
    this._dirty = true;
  }

  getAnimations() {
    return (this.clips || []).map((c) => ({ name: c.name || "clip", duration: Number(c.duration || 0) }));
  }

  playAnimation(clipName = null) {
    if (!this.mixer || !this.clips.length) return false;
    const clip =
      (clipName ? this.clips.find((c) => c.name === clipName) : null) ||
      this.clips.find((c) => /walk|wave|articulate/i.test(c.name || "")) ||
      this.clips[0];
    if (!clip) return false;
    if (this.activeAction) {
      this.activeAction.stop();
    }
    this.activeAction = this.mixer.clipAction(clip);
    this.activeAction.reset().play();
    this.activeClipName = clip.name || "clip";
    this.animPlaying = true;
    this._dirty = true;
    return true;
  }

  toggleAnimation() {
    if (!this.mixer || !this.clips.length) return false;
    this.animPlaying = !this.animPlaying;
    if (this.animPlaying && !this.activeAction) {
      this.playAnimation(this.activeClipName);
    }
    this._dirty = true;
    return this.animPlaying;
  }

  async loadGLB(url, { preserveRotation = false } = {}) {
    const seq = ++this._loadSeq;
    const prevRotY = preserveRotation ? this.modelRoot.rotation.y : 0;
    // Clear previous model & animation mixer cleanly
    if (this.mixer) {
      this.mixer.stopAllAction();
      this.mixer = null;
    }
    this.clips = [];
    this.activeAction = null;
    this.activeClipName = null;
    this.animPlaying = false;
    while (this.modelRoot.children.length > 0) {
      this.modelRoot.remove(this.modelRoot.children[0]);
    }
    this.originalMats.clear();

    if (!url) {
      this.statusEl.textContent = "No .glb file for this variant";
      this.statusEl.style.display = "flex";
      return { meshes: 0, faces: 0, animations: [] };
    }

    if (!preserveRotation) {
      this.statusEl.textContent = "Loading 3D mesh...";
      this.statusEl.style.display = "flex";
    }

    try {
      let cached = glbCache.get(url);
      if (!cached) {
        cached = await new Promise((resolve, reject) => {
          loader.load(url, resolve, undefined, reject);
        });
        if (glbCache.size >= 32) {
          const oldest = glbCache.keys().next().value;
          glbCache.delete(oldest);
        }
        glbCache.set(url, cached);
      }
      if (seq !== this._loadSeq) return { meshes: 0, faces: 0, animations: [] };

      const hasAnims = Array.isArray(cached.animations) && cached.animations.length > 0;
      let hasSkinned = false;
      cached.scene.traverse((o) => { if (o.isSkinnedMesh) hasSkinned = true; });
      const clone = (hasAnims || hasSkinned) ? SkeletonUtils.clone(cached.scene) : cached.scene.clone(true);
      let meshCount = 0;
      let faceCount = 0;

      const normalizeMat = (m) => {
        const cm = m.clone();
        cm.side = THREE.DoubleSide;
        // Untextured pure-white sand3d default meshes wash out on light studio paper;
        // subtly tone bare white meshes to architectural ceramic grey so every contour reads cleanly.
        if (!cm.map && cm.color && cm.color.r > 0.88 && cm.color.g > 0.88 && cm.color.b > 0.88) {
          cm.color.setHex(0x9b9a94);
          if (typeof cm.roughness === "number") cm.roughness = Math.min(cm.roughness, 0.56);
          if (typeof cm.metalness === "number") cm.metalness = Math.max(cm.metalness, 0.08);
        }
        return cm;
      };

      // Clone materials per instance so PBR/Clay/Wireframe toggles never bleed between viewports
      clone.traverse((obj) => {
        if (!obj.isMesh) return;
        meshCount += 1;
        const geom = obj.geometry;
        if (geom) {
          if (geom.index) faceCount += Math.round(geom.index.count / 3);
          else if (geom.attributes.position) faceCount += Math.round(geom.attributes.position.count / 3);
        }
        if (Array.isArray(obj.material)) {
          obj.material = obj.material.map(normalizeMat);
        } else if (obj.material) {
          obj.material = normalizeMat(obj.material);
        }
        this.originalMats.set(obj.uuid, obj.material);
      });

      // Auto-normalize scale and sit cleanly on pedestal (y=0)
      const box = new THREE.Box3().setFromObject(clone);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      const maxDim = Math.max(size.x, size.y, size.z, 1e-4);
      const scale = 1.38 / maxDim;
      clone.scale.setScalar(scale);

      const boxScaled = new THREE.Box3().setFromObject(clone);
      const centerScaled = new THREE.Vector3();
      boxScaled.getCenter(centerScaled);
      clone.position.x -= centerScaled.x;
      clone.position.z -= centerScaled.z;
      clone.position.y -= boxScaled.min.y;

      this.modelRoot.rotation.set(0, prevRotY, 0);
      this.modelRoot.add(clone);
      if (hasAnims) {
        this.clips = cached.animations;
        this.mixer = new THREE.AnimationMixer(clone);
        this.playAnimation();
      }
      this.setMode(this.mode);
      this.statusEl.style.display = "none";
      this._dirty = true;
      return { meshes: meshCount, faces: faceCount, animations: this.getAnimations() };
    } catch (err) {
      console.error("GLB load failed:", url, err);
      this.statusEl.textContent = "Failed to load .glb mesh";
      this.statusEl.style.display = "flex";
      this._dirty = true;
      return { meshes: 0, faces: 0, animations: [] };
    }
  }

  tick(dt) {
    // Sleep completely when scrolled off-screen or tab is hidden (0% GPU!)
    if (!this.isVisible || document.hidden) return;

    const hasModel = this.modelRoot.children.length > 0;
    const isAnimActive = Boolean(this.mixer && this.animPlaying && hasModel);
    if (isAnimActive) {
      this.mixer.update(dt);
    }
    const isActiveMotion = this._interacting || this._dampingFrames > 0 || this._dirty || isAnimActive;

    if (!isActiveMotion) {
      if (!this.autoSpin || !hasModel) return;
      // Throttle passive auto-spin to ~30 FPS to keep GPU cool
      this._spinAccum += dt;
      if (this._spinAccum < 0.033) return;
      this.modelRoot.rotation.y += this._spinAccum * 0.35;
      this._spinAccum = 0;
    } else {
      if (this.autoSpin && hasModel && !this._interacting) {
        this.modelRoot.rotation.y += dt * 0.35;
      }
      if (this._dampingFrames > 0) this._dampingFrames -= 1;
      this._dirty = false;
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

export function initComparator3D(data, getLang, openLightbox, onSendToLiveStudio, isLiveOnline = () => true) {
  const allGallery = data.gallery || [];
  let activeCategory = "pocket3d_v95";
  let filteredGallery = [];
  let activeAssetIdx = 0;
  let leftVarIdx = 0;
  let rightVarIdx = 1;
  let syncCameras = true;
  let syncing = false;
  let materialMode = "pbr";
  let autoSpin = false;

  const CATEGORIES = [
    { key: "pocket3d_v95", en: "Pocket3D v9.5 (E10 · Smooth vs Voxel)", th: "Pocket3D v9.5 (E10 · Smooth เทียบ Voxel)" },
    { key: "track_a_v5", en: "Track A v5 (E07 · Multi-Part CAD)", th: "Track A v5 (E07 · CAD แยกชิ้นส่วน)" },
    { key: "phase7_hybrid", en: "Phase 7 · Hybrid (Code vs Mesh)", th: "Phase 7 · Hybrid (Code เทียบ Mesh)" },
    { key: "simready10", en: "SimReady-10 (Phases 1–6)", th: "SimReady-10 (ครบ Phase 1–6)" },
  ];

  function refreshFiltered(resetIdx = true) {
    filteredGallery = allGallery.filter((g) => (g.category || "simready10") === activeCategory);
    if (!filteredGallery.length) filteredGallery = allGallery;
    if (resetIdx) activeAssetIdx = 0;
  }
  refreshFiltered(true);

  const vpLeft = new StudioViewport(
    document.getElementById("stage-left"),
    document.getElementById("status-left")
  );
  const vpRight = new StudioViewport(
    document.getElementById("stage-right"),
    document.getElementById("status-right")
  );
  vpLeft.autoSpin = false;
  vpRight.autoSpin = false;

  // Bidirectional camera sync without recursion
  const mirrorCamera = (src, dst) => {
    if (!syncCameras || syncing) return;
    syncing = true;
    dst.camera.position.copy(src.camera.position);
    dst.controls.target.copy(src.controls.target);
    dst.controls.update();
    dst.markDirty();
    syncing = false;
  };
  vpLeft.controls.addEventListener("change", () => mirrorCamera(vpLeft, vpRight));
  vpRight.controls.addEventListener("change", () => mirrorCamera(vpRight, vpLeft));

  // Animation loop
  let prevTime = performance.now();
  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min((now - prevTime) / 1000, 0.05);
    prevTime = now;
    vpLeft.tick(dt);
    vpRight.tick(dt);
  }
  requestAnimationFrame(animate);

  const catBarEl = document.getElementById("studio-cat-bar");
  const stripEl = document.getElementById("asset-strip");
  const selLeft = document.getElementById("select-left");
  const selRight = document.getElementById("select-right");

  function pickDefaultPair(asset) {
    const keys = asset.variants.map((v) => v.key);
    if (Array.isArray(asset.default_pair) && asset.default_pair.length === 2) {
      const li = keys.indexOf(asset.default_pair[0]);
      const ri = keys.indexOf(asset.default_pair[1]);
      if (li !== -1 && ri !== -1) {
        leftVarIdx = li;
        rightVarIdx = ri;
        return;
      }
    }
    if (asset.id === "simready-kitchenware_spatula_h01") {
      leftVarIdx = Math.max(0, keys.indexOf("p4_try1"));
      rightVarIdx = Math.max(0, keys.indexOf("p6_4b_sft") !== -1 ? keys.indexOf("p6_4b_sft") : keys.indexOf("p4_try2"));
    } else if (asset.id === "simready-food_beverage_beerBottle_h01") {
      leftVarIdx = Math.max(0, keys.indexOf("p3_grpo"));
      rightVarIdx = Math.max(0, keys.indexOf("p6_4b_sft") !== -1 ? keys.indexOf("p6_4b_sft") : keys.indexOf("p3_sft"));
    } else {
      leftVarIdx = 0;
      rightVarIdx = Math.max(0, asset.variants.length - 1);
    }
  }

  function renderCategoryBar() {
    if (!catBarEl) return;
    const lang = getLang();
    catBarEl.innerHTML = CATEGORIES.map((c) => {
      const cnt = allGallery.filter((g) => (g.category || "simready10") === c.key).length;
      return `<button class="cat-pill ${c.key === activeCategory ? "active" : ""}" data-cat="${c.key}">
        <span>${lang === "th" ? c.th : c.en}</span>
        <span class="cat-count">(${cnt})</span>
      </button>`;
    }).join("");
    catBarEl.querySelectorAll(".cat-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeCategory = btn.getAttribute("data-cat");
        refreshFiltered(true);
        pickDefaultPair(filteredGallery[activeAssetIdx]);
        renderCategoryBar();
        renderStrip();
        renderDropdowns();
        loadBoth();
      });
    });
  }

  function renderStrip() {
    const lang = getLang();
    stripEl.innerHTML = filteredGallery
      .map((item, idx) => {
        const displayName = lang === "th" && item.name_th ? item.name_th : item.name;
        const sub = item.variants.length >= 2
          ? `${item.variants.length} ${lang === "th" ? "รุ่นเทียบ" : "variants"}`
          : (item.p4_summary?.best_ok ? `C=${Number(item.p4_summary.best_composite || 0).toFixed(2)}` : item.family);
        return `
        <button class="asset-chip ${idx === activeAssetIdx ? "active" : ""}" data-asset="${idx}">
          ${item.target_image ? `<img src="${item.target_image}" alt="${displayName}" loading="lazy"/>` : ""}
          <div>
            <div class="asset-chip-name">${displayName}</div>
            <div class="asset-chip-sub">${sub}</div>
          </div>
        </button>`;
      })
      .join("");
    stripEl.querySelectorAll(".asset-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeAssetIdx = Number(btn.getAttribute("data-asset"));
        pickDefaultPair(filteredGallery[activeAssetIdx]);
        renderStrip();
        renderDropdowns();
        loadBoth();
      });
    });
  }

  function renderDropdowns() {
    const asset = filteredGallery[activeAssetIdx];
    const lang = getLang();
    const optionsHtml = asset.variants
      .map((v, i) => `<option value="${i}">${lang === "th" ? v.label_th : v.label}</option>`)
      .join("");
    selLeft.innerHTML = optionsHtml;
    selRight.innerHTML = optionsHtml;
    selLeft.value = String(Math.min(leftVarIdx, asset.variants.length - 1));
    selRight.value = String(Math.min(rightVarIdx, asset.variants.length - 1));
  }

  async function renderPane(side, vp, variant) {
    const lang = getLang();
    const asset = filteredGallery[activeAssetIdx];
    const badgeEl = document.getElementById(`badge-${side}`);
    badgeEl.className = `tag tag-${variant.badge_tone || "neutral"}`;
    badgeEl.textContent = variant.badge || variant.phase;

    const loaded = await vp.loadGLB(variant.glb);
    const meshes = variant.meshes ?? loaded.meshes;
    const faces = variant.faces ?? loaded.faces;

    document.getElementById(`tel-${side}`).innerHTML = `
      <div class="t-item"><div class="t-k">Meshes</div><div class="t-v">${meshes || "—"}</div></div>
      <div class="t-item"><div class="t-k">Faces</div><div class="t-v">${faces ? faces.toLocaleString() : "—"}</div></div>
      <div class="t-item"><div class="t-k">Composite</div><div class="t-v">${variant.composite != null ? variant.composite.toFixed(2) : (variant.reward != null ? variant.reward.toFixed(2) : "—")}</div></div>
      <div class="t-item"><div class="t-k">Visual Sim</div><div class="t-v">${variant.vis_sim != null ? variant.vis_sim.toFixed(3) : "—"}</div></div>
    `;
    document.getElementById(`note-${side}`).textContent = lang === "th" ? variant.note_th : variant.note_en;
    document.getElementById(`code-${side}`).textContent = variant.code || "# Mesh generator / non-parametric output (no editable Python CAD code)";

    const sheetBtn = document.getElementById(`sheet-${side}`);
    if (variant.render_4view) {
      sheetBtn.disabled = false;
      sheetBtn.onclick = () => openLightbox(variant.render_4view, `${asset.name} — ${variant.label}`);
    } else {
      sheetBtn.disabled = true;
    }

    const liveBtn = document.getElementById(`live-load-${side}`);
    if (liveBtn) {
      const canEdit = Boolean(variant.editable && variant.code && onSendToLiveStudio && isLiveOnline());
      liveBtn.style.display = canEdit ? "inline-flex" : "none";
      liveBtn.onclick = () => {
        if (!canEdit) return;
        onSendToLiveStudio({
          id: `${asset.id}-${variant.key}`,
          name_en: `${asset.name} (${variant.phase})`,
          name_th: `${asset.name_th || asset.name} (${variant.phase})`,
          desc_en: variant.note_en,
          desc_th: variant.note_th,
          code: variant.code,
          params: null,
        });
      };
    }
  }

  async function loadBoth() {
    const asset = filteredGallery[activeAssetIdx];
    const vL = asset.variants[Math.min(leftVarIdx, asset.variants.length - 1)];
    const vR = asset.variants[Math.min(rightVarIdx, asset.variants.length - 1)];
    await Promise.all([renderPane("left", vpLeft, vL), renderPane("right", vpRight, vR)]);
  }

  selLeft.addEventListener("change", () => {
    leftVarIdx = Number(selLeft.value);
    renderPane("left", vpLeft, filteredGallery[activeAssetIdx].variants[leftVarIdx]);
  });
  selRight.addEventListener("change", () => {
    rightVarIdx = Number(selRight.value);
    renderPane("right", vpRight, filteredGallery[activeAssetIdx].variants[rightVarIdx]);
  });

  // Studio Toolbar wiring
  const btnSync = document.getElementById("btn-sync");
  const btnSpin = document.getElementById("btn-spin");
  const btnReset = document.getElementById("btn-reset-cam");
  const btnCode = document.getElementById("btn-toggle-code");
  const modeBtns = document.querySelectorAll("[data-mat-mode]");

  btnSync.addEventListener("click", () => {
    syncCameras = !syncCameras;
    btnSync.classList.toggle("active", syncCameras);
  });
  btnSpin.addEventListener("click", () => {
    autoSpin = !autoSpin;
    vpLeft.autoSpin = autoSpin;
    vpRight.autoSpin = autoSpin;
    if (autoSpin) {
      vpLeft.markDirty();
      vpRight.markDirty();
    }
    btnSpin.classList.toggle("active", autoSpin);
  });
  btnReset.addEventListener("click", () => {
    vpLeft.resetCamera();
    vpRight.resetCamera();
  });
  btnCode.addEventListener("click", () => {
    const drawer = document.getElementById("code-drawer");
    const open = drawer.classList.toggle("open");
    btnCode.classList.toggle("active", open);
  });
  modeBtns.forEach((b) => {
    b.addEventListener("click", () => {
      materialMode = b.getAttribute("data-mat-mode");
      modeBtns.forEach((x) => x.classList.toggle("active", x === b));
      vpLeft.setMode(materialMode);
      vpRight.setMode(materialMode);
    });
  });

  pickDefaultPair(filteredGallery[0]);
  renderCategoryBar();
  renderStrip();
  renderDropdowns();
  loadBoth();

  return {
    refreshLanguage() {
      renderCategoryBar();
      renderStrip();
      renderDropdowns();
      const asset = filteredGallery[activeAssetIdx];
      const lang = getLang();
      const vL = asset.variants[Math.min(leftVarIdx, asset.variants.length - 1)];
      const vR = asset.variants[Math.min(rightVarIdx, asset.variants.length - 1)];
      document.getElementById("note-left").textContent = lang === "th" ? vL.note_th : vL.note_en;
      document.getElementById("note-right").textContent = lang === "th" ? vR.note_th : vR.note_en;
      const bL = document.getElementById("live-load-left");
      const bR = document.getElementById("live-load-right");
      if (bL) bL.style.display = Boolean(vL.editable && vL.code && onSendToLiveStudio && isLiveOnline()) ? "inline-flex" : "none";
      if (bR) bR.style.display = Boolean(vR.editable && vR.code && onSendToLiveStudio && isLiveOnline()) ? "inline-flex" : "none";
    },
  };
}
