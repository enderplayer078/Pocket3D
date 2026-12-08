// Dual Synchronized Three.js Studio 3D Comparator (Offline Vendored ESM)
// Features: RoomEnvironment PBR, ACESFilmicToneMapping, Synced OrbitControls,
// Clay / PBR / Wireframe material modes, auto-normalization, and live telemetry.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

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

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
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

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(this.container);
  }

  resize() {
    const w = Math.max(this.container.clientWidth, 100);
    const h = Math.max(this.container.clientHeight, 100);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  resetCamera() {
    this.camera.position.set(2.35, 1.75, 2.55);
    this.controls.target.set(0, 0.48, 0);
    this.controls.update();
  }

  setMode(mode) {
    this.mode = mode;
    this.modelRoot.traverse((obj) => {
      if (!obj.isMesh) return;
      if (mode === "clay") {
        obj.material = this.clayMat;
        obj.material.wireframe = false;
      } else if (mode === "wire") {
        const orig = this.originalMats.get(obj.uuid);
        if (orig) obj.material = orig;
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => { if (m) m.wireframe = true; });
      } else {
        const orig = this.originalMats.get(obj.uuid);
        if (orig) obj.material = orig;
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => { if (m) m.wireframe = false; });
      }
    });
  }

  async loadGLB(url, { preserveRotation = false } = {}) {
    const seq = ++this._loadSeq;
    const prevRotY = preserveRotation ? this.modelRoot.rotation.y : 0;
    // Clear previous model cleanly
    while (this.modelRoot.children.length > 0) {
      this.modelRoot.remove(this.modelRoot.children[0]);
    }
    this.originalMats.clear();

    if (!url) {
      this.statusEl.textContent = "No .glb file for this variant";
      this.statusEl.style.display = "flex";
      return { meshes: 0, faces: 0 };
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
      if (seq !== this._loadSeq) return { meshes: 0, faces: 0 };

      const clone = cached.scene.clone(true);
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
      this.setMode(this.mode);
      this.statusEl.style.display = "none";
      return { meshes: meshCount, faces: faceCount };
    } catch (err) {
      console.error("GLB load failed:", url, err);
      this.statusEl.textContent = "Failed to load .glb mesh";
      this.statusEl.style.display = "flex";
      return { meshes: 0, faces: 0 };
    }
  }

  tick(dt) {
    if (this.autoSpin && this.modelRoot.children.length > 0) {
      this.modelRoot.rotation.y += dt * 0.35;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

export function initComparator3D(data, getLang, openLightbox) {
  const gallery = data.gallery;
  let activeAssetIdx = 0;
  let leftVarIdx = 0;
  let rightVarIdx = 1;
  let syncCameras = true;
  let syncing = false;
  let materialMode = "pbr";
  let autoSpin = true;

  const vpLeft = new StudioViewport(
    document.getElementById("stage-left"),
    document.getElementById("status-left")
  );
  const vpRight = new StudioViewport(
    document.getElementById("stage-right"),
    document.getElementById("status-right")
  );

  // Bidirectional camera sync without recursion
  const mirrorCamera = (src, dst) => {
    if (!syncCameras || syncing) return;
    syncing = true;
    dst.camera.position.copy(src.camera.position);
    dst.controls.target.copy(src.controls.target);
    dst.controls.update();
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

  const stripEl = document.getElementById("asset-strip");
  const selLeft = document.getElementById("select-left");
  const selRight = document.getElementById("select-right");

  function pickDefaultPair(asset) {
    const keys = asset.variants.map((v) => v.key);
    // Highlight the richest scientific comparison automatically per asset
    if (asset.id === "simready-kitchenware_spatula_h01") {
      leftVarIdx = Math.max(0, keys.indexOf("p4_try1"));
      rightVarIdx = Math.max(0, keys.indexOf("p4_try2"));
    } else if (asset.id === "simready-food_beverage_beerBottle_h01") {
      leftVarIdx = Math.max(0, keys.indexOf("p3_sft"));
      rightVarIdx = Math.max(0, keys.indexOf("p3_grpo"));
    } else {
      leftVarIdx = 0; // Ground Truth
      rightVarIdx = Math.max(0, asset.variants.length - 1); // Best Phase 4 or latest phase
    }
  }

  function renderStrip() {
    stripEl.innerHTML = gallery
      .map((item, idx) => {
        const sub = item.variants.length >= 4
          ? `${item.variants.length} stages`
          : (item.p4_summary.best_ok ? `M4 C=${item.p4_summary.best_composite.toFixed(2)}` : `${item.variants.length} models`);
        return `
        <button class="asset-chip ${idx === activeAssetIdx ? "active" : ""}" data-asset="${idx}">
          <img src="${item.target_image}" alt="${item.name}" loading="lazy"/>
          <div>
            <div class="asset-chip-name">${item.name}</div>
            <div class="asset-chip-sub">${sub}</div>
          </div>
        </button>`;
      })
      .join("");
    stripEl.querySelectorAll(".asset-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeAssetIdx = Number(btn.getAttribute("data-asset"));
        pickDefaultPair(gallery[activeAssetIdx]);
        renderStrip();
        renderDropdowns();
        loadBoth();
      });
    });
  }

  function renderDropdowns() {
    const asset = gallery[activeAssetIdx];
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
    const badgeEl = document.getElementById(`badge-${side}`);
    badgeEl.className = `tag tag-${variant.badge_tone || "neutral"}`;
    badgeEl.textContent = variant.badge || variant.phase;

    const loaded = await vp.loadGLB(variant.glb);
    const meshes = variant.meshes ?? loaded.meshes;
    const faces = variant.faces ?? loaded.faces;

    document.getElementById(`tel-${side}`).innerHTML = `
      <div class="t-item"><div class="t-k">Meshes</div><div class="t-v">${meshes || "—"}</div></div>
      <div class="t-item"><div class="t-k">Faces</div><div class="t-v">${faces ? faces.toLocaleString() : "—"}</div></div>
      <div class="t-item"><div class="t-k">R_geom</div><div class="t-v">${variant.reward != null ? variant.reward.toFixed(3) : "—"}</div></div>
      <div class="t-item"><div class="t-k">Visual Sim</div><div class="t-v">${variant.vis_sim != null ? variant.vis_sim.toFixed(3) : "—"}</div></div>
    `;
    document.getElementById(`note-${side}`).textContent = lang === "th" ? variant.note_th : variant.note_en;
    document.getElementById(`code-${side}`).textContent = variant.code || "# No code preview";

    const sheetBtn = document.getElementById(`sheet-${side}`);
    if (variant.render_4view) {
      sheetBtn.disabled = false;
      sheetBtn.onclick = () => openLightbox(variant.render_4view, `${gallery[activeAssetIdx].name} — ${variant.label}`);
    } else {
      sheetBtn.disabled = true;
    }
  }

  async function loadBoth() {
    const asset = gallery[activeAssetIdx];
    const vL = asset.variants[Math.min(leftVarIdx, asset.variants.length - 1)];
    const vR = asset.variants[Math.min(rightVarIdx, asset.variants.length - 1)];
    await Promise.all([renderPane("left", vpLeft, vL), renderPane("right", vpRight, vR)]);
  }

  selLeft.addEventListener("change", () => {
    leftVarIdx = Number(selLeft.value);
    renderPane("left", vpLeft, gallery[activeAssetIdx].variants[leftVarIdx]);
  });
  selRight.addEventListener("change", () => {
    rightVarIdx = Number(selRight.value);
    renderPane("right", vpRight, gallery[activeAssetIdx].variants[rightVarIdx]);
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

  pickDefaultPair(gallery[0]);
  renderStrip();
  renderDropdowns();
  loadBoth();

  return {
    refreshLanguage() {
      renderDropdowns();
      const asset = gallery[activeAssetIdx];
      const lang = getLang();
      document.getElementById("note-left").textContent = lang === "th" ? asset.variants[leftVarIdx].note_th : asset.variants[leftVarIdx].note_en;
      document.getElementById("note-right").textContent = lang === "th" ? asset.variants[rightVarIdx].note_th : asset.variants[rightVarIdx].note_en;
    },
  };
}
