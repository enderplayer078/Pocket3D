// Executable Architectural Paper Statechart (Tinycharts / statechart-art inspired)
// Driven by REAL Phase 4 benchmark traces parsed from showcase_data.json.

const NODES = [
  { id: "input",    x: 24,  y: 34,  w: 152, h: 66, wash: "#f1eee7", stroke: "#57534e", tag: "INPUT",   title: "Target Prompt", sub: "2D Image / Text" },
  { id: "rag",      x: 224, y: 34,  w: 162, h: 66, wash: "#e0e7ff", stroke: "#4338ca", tag: "MODE E",  title: "3D Asset RAG", sub: "256-d MRL · 120 assets" },
  { id: "gen",      x: 434, y: 34,  w: 174, h: 66, wash: "#ccfbf1", stroke: "#0f766e", tag: "MODE G",  title: "WePM-GRPO MLX", sub: "4-bit · 2.80 GiB RAM" },
  { id: "verify",   x: 434, y: 156, w: 174, h: 72, wash: "#fef3c7", stroke: "#b45309", tag: "SANDBOX", title: "sand3d Verifier", sub: "AST + GLB + trimesh" },
  { id: "render",   x: 224, y: 156, w: 162, h: 72, wash: "#e0f2fe", stroke: "#0369a1", tag: "BPY 5.2", title: "Blender 4-View", sub: "0.6s Workbench sheet" },
  { id: "critic",   x: 24,  y: 156, w: 152, h: 72, wash: "#fce7f3", stroke: "#9d174d", tag: "MODE E+J",title: "Visual Critic", sub: "256-d Sim + JEV Head" },
  { id: "repair",   x: 224, y: 288, w: 186, h: 68, wash: "#fee2e2", stroke: "#b91c1c", tag: "LOOP k<=3",title: "Targeted Repair", sub: "Error Trace / Multi-Part" },
  { id: "done",     x: 446, y: 288, w: 162, h: 68, wash: "#dcfce7", stroke: "#15803d", tag: "OUTPUT",  title: "Verified .glb", sub: "Best-of-Loop Selected" },
];

const EDGES = [
  { id: "input->rag",     from: "input",  to: "rag",    d: "M 176 67 C 194 67, 206 67, 224 67" },
  { id: "rag->gen",       from: "rag",    to: "gen",    d: "M 386 67 C 404 67, 416 67, 434 67" },
  { id: "gen->verify",    from: "gen",    to: "verify", d: "M 521 100 C 521 122, 521 134, 521 156" },
  { id: "verify->render", from: "verify", to: "render", d: "M 434 192 C 414 192, 404 192, 386 192", label: "GLB OK", lx: 410, ly: 184 },
  { id: "verify->repair", from: "verify", to: "repair", d: "M 476 228 C 460 258, 422 276, 360 288", label: "FAIL", lx: 438, ly: 266, warn: true },
  { id: "render->critic", from: "render", to: "critic", d: "M 224 192 C 206 192, 194 192, 176 192" },
  { id: "critic->repair", from: "critic", to: "repair", d: "M 134 228 C 142 288, 174 316, 224 318", label: "PROXY / C<0.80", lx: 158, ly: 274, warn: true },
  { id: "repair->gen",    from: "repair", to: "gen",    d: "M 317 288 C 317 252, 622 252, 622 146 C 622 92, 622 67, 608 67", label: "Retry", lx: 626, ly: 175, warn: true },
  { id: "critic->done",   from: "critic", to: "done",   d: "M 74 228 L 74 374 C 74 388, 86 392, 108 392 L 510 392 C 522 392, 527 385, 527 356", label: "PASS / BEST", lx: 318, ly: 384 },
];

function buildScenarios(data) {
  const byId = Object.fromEntries(data.gallery.map((g) => [g.id, g]));

  const makeStepsForItem = (itemId, metaTitleEn, metaTitleTh) => {
    const g = byId[itemId];
    if (!g) return null;
    const p4 = g.p4_summary;
    const attempts = p4.attempts || [];
    const ragStr = (p4.rag_top3 || []).map((r) => `${r.id.replace("simready-", "")} (${r.similarity})`).join("\n");
    const steps = [];

    steps.push({
      node: "input",
      edge: null,
      badge: "Stage 0 · Input",
      badgeTone: "neutral",
      title_en: `Target Asset: ${g.name}`,
      title_th: `วัตถุเป้าหมาย: ${g.name}`,
      desc_en: `User supplies target 2D reference image (${g.family}). Pocket3D loads ONE single 4-bit MLX model (WePM-2B-MLX-Pocket3D-GRPO, 2.80 GiB Peak Metal RAM) for all 3 modes.`,
      desc_th: `รับภาพอ้างอิง 2D ของวัตถุ (${g.family}) โดยใช้โมเดล 4-bit MLX เพียงตัวเดียว (WePM-2B-MLX-Pocket3D-GRPO, Peak Metal RAM 2.80 GiB) ทำครบทั้ง 3 โหมดในเครื่อง`,
      stats: [
        { k: "Family", v: g.family },
        { k: "Runtime", v: "MacBook Air M4" },
        { k: "Peak Metal RAM", v: "2.80 GiB" },
        { k: "Max Iterations", v: "k <= 3" },
      ],
      previewImg: g.target_image,
      previewLabel: "Target 2D Reference",
      code: `# Input target: ${g.id}\n# Pipeline: Mode E (RAG) -> Mode G (GRPO) -> sand3d -> Blender -> Mode E+J (Critic)`,
    });

    steps.push({
      node: "rag",
      edge: "input->rag",
      badge: "Mode E · 256-d MRL",
      badgeTone: "indigo",
      title_en: "Local 3D Asset RAG Retrieval",
      title_th: "ค้นหาต้นแบบโค้ด 3D ด้วย Mode E (256-d MRL)",
      desc_en: "Encodes the target into a 256-d Matryoshka vector (8x smaller than 2048-d with identical recall) and queries 120 verified sand3d programs locally.",
      desc_th: "เข้ารหัสภาพเป็นเวกเตอร์ 256-d MRL (เล็กกว่า 2048-d ถึง 8 เท่าแต่ Recall เท่ากันเป๊ะ) เพื่อดึงตัวอย่างโปรแกรม sand3d ใกล้เคียงจากคลัง 120 ชิ้นในเครื่อง",
      stats: [
        { k: "Index Size", v: "120 assets" },
        { k: "Embed Dim", v: "256-d MRL" },
        { k: "Top-1 Sim", v: String(p4.rag_top3?.[0]?.similarity ?? "—") },
        { k: "Top-1 Family", v: p4.rag_top3?.[0]?.family ?? "—" },
      ],
      previewImg: g.target_image,
      previewLabel: "Embedded Query",
      code: `# Top-3 Retrieved Verified sand3d Neighbors (256-d cosine):\n${ragStr}`,
    });

    for (let i = 0; i < attempts.length; i++) {
      const att = attempts[i];
      const v = att.verify || {};
      const c = att.critic || null;
      const isRetry = i > 0;

      if (isRetry) {
        const prev = attempts[i - 1];
        const prevOk = prev.verify?.build_ok;
        steps.push({
          node: "repair",
          edge: prevOk ? "critic->repair" : "verify->repair",
          badge: `Loop Try #${att.attempt}`,
          badgeTone: "warn",
          title_en: prevOk ? "Visual-Critic Multi-Part Repair" : "Verifier Error-Guided RAG Repair",
          title_th: prevOk ? "Visual Critic สั่งปรับแยกชิ้นส่วน" : "ซ่อมโค้ดจาก Error Trace + ตัวอย่าง RAG",
          desc_en: prevOk
            ? `Try #${prev.attempt} built a valid mesh, but Visual Critic flagged proxy gaming or C<0.80. Injecting explicit multi-part assembly directive into Try #${att.attempt}.`
            : `Try #${prev.attempt} failed verifier (${(prev.verify?.error || "syntax error").slice(0, 72)}). Routing error trace + short RAG pattern into Try #${att.attempt}.`,
          desc_th: prevOk
            ? `รอบ #${prev.attempt} คอมไพล์ผ่านแต่ Visual Critic จับอาการ Proxy Gaming หรือคะแนนต่ำกว่า 0.80 จึงส่งคำแนะนำให้แยกชิ้นส่วนในรอบ #${att.attempt}`
            : `รอบ #${prev.attempt} ไม่ผ่านตัวตรวจ (${(prev.verify?.error || "syntax error").slice(0, 72)}) ส่งข้อความ Error + ตัวอย่าง RAG เข้าซ่อมในรอบ #${att.attempt}`,
          stats: [
            { k: "Strategy", v: att.strategy.replace(/_/g, " ") },
            { k: "Temp / Seed", v: `${att.temperature} / ${att.seed}` },
            { k: "Prev Status", v: prevOk ? "Proxy Flagged" : "Build Failed" },
            { k: "Monotonic Best", v: "Protected" },
          ],
          previewImg: prevOk ? (g.variants.find((x) => x.key === "p4_try1")?.render_4view || g.target_image) : g.target_image,
          previewLabel: prevOk ? `Try #${prev.attempt} Flagged Render` : "Target Reference",
          code: prevOk
            ? `# Visual Critic Advice:\n# ${prev.critic?.repair_advice || "Separate parts into s3d.assembly(...)"}`
            : `# Verifier Feedback:\n# ${prev.verify?.error || "SyntaxError"}`,
        });
      }

      steps.push({
        node: "gen",
        edge: isRetry ? "repair->gen" : "rag->gen",
        badge: `Mode G · Try #${att.attempt}`,
        badgeTone: "teal",
        title_en: `Generate sand3d Code (Try #${att.attempt})`,
        title_th: `สร้างโค้ด sand3d ด้วย Mode G (รอบ #${att.attempt})`,
        desc_en: `WePM-GRPO generates executable Python via GPU MLX top-64 shortlist sampling (temp=${att.temperature}) with automatic closing-fence early stop.`,
        desc_th: `WePM-GRPO เจนโค้ด Python บน Apple Silicon MLX (temp=${att.temperature}) ใช้ GPU argpartition เร็วขึ้น 3–4 เท่าและหยุดทันทีเมื่อปิดโค้ดบล็อก`,
        stats: [
          { k: "Gen Latency", v: `${att.gen_seconds}s` },
          { k: "Tokens", v: `${att.n_tokens} tok` },
          { k: "Finish", v: att.finish_reason },
          { k: "Temp", v: String(att.temperature) },
        ],
        previewImg: g.target_image,
        previewLabel: "Conditioned Image",
        code: att.code_preview || "# (truncated output)",
      });

      steps.push({
        node: "verify",
        edge: "gen->verify",
        badge: v.build_ok ? "Verifier PASS" : "Verifier FAIL",
        badgeTone: v.build_ok ? "emerald" : "danger",
        title_en: v.build_ok ? `Compiled Real .glb (R=${v.reward.toFixed(2)})` : `Build Failed (R=${v.reward.toFixed(2)})`,
        title_th: v.build_ok ? `คอมไพล์ไฟล์ .glb ผ่านจริง (R=${v.reward.toFixed(2)})` : `ไม่ผ่านตัวตรวจ sand3d (R=${v.reward.toFixed(2)})`,
        desc_en: v.build_ok
          ? `AST safety gate passed and sand3d 1.7.0 exported a verified .glb (${v.mesh_count} mesh(es), ${v.faces.toLocaleString()} faces) in ${v.elapsed_seconds}s.`
          : `Isolated subprocess rejected candidate: ${v.error || "SyntaxError / API mismatch"}.`,
        desc_th: v.build_ok
          ? `ผ่านด่าน AST Safety และ sand3d 1.7.0 สร้างไฟล์ .glb สำเร็จ (${v.mesh_count} เมช, ${v.faces.toLocaleString()} faces) ใน ${v.elapsed_seconds} วินาที`
          : `Sandbox ปฏิเสธโค้ด: ${v.error || "SyntaxError / เรียก API ผิด"}`,
        stats: [
          { k: "Geom Reward", v: v.reward.toFixed(3) },
          { k: "Meshes / Faces", v: `${v.mesh_count} / ${v.faces}` },
          { k: "Verify Time", v: `${v.elapsed_seconds}s` },
          { k: "s3d Ops", v: String(v.s3d_ops_count ?? 0) },
        ],
        previewImg: g.target_image,
        previewLabel: v.build_ok ? "GLB Validated" : "Failed Candidate",
        code: v.build_ok
          ? `// Verifier JSON\n{\n  "build_ok": true, "reward": ${v.reward},\n  "mesh_count": ${v.mesh_count}, "faces": ${v.faces},\n  "ops": ${JSON.stringify(v.s3d_unique_ops || [])}\n}`
          : `// Verifier Rejection\n{\n  "build_ok": false, "syntax_ok": ${v.syntax_ok},\n  "error": ${JSON.stringify(v.error || "SyntaxError")}\n}`,
      });

      if (v.build_ok && c) {
        const renderImg =
          g.variants.find((x) => x.key === `p4_try${att.attempt}`)?.render_4view ||
          g.variants.find((x) => x.key === "p4_best")?.render_4view ||
          g.target_image;

        steps.push({
          node: "render",
          edge: "verify->render",
          badge: "Blender bpy 5.2",
          badgeTone: "teal",
          title_en: `Headless 4-View Studio Render (${att.render_seconds}s)`,
          title_th: `เรนเดอร์ภาพ 4 มุมด้วย Headless Blender (${att.render_seconds} วิ)`,
          desc_en: "Renders Isometric, Front, Side, and Top orthographic views into a single studio contact sheet for visual critique.",
          desc_th: "เรนเดอร์มุม Isometric, Front, Side และ Top รวมเป็นแผ่น 4-View ภายในไม่ถึง 1 วินาทีเพื่อให้ Visual Critic ตรวจรูปทรง",
          stats: [
            { k: "Render Time", v: `${att.render_seconds}s` },
            { k: "Engine", v: "Workbench 4-View" },
            { k: "Meshes", v: String(v.mesh_count) },
            { k: "Faces", v: v.faces.toLocaleString() },
          ],
          previewImg: renderImg,
          previewLabel: "Click to zoom 4-View",
          code: `# Rendered 4-view sheet:\n# Views: ISOMETRIC | FRONT | SIDE | TOP\n# Ready for WePM Mode E (256-d) + Mode J (JEV) Visual Critic`,
        });

        steps.push({
          node: "critic",
          edge: "render->critic",
          badge: c.proxy_gaming_suspected ? "PROXY FLAGGED" : "CRITIC PASSED",
          badgeTone: c.proxy_gaming_suspected ? "warn" : "emerald",
          title_en: c.proxy_gaming_suspected
            ? `Visual Critic Caught Proxy (C=${c.composite_score.toFixed(2)})`
            : `Visual Critic Scored High Fidelity (C=${c.composite_score.toFixed(2)})`,
          title_th: c.proxy_gaming_suspected
            ? `Visual Critic จับ Proxy Gaming ได้! (C=${c.composite_score.toFixed(2)})`
            : `Visual Critic ยืนยันความคล้ายคลึงสูง (C=${c.composite_score.toFixed(2)})`,
          desc_en: c.repair_advice,
          desc_th: c.proxy_gaming_suspected
            ? `ตรวจพบเมชเดี่ยวแบบย่อส่วน (P(proxy)=${c.p_simplified_proxy.toFixed(2)}, vis_sim=${c.visual_sim_256d.toFixed(2)}) ระบบจึงสั่งวนลูปปรับแก้เพื่อแยกชิ้นส่วน`
            : `ผ่านเกณฑ์ทั้งความเหมือนภาพ 256-d (${c.visual_sim_256d.toFixed(2)}) และ JEV P(accurate)=${c.p_accurate_multipart.toFixed(2)}`,
          stats: [
            { k: "256-d Visual Sim", v: c.visual_sim_256d.toFixed(3) },
            { k: "JEV P(Accurate)", v: c.p_accurate_multipart.toFixed(3) },
            { k: "JEV P(Proxy)", v: c.p_simplified_proxy.toFixed(3) },
            { k: "Composite Score", v: c.composite_score.toFixed(3) },
          ],
          previewImg: renderImg,
          previewLabel: "Audited 4-View Sheet",
          code: `// WePM Mode E + Mode J Visual Critic\n{\n  "visual_sim_256d": ${c.visual_sim_256d},\n  "p_accurate_multipart": ${c.p_accurate_multipart},\n  "p_simplified_proxy": ${c.p_simplified_proxy},\n  "proxy_gaming_suspected": ${c.proxy_gaming_suspected},\n  "composite_score": ${c.composite_score}\n}`,
        });
      }
      // Keep trace punchy: stop showing dead try#3 if try#2 already won and try#3 failed
      if (att.attempt === p4.best_try && i + 1 < attempts.length && !attempts[i + 1].verify?.build_ok) {
        break;
      }
    }

    const bestImg =
      g.variants.find((x) => x.key === "p4_try2" || x.key === "p4_best")?.render_4view || g.target_image;
    steps.push({
      node: "done",
      edge: "critic->done",
      badge: p4.early_exited ? "Early Exit (k=1)" : `Best Try #${p4.best_try}`,
      badgeTone: "emerald",
      title_en: `Verified .glb Exported (C=${p4.best_composite.toFixed(2)})`,
      title_th: `ส่งออกไฟล์ .glb ที่ดีที่สุด (C=${p4.best_composite.toFixed(2)})`,
      desc_en: p4.early_exited
        ? `Early exit on Pass 1 with high visual-semantic fidelity (Composite=${p4.best_composite.toFixed(2)}) — zero wasted retry compute.`
        : `Monotonic best-of-loop selector preserved Try #${p4.best_try} (Composite ${p4.pass1_composite.toFixed(2)} -> ${p4.best_composite.toFixed(2)}).`,
      desc_th: p4.early_exited
        ? `จบงานตั้งแต่รอบแรก (Early Exit) ด้วยคะแนน Composite ${p4.best_composite.toFixed(2)} ไม่เสียเวลาวนลูปเกินจำเป็น`
        : `ตัวคัดเลือกแบบ Monotonic เก็บผลงานดีที่สุดจากรอบ #${p4.best_try} (Composite ${p4.pass1_composite.toFixed(2)} -> ${p4.best_composite.toFixed(2)})`,
      stats: [
        { k: "Pass-1 Comp.", v: p4.pass1_composite.toFixed(2) },
        { k: "Best Comp.", v: p4.best_composite.toFixed(2) },
        { k: "Winning Try", v: `#${p4.best_try}` },
        { k: "Loop Improved", v: p4.improved ? "YES" : "Early Exit" },
      ],
      previewImg: bestImg,
      previewLabel: "Final Verified 4-View",
      code: `# Closed-Loop Complete for ${g.id}\n# Status: PASS (.glb ready for Three.js WebGL & Blender)\n# Composite Visual-Semantic Score: ${p4.best_composite}`,
    });

    return {
      id: itemId,
      title_en: metaTitleEn,
      title_th: metaTitleTh,
      steps,
    };
  };

  return [
    makeStepsForItem("simready-kitchenware_spatula_h01", "Spatula H01 · Proxy Caught & Refined", "ตะหลิว H01 · จับ Proxy & แยก 2 ชิ้น"),
    makeStepsForItem("simready-testingTool_multimeter_c01", "Multimeter C01 · RAG Error Recovery", "มัลติมิเตอร์ C01 · กู้โค้ดพังด้วย RAG"),
    makeStepsForItem("simready-consumable_lubricant_grease_white_lithium_a01", "Grease Tube · Perfect Early Exit (C=1.00)", "หลอดจาระบี · ผ่านรอบแรกสมบูรณ์ C=1.00"),
  ].filter(Boolean);
}

export function initStatechart(data, getLang, openLightbox) {
  const scenarios = buildScenarios(data);
  let activeScenarioIdx = 0;
  let stepIdx = 0;
  let timer = null;

  const pillsEl = document.getElementById("sc-scenarios");
  const svgEl = document.getElementById("sc-svg");
  const counterEl = document.getElementById("sc-counter");
  const playBtn = document.getElementById("sc-play");
  const prevBtn = document.getElementById("sc-prev");
  const nextBtn = document.getElementById("sc-next");
  const resetBtn = document.getElementById("sc-reset");

  function stopAuto() {
    if (timer) {
      clearInterval(timer);
      timer = null;
      updatePlayLabel();
    }
  }

  function updatePlayLabel() {
    const lang = getLang();
    playBtn.textContent = timer
      ? (lang === "th" ? "หยุดชั่วคราว" : "Pause")
      : (lang === "th" ? "เล่นลำดับ" : "Play Trace");
  }

  function renderSvg() {
    const sc = scenarios[activeScenarioIdx];
    const current = sc.steps[stepIdx];
    const visitedNodes = new Set(sc.steps.slice(0, stepIdx + 1).map((s) => s.node));
    const visitedEdges = new Set(sc.steps.slice(0, stepIdx + 1).map((s) => s.edge).filter(Boolean));

    const defs = `
      <defs>
        <marker id="arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#78716c"/>
        </marker>
        <marker id="arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#18181b"/>
        </marker>
        <marker id="arrow-warn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#b45309"/>
        </marker>
        <filter id="paper-shadow" x="-6%" y="-6%" width="114%" height="118%">
          <feDropShadow dx="1.5" dy="2.5" stdDeviation="1.5" flood-color="#18181b" flood-opacity="0.07"/>
        </filter>
      </defs>`;

    const edgesHtml = EDGES.map((e) => {
      const isCurrent = current.edge === e.id;
      const isTraversed = visitedEdges.has(e.id);
      let cls = "sc-edge";
      let marker = "url(#arrow-ink)";
      if (isCurrent) {
        cls += e.warn ? " is-warn-edge" : " is-active-edge";
        marker = e.warn ? "url(#arrow-warn)" : "url(#arrow-active)";
      } else if (isTraversed) {
        cls += " is-traversed";
        marker = "url(#arrow-active)";
      }
      const lbl = e.label
        ? `<text x="${e.lx}" y="${e.ly}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="${e.warn ? "#b45309" : "#0f766e"}">${e.label}</text>`
        : "";
      return `<path class="${cls}" d="${e.d}" marker-end="${marker}"/>${lbl}`;
    }).join("");

    const nodesHtml = NODES.map((n) => {
      const isActive = current.node === n.id;
      const isVisited = visitedNodes.has(n.id);
      const cls = `sc-node ${isActive ? "is-active" : ""} ${!isVisited && stepIdx > 0 ? "is-dim" : ""}`;
      // Tactile double-inked architectural box + Copic marker highlight wash strip
      return `
        <g class="${cls}" data-node="${n.id}" transform="translate(${n.x}, ${n.y})">
          <rect x="2" y="2" width="${n.w}" height="${n.h}" rx="9" fill="#ffffff" filter="url(#paper-shadow)"/>
          <rect x="6" y="6" width="${n.w - 12}" height="20" rx="4" fill="${n.wash}"/>
          <rect class="sc-outline" x="1" y="1" width="${n.w}" height="${n.h}" rx="9" fill="none" stroke="${isActive ? "#18181b" : n.stroke}" stroke-width="${isActive ? 2.6 : 1.5}"/>
          <rect x="4" y="4" width="${n.w - 6}" height="${n.h - 6}" rx="7" fill="none" stroke="${n.stroke}" stroke-opacity="0.22" stroke-dasharray="3 2" stroke-width="0.9"/>
          <text x="12" y="19.5" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" letter-spacing="0.06em" fill="${n.stroke}">${n.tag}</text>
          <text x="12" y="41" font-family="IBM Plex Sans Thai, Inter, sans-serif" font-size="13.2" font-weight="700" fill="#18181b">${n.title}</text>
          <text x="12" y="56.5" font-family="JetBrains Mono, monospace" font-size="9.8" fill="#6e6c66">${n.sub}</text>
          ${isActive ? `<circle cx="${n.w - 13}" cy="15.5" r="4.2" fill="#0f766e"/>` : ""}
        </g>`;
    }).join("");

    const notes = `
      <text x="26" y="20" class="sc-hand-note">1 model (WePM-2B MLX 4-bit) powers all 3 modes offline</text>
      <text x="24" y="416" class="sc-hand-note">Monotonic selector: Closed-Loop never regresses below Pass 1</text>
    `;

    svgEl.innerHTML = defs + notes + edgesHtml + nodesHtml;
    svgEl.querySelectorAll(".sc-node").forEach((el) => {
      el.addEventListener("click", () => {
        stopAuto();
        const nodeId = el.getAttribute("data-node");
        // Jump to latest or first occurrence of this node in current scenario trace
        const matchIdx = sc.steps.findIndex((s, idx) => s.node === nodeId && idx >= stepIdx);
        const fallbackIdx = sc.steps.findIndex((s) => s.node === nodeId);
        if (matchIdx !== -1) stepIdx = matchIdx;
        else if (fallbackIdx !== -1) stepIdx = fallbackIdx;
        renderAll();
      });
    });
  }

  function renderInspector() {
    const lang = getLang();
    const sc = scenarios[activeScenarioIdx];
    const step = sc.steps[stepIdx];

    counterEl.textContent = `Step ${stepIdx + 1} / ${sc.steps.length}`;
    const badgeEl = document.getElementById("sc-badge");
    badgeEl.className = `tag tag-${step.badgeTone || "teal"}`;
    badgeEl.textContent = step.badge;

    document.getElementById("sc-step-title").textContent = lang === "th" ? step.title_th : step.title_en;
    document.getElementById("sc-step-desc").textContent = lang === "th" ? step.desc_th : step.desc_en;

    const statsEl = document.getElementById("sc-stats");
    statsEl.innerHTML = step.stats
      .map(
        (st) => `
      <div class="mini-stat">
        <div class="mini-stat-k">${st.k}</div>
        <div class="mini-stat-v tabular">${st.v}</div>
      </div>`
      )
      .join("");

    const thumb = document.getElementById("sc-thumb");
    thumb.src = step.previewImg || "";
    thumb.onclick = () => openLightbox(step.previewImg, `${step.badge} — ${step.previewLabel}`);
    document.getElementById("sc-thumb-label").textContent = step.previewLabel;
    document.getElementById("sc-code").textContent = step.code;
  }

  function renderPills() {
    const lang = getLang();
    pillsEl.innerHTML = scenarios
      .map(
        (sc, idx) => `
      <button class="scenario-btn ${idx === activeScenarioIdx ? "active" : ""}" data-sc="${idx}">
        ${lang === "th" ? sc.title_th : sc.title_en}
      </button>`
      )
      .join("");
    pillsEl.querySelectorAll(".scenario-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopAuto();
        activeScenarioIdx = Number(btn.getAttribute("data-sc"));
        stepIdx = 0;
        renderAll();
      });
    });
  }

  function renderAll() {
    renderPills();
    renderSvg();
    renderInspector();
    updatePlayLabel();
  }

  prevBtn.addEventListener("click", () => {
    stopAuto();
    stepIdx = Math.max(0, stepIdx - 1);
    renderAll();
  });

  nextBtn.addEventListener("click", () => {
    stopAuto();
    const max = scenarios[activeScenarioIdx].steps.length - 1;
    stepIdx = Math.min(max, stepIdx + 1);
    renderAll();
  });

  resetBtn.addEventListener("click", () => {
    stopAuto();
    stepIdx = 0;
    renderAll();
  });

  playBtn.addEventListener("click", () => {
    if (timer) {
      stopAuto();
      return;
    }
    const max = scenarios[activeScenarioIdx].steps.length - 1;
    if (stepIdx >= max) stepIdx = 0;
    timer = setInterval(() => {
      const limit = scenarios[activeScenarioIdx].steps.length - 1;
      if (stepIdx < limit) {
        stepIdx += 1;
        renderAll();
      } else {
        stopAuto();
      }
    }, 1700);
    renderAll();
  });

  renderAll();
  return { refreshLanguage: renderAll };
}
