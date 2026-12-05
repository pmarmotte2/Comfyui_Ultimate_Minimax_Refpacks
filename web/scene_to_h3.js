import { app } from "../../scripts/app.js";

const API = "/ultimate-minimax-refpacks";
const ROLE_OPTIONS = {
  image: ["subject", "character", "item", "outfit", "location", "reference", "style"],
  video: ["video", "motion"],
  audio: ["audio"],
  scene: ["reference"],
};
const LABELS = { image: "Image", video: "Video", audio: "Audio", scene: "Scene" };

const css = `
.ultimate-scene-picker{position:fixed;z-index:10000;width:min(760px,calc(100vw - 32px));max-height:min(720px,calc(100vh - 32px));overflow:hidden;background:#17191d;color:#eef1f4;border:1px solid #3b424d;border-radius:14px;box-shadow:0 24px 80px #000b;font:13px system-ui,sans-serif}
.ultimate-scene-picker header{display:flex;align-items:center;justify-content:space-between;padding:14px 16px;border-bottom:1px solid #303640;background:linear-gradient(135deg,#252b33,#17191d)}
.ultimate-scene-picker h2{margin:0;font:700 16px system-ui,sans-serif;letter-spacing:.02em}.ultimate-scene-picker button{color:#eef1f4;background:#2d343e;border:1px solid #4b5663;border-radius:7px;padding:7px 11px;cursor:pointer}.ultimate-scene-picker button:hover{background:#465260}
.ultimate-scene-picker .scene-picker-body{padding:12px 14px;overflow:auto;max-height:620px}.ultimate-scene-picker .scene-assets{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.ultimate-scene-picker .scene-asset{position:relative;min-height:145px;overflow:hidden;background:#22262c;border:1px solid #3a424c;border-radius:10px;cursor:pointer;transition:transform .16s,border-color .16s,box-shadow .16s}.ultimate-scene-picker .scene-asset:hover{transform:translateY(-2px);border-color:#d6a85b;box-shadow:0 8px 20px #0008}
.ultimate-scene-picker .scene-asset img{display:block;width:100%;height:105px;object-fit:cover;background:#101215}.ultimate-scene-picker .scene-asset .audio-tile{height:105px;display:grid;place-items:center;background:radial-gradient(circle at 50% 40%,#4a3c2b,#202329 62%);font-size:38px;color:#e0b56d}.ultimate-scene-picker .scene-asset .asset-name{display:block;padding:8px 9px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.ultimate-scene-picker .scene-role{display:flex;gap:8px;align-items:center;margin-bottom:12px;color:#aeb8c3}.ultimate-scene-picker select{color:#eef1f4;background:#252b33;border:1px solid #4b5663;border-radius:7px;padding:7px 9px}.ultimate-scene-picker .empty{padding:40px 10px;text-align:center;color:#8e99a5}
`;
if (!document.getElementById("ultimate-scene-style")) { const s = document.createElement("style"); s.id = "ultimate-scene-style"; s.textContent = css; document.head.appendChild(s); }

function manifestWidget(node) { return node.widgets?.find(w => w.name === "scene_manifest"); }
function syncManifest(node) { const value = JSON.stringify(node._sceneItems ?? []); const w = manifestWidget(node); if (w) { w.value = value; w.serialize = true; } node.properties ??= {}; node.properties.scene_manifest = value; node._sceneRender?.(); node.setDirtyCanvas(true, true); }
function promptWidget(node) { return node.widgets?.find(w => w.name === "prompt"); }
function insertTag(node, tag) {
  const w = promptWidget(node); if (!w || w.value == null) return;
  const text = String(w.value); w.value = text && !/\s$/.test(text) ? `${text} ${tag}` : `${text}${tag}`;
  node.setDirtyCanvas(true, true); app.graph?.setDirtyCanvas(true, true);
}
function sceneSemanticTag(items, index) {
  const item = items[index]; const subjectRoles = new Set(["subject", "character", "item"]);
  if (subjectRoles.has(item.role)) {
    const number = items.slice(0, index + 1).filter(entry => subjectRoles.has(entry.role)).length;
    return `<Subject ${number}>`;
  }
  if (["outfit", "location", "style", "motion", "video", "audio"].includes(item.role)) {
    const number = items.slice(0, index + 1).filter(entry => entry.role === item.role).length;
    return `<${item.role[0].toUpperCase()}${item.role.slice(1)} ${number}>`;
  }
  const number = items.slice(0, index + 1).filter(entry => entry.kind === item.kind).length;
  return `<${item.kind === "image" ? "Image" : LABELS[item.kind]} ${number}>`;
}
function openRoleMenu(node, index) {
  document.querySelector(".ultimate-role-menu")?.remove();
  const item = node._sceneItems[index]; const menu = document.createElement("div"); menu.className = "ultimate-role-menu";
  Object.assign(menu.style, { position: "fixed", zIndex: 10002, left: `${Math.max(16, innerWidth / 2 - 120)}px`, top: `${Math.max(16, innerHeight / 2 - 160)}px`, padding: "10px", background: "#17191d", border: "1px solid #4b5663", borderRadius: "10px", boxShadow: "0 18px 50px #000b", color: "#eef1f4", font: "12px system-ui" });
  menu.innerHTML = `<div style="font-weight:700;color:#d6a85b;margin-bottom:8px">${LABELS[item.kind] || "Scene"} role</div>`;
  for (const role of (ROLE_OPTIONS[item.kind] || ["reference"])) { const button = document.createElement("button"); button.textContent = role; Object.assign(button.style, { display: "block", width: "180px", margin: "3px 0", padding: "7px 9px", textAlign: "left", color: "#eef1f4", background: role === item.role ? "#465260" : "#2d343e", border: "1px solid #4b5663", borderRadius: "6px", cursor: "pointer" }); button.onclick = () => { item.role = role; syncManifest(node); menu.remove(); }; menu.appendChild(button); }
  const close = document.createElement("button"); close.textContent = "Cancel"; close.onclick = () => menu.remove(); Object.assign(close.style, { marginTop: "8px", color: "#aeb8c3", background: "transparent", border: "0", cursor: "pointer" }); menu.appendChild(close); document.body.appendChild(menu);
}
function previewUrl(file) { return `${API}/scene-preview?file=${encodeURIComponent(file)}`; }
function renderSceneDOM(node) {
  const root = node._sceneDOMRoot; if (!root) return; root.replaceChildren();
  const title = document.createElement("div"); title.className = "ultimate-scene-dom-title"; title.textContent = "SCENE"; root.appendChild(title);
  const grid = document.createElement("div"); grid.className = "ultimate-scene-dom-grid"; root.appendChild(grid);
  const items = node._sceneItems || [];
  items.forEach((item, index) => {
    const card = document.createElement("div"); card.className = "ultimate-scene-dom-card"; card.draggable = true;
    const role = document.createElement("button"); role.className = "role"; role.textContent = item.role || "reference"; role.title = "Change role"; role.onclick = event => { event.stopPropagation(); openRoleMenu(node, index); }; card.appendChild(role);
    const remove = document.createElement("button"); remove.className = "remove"; remove.textContent = "Ã—"; remove.title = "Remove"; remove.onclick = event => { event.stopPropagation(); node._sceneItems.splice(index, 1); syncManifest(node); }; card.appendChild(remove);
    if (item.preview && item.kind !== "audio") { const image = document.createElement("img"); image.src = previewUrl(item.preview); image.alt = item.name || item.kind; card.appendChild(image); } else { const icon = document.createElement("div"); icon.className = "audio-icon"; icon.textContent = item.kind === "audio" ? "â™«" : "â—Œ"; card.appendChild(icon); }
    const label = document.createElement("b"); label.textContent = `${LABELS[item.kind] || "Scene"} ${items.slice(0, index + 1).filter(v => v.kind === item.kind).length}`; card.appendChild(label);
    card.onclick = () => insertTag(node, sceneSemanticTag(items, index));
    card.ondragstart = event => { node._sceneDOMDrag = index; event.dataTransfer.effectAllowed = "move"; };
    card.ondragover = event => event.preventDefault();
    card.ondrop = event => { event.preventDefault(); const from = node._sceneDOMDrag; if (from == null || from === index) return; const moved = node._sceneItems.splice(from, 1)[0]; node._sceneItems.splice(from < index ? index - 1 : index, 0, moved); node._sceneDOMDrag = null; syncManifest(node); };
    if (item.kind === "audio" && item.preview) { const audio = new Audio(previewUrl(item.preview)); audio.preload = "metadata"; card.onmouseenter = () => audio.play().catch(() => {}); card.onmouseleave = () => { audio.pause(); audio.currentTime = 0; }; }
    grid.appendChild(card);
  });
}
function ensureSceneDOMStyle() { if (document.getElementById("ultimate-scene-dom-style")) return; const style = document.createElement("style"); style.id = "ultimate-scene-dom-style"; style.textContent = `.ultimate-scene-dom{height:250px;box-sizing:border-box;padding:10px;background:#171b20;border:1px solid #3d4650;border-radius:9px;overflow:auto}.ultimate-scene-dom-title{color:#d6a85b;font:700 11px system-ui;margin-bottom:8px}.ultimate-scene-dom-grid{display:flex;flex-wrap:wrap;gap:8px}.ultimate-scene-dom-card{position:relative;width:92px;height:145px;box-sizing:border-box;padding:20px 6px 6px;background:#283039;border-radius:7px;color:#eef1f4;font:11px system-ui;text-align:center;cursor:grab}.ultimate-scene-dom-card img{width:80px;height:90px;object-fit:contain;background:#101215;border-radius:4px}.ultimate-scene-dom-card .audio-icon{width:80px;height:90px;display:grid;place-items:center;font-size:30px;color:#d6a85b}.ultimate-scene-dom-card button{position:absolute;border:0;color:#171b20;cursor:pointer}.ultimate-scene-dom-card .role{top:3px;left:4px;border-radius:9px;padding:2px 5px;background:#d6a85b;font-size:9px}.ultimate-scene-dom-card .remove{top:1px;right:3px;background:transparent;color:#eef1f4;font-size:16px}.ultimate-scene-dom-card b{display:block;margin-top:5px}`; document.head.appendChild(style); }
function addPreview(card, asset) {
  if (asset.preview && asset.kind !== "audio") { const img = document.createElement("img"); img.src = previewUrl(asset.preview); img.alt = asset.name; card.appendChild(img); }
  if (!asset.preview || asset.kind === "audio") { const tile = document.createElement("div"); tile.className = "audio-tile"; tile.textContent = asset.kind === "audio" ? "â™«" : "â—Œ"; card.appendChild(tile); }
  if ((asset.kind === "audio" && asset.preview) || (asset.kind === "scene" && asset.audio_preview)) {
    const audio = document.createElement("audio"); audio.src = previewUrl(asset.kind === "scene" ? asset.audio_preview : asset.preview); audio.preload = "metadata"; audio.style.display = "none";
    card.addEventListener("mouseenter", () => audio.play().catch(() => {})); card.addEventListener("mouseleave", () => { audio.pause(); audio.currentTime = 0; }); card.appendChild(audio);
  }
}

async function openPicker(node, kind) {
  let assets = [];
  try { assets = (await (await fetch(`${API}/scene-assets`)).json()).filter(a => a.kind === kind); }
  catch { assets = []; }
  const overlay = document.createElement("div"); overlay.className = "ultimate-scene-picker";
  overlay.style.left = `${Math.max(16, (innerWidth - 760) / 2)}px`; overlay.style.top = `${Math.max(16, (innerHeight - 560) / 2)}px`;
  const roleOptions = ROLE_OPTIONS[kind];
  overlay.innerHTML = `<header><h2>Add ${LABELS[kind]} to Scene</h2><button class="close">Close</button></header><div class="scene-picker-body">${kind === "scene" ? "<div class=\"scene-role\">A saved scene will be expanded into image, video and audio references.</div>" : `<div class="scene-role"><span>Role</span><select>${roleOptions.map(r => `<option value="${r}">${r}</option>`).join("")}</select></div>`}<div class="scene-assets"></div></div>`;
  document.body.appendChild(overlay); overlay.querySelector(".close").onclick = () => overlay.remove();
  const grid = overlay.querySelector(".scene-assets");
  if (!assets.length) { grid.innerHTML = `<div class="empty">No ${kind} RefPack found in models/refpacks/${kind}.</div>`; return; }
  for (const asset of assets) {
    const card = document.createElement("div"); card.className = "scene-asset"; card.title = "Add to scene"; addPreview(card, asset);
    const name = document.createElement("span"); name.className = "asset-name"; name.textContent = asset.name; card.appendChild(name);
    card.onclick = () => { const role = overlay.querySelector("select")?.value || "reference"; node._sceneItems ??= []; node._sceneItems.push({ filename: asset.filename, preview: asset.preview, audio_preview: asset.audio_preview, kind, role }); syncManifest(node); overlay.remove(); node.computeSize(); };
    grid.appendChild(card);
  }
}

function drawScene(node, ctx) {
  const items = node._sceneItems ?? []; const x = 10, y = node._scenePanelY ?? 760, w = Math.max(300, node.size[0] - 20), h = Math.max(70, Math.min(250, 82 + Math.ceil(items.length / 4) * 72));
  ctx.save(); ctx.fillStyle = "#171b20"; ctx.strokeStyle = "#3d4650"; ctx.beginPath(); ctx.roundRect(x, y, w, h, 9); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#d6a85b"; ctx.font = "700 11px system-ui"; ctx.fillText("SCENE", x + 12, y + 18);
  if (!items.length) { ctx.fillStyle = "#8995a2"; ctx.font = "12px system-ui"; ctx.fillText("Add image, video or audio RefPacks", x + 12, y + 43); ctx.restore(); return; }
  node._sceneHitBoxes = []; const cols = 4, cellW = (w - 20) / cols, cellH = 72;
  items.forEach((item, i) => { const cx = x + 8 + (i % cols) * cellW, cy = y + 26 + Math.floor(i / cols) * cellH; const label = `${LABELS[item.kind] || "Scene"} ${items.slice(0, i + 1).filter(v => v.kind === item.kind).length}`; ctx.fillStyle = "#d6a85b"; ctx.font = "700 10px system-ui"; ctx.fillText(item.role.toUpperCase(), cx + 5, cy + 10); ctx.fillStyle = item.kind === "audio" ? "#4a3c2b" : "#283039"; ctx.beginPath(); ctx.roundRect(cx, cy + 14, cellW - 5, 48, 6); ctx.fill();
    ctx.fillStyle = "#d6a85b"; ctx.beginPath(); ctx.arc(cx + 13, cy + 27, 8, 0, Math.PI * 2); ctx.fill(); ctx.fillStyle = "#171b20"; ctx.font = "700 9px system-ui"; ctx.fillText("i", cx + 11.5, cy + 30.5);
    ctx.fillStyle = "#c2ccd5"; ctx.font = "700 13px system-ui"; ctx.fillText("Ã—", cx + cellW - 22, cy + 31);
    if (item.preview && item.kind !== "audio") { node._scenePreviewImages ??= {}; const src = previewUrl(item.preview); let image = node._scenePreviewImages[src]; if (!image) { image = new Image(); image.onload = () => node.setDirtyCanvas(true, true); image.src = src; node._scenePreviewImages[src] = image; } if (image.complete) { ctx.save(); ctx.beginPath(); ctx.roundRect(cx + 4, cy + 18, 38, 40, 4); ctx.clip(); ctx.drawImage(image, cx + 4, cy + 18, 38, 40); ctx.restore(); } }
    if (item.kind === "audio") { ctx.fillStyle = "#e0b56d"; ctx.font = "20px system-ui"; ctx.fillText("â™«", cx + 14, cy + 45); if (item.preview) { node._sceneAudio ??= {}; const src = previewUrl(item.preview); if (!node._sceneAudio[src]) { const audio = new Audio(src); audio.preload = "metadata"; node._sceneAudio[src] = audio; } } }
    ctx.fillStyle = "#f0f3f5"; ctx.font = "600 11px system-ui"; ctx.fillText(label, cx + 48, cy + 34); const audio = item.kind === "audio" && item.preview ? node._sceneAudio?.[previewUrl(item.preview)] : null; node._sceneHitBoxes.push({ index: i, x: cx, y: cy + 14, w: cellW - 5, h: 48, role: { x: cx, y: cy + 14, w: 26, h: 26 }, remove: { x: cx + cellW - 31, y: cy + 14, w: 26, h: 26 }, audio, tag: `<${item.kind === "image" ? "Image" : LABELS[item.kind]} ${items.slice(0, i + 1).filter(v => v.kind === item.kind).length}>` }); });
  ctx.restore();
}

app.registerExtension({
  name: "Ultimate.H3RefPacks.SceneToH3",
  async nodeCreated(node) {
    if (node.comfyClass !== "UltimateSceneToH3") return;
    node._sceneItems = []; node.properties ??= {};
    const manifest = manifestWidget(node); if (manifest) { manifest.hidden = true; manifest.serialize = true; manifest.computeSize = () => [0, -4]; try { node._sceneItems = JSON.parse(node.properties.scene_manifest || manifest.value || "[]"); } catch {} }
    for (const kind of ["image", "video", "audio", "scene"]) node.addWidget("button", `ï¼‹ ${kind.toUpperCase()}`, null, () => openPicker(node, kind));
    ensureSceneDOMStyle(); const sceneRoot = document.createElement("div"); sceneRoot.className = "ultimate-scene-dom"; node._sceneDOMRoot = sceneRoot; node._sceneRender = () => renderSceneDOM(node); const sceneWidget = node.addDOMWidget("scene_editor", "div", sceneRoot, { serialize: false, hideOnZoom: false }); sceneWidget.computeSize = () => [node.size[0], 250]; node._sceneRender();
    // The scene is rendered exclusively by the DOM widget below. Do not attach
    // the legacy canvas renderer, which would remain visible behind it.
    const oldDown = node.onMouseDown; node.onMouseDown = function(e, pos) { const hit = (this._sceneHitBoxes ?? []).find(b => pos[0] >= b.x && pos[0] <= b.x + b.w && pos[1] >= b.y && pos[1] <= b.y + b.h); if (hit) { if (hit.remove && pos[0] >= hit.remove.x && pos[0] <= hit.remove.x + hit.remove.w && pos[1] >= hit.remove.y && pos[1] <= hit.remove.y + hit.remove.h) { this._sceneItems.splice(hit.index, 1); syncManifest(this); return true; } if (hit.role && pos[0] >= hit.role.x && pos[0] <= hit.role.x + hit.role.w && pos[1] >= hit.role.y && pos[1] <= hit.role.y + hit.role.h) { openRoleMenu(this, hit.index); return true; } this._sceneDrag = hit.index; this._sceneDragMoved = false; return true; } return oldDown?.apply(this, arguments); };
    const oldMove = node.onMouseMove; node.onMouseMove = function(e, pos) { const hit = (this._sceneHitBoxes ?? []).find(b => pos[0] >= b.x && pos[0] <= b.x + b.w && pos[1] >= b.y && pos[1] <= b.y + b.h); const audioHit = hit?.audio; const current = this._sceneAudioPlaying; if (current && current !== audioHit) { current.pause(); current.currentTime = 0; this._sceneAudioPlaying = null; } if (audioHit && current !== audioHit) { this._sceneAudioPlaying = audioHit; audioHit.play().catch(() => {}); } if (this._sceneDrag != null && hit && hit.index !== this._sceneDrag) { const source = this._sceneDrag; const moved = this._sceneItems.splice(source, 1)[0]; let target = hit.index; if (source < target) target -= 1; this._sceneItems.splice(target, 0, moved); this._sceneDrag = target; this._sceneDragMoved = true; syncManifest(this); } return oldMove?.apply(this, arguments); };
    const oldUp = node.onMouseUp; node.onMouseUp = function() { if (this._sceneDrag != null && !this._sceneDragMoved) { const item = this._sceneItems[this._sceneDrag]; const number = this._sceneItems.slice(0, this._sceneDrag + 1).filter(v => v.kind === item.kind).length; insertTag(this, `<${item.kind === "image" ? "Image" : LABELS[item.kind]} ${number}>`); } this._sceneDrag = null; this._sceneDragMoved = false; return oldUp?.apply(this, arguments); };
    node._scenePanelY = 760; node.setSize([430, 1040]); node._sceneAnimationTimer = setInterval(() => { if (node.graph) node.setDirtyCanvas(true, false); }, 250); node.setDirtyCanvas(true, true);
  },
});

app.registerExtension({
  name: "Ultimate.H3RefPacks.RefreshLoadList",
  async nodeCreated(node) {
    if (node.comfyClass !== "UltimateLoadRefPack") return;
    const widget = node.widgets?.find(w => w.name === "filename");
    if (!widget) return;
    try {
      const assets = await (await fetch(`${API}/scene-assets`)).json();
      const values = assets.map(asset => asset.filename).sort();
      if (values.length) {
        widget.options ??= {};
        widget.options.values = values;
        if (!values.includes(widget.value)) widget.value = values[0];
        node.setDirtyCanvas(true, true);
      }
    } catch (error) {
      console.warn("Unable to refresh Ultimate RefPack files", error);
    }
  },
});
