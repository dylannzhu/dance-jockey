// DanceTrack studio: a small multitrack editor. Runs as gr.HTML js_on_load, with `element`,
// `props`, `server` (studio_edit) and `watch` from Gradio. The session lives in Python; every
// edit goes to server.studio_edit(sid, op), which returns the new state with a fresh preview mix.

const S = {
  state: null, pps: 60, sel: new Set(), snap: "beat", busy: 0, queue: Promise.resolve(),
  drag: null, raf: 0, root: null, follow: true, lastPreview: "", fitted: false,
};
const COLORS = ["#F2557F", "#F0904A", "#5CC593", "#E6C85A", "#5AA6E0", "#C77DDB", "#4FD1C5", "#FF8A65"];
const LAYER_COLOR = { beats: "#A77BDB", fills: "#5AA6E0" };
const LANE_H = { sfx: 72, beats: 64, fills: 52 };
const ORIG_H = 52;
const SNAPS = [["off", "Snap: off"], ["hits", "Snap: dance hits"], ["beat", "Snap: beat"], ["half", "Snap: 1/2 beat"], ["quarter", "Snap: 1/4 beat"]];

const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (t) => { t = Math.max(0, t || 0); const m = Math.floor(t / 60); return m + ":" + (t - 60 * m).toFixed(2).padStart(5, "0"); };
const fmtShort = (t) => { const m = Math.floor(t / 60); const s = Math.round(t - 60 * m); return m + ":" + String(s).padStart(2, "0"); };
const db = (v) => (v <= -90 ? "off" : (v > 0 ? "+" : "") + Number(v).toFixed(1) + " dB");
const el = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const q = (sel, from) => (from || S.root).querySelector(sel);
const qa = (sel, from) => Array.from((from || S.root).querySelectorAll(sel));
const soundColor = (id) => { const i = (S.state.sounds || []).findIndex((s) => s.id === id); return COLORS[(i < 0 ? 0 : i) % COLORS.length]; };
const clipById = (id) => S.state.clips.find((c) => c.id === id);
const isOrig = (t) => t.startsWith("orig:");
const laneH = (t) => (isOrig(t) ? ORIG_H : LANE_H[t] || 56);

function wavePath(peaks, h) {
  // A mirrored waveform in a 0..n x 0..h box (drawn with preserveAspectRatio="none").
  if (!peaks || !peaks.length) return "";
  const mid = h / 2, top = [], bot = [];
  peaks.forEach((p, i) => { const y = Math.max(0.6, p * mid * 0.92); top.push(i + "," + (mid - y).toFixed(1)); bot.push(i + "," + (mid + y).toFixed(1)); });
  return "M" + top.join(" L") + " L" + bot.reverse().join(" L") + " Z";
}

function waveSvg(peaks, color, opacity) {
  const n = Math.max(1, (peaks || []).length - 1);
  return '<svg class="st-wave" viewBox="0 0 ' + n + ' 100" preserveAspectRatio="none"><path d="' + wavePath(peaks, 100) +
    '" fill="' + color + '" fill-opacity="' + (opacity ?? 0.85) + '"/></svg>';
}

// ------------------------------------------------------------------------------------ snapping

function snapPoints() {
  const st = S.state;
  if (S.snap === "hits") return st.hits.map((h) => h[0]);
  if (S.snap === "off") return [];
  const div = { beat: 1, half: 2, quarter: 4 }[S.snap] || 1;
  const b = st.beats, pts = [];
  for (let i = 0; i < b.length; i++) {
    pts.push(b[i]);
    if (div > 1 && i + 1 < b.length) for (let k = 1; k < div; k++) pts.push(b[i] + ((b[i + 1] - b[i]) * k) / div);
  }
  return pts;
}

function snapTime(t, bypass) {
  if (bypass || S.snap === "off") return t;
  const pts = snapPoints();
  if (!pts.length) return t;
  let best = pts[0];
  for (const p of pts) if (Math.abs(p - t) < Math.abs(best - t)) best = p;
  return Math.abs(best - t) * S.pps < 14 ? best : t; // only pull when close on screen
}

// ------------------------------------------------------------------------------------ server

function send(op, label) {
  if (!S.state) return Promise.resolve();
  const sid = S.state.sid;
  S.busy++;
  setStatus(label || "Updating mix…", "busy");
  S.queue = S.queue.then(async () => {
    try {
      // Gradio passes a server function's arguments as one value, so send one object.
      const out = await server.studio_edit({ sid, op });
      if (out && out.sid === sid) {
        applyState(out);
        if (out.error) setStatus(out.error, "error");
        else setStatus(out.message || "Mix updated", "ok");
      } else {
        setStatus((out && out.error) || "The edit didn't reach the server. Check the terminal for errors.", "error");
        if (S.state && S.state.sid === sid) renderAll(); // put dragged clips back where the server has them
      }
    } catch (e) {
      setStatus("Edit failed: " + (e && e.message ? e.message : e), "error");
    } finally {
      S.busy--;
      updateBusy();
    }
  });
  updateBusy();
  return S.queue;
}

function setStatus(text, kind) {
  const s = q(".st-status");
  if (!s) return;
  s.textContent = text || "";
  s.dataset.kind = kind || "";
}

function updateBusy() {
  if (!S.root) return;
  S.root.classList.toggle("st-busy", S.busy > 0);
  qa(".st-needs-idle").forEach((b) => (b.disabled = S.busy > 0));
}

// ------------------------------------------------------------------------------------ layout

function mount(state) {
  S.root = element.querySelector(".st-root");
  if (!S.root) return;
  cancelAnimationFrame(S.raf);
  if (!state || !state.sid) {
    S.state = null;
    S.root.innerHTML = '<div class="st-empty"><div class="st-empty-title">The studio opens after you generate a soundtrack.</div>' +
      "<div>Go to the <b>Edit</b> tab, analyse a video and press <b>Generate soundtrack</b>. Every sound, beat and fill then shows up here " +
      "as a clip you can move, re-level, mute, swap or regenerate.</div></div>";
    return;
  }
  const fresh = !S.state || S.state.sid !== state.sid;
  S.state = state;
  if (fresh) { S.sel.clear(); S.fitted = false; }
  S.root.innerHTML =
    '<div class="st-bar">' +
    '<button class="st-btn st-play" title="Play / pause (Space)">▶</button>' +
    '<button class="st-btn st-stop" title="Back to start">⏮</button>' +
    '<span class="st-time">0:00.00</span><span class="st-dur"> / ' + fmt(state.duration) + "</span>" +
    '<span class="st-sep"></span>' +
    '<span class="st-tempo">' + Math.round(state.tempo) + " BPM</span>" +
    '<select class="st-snap">' + SNAPS.map(([v, l]) => '<option value="' + v + '">' + l + "</option>").join("") + "</select>" +
    '<button class="st-btn st-zoom-out" title="Zoom out">−</button><button class="st-btn st-zoom-in" title="Zoom in">+</button>' +
    '<button class="st-btn st-fit" title="Fit to width">Fit</button>' +
    '<label class="st-follow"><input type="checkbox" checked> Follow</label>' +
    '<span class="st-sep"></span>' +
    '<button class="st-btn st-undo st-needs-idle" title="Undo (Ctrl+Z)">↶ Undo</button>' +
    '<button class="st-btn st-redo st-needs-idle" title="Redo (Ctrl+Shift+Z)">↷ Redo</button>' +
    '<span class="st-status"></span>' +
    "</div>" +
    '<div class="st-arr">' +
    '<div class="st-heads"><div class="st-ruler-head">Tracks</div></div>' +
    '<div class="st-scroll"><div class="st-canvas">' +
    '<div class="st-ruler"></div><div class="st-lanes"></div><div class="st-playhead"></div>' +
    "</div></div></div>" +
    '<div class="st-panels">' +
    '<div class="st-panel st-video-panel"><div class="st-panel-title">Picture</div><video class="st-video" muted playsinline preload="auto"></video></div>' +
    '<div class="st-panel st-inspector"></div>' +
    '<div class="st-panel st-sounds"></div>' +
    "</div>" +
    '<audio class="st-audio" preload="auto"></audio><audio class="st-audition" preload="auto"></audio>' +
    '<div class="st-help">Drag clips to move them (hold <b>Alt</b> to skip snapping) · Shift-click to select several · ' +
    "Double-click the sound-effects lane to add the selected sound there · <b>Del</b> deletes · <b>Ctrl+D</b> duplicates at the playhead · " +
    "<b>Space</b> plays. Greyed-out parts are outside the parts you chose to edit and stay untouched.</div>";

  q(".st-snap").value = S.snap;
  q(".st-video").src = state.video_url;
  const audio = q(".st-audio");
  audio.src = state.preview_url;
  S.lastPreview = state.preview_url;
  if (fresh) fitZoom();
  bindBar();
  renderAll();
  loop();
}

function fitZoom() {
  const scroll = q(".st-scroll");
  const w = (scroll && scroll.clientWidth) || 900;
  S.fitted = !!(scroll && scroll.clientWidth);
  S.pps = Math.max(8, Math.min(400, (w - 24) / Math.max(1, S.state.duration)));
}

function renderAll() {
  renderHeads();
  renderLanes();
  renderInspector();
  renderSounds();
  updateBusy();
  q(".st-undo").disabled = !S.state.can_undo || S.busy > 0;
  q(".st-redo").disabled = !S.state.can_redo || S.busy > 0;
}

function trackOrder() {
  return S.state.tracks.filter((t) => isOrig(t.id) || S.state.clips.some((c) => c.track === t.id) || t.id === "sfx");
}

function renderHeads() {
  const heads = q(".st-heads");
  qa(".st-head", heads).forEach((n) => n.remove());
  for (const t of trackOrder()) {
    const h = el(
      '<div class="st-head" data-track="' + t.id + '" style="height:' + laneH(t.id) + 'px">' +
      '<div class="st-head-name" title="' + esc(t.name) + '">' + esc(t.name) + "</div>" +
      '<div class="st-head-ctl">' +
      '<button class="st-ms st-m' + (t.mute ? " on" : "") + '" title="Mute">M</button>' +
      '<button class="st-ms st-s' + (t.solo ? " on" : "") + '" title="Solo">S</button>' +
      '<input class="st-fader" type="range" min="-40" max="12" step="0.5" value="' + t.gain_db + '" title="Track level">' +
      '<span class="st-fader-val">' + db(t.gain_db) + "</span></div></div>"
    );
    q(".st-m", h).onclick = () => send({ op: "track", track: t.id, mute: !t.mute });
    q(".st-s", h).onclick = () => send({ op: "track", track: t.id, solo: !t.solo });
    const fader = q(".st-fader", h);
    fader.oninput = () => (q(".st-fader-val", h).textContent = db(+fader.value));
    fader.onchange = () => send({ op: "track", track: t.id, gain_db: +fader.value });
    fader.ondblclick = () => { fader.value = 0; send({ op: "track", track: t.id, gain_db: 0 }); };
    heads.appendChild(h);
  }
}

function renderLanes() {
  const st = S.state, pps = S.pps;
  const width = Math.ceil(st.duration * pps) + 40;
  q(".st-canvas").style.width = width + "px";
  renderRuler(width);
  const lanes = q(".st-lanes");
  lanes.innerHTML = "";
  const grid = gridHtml();
  const locked = st.locked.map(([a, b]) => '<div class="st-locked" style="left:' + a * pps + "px;width:" + (b - a) * pps + 'px"></div>').join("");
  for (const t of trackOrder()) {
    const lane = el('<div class="st-lane" data-track="' + t.id + '" style="height:' + laneH(t.id) + 'px"></div>');
    lane.innerHTML = grid;
    if (isOrig(t.id)) {
      const peaks = st.orig_peaks[t.id] || [];
      const w = el('<div class="st-orig" style="width:' + st.duration * pps + 'px">' + waveSvg(peaks, "#948979", t.mute ? 0.25 : 0.7) + "</div>");
      lane.appendChild(w);
    }
    lane.insertAdjacentHTML("beforeend", locked);
    if (t.id === "sfx") lane.ondblclick = (e) => addSoundAt(e, lane);
    lane.onmousedown = (e) => { if (e.target === lane || e.target.classList.contains("st-gridline")) { if (!e.shiftKey) { S.sel.clear(); renderSelection(); } } };
    lanes.appendChild(lane);
  }
  for (const c of st.clips) placeClip(c);
  renderSelection();
}

function gridHtml() {
  const st = S.state, pps = S.pps, out = [];
  const beatPx = st.beats.length > 1 ? (st.beats[1] - st.beats[0]) * pps : 99;
  const every = beatPx < 5 ? 4 : 1;
  st.beats.forEach((b, i) => {
    if (i % every) return;
    out.push('<div class="st-gridline' + (i % 4 === 0 ? " bar" : "") + '" style="left:' + (b * pps).toFixed(1) + 'px"></div>');
  });
  return out.join("");
}

function renderRuler(width) {
  const st = S.state, pps = S.pps;
  const ruler = q(".st-ruler");
  const step = [0.5, 1, 2, 5, 10, 15, 30, 60].find((s) => s * pps >= 70) || 120;
  let html = "";
  for (let t = 0; t <= st.duration + 0.001; t += step) html += '<div class="st-tick" style="left:' + t * pps + 'px"><span>' + fmtShort(t) + "</span></div>";
  for (const [t, strength] of st.hits) html += '<div class="st-hit" title="Dance hit ' + fmt(t) + '" style="left:' + t * pps + "px;height:" + (4 + 9 * strength) + 'px"></div>';
  for (const [a, b] of st.locked) html += '<div class="st-locked" style="left:' + a * pps + "px;width:" + (b - a) * pps + 'px"></div>';
  ruler.innerHTML = html;
  ruler.style.width = width + "px";
  ruler.onmousedown = (e) => {
    const seek = (ev) => { const r = ruler.getBoundingClientRect(); setTime((ev.clientX - r.left) / S.pps); };
    seek(e);
    const move = (ev) => seek(ev);
    const up = () => { window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };
}

function placeClip(c) {
  const lane = q('.st-lane[data-track="' + c.track + '"]');
  if (!lane) return;
  const pps = S.pps;
  const color = c.track === "sfx" ? soundColor(c.sound) : LAYER_COLOR[c.track] || "#A77BDB";
  const w = Math.max(6, c.length * pps);
  const node = el(
    '<div class="st-clip' + (c.mute ? " muted" : "") + '" data-id="' + c.id + '" style="left:' + c.start * pps + "px;width:" + w +
    "px;--clip:" + color + '">' +
    '<div class="st-clip-label">' + esc(c.label) + (c.gain_db ? ' <span class="st-clip-db">' + db(c.gain_db) + "</span>" : "") + "</div>" +
    waveSvg(c.peaks, color, 0.9) +
    (c.track === "sfx" ? '<div class="st-clip-hit" style="left:' + c.lead * pps + 'px"></div>' : "") +
    (c.fade_in ? '<div class="st-fade-in" style="width:' + Math.min(w / 2, c.fade_in * pps) + 'px"></div>' : "") +
    (c.fade_out ? '<div class="st-fade-out" style="width:' + Math.min(w / 2, c.fade_out * pps) + 'px"></div>' : "") +
    "</div>"
  );
  node.title = (c.track === "sfx" ? "Hits at " + fmt(c.start + c.lead) : fmt(c.start) + " – " + fmt(c.start + c.length)) + " · drag to move";
  node.onmousedown = (e) => startDrag(e, c);
  node.ondblclick = (e) => { e.stopPropagation(); auditionClip(c); };
  lane.appendChild(node);
}

function renderSelection() {
  qa(".st-clip").forEach((n) => n.classList.toggle("sel", S.sel.has(n.dataset.id)));
  renderInspector();
}

// ------------------------------------------------------------------------------------ dragging

function startDrag(e, c) {
  if (e.button !== 0) return;
  e.preventDefault();
  e.stopPropagation();
  if (e.shiftKey) { S.sel.has(c.id) ? S.sel.delete(c.id) : S.sel.add(c.id); renderSelection(); return; }
  if (!S.sel.has(c.id)) { S.sel.clear(); S.sel.add(c.id); renderSelection(); }
  const ids = Array.from(S.sel).filter((id) => clipById(id));
  const origin = Object.fromEntries(ids.map((id) => [id, clipById(id).start]));
  const x0 = e.clientX;
  let moved = false, delta = 0;
  const move = (ev) => {
    const dx = ev.clientX - x0;
    if (!moved && Math.abs(dx) < 3) return;
    moved = true;
    // Snap the grabbed clip's hit point (sound effects) or start (beats); the rest follow.
    const anchor = origin[c.id] + dx / S.pps + c.lead;
    delta = snapTime(anchor, ev.altKey) - c.lead - origin[c.id];
    for (const id of ids) {
      const n = q('.st-clip[data-id="' + id + '"]');
      if (n) n.style.left = (origin[id] + delta) * S.pps + "px";
    }
    setStatus((c.track === "sfx" ? "Hit at " : "Starts at ") + fmt(origin[c.id] + delta + c.lead), "");
  };
  const up = () => {
    window.removeEventListener("mousemove", move);
    window.removeEventListener("mouseup", up);
    if (moved && Math.abs(delta) > 1e-4) {
      send({ op: "move", clips: ids.map((id) => ({ id, start: origin[id] + delta })) }, "Moving…");
    }
  };
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", up);
}

function addSoundAt(e, lane) {
  if (e.target !== lane && !e.target.classList.contains("st-gridline")) return;
  const r = lane.getBoundingClientRect();
  const t = snapTime((e.clientX - r.left) / S.pps, e.altKey);
  const sound = selectedSound();
  if (!sound) { setStatus("No sounds yet: generate with sound effects on.", "error"); return; }
  send({ op: "add_sound", sound, hit: t }, "Adding…");
}

function selectedSound() {
  const c = [...S.sel].map(clipById).find((x) => x && x.track === "sfx");
  return c ? c.sound : S.state.sounds[0] && S.state.sounds[0].id;
}

// ------------------------------------------------------------------------------------ panels

function renderInspector() {
  const box = q(".st-inspector");
  if (!box || !S.state) return;
  const sel = [...S.sel].map(clipById).filter(Boolean);
  if (!sel.length) {
    box.innerHTML = '<div class="st-panel-title">Clip</div><div class="st-muted">Click a clip on the timeline to edit it. ' +
      "Shift-click to select several.</div>";
    return;
  }
  if (sel.length > 1) {
    box.innerHTML = '<div class="st-panel-title">' + sel.length + " clips selected</div>" +
      '<div class="st-row"><button class="st-btn st-i-mute st-needs-idle">Mute / unmute</button>' +
      '<button class="st-btn st-danger st-i-del st-needs-idle">Delete</button></div>' +
      '<div class="st-muted">Drag any of them to move them together.</div>';
    q(".st-i-mute", box).onclick = () => sel.forEach((c) => send({ op: "mute", id: c.id }));
    q(".st-i-del", box).onclick = () => deleteSelected();
    updateBusy();
    return;
  }
  const c = sel[0];
  const sfx = c.track === "sfx";
  let html = '<div class="st-panel-title"><span class="st-chip" style="background:' + (sfx ? soundColor(c.sound) : LAYER_COLOR[c.track]) + '"></span>' +
    esc(c.label) + '<span class="st-muted"> · ' + (sfx ? "hits at " + fmt(c.start + c.lead) : fmt(c.start) + " – " + fmt(c.start + c.length)) + "</span></div>";
  html += '<label class="st-field">Level <input class="st-i-gain" type="range" min="-40" max="12" step="0.5" value="' + c.gain_db +
    '"><span class="st-i-gain-val">' + db(c.gain_db) + "</span></label>";
  html += '<div class="st-row">' +
    '<button class="st-btn st-i-nudge" data-d="-beat" title="Back one beat">⇤ beat</button>' +
    '<button class="st-btn st-i-nudge" data-d="-0.01" title="Back 10 ms">◀ 10ms</button>' +
    '<button class="st-btn st-i-nudge" data-d="0.01" title="Forward 10 ms">10ms ▶</button>' +
    '<button class="st-btn st-i-nudge" data-d="beat" title="Forward one beat">beat ⇥</button></div>';
  html += '<div class="st-row">' +
    '<button class="st-btn st-i-mute st-needs-idle">' + (c.mute ? "Unmute" : "Mute") + "</button>" +
    '<button class="st-btn st-i-dup st-needs-idle" title="Ctrl+D">Duplicate at playhead</button>' +
    '<button class="st-btn st-i-play">▶ Listen</button>' +
    '<button class="st-btn st-danger st-i-del st-needs-idle">Delete</button></div>';
  if (sfx) {
    html += '<label class="st-field">Sound <select class="st-i-sound">' +
      S.state.sounds.map((s) => '<option value="' + esc(s.id) + '"' + (s.id === c.sound ? " selected" : "") + ">" + esc(s.id) + " (" + s.weight + ")</option>").join("") +
      "</select></label><div class=\"st-muted\">Edit or re-roll the sound itself in <b>Sounds</b>: every clip using it updates.</div>";
  } else {
    html += '<label class="st-field st-col">Prompt<textarea class="st-i-prompt" rows="3">' + esc(c.prompt) + "</textarea></label>" +
      '<div class="st-row"><button class="st-btn st-accent st-i-regen st-needs-idle">↻ New take' + (S.state.backend === "stability" ? " (Stable Audio)" : "") + "</button></div>";
    html += '<div class="st-row st-fades"><label>Fade in <input class="st-i-fin" type="number" min="0" max="8" step="0.05" value="' + (+c.fade_in).toFixed(2) + '"> s</label>' +
      '<label>Fade out <input class="st-i-fout" type="number" min="0" max="8" step="0.05" value="' + (+c.fade_out).toFixed(2) + '"> s</label></div>';
    const under = c.under || {};
    html += '<div class="st-sub">Original song underneath this clip</div>';
    for (const [k, v] of Object.entries(under)) {
      const name = (S.state.tracks.find((t) => t.id === "orig:" + k) || { name: k }).name;
      const shown = v <= -90 ? -60 : Math.max(-60, v);
      html += '<label class="st-field">' + esc(name) + ' <input class="st-i-under" data-stem="' + esc(k) + '" type="range" min="-60" max="0" step="1" value="' + shown +
        '"><span class="st-i-under-val">' + db(v) + "</span></label>";
    }
  }
  box.innerHTML = html;

  const gain = q(".st-i-gain", box);
  gain.oninput = () => (q(".st-i-gain-val", box).textContent = db(+gain.value));
  gain.onchange = () => send({ op: "gain", id: c.id, db: +gain.value });
  gain.ondblclick = () => { gain.value = 0; send({ op: "gain", id: c.id, db: 0 }); };
  qa(".st-i-nudge", box).forEach((b) => (b.onclick = () => nudge(c, b.dataset.d)));
  q(".st-i-mute", box).onclick = () => send({ op: "mute", id: c.id });
  q(".st-i-dup", box).onclick = () => duplicateAtPlayhead(c);
  q(".st-i-del", box).onclick = () => deleteSelected();
  q(".st-i-play", box).onclick = () => auditionClip(c);
  if (sfx) {
    q(".st-i-sound", box).onchange = (e) => send({ op: "swap", id: c.id, sound: e.target.value });
  } else {
    q(".st-i-regen", box).onclick = () => send({ op: "regen_clip", id: c.id, prompt: q(".st-i-prompt", box).value }, "Generating a new take…");
    q(".st-i-fin", box).onchange = (e) => send({ op: "fade", id: c.id, fade_in: +e.target.value });
    q(".st-i-fout", box).onchange = (e) => send({ op: "fade", id: c.id, fade_out: +e.target.value });
    qa(".st-i-under", box).forEach((r) => {
      const val = r.nextElementSibling;
      r.oninput = () => (val.textContent = +r.value <= -60 ? "off" : db(+r.value));
      r.onchange = () => send({ op: "under", id: c.id, stem: r.dataset.stem, db: +r.value <= -60 ? -120 : +r.value });
    });
  }
  updateBusy();
}

function renderSounds() {
  const box = q(".st-sounds");
  const sounds = S.state.sounds || [];
  let html = '<div class="st-panel-title">Sounds <span class="st-muted">· the palette Stable Audio made for this video</span></div>';
  if (!sounds.length) html += '<div class="st-muted">No sound effects in this generation.</div>';
  for (const s of sounds) {
    html += '<div class="st-sound" data-sound="' + esc(s.id) + '">' +
      '<div class="st-sound-head"><span class="st-chip" style="background:' + soundColor(s.id) + '"></span><b>' + esc(s.id) + "</b>" +
      '<span class="st-muted"> · ' + s.weight + " · on " + s.count + " clip" + (s.count === 1 ? "" : "s") + "</span></div>" +
      (s.used_for ? '<div class="st-muted st-small">' + esc(s.used_for) + "</div>" : "") +
      '<textarea class="st-s-prompt" rows="2">' + esc(s.prompt) + "</textarea>" +
      '<div class="st-row"><button class="st-btn st-s-play">▶</button>' +
      '<button class="st-btn st-accent st-s-regen st-needs-idle">↻ New take</button>' +
      '<button class="st-btn st-s-add st-needs-idle">+ Add at playhead</button></div></div>';
  }
  box.innerHTML = html;
  qa(".st-sound", box).forEach((n) => {
    const s = sounds.find((x) => x.id === n.dataset.sound);
    q(".st-s-play", n).onclick = () => audition(s.url);
    q(".st-s-regen", n).onclick = () => send({ op: "regen_sound", sound: s.id, prompt: q(".st-s-prompt", n).value }, "Generating a new take of '" + s.id + "'…");
    q(".st-s-add", n).onclick = () => send({ op: "add_sound", sound: s.id, hit: currentTime() }, "Adding…");
  });
  updateBusy();
}

// ------------------------------------------------------------------------------------ actions

function beatLength() {
  return 60 / Math.max(1, S.state.tempo);
}

function nudge(c, d) {
  const step = d === "beat" ? beatLength() : d === "-beat" ? -beatLength() : +d;
  send({ op: "move", id: c.id, start: c.start + step }, "Moving…");
}

function duplicateAtPlayhead(c) {
  const t = currentTime();
  send(c.track === "sfx" ? { op: "duplicate", id: c.id, hit: t } : { op: "duplicate", id: c.id, start: t }, "Duplicating…");
}

function deleteSelected() {
  const ids = [...S.sel].filter((id) => clipById(id));
  if (!ids.length) return;
  S.sel.clear();
  send({ op: "delete", ids }, "Deleting…");
}

function audition(url) {
  const a = q(".st-audition");
  a.src = url;
  a.currentTime = 0;
  a.play().catch(() => {});
}

function auditionClip(c) {
  if (c.track === "sfx") {
    const s = S.state.sounds.find((x) => x.id === c.sound);
    if (s) audition(s.url);
  } else {
    setTime(c.start);
    play(true);
  }
}

// ------------------------------------------------------------------------------------ transport

function currentTime() {
  const a = q(".st-audio");
  return a ? a.currentTime || 0 : 0;
}

function setTime(t) {
  const a = q(".st-audio");
  if (!a) return;
  t = Math.max(0, Math.min(S.state.duration, t));
  a.currentTime = t;
  const v = q(".st-video");
  if (v) v.currentTime = t;
  drawPlayhead();
}

function play(on) {
  const a = q(".st-audio"), v = q(".st-video");
  if (!a) return;
  if (on === undefined) on = a.paused;
  if (on) {
    a.play().catch(() => {});
    if (v) { v.currentTime = a.currentTime; v.play().catch(() => {}); }
  } else {
    a.pause();
    if (v) v.pause();
  }
}

function drawPlayhead() {
  const t = currentTime();
  const ph = q(".st-playhead");
  if (ph) ph.style.left = t * S.pps + "px";
  const tm = q(".st-time");
  if (tm) tm.textContent = fmt(t);
  const btn = q(".st-play");
  const a = q(".st-audio");
  if (btn && a) btn.textContent = a.paused ? "▶" : "⏸";
  return t;
}

function loop() {
  cancelAnimationFrame(S.raf);
  const tick = () => {
    if (!S.root || !S.root.isConnected || !S.state) return;
    const t = drawPlayhead();
    const a = q(".st-audio"), v = q(".st-video");
    if (a && v && !a.paused) {
      if (Math.abs(v.currentTime - t) > 0.12) v.currentTime = t;
      if (v.paused) v.play().catch(() => {});
      const sc = q(".st-scroll");
      const x = t * S.pps;
      if (S.follow && sc && (x < sc.scrollLeft || x > sc.scrollLeft + sc.clientWidth - 40)) sc.scrollLeft = Math.max(0, x - 60);
    } else if (a && v && a.paused && !v.paused) {
      v.pause();
    }
    S.raf = requestAnimationFrame(tick);
  };
  S.raf = requestAnimationFrame(tick);
}

function applyState(state) {
  S.state = state;
  for (const id of [...S.sel]) if (!clipById(id)) S.sel.delete(id);
  if (state.preview_url && state.preview_url !== S.lastPreview) {
    // Swap in the new mix without losing the playhead or the play state.
    const a = q(".st-audio");
    const t = a.currentTime, playing = !a.paused;
    S.lastPreview = state.preview_url;
    a.src = state.preview_url;
    a.addEventListener("loadedmetadata", function once() {
      a.removeEventListener("loadedmetadata", once);
      a.currentTime = Math.min(t, a.duration || t);
      if (playing) a.play().catch(() => {});
    });
  }
  const sc = q(".st-scroll");
  const left = sc ? sc.scrollLeft : 0;
  renderAll();
  if (sc) sc.scrollLeft = left;
}

function zoom(f) {
  const sc = q(".st-scroll");
  const centreT = (sc.scrollLeft + sc.clientWidth / 2) / S.pps;
  S.pps = Math.max(8, Math.min(400, S.pps * f));
  renderLanes();
  sc.scrollLeft = Math.max(0, centreT * S.pps - sc.clientWidth / 2);
}

function bindBar() {
  q(".st-play").onclick = () => play();
  q(".st-stop").onclick = () => { play(false); setTime(0); q(".st-scroll").scrollLeft = 0; };
  q(".st-snap").onchange = (e) => (S.snap = e.target.value);
  q(".st-zoom-in").onclick = () => zoom(1.5);
  q(".st-zoom-out").onclick = () => zoom(1 / 1.5);
  q(".st-fit").onclick = () => { fitZoom(); renderLanes(); };
  q(".st-follow input").onchange = (e) => (S.follow = e.target.checked);
  q(".st-undo").onclick = () => send({ op: "undo" }, "Undoing…");
  q(".st-redo").onclick = () => send({ op: "redo" }, "Redoing…");
  q(".st-video").onclick = () => play();
  q(".st-scroll").addEventListener("wheel", (e) => {
    if (e.ctrlKey || e.metaKey) { e.preventDefault(); zoom(e.deltaY < 0 ? 1.2 : 1 / 1.2); }
  }, { passive: false });
}

function onKey(e) {
  if (!S.state || !S.root || !S.root.isConnected) return;
  const tag = (e.target && e.target.tagName) || "";
  if (/INPUT|TEXTAREA|SELECT/.test(tag) || (e.target && e.target.isContentEditable)) return;
  if (!S.root.contains(document.activeElement) && document.activeElement !== document.body) return;
  if (!S.root.offsetParent) return; // studio tab not visible
  const k = e.key.toLowerCase();
  if (k === " ") { e.preventDefault(); play(); }
  else if ((k === "delete" || k === "backspace") && S.sel.size) { e.preventDefault(); deleteSelected(); }
  else if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); send({ op: e.shiftKey ? "redo" : "undo" }, "Undoing…"); }
  else if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); send({ op: "redo" }, "Redoing…"); }
  else if ((e.ctrlKey || e.metaKey) && k === "d" && S.sel.size === 1) { e.preventDefault(); duplicateAtPlayhead(clipById([...S.sel][0])); }
  else if (k === "escape") { S.sel.clear(); renderSelection(); }
}

if (!element.__stKeys) {
  element.__stKeys = true;
  document.addEventListener("keydown", onKey);
  window.addEventListener("resize", () => { if (S.state && S.root && S.root.offsetParent && q(".st-scroll")) renderLanes(); });
}

function readValue() {
  try {
    return props.value ? JSON.parse(props.value) : null;
  } catch (e) {
    return null;
  }
}

mount(readValue());
watch("value", () => mount(readValue()));

// The studio tab may be hidden when the state arrives: re-fit the zoom once it's shown.
new IntersectionObserver((entries) => {
  if (entries.some((en) => en.isIntersecting) && S.state && !S.fitted && q(".st-scroll")) { fitZoom(); renderLanes(); }
}).observe(element);
