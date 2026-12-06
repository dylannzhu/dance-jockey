// DanceTrack studio: a small multitrack editor. Runs as gr.HTML js_on_load, with `element`,
// `props`, `server` (studio_edit) and `watch` from Gradio. The session lives in Python; every
// edit goes to server.studio_edit(sid, op), which returns the new state with a fresh preview mix.

const S = {
  state: null, pps: 60, sel: new Set(), snap: "beat", busy: 0, queue: Promise.resolve(),
  drag: null, raf: 0, root: null, follow: true, lastPreview: "", fitted: false,
  sideTab: "create", draft: { prompt: "", kind: "hit", weight: "medium", seconds: 8 }, dragItem: null,
  // Voice sketch: the take (base64 WAV for the server, a URL to listen back), what it is, how closely to keep it.
  voice: { b64: "", url: "", seconds: 0, kind: "auto", follow: 0.5 }, recorder: null,
};
// Bright hues that glow on the near-black studio but stay easy to tell apart.
const COLORS = ["#F0479A", "#4D9FFF", "#9B6BFF", "#3EC6E0", "#F5A524", "#34D399", "#FF7A59", "#C084FC"];
const LAYER_COLOR = { beats: "#9B6BFF", fills: "#4D9FFF", custom: "#3EC6E0" };
const LANE_H = { sfx: 72, beats: 64, fills: 52, custom: 60 };
const KINDS = [
  ["hit", "One-shot hit", "A single hit for a move: boom, clap, whoosh-hit, glass smash… Lands on the sound-effects lane."],
  ["loop", "Loop / beat", "A beat or musical loop, stretched to the song's tempo and starting on its first beat."],
  ["sound", "Sound / texture", "Anything longer, kept whole: risers, ambience, a vocal chop, a crowd cheer, a synth swell."],
  ["voice", "Voice sketch", "Record an idea: sing or hum a tune, or beatbox, clap or tap a rhythm. Then say what it should become. Stable Audio 3 keeps your timing (and your melody) and changes the sound, at the song's tempo and key."],
];
const IDEAS = {
  hit: ["deep cinematic boom with sub drop", "crisp finger snap, dry", "glass shatter impact", "punchy 808 kick with short tail"],
  loop: ["funky breakbeat drums with open hi-hats", "dark trap beat, rolling hi-hats, heavy 808", "afrobeats percussion groove, shakers and congas", "deep house groove, warm bass"],
  sound: ["rising white-noise riser, 4 seconds, building tension", "stadium crowd cheering and clapping", "airy synth swell, dreamy pad", "vinyl rewind scratch"],
  voice: ["warm Rhodes electric piano playing this melody", "punchy boom-bap drum kit, dusty and swung", "funky slap bass line", "acid 303 synth lead, squelchy"],
};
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
  if (S.state) {
    const u = q(".st-undo"), r = q(".st-redo");
    if (u) u.disabled = !S.state.can_undo || S.busy > 0;
    if (r) r.disabled = !S.state.can_redo || S.busy > 0;
    updateTools();
  }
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
    '<span class="st-sep"></span>' +
    '<button class="st-btn st-t-split st-needs-idle" title="Split at the playhead (S): the selected clips, or every clip under the playhead">✂ Split</button>' +
    '<button class="st-btn st-t-copy st-needs-idle" title="Copy (Ctrl+C)">Copy</button>' +
    '<button class="st-btn st-t-cut st-needs-idle" title="Cut (Ctrl+X)">Cut</button>' +
    '<button class="st-btn st-t-paste st-needs-idle" title="Paste at the playhead (Ctrl+V)">Paste</button>' +
    '<button class="st-btn st-danger st-t-del st-needs-idle" title="Delete (Del)">Delete</button>' +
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
    '<div class="st-panel st-side"><div class="st-tabs">' +
    '<button class="st-tab" data-tab="create">✨ Create</button><button class="st-tab" data-tab="sounds">Sounds</button></div>' +
    '<div class="st-side-body"></div></div>' +
    "</div>" +
    '<audio class="st-audio" preload="auto"></audio><audio class="st-audition" preload="auto"></audio>' +
    '<div class="st-menu" hidden></div>' +
    "<details class=\"st-help\"><summary>Shortcuts &amp; mouse</summary><b>Move:</b> drag a clip (hold <b>Alt</b> to skip snapping) · <b>Trim:</b> drag a clip's left or right edge · " +
    "<b>Volume:</b> drag the line across a clip up or down · <b>Fade:</b> drag the dots in a clip's top corners · " +
    "<b>Select:</b> click, Shift-click, drag a box on empty space, <b>Ctrl+A</b> · <b>Right-click</b> for more · " +
    "<b>S</b> split · <b>Ctrl+C / X / V</b> copy, cut, paste at the playhead · <b>Ctrl+D</b> duplicate · <b>Del</b> delete · " +
    "<b>← →</b> nudge (Shift: a beat) · <b>↑ ↓</b> volume ±1 dB · <b>M</b> mute · <b>Space</b> play. " +
    "<b>✨ Create:</b> prompt Stable Audio for a new sound, then drag it from the list onto the timeline. Click empty space to move the playhead. Double-click the sound-effects lane to add a sound. Greyed-out parts are outside the parts you chose to edit and stay untouched.</details>";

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
  renderSide();
  updateBusy();
  q(".st-undo").disabled = !S.state.can_undo || S.busy > 0;
  q(".st-redo").disabled = !S.state.can_redo || S.busy > 0;
  updateTools();
}

function updateTools() {
  if (!S.root || !S.state) return;
  const idle = S.busy === 0, has = selectedIds().length > 0;
  const set = (cls, on) => { const b = q(cls); if (b) b.disabled = !on; };
  set(".st-t-copy", idle && has);
  set(".st-t-cut", idle && has);
  set(".st-t-del", idle && has);
  set(".st-t-paste", idle && S.state.clipboard > 0);
  set(".st-t-split", idle);
}

function selectedIds() {
  return [...S.sel].filter((id) => clipById(id));
}

function trackOrder() {
  return S.state.tracks.filter((t) => isOrig(t.id) || S.state.clips.some((c) => c.track === t.id) || t.id === "sfx" || t.id === "custom");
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
      const w = el('<div class="st-orig" style="width:' + st.duration * pps + 'px">' + waveSvg(peaks, "#5E5480", t.mute ? 0.3 : 0.9) + "</div>");
      lane.appendChild(w);
    }
    lane.insertAdjacentHTML("beforeend", locked);
    if (t.id === "sfx") lane.ondblclick = (e) => addSoundAt(e, lane);
    lane.onmousedown = (e) => { if (e.button === 0 && isLaneBg(e, lane)) startMarquee(e); };
    lane.oncontextmenu = (e) => { if (isLaneBg(e, lane)) laneMenu(e, lane, t.id); };
    lane.ondragover = (e) => dragOver(e, t.id);
    lane.ondrop = (e) => dropOn(e, t.id);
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
  const color = c.track === "sfx" ? soundColor(c.sound) : LAYER_COLOR[c.track] || "#9B6BFF";
  const w = Math.max(6, c.length * pps);
  const node = el(
    '<div class="st-clip' + (c.mute ? " muted" : "") + (isTrimmed(c) ? " trimmed" : "") + '" data-id="' + c.id + '" style="left:' + c.start * pps + "px;width:" + w +
    "px;--clip:" + color + '">' +
    '<div class="st-clip-label">' + (c.mute ? "🔇 " : "") + esc(c.label) + (c.gain_db ? ' <span class="st-clip-db">' + db(c.gain_db) + "</span>" : "") + "</div>" +
    '<div class="st-clip-wave" style="left:' + -c.offset * pps + "px;width:" + c.src_len * pps + 'px">' + waveSvg(c.peaks, color, 0.9) + "</div>" +
    (c.track === "sfx" && c.lead > 0 ? '<div class="st-clip-hit" style="left:' + c.lead * pps + 'px"></div>' : "") +
    '<div class="st-fade-in" style="width:' + fadePx(c.fade_in, w) + 'px"></div>' +
    '<div class="st-fade-out" style="width:' + fadePx(c.fade_out, w) + 'px"></div>' +
    '<div class="st-gainline" style="top:' + gainTop(c.gain_db) + '" title="Drag up or down to change this clip&#39;s volume"></div>' +
    '<div class="st-fh st-fh-in" style="left:' + fadePx(c.fade_in, w) + 'px" title="Drag to fade in"></div>' +
    '<div class="st-fh st-fh-out" style="right:' + fadePx(c.fade_out, w) + 'px" title="Drag to fade out"></div>' +
    '<div class="st-trim st-trim-l" title="Drag to trim the start"></div><div class="st-trim st-trim-r" title="Drag to trim the end"></div>' +
    "</div>"
  );
  node.title = (c.track === "sfx" ? "Hits at " + fmt(c.start + c.lead) : fmt(c.start) + " – " + fmt(c.start + c.length)) +
    " · " + db(c.gain_db) + " · drag to move, right-click for more";
  node.onmousedown = (e) => startDrag(e, c);
  node.ondblclick = (e) => { e.stopPropagation(); auditionClip(c); };
  node.oncontextmenu = (e) => clipMenu(e, c);
  lane.appendChild(node);
}

// Volume line: +12 dB at the top of the waveform area, -40 dB at the bottom.
const GAIN_MAX = 12, GAIN_MIN = -40;
const gainFrac = (g) => (GAIN_MAX - Math.max(GAIN_MIN, Math.min(GAIN_MAX, g))) / (GAIN_MAX - GAIN_MIN);
const gainTop = (g) => "calc(14px + (100% - 17px) * " + gainFrac(g).toFixed(4) + ")";
const fadePx = (f, w) => Math.min(w / 2, (f || 0) * S.pps);
const isTrimmed = (c) => c.offset > 1e-4 || c.length < c.src_len - 1e-3;

function renderSelection() {
  qa(".st-clip").forEach((n) => n.classList.toggle("sel", S.sel.has(n.dataset.id)));
  renderInspector();
  updateTools();
}

// ------------------------------------------------------------------------------------ dragging

function dragWindow(move, up) {
  const stop = (ev) => { window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", stop); up(ev); };
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", stop);
}

function startDrag(e, c) {
  if (e.button !== 0) return;
  e.preventDefault();
  e.stopPropagation();
  hideMenu();
  S.root.focus({ preventScroll: true });
  if (e.shiftKey || e.ctrlKey || e.metaKey) { S.sel.has(c.id) ? S.sel.delete(c.id) : S.sel.add(c.id); renderSelection(); return; }
  if (!S.sel.has(c.id)) { S.sel.clear(); S.sel.add(c.id); renderSelection(); }
  const cls = e.target.classList;
  if (cls.contains("st-trim-l")) return startTrim(e, c, "start");
  if (cls.contains("st-trim-r")) return startTrim(e, c, "end");
  if (cls.contains("st-gainline")) return startGain(e, c);
  if (cls.contains("st-fh-in")) return startFade(e, c, "fade_in");
  if (cls.contains("st-fh-out")) return startFade(e, c, "fade_out");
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

function clipNode(id) {
  return q('.st-clip[data-id="' + id + '"]');
}

function startTrim(e, c, edge) {
  const node = clipNode(c.id), wave = q(".st-clip-wave", node);
  const x0 = e.clientX, end = c.start + c.length;
  const minStart = c.start - c.offset, maxEnd = c.start - c.offset + c.src_len;
  const from = edge === "start" ? c.start : end;
  let t = from, moved = false;
  dragWindow((ev) => {
    moved = moved || Math.abs(ev.clientX - x0) > 2;
    if (!moved) return;
    t = snapTime(from + (ev.clientX - x0) / S.pps, ev.altKey);
    if (edge === "start") {
      t = Math.max(minStart, Math.min(end - 0.02, t));
      node.style.left = t * S.pps + "px";
      node.style.width = (end - t) * S.pps + "px";
      wave.style.left = -(c.offset + t - c.start) * S.pps + "px";
      setStatus("Starts at " + fmt(t) + " · " + (end - t).toFixed(2) + " s long", "");
    } else {
      t = Math.max(c.start + 0.02, Math.min(maxEnd, t));
      node.style.width = (t - c.start) * S.pps + "px";
      setStatus("Ends at " + fmt(t) + " · " + (t - c.start).toFixed(2) + " s long", "");
    }
  }, () => {
    if (moved && Math.abs(t - from) > 1e-4) send({ op: "trim", id: c.id, edge, time: t }, "Trimming…");
  });
}

function startGain(e, c) {
  const node = clipNode(c.id), line = q(".st-gainline", node);
  const h = Math.max(10, node.clientHeight - 17);
  const ids = selectedIds();
  const y0 = e.clientY;
  let value = c.gain_db;
  node.classList.add("st-gain-drag");
  dragWindow((ev) => {
    value = c.gain_db - ((ev.clientY - y0) / h) * (GAIN_MAX - GAIN_MIN) * (ev.shiftKey ? 0.2 : 1);
    value = Math.max(GAIN_MIN, Math.min(GAIN_MAX, Math.round(value * 2) / 2));
    if (Math.abs(value) < 0.6 && !ev.altKey) value = 0;
    line.style.top = gainTop(value);
    const d = value - c.gain_db;
    setStatus("Volume " + db(value) + (ids.length > 1 ? " (" + (d >= 0 ? "+" : "") + d.toFixed(1) + " dB on " + ids.length + " clips)" : "") + " · hold Shift for fine steps", "");
  }, () => {
    node.classList.remove("st-gain-drag");
    const delta = value - c.gain_db;
    if (Math.abs(delta) < 1e-3) return;
    if (ids.length > 1) send({ op: "gain", ids, delta }, "Changing volume…");
    else send({ op: "gain", id: c.id, db: value }, "Changing volume…");
  });
}

function startFade(e, c, which) {
  const node = clipNode(c.id);
  const w = node.clientWidth;
  const shade = q(which === "fade_in" ? ".st-fade-in" : ".st-fade-out", node);
  const handle = q(which === "fade_in" ? ".st-fh-in" : ".st-fh-out", node);
  const x0 = e.clientX, start = c[which] || 0;
  let value = start;
  dragWindow((ev) => {
    const dx = (ev.clientX - x0) * (which === "fade_in" ? 1 : -1);
    value = Math.max(0, Math.min(Math.min(8, c.length / 2), start + dx / S.pps));
    value = Math.round(value * 100) / 100;
    const px = fadePx(value, w);
    shade.style.width = px + "px";
    handle.style[which === "fade_in" ? "left" : "right"] = px + "px";
    setStatus((which === "fade_in" ? "Fade in " : "Fade out ") + value.toFixed(2) + " s", "");
  }, () => {
    if (Math.abs(value - start) < 1e-3) return;
    send({ op: "fade", id: c.id, [which]: value }, "Setting fade…");
  });
}

function isLaneBg(e, lane) {
  const cls = e.target.classList;
  return e.target === lane || cls.contains("st-gridline") || cls.contains("st-orig") || cls.contains("st-locked");
}

function timeAt(e) {
  const r = q(".st-lanes").getBoundingClientRect();
  return Math.max(0, Math.min(S.state.duration, (e.clientX - r.left) / S.pps));
}

function startMarquee(e) {
  e.preventDefault();
  hideMenu();
  S.root.focus({ preventScroll: true });
  const lanes = q(".st-lanes"), r0 = lanes.getBoundingClientRect();
  const x0 = e.clientX - r0.left, y0 = e.clientY - r0.top;
  const keep = e.shiftKey || e.ctrlKey || e.metaKey ? new Set(S.sel) : new Set();
  let box = null;
  dragWindow((ev) => {
    const r = lanes.getBoundingClientRect();
    const x1 = ev.clientX - r.left, y1 = ev.clientY - r.top;
    if (!box && Math.hypot(x1 - x0, y1 - y0) < 4) return;
    if (!box) { box = el('<div class="st-marquee"></div>'); lanes.appendChild(box); }
    Object.assign(box.style, {
      left: Math.min(x0, x1) + "px", top: Math.min(y0, y1) + "px", width: Math.abs(x1 - x0) + "px", height: Math.abs(y1 - y0) + "px",
    });
    S.sel = new Set(keep);
    const br = box.getBoundingClientRect();
    qa(".st-clip", lanes).forEach((n) => {
      const cr = n.getBoundingClientRect();
      if (cr.right > br.left && cr.left < br.right && cr.bottom > br.top && cr.top < br.bottom) S.sel.add(n.dataset.id);
      n.classList.toggle("sel", S.sel.has(n.dataset.id));
    });
  }, (ev) => {
    if (box) { box.remove(); renderSelection(); return; }
    // A plain click on empty space: clear the selection and move the playhead there.
    if (!keep.size) { S.sel.clear(); renderSelection(); }
    setTime(snapTime(timeAt(ev), ev.altKey));
  });
}

// ------------------------------------------------------------------------------------ context menu

function showMenu(e, items) {
  e.preventDefault();
  e.stopPropagation();
  const menu = q(".st-menu");
  menu.innerHTML = items.map((it, i) => it === "-" ? '<div class="st-menu-sep"></div>' :
    '<button class="st-menu-item" data-i="' + i + '"' + (it.disabled || S.busy ? " disabled" : "") + "><span>" + esc(it.label) + "</span>" +
    (it.key ? '<span class="st-menu-key">' + esc(it.key) + "</span>" : "") + "</button>").join("");
  qa(".st-menu-item", menu).forEach((b) => (b.onclick = () => { hideMenu(); items[+b.dataset.i].run(); }));
  menu.hidden = false;
  const root = S.root.getBoundingClientRect();
  menu.style.left = Math.max(0, Math.min(e.clientX - root.left, root.width - menu.offsetWidth - 4)) + "px";
  menu.style.top = e.clientY - root.top + "px";
}

function hideMenu() {
  const menu = S.root && q(".st-menu");
  if (menu) menu.hidden = true;
}

function clipMenu(e, c) {
  if (!S.sel.has(c.id)) { S.sel.clear(); S.sel.add(c.id); renderSelection(); }
  const ids = selectedIds(), n = ids.length, many = n > 1 ? " (" + n + " clips)" : "";
  const t = snapTime(timeAt(e), e.altKey);
  showMenu(e, [
    { label: "✂ Split here at " + fmt(t), run: () => send({ op: "split", time: t, ids }, "Splitting…") },
    { label: "✂ Split at playhead", key: "S", run: () => splitAtPlayhead() },
    "-",
    { label: "Copy" + many, key: "Ctrl+C", run: () => copySelected() },
    { label: "Cut" + many, key: "Ctrl+X", run: () => cutSelected() },
    { label: "Paste at playhead", key: "Ctrl+V", disabled: !S.state.clipboard, run: () => pasteAt(currentTime()) },
    { label: "Duplicate at playhead", key: "Ctrl+D", disabled: n !== 1, run: () => duplicateAtPlayhead(c) },
    "-",
    { label: (c.mute ? "Unmute" : "Mute") + many, key: "M", run: () => muteSelected() },
    { label: "Volume +3 dB" + many, key: "↑", run: () => send({ op: "gain", ids, delta: 3 }, "Changing volume…") },
    { label: "Volume −3 dB" + many, key: "↓", run: () => send({ op: "gain", ids, delta: -3 }, "Changing volume…") },
    { label: "Reset volume to 0 dB" + many, run: () => send({ op: "gain", clips: ids.map((id) => ({ id, db: 0 })) }, "Changing volume…") },
    { label: "Restore full length", disabled: n !== 1 || !isTrimmed(c), run: () => send({ op: "trim", id: c.id, reset: true }, "Restoring…") },
    "-",
    { label: "▶ Listen", run: () => auditionClip(c) },
    { label: "Delete" + many, key: "Del", run: () => deleteSelected() },
  ]);
}

function laneMenu(e, lane, track) {
  const t = snapTime(timeAt(e), e.altKey);
  const items = [
    { label: "Move playhead to " + fmt(t), run: () => setTime(t) },
    { label: "Paste here", key: "Ctrl+V", disabled: !S.state.clipboard, run: () => pasteAt(t) },
    { label: "✂ Split every clip here", run: () => send({ op: "split", time: t }, "Splitting…") },
  ];
  if (track === "sfx" && S.state.sounds.length) {
    items.push("-");
    for (const s of S.state.sounds) items.push({ label: "Add '" + s.id + "' here", run: () => send({ op: "add_sound", sound: s.id, hit: t }, "Adding…") });
  }
  items.push("-", { label: "Select all clips", key: "Ctrl+A", run: () => selectAll() });
  showMenu(e, items);
}

// ------------------------------------------------------------------------------------ drag & drop from the side panel

function dropTrack(item, laneTrack) {
  if (item.hit) return "sfx";
  return ["beats", "fills", "custom"].includes(laneTrack) ? laneTrack : "custom";
}

function dragOver(e, laneTrack) {
  const item = S.dragItem;
  if (!item || !S.state) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = "copy";
  const track = dropTrack(item, laneTrack);
  const lane = q('.st-lane[data-track="' + track + '"]');
  if (!lane) return;
  const t = snapTime(timeAt(e), e.altKey);
  const start = item.hit ? t - item.lead : t;
  let ghost = q(".st-drop-ghost");
  if (!ghost) { ghost = el('<div class="st-drop-ghost"><span></span></div>'); q(".st-lanes").appendChild(ghost); }
  Object.assign(ghost.style, {
    left: start * S.pps + "px", width: Math.max(6, item.seconds * S.pps) + "px", top: lane.offsetTop + 4 + "px", height: lane.offsetHeight - 8 + "px",
  });
  q("span", ghost).textContent = item.label + " · " + (item.hit ? "hits at " : "starts at ") + fmt(t);
  setStatus("Drop to place '" + item.label + "' at " + fmt(t) + (item.hit ? "" : " on " + (S.state.tracks.find((x) => x.id === track) || {}).name), "");
}

function clearGhost() {
  const g = S.root && q(".st-drop-ghost");
  if (g) g.remove();
}

function dropOn(e, laneTrack) {
  const item = S.dragItem;
  clearGhost();
  if (!item || !S.state) return;
  e.preventDefault();
  S.dragItem = null;
  const t = snapTime(timeAt(e), e.altKey);
  placeItem(item, t, dropTrack(item, laneTrack));
}

function placeItem(item, t, track) {
  if (item.type === "sound") send({ op: "add_sound", sound: item.id, hit: t }, "Adding…");
  else send({ op: "place", asset: item.id, time: t, track: track || "custom" }, "Placing…");
}

function makeDraggable(node, item) {
  node.draggable = true;
  node.ondragstart = (e) => {
    S.dragItem = item;
    e.dataTransfer.effectAllowed = "copy";
    e.dataTransfer.setData("text/plain", item.label);
    node.classList.add("dragging");
  };
  node.ondragend = () => { S.dragItem = null; clearGhost(); node.classList.remove("dragging"); };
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
    const ids = sel.map((c) => c.id);
    box.innerHTML = '<div class="st-panel-title">' + sel.length + " clips selected</div>" +
      '<label class="st-field">Volume <input class="st-i-rel" type="range" min="-24" max="24" step="0.5" value="0">' +
      '<span class="st-i-gain-val">±0 dB</span></label>' +
      '<div class="st-row st-fades"><label>Fade in <input class="st-i-fin" type="number" min="0" max="8" step="0.05" placeholder="–"> s</label>' +
      '<label>Fade out <input class="st-i-fout" type="number" min="0" max="8" step="0.05" placeholder="–"> s</label></div>' +
      '<div class="st-row"><button class="st-btn st-i-split st-needs-idle">✂ Split at playhead</button>' +
      '<button class="st-btn st-i-copy st-needs-idle">Copy</button><button class="st-btn st-i-cut st-needs-idle">Cut</button>' +
      '<button class="st-btn st-i-reset st-needs-idle">Reset volume</button></div>' +
      '<div class="st-row"><button class="st-btn st-i-mute st-needs-idle">' + (sel.every((c) => c.mute) ? "Unmute" : "Mute") + " all</button>" +
      '<button class="st-btn st-danger st-i-del st-needs-idle">Delete</button></div>' +
      '<div class="st-muted">Drag any of them to move them together. The volume slider moves every selected clip up or down by the same amount.</div>';
    const rel = q(".st-i-rel", box);
    rel.oninput = () => (q(".st-i-gain-val", box).textContent = (+rel.value > 0 ? "+" : +rel.value < 0 ? "" : "±") + (+rel.value).toFixed(1) + " dB");
    rel.onchange = () => { if (+rel.value) send({ op: "gain", ids, delta: +rel.value }, "Changing volume…"); };
    q(".st-i-reset", box).onclick = () => send({ op: "gain", clips: ids.map((id) => ({ id, db: 0 })) }, "Changing volume…");
    q(".st-i-fin", box).onchange = (e) => send({ op: "fade", ids, fade_in: +e.target.value }, "Setting fade…");
    q(".st-i-fout", box).onchange = (e) => send({ op: "fade", ids, fade_out: +e.target.value }, "Setting fade…");
    q(".st-i-split", box).onclick = () => splitAtPlayhead();
    q(".st-i-copy", box).onclick = () => copySelected();
    q(".st-i-cut", box).onclick = () => cutSelected();
    q(".st-i-mute", box).onclick = () => muteSelected();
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
    '<button class="st-btn st-i-split st-needs-idle" title="S">✂ Split at playhead</button>' +
    '<button class="st-btn st-i-copy st-needs-idle" title="Ctrl+C">Copy</button>' +
    '<button class="st-btn st-i-cut st-needs-idle" title="Ctrl+X">Cut</button>' +
    '<button class="st-btn st-i-dup st-needs-idle" title="Ctrl+D">Duplicate at playhead</button></div>';
  html += '<div class="st-row">' +
    '<button class="st-btn st-i-mute st-needs-idle" title="M">' + (c.mute ? "Unmute" : "Mute") + "</button>" +
    '<button class="st-btn st-i-play">▶ Listen</button>' +
    '<button class="st-btn st-i-untrim st-needs-idle" title="Undo the trim on this clip">Restore full length</button>' +
    '<button class="st-btn st-danger st-i-del st-needs-idle">Delete</button></div>';
  html += '<div class="st-row st-fades"><label>Fade in <input class="st-i-fin" type="number" min="0" max="8" step="0.05" value="' + (+c.fade_in).toFixed(2) + '"> s</label>' +
    '<label>Fade out <input class="st-i-fout" type="number" min="0" max="8" step="0.05" value="' + (+c.fade_out).toFixed(2) + '"> s</label></div>';
  html += '<div class="st-muted st-small">Length ' + c.length.toFixed(2) + " s" + (isTrimmed(c) ? " (trimmed from " + c.src_len.toFixed(2) + " s)" : "") + "</div>";
  if (sfx) {
    html += '<label class="st-field">Sound <select class="st-i-sound">' +
      S.state.sounds.map((s) => '<option value="' + esc(s.id) + '"' + (s.id === c.sound ? " selected" : "") + ">" + esc(s.id) + " (" + s.weight + ")</option>").join("") +
      "</select></label><div class=\"st-muted\">Edit or re-roll the sound itself in <b>Sounds</b>: every clip using it updates.</div>";
  } else {
    html += '<label class="st-field st-col">Prompt<textarea class="st-i-prompt" rows="3">' + esc(c.prompt) + "</textarea></label>" +
      '<div class="st-row"><button class="st-btn st-accent st-i-regen st-needs-idle">↻ New take' + (S.state.backend === "stability" ? " (Stable Audio)" : "") + "</button></div>";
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
  q(".st-i-split", box).onclick = () => splitAtPlayhead();
  q(".st-i-copy", box).onclick = () => copySelected();
  q(".st-i-cut", box).onclick = () => cutSelected();
  q(".st-i-untrim", box).onclick = () => send({ op: "trim", id: c.id, reset: true }, "Restoring…");
  q(".st-i-fin", box).onchange = (e) => send({ op: "fade", id: c.id, fade_in: +e.target.value });
  q(".st-i-fout", box).onchange = (e) => send({ op: "fade", id: c.id, fade_out: +e.target.value });
  if (sfx) {
    q(".st-i-sound", box).onchange = (e) => send({ op: "swap", id: c.id, sound: e.target.value });
  } else {
    q(".st-i-regen", box).onclick = () => send({ op: "regen_clip", id: c.id, prompt: q(".st-i-prompt", box).value }, "Generating a new take…");
    qa(".st-i-under", box).forEach((r) => {
      const val = r.nextElementSibling;
      r.oninput = () => (val.textContent = +r.value <= -60 ? "off" : db(+r.value));
      r.onchange = () => send({ op: "under", id: c.id, stem: r.dataset.stem, db: +r.value <= -60 ? -120 : +r.value });
    });
  }
  updateBusy();
  q(".st-i-untrim", box).disabled = S.busy > 0 || !isTrimmed(c);
}

function renderSide() {
  const panel = q(".st-side");
  if (!panel) return;
  qa(".st-tab", panel).forEach((b) => {
    b.classList.toggle("on", b.dataset.tab === S.sideTab);
    b.onclick = () => { S.sideTab = b.dataset.tab; renderSide(); };
  });
  const body = q(".st-side-body", panel);
  const keep = body.scrollTop;
  if (S.sideTab === "create") renderCreate(body);
  else renderSounds(body);
  body.scrollTop = keep;
  updateBusy();
}

function renderCreate(box) {
  const d = S.draft, st = S.state, lib = st.library || [];
  const kindInfo = KINDS.find((k) => k[0] === d.kind) || KINDS[0];
  const engine = st.backend === "stability" ? "Stable Audio 3" : "the offline demo sounds (no credits; pick Stable Audio in the Edit tab for real sounds)";
  let html = '<div class="st-muted st-small">Describe any sound and ' + esc(engine) + " makes it. Then drag it onto the timeline: it goes straight into the mix.</div>" +
    '<div class="st-kinds">' + KINDS.map(([k, label]) => '<button class="st-kind' + (k === d.kind ? " on" : "") + '" data-kind="' + k + '">' + label + "</button>").join("") + "</div>" +
    '<div class="st-muted st-small">' + esc(kindInfo[2]) + "</div>" +
    '<textarea class="st-c-prompt" rows="3" placeholder="e.g. ' + esc(IDEAS[d.kind][0]) + '">' + esc(d.prompt) + "</textarea>" +
    '<div class="st-ideas">' + IDEAS[d.kind].map((t) => '<button class="st-idea" title="Use this idea">' + esc(t) + "</button>").join("") + "</div>" +
    (d.kind === "voice" ? voiceHtml() : "") +
    (st.notes ? '<label class="st-notes st-muted st-small"><input type="checkbox" class="st-c-notes"' + (st.use_notes ? " checked" : "") +
      "> Add my music notes: <i>" + esc(st.notes) + "</i></label>" : "") +
    '<div class="st-row st-c-opts">' +
    (d.kind === "voice" ? "" : d.kind === "hit"
      ? '<label class="st-muted">Weight <select class="st-c-weight">' + [["heavy", "Heavy (big moves)"], ["medium", "Medium"], ["light", "Light (small moves)"]]
        .map(([v, l]) => '<option value="' + v + '"' + (v === d.weight ? " selected" : "") + ">" + l + "</option>").join("") + "</select></label>"
      : '<label class="st-muted">Length <input class="st-c-seconds" type="number" min="1" max="30" step="0.5" value="' + d.seconds + '"> s</label>' +
        (d.kind === "loop" ? '<span class="st-muted st-small">at ' + Math.round(st.tempo) + " BPM, the song's tempo</span>" : "")) +
    "</div>" +
    '<div class="st-row"><button class="st-btn st-accent st-c-go st-needs-idle">✨ Generate</button>' +
    '<button class="st-btn st-c-go-place st-needs-idle" title="Generate, then put it on the timeline at the playhead">Generate &amp; place at playhead</button></div>';
  html += '<div class="st-sub">Your sounds' + (lib.length ? ' <span class="st-muted">· drag onto the timeline</span>' : "") + "</div>";
  if (!lib.length) html += '<div class="st-muted st-small">Nothing yet. What you generate shows up here, ready to drag into the studio.</div>';
  for (const a of lib) {
    const color = a.kind === "hit" ? soundColor(a.label) : LAYER_COLOR.custom;
    html += '<div class="st-asset" data-id="' + esc(a.id) + '" title="Drag onto the timeline">' +
      '<div class="st-asset-wave" style="--clip:' + color + '">' + waveSvg(a.peaks, color, 0.9) + "</div>" +
      '<div class="st-asset-main"><div class="st-asset-name"><span class="st-grip">⠿</span>' + esc(a.label) + "</div>" +
      '<div class="st-muted st-small">' + esc(a.kind_name) + (a.weight ? " · " + a.weight : "") + " · " + a.seconds.toFixed(1) + " s</div></div>" +
      '<div class="st-asset-btns"><button class="st-btn st-a-play" title="Listen">▶</button>' +
      '<button class="st-btn st-a-add st-needs-idle" title="Put it at the playhead">+</button>' +
      '<button class="st-btn st-a-reuse" title="Put this prompt back in the box">✎</button>' +
      '<button class="st-btn st-danger st-a-del st-needs-idle" title="Remove from your sounds">✕</button></div></div>';
  }
  box.innerHTML = html;

  qa(".st-kind", box).forEach((b) => (b.onclick = () => { d.kind = b.dataset.kind; if (d.kind === "loop" && d.seconds < 4) d.seconds = 8; renderSide(); }));
  const prompt = q(".st-c-prompt", box);
  prompt.oninput = () => (d.prompt = prompt.value);
  prompt.onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); generate(false); } };
  qa(".st-idea", box).forEach((b) => (b.onclick = () => { d.prompt = b.textContent; prompt.value = d.prompt; prompt.focus(); }));
  const w = q(".st-c-weight", box);
  if (w) w.onchange = () => (d.weight = w.value);
  const sec = q(".st-c-seconds", box);
  if (sec) sec.onchange = () => (d.seconds = Math.max(1, Math.min(30, +sec.value || 8)));
  if (d.kind === "voice") bindVoice(box);
  const notes = q(".st-c-notes", box);
  if (notes) notes.onchange = () => send({ op: "use_notes", on: notes.checked }, "Saving…");
  q(".st-c-go", box).onclick = () => generate(false);
  q(".st-c-go-place", box).onclick = () => generate(true);
  qa(".st-asset", box).forEach((n) => {
    const a = lib.find((x) => x.id === n.dataset.id);
    makeDraggable(n, { type: "asset", id: a.id, label: a.label, hit: a.kind === "hit", lead: a.lead, seconds: a.seconds });
    q(".st-a-play", n).onclick = () => audition(a.url);
    q(".st-a-add", n).onclick = () => placeItem({ type: "asset", id: a.id }, currentTime(), "custom");
    q(".st-a-reuse", n).onclick = () => { d.prompt = a.prompt; d.kind = a.kind; if (a.weight) d.weight = a.weight; if (a.kind !== "hit") d.seconds = Math.round(a.seconds * 2) / 2; renderSide(); };
    q(".st-a-del", n).onclick = () => send({ op: "drop_asset", asset: a.id }, "Removing…");
  });
}

function generate(place) {
  const d = S.draft;
  if (!d.prompt.trim()) { setStatus("Describe the sound you want first.", "error"); q(".st-c-prompt").focus(); return; }
  const op = { op: "create", prompt: d.prompt, kind: d.kind, weight: d.weight, seconds: d.seconds };
  if (d.kind === "voice") {
    if (!S.voice.b64) { setStatus("Record or upload your take first.", "error"); return; }
    Object.assign(op, { audio: S.voice.b64, voice_kind: S.voice.kind, follow: S.voice.follow });
  }
  if (place) op.place_at = currentTime();
  const who = S.state.backend === "stability" ? "Stable Audio 3" : "the offline generator";
  send(op, "Asking " + who + " for '" + d.prompt.slice(0, 40) + (d.prompt.length > 40 ? "…" : "") + "'…").then(() => {
    if (S.state && !S.state.error) { d.prompt = ""; renderSide(); }
  });
}

// ------------------------------------------------------------------------------------ voice sketch

function voiceHtml() {
  const v = S.voice, recording = !!S.recorder;
  const kinds = [["auto", "Auto-detect"], ["tune", "A tune"], ["beat", "A beat"]];
  return '<div class="st-voice">' +
    '<div class="st-row">' +
    '<button class="st-btn st-v-rec' + (recording ? " st-rec-on" : "") + '">' + (recording ? "■ Stop" : "● Record") + "</button>" +
    '<button class="st-btn st-v-up" title="Use an audio file instead">Upload…</button>' +
    '<input class="st-v-file" type="file" accept="audio/*" hidden>' +
    (recording ? '<span class="st-muted st-small">Recording… sing, hum, beatbox or tap</span>'
      : v.url ? '<button class="st-btn st-v-play" title="Listen back">▶</button><span class="st-muted st-small">Your take · ' + v.seconds.toFixed(1) + " s</span>"
      : '<span class="st-muted st-small">A few seconds is enough. Up to 30 s.</span>') +
    "</div>" +
    '<div class="st-row"><label class="st-muted">It\'s <select class="st-v-kind">' +
    kinds.map(([k, l]) => '<option value="' + k + '"' + (k === v.kind ? " selected" : "") + ">" + l + "</option>").join("") + "</select></label>" +
    '<label class="st-muted st-v-follow-l">Keep my take <span class="st-small">loose</span>' +
    '<input class="st-v-follow" type="range" min="0" max="1" step="0.05" value="' + v.follow + '"><span class="st-small">tight</span></label></div>' +
    "</div>";
}

function bindVoice(box) {
  const v = S.voice;
  q(".st-v-rec", box).onclick = () => (S.recorder ? S.recorder.stop() : startRecording());
  const file = q(".st-v-file", box);
  q(".st-v-up", box).onclick = () => file.click();
  file.onchange = async () => { if (file.files[0]) await takeAudio(await file.files[0].arrayBuffer()); };
  const play = q(".st-v-play", box);
  if (play) play.onclick = () => audition(v.url);
  q(".st-v-kind", box).onchange = (e) => (v.kind = e.target.value);
  q(".st-v-follow", box).oninput = (e) => (v.follow = +e.target.value);
}

async function startRecording() {
  let stream;
  try {
    // Raw input: echo cancelling and noise suppression would smear beatboxing and soft humming.
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  } catch (e) {
    setStatus("Couldn't open the microphone: " + (e && e.message ? e.message : e) + ". Allow mic access, or upload a file.", "error");
    return;
  }
  const rec = new MediaRecorder(stream), chunks = [];
  rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    S.recorder = null;
    clearTimeout(rec._limit);
    await takeAudio(await new Blob(chunks, { type: rec.mimeType }).arrayBuffer());
  };
  rec.start();
  rec._limit = setTimeout(() => rec.state === "recording" && rec.stop(), 30000);
  S.recorder = rec;
  setStatus("Recording… press Stop when you're done.", "busy");
  renderSide();
}

// Any recording or file -> mono 32 kHz 16-bit WAV (small enough to send, plenty for a sketch).
async function takeAudio(buf) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await ctx.decodeAudioData(buf);
    ctx.close();
    const sr = 32000, seconds = Math.min(decoded.duration, 30);
    const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(seconds * sr)), sr);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);
    src.start();
    const pcm = (await off.startRendering()).getChannelData(0);
    const wav = encodeWav(pcm, sr);
    if (S.voice.url) URL.revokeObjectURL(S.voice.url);
    Object.assign(S.voice, { b64: toBase64(wav), url: URL.createObjectURL(new Blob([wav], { type: "audio/wav" })), seconds });
    setStatus("Got your take (" + seconds.toFixed(1) + " s). Now say what it should become and press Generate.", "ok");
  } catch (e) {
    setStatus("Couldn't read that audio: " + (e && e.message ? e.message : e), "error");
  }
  renderSide();
}

function encodeWav(pcm, sr) {
  const buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
  const str = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data");
  v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, pcm[i])) * 0x7fff, true);
  return buf;
}

function toBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

function renderSounds(box) {
  const sounds = S.state.sounds || [];
  let html = '<div class="st-muted st-small">The hit sounds on the sound-effects lane. Drag one onto the timeline to add another hit.</div>';
  if (!sounds.length) html += '<div class="st-muted">No sound effects yet. Make one in <b>✨ Create</b>.</div>';
  for (const s of sounds) {
    html += '<div class="st-sound" data-sound="' + esc(s.id) + '">' +
      '<div class="st-sound-head"><span class="st-grip" title="Drag onto the timeline">⠿</span><span class="st-chip" style="background:' + soundColor(s.id) + '"></span><b>' + esc(s.id) + "</b>" +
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
    const head = q(".st-sound-head", n);
    makeDraggable(head, { type: "sound", id: s.id, label: s.id, hit: true, lead: 0.02, seconds: 0.5 });
    q(".st-s-play", n).onclick = () => audition(s.url);
    q(".st-s-regen", n).onclick = () => send({ op: "regen_sound", sound: s.id, prompt: q(".st-s-prompt", n).value }, "Generating a new take of '" + s.id + "'…");
    q(".st-s-add", n).onclick = () => send({ op: "add_sound", sound: s.id, hit: currentTime() }, "Adding…");
  });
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
  const ids = selectedIds();
  if (!ids.length) return;
  S.sel.clear();
  send({ op: "delete", ids }, "Deleting…");
}

function splitAtPlayhead() {
  const ids = selectedIds();
  send(ids.length ? { op: "split", time: currentTime(), ids } : { op: "split", time: currentTime() }, "Splitting…");
}

function copySelected() {
  const ids = selectedIds();
  if (ids.length) send({ op: "copy", ids }, "Copying…");
}

function cutSelected() {
  const ids = selectedIds();
  if (!ids.length) return;
  S.sel.clear();
  send({ op: "cut", ids }, "Cutting…");
}

function pasteAt(t) {
  if (S.state.clipboard) send({ op: "paste", time: t }, "Pasting…");
  else setStatus("Nothing to paste: copy or cut clips first.", "error");
}

function muteSelected() {
  const ids = selectedIds();
  if (ids.length) send({ op: "mute", ids }, "Muting…");
}

function selectAll() {
  S.sel = new Set(S.state.clips.map((c) => c.id));
  renderSelection();
}

function nudgeSelected(step) {
  const ids = selectedIds();
  if (!ids.length) return;
  send({ op: "move", clips: ids.map((id) => ({ id, start: clipById(id).start + step })) }, "Moving…");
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
  q(".st-t-split").onclick = () => splitAtPlayhead();
  q(".st-t-copy").onclick = () => copySelected();
  q(".st-t-cut").onclick = () => cutSelected();
  q(".st-t-paste").onclick = () => pasteAt(currentTime());
  q(".st-t-del").onclick = () => deleteSelected();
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
  const k = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
  const has = selectedIds().length > 0;
  if (k === " ") { e.preventDefault(); play(); }
  else if ((k === "delete" || k === "backspace") && has) { e.preventDefault(); deleteSelected(); }
  else if (mod && k === "z") { e.preventDefault(); send({ op: e.shiftKey ? "redo" : "undo" }, "Undoing…"); }
  else if (mod && k === "y") { e.preventDefault(); send({ op: "redo" }, "Redoing…"); }
  else if (mod && k === "d" && S.sel.size === 1) { e.preventDefault(); duplicateAtPlayhead(clipById([...S.sel][0])); }
  else if (mod && k === "c" && has) { e.preventDefault(); copySelected(); }
  else if (mod && k === "x" && has) { e.preventDefault(); cutSelected(); }
  else if (mod && k === "v") { e.preventDefault(); pasteAt(currentTime()); }
  else if (mod && k === "a") { e.preventDefault(); selectAll(); }
  else if (!mod && !e.altKey && k === "s") { e.preventDefault(); splitAtPlayhead(); }
  else if (!mod && !e.altKey && k === "m" && has) { e.preventDefault(); muteSelected(); }
  else if ((k === "arrowleft" || k === "arrowright") && has) {
    e.preventDefault();
    nudgeSelected((e.shiftKey ? beatLength() : 0.01) * (k === "arrowleft" ? -1 : 1));
  }
  else if ((k === "arrowup" || k === "arrowdown") && has) {
    e.preventDefault();
    send({ op: "gain", ids: selectedIds(), delta: k === "arrowup" ? 1 : -1 }, "Changing volume…");
  }
  else if (k === "escape") { hideMenu(); S.sel.clear(); renderSelection(); }
}

if (!element.__stKeys) {
  element.__stKeys = true;
  document.addEventListener("keydown", onKey);
  document.addEventListener("mousedown", (e) => { if (!(e.target.closest && e.target.closest(".st-menu"))) hideMenu(); });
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
