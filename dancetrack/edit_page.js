// dance jockey: the Edit page. Runs as gr.HTML js_on_load on the brand header.
// It only changes how the page looks and is handled: every prop drives the same Gradio input as before
// (the dart board moves the hit-sensitivity slider, the laptop strip writes the "parts to edit" text),
// so the values and events that reach Python don't change.

if (!window.__djEdit) {
  window.__djEdit = true;

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const whenReady = (sel, fn) => {
    const found = $(sel);
    if (found) return fn(found);
    const obs = new MutationObserver(() => { const el = $(sel); if (el) { obs.disconnect(); fn(el); } });
    obs.observe(document.body, { childList: true, subtree: true });
  };

  // ---------- reels: one section per screen, snapping, sliding in ----------
  const root = document.documentElement;
  const sections = () => $$(".dj-section").filter((s) => s.offsetParent !== null);
  const updateSnap = () => {
    const on = document.body.classList.contains("dt-entered") && sections().length > 0;
    root.classList.toggle("dj-snap", on);
  };
  setInterval(updateSnap, 400);

  const io = new IntersectionObserver((entries) => {
    for (const e of entries) e.target.classList.toggle("dj-in", e.isIntersecting);
  }, { rootMargin: "-38% 0px -38% 0px" });
  const watched = new WeakSet();
  const watchSections = () => $$(".dj-section").forEach((s) => { if (!watched.has(s)) { watched.add(s); io.observe(s); } });
  watchSections();
  new MutationObserver(watchSections).observe(document.body, { childList: true, subtree: true });

  const go = (dir) => {
    const list = sections();
    const tops = list.map((s) => s.getBoundingClientRect().top);
    let target;
    if (dir > 0) target = list[tops.findIndex((t) => t > 40)];
    else { const i = tops.map((t) => t < -40).lastIndexOf(true); target = list[i]; }
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  document.addEventListener("click", (e) => {
    if (e.target.closest(".dj-reel-up")) go(-1);
    else if (e.target.closest(".dj-reel-down")) go(1);
  });

  // ---------- props: hover reveals the input; a tap or focus keeps it open ----------
  document.addEventListener("click", (e) => {
    const art = e.target.closest(".dj-widget .dj-art");
    const widget = e.target.closest(".dj-widget");
    $$(".dj-widget.dj-open").forEach((w) => { if (w !== widget) w.classList.remove("dj-open"); });
    if (art && widget) widget.classList.toggle("dj-open");
  });
  document.addEventListener("focusin", (e) => {
    const widget = e.target.closest && e.target.closest(".dj-widget");
    if (widget) widget.classList.add("dj-open");
  });
  document.addEventListener("focusout", (e) => {
    const widget = e.target.closest && e.target.closest(".dj-widget");
    if (widget && !widget.contains(e.relatedTarget)) setTimeout(() => {
      if (!widget.contains(document.activeElement) && !widget.matches(":hover")) widget.classList.remove("dj-open");
    }, 150);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") $$(".dj-widget.dj-open").forEach((w) => w.classList.remove("dj-open"));
  });

  // ---------- hit sensitivity: a dart board, bullseye 1, outside 0 ----------
  whenReady(".dj-target", (board) => {
    const R = 92, STEP = 0.05;
    const svg = $("svg", board);
    const dart = $(".dj-dart", board);
    const readout = $(".dj-target-val");
    const range = () => $("#dj-sens input[type=range]");
    let value = 0.5, angle = -Math.PI / 4, dragging = false, keyTimer = 0;

    const show = (v) => {
      value = Math.round(clamp(v, 0, 1) / STEP) * STEP;
      const r = (1 - value) * R;
      dart.setAttribute("transform", `translate(${(Math.cos(angle) * r).toFixed(1)} ${(Math.sin(angle) * r).toFixed(1)})`);
      if (readout) readout.textContent = value.toFixed(2);
      board.setAttribute("aria-valuenow", value.toFixed(2));
      board.setAttribute("aria-valuetext", value.toFixed(2) + (value > 0.75 ? ", near the bullseye" : value < 0.25 ? ", outer rings" : ""));
    };
    // Same as dragging the old slider: set it, then let go (its "release" re-runs the analysis).
    const commit = () => {
      const input = range();
      if (!input || Math.abs(parseFloat(input.value) - value) < 1e-6) return;
      input.value = String(value);
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new PointerEvent("pointerup", { bubbles: true }));
    };
    const fromPointer = (e) => {
      const box = svg.getBoundingClientRect();
      const x = ((e.clientX - box.left) / box.width) * 200 - 100;
      const y = ((e.clientY - box.top) / box.height) * 200 - 100;
      const d = Math.hypot(x, y);
      if (d > 1) angle = Math.atan2(y, x);
      show(1 - d / R);
    };
    board.addEventListener("pointerdown", (e) => { dragging = true; board.setPointerCapture(e.pointerId); fromPointer(e); });
    board.addEventListener("pointermove", (e) => { if (dragging) fromPointer(e); });
    const end = () => { if (dragging) { dragging = false; board.classList.add("dj-hit"); setTimeout(() => board.classList.remove("dj-hit"), 300); commit(); } };
    board.addEventListener("pointerup", end);
    board.addEventListener("pointercancel", end);
    board.addEventListener("keydown", (e) => {
      const d = { ArrowUp: STEP, ArrowRight: STEP, ArrowDown: -STEP, ArrowLeft: -STEP, Home: -1, End: 1 }[e.key];
      if (d === undefined) return;
      e.preventDefault();
      show(e.key === "Home" ? 0 : e.key === "End" ? 1 : value + d);
      clearTimeout(keyTimer);
      keyTimer = setTimeout(commit, 450);
    });
    // Follow the slider (its starting value, or any change made elsewhere).
    setInterval(() => {
      const input = range();
      if (!input || dragging || document.activeElement === board) return;
      const v = parseFloat(input.value);
      if (!Number.isNaN(v) && Math.abs(v - value) > 1e-6) show(v);
    }, 500);
    show(0.5);
  });

  // ---------- parts to edit: a strip on the laptop instead of typing times ----------
  whenReady(".dj-cut", (cut) => {
    const track = $(".dj-cut-track", cut);
    const head = $(".dj-cut-head", cut);
    const endLabel = $(".dj-cut-end", cut);
    const list = $(".dj-app-list");
    const addBtn = $(".dj-cut-add");
    const box = () => $("#dj-parts textarea, #dj-parts input");
    const video = () => $("#dt-video-in video");
    const MIN = 0.5;
    let duration = 0, parts = [], drag = null, lastText = null, keyTimer = 0;

    const fmt = (t) => {
      t = Math.round(t * 10) / 10;
      const m = Math.floor(t / 60), s = t - m * 60;
      const ss = Number.isInteger(s) ? String(s).padStart(2, "0") : s.toFixed(1).padStart(4, "0");
      return m + ":" + ss;
    };
    const parseTime = (txt) => txt.trim().split(":").reduce((acc, p) => acc * 60 + parseFloat(p), 0);
    const parse = (text) => {
      const out = [];
      for (const item of (text || "").split(/[,;\n]+/)) {
        const m = item.match(/^\s*([\d:.]+)\s*(?:-|–|—|to)\s*([\d:.]+)\s*$/i);
        if (!m) continue;
        const s = parseTime(m[1]), e = parseTime(m[2]);
        if (Number.isFinite(s) && Number.isFinite(e) && e > s) out.push({ s, e });
      }
      return out;
    };
    const tidy = (list) => {
      const sorted = list.map((p) => ({ s: clamp(Math.min(p.s, p.e), 0, duration || 1e9), e: clamp(Math.max(p.s, p.e), 0, duration || 1e9) }))
        .filter((p) => p.e - p.s >= MIN - 1e-9).sort((a, b) => a.s - b.s);
      const merged = [];
      for (const p of sorted) {
        const last = merged[merged.length - 1];
        if (last && p.s <= last.e) last.e = Math.max(last.e, p.e);
        else merged.push({ ...p });
      }
      return merged;
    };
    const text = () => parts.map((p) => fmt(p.s) + "-" + fmt(p.e)).join(", ");

    // Write the times into the "parts to edit" box, as if typed, and leave it (its blur updates the plan).
    const commit = () => {
      parts = tidy(parts);
      render();
      const el = box();
      if (!el) return;
      const t = text();
      lastText = t;
      if (el.value === t) return;
      el.value = t;
      el.dispatchEvent(new Event("input", { bubbles: true }));
      el.dispatchEvent(new Event("blur"));
    };

    const pct = (t) => (duration ? (t / duration) * 100 : 0);
    const render = () => {
      $$(".dj-cut-part", track).forEach((n) => n.remove());
      cut.classList.toggle("dj-cut-ready", duration > 0);
      cut.classList.toggle("dj-cut-empty", parts.length === 0);
      endLabel.textContent = duration ? fmt(duration) : "--:--";
      parts.forEach((p, i) => {
        const el = document.createElement("div");
        el.className = "dj-cut-part";
        el.dataset.i = i;
        el.tabIndex = 0;
        el.setAttribute("role", "group");
        el.setAttribute("aria-label", `Part ${i + 1}, ${fmt(p.s)} to ${fmt(p.e)}. Arrow keys move it, Delete removes it.`);
        el.style.left = pct(p.s) + "%";
        el.style.width = pct(p.e - p.s) + "%";
        el.innerHTML =
          `<span class="dj-cut-h dj-cut-l" data-edge="s" tabindex="0" role="slider" aria-label="Start of part ${i + 1}" aria-valuemin="0" aria-valuemax="${duration.toFixed(1)}" aria-valuenow="${p.s.toFixed(1)}" aria-valuetext="${fmt(p.s)}"></span>` +
          `<span class="dj-cut-h dj-cut-r" data-edge="e" tabindex="0" role="slider" aria-label="End of part ${i + 1}" aria-valuemin="0" aria-valuemax="${duration.toFixed(1)}" aria-valuenow="${p.e.toFixed(1)}" aria-valuetext="${fmt(p.e)}"></span>` +
          `<span class="dj-cut-time">${fmt(p.s)}–${fmt(p.e)}</span>` +
          `<button type="button" class="dj-cut-x" aria-label="Remove part ${i + 1}">×</button>`;
        track.appendChild(el);
      });
      if (list) list.textContent = parts.length ? parts.map((p) => fmt(p.s) + " – " + fmt(p.e)).join("  ·  ") : "Whole video";
    };

    const timeAt = (clientX) => {
      const r = track.getBoundingClientRect();
      return Math.round(clamp((clientX - r.left) / r.width, 0, 1) * duration * 10) / 10;
    };
    track.addEventListener("pointerdown", (e) => {
      if (!duration || e.button > 0 || e.target.closest(".dj-cut-x")) return;
      const partEl = e.target.closest(".dj-cut-part");
      const t = timeAt(e.clientX);
      track.setPointerCapture(e.pointerId);
      if (partEl) {
        const i = +partEl.dataset.i;
        const edge = e.target.dataset.edge;
        drag = edge ? { mode: "edge", i, edge } : { mode: "move", i, from: t, s: parts[i].s, e: parts[i].e };
      } else {
        parts.push({ s: t, e: t });
        drag = { mode: "new", i: parts.length - 1, from: t };
      }
      e.preventDefault();
    });
    track.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const t = timeAt(e.clientX);
      const p = parts[drag.i];
      if (drag.mode === "new") { p.s = Math.min(drag.from, t); p.e = Math.max(drag.from, t); }
      else if (drag.mode === "edge") p[drag.edge] = t;
      else {
        const len = drag.e - drag.s;
        p.s = clamp(drag.s + (t - drag.from), 0, duration - len);
        p.e = p.s + len;
      }
      const el = track.querySelector(`.dj-cut-part[data-i="${drag.i}"]`);
      if (el) {
        const s = Math.min(p.s, p.e), en = Math.max(p.s, p.e);
        el.style.left = pct(s) + "%"; el.style.width = pct(en - s) + "%";
        const lbl = el.querySelector(".dj-cut-time"); if (lbl) lbl.textContent = fmt(s) + "–" + fmt(en);
      } else render();
    });
    const endDrag = () => {
      if (!drag) return;
      const p = parts[drag.i];
      if (drag.mode === "new" && Math.abs(p.e - p.s) < MIN) { // a click: mark a few seconds from there
        p.s = Math.min(p.s, Math.max(0, duration - 4)); p.e = Math.min(duration, p.s + 4);
      }
      drag = null;
      commit();
    };
    track.addEventListener("pointerup", endDrag);
    track.addEventListener("pointercancel", endDrag);
    track.addEventListener("click", (e) => {
      const x = e.target.closest(".dj-cut-x");
      if (!x) return;
      parts.splice(+x.parentElement.dataset.i, 1);
      commit();
    });
    track.addEventListener("keydown", (e) => {
      const partEl = e.target.closest(".dj-cut-part");
      if (!partEl) return;
      const i = +partEl.dataset.i, p = parts[i], edge = e.target.dataset.edge;
      const step = e.shiftKey ? 2 : 0.5;
      if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); parts.splice(i, 1); commit(); return; }
      const d = { ArrowRight: step, ArrowUp: step, ArrowLeft: -step, ArrowDown: -step }[e.key];
      if (d === undefined) return;
      e.preventDefault();
      if (edge) p[edge] = clamp(p[edge] + d, 0, duration);
      else { const len = p.e - p.s; p.s = clamp(p.s + d, 0, duration - len); p.e = p.s + len; }
      const focusSel = edge ? `.dj-cut-${edge === "s" ? "l" : "r"}` : null;
      render();
      const again = track.querySelector(`.dj-cut-part[data-i="${i}"]`);
      if (again) (focusSel ? again.querySelector(focusSel) : again).focus();
      clearTimeout(keyTimer);
      keyTimer = setTimeout(commit, 500);
    });
    addBtn && addBtn.addEventListener("click", () => {
      if (!duration) return;
      const v = video();
      const start = Math.min(v ? v.currentTime || 0 : 0, Math.max(0, duration - 4));
      parts.push({ s: Math.round(start * 10) / 10, e: Math.min(duration, Math.round(start * 10) / 10 + 4) });
      commit();
    });

    // Keep up with the video (its length, the playhead) and with the box (typed times, "Edit whole video").
    setInterval(() => {
      const v = video();
      const d = v && Number.isFinite(v.duration) ? v.duration : 0;
      if (Math.abs(d - duration) > 0.05) { duration = d; lastText = null; if (!d) parts = []; render(); }
      if (head) {
        head.style.left = duration && v ? pct(v.currentTime || 0) + "%" : "0%";
        head.style.opacity = duration ? 1 : 0;
      }
      const el = box();
      if (el && !drag && el.value !== lastText && document.activeElement !== el) {
        lastText = el.value;
        parts = duration ? tidy(parse(el.value)) : parse(el.value);
        render();
      }
    }, 250);
    render();
  });
}
