// DanceTrack landing: the black sidebar, the looping dance reel behind the page and the welcome card
// with its CD-player upload. Runs as gr.HTML js_on_load. It only changes the page's look: the CD player
// hands the chosen file to the Edit tab's own video upload, which runs the analysis exactly as before.

if (!window.__dtLanding) {
  window.__dtLanding = true;

  const body = document.body;
  const data = element.querySelector("[data-videos]");
  const videos = data ? JSON.parse(data.dataset.videos || "[]") : [];
  const make = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };

  const ICON_STUDIO =
    '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">' +
    '<path d="M5 4v6M5 14v6M12 4v2M12 10v10M19 4v10M19 18v2"/><circle cx="5" cy="12" r="2"/><circle cx="12" cy="8" r="2"/><circle cx="19" cy="16" r="2"/></svg>';
  const ICON_SPONSOR =
    '<svg viewBox="0 0 24 24" width="21" height="21" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round">' +
    '<path d="M12 2.5c.6 4.6 2.4 6.9 7 7.5-4.6.6-6.4 2.9-7 7.5-.6-4.6-2.4-6.9-7-7.5 4.6-.6 6.4-2.9 7-7.5z"/>' +
    '<path d="M19 15.5c.25 1.9 1 2.75 2.9 3-1.9.25-2.65 1.1-2.9 3-.25-1.9-1-2.75-2.9-3 1.9-.25 2.65-1.1 2.9-3z"/></svg>';

  const side = make(
    '<aside class="dt-side">' +
      '<a class="dt-logo" href="#" aria-label="dance jockey, home" title="Home"><span>d</span><em>j</em></a>' +
      '<nav class="dt-nav">' +
        '<a class="dt-nav-btn dt-nav-studio" href="#" aria-label="Open the studio" title="Studio">' + ICON_STUDIO + "</a>" +
        '<a class="dt-nav-btn" href="https://stability.ai" target="_blank" rel="noopener" aria-label="Stability AI, our sponsor" title="Stability AI">' + ICON_SPONSOR + "</a>" +
      "</nav>" +
      '<span class="dt-side-rule"></span>' +
    "</aside>"
  );

  const bg = make('<div class="dt-bg" aria-hidden="true"><video class="dt-bg-video" muted autoplay playsinline preload="auto"></video><div class="dt-bg-shade"></div></div>');

  const landing = make(
    '<section class="dt-landing">' +
      '<div class="dt-card">' +
        '<button class="dt-player" type="button" aria-label="Upload a dance video">' +
          '<span class="dt-pill">Load a video</span>' +
          '<span class="dt-deck">' +
            '<span class="dt-disc"><span class="dt-disc-label"></span><span class="dt-disc-hole"></span></span>' +
            '<span class="dt-arm"><span class="dt-arm-head"></span></span>' +
          "</span>" +
          '<span class="dt-player-hint">Drop a video<br>or click to choose</span>' +
        "</button>" +
        '<div class="dt-card-foot">' +
          '<div class="dt-titles"><h1 class="dt-title">dance<br>jockey</h1><p class="dt-sub">a new type of DJ</p></div>' +
          '<p class="dt-desc">Show mixes for dance, in minutes • Every hit scored in the song’s key and tempo • Stems, kit and MIDI straight into your DAW</p>' +
        "</div>" +
      "</div>" +
    "</section>"
  );

  body.append(bg, side, landing);
  body.classList.add("dt-ready");

  // The reel: every clip in turn, round and round.
  const video = bg.querySelector("video");
  let clip = 0;
  const playNext = () => {
    if (!videos.length) return;
    video.src = videos[clip % videos.length];
    clip += 1;
    video.play().catch(() => {});
  };
  video.addEventListener("ended", playNext);
  video.addEventListener("error", () => setTimeout(playNext, 400));
  playNext();

  const card = landing.querySelector(".dt-card");
  const player = landing.querySelector(".dt-player");
  const pill = landing.querySelector(".dt-pill");
  const fileInput = () => document.querySelector("#dt-video-in input[type=file]");

  let entering = 0;
  const enter = (delay) => {
    clearTimeout(entering);
    entering = setTimeout(() => {
      body.classList.add("dt-entered");
      body.classList.remove("dt-loading");
      window.scrollTo({ top: 0 });
      setTimeout(() => { if (body.classList.contains("dt-entered")) video.pause(); }, 900);
    }, delay);
  };
  const home = () => {
    clearTimeout(entering);
    body.classList.remove("dt-entered", "dt-loading");
    pill.textContent = "Load a video";
    video.play().catch(() => {});
  };
  const showTab = (name) => {
    const tab = [...document.querySelectorAll('button[role="tab"]')].find((b) => b.textContent.trim() === name);
    if (tab) tab.click();
  };

  // A file picked through the Edit tab's upload (from the CD player or not) starts the way in.
  document.addEventListener("change", (e) => {
    const t = e.target;
    if (!t || !t.closest || !t.closest("#dt-video-in") || !(t.files && t.files.length)) return;
    if (body.classList.contains("dt-entered")) return;
    body.classList.add("dt-loading");
    pill.textContent = "Reading the moves…";
    enter(1100);
  }, true);

  player.addEventListener("click", () => {
    const input = fileInput();
    if (input) input.click();
    else { showTab("Edit"); enter(0); }
  });

  // Dropping a video on the card hands it to the same upload.
  let depth = 0;
  landing.addEventListener("dragenter", (e) => { e.preventDefault(); depth += 1; card.classList.add("dt-drag"); });
  landing.addEventListener("dragover", (e) => e.preventDefault());
  landing.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) card.classList.remove("dt-drag"); });
  landing.addEventListener("drop", (e) => {
    e.preventDefault();
    depth = 0;
    card.classList.remove("dt-drag");
    const file = e.dataTransfer && e.dataTransfer.files[0];
    const input = fileInput();
    if (!file || !input) return;
    const dt = new DataTransfer();
    dt.items.add(file);
    input.files = dt.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });

  side.querySelector(".dt-logo").addEventListener("click", (e) => { e.preventDefault(); showTab("Edit"); home(); });
  // "Want an encore?" on the drop comes back here, to load another video.
  window.__dtHome = () => { showTab("Edit"); home(); };
  side.querySelector(".dt-nav-studio").addEventListener("click", (e) => { e.preventDefault(); showTab("Studio"); enter(0); });
}
