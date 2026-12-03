/* Musy web UI: upload -> job progress -> synced notation/tab player. No build step. */
(() => {
  "use strict";

  const AT_CDN = "https://cdn.jsdelivr.net/npm/@coderline/alphatab@1.9.0/dist/";
  const TICKS = 960; // alphaTab ticks per quarter note
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];

  const state = {
    config: null, file: null, jobId: null, result: null, grid: null,
    api: null, scoreReady: false, source: "stems", audios: {}, playing: false,
    synthTime: 0, peaks: null, zoom: 1, raf: 0, lastChord: -1,
  };

  /* ------------------------------------------------------------------ utils */
  const fmt = (t) => {
    if (!isFinite(t) || t < 0) t = 0;
    const m = Math.floor(t / 60), s = Math.floor(t % 60);
    return `${m}:${String(s).padStart(2, "0")}`;
  };
  const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : 0.5; };
  const fileUrl = (name) => `api/jobs/${state.jobId}/files/${encodeURIComponent(name)}`;
  let toastTimer = 0;
  function toast(msg) {
    const el = $("#toast"); el.textContent = msg; el.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => (el.hidden = true), 2600);
  }
  function show(view) {
    for (const v of ["upload", "progress", "result"]) $(`#view-${v}`).hidden = v !== view;
    $("#player").hidden = view !== "result";
    document.body.classList.toggle("has-player", view === "result");
    window.scrollTo({ top: 0 });
  }
  function segInit(el, onChange) {
    el.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]"); if (!b) return;
      for (const x of el.querySelectorAll("button")) x.setAttribute("aria-checked", String(x === b));
      onChange && onChange(b.dataset.v);
    });
  }
  const segValue = (el) => el.querySelector('[aria-checked="true"]').dataset.v;
  function segSet(el, v) { for (const x of el.querySelectorAll("button")) x.setAttribute("aria-checked", String(x.dataset.v === v)); }

  /* ------------------------------------------------------------------ beat grid (mirrors musy.tab.Grid) */
  function makeGrid(beats, phase) {
    const b = beats.length >= 2 ? beats : [0, 0.5];
    const period = median(b.slice(1).map((x, i) => x - b[i]));
    const n = b.length;
    function rawBeat(t) {
      if (t <= b[0]) return (t - b[0]) / period;
      if (t >= b[n - 1]) return n - 1 + (t - b[n - 1]) / period;
      let lo = 0, hi = n - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (b[mid] <= t) lo = mid; else hi = mid; }
      return lo + (t - b[lo]) / (b[hi] - b[lo]);
    }
    function rawTime(x) {
      if (x <= 0) return b[0] + x * period;
      if (x >= n - 1) return b[n - 1] + (x - (n - 1)) * period;
      const i = Math.floor(x); return b[i] + (x - i) * (b[i + 1] - b[i]);
    }
    return { toBeat: (t) => rawBeat(t) - phase, toTime: (x) => rawTime(x + phase), period };
  }
  const tickFromTime = (t) => {
    const r = state.result; return Math.max(0, (state.grid.toBeat(t) - r.first_bar * r.beats_per_bar) * TICKS);
  };
  const timeFromTick = (tick) => {
    const r = state.result; return state.grid.toTime(tick / TICKS + r.first_bar * r.beats_per_bar);
  };

  /* ------------------------------------------------------------------ upload view */
  async function loadConfig() {
    try {
      state.config = await (await fetch("api/config")).json();
    } catch { state.config = { tunings: ["standard"], gpu: false, stages: [], example: false }; }
    const sel = $("#tuning");
    const pretty = { standard: "Standard (EADGBE)", "drop-d": "Drop D", "half-down": "Half step down",
      "full-down": "Whole step down", "drop-c": "Drop C", dadgad: "DADGAD", "open-g": "Open G", "open-d": "Open D" };
    sel.innerHTML = state.config.tunings.map((t) => `<option value="${t}">${pretty[t] || t}</option>`).join("");
    $("#demo").hidden = !state.config.example;
    const hw = $("#hw"); hw.hidden = false;
    hw.textContent = state.config.gpu ? "GPU" : "CPU";
    hw.classList.toggle("gpu", !!state.config.gpu);
    hw.title = state.config.gpu ? "Running on a GPU: separation is fast" : "Running on CPU (no GPU): processing is much slower";
    if (!state.config.gpu) segSet($("#quality"), "fast");  // Best on CPU can take most of an hour
    updateSpeedNote();
  }
  // seconds of processing per second of audio for this machine and quality
  function speedFactor(q) {
    const c = state.config || {}; const sp = c.speed;
    if (!sp) return null;
    if (c.gpu) return sp.gpu[q];
    // free Colab's "2 CPUs" share one core: a real run there was ~5.5x slower than 4 cores
    const cpus = c.cpus || 2;
    return sp.cpu4[q] * (cpus <= 2 ? 5.5 : Math.max(1, 4 / cpus));
  }
  const fmtMin = (sec) => sec < 90 ? `${Math.max(1, Math.round(sec / 10) * 10)} s` : `${Math.round(sec / 60)} min`;
  function updateSpeedNote() {
    const q = $("#nosep").checked ? "none" : segValue($("#quality"));
    const gpu = state.config && state.config.gpu;
    const what = { best: "Best: two-model separation, the cleanest guitar.",
      fast: "Fast: one-model separation, about 3× quicker, a little more bleed from other instruments.",
      none: "No separation: for recordings of guitar alone." }[q];
    let est = "";
    const f = speedFactor(q);
    const len = Math.min(+$("#duration").value || state.fileDuration || 0, (state.fileDuration || Infinity) - (+$("#start").value || 0));
    if (f && len > 0) est = ` Estimated time for this song: about ${fmtMin(f * len + 15)}.`;
    else if (f) est = ` About ${fmtMin(f * 60)} per minute of audio.`;
    const cpuWarn = !gpu ? " No GPU here: " + (q === "best" ? "Best will be slow and the session may time out on Colab." : "Fast is recommended.") : "";
    $("#speed-note").textContent = what + est + cpuWarn;
    $("#speed-note").classList.toggle("warn", !gpu && q === "best");
  }

  function setFile(f) {
    state.file = f;
    state.fileDuration = 0;
    const drop = $("#drop");
    drop.classList.toggle("has-file", !!f);
    $("#drop-title").textContent = f ? f.name : "Drop an audio file here";
    $("#drop-sub").textContent = f ? `${(f.size / 1048576).toFixed(1)} MB · click to change` : "or click to browse · MP3, WAV, M4A, FLAC";
    if (f) {
      $("#url").value = "";
      // read the duration locally (no upload) for the time estimate
      const probe = new Audio(); const url = URL.createObjectURL(f);
      probe.preload = "metadata"; probe.src = url;
      probe.addEventListener("loadedmetadata", () => {
        state.fileDuration = isFinite(probe.duration) ? probe.duration : 0;
        $("#drop-sub").textContent = `${fmt(state.fileDuration)} · ${(f.size / 1048576).toFixed(1)} MB · click to change`;
        URL.revokeObjectURL(url); updateSpeedNote();
      }, { once: true });
    }
    updateSpeedNote();
  }
  function initUpload() {
    const drop = $("#drop"), input = $("#file");
    input.addEventListener("change", () => input.files[0] && setFile(input.files[0]));
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); });
    for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); });
    drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) setFile(f); });
    $("#url").addEventListener("input", () => { if ($("#url").value.trim()) setFile(null); });
    segInit($("#quality"), updateSpeedNote);
    for (const id of ["#nosep", "#duration", "#start"]) $(id).addEventListener("input", updateSpeedNote);
    $(".stepper").addEventListener("click", (e) => {
      const d = +((e.target.closest("button") || {}).dataset || {}).d || 0;
      const o = $("#capo"); o.value = Math.max(0, Math.min(12, +o.value + d)); o.textContent = o.value;
    });
    $("#form").addEventListener("submit", (e) => { e.preventDefault(); submit(false); });
    $("#demo").addEventListener("click", () => submit(true));
  }

  async function submit(example) {
    const err = $("#form-error"); err.hidden = true;
    const url = $("#url").value.trim();
    if (!example && !state.file && !url) { err.textContent = "Choose an audio file or paste a link first."; err.hidden = false; return; }
    const fd = new FormData();
    if (example) fd.append("example", "true");
    else if (state.file) fd.append("file", state.file);
    else fd.append("url", url);
    fd.append("separation", $("#nosep").checked ? "none" : segValue($("#quality")));
    fd.append("tuning", $("#tuning").value);
    fd.append("capo", $("#capo").textContent);
    fd.append("start", $("#start").value || "0");
    fd.append("duration", $("#duration").value || "0");
    fd.append("subdivisions", $("#grid").value);
    const go = $("#go"); go.disabled = true; go.lastChild.textContent = " Uploading…";
    try {
      const res = await fetch("api/jobs", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `Upload failed (${res.status})`);
      startJob(data.id, example ? "Demo song" : (state.file ? state.file.name.replace(/\.[^.]+$/, "") : url));
    } catch (e) {
      err.textContent = e.message; err.hidden = false;
    } finally { go.disabled = false; go.lastChild.textContent = " Generate tab"; }
  }

  /* ------------------------------------------------------------------ progress view */
  let pollTimer = 0, tickTimer = 0;
  function startJob(id, name) {
    state.jobId = id;
    history.replaceState(null, "", `#job=${id}`);
    $("#p-title").textContent = name || "Your song";
    const stages = (state.config && state.config.stages) || [];
    $("#stages").innerHTML = stages.map((s) => `<li data-id="${s.id}">${s.label}</li>`).join("");
    setProgress(0);
    show("progress");
    poll();
  }
  function setProgress(p) {
    const c = 2 * Math.PI * 52;
    $("#ring").style.strokeDasharray = c;
    $("#ring").style.strokeDashoffset = c * (1 - p);
    $("#p-pct").textContent = Math.round(p * 100);
  }
  async function poll() {
    clearTimeout(pollTimer);
    let job;
    try {
      const res = await fetch(`api/jobs/${state.jobId}`);
      if (res.status === 404) { history.replaceState(null, "", "#"); show("upload"); toast("That result has expired."); return; }
      job = await res.json();
    } catch { pollTimer = setTimeout(poll, 2000); return; }
    if (job.name && job.name.startsWith("upload")) job.name = $("#p-title").textContent;
    $("#p-queue").textContent = job.status === "queued" ? `Queued · position ${job.queue_position || 1}` : "Working on";
    setProgress(job.progress || 0);
    const ids = $$("#stages li").map((li) => li.dataset.id);
    const cur = ids.indexOf(job.stage);
    $$("#stages li").forEach((li, i) => {
      li.className = job.status === "done" || i < cur ? "done" : i === cur && job.status === "running" ? "active" : "";
    });
    // remaining time from the actual pace so far (shown once there's enough progress to judge)
    let hint = job.stage === "separate" ? "separation is the slow part" : job.label || "";
    if (job.status === "running" && job.progress > 0.06 && job.elapsed > 10) {
      const left = job.elapsed * (1 - job.progress) / job.progress;
      hint = `about ${fmtMin(left)} left`;
    }
    $("#p-hint").textContent = hint;
    clearInterval(tickTimer);
    let el = job.elapsed || 0; $("#p-elapsed").textContent = fmt(el);
    if (job.status === "running") tickTimer = setInterval(() => ($("#p-elapsed").textContent = fmt(++el)), 1000);
    if (job.status === "done") { clearInterval(tickTimer); showResult(job.result); return; }
    if (job.status === "error") {
      clearInterval(tickTimer); history.replaceState(null, "", "#"); show("upload");
      const err = $("#form-error"); err.textContent = job.error || "Something went wrong."; err.hidden = false; return;
    }
    pollTimer = setTimeout(poll, 1000);
  }
  $("#p-cancel").addEventListener("click", () => {
    clearTimeout(pollTimer); clearInterval(tickTimer); history.replaceState(null, "", "#"); show("upload");
  });

  /* ------------------------------------------------------------------ result view */
  function showResult(r) {
    stopAll();
    state.result = r;
    state.grid = makeGrid(r.beats, r.downbeat_phase);
    $("#r-title").textContent = r.title;
    const cents = r.tuning_cents || 0;
    const chips = [`♩ ${Math.round(r.tempo)} BPM`, `${r.beats_per_bar}/4`, r.tuning.join(" "),
      r.capo ? `Capo ${r.capo}` : null, `${r.n_notes} notes`,
      Math.abs(cents) > 15 ? `Recording ${cents > 0 ? "+" : ""}${Math.round(cents)} cents off A440 (corrected)` : null,
      { best: "Best separation", fast: "Fast separation", none: "No separation" }[r.separation]].filter(Boolean);
    $("#r-chips").innerHTML = chips.map((c) => `<span class="pill">${c}</span>`).join("");
    buildDownloads(r);
    buildChordLane(r);
    $("#t-dur").textContent = fmt(r.duration);
    buildLegend(r.technique_counts || {});
    segSet($("#position"), r.position || "auto");
    show("result");
    buildMixer(r);
    setSource("stems");
    renderScore(r.alphatex);
    loadWave();
    fetch(fileUrl("tab.txt")).then((x) => x.text()).then((t) => ($("#tab-text").textContent = t)).catch(() => {});
  }

  function buildLegend(counts) {
    const items = [
      ["muted", "x", "muted strum", "Strings damped by the fretting hand: a percussive 'chk' (funk scratch)"],
      ["bends", "b", "bend", "Push the string to raise the pitch; the arrow shows how far (½, full…)"],
      ["vibrato", "~", "vibrato", "Shake the string to wobble the pitch"],
      ["slides", "/", "slide", "Slide the finger along the string to the next fret"],
      ["hammer_pull", "h p", "hammer-on / pull-off", "Sound the next note with the fretting hand only, no new pick"],
    ];
    const shown = items.filter(([k]) => counts[k] > 0);
    const el = $("#legend");
    el.hidden = shown.length === 0;
    el.innerHTML = '<span class="opt-label">Techniques found</span>' + shown.map(([k, sym, name, tip]) =>
      `<span class="tech" title="${tip}"><b>${sym}</b> ${counts[k]} ${name}${counts[k] > 1 && !name.includes("/") ? "s" : ""}</span>`).join("");
  }

  function buildDownloads(r) {
    const has = (f) => r.files.includes(f);
    const items = [
      ["gp", "Guitar Pro (.gp)", "Open in Guitar Pro, TuxGuitar, MuseScore"],
      ["print", "Print / PDF", "Notation and tab, ready to print"],
      has("guitar.mid") && ["guitar.mid", "MIDI (.mid)", "Transcribed notes"],
      has("tab.txt") && ["tab.txt", "Text tab (.txt)", "Plain ASCII tab with chords"],
      (r.tracks || []).length > 1 && ["@stems.zip", "All stems (.zip of WAVs)", "Every separated instrument, full quality"],
      ...(r.tracks || []).filter((t) => t.id !== "click").map((t) => [t.wav, `${t.label} (.wav)`, "Separated stem"]),
    ].filter(Boolean);
    const href = (k) => k.startsWith("@") ? `api/jobs/${state.jobId}/${k.slice(1)}` : fileUrl(k);
    $("#dl-menu").innerHTML = items.map(([k, t, s]) => (k === "gp" || k === "print")
      ? `<button type="button" data-act="${k}">${t}<small>${s}</small></button>`
      : `<a href="${href(k)}" download>${t}<small>${s}</small></a>`).join("");
  }
  $("#dl-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    const m = $("#dl-menu"); m.hidden = !m.hidden; $("#dl-btn").setAttribute("aria-expanded", String(!m.hidden));
  });
  document.addEventListener("click", () => { $("#dl-menu").hidden = true; $("#dl-btn").setAttribute("aria-expanded", "false"); });
  $("#dl-menu").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-act]"); if (!b || !state.api || !state.api.score) return;
    if (b.dataset.act === "print") { state.api.print(); return; }
    try {
      const data = new alphaTab.exporter.Gp7Exporter().export(state.api.score, state.api.settings);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([data], { type: "application/octet-stream" }));
      a.download = `${state.result.title}.gp`; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    } catch (err) { toast("Guitar Pro export failed: " + err.message); }
  });
  $("#new-btn").addEventListener("click", () => { stopAll(); history.replaceState(null, "", "#"); setFile(null); show("upload"); });
  $("#copy-tab").addEventListener("click", async (e) => {
    e.preventDefault();
    try { await navigator.clipboard.writeText($("#tab-text").textContent); toast("Tab copied"); } catch { toast("Copy failed"); }
  });

  /* chord lane */
  function buildChordLane(r) {
    const lane = $("#chord-lane"); const dur = r.duration || 1;
    const chords = r.chords.filter((c) => c.label !== "N");
    lane.innerHTML = chords.map((c, i) =>
      `<div class="chord-seg" data-i="${i}" data-t="${c.start}" style="left:${(c.start / dur) * 100}%;width:${((c.end - c.start) / dur) * 100}%" title="${c.label} · ${fmt(c.start)}">${c.label}</div>`
    ).join("") + '<div class="lane-head-line" id="lane-head"></div>';
    state.chords = chords;
    state.lastChord = -1;
    $(".chord-card").hidden = chords.length === 0;
    requestAnimationFrame(fitChordLabels);
  }
  function fitChordLabels() {
    // hide names that don't fit their segment (they stay in the tooltip and the "now" chord)
    for (const seg of $$(".chord-seg")) seg.classList.toggle("tight", seg.clientWidth < seg.textContent.length * 7 + 8);
  }
  window.addEventListener("resize", () => requestAnimationFrame(fitChordLabels));
  $("#chord-lane").addEventListener("click", (e) => {
    const seg = e.target.closest(".chord-seg");
    if (seg) seek(+seg.dataset.t);
    else { const r = $("#chord-lane").getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * state.result.duration); }
  });

  /* ------------------------------------------------------------------ alphaTab */
  function renderScore(tex) {
    $("#score-loading").hidden = false;
    $("#score-loading").textContent = "Rendering notation…";
    if (!window.alphaTab) { $("#score-loading").textContent = "Couldn't load the notation library (offline?). The text tab below still works."; return; }
    if (state.api) { state.api.destroy(); state.api = null; $("#score").innerHTML = ""; }
    state.scoreReady = false;
    const layout = segValue($("#layout"));
    const api = new alphaTab.AlphaTabApi($("#score"), {
      core: { fontDirectory: AT_CDN + "font/", useWorkers: true },
      display: {
        layoutMode: segValue($("#view-mode")) === "page" ? alphaTab.LayoutMode.Page : alphaTab.LayoutMode.Horizontal,
        staveProfile: layout === "tabs" ? alphaTab.StaveProfile.Tab : alphaTab.StaveProfile.ScoreTab,
        scale: state.zoom,
      },
      player: {
        enablePlayer: true, enableCursor: true, enableUserInteraction: true,
        soundFont: AT_CDN + "soundfont/sonivox.sf2",
        scrollElement: $("#score-wrap"), scrollMode: alphaTab.ScrollMode.Off,
      },
    });
    state.api = api;
    api.error.on((e) => { $("#score-loading").hidden = false; $("#score-loading").textContent = "Notation error: " + (e && e.message || e); });
    api.renderFinished.on(() => { $("#score-loading").hidden = true; state.scoreReady = true; syncCursor(currentTime(), true); });
    api.beatMouseDown.on((beat) => { if (beat) seek(timeFromTick(beat.absolutePlaybackStart)); });
    api.playerPositionChanged.on((e) => {
      if (state.source !== "synth") return;
      state.synthTime = timeFromTick(e.currentTick);
    });
    api.playerStateChanged.on((e) => {
      if (state.source !== "synth") return;
      setPlaying(e.state === alphaTab.synth.PlayerState.Playing);
    });
    api.playerFinished.on(() => { if (state.source === "synth") setPlaying(false); });
    try { api.tex(tex); } catch (e) { $("#score-loading").textContent = "Notation error: " + e.message; }
  }
  function syncCursor(t, force) {
    const api = state.api; if (!api || !state.scoreReady || state.source === "synth") return;
    const tick = Math.round(tickFromTime(t));
    if (force || Math.abs(api.tickPosition - tick) > 5) api.tickPosition = tick;
    if ($("#follow").checked && state.playing) scrollToCursor();
  }
  function scrollToCursor() {
    const cur = document.querySelector("#score .at-cursor-bar"); const wrap = $("#score-wrap");
    if (!cur) return;
    // alphaTab positions the cursor with CSS transforms, so measure on screen
    const cr = cur.getBoundingClientRect(), wr = wrap.getBoundingClientRect();
    if (!cr.height) return;
    const top = cr.top - wr.top + wrap.scrollTop, h = cr.height, left = cr.left - wr.left + wrap.scrollLeft;
    if (top < wrap.scrollTop + 10 || top + h > wrap.scrollTop + wrap.clientHeight - 10) {
      wrap.scrollTo({ top: Math.max(0, top - 40), behavior: "smooth" });
    }
    if (left < wrap.scrollLeft || left > wrap.scrollLeft + wrap.clientWidth - 120) {
      wrap.scrollTo({ left: Math.max(0, left - 80), behavior: "smooth" });
    }
  }
  segInit($("#position"), async (pos) => {
    try {
      const res = await fetch(`api/jobs/${state.jobId}/retab`, { method: "POST",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ position: pos }) });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
      const r = await res.json();
      Object.assign(state.result, { alphatex: r.alphatex, first_bar: r.first_bar, position: r.position });
      renderScoreKeep();
      fetch(fileUrl("tab.txt")).then((x) => x.text()).then((t) => ($("#tab-text").textContent = t)).catch(() => {});
      toast({ auto: "Fingering: automatic", open: "Fingering: open position", middle: "Fingering: middle of the neck", high: "Fingering: high on the neck" }[pos]);
    } catch (e) { toast("Couldn't re-finger: " + e.message); }
  });
  segInit($("#layout"), () => state.api && renderScoreKeep());
  segInit($("#view-mode"), () => state.api && renderScoreKeep());
  function renderScoreKeep() { const t = currentTime(); renderScore(state.result.alphatex); state.synthTime = t; }
  $(".zoom").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-z]"); if (!b || !state.api) return;
    state.zoom = Math.min(2, Math.max(0.5, +(state.zoom + +b.dataset.z).toFixed(2)));
    $("#zoom-val").textContent = Math.round(state.zoom * 100) + "%";
    state.api.settings.display.scale = state.zoom; state.api.updateSettings(); state.api.render();
  });

  /* ------------------------------------------------------------------ multitrack mixer */
  // One <audio> per stem (keeps memory low and supports pitch-preserving slow-down),
  // routed through Web Audio gain + analyser nodes. The first track is the clock;
  // the others are nudged back in sync if they drift by more than 40 ms.
  const COLORS = { vocals: "#f472b6", guitar: "#f5a524", bass: "#2dd4bf", drums: "#60a5fa",
    piano: "#a78bfa", other: "#4ade80", click: "#9aa3b5", mix: "#e9ecf2" };
  const mix = { tracks: [], ctx: null, ready: 0, syncTimer: 0 };
  window.musyMixer = mix;  // handy for debugging in the console

  function buildMixer(r) {
    teardownMixer();
    const defs = r.tracks && r.tracks.length ? r.tracks : [{ id: "mix", label: "Full mix", url: "mix.mp3" }];
    mix.tracks = defs.map((d) => {
      const el = new Audio(); el.preload = "auto"; el.crossOrigin = "anonymous";
      el.preservesPitch = true; el.mozPreservesPitch = true; el.webkitPreservesPitch = true;
      el.src = fileUrl(d.url);
      const t = { ...d, el, vol: d.id === "click" ? 0.8 : 1, mute: d.id === "click", solo: false, gain: null, an: null, buf: null };
      el.addEventListener("canplaythrough", () => { if (!t.loaded) { t.loaded = true; mix.ready++; updateReady(); } }, { once: true });
      el.addEventListener("error", () => toast(`Couldn't load the ${d.label} track`));
      return t;
    });
    mix.tracks[0].el.addEventListener("ended", () => { pause(); });
    $("#tracks").innerHTML = mix.tracks.map((t) => `
      <div class="track" data-id="${t.id}" style="--c:${COLORS[t.id] || "#999"}">
        <span class="tname"><i class="dot"></i>${t.label}</span>
        <button type="button" class="ms m" aria-pressed="${t.mute}" title="Mute">M</button>
        <button type="button" class="ms s" aria-pressed="false" title="Solo">S</button>
        <input type="range" class="vol" min="0" max="150" value="${Math.round(t.vol * 100)}" aria-label="${t.label} volume">
        <span class="meter" aria-hidden="true"><i></i></span>
      </div>`).join("");
    $("#presets").hidden = mix.tracks.length < 3;
    $("#export-mix").hidden = mix.tracks.length < 2;
    $("#mixer-note").textContent = mix.tracks.length < 2
      ? "This song was processed without separation, so there is a single track." : "";
    updateReady();
    applyGains();
  }
  function teardownMixer() {
    clearInterval(mix.syncTimer);
    for (const t of mix.tracks) { t.el.pause(); t.el.removeAttribute("src"); t.el.load(); try { t.src && t.src.disconnect(); } catch {} }
    mix.tracks = []; mix.ready = 0;
  }
  function updateReady() {
    const all = mix.tracks.length && mix.ready >= mix.tracks.length;
    $("#play").disabled = !all && state.source !== "synth";
    $("#play").title = all ? "" : `Loading tracks… ${mix.ready}/${mix.tracks.length}`;
  }
  function ensureGraph() {
    // Web Audio needs a user gesture; built on the first Play
    if (mix.ctx || !(window.AudioContext || window.webkitAudioContext)) return;
    try {
      mix.ctx = new (window.AudioContext || window.webkitAudioContext)();
      for (const t of mix.tracks) {
        t.src = mix.ctx.createMediaElementSource(t.el);
        t.gain = mix.ctx.createGain();
        t.an = mix.ctx.createAnalyser(); t.an.fftSize = 512; t.buf = new Float32Array(t.an.fftSize);
        t.src.connect(t.gain).connect(t.an).connect(mix.ctx.destination);
      }
    } catch (e) { mix.ctx = null; }
    applyGains();
  }
  function mixGain(t) {  // the mixer's setting for a track (solo wins over mute)
    const anySolo = mix.tracks.some((x) => x.solo);
    if (anySolo) return t.solo ? t.vol : 0;
    return t.mute ? 0 : t.vol;
  }
  const effectiveGain = (t) => (state.source === "synth" ? 0 : mixGain(t));
  function applyGains() {
    for (const t of mix.tracks) {
      const g = effectiveGain(t);
      if (t.gain) { t.gain.gain.setTargetAtTime(g, mix.ctx.currentTime, 0.015); t.el.volume = 1; }
      else t.el.volume = Math.min(1, g);  // no Web Audio: element volume (max 100%)
      const row = $(`.track[data-id="${t.id}"]`);
      if (row) row.classList.toggle("silent", g === 0);
    }
  }
  $("#tracks").addEventListener("click", (e) => {
    const b = e.target.closest("button.ms"); if (!b) return;
    const t = mix.tracks.find((x) => x.id === b.closest(".track").dataset.id);
    if (b.classList.contains("m")) t.mute = !t.mute; else t.solo = !t.solo;
    b.setAttribute("aria-pressed", String(b.classList.contains("m") ? t.mute : t.solo));
    applyGains();
  });
  $("#tracks").addEventListener("input", (e) => {
    if (!e.target.classList.contains("vol")) return;
    const t = mix.tracks.find((x) => x.id === e.target.closest(".track").dataset.id);
    t.vol = +e.target.value / 100; applyGains();
  });
  const PRESETS = {
    all: (id) => id !== "click", guitar: (id) => id === "guitar", noguitar: (id) => id !== "guitar" && id !== "click",
    novocals: (id) => id !== "vocals" && id !== "click", rhythm: (id) => id === "drums" || id === "bass",
  };
  $("#presets").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-p]"); if (!b) return;
    for (const t of mix.tracks) { t.solo = false; t.mute = !PRESETS[b.dataset.p](t.id); }
    $$(".track").forEach((row) => {
      const t = mix.tracks.find((x) => x.id === row.dataset.id);
      row.querySelector(".m").setAttribute("aria-pressed", String(t.mute));
      row.querySelector(".s").setAttribute("aria-pressed", "false");
    });
    $$("#presets button").forEach((x) => x.classList.toggle("on", x === b));
    applyGains();
  });
  $("#export-mix").addEventListener("click", async () => {
    const gains = {};
    for (const t of mix.tracks) gains[t.id] = mixGain(t);
    const b = $("#export-mix"); b.disabled = true; const label = b.lastChild.textContent; b.lastChild.textContent = " Rendering…";
    try {
      const res = await fetch(`api/jobs/${state.jobId}/mix`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gains, format: "mp3" }) });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
      const a = document.createElement("a"); a.href = URL.createObjectURL(await res.blob());
      a.download = `${state.result.title} - custom mix.mp3`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    } catch (err) { toast("Export failed: " + err.message); }
    finally { b.disabled = false; b.lastChild.textContent = label; }
  });
  function drawMeters() {
    for (const t of mix.tracks) {
      const bar = document.querySelector(`.track[data-id="${t.id}"] .meter i`); if (!bar) continue;
      let lvl = 0;
      if (t.an && state.playing) {
        t.an.getFloatTimeDomainData(t.buf);
        let s = 0; for (let i = 0; i < t.buf.length; i++) s += t.buf[i] * t.buf[i];
        const db = 20 * Math.log10(Math.sqrt(s / t.buf.length) + 1e-9);
        lvl = Math.min(1, Math.max(0, (db + 54) / 54));  // -54 dBFS .. 0 dBFS
      }
      t.level = Math.max(lvl, (t.level || 0) * 0.86);
      bar.style.transform = `scaleX(${t.level.toFixed(3)})`;
    }
  }

  /* transport */
  const master = () => mix.tracks[0] && mix.tracks[0].el;
  const currentTime = () => state.source === "synth" ? state.synthTime : (master() ? master().currentTime : 0);
  function setPlaying(p) {
    state.playing = p; $("#player").classList.toggle("playing", p);
    $("#play").setAttribute("aria-label", p ? "Pause" : "Play");
  }
  function stopAll() {
    teardownMixer(); if (state.api) try { state.api.stop(); } catch {}
    setPlaying(false); state.synthTime = 0; clearLoop();
  }
  function resync() {
    const m = master(); if (!m || !state.playing) return;
    for (const t of mix.tracks.slice(1)) if (Math.abs(t.el.currentTime - m.currentTime) > 0.04) t.el.currentTime = m.currentTime;
  }
  async function play() {
    const speed = +$("#speed").value;
    if (state.source === "synth") {
      if (!state.api || !state.scoreReady) return toast("Notation is still loading…");
      if (!state.api.isReadyForPlayback) return toast("Loading instrument sounds…");
      state.api.playbackSpeed = speed;
      state.api.tickPosition = Math.round(tickFromTime(state.synthTime));
      state.api.play();
      return;
    }
    ensureGraph();
    if (mix.ctx && mix.ctx.state === "suspended") await mix.ctx.resume();
    const t0 = currentTime();
    for (const t of mix.tracks) { t.el.playbackRate = speed; t.el.currentTime = t0; }
    try {
      await Promise.all(mix.tracks.map((t) => t.el.play()));
      setPlaying(true);
      clearInterval(mix.syncTimer); mix.syncTimer = setInterval(resync, 250);
    } catch (e) { for (const t of mix.tracks) t.el.pause(); toast("Playback blocked: " + e.message); }
  }
  function pause() {
    if (state.source === "synth") { if (state.api) state.api.pause(); }
    for (const t of mix.tracks) t.el.pause();
    clearInterval(mix.syncTimer);
    setPlaying(false);
  }
  function seek(t) {
    t = Math.max(0, Math.min(t, state.result ? state.result.duration : t));
    if (state.source === "synth") {
      state.synthTime = t; if (state.api && state.scoreReady) state.api.tickPosition = Math.round(tickFromTime(t));
    } else {
      for (const tr of mix.tracks) tr.el.currentTime = t;
      syncCursor(t, true);
    }
    if ($("#follow").checked) setTimeout(scrollToCursor, 60);
    updateTimeUI(t);
  }
  function setSource(src) {
    const t = currentTime(); const wasPlaying = state.playing;
    pause();
    state.source = src;
    $("#synth-btn").setAttribute("aria-pressed", String(src === "synth"));
    $("#mixer-card").classList.toggle("dimmed", src === "synth");
    applyGains(); updateReady();
    seek(t);
    if (wasPlaying) play();
  }
  $("#synth-btn").addEventListener("click", () => setSource(state.source === "synth" ? "stems" : "synth"));
  $("#play").addEventListener("click", () => (state.playing ? pause() : play()));
  $("#speed").addEventListener("change", () => {
    const s = +$("#speed").value;
    for (const t of mix.tracks) t.el.playbackRate = s;
    if (state.api) state.api.playbackSpeed = s;
  });

  /* A-B loop */
  state.loop = null;
  function setLoop(a, b) {
    if (b - a < 0.2) return;
    state.loop = { a, b };
    const d = state.result.duration || 1;
    const el = $("#wave-loop"); el.hidden = false;
    el.style.left = (a / d) * 100 + "%"; el.style.width = ((b - a) / d) * 100 + "%";
    $("#loop-off").hidden = false;
    toast(`Looping ${fmt(a)} – ${fmt(b)}`);
  }
  function clearLoop() { state.loop = null; state.loopA = null; $("#wave-loop").hidden = true; $("#loop-off").hidden = true; }
  $("#loop-a").addEventListener("click", () => { state.loopA = currentTime(); toast(`Loop start ${fmt(state.loopA)} — press B at the end`); });
  $("#loop-b").addEventListener("click", () => {
    const b = currentTime(); const a = state.loopA != null ? state.loopA : Math.max(0, b - 4);
    setLoop(Math.min(a, b), Math.max(a, b)); seek(state.loop.a);
  });
  $("#loop-bar").addEventListener("click", () => {
    const r = state.result, g = state.grid, bpb = r.beats_per_bar;
    const bar = Math.floor(g.toBeat(currentTime()) / bpb);
    setLoop(Math.max(0, g.toTime(bar * bpb)), g.toTime((bar + 2) * bpb)); seek(state.loop.a);
  });
  $("#loop-off").addEventListener("click", clearLoop);

  document.addEventListener("keydown", (e) => {
    if ($("#view-result").hidden || e.target.closest("input, select, textarea, button")) return;
    if (e.code === "Space") { e.preventDefault(); state.playing ? pause() : play(); }
    if (e.code === "ArrowLeft") seek(currentTime() - 5);
    if (e.code === "ArrowRight") seek(currentTime() + 5);
    if (e.key === "l" || e.key === "L") $("#loop-bar").click();
  });

  function updateTimeUI(t) {
    const r = state.result; if (!r) return;
    const pct = Math.min(100, (t / (r.duration || 1)) * 100);
    $("#t-cur").textContent = fmt(t);
    $("#wave-progress").style.width = pct + "%";
    $("#wave-head").style.left = pct + "%";
    const lh = $("#lane-head"); if (lh) lh.style.left = pct + "%";
    const bar = Math.floor(state.grid.toBeat(t) / r.beats_per_bar) - r.first_bar + 1;
    let ci = -1;
    for (let i = 0; i < state.chords.length; i++) if (state.chords[i].start <= t && t < state.chords[i].end) { ci = i; break; }
    if (ci !== state.lastChord) {
      $$(".chord-seg.on").forEach((x) => x.classList.remove("on"));
      if (ci >= 0) { const el = $(`.chord-seg[data-i="${ci}"]`); if (el) el.classList.add("on"); }
      $("#now-chord").textContent = ci >= 0 ? state.chords[ci].label : "—";
      state.lastChord = ci;
    }
    $("#t-bar").textContent = bar >= 1 ? `Bar ${bar}${ci >= 0 ? " · " + state.chords[ci].label : ""}` : "";
  }
  function loop() {
    if (state.result && !$("#view-result").hidden) {
      const t = currentTime();
      if (state.loop && state.playing && (t >= state.loop.b || t < state.loop.a - 0.5)) seek(state.loop.a);
      updateTimeUI(t);
      if (state.playing) syncCursor(t, false);
      drawMeters();
    }
    state.raf = requestAnimationFrame(loop);
  }

  /* waveform */
  $("#wave").addEventListener("click", (e) => {
    const r = $("#wave").getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * state.result.duration);
  });
  async function loadWave() {
    state.peaks = null; drawWave();
    try {
      const buf = await (await fetch(fileUrl("mix.mp3"))).arrayBuffer();
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const audio = await ctx.decodeAudioData(buf); ctx.close();
      const ch = audio.getChannelData(0), n = 1200, step = Math.floor(ch.length / n) || 1;
      const peaks = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let m = 0; for (let j = i * step, e = Math.min(ch.length, j + step); j < e; j += 8) m = Math.max(m, Math.abs(ch[j]));
        peaks[i] = m;
      }
      const mx = Math.max(...peaks) || 1; state.peaks = peaks.map((p) => p / mx);
    } catch { state.peaks = null; }
    drawWave();
  }
  function drawWave() {
    const c = $("#wave-canvas"), dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight; if (!w) return;
    c.width = w * dpr; c.height = h * dpr;
    const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const bars = Math.floor(w / 3);
    for (let i = 0; i < bars; i++) {
      const p = state.peaks ? state.peaks[Math.floor((i / bars) * state.peaks.length)] : 0.12;
      const bh = Math.max(2, p * (h - 4));
      g.fillStyle = "rgba(154,163,181,.45)";
      g.fillRect(i * 3, (h - bh) / 2, 2, bh);
    }
  }
  window.addEventListener("resize", () => { clearTimeout(state.rz); state.rz = setTimeout(drawWave, 120); });

  /* ------------------------------------------------------------------ boot */
  initUpload();
  loadConfig().then(() => {
    const m = location.hash.match(/job=([a-f0-9]+)/);
    if (m) startJob(m[1], "Your song");
  });
  loop();
})();
