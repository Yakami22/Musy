/* Musy web app: home (upload + demos) -> progress -> result (tab, mixer, learn, chords),
   library (saved songs) and how-it-works. No build step. */
(() => {
  "use strict";

  const AT_CDN = "https://cdn.jsdelivr.net/npm/@coderline/alphatab@1.9.0/dist/";
  const TICKS = 960; // alphaTab ticks per quarter note
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const Lib = window.MusyLibrary, Chords = window.MusyChords;

  const state = {
    config: null, file: null, jobId: null, result: null, grid: null, ctx: null,
    api: null, scoreReady: false, source: "stems", playing: false, synthTime: 0,
    peaks: null, zoom: 1, lastChord: -1, loop: null, loopA: null, countIn: false,
  };

  /* ------------------------------------------------------------------ utils */
  const fmt = (t) => {
    if (!isFinite(t) || t < 0) t = 0;
    const m = Math.floor(t / 60), s = Math.floor(t % 60);
    return `${m}:${String(s).padStart(2, "0")}`;
  };
  const fmtMin = (sec) => sec < 90 ? `${Math.max(1, Math.round(sec / 10) * 10)} s` : `${Math.round(sec / 60)} min`;
  const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : 0.5; };
  const mb = (bytes) => `${(bytes / 1048576).toFixed(bytes > 10485760 ? 0 : 1)} MB`;
  // where a result file comes from: the server job, or blobs saved in the library
  const fileUrl = (name) => (state.ctx && state.ctx.urls && state.ctx.urls[name]) ||
    (state.ctx && state.ctx.jobId ? `api/jobs/${state.ctx.jobId}/files/${encodeURIComponent(name)}` : null);
  let toastTimer = 0;
  function toast(msg) {
    const el = $("#toast"); el.textContent = msg; el.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => (el.hidden = true), 2800);
  }
  function segInit(el, onChange) {
    el.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]"); if (!b || b.disabled || el.classList.contains("disabled")) return;
      for (const x of el.querySelectorAll("button")) x.setAttribute("aria-checked", String(x === b));
      onChange && onChange(b.dataset.v);
    });
  }
  const segValue = (el) => el.querySelector('[aria-checked="true"]').dataset.v;
  function segSet(el, v) { for (const x of el.querySelectorAll("button")) x.setAttribute("aria-checked", String(x.dataset.v === v)); }
  function download(blob, name) {
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }

  /* ------------------------------------------------------------------ beat grid (mirrors musy.tab.Grid) */
  function makeGrid(beats, phase) {
    const b = beats && beats.length >= 2 ? beats : [0, 0.5];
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
  const tickFromTime = (t) => { const r = state.result; return Math.max(0, (state.grid.toBeat(t) - r.first_bar * r.beats_per_bar) * TICKS); };
  const timeFromTick = (tick) => { const r = state.result; return state.grid.toTime(tick / TICKS + r.first_bar * r.beats_per_bar); };

  /* ------------------------------------------------------------------ router */
  const VIEWS = ["home", "progress", "result", "library", "how"];
  function show(view) {
    for (const v of VIEWS) $(`#view-${v}`).hidden = v !== view;
    $("#player").hidden = view !== "result";
    document.body.classList.toggle("has-player", view === "result");
    const nav = { home: "home", progress: "home", result: "home", library: "library", how: "how" }[view];
    $$(".nav-links a").forEach((a) => a.classList.toggle("on", a.dataset.route === nav));
    if (view !== "result") pause();
    window.scrollTo({ top: 0 });
  }
  function route() {
    const h = location.hash;
    let m;
    if ((m = h.match(/job[=/]([a-f0-9]+)/))) return openJob(m[1]);
    if ((m = h.match(/^#\/saved\/([\w-]+)/))) return openSaved(m[1]);
    if (h.startsWith("#/library")) { show("library"); return renderLibrary(); }
    if (h.startsWith("#/how")) return show("how");
    show("home");
  }
  window.addEventListener("hashchange", route);

  /* ------------------------------------------------------------------ home: config, upload, demos */
  async function loadConfig() {
    try { state.config = await (await fetch("api/config")).json(); }
    catch { state.config = { tunings: ["standard"], gpu: false, stages: [] }; }
    const pretty = { standard: "Standard (EADGBE)", "drop-d": "Drop D", "half-down": "Half step down",
      "full-down": "Whole step down", "drop-c": "Drop C", dadgad: "DADGAD", "open-g": "Open G", "open-d": "Open D" };
    $("#tuning").innerHTML = state.config.tunings.map((t) => `<option value="${t}">${pretty[t] || t}</option>`).join("");
    const hw = $("#hw"); hw.hidden = false;
    hw.textContent = state.config.gpu ? "GPU" : "CPU";
    hw.classList.toggle("gpu", !!state.config.gpu);
    hw.title = state.config.gpu ? "Running on a GPU: separation is fast" : "Running on CPU (no GPU): processing is much slower";
    if (!state.config.gpu) segSet($("#quality"), "fast");
    updateSpeedNote();
  }
  function speedFactor(q) {
    const c = state.config || {}; const sp = c.speed;
    if (!sp) return null;
    if (c.gpu) return sp.gpu[q];
    const cpus = c.cpus || 2;  // free Colab's "2 CPUs" share one core: ~5.5x slower than 4 cores
    return sp.cpu4[q] * (cpus <= 2 ? 5.5 : Math.max(1, 4 / cpus));
  }
  const currentQuality = () => ($("#nosep").checked ? "none" : segValue($("#quality")));
  function updateSpeedNote() {
    const q = currentQuality(), gpu = state.config && state.config.gpu;
    const what = { best: "Best: two-model separation, the cleanest guitar.",
      fast: "Fast: one-model separation, about 3× quicker, a little more bleed from other instruments.",
      none: "No separation: for recordings of guitar alone." }[q];
    const f = speedFactor(q);
    const len = Math.min(+$("#duration").value || state.fileDuration || 0, (state.fileDuration || Infinity) - (+$("#start").value || 0));
    const est = f && len > 0 ? ` Estimated time: about ${fmtMin(f * len + 15)}.` : f ? ` About ${fmtMin(f * 60)} per minute of audio.` : "";
    const cpuWarn = !gpu ? " No GPU here: " + (q === "best" ? "Best will be slow and the session may time out on Colab." : "Fast is recommended.") : "";
    $("#speed-note").textContent = what + est + cpuWarn;
    $("#speed-note").classList.toggle("warn", !gpu && q === "best");
  }
  function setFile(f) {
    state.file = f; state.fileDuration = 0;
    $("#drop").classList.toggle("has-file", !!f);
    $("#drop-title").textContent = f ? f.name : "Drop an audio file here";
    $("#drop-sub").textContent = f ? `${mb(f.size)} · click to change` : "or click to browse · MP3, WAV, M4A, FLAC";
    if (f) {
      $("#url").value = "";
      const probe = new Audio(), url = URL.createObjectURL(f);
      probe.preload = "metadata"; probe.src = url;
      probe.addEventListener("loadedmetadata", () => {
        state.fileDuration = isFinite(probe.duration) ? probe.duration : 0;
        $("#drop-sub").textContent = `${fmt(state.fileDuration)} · ${mb(f.size)} · click to change`;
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
    $("#form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  }
  function baseForm() {
    const fd = new FormData();
    fd.append("separation", currentQuality());
    fd.append("tuning", $("#tuning").value);
    fd.append("capo", $("#capo").textContent);
    fd.append("subdivisions", $("#grid").value);
    return fd;
  }
  async function postJob(fd, name, button) {
    const err = $("#form-error"); err.hidden = true;
    const label = button && button.querySelector("span");
    const old = label && label.textContent;
    if (button) { button.disabled = true; if (label) label.textContent = "Starting…"; }
    try {
      const res = await fetch("api/jobs", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `Upload failed (${res.status})`);
      state.jobName = name;
      location.hash = `#/job/${data.id}`;
    } catch (e) {
      err.textContent = e.message; err.hidden = false; err.scrollIntoView({ block: "center", behavior: "smooth" });
    } finally { if (button) { button.disabled = false; if (label) label.textContent = old; } }
  }
  function submit() {
    const url = $("#url").value.trim();
    if (!state.file && !url) { const err = $("#form-error"); err.textContent = "Choose an audio file or paste a link first."; err.hidden = false; return; }
    const fd = baseForm();
    if (state.file) fd.append("file", state.file); else fd.append("url", url);
    fd.append("start", $("#start").value || "0");
    fd.append("duration", $("#duration").value || "0");
    postJob(fd, state.file ? state.file.name.replace(/\.[^.]+$/, "") : url, $("#go"));
  }

  let preview = null;
  async function loadDemos() {
    let demos = [];
    try { demos = await (await fetch("api/demos")).json(); } catch {}
    $(".demos").hidden = demos.length === 0;
    $("#demo-grid").innerHTML = demos.map((d) => `
      <article class="demo card" data-id="${esc(d.id)}">
        <div class="demo-top">
          <button class="demo-play" type="button" data-audio="${esc(d.audio)}" aria-label="Listen to ${esc(d.title)}">
            <svg class="i-play" viewBox="0 0 24 24"><path d="M7 4l13 8-13 8V4z"/></svg>
            <svg class="i-pause" viewBox="0 0 24 24"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>
          </button>
          <div><span class="tag">${esc(d.style)}</span><h3>${esc(d.title)}</h3></div>
        </div>
        <p>${esc(d.about)}</p>
        <div class="demo-foot"><span class="fine">${d.tempo} BPM · ${d.seconds} s</span>
          <button class="btn small primary analyse" type="button"><span>Analyse</span></button></div>
        <p class="credit">${esc(d.credit)}</p>
      </article>`).join("");
  }
  $("#demo-grid").addEventListener("click", (e) => {
    const card = e.target.closest(".demo"); if (!card) return;
    const playBtn = e.target.closest(".demo-play");
    if (playBtn) {
      if (preview && preview.btn === playBtn) { preview.audio.pause(); playBtn.classList.remove("on"); preview = null; return; }
      if (preview) { preview.audio.pause(); preview.btn.classList.remove("on"); }
      const audio = new Audio(playBtn.dataset.audio); audio.play().catch(() => toast("Playback blocked by the browser"));
      audio.addEventListener("ended", () => { playBtn.classList.remove("on"); preview = null; });
      playBtn.classList.add("on"); preview = { audio, btn: playBtn };
      return;
    }
    const go = e.target.closest(".analyse");
    if (go) {
      if (preview) { preview.audio.pause(); preview.btn.classList.remove("on"); preview = null; }
      const fd = baseForm(); fd.append("demo", card.dataset.id);
      postJob(fd, card.querySelector("h3").textContent, go);
    }
  });

  /* ------------------------------------------------------------------ progress */
  let pollTimer = 0, tickTimer = 0;
  function openJob(id) {
    stopAll();
    state.jobId = id;
    $("#p-title").textContent = state.jobName || "Your song";
    const stages = (state.config && state.config.stages) || [];
    $("#stages").innerHTML = stages.map((s) => `<li data-id="${s.id}">${s.label}</li>`).join("");
    setProgress(0);
    show("progress");
    poll(id);
  }
  function setProgress(p) {
    const c = 2 * Math.PI * 52;
    $("#ring").style.strokeDasharray = c; $("#ring").style.strokeDashoffset = c * (1 - p);
    $("#p-pct").textContent = Math.round(p * 100);
  }
  async function poll(id) {
    clearTimeout(pollTimer);
    if (state.jobId !== id || $("#view-progress").hidden) return;
    let job;
    try {
      const res = await fetch(`api/jobs/${id}`);
      if (res.status === 404) { location.hash = "#/"; toast("That result has expired (results are kept for 6 hours)."); return; }
      job = await res.json();
    } catch { pollTimer = setTimeout(() => poll(id), 2000); return; }
    if (job.name && !job.name.startsWith("upload")) $("#p-title").textContent = job.name;
    $("#p-queue").textContent = job.status === "queued" ? `Queued · position ${job.queue_position || 1}` : "Working on";
    setProgress(job.progress || 0);
    const ids = $$("#stages li").map((li) => li.dataset.id), cur = ids.indexOf(job.stage);
    $$("#stages li").forEach((li, i) => {
      li.className = job.status === "done" || i < cur ? "done" : i === cur && job.status === "running" ? "active" : "";
    });
    let hint = job.stage === "separate" ? "separation is the slow part" : job.label || "";
    if (job.status === "running" && job.progress > 0.06 && job.elapsed > 10) hint = `about ${fmtMin(job.elapsed * (1 - job.progress) / job.progress)} left`;
    $("#p-hint").textContent = hint;
    clearInterval(tickTimer);
    let el = job.elapsed || 0; $("#p-elapsed").textContent = fmt(el);
    if (job.status === "running") tickTimer = setInterval(() => ($("#p-elapsed").textContent = fmt(++el)), 1000);
    if (job.status === "done") { clearInterval(tickTimer); showResult(job.result, { jobId: id }); return; }
    if (job.status === "error") {
      clearInterval(tickTimer); location.hash = "#/";
      const err = $("#form-error"); err.textContent = job.error || "Something went wrong."; err.hidden = false; return;
    }
    pollTimer = setTimeout(() => poll(id), 1000);
  }
  $("#p-cancel").addEventListener("click", () => { clearTimeout(pollTimer); clearInterval(tickTimer); location.hash = "#/"; });

  /* ------------------------------------------------------------------ result */
  function showResult(r, ctx) {
    stopAll();
    state.result = r; state.ctx = ctx;
    state.grid = makeGrid(r.beats, r.downbeat_phase);
    $("#r-eyebrow").textContent = ctx.saved ? "From your library" : "Guitar tab";
    $("#r-title").textContent = r.title;
    const key = (r.learn && r.learn.key) || r.key || {};
    const cents = r.tuning_cents || 0;
    const chips = [key.name && `🔑 ${key.name}`, `♩ ${Math.round(r.tempo)} BPM`, `${r.beats_per_bar}/4`, r.tuning.join(" "),
      r.capo ? `Capo ${r.capo}` : null, `${r.n_notes ?? (r.notes || []).length} notes`,
      Math.abs(cents) > 15 ? `Tuning ${cents > 0 ? "+" : ""}${Math.round(cents)} cents (corrected)` : null,
      { best: "Best separation", fast: "Fast separation", none: "No separation" }[r.separation]].filter(Boolean);
    $("#r-chips").innerHTML = chips.map((c) => `<span class="pill">${esc(c)}</span>`).join("");
    const offline = !ctx.jobId;
    $("#offline-note").hidden = !offline;
    $("#offline-note").textContent = offline
      ? (ctx.urls && ctx.urls["mix.mp3"] ? "Opened from your library. Re-fingering and exporting a custom mix need the original analysis: analyse the song again for those."
        : "Opened from your library without audio: the Score synth plays the tab. Analyse the song again to get the audio tracks back.")
      : "";
    $("#position").classList.toggle("disabled", offline);
    $("#save-btn").hidden = !!ctx.saved;
    buildDownloads(r);
    buildSongMap(r);
    buildLegend(r.technique_counts || {});
    buildLearn(r.learn || {});
    buildChordGrid(r);
    segSet($("#position"), r.position || "auto");
    $("#t-dur").textContent = fmt(r.duration);
    selectTab("tab");
    show("result");
    buildMixer(r);
    setSource(state.mix.tracks.length ? "stems" : "synth");
    renderScore(r.alphatex);
    loadWave();
    const tabUrl = fileUrl("tab.txt");
    if (tabUrl) fetch(tabUrl).then((x) => x.text()).then((t) => ($("#tab-text").textContent = t)).catch(() => {});
    else $("#tab-text").textContent = (ctx.saved && ctx.saved.tabText) || "";
  }

  function selectTab(name) {
    $$(".tabs [role=tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    for (const p of ["tab", "mixer", "learn", "chords"]) $(`#panel-${p}`).hidden = p !== name;
    if (name === "tab" && state.api && state.scoreReady) setTimeout(() => syncCursor(currentTime(), true), 30);
  }
  $(".tabs").addEventListener("click", (e) => { const b = e.target.closest("[role=tab]"); if (b) selectTab(b.dataset.tab); });
  $(".tabs").addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const tabs = $$(".tabs [role=tab]"), i = tabs.indexOf(document.activeElement);
    if (i < 0) return;
    const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    next.focus(); selectTab(next.dataset.tab);
  });

  function buildLegend(counts) {
    const items = [
      ["muted", "x", "muted strum", "Strings damped by the fretting hand: a percussive 'chk' (funk scratch)"],
      ["bends", "b", "bend", "Push the string to raise the pitch; the arrow shows how far (½, full…)"],
      ["vibrato", "~", "vibrato", "Shake the string to wobble the pitch"],
      ["slides", "/", "slide", "Slide the finger along the string to the next fret"],
      ["hammer_pull", "h p", "hammer-on / pull-off", "Sound the next note with the fretting hand only, no new pick"],
    ];
    const shown = items.filter(([k]) => counts[k] > 0);
    $("#legend").hidden = shown.length === 0;
    $("#legend").innerHTML = '<span class="opt-label">Techniques</span>' + shown.map(([k, sym, name, tip]) =>
      `<span class="tech" title="${tip}"><b>${sym}</b> ${counts[k]} ${name}${counts[k] > 1 && !name.includes("/") ? "s" : ""}</span>`).join("");
  }

  function buildDownloads(r) {
    const ctx = state.ctx, live = !!ctx.jobId, files = r.files || [];
    const items = [["gp", "Guitar Pro (.gp)", "Open in Guitar Pro, TuxGuitar, MuseScore"], ["print", "Print / PDF", "Notation and tab, ready to print"]];
    if (fileUrl("guitar.mid") && (files.includes("guitar.mid") || ctx.urls)) items.push(["guitar.mid", "MIDI (.mid)", "Transcribed notes"]);
    items.push(["txt", "Text tab (.txt)", "Plain ASCII tab with chords and techniques"]);
    if (live && (r.tracks || []).length > 1) {
      items.push(["@stems.zip", "All stems (.zip of WAVs)", "Every separated instrument, full quality"]);
      for (const t of r.tracks) if (t.id !== "click" && t.wav) items.push([t.wav, `${t.label} (.wav)`, "Separated stem"]);
    }
    const href = (k) => (k.startsWith("@") ? `api/jobs/${ctx.jobId}/${k.slice(1)}` : fileUrl(k));
    $("#dl-menu").innerHTML = items.map(([k, t, s]) => (["gp", "print", "txt"].includes(k)
      ? `<button type="button" data-act="${k}">${t}<small>${s}</small></button>`
      : `<a href="${href(k)}" download="${esc(r.title)} - ${esc(k)}">${t}<small>${s}</small></a>`)).join("");
  }
  $("#dl-btn").addEventListener("click", (e) => {
    e.stopPropagation(); const m = $("#dl-menu"); m.hidden = !m.hidden; $("#dl-btn").setAttribute("aria-expanded", String(!m.hidden));
  });
  document.addEventListener("click", () => { $("#dl-menu").hidden = true; $("#dl-btn").setAttribute("aria-expanded", "false"); });
  $("#dl-menu").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-act]"); if (!b) return;
    const act = b.dataset.act, title = state.result.title;
    if (act === "txt") return download(new Blob([$("#tab-text").textContent], { type: "text/plain" }), `${title}.txt`);
    if (!state.api || !state.api.score) return toast("The notation is still loading…");
    if (act === "print") return state.api.print();
    try { download(new Blob([new alphaTab.exporter.Gp7Exporter().export(state.api.score, state.api.settings)]), `${title}.gp`); }
    catch (err) { toast("Guitar Pro export failed: " + err.message); }
  });
  $("#new-btn").addEventListener("click", () => { setFile(null); location.hash = "#/"; });
  $("#copy-tab").addEventListener("click", async (e) => {
    e.preventDefault();
    try { await navigator.clipboard.writeText($("#tab-text").textContent); toast("Tab copied"); } catch { toast("Copy failed"); }
  });

  /* song map: sections + chords */
  const SEC_COLORS = ["#60a5fa", "#a78bfa", "#2dd4bf", "#f472b6", "#fbbf24", "#4ade80", "#fb923c", "#94a3b8"];
  function secColor(label) { return SEC_COLORS[(label.charCodeAt(0) - 65) % SEC_COLORS.length]; }
  function buildSongMap(r) {
    const dur = r.duration || 1;
    const secs = r.sections || [];
    $("#sections-lane").innerHTML = secs.map((s, i) =>
      `<button type="button" class="sec-seg" data-i="${i}" style="left:${(s.start / dur) * 100}%;width:${((s.end - s.start) / dur) * 100}%;--c:${secColor(s.label)}"
        title="${esc(s.name)} · ${fmt(s.start)}–${fmt(s.end)} · ${s.bars} bars · click to loop">${esc(s.name)}</button>`).join("") + '<div class="lane-head-line" data-head></div>';
    $("#sections-lane").closest(".map-row").hidden = secs.length === 0;
    $("#wave-sections").innerHTML = secs.map((s) =>
      `<i style="left:${(s.start / dur) * 100}%;width:${((s.end - s.start) / dur) * 100}%;background:${secColor(s.label)}"></i>`).join("");
    state.sections = secs;
    const chords = (r.chords || []).filter((c) => c.label !== "N");
    $("#chord-lane").innerHTML = chords.map((c, i) =>
      `<div class="chord-seg" data-i="${i}" data-t="${c.start}" style="left:${(c.start / dur) * 100}%;width:${((c.end - c.start) / dur) * 100}%" title="${esc(c.label)} · ${fmt(c.start)}">${esc(c.label)}</div>`
    ).join("") + '<div class="lane-head-line" data-head></div>';
    state.chords = chords; state.lastChord = -1;
    $(".map-card").hidden = chords.length === 0 && secs.length === 0;
    requestAnimationFrame(fitLabels);
  }
  function fitLabels() {
    for (const seg of $$(".chord-seg, .sec-seg")) seg.classList.toggle("tight", seg.clientWidth < seg.textContent.trim().length * 7 + 8);
  }
  window.addEventListener("resize", () => requestAnimationFrame(fitLabels));
  $("#chord-lane").addEventListener("click", (e) => {
    const seg = e.target.closest(".chord-seg");
    if (seg) seek(+seg.dataset.t);
    else { const r = $("#chord-lane").getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * state.result.duration); }
  });
  $("#sections-lane").addEventListener("click", (e) => {
    const b = e.target.closest(".sec-seg"); if (!b) return;
    const s = state.sections[+b.dataset.i];
    setLoop(s.start, s.end, `Looping ${s.name}`); seek(s.start);
  });

  /* Learn */
  function buildLearn(L) {
    const el = $("#panel-learn");
    if (!L || !L.key || !L.key.name) { el.innerHTML = `<div class="card pad"><p>Not enough notes and chords were found to explain this song.</p></div>`; return; }
    const k = L.key, sc = L.scale || {}, prog = L.progression || {}, rh = L.rhythm || {}, imp = L.improvise || {}, nk = L.neck || {};
    const pct = (x) => `${Math.round((x || 0) * 100)}%`;
    const bar = (label, v) => `<div class="stat"><span>${label}</span><div class="sbar"><i style="width:${pct(v)}"></i></div><b>${pct(v)}</b></div>`;
    const imp_svg = imp.positions ? Chords.fretboard(imp.positions, imp.from_fret, imp.to_fret, null) : "";
    el.innerHTML = `
      <div class="learn-grid">
        <article class="card pad lk">
          <p class="eyebrow">Key</p><h3 class="big">${esc(k.name)}</h3>
          <p>The key is the song's "home base": the note and scale everything comes back to.</p>
          <div class="notes-row">${(sc.notes || []).map((n, i) => `<span class="note${i === 0 ? " root" : ""}">${esc(n)}</span>`).join("")}</div>
          <p class="fine">${pct(sc.fit)} of the guitar notes come from this scale.</p>
        </article>
        <article class="card pad">
          <p class="eyebrow">Chord progression</p>
          <h3>${(prog.chords || []).map(esc).join(" → ") || "—"}</h3>
          <p class="roman">${(prog.roman || []).map(esc).join(" → ")}</p>
          ${prog.name ? `<p><b>This is ${esc(prog.name)}:</b> ${esc(prog.why)}.</p>` : `<p>The harmony keeps coming back to this cycle.</p>`}
          <details class="explain"><summary>What are Roman numerals?</summary><p>They name chords by their position in the key, so a progression can be compared across songs: I is the home chord, IV and V are the chords built on the 4th and 5th notes of the scale. Upper case = major chord, lower case = minor.</p></details>
        </article>
        <article class="card pad wide">
          <p class="eyebrow">What each chord does</p>
          <ul class="chord-roles">${(L.chords || []).map((c) => `
            <li><span class="cr-name">${esc(c.chord)}</span><span class="cr-roman">${esc(c.roman)}</span>
              <span class="cr-share"><i style="width:${pct(c.share)}"></i></span><span class="cr-role">${esc(c.role)}</span></li>`).join("")}</ul>
        </article>
        <article class="card pad">
          <p class="eyebrow">Rhythm</p>
          <h3>${esc(rh.feel ? rh.feel.split(":")[0] : "—")}</h3>
          <p>${esc(rh.feel || "")}</p>
          ${rh.feel ? bar("On the beat", rh.on_beat) + bar("Between the beats (syncopation)", rh.syncopation) + bar("On 16th notes", rh.sixteenths) : ""}
          <details class="explain"><summary>What is syncopation?</summary><p>Playing between the beats instead of on them. It's what makes funk, reggae and R&B feel like they push and pull: your foot taps the beat, the guitar answers in the gaps.</p></details>
        </article>
        <article class="card pad">
          <p class="eyebrow">On the guitar</p>
          ${nk.median_fret != null ? `<h3>Around fret ${nk.median_fret}</h3><p>Mostly between frets ${nk.low} and ${nk.high}, on the ${(nk.main_strings || []).map(esc).join(" and ")} strings.</p>` : "<p>—</p>"}
          ${L.riff && L.riff.repeats ? `<p>The most common bar pattern comes back <b>${L.riff.repeats} times</b>: learn it once and you know a big part of the song.</p>` : ""}
        </article>
        <article class="card pad wide">
          <p class="eyebrow">Improvise over it</p>
          <h3>${esc(imp.scale || "")}</h3>
          <p>${esc(imp.tip || "")}</p>
          <div class="notes-row">${(imp.notes || []).map((n, i) => `<span class="note${i === 0 ? " root" : ""}">${esc(n)}</span>`).join("")}</div>
          <div class="fb-wrap">${imp_svg}</div>
          <p class="fine">Orange dots are the root note (${esc((imp.notes || [""])[0])}). Every dot sounds good over this song: try short phrases that start and end on a root.</p>
        </article>
        <article class="card pad wide">
          <p class="eyebrow">Why it sounds good</p>
          <ul class="highlights">${(L.highlights || []).map((h) => `<li><b>${esc(h.title)}</b><span>${esc(h.text)}</span></li>`).join("")}</ul>
        </article>
      </div>`;
  }

  /* chord diagrams */
  function buildChordGrid(r) {
    const usage = {};
    const first = {};
    for (const c of r.chords || []) {
      if (c.label === "N") continue;
      usage[c.label] = (usage[c.label] || 0) + (c.end - c.start);
      if (!(c.label in first)) first[c.label] = c.start;
    }
    const roles = Object.fromEntries(((r.learn || {}).chords || []).map((c) => [c.chord, c.roman]));
    const total = Object.values(usage).reduce((a, b) => a + b, 0) || 1;
    const list = Object.entries(usage).sort((a, b) => b[1] - a[1]);
    $("#chord-grid").innerHTML = list.length ? list.map(([lab, d]) => `
      <button type="button" class="chord-box" data-t="${first[lab]}" title="Jump to the first ${esc(lab)}">
        ${Chords.diagram(lab)}<b>${esc(lab)}</b><small>${roles[lab] ? esc(roles[lab]) + " · " : ""}${Math.round((d / total) * 100)}% of the song</small>
      </button>`).join("") : "<p class='fine'>No chords were recognised in this song.</p>";
  }
  $("#chord-grid").addEventListener("click", (e) => { const b = e.target.closest(".chord-box"); if (b) { seek(+b.dataset.t); toast("Jumped to " + b.querySelector("b").textContent); } });

  /* ------------------------------------------------------------------ alphaTab */
  function renderScore(tex) {
    $("#score-loading").hidden = false;
    $("#score-loading").textContent = "Rendering notation…";
    if (!window.alphaTab) { $("#score-loading").textContent = "Couldn't load the notation library (offline?). The text tab below still works."; return; }
    if (state.api) { try { state.api.destroy(); } catch {} state.api = null; $("#score").innerHTML = ""; }
    state.scoreReady = false;
    const layout = segValue($("#layout"));
    const api = new alphaTab.AlphaTabApi($("#score"), {
      core: { fontDirectory: AT_CDN + "font/", useWorkers: true },
      display: {
        layoutMode: segValue($("#view-mode")) === "page" ? alphaTab.LayoutMode.Page : alphaTab.LayoutMode.Horizontal,
        staveProfile: layout === "tabs" ? alphaTab.StaveProfile.Tab : alphaTab.StaveProfile.ScoreTab,
        scale: state.zoom,
      },
      player: { enablePlayer: true, enableCursor: true, enableUserInteraction: true,
        soundFont: AT_CDN + "soundfont/sonivox.sf2", scrollElement: $("#score-wrap"), scrollMode: alphaTab.ScrollMode.Off },
    });
    state.api = api;
    api.error.on((e) => { $("#score-loading").hidden = false; $("#score-loading").textContent = "Notation error: " + ((e && e.message) || e); });
    api.renderFinished.on(() => { $("#score-loading").hidden = true; state.scoreReady = true; syncCursor(currentTime(), true); });
    api.beatMouseDown.on((beat) => { if (beat) seek(timeFromTick(beat.absolutePlaybackStart)); });
    api.playerPositionChanged.on((e) => { if (state.source === "synth") state.synthTime = timeFromTick(e.currentTick); });
    api.playerStateChanged.on((e) => { if (state.source === "synth") setPlaying(e.state === alphaTab.synth.PlayerState.Playing); });
    api.playerFinished.on(() => { if (state.source === "synth") setPlaying(false); });
    try { api.tex(tex); } catch (e) { $("#score-loading").textContent = "Notation error: " + e.message; }
  }
  function syncCursor(t, force) {
    const api = state.api; if (!api || !state.scoreReady || state.source === "synth") return;
    const tick = Math.round(tickFromTime(t));
    if (force || Math.abs(api.tickPosition - tick) > 5) api.tickPosition = tick;
    if ($("#follow").checked && state.playing && !$("#panel-tab").hidden) scrollToCursor();
  }
  function scrollToCursor() {
    const cur = document.querySelector("#score .at-cursor-bar"), wrap = $("#score-wrap");
    if (!cur) return;
    const cr = cur.getBoundingClientRect(), wr = wrap.getBoundingClientRect();
    if (!cr.height) return;
    const top = cr.top - wr.top + wrap.scrollTop, left = cr.left - wr.left + wrap.scrollLeft;
    if (top < wrap.scrollTop + 10 || top + cr.height > wrap.scrollTop + wrap.clientHeight - 10) wrap.scrollTo({ top: Math.max(0, top - 40), behavior: "smooth" });
    if (left < wrap.scrollLeft || left > wrap.scrollLeft + wrap.clientWidth - 120) wrap.scrollTo({ left: Math.max(0, left - 80), behavior: "smooth" });
  }
  segInit($("#position"), async (pos) => {
    if (!state.ctx.jobId) return;
    try {
      const res = await fetch(`api/jobs/${state.ctx.jobId}/retab`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ position: pos }) });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
      const r = await res.json();
      Object.assign(state.result, { alphatex: r.alphatex, first_bar: r.first_bar, position: r.position, learn: r.learn || state.result.learn });
      renderScoreKeep(); buildLearn(state.result.learn);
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
  // One <audio> per stem (low memory, pitch-preserving slow-down), routed through Web Audio
  // gain + analyser nodes. The first track is the clock; others are re-synced past 40 ms.
  const COLORS = { mix: "#e9ecf2", vocals: "#f472b6", guitar: "#f5a524", bass: "#2dd4bf", drums: "#60a5fa",
    piano: "#a78bfa", other: "#4ade80", tabsynth: "#fb923c", click: "#9aa3b5" };
  const DEFAULT_OFF = new Set(["click", "tabsynth"]);
  const mix = (state.mix = { tracks: [], ctx: null, ready: 0, syncTimer: 0 });
  window.musyMixer = mix;  // handy for debugging in the console

  function buildMixer(r) {
    teardownMixer();
    let defs = (r.tracks || []).filter((d) => fileUrl(d.url));
    if (!defs.length && fileUrl("mix.mp3") && (state.ctx.jobId || state.ctx.urls["mix.mp3"])) defs = [{ id: "mix", label: "Recording", url: "mix.mp3" }];
    mix.tracks = defs.map((d) => {
      const el = new Audio(); el.preload = "auto";
      el.preservesPitch = true; el.mozPreservesPitch = true; el.webkitPreservesPitch = true;
      el.src = fileUrl(d.url);
      const t = { ...d, el, vol: d.id === "click" ? 0.8 : 1, mute: DEFAULT_OFF.has(d.id), solo: false, gain: null, an: null, buf: null };
      el.addEventListener("canplaythrough", () => { if (!t.loaded) { t.loaded = true; mix.ready++; updateReady(); } }, { once: true });
      el.addEventListener("error", () => toast(`Couldn't load the ${d.label} track`));
      return t;
    });
    if (mix.tracks[0]) mix.tracks[0].el.addEventListener("ended", () => pause());
    $("#tracks").innerHTML = mix.tracks.map((t) => `
      <div class="track" data-id="${t.id}" style="--c:${COLORS[t.id] || "#999"}">
        <span class="tname"><i class="dot"></i>${esc(t.label)}</span>
        <button type="button" class="ms m" aria-pressed="${t.mute}" title="Mute">M</button>
        <button type="button" class="ms s" aria-pressed="false" title="Solo">S</button>
        <input type="range" class="vol" min="0" max="150" value="${Math.round(t.vol * 100)}" aria-label="${esc(t.label)} volume">
        <span class="meter" aria-hidden="true"><i></i></span>
      </div>`).join("");
    const ids = new Set(mix.tracks.map((t) => t.id));
    $$("#presets button").forEach((b) => {
      const need = { guitar: ["guitar"], noguitar: ["guitar"], checktab: ["tabsynth"], novocals: ["vocals"], rhythm: ["drums", "bass"] }[b.dataset.p] || [];
      b.hidden = need.some((n) => !ids.has(n)) || (b.dataset.p === "checktab" && !ids.has("guitar") && !ids.has("mix"));
      b.classList.remove("on");
    });
    $("#export-mix").hidden = mix.tracks.length < 2 || !state.ctx.jobId;
    $("#mixer-note").textContent = !mix.tracks.length ? "No audio tracks with this saved song: use the Score synth to hear the tab."
      : ids.has("drums") ? "Tip: “Check the tab” replaces the real guitar with the tab played by a guitar synth. If it sounds wrong somewhere, the tab is wrong there."
      : "This song was processed without separation: the recording, the tab synth and a click track.";
    updateReady(); applyGains();
  }
  function teardownMixer() {
    clearInterval(mix.syncTimer);
    for (const t of mix.tracks) { t.el.pause(); t.el.removeAttribute("src"); t.el.load(); try { t.src && t.src.disconnect(); } catch {} }
    mix.tracks = []; mix.ready = 0;
  }
  function updateReady() {
    const all = mix.tracks.length && mix.ready >= mix.tracks.length;
    const ok = state.source === "synth" || all;
    $("#play").disabled = !ok;
    $("#play").title = ok ? "" : `Loading tracks… ${mix.ready}/${mix.tracks.length}`;
  }
  function ensureGraph() {
    if (!(window.AudioContext || window.webkitAudioContext)) return;
    if (!mix.ctx) { try { mix.ctx = new (window.AudioContext || window.webkitAudioContext)(); } catch { return; } }
    for (const t of mix.tracks) {
      if (t.src) continue;
      try {
        t.src = mix.ctx.createMediaElementSource(t.el);
        t.gain = mix.ctx.createGain();
        t.an = mix.ctx.createAnalyser(); t.an.fftSize = 512; t.buf = new Float32Array(t.an.fftSize);
        t.src.connect(t.gain).connect(t.an).connect(mix.ctx.destination);
      } catch {}
    }
    applyGains();
  }
  function mixGain(t) {
    const anySolo = mix.tracks.some((x) => x.solo);
    if (anySolo) return t.solo ? t.vol : 0;
    return t.mute ? 0 : t.vol;
  }
  const effectiveGain = (t) => (state.source === "synth" ? 0 : mixGain(t));
  function applyGains() {
    for (const t of mix.tracks) {
      const g = effectiveGain(t);
      if (t.gain) { t.gain.gain.setTargetAtTime(g, mix.ctx.currentTime, 0.015); t.el.volume = 1; }
      else t.el.volume = Math.min(1, g);
      const row = document.querySelector(`.track[data-id="${t.id}"]`);
      if (row) row.classList.toggle("silent", g === 0);
    }
  }
  function syncTrackButtons() {
    $$(".track").forEach((row) => {
      const t = mix.tracks.find((x) => x.id === row.dataset.id);
      row.querySelector(".m").setAttribute("aria-pressed", String(t.mute));
      row.querySelector(".s").setAttribute("aria-pressed", String(t.solo));
    });
  }
  $("#tracks").addEventListener("click", (e) => {
    const b = e.target.closest("button.ms"); if (!b) return;
    const t = mix.tracks.find((x) => x.id === b.closest(".track").dataset.id);
    if (b.classList.contains("m")) t.mute = !t.mute; else t.solo = !t.solo;
    syncTrackButtons(); $$("#presets button").forEach((x) => x.classList.remove("on")); applyGains();
  });
  $("#tracks").addEventListener("input", (e) => {
    if (!e.target.classList.contains("vol")) return;
    const t = mix.tracks.find((x) => x.id === e.target.closest(".track").dataset.id);
    t.vol = +e.target.value / 100; applyGains();
  });
  const PRESETS = {
    all: (id) => !DEFAULT_OFF.has(id), guitar: (id) => id === "guitar", noguitar: (id) => id !== "guitar" && !DEFAULT_OFF.has(id),
    checktab: (id) => id !== "guitar" && id !== "mix" && id !== "click", novocals: (id) => id !== "vocals" && !DEFAULT_OFF.has(id),
    rhythm: (id) => id === "drums" || id === "bass",
  };
  function applyPreset(name) {
    for (const t of mix.tracks) { t.solo = false; t.mute = !PRESETS[name](t.id); }
    syncTrackButtons();
    $$("#presets button").forEach((x) => x.classList.toggle("on", x.dataset.p === name));
    applyGains();
  }
  $("#presets").addEventListener("click", (e) => { const b = e.target.closest("button[data-p]"); if (b) applyPreset(b.dataset.p); });
  $("#export-mix").addEventListener("click", async () => {
    const gains = {}; for (const t of mix.tracks) gains[t.id] = mixGain(t);
    const b = $("#export-mix"), label = b.querySelector("span"), old = label.textContent;
    b.disabled = true; label.textContent = "Rendering…";
    try {
      const res = await fetch(`api/jobs/${state.ctx.jobId}/mix`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ gains, format: "mp3" }) });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
      download(await res.blob(), `${state.result.title} - custom mix.mp3`);
    } catch (err) { toast("Export failed: " + err.message); }
    finally { b.disabled = false; label.textContent = old; }
  });
  function drawMeters() {
    if ($("#panel-mixer").hidden) return;
    for (const t of mix.tracks) {
      const bar = document.querySelector(`.track[data-id="${t.id}"] .meter i`); if (!bar) continue;
      let lvl = 0;
      if (t.an && state.playing) {
        t.an.getFloatTimeDomainData(t.buf);
        let s = 0; for (let i = 0; i < t.buf.length; i++) s += t.buf[i] * t.buf[i];
        lvl = Math.min(1, Math.max(0, (20 * Math.log10(Math.sqrt(s / t.buf.length) + 1e-9) + 54) / 54));
      }
      t.level = Math.max(lvl, (t.level || 0) * 0.86);
      bar.style.transform = `scaleX(${t.level.toFixed(3)})`;
    }
  }

  /* ------------------------------------------------------------------ transport */
  const master = () => mix.tracks[0] && mix.tracks[0].el;
  const currentTime = () => (state.source === "synth" ? state.synthTime : master() ? master().currentTime : 0);
  function setPlaying(p) { state.playing = p; $("#player").classList.toggle("playing", p); $("#play").setAttribute("aria-label", p ? "Pause" : "Play"); }
  function stopAll() {
    clearTimeout(state.countTimer); $("#count-overlay").hidden = true;
    teardownMixer(); if (state.api) try { state.api.stop(); } catch {}
    setPlaying(false); state.synthTime = 0; clearLoop();
  }
  function resync() {
    const m = master(); if (!m || !state.playing) return;
    for (const t of mix.tracks.slice(1)) if (Math.abs(t.el.currentTime - m.currentTime) > 0.04) t.el.currentTime = m.currentTime;
  }
  async function startPlayback() {
    const speed = +$("#speed").value;
    if (state.source === "synth") {
      if (!state.api || !state.scoreReady) return toast("Notation is still loading…");
      if (!state.api.isReadyForPlayback) return toast("Loading instrument sounds…");
      state.api.playbackSpeed = speed;
      state.api.tickPosition = Math.round(tickFromTime(state.synthTime));
      state.api.play();
      return;
    }
    if (!mix.tracks.length) return;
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
  // count-in: one bar of clicks at the song's tempo (and the chosen speed), then play
  function play() {
    if (!state.countIn) return startPlayback();
    ensureGraph();
    const ctx = mix.ctx;
    if (!ctx) return startPlayback();
    if (ctx.state === "suspended") ctx.resume();
    const speed = +$("#speed").value, beat = state.grid.period / speed, n = state.result.beats_per_bar || 4;
    const t0 = ctx.currentTime + 0.08, ov = $("#count-overlay");
    for (let i = 0; i < n; i++) {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.frequency.value = i === 0 ? 1600 : 1000;
      g.gain.setValueAtTime(0.0001, t0 + i * beat); g.gain.exponentialRampToValueAtTime(0.5, t0 + i * beat + 0.002);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + i * beat + 0.06);
      o.connect(g).connect(ctx.destination); o.start(t0 + i * beat); o.stop(t0 + i * beat + 0.08);
      setTimeout(() => { ov.hidden = false; ov.textContent = String(i + 1); }, (0.08 + i * beat) * 1000);
    }
    clearTimeout(state.countTimer);
    state.countTimer = setTimeout(() => { ov.hidden = true; startPlayback(); }, (0.08 + n * beat) * 1000);
  }
  function pause() {
    clearTimeout(state.countTimer); $("#count-overlay").hidden = true;
    if (state.source === "synth") { if (state.api) try { state.api.pause(); } catch {} }
    for (const t of mix.tracks) t.el.pause();
    clearInterval(mix.syncTimer);
    setPlaying(false);
  }
  function seek(t) {
    if (!state.result) return;
    t = Math.max(0, Math.min(t, state.result.duration || t));
    if (state.source === "synth") { state.synthTime = t; if (state.api && state.scoreReady) state.api.tickPosition = Math.round(tickFromTime(t)); }
    else { for (const tr of mix.tracks) tr.el.currentTime = t; syncCursor(t, true); }
    if ($("#follow").checked && !$("#panel-tab").hidden) setTimeout(scrollToCursor, 60);
    updateTimeUI(t);
  }
  function setSource(src) {
    const t = currentTime(), wasPlaying = state.playing;
    pause();
    state.source = src;
    $("#synth-btn").setAttribute("aria-pressed", String(src === "synth"));
    $("#panel-mixer").classList.toggle("dimmed", src === "synth");
    applyGains(); updateReady(); seek(t);
    if (wasPlaying) play();
  }
  $("#synth-btn").addEventListener("click", () => {
    if (state.source === "synth" && !mix.tracks.length) return toast("This saved song has no audio tracks: only the Score synth can play it.");
    setSource(state.source === "synth" ? "stems" : "synth");
  });
  $("#play").addEventListener("click", () => (state.playing ? pause() : play()));
  $("#speed").addEventListener("change", () => {
    const s = +$("#speed").value;
    for (const t of mix.tracks) t.el.playbackRate = s;
    if (state.api) state.api.playbackSpeed = s;
  });
  $("#countin").addEventListener("click", () => {
    state.countIn = !state.countIn; $("#countin").setAttribute("aria-pressed", String(state.countIn));
    toast(state.countIn ? "Count-in on: one bar of clicks before playing" : "Count-in off");
  });

  /* loops */
  function setLoop(a, b, msg) {
    if (b - a < 0.2) return;
    state.loop = { a, b };
    const d = state.result.duration || 1, el = $("#wave-loop");
    el.hidden = false; el.style.left = (a / d) * 100 + "%"; el.style.width = ((b - a) / d) * 100 + "%";
    $("#loop-off").hidden = false;
    toast(msg || `Looping ${fmt(a)} – ${fmt(b)}`);
  }
  function clearLoop() { state.loop = null; state.loopA = null; $("#wave-loop").hidden = true; $("#loop-off").hidden = true; }
  $("#loop-a").addEventListener("click", () => { state.loopA = currentTime(); toast(`Loop start ${fmt(state.loopA)}: press B at the end`); });
  $("#loop-b").addEventListener("click", () => {
    const b = currentTime(), a = state.loopA != null ? state.loopA : Math.max(0, b - 4);
    setLoop(Math.min(a, b), Math.max(a, b)); seek(state.loop.a);
  });
  $("#loop-bar").addEventListener("click", () => {
    const r = state.result, g = state.grid, bpb = r.beats_per_bar;
    const bar = Math.floor(g.toBeat(currentTime()) / bpb);
    setLoop(Math.max(0, g.toTime(bar * bpb)), g.toTime((bar + 2) * bpb)); seek(state.loop.a);
  });
  $("#loop-off").addEventListener("click", () => { clearLoop(); toast("Loop off"); });
  document.addEventListener("keydown", (e) => {
    if ($("#view-result").hidden || e.target.closest("input, select, textarea, button, [role=tab], dialog")) return;
    if (e.code === "Space") { e.preventDefault(); state.playing ? pause() : play(); }
    if (e.code === "ArrowLeft") seek(currentTime() - 5);
    if (e.code === "ArrowRight") seek(currentTime() + 5);
    if (e.key === "l" || e.key === "L") $("#loop-bar").click();
  });

  function updateTimeUI(t) {
    const r = state.result; if (!r) return;
    const pct = Math.min(100, (t / (r.duration || 1)) * 100);
    $("#t-cur").textContent = fmt(t);
    $("#wave-progress").style.width = pct + "%"; $("#wave-head").style.left = pct + "%";
    $$("[data-head]").forEach((h) => (h.style.left = pct + "%"));
    const bar = Math.floor(state.grid.toBeat(t) / r.beats_per_bar) - r.first_bar + 1;
    let ci = -1;
    for (let i = 0; i < state.chords.length; i++) if (state.chords[i].start <= t && t < state.chords[i].end) { ci = i; break; }
    if (ci !== state.lastChord) {
      $$(".chord-seg.on").forEach((x) => x.classList.remove("on"));
      if (ci >= 0) { const el = document.querySelector(`.chord-seg[data-i="${ci}"]`); if (el) el.classList.add("on"); }
      $("#now-chord").textContent = ci >= 0 ? state.chords[ci].label : "—";
      state.lastChord = ci;
    }
    const sec = (state.sections || []).find((s) => s.start <= t && t < s.end);
    $("#t-bar").textContent = bar >= 1 ? `Bar ${bar}${sec ? " · " + sec.name : ""}${ci >= 0 ? " · " + state.chords[ci].label : ""}` : "";
  }
  function frame() {
    if (state.result && !$("#view-result").hidden) {
      const t = currentTime();
      if (state.loop && state.playing && (t >= state.loop.b || t < state.loop.a - 0.5)) seek(state.loop.a);
      updateTimeUI(t);
      if (state.playing) syncCursor(t, false);
      drawMeters();
    }
    requestAnimationFrame(frame);
  }

  /* waveform */
  $("#wave").addEventListener("click", (e) => { const r = $("#wave").getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * state.result.duration); });
  async function loadWave() {
    state.peaks = null; drawWave();
    const url = fileUrl("mix.mp3"); if (!url) return;
    try {
      const buf = await (await fetch(url)).arrayBuffer();
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const audio = await ctx.decodeAudioData(buf); ctx.close();
      const ch = audio.getChannelData(0), n = 1200, step = Math.floor(ch.length / n) || 1, peaks = new Float32Array(n);
      for (let i = 0; i < n; i++) { let m = 0; for (let j = i * step, e = Math.min(ch.length, j + step); j < e; j += 8) m = Math.max(m, Math.abs(ch[j])); peaks[i] = m; }
      const mx = Math.max(...peaks) || 1; state.peaks = peaks.map((p) => p / mx);
    } catch { state.peaks = null; }
    drawWave();
  }
  function drawWave() {
    const c = $("#wave-canvas"), dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight; if (!w) return;
    c.width = w * dpr; c.height = h * dpr;
    const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const bars = Math.floor(w / 3);
    g.fillStyle = "rgba(154,163,181,.5)";
    for (let i = 0; i < bars; i++) {
      const p = state.peaks ? state.peaks[Math.floor((i / bars) * state.peaks.length)] : 0.12, bh = Math.max(2, p * (h - 6));
      g.fillRect(i * 3, (h - bh) / 2, 2, bh);
    }
  }
  window.addEventListener("resize", () => { clearTimeout(state.rz); state.rz = setTimeout(drawWave, 120); });

  /* ------------------------------------------------------------------ save + library */
  async function refreshLibCount() {
    const n = Lib ? await Lib.count().catch(() => 0) : 0;
    $("#lib-count").hidden = !n; $("#lib-count").textContent = n;
  }
  $("#save-btn").addEventListener("click", () => {
    if (!Lib) return toast("This browser can't store songs.");
    const audioTracks = (state.result.tracks || []).length;
    $("#save-size").textContent = state.ctx.jobId
      ? `All ${audioTracks || 1} audio tracks, to play and mix it later (several MB per minute of music).`
      : "Not available: this song has no audio on the server any more.";
    $("#save-dialog").querySelector('input[value="audio"]').disabled = !state.ctx.jobId;
    $("#save-dialog").querySelector('input[value="tab"]').checked = true;
    $("#save-dialog").showModal();
  });
  $("#save-dialog").addEventListener("close", async () => {
    if ($("#save-dialog").returnValue !== "save") return;
    const withAudio = $("#save-dialog").querySelector('input[value="audio"]').checked;
    const r = state.result, btn = $("#save-btn"), label = btn.querySelector("span");
    btn.disabled = true; label.textContent = "Saving…";
    try {
      const get = async (name) => { const u = fileUrl(name); if (!u) return null; const res = await fetch(u); return res.ok ? res.blob() : null; };
      const entry = { title: r.title, jobId: state.ctx.jobId || null, result: r, tabText: $("#tab-text").textContent,
        midi: await get("guitar.mid"), audio: null };
      if (withAudio) {
        entry.audio = {};
        for (const name of ["mix.mp3", ...(r.tracks || []).map((t) => t.url)]) {
          const b = await get(name); if (b) entry.audio[name] = b;
        }
      }
      const saved = await Lib.save(entry);
      toast(`Saved to your library${withAudio ? ` with audio (${mb(saved.size)})` : ""}`);
      refreshLibCount();
    } catch (e) { toast("Couldn't save: " + e.message); }
    finally { btn.disabled = false; label.textContent = "Save"; }
  });

  async function renderLibrary() {
    let items = [];
    try { items = await Lib.list(); } catch (e) { toast(e.message); }
    $("#lib-empty").hidden = items.length > 0;
    $("#lib-grid").innerHTML = items.map((it) => {
      const r = it.result || {}, key = (r.learn && r.learn.key && r.learn.key.name) || "";
      return `<article class="lib-item card" data-id="${esc(it.id)}">
        <a class="lib-open" href="#/saved/${esc(it.id)}"><h3>${esc(it.title)}</h3>
          <p class="fine">${[key, r.tempo ? Math.round(r.tempo) + " BPM" : "", fmt(r.duration)].filter(Boolean).map(esc).join(" · ")}</p>
          <p class="fine">Saved ${new Date(it.savedAt).toLocaleString()} · ${it.hasAudio ? "with audio · " + mb(it.size) : "tab only"}</p></a>
        <div class="lib-actions">
          <a class="btn small primary" href="#/saved/${esc(it.id)}">Open</a>
          <button class="btn small ghost" data-act="export" type="button">Export</button>
          <button class="btn small ghost danger" data-act="delete" type="button">Delete</button>
        </div></article>`;
    }).join("");
    refreshLibCount();
  }
  $("#lib-grid").addEventListener("click", async (e) => {
    const b = e.target.closest("button[data-act]"); if (!b) return;
    const id = b.closest(".lib-item").dataset.id, title = b.closest(".lib-item").querySelector("h3").textContent;
    if (b.dataset.act === "export") download(await Lib.exportFile(id), `${title}.musy`);
    if (b.dataset.act === "delete" && confirm(`Delete “${title}” from your library?`)) { await Lib.remove(id); renderLibrary(); toast("Deleted"); }
  });
  $("#import-file").addEventListener("change", async (e) => {
    const f = e.target.files[0]; e.target.value = ""; if (!f) return;
    try { const s = await Lib.importFile(f); toast(`Imported “${s.title}”`); renderLibrary(); }
    catch (err) { toast(err.message); }
  });
  async function openSaved(id) {
    let entry;
    try { entry = await Lib.get(id); } catch {}
    if (!entry) { toast("That song isn't in your library any more."); location.hash = "#/library"; return; }
    const urls = {};
    for (const [name, blob] of Object.entries(entry.audio || {})) urls[name] = URL.createObjectURL(blob);
    if (entry.midi) urls["guitar.mid"] = URL.createObjectURL(entry.midi);
    let jobId = null;  // the server may still hold the original analysis: then everything works
    if (entry.jobId) {
      try { const res = await fetch(`api/jobs/${entry.jobId}`); if (res.ok && (await res.json()).status === "done") jobId = entry.jobId; } catch {}
    }
    state.jobId = jobId;
    showResult(entry.result, { jobId, urls: jobId ? {} : urls, saved: entry });
  }

  /* ------------------------------------------------------------------ boot */
  initUpload();
  loadDemos();
  refreshLibCount();
  loadConfig().then(route);
  frame();
})();
