/* Chord diagrams and fretboard drawings (SVG strings). Exposes window.MusyChords. */
(() => {
  "use strict";
  const NAMES = { C: 0, "C#": 1, Db: 1, D: 2, "D#": 3, Eb: 3, E: 4, F: 5, "F#": 6, Gb: 6, G: 7, "G#": 8, Ab: 8, A: 9, "A#": 10, Bb: 10, B: 11 };
  const OPEN_E = 4, OPEN_A = 9;
  // open-position shapes, low E -> high e (-1 = don't play)
  const OPEN = {
    C: [-1, 3, 2, 0, 1, 0], C7: [-1, 3, 2, 3, 1, 0], D: [-1, -1, 0, 2, 3, 2], Dm: [-1, -1, 0, 2, 3, 1],
    D7: [-1, -1, 0, 2, 1, 2], Dm7: [-1, -1, 0, 2, 1, 1], E: [0, 2, 2, 1, 0, 0], Em: [0, 2, 2, 0, 0, 0],
    E7: [0, 2, 0, 1, 0, 0], Em7: [0, 2, 0, 0, 0, 0], G: [3, 2, 0, 0, 0, 3], G7: [3, 2, 0, 0, 0, 1],
    A: [-1, 0, 2, 2, 2, 0], Am: [-1, 0, 2, 2, 1, 0], A7: [-1, 0, 2, 0, 2, 0], Am7: [-1, 0, 2, 0, 1, 0],
    B7: [-1, 2, 1, 2, 0, 2],
  };
  // movable barre shapes: offsets from the barre fret
  const E_SHAPE = { "": [0, 2, 2, 1, 0, 0], m: [0, 2, 2, 0, 0, 0], 7: [0, 2, 0, 1, 0, 0], m7: [0, 2, 0, 0, 0, 0] };
  const A_SHAPE = { "": [-1, 0, 2, 2, 2, 0], m: [-1, 0, 2, 2, 1, 0], 7: [-1, 0, 2, 0, 2, 0], m7: [-1, 0, 2, 0, 1, 0] };

  function parse(label) {
    if (!label || label === "N") return null;
    const root = label.length > 1 && "#b".includes(label[1]) ? label.slice(0, 2) : label[0];
    if (!(root in NAMES)) return null;
    let q = label.slice(root.length);
    if (!["", "m", "7", "m7"].includes(q)) q = q.startsWith("m") ? "m" : "";
    return { root, pc: NAMES[root], q };
  }

  /* -> {frets: [6], barre: fret|null, name} */
  function voicing(label) {
    const p = parse(label); if (!p) return null;
    const canonical = Object.keys(OPEN).find((k) => { const c = parse(k); return c.pc === p.pc && c.q === p.q; });
    if (canonical) return { frets: OPEN[canonical], barre: null, name: label };
    const e = (p.pc - OPEN_E + 12) % 12 || 12, a = (p.pc - OPEN_A + 12) % 12 || 12;
    const useE = e <= a;
    const r = useE ? e : a, shape = (useE ? E_SHAPE : A_SHAPE)[p.q];
    return { frets: shape.map((o) => (o < 0 ? -1 : r + o)), barre: r, name: label };
  }

  /* chord box SVG */
  function diagram(label) {
    const v = voicing(label); if (!v) return "";
    const played = v.frets.filter((f) => f > 0);
    const lo = played.length ? Math.min(...played) : 1, hi = played.length ? Math.max(...played) : 1;
    const base = hi <= 4 ? 1 : lo;               // first fret shown
    const W = 128, H = 150, x0 = 32, y0 = 34, sw = 16, fh = 22, frets = 5;
    let s = `<svg class="chord-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label} chord diagram">`;
    // nut or position label
    if (base === 1) s += `<rect x="${x0 - 1}" y="${y0 - 4}" width="${sw * 5 + 2}" height="4" class="nut"/>`;
    else s += `<text x="${x0 - 9}" y="${y0 + fh * 0.65}" class="fr" text-anchor="end">${base}fr</text>`;
    for (let i = 0; i <= frets; i++) s += `<line x1="${x0}" x2="${x0 + sw * 5}" y1="${y0 + i * fh}" y2="${y0 + i * fh}" class="fret"/>`;
    for (let i = 0; i < 6; i++) s += `<line x1="${x0 + i * sw}" x2="${x0 + i * sw}" y1="${y0}" y2="${y0 + frets * fh}" class="str"/>`;
    if (v.barre && v.barre >= base) {
      const strings = v.frets.map((f, i) => (f === v.barre ? i : -1)).filter((i) => i >= 0);
      if (strings.length >= 2) {
        const a = Math.min(...strings), b = Math.max(...strings), y = y0 + (v.barre - base + 0.5) * fh;
        s += `<rect x="${x0 + a * sw - 6}" y="${y - 6}" width="${(b - a) * sw + 12}" height="12" rx="6" class="dot"/>`;
      }
    }
    v.frets.forEach((f, i) => {
      const x = x0 + i * sw;
      if (f < 0) s += `<text x="${x}" y="${y0 - 10}" class="xo" text-anchor="middle">×</text>`;
      else if (f === 0) s += `<circle cx="${x}" cy="${y0 - 14}" r="4" class="open"/>`;
      else if (!(v.barre && f === v.barre && v.frets.filter((g) => g === f).length >= 2))
        s += `<circle cx="${x}" cy="${y0 + (f - base + 0.5) * fh}" r="6" class="dot"/>`;
    });
    return s + "</svg>";
  }

  /* horizontal fretboard with highlighted positions (high e on top) */
  function fretboard(positions, from, to, labels) {
    from = Math.max(0, from); to = Math.max(from + 3, to);
    const n = to - from + 1, W = 60 + n * 46, H = 150, x0 = 40, y0 = 18, sh = 22, fw = 46;
    const sx = (f) => x0 + (f - from + 0.5) * fw, sy = (s) => y0 + (5 - s) * sh;
    let s = `<svg class="fretboard" viewBox="0 0 ${W} ${H}" role="img" aria-label="Fretboard, frets ${from} to ${to}">`;
    s += `<rect x="${x0}" y="${y0 - 6}" width="${n * fw}" height="${sh * 5 + 12}" rx="6" class="fb-wood"/>`;
    [3, 5, 7, 9, 15, 17].forEach((f) => { if (f >= from && f <= to) s += `<circle cx="${sx(f)}" cy="${y0 + sh * 2.5}" r="5" class="inlay"/>`; });
    if (12 >= from && 12 <= to) s += `<circle cx="${sx(12)}" cy="${y0 + sh * 1.5}" r="5" class="inlay"/><circle cx="${sx(12)}" cy="${y0 + sh * 3.5}" r="5" class="inlay"/>`;
    // the wire after cell f is fret f (the nut when f = 0); the open-string cell has no wire before it
    for (let f = from; f <= to; f++) {
      const x = x0 + (f - from + 1) * fw;
      s += `<line x1="${x}" x2="${x}" y1="${y0 - 6}" y2="${y0 + sh * 5 + 6}" class="${f === 0 ? "nut-line" : "fret"}"/>`;
    }
    for (let i = 0; i < 6; i++) s += `<line x1="${x0}" x2="${x0 + n * fw}" y1="${sy(i)}" y2="${sy(i)}" class="str" style="stroke-width:${1 + (5 - i) * 0.25}"/>`;
    ["E", "A", "D", "G", "B", "e"].forEach((name, i) => (s += `<text x="${x0 - 12}" y="${sy(i) + 4}" class="sname" text-anchor="middle">${name}</text>`));
    for (let f = from; f <= to; f++) s += `<text x="${sx(f)}" y="${H - 6}" class="fnum" text-anchor="middle">${f}</text>`;
    for (const p of positions) {
      if (p.fret < from || p.fret > to) continue;
      s += `<circle cx="${sx(p.fret)}" cy="${sy(p.string)}" r="9" class="${p.root ? "pos root" : "pos"}"/>`;
      if (labels) s += `<text x="${sx(p.fret)}" y="${sy(p.string) + 4}" class="plabel" text-anchor="middle">${labels(p)}</text>`;
    }
    return s + "</svg>";
  }

  window.MusyChords = { voicing, diagram, fretboard, parse };
})();
