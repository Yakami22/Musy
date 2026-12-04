/* Song library stored in this browser (IndexedDB). Exposes window.MusyLibrary.
   An entry: {id, title, savedAt, jobId, result, tabText, midi: Blob|null,
              audio: {fileName: Blob} | null, size} */
(() => {
  "use strict";
  const DB = "musy", STORE = "songs", VERSION = 1;
  let dbp = null;

  function db() {
    if (dbp) return dbp;
    dbp = new Promise((resolve, reject) => {
      if (!window.indexedDB) return reject(new Error("This browser can't store songs (no IndexedDB)."));
      let req;
      try { req = indexedDB.open(DB, VERSION); } catch (e) { return reject(e); }
      req.onupgradeneeded = () => {
        const d = req.result;
        if (!d.objectStoreNames.contains(STORE)) d.createObjectStore(STORE, { keyPath: "id" }).createIndex("savedAt", "savedAt");
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("Couldn't open the library"));
    });
    dbp.catch(() => { dbp = null; });
    return dbp;
  }
  function tx(mode, fn) {
    return db().then((d) => new Promise((resolve, reject) => {
      const t = d.transaction(STORE, mode), store = t.objectStore(STORE);
      let out;
      Promise.resolve(fn(store)).then((v) => { out = v; });
      t.oncomplete = () => resolve(out);
      t.onerror = () => reject(t.error || new Error("Library error"));
      t.onabort = () => reject(t.error || new Error("Library write was refused (storage full?)"));
    }));
  }
  const req2p = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });

  const api = {
    async save(entry) {
      entry.id = entry.id || `s${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
      entry.savedAt = entry.savedAt || Date.now();
      entry.size = (entry.audio ? Object.values(entry.audio).reduce((a, b) => a + (b ? b.size : 0), 0) : 0)
        + JSON.stringify(entry.result || {}).length;
      await tx("readwrite", (s) => s.put(entry));
      return entry;
    },
    list() {  // newest first; without the audio blobs
      return tx("readonly", (s) => req2p(s.getAll())).then((all) => (all || [])
        .map(({ audio, midi, ...rest }) => ({ ...rest, hasAudio: !!audio }))
        .sort((a, b) => b.savedAt - a.savedAt));
    },
    get(id) { return tx("readonly", (s) => req2p(s.get(id))); },
    remove(id) { return tx("readwrite", (s) => s.delete(id)); },
    count() { return tx("readonly", (s) => req2p(s.count())).catch(() => 0); },

    /* .musy export: the analysis and tab as JSON (audio stays out: stems are large) */
    async exportFile(id) {
      const e = await api.get(id);
      const midi = e.midi ? await blobToBase64(e.midi) : null;
      return new Blob([JSON.stringify({ format: "musy", version: 1, title: e.title, savedAt: e.savedAt,
        result: e.result, tabText: e.tabText, midi })], { type: "application/json" });
    },
    async importFile(file) {
      let data;
      try { data = JSON.parse(await file.text()); } catch { throw new Error("That file isn't a Musy song (.musy)."); }
      if (!data || data.format !== "musy" || !data.result || !data.result.alphatex) throw new Error("That file isn't a Musy song (.musy).");
      return api.save({ title: data.title || data.result.title || "Imported song", result: data.result,
        tabText: data.tabText || "", midi: data.midi ? base64ToBlob(data.midi, "audio/midi") : null,
        audio: null, jobId: null, savedAt: Date.now() });
    },
  };

  function blobToBase64(b) {
    return new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(String(r.result).split(",")[1]); r.onerror = rej; r.readAsDataURL(b); });
  }
  function base64ToBlob(b64, type) {
    const bin = atob(b64), arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return new Blob([arr], { type });
  }
  window.MusyLibrary = api;
})();
