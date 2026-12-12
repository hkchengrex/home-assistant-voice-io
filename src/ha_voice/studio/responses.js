(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const SEVERITY = {fail: 0, warn: 1, info: 2};
  const ISSUE_LABELS = {
    silent: "Silent", frame_limit: "Frame limit", missing_start: "Missing start", missing_end: "Missing end",
    missing_middle: "Missing middle", extra: "Extra words", substitute: "Different sound",
    nonverbal_dropped: "Nonverbal not heard", nonverbal_changed: "Nonverbal changed", abrupt_end: "Abrupt end",
    clipping: "Clipping", long_silence: "Long silence", unknown_tag: "Unknown tag", high_pitch: "High pitch",
  };
  const CONTROL_FIELDS = ["temperature", "top_p", "top_k", "max_frames", "seed", "takes"];
  const MAX_REFERENCES = 3;
  const MAX_SEED = 4294967295;
  const MAX_UPLOAD = 10 * 1024 * 1024;

  let data = null;
  let pendingActions = 0;
  let lastFull = 0;
  let pollTimer = 0;
  const ui = {
    group: "",
    selected: new Set(),          // phrase ids chosen for generation
    editing: new Map(),           // phrase id -> unsaved text
    refEditing: new Map(),        // reference id -> {name, transcript}
    formRefs: [],                 // ordered reference ids in the form
    formDirty: false,
    formSaved: "",                // JSON of the saved controls last loaded into the form
    current: null,                // selected take id
    notes: new Map(),             // take id -> unsaved note
    revealedLines: new Set(),
    revealedTakes: new Set(),
    blind: null,                  // Map take id -> shuffle key while blind mode is on
    jobsExpanded: false,
    lastTagTarget: null,
    signatures: {},
  };
  const cards = new Map();        // take id -> {sig, node}
  const blocks = new Map();       // line key -> {sig, node, header, body, toggle}

  // ---------- small helpers ----------
  function h(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (["value", "checked", "disabled", "hidden", "tabIndex", "maxLength", "rows", "open", "selected"].includes(key)) node[key] = value;
      else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    for (const child of children.flat(Infinity)) {
      if (child === null || child === undefined || child === false) continue;
      add(node, child);
    }
    return node;
  }
  function kids(list) { return list.flat(Infinity).filter(k => k !== null && k !== undefined && k !== false); }
  function add(node, ...children) { node.append(...kids(children)); }
  function replace(node, ...children) { node.replaceChildren(...kids(children)); }
  function notice(text, error = false) {
    $("notice").textContent = text;
    $("notice").dataset.error = String(error);
    // The notice sits at the top of the page; repeat it near the bottom edge when it is scrolled away.
    const toast = $("toast");
    clearTimeout(ui.toastTimer);
    const box = $("notice").getBoundingClientRect();
    if (!text || (box.bottom > 0 && box.top < innerHeight)) { toast.hidden = true; return; }
    toast.textContent = text;
    toast.dataset.error = String(error);
    toast.hidden = false;
    ui.toastTimer = setTimeout(() => { toast.hidden = true; }, error ? 10000 : 5000);
  }
  function requestId() {
    if (crypto.randomUUID) return crypto.randomUUID().replaceAll("-", "");
    return Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
  }
  function plural(count, word, many = `${word}s`) { return `${count} ${count === 1 ? word : many}`; }
  function percent(part, whole) { return whole ? `${Math.round(part / whole * 100)}%` : "—"; }
  function seconds(value) { return `${Number(value).toFixed(1)} s`; }
  function groupLabel(name) { return name.replaceAll("_", " "); }
  function frameSeconds() { return data?.limits?.frame_seconds || 2048 / 44100; }
  function byId(list, id) { return list.find(item => item.id === id); }
  function knownTags() { return new Set([...(data?.tags?.style || []), ...(data?.tags?.sound || [])]); }
  function isTyping(node) {
    return node instanceof Element && node.matches("textarea, select, [contenteditable], input:not([type=checkbox]):not([type=radio]):not([type=button]):not([type=submit])");
  }

  // Inline tags: [優しく] inside the line text.
  function tagProblems(text) {
    const problems = [];
    let depth = 0;
    for (const char of text) {
      depth += char === "[" ? 1 : char === "]" ? -1 : 0;
      if (depth < 0 || depth > 1) { problems.push("Square brackets are nested or unmatched."); break; }
    }
    if (depth === 1) problems.push("An inline tag is not closed with ].");
    const known = knownTags();
    const unknown = [...text.matchAll(/\[([^[\]]+)\]/g)].map(m => m[1].trim()).filter(tag => !known.has(tag));
    if (unknown.length) problems.push(`${unknown.map(t => `[${t}]`).join(" ")} ${unknown.length === 1 ? "is not a documented tag" : "are not documented tags"} and may be read aloud.`);
    return problems;
  }
  function lineText(text) {
    const known = knownTags();
    const sound = new Set(data?.tags?.sound || []);
    const out = h("span", {class: "line-text"});
    let last = 0;
    for (const match of text.matchAll(/\[([^[\]]+)\]/g)) {
      if (match.index > last) add(out, text.slice(last, match.index));
      const tag = match[1].trim();
      const kind = !known.has(tag) ? "unknown" : sound.has(tag) ? "sound" : "style";
      add(out, h("span", {class: `tag-chip tag-${kind}`, title: kind === "unknown" ? "Not a documented tag; it may be read aloud" : kind === "sound" ? "Sound tag" : "Style tag"}, match[0]));
      last = match.index + match[0].length;
    }
    if (last < text.length) add(out, text.slice(last));
    return out;
  }
  function showWarning(node, problems) {
    node.hidden = !problems.length;
    node.textContent = problems.join(" ");
  }

  // ---------- server ----------
  async function readJson(response) {
    const text = await response.text();
    if (!text) return {};
    try { return JSON.parse(text); } catch { return {error: `Unexpected reply (${response.status})`}; }
  }
  async function post(action, payload, binary = false) {
    pendingActions += 1;
    try {
      const response = await fetch(`/api/responses/${action}`, {
        method: "POST",
        headers: {"X-Voice-IO": "response-studio", "Content-Type": binary ? "application/octet-stream" : "application/json"},
        body: binary ? payload : JSON.stringify(payload),
      });
      const result = await readJson(response);
      if (!response.ok) {
        await refresh(true).catch(() => {});
        throw new Error(result.error || `Request failed (${response.status})`);
      }
      await refresh();
      return result;
    } finally {
      pendingActions -= 1;
    }
  }
  let refreshing = Promise.resolve();
  function refresh(full = false) {
    const run = refreshing.then(async () => {
      const path = full || !data ? "state" : `state?since=${encodeURIComponent(data.revision)}`;
      const response = await fetch(`/api/responses/${path}`, {cache: "no-store"});
      if (response.status === 204) return;
      const body = await readJson(response);
      if (!response.ok) throw new Error(body.error || `Could not load the workspace (${response.status})`);
      if (full || !data) lastFull = Date.now();
      update(body);
    });
    refreshing = run.catch(() => {});
    return run;
  }
  let actionChain = Promise.resolve();
  function queue(fn) {
    const run = actionChain.then(fn);
    actionChain = run.catch(() => {});
    return run.catch(error => { notice(error.message, true); });
  }
  async function perform(node, fn) {
    if (node.dataset.busy) return;
    node.dataset.busy = "true";
    node.disabled = true;
    try { await queue(fn); } finally {
      delete node.dataset.busy;
      node.disabled = false;
      if (data) { renderSummary(); renderPublish(); }
    }
  }
  function actionButton(label, fn, options = {}) {
    const node = h("button", {type: "button", class: options.cls || "secondary-button", title: options.title, "data-key": options.key, "aria-label": options.label}, label);
    node.addEventListener("click", event => { event.stopPropagation(); perform(node, fn); });
    if (options.disabled) node.disabled = true;
    return node;
  }
  function activity() {
    if (!data) return false;
    return data.busy || data.jobs.some(j => ["queued", "running"].includes(j.status))
      || data.candidates.some(c => ["queued", "running"].includes(c.check_state));
  }
  function schedulePoll() {
    clearTimeout(pollTimer);
    pollTimer = setTimeout(async () => {
      if (!pendingActions) {
        try {
          // `since` skips unchanged data; an occasional full read picks up checker and process status.
          await refresh(Date.now() - lastFull > 15000);
          if ($("notice").dataset.stale === "true") { $("notice").dataset.stale = "false"; notice("Connection restored."); }
        } catch (error) {
          $("notice").dataset.stale = "true";
          notice(`Could not refresh the workspace: ${error.message}`, true);
        }
      }
      schedulePoll();
    }, activity() ? 1500 : 5000);
  }

  // ---------- audio ----------
  const player = new Audio();
  player.preload = "auto";
  let playing = null;
  let pendingSeek = null;
  function togglePlay(id, url, at = null) {
    if (playing === id && at === null) {
      if (player.paused) player.play().catch(playError); else player.pause();
      return;
    }
    if (playing !== id) { playing = id; pendingSeek = null; player.src = url; }
    if (at !== null) {
      if (player.readyState >= 1) player.currentTime = at; else pendingSeek = at;
    }
    player.play().catch(playError);
    syncPlayer();
  }
  function playError(error) {
    if (error.name !== "AbortError") notice(`Could not play the audio: ${error.message}`, true);
  }
  function syncPlayer() {
    for (const node of document.querySelectorAll("[data-play]")) {
      const active = node.dataset.play === playing && !player.paused;
      node.textContent = active ? "Pause" : "Play";
      node.setAttribute("aria-pressed", String(active));
    }
    for (const bar of document.querySelectorAll("[data-progress]")) {
      const fraction = bar.dataset.progress === playing && player.duration ? player.currentTime / player.duration : 0;
      bar.firstElementChild.style.width = `${Math.min(100, fraction * 100)}%`;
    }
  }
  player.addEventListener("loadedmetadata", () => {
    if (pendingSeek !== null) { player.currentTime = pendingSeek; pendingSeek = null; }
  });
  for (const name of ["play", "pause", "ended", "timeupdate", "emptied"]) player.addEventListener(name, syncPlayer);
  function playButton(id, url, label) {
    const node = h("button", {type: "button", class: "play-button", "data-play": id, "aria-pressed": "false", "aria-label": label, "data-key": `play-${id}`}, "Play");
    node.addEventListener("click", event => { event.stopPropagation(); togglePlay(id, url); });
    return node;
  }

  // ---------- focus preservation ----------
  function preserveFocus(fn) {
    const active = document.activeElement;
    const key = active?.dataset?.key;
    let selection = null;
    try {
      if (active && typeof active.selectionStart === "number") selection = [active.selectionStart, active.selectionEnd, active.selectionDirection];
    } catch { selection = null; }
    fn();
    if (!key || (active && active.isConnected)) return;
    const next = document.querySelector(`[data-key="${CSS.escape(key)}"]`);
    if (!next) return;
    next.focus({preventScroll: true});
    if (selection && typeof next.setSelectionRange === "function") {
      try { next.setSelectionRange(...selection); } catch { /* not a text field */ }
    }
  }
  function reconcile(container, nodes) {
    let index = 0;
    for (const node of nodes) {
      const at = container.children[index];
      if (at !== node) container.insertBefore(node, at || null);
      index += 1;
    }
    while (container.children.length > nodes.length) container.lastElementChild.remove();
  }
  function changed(name, value) {
    const signature = JSON.stringify(value);
    if (ui.signatures[name] === signature) return false;
    ui.signatures[name] = signature;
    return true;
  }

  // ---------- labels ----------
  function jobNumber(job) { return data.jobs.indexOf(job) + 1; }
  function ownerLabel(job) {
    const studios = Object.values(data.processes || {}).filter(p => p.kind === "studio").length;
    if (job.owner) {
      const process = data.processes?.[job.owner];
      if (!process) return job.origin === "cli" ? "agent CLI run (not responding)" : "Studio (not responding)";
      if (process.kind === "cli") return "agent CLI run";
      return studios > 1 ? `a Studio (pid ${process.pid})` : "this Studio";
    }
    return job.origin === "cli" ? "agent CLI run" : "Studio";
  }
  function jobName(job) { return `Job ${jobNumber(job)} (${ownerLabel(job)})`; }
  function referenceNames(refs) {
    if (!refs?.length) return "no reference";
    return refs.map(ref => byId(data.references, ref.id)?.name || "removed reference").join(" + ");
  }
  function controlsSummary(controls) {
    if (!controls || !("caption" in controls)) return "OmniVoice settings";
    const parts = [referenceNames(controls.references)];
    // A job whose lines have their own captions lists them in `captions` (one per take).
    const captions = Array.isArray(controls.captions) ? [...new Set(controls.captions)] : null;
    if (captions && captions.length > 1) parts.push(`${captions.length} captions: ${captions.map(c => c ? `“${c}”` : "none").join(" / ")}`);
    else parts.push(controls.caption ? `“${controls.caption}”` : "no caption");
    parts.push(`temperature ${controls.temperature}`, `top-p ${controls.top_p}`, `top-k ${controls.top_k}`, `${controls.max_frames} frames`);
    if (controls.seed !== -1 && controls.seed !== undefined) parts.push(`seed ${controls.seed}`);
    return parts.join(" · ");
  }
  function comparableControls(take) {
    if (take.backend !== "drama") return null;
    const s = take.settings;
    return {references: (s.references || []).map(r => r.id), caption: s.caption, temperature: s.temperature, top_p: s.top_p, top_k: s.top_k, max_frames: s.max_frames};
  }
  function controlKey(take) { const c = comparableControls(take); return c ? JSON.stringify(c) : "omnivoice"; }
  function checkStatus(take) { return take.check_state === "done" && take.check ? take.check.status : null; }
  // Only a rejection collapses a take. A failed check is a hint (it can be wrong, e.g.
  // on an English line), so those takes stay in view with their red badge.
  function isHiddenByDefault(take) { return take.status === "rejected"; }

  // ---------- render: groups and lines ----------
  function allGroups() {
    const names = data.groups.map(g => g.name);
    for (const item of [...data.phrases, ...data.candidates]) if (!names.includes(item.group)) names.push(item.group);
    return names;
  }
  function renderGroups() {
    const names = allGroups();
    if (!names.includes(ui.group)) ui.group = names[0] || "";
    if (changed("groups", names)) {
      $("group").replaceChildren(...names.map(name => h("option", {value: name}, groupLabel(name))));
      const current = $("filter-group").value || "all";
      $("filter-group").replaceChildren(h("option", {value: "all"}, "All groups"), ...names.map(name => h("option", {value: name}, groupLabel(name))));
      $("filter-group").value = names.includes(current) ? current : "all";
    }
    $("group").value = ui.group;
    const info = data.groups.find(g => g.name === ui.group);
    const commands = (info?.commands || []).filter(c => c.utterance !== "(event)");
    $("group-context").textContent = !info ? "This group is no longer in the configuration." : commands.length ? `Replies to: ${commands.map(c => `${c.name} (“${c.utterance}”)`).join(", ")}` : ui.group === "start" ? "Wake-phrase acknowledgement" : "Event response";
  }
  function phraseStats(phrase) {
    const takes = data.candidates.filter(c => c.phrase_id === phrase.id);
    if (!takes.length) return "No takes yet";
    const kept = takes.filter(c => c.status === "kept").length;
    const failed = takes.filter(c => checkStatus(c) === "fail").length;
    return [plural(takes.length, "take"), kept && `${kept} kept`, failed && `${failed} failed check`].filter(Boolean).join(" · ");
  }
  function renderPhrases() {
    const phrases = data.phrases.filter(p => p.group === ui.group && (!p.archived || $("show-archived").checked));
    for (const id of [...ui.selected]) {
      const phrase = byId(data.phrases, id);
      if (!phrase || phrase.archived || phrase.group !== ui.group) ui.selected.delete(id);
    }
    const stats = phrases.map(phraseStats);
    if (!changed("phrases", [ui.group, phrases, stats, [...ui.selected], [...ui.editing.keys()], data.tags])) return;
    const rows = phrases.map((phrase, index) => {
      const row = h("div", {class: `phrase-row${phrase.archived ? " archived" : ""}`});
      const checkbox = h("input", {type: "checkbox", checked: ui.selected.has(phrase.id), disabled: phrase.archived, "aria-label": `Select line: ${phrase.text}`, "data-key": `select-${phrase.id}`});
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) ui.selected.add(phrase.id); else ui.selected.delete(phrase.id);
        ui.signatures.phrases = null;
        renderSummary();
      });
      const problems = tagProblems(phrase.text);
      const label = h("label", {class: "check phrase-label"}, checkbox, h("span", {}, lineText(phrase.text), phrase.archived ? h("span", {class: "pill"}, "Archived") : null));
      const meta = h("p", {class: "phrase-meta"}, stats[index]);
      const actions = h("div", {class: "phrase-actions"});
      if (!phrase.archived) {
        const edit = h("button", {type: "button", class: "text-button", "data-key": `edit-${phrase.id}`}, "Edit");
        edit.addEventListener("click", () => {
          ui.editing.set(phrase.id, ui.editing.get(phrase.id) ?? phrase.text);
          ui.signatures.phrases = null;
          render();
          $("phrases").querySelector(`[data-key="phrase-edit-${phrase.id}"]`)?.focus();
        });
        add(actions, edit);
      }
      add(actions, actionButton(phrase.archived ? "Restore" : "Archive", async () => {
        ui.selected.delete(phrase.id);
        await post("archive", {id: phrase.id, archived: !phrase.archived});
        notice(phrase.archived ? "Line restored." : "Line archived. Its takes stay available for review.");
      }, {cls: "text-button", key: `archive-${phrase.id}`}));
      add(row, label, problems.length ? h("p", {class: "tag-warning"}, problems.join(" ")) : null, meta, actions);
      if (ui.editing.has(phrase.id)) add(row, phraseEditor(phrase));
      return row;
    });
    if (!rows.length) rows.push(h("p", {class: "muted empty-lines"}, "No lines in this group yet. Add the first one below."));
    $("phrases").replaceChildren(...rows);
    renderSummary();
  }
  function phraseEditor(phrase) {
    const form = h("form", {class: "phrase-editor", novalidate: true});
    const input = h("textarea", {rows: 2, maxLength: data.limits?.max_text_chars || 300, "aria-label": "Edit line", "data-key": `phrase-edit-${phrase.id}`, "data-tag-target": "true"});
    input.value = ui.editing.get(phrase.id);
    const warning = h("p", {class: "tag-warning", hidden: true});
    showWarning(warning, tagProblems(input.value));
    input.addEventListener("input", () => { ui.editing.set(phrase.id, input.value); showWarning(warning, tagProblems(input.value)); });
    const cancel = h("button", {type: "button", class: "text-button"}, "Cancel");
    cancel.addEventListener("click", () => { ui.editing.delete(phrase.id); ui.signatures.phrases = null; render(); });
    const save = h("button", {type: "submit", class: "secondary-button"}, "Save line");
    form.addEventListener("submit", event => {
      event.preventDefault();
      perform(save, async () => {
        const text = input.value.trim();
        if (!text) throw new Error("A line cannot be empty.");
        const result = await post("phrases", {id: phrase.id, group: phrase.group, text});
        ui.editing.delete(phrase.id);
        ui.signatures.phrases = null;
        render();
        notice(unknownTagNotice(result, "Line saved. Earlier takes keep the text they were made with."), Boolean(result.unknown_tags?.length));
      });
    });
    add(form, input, warning, h("div", {class: "editor-actions"}, save, cancel));
    return form;
  }
  function unknownTagNotice(result, message) {
    const unknown = result.unknown_tags || [];
    return unknown.length ? `${message} ${unknown.map(t => `[${t}]`).join(" ")} ${unknown.length === 1 ? "is not a documented tag" : "are not documented tags"} and may be read aloud.` : message;
  }
  function renderPalette() {
    if (!changed("palette", data.tags)) return;
    for (const kind of ["style", "sound"]) {
      $(`${kind}-tags`).replaceChildren(...(data.tags?.[kind] || []).map(tag => {
        const node = h("button", {type: "button", class: `tag-button tag-${kind}`, title: `Insert [${tag}]`}, `[${tag}]`);
        node.addEventListener("pointerdown", event => event.preventDefault());
        node.addEventListener("click", () => insertTag(tag));
        return node;
      }));
    }
    filterPalette();
  }
  function filterPalette() {
    const query = $("tag-filter").value.trim().toLowerCase();
    for (const kind of ["style", "sound"]) {
      const box = $(`${kind}-tags`);
      let shown = 0;
      for (const node of box.querySelectorAll(".tag-button")) {
        node.hidden = Boolean(query) && !node.textContent.toLowerCase().includes(query);
        if (!node.hidden) shown += 1;
      }
      box.querySelector(".tag-empty")?.remove();
      if (!shown) box.append(h("span", {class: "tag-empty"}, query ? "No matching tag" : "None"));
    }
  }
  function insertTag(tag) {
    let target = ui.lastTagTarget;
    if (!target || !target.isConnected) target = $("new-phrase");
    const text = `[${tag}]`;
    const start = target.selectionStart ?? target.value.length;
    const end = target.selectionEnd ?? start;
    target.focus();
    target.setRangeText(text, start, end, "end");
    target.dispatchEvent(new Event("input", {bubbles: true}));
  }

  // ---------- render: references and controls ----------
  function renderReferences() {
    const showArchived = $("show-archived-references").checked;
    ui.formRefs = ui.formRefs.filter(id => byId(data.references, id));
    const refs = data.references.filter(r => !r.archived || showArchived);
    const ordered = [...ui.formRefs.map(id => byId(data.references, id)).filter(r => refs.includes(r)), ...refs.filter(r => !ui.formRefs.includes(r.id))];
    $("reference-count").textContent = `· ${ui.formRefs.length} of ${MAX_REFERENCES} in use`;
    if (!changed("references", [ordered, ui.formRefs, [...ui.refEditing.keys()]])) return;
    const rows = ordered.map(ref => {
      const position = ui.formRefs.indexOf(ref.id);
      const usable = Boolean(ref.transcript.trim()) && !ref.archived;
      const checkbox = h("input", {type: "checkbox", checked: position >= 0, disabled: position < 0 && (!usable || ui.formRefs.length >= MAX_REFERENCES), "aria-label": `Use reference ${ref.name}`, "data-key": `use-ref-${ref.id}`});
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) ui.formRefs.push(ref.id); else ui.formRefs = ui.formRefs.filter(id => id !== ref.id);
        markDirty();
        render();
      });
      const row = h("div", {class: `reference-row${ref.archived ? " archived" : ""}${position >= 0 ? " in-use" : ""}`});
      const order = position >= 0 ? h("span", {class: "ref-order", title: "Sent in this position"}, String(position + 1)) : null;
      const head = h("div", {class: "reference-head"},
        h("label", {class: "check"}, checkbox, order, h("strong", {}, ref.name)),
        h("span", {class: "muted ref-length"}, seconds(ref.seconds)),
      );
      const tools = h("div", {class: "reference-tools"}, playButton(`ref:${ref.id}`, ref.audio_url, `Play reference ${ref.name}`));
      if (position >= 0) {
        const up = h("button", {type: "button", class: "icon-button", "aria-label": `Move ${ref.name} earlier`, disabled: position === 0, "data-key": `ref-up-${ref.id}`}, "↑");
        const down = h("button", {type: "button", class: "icon-button", "aria-label": `Move ${ref.name} later`, disabled: position === ui.formRefs.length - 1, "data-key": `ref-down-${ref.id}`}, "↓");
        up.addEventListener("click", () => moveReference(ref.id, -1));
        down.addEventListener("click", () => moveReference(ref.id, 1));
        add(tools, up, down);
      }
      if (!ref.archived) {
        const edit = h("button", {type: "button", class: "text-button", "data-key": `ref-edit-${ref.id}`}, "Edit");
        edit.addEventListener("click", () => {
          ui.refEditing.set(ref.id, ui.refEditing.get(ref.id) || {name: ref.name, transcript: ref.transcript});
          render();
          document.querySelector(`[data-key="ref-transcript-${ref.id}"]`)?.focus();
        });
        add(tools, edit);
      }
      add(tools, actionButton(ref.archived ? "Restore" : "Archive", async () => {
        ui.formRefs = ui.formRefs.filter(id => id !== ref.id);
        await post("references", {id: ref.id, archived: !ref.archived});
        notice(ref.archived ? `Reference “${ref.name}” restored.` : `Reference “${ref.name}” archived. Takes made with it keep working.`);
      }, {cls: "text-button", key: `ref-archive-${ref.id}`}));
      add(row, head, tools);
      add(row, ref.transcript ? h("p", {class: "ref-transcript"}, ref.transcript) : h("p", {class: "tag-warning"}, "Needs a transcript before it can be used."));
      if (ui.refEditing.has(ref.id)) add(row, referenceEditor(ref));
      return row;
    });
    if (!rows.length) rows.push(h("p", {class: "muted"}, "No references yet. Add one below, or generate without a reference (the caption alone sets the voice)."));
    $("references").replaceChildren(...rows);
  }
  function moveReference(id, delta) {
    const index = ui.formRefs.indexOf(id);
    const target = index + delta;
    if (index < 0 || target < 0 || target >= ui.formRefs.length) return;
    [ui.formRefs[index], ui.formRefs[target]] = [ui.formRefs[target], ui.formRefs[index]];
    markDirty();
    render();
    document.querySelector(`[data-key="ref-${delta < 0 ? "up" : "down"}-${id}"]`)?.focus();
  }
  function referenceEditor(ref) {
    const draft = ui.refEditing.get(ref.id);
    const form = h("form", {class: "reference-editor", novalidate: true});
    const name = h("input", {maxLength: 80, "aria-label": `Name of ${ref.name}`, "data-key": `ref-name-${ref.id}`, value: draft.name});
    const transcript = h("textarea", {rows: 2, maxLength: 300, "aria-label": `Transcript of ${ref.name}`, "data-key": `ref-transcript-${ref.id}`});
    transcript.value = draft.transcript;
    name.addEventListener("input", () => { draft.name = name.value; });
    transcript.addEventListener("input", () => { draft.transcript = transcript.value; });
    const save = h("button", {type: "submit", class: "secondary-button"}, "Save reference");
    const cancel = h("button", {type: "button", class: "text-button"}, "Cancel");
    cancel.addEventListener("click", () => { ui.refEditing.delete(ref.id); render(); });
    form.addEventListener("submit", event => {
      event.preventDefault();
      perform(save, async () => {
        if (!name.value.trim()) throw new Error("Give the reference a name.");
        if (!transcript.value.trim()) throw new Error("Write the exact words spoken in the reference.");
        await post("references", {id: ref.id, name: name.value.trim(), transcript: transcript.value.trim()});
        ui.refEditing.delete(ref.id);
        render();
        notice("Reference saved.");
      });
    });
    add(form, h("label", {}, "Name", name), h("label", {}, "Transcript", transcript), h("div", {class: "editor-actions"}, save, cancel));
    return form;
  }
  function fillForm(controls) {
    ui.formRefs = [...controls.reference_ids];
    $("caption").value = controls.caption;
    for (const field of CONTROL_FIELDS) $(field).value = field === "seed" && controls.seed === -1 ? "" : controls[field];
    ui.formDirty = false;
    ui.formSaved = JSON.stringify(controls);
    $("controls-error").hidden = true;
  }
  function markDirty() { ui.formDirty = true; renderSummary(); }
  function renderForm() {
    const saved = JSON.stringify(data.controls);
    if (!ui.formDirty && saved !== ui.formSaved) fillForm(data.controls);
    const frames = Number($("max_frames").value);
    $("max-frames-seconds").textContent = Number.isInteger(frames) && frames > 0 ? `≈ ${seconds(frames * frameSeconds())} at most` : "1–1024";
    const state = $("form-state");
    replace(state, );
    if (ui.formDirty) {
      add(state, saved !== ui.formSaved ? "The saved controls changed elsewhere; your edits are kept. " : "Edited; saved when you generate. ");
      const reset = h("button", {type: "button", class: "text-button"}, "Load saved controls");
      reset.addEventListener("click", () => { fillForm(data.controls); render(); notice("Form reset to the saved controls."); });
      add(state, reset);
    } else {
      state.textContent = "Matches the saved controls.";
    }
  }
  function readControls() {
    const fail = (field, message) => {
      $("controls-error").hidden = false;
      $("controls-error").textContent = message;
      field.focus();
      throw new Error(message);
    };
    const number = (id, min, max, integer, exclusiveMin = false) => {
      const field = $(id);
      const value = Number(field.value);
      if (field.value.trim() === "" || !Number.isFinite(value) || (integer && !Number.isInteger(value)) || (exclusiveMin ? value <= min : value < min) || value > max) {
        fail(field, `${field.closest("label").firstChild.textContent.trim()} must be ${integer ? "a whole number " : ""}${exclusiveMin ? "above" : "from"} ${min} ${exclusiveMin ? "and at most" : "to"} ${max}.`);
      }
      return value;
    };
    const caption = $("caption").value.trim();
    if (caption.length > 300) fail($("caption"), "The caption is limited to 300 characters.");
    if (/[[\]]/.test(caption)) fail($("caption"), "The caption cannot contain square brackets; put inline tags in the line text.");
    for (const id of ui.formRefs) {
      const ref = byId(data.references, id);
      if (!ref || ref.archived) fail($("references"), "A selected reference is archived or missing; untick it.");
      if (!ref.transcript.trim()) fail($("references"), `Reference “${ref.name}” needs a transcript.`);
    }
    const controls = {
      reference_ids: [...ui.formRefs],
      caption,
      temperature: number("temperature", 0, 2, false, true),
      top_p: number("top_p", 0, 1, false, true),
      top_k: number("top_k", 1, 100, true),
      max_frames: number("max_frames", 1, 1024, true),
      seed: $("seed").value.trim() === "" ? -1 : number("seed", 0, MAX_SEED, true),
      takes: number("takes", 1, 8, true),
    };
    $("controls-error").hidden = true;
    return controls;
  }
  function queueNote() {
    const running = data.jobs.find(j => j.status === "running");
    const queued = data.jobs.filter(j => j.status === "queued");
    if (!running && !queued.length) return "";
    const ahead = [running, ...queued].filter(Boolean);
    return ` It will wait behind ${ahead.length === 1 ? jobName(ahead[0]) : plural(ahead.length, "job")}.`;
  }
  function renderSummary() {
    if (!data) return;
    const lines = ui.selected.size;
    const takes = Number($("takes").value);
    const limits = data.limits || {max_lines_per_job: 32, max_takes_per_job: 64, max_queued_jobs: 8};
    const total = lines * takes;
    const queued = data.jobs.filter(j => j.status === "queued").length;
    let text = "Select lines to generate.";
    let ok = false;
    if (lines) {
      text = `${plural(lines, "line")} × ${plural(takes, "take")} = ${plural(total, "take")}.`;
      if (lines > limits.max_lines_per_job) text += ` Choose at most ${limits.max_lines_per_job} lines per job.`;
      else if (!Number.isInteger(takes) || takes < 1 || takes > 8) text += " Takes per line must be 1–8.";
      else if (total > limits.max_takes_per_job) text += ` Reduce to ${limits.max_takes_per_job} takes or fewer per job.`;
      else if (queued >= limits.max_queued_jobs) text += ` ${queued} jobs are already waiting; let some finish first.`;
      else { ok = true; text += queueNote(); }
    }
    $("generation-summary").textContent = text;
    $("generate").disabled = !ok;
    $("select-phrases").textContent = data.phrases.some(p => p.group === ui.group && !p.archived) && data.phrases.filter(p => p.group === ui.group && !p.archived).every(p => ui.selected.has(p.id)) ? "Select none" : "Select all";
  }
  async function generate(payload, message) {
    const result = await post("generate", {request_id: requestId(), consent_to_upload: true, ...payload});
    const job = result.job;
    const position = job ? byId(data.jobs, job.id) : null;
    notice(`${message || "Job queued"}: ${plural(job?.total ?? 0, "take")}${position ? ` as Job ${jobNumber(position)}` : ""}. Takes appear below as they finish and are checked.`);
    return result;
  }
  function copyControls(settings, source) {
    const missing = (settings.references || []).filter(r => { const ref = byId(data.references, r.id); return !ref || ref.archived; });
    ui.formRefs = (settings.references || []).map(r => r.id).filter(id => { const ref = byId(data.references, id); return ref && !ref.archived; }).slice(0, MAX_REFERENCES);
    $("caption").value = settings.caption;
    for (const field of ["temperature", "top_p", "top_k", "max_frames"]) $(field).value = settings[field];
    $("seed").value = settings.seed === -1 ? "" : settings.seed;
    ui.formDirty = true;
    render();
    $("controls-title").scrollIntoView({block: "start", behavior: "smooth"});
    $("caption").focus({preventScroll: true});
    notice(`Controls from ${source} copied into the form${missing.length ? `; ${plural(missing.length, "reference")} it used ${missing.length === 1 ? "is" : "are"} archived or gone and ${missing.length === 1 ? "was" : "were"} left out` : ""}. Change what you want, select lines and generate.`, Boolean(missing.length));
  }

  // ---------- render: jobs and checker ----------
  function renderChecker() {
    const status = data.checker_status || {state: "idle", device: data.checker.device, queued: 0, message: ""};
    const device = status.device === "cuda" ? "CUDA" : "CPU";
    const text = {
      idle: `Checker idle on ${device}`,
      loading: `Loading the Whisper model on ${device}…`,
      checking: `Checking takes on ${device}`,
      unavailable: "Checker unavailable",
    }[status.state] || `Checker ${status.state}`;
    $("checker-status").textContent = `${text}${status.queued ? ` · ${plural(status.queued, "take")} waiting` : ""}`;
    $("checker-status").dataset.state = status.state;
    const message = status.state === "unavailable"
      ? `${status.message || "The checker cannot run in this Studio."} Takes stay “waiting for check” until a checker runs here or in an agent's CLI run; you can still listen and review them.`
      : status.message;
    $("checker-message").hidden = !message;
    $("checker-message").textContent = message || "";
    $("checker-message").dataset.error = String(status.state === "unavailable");
    if (document.activeElement !== $("checker-device")) $("checker-device").value = data.checker.device;
  }
  function jobChecks(job) {
    const takes = data.candidates.filter(c => c.job_id === job.id);
    const count = state => takes.filter(c => c.check_state === state).length;
    const failed = takes.filter(c => checkStatus(c) === "fail");
    const pending = beingReplaced();
    return {takes, done: count("done"), queued: count("queued"), running: count("running"), error: count("error"), failed, replaceable: failed.filter(c => !c.replacement_id && !pending.has(c.id))};
  }
  // Takes that a queued or running job is already replacing (mirrors the core's check).
  function beingReplaced() {
    return new Set(data.jobs.filter(j => ["queued", "running"].includes(j.status))
      .flatMap(j => (j.entries || []).slice(j.completed)).map(e => e.replaces).filter(Boolean));
  }
  function jobStatusText(job) {
    const progress = `${job.completed} of ${plural(job.total, "take")}`;
    switch (job.status) {
      case "queued": {
        const running = data.jobs.find(j => j.status === "running");
        const earlier = data.jobs.slice(0, data.jobs.indexOf(job)).find(j => j.status === "queued");
        const ahead = running || earlier;
        return job.cancel_requested ? "Queued · cancelling" : ahead ? `Queued · waiting behind ${jobName(ahead)}` : "Queued · starting soon";
      }
      case "running": return `Running · ${progress} saved${job.cancel_requested ? " · stopping after the chunk in flight" : ""}`;
      case "completed": return `Finished · ${progress}`;
      case "failed": return `Failed · ${progress} saved`;
      case "cancelled": return `Cancelled · ${progress} saved`;
      case "interrupted": return `Interrupted · ${progress} saved`;
      default: return job.status;
    }
  }
  function renderJobs() {
    const procs = Object.values(data.processes || {});
    const cli = procs.filter(p => p.kind === "cli");
    $("process-summary").textContent = procs.length ? `Using this workspace now: ${procs.some(p => p.kind === "studio") ? "this Studio" : "no Studio"}${cli.length ? ` and ${plural(cli.length, "agent CLI run")} (pid ${cli.map(p => p.pid).join(", ")})` : ""}.` : "";
    const active = data.jobs.filter(j => ["queued", "running"].includes(j.status));
    const finished = data.jobs.filter(j => !active.includes(j)).reverse();
    const shown = [...active.sort((a, b) => (a.status === "running" ? -1 : 0) - (b.status === "running" ? -1 : 0)), ...(ui.jobsExpanded ? finished : finished.slice(0, 3))];
    $("jobs-more").hidden = finished.length <= 3;
    $("jobs-more").textContent = ui.jobsExpanded ? "Show recent jobs only" : `Show all ${plural(data.jobs.length, "job")}`;
    const checks = shown.map(jobChecks);
    if (!changed("jobs", [shown, checks.map(c => [c.done, c.queued, c.running, c.error, c.failed.length, c.replaceable.length]), data.processes, data.references.map(r => r.name)])) return;
    const rows = shown.map((job, index) => {
      const info = checks[index];
      const lines = new Set(job.entries.map(e => e.phrase_id)).size;
      const replacing = job.entries.filter(e => e.replaces).length;
      const actions = h("div", {class: "job-actions"});
      const show = h("button", {type: "button", class: "text-button", "data-key": `job-show-${job.id}`}, "Show takes");
      show.addEventListener("click", () => {
        $("filter-job").value = job.id; $("filter-group").value = "all";
        render();
        $("review-title").scrollIntoView({block: "start", behavior: "smooth"});
      });
      if (info.takes.length) add(actions, show);
      if (["queued", "running"].includes(job.status) && !job.cancel_requested) {
        add(actions, actionButton(job.status === "running" ? "Stop after this chunk" : "Cancel", async () => {
          await post("cancel", {job_id: job.id});
          notice(job.status === "running" ? `${jobName(job)} stops after the chunk in flight.` : `${jobName(job)} cancelled.`);
        }, {key: `job-cancel-${job.id}`}));
      }
      if (job.backend === "drama" && ["failed", "interrupted", "cancelled"].includes(job.status) && job.completed < job.total && !job.retried_by) {
        add(actions, actionButton(`Retry ${job.total - job.completed} remaining`, () => generate({retry_job_id: job.id}, `Retry of Job ${jobNumber(job)} queued`), {key: `job-retry-${job.id}`}));
      }
      if (job.backend === "drama" && info.replaceable.length) {
        add(actions, actionButton(`Replace ${plural(info.replaceable.length, "failed take")}`, () => generate({replace_failed: job.id}, `Replacements for Job ${jobNumber(job)} queued`), {key: `job-replace-${job.id}`, title: "Generate one new take per failed take, with this job's controls and new random seeds"}));
      }
      const retried = job.retried_by ? byId(data.jobs, job.retried_by) : null;
      const checkText = info.takes.length ? [
        info.done && `${info.done} checked`, info.running && `${info.running} checking`, info.queued && `${info.queued} waiting for check`,
        info.error && `${info.error} could not be checked`, info.failed.length && `${info.failed.length} failed`,
      ].filter(Boolean).join(" · ") : "";
      const article = h("article", {class: "job-row", "data-status": job.status},
        h("div", {class: "job-main"},
          h("div", {class: "job-title"}, h("strong", {}, `Job ${jobNumber(job)}`), h("span", {class: `job-badge status-${job.status}`}, jobStatusText(job)), h("span", {class: `job-owner owner-${job.origin}`}, ownerLabel(job)), checkText ? h("span", {class: "job-checks"}, `Checks: ${checkText}`) : null),
          h("p", {class: "job-desc", title: job.backend === "drama" ? controlsSummary(job.controls) : undefined}, `${plural(job.total, "take")} of ${plural(lines, "line")}${replacing ? ` · replaces ${plural(replacing, "take")}` : ""} · ${job.backend === "drama" ? controlsSummary(job.controls) : "OmniVoice (migrated)"}`),
          ["queued", "running"].includes(job.status) ? h("progress", {max: job.total, value: job.completed, "aria-label": `Job ${jobNumber(job)} progress`}) : null,
          job.error ? h("p", {class: "job-error"}, job.error) : null,
          retried ? h("p", {class: "muted"}, `Retried as Job ${jobNumber(retried)}.`) : null,
        ),
        actions,
      );
      return article;
    });
    if (!rows.length) rows.push(h("p", {class: "muted"}, "No jobs yet. Generated takes and agent runs appear here."));
    $("jobs").replaceChildren(...rows);
  }

  // ---------- render: review ----------
  function filters() {
    return {group: $("filter-group").value || "all", check: $("filter-check").value, review: $("filter-review").value, job: ui.blind ? "all" : $("filter-job").value || "all"};
  }
  function scopeTakes() {
    const f = filters();
    return data.candidates.filter(c => (f.group === "all" || c.group === f.group) && (f.job === "all" || c.job_id === f.job));
  }
  function matches(take, f) {
    const check = checkStatus(take);
    if (f.check !== "all" && (f.check === "unchecked" ? check !== null : check !== f.check)) return false;
    if (f.review === "published") return take.published;
    if (f.review !== "all" && take.status !== f.review) return false;
    return true;
  }
  function lineKey(take) { return `${take.phrase_id}\n${take.text}`; }
  function renderFilters() {
    const options = data.jobs.map(job => [job.id, `Job ${jobNumber(job)} · ${ownerLabel(job)} · ${job.status}`]);
    if (changed("job-filter", options)) {
      const current = $("filter-job").value || "all";
      $("filter-job").replaceChildren(h("option", {value: "all"}, "All jobs"), ...options.map(([id, label]) => h("option", {value: id}, label)));
      $("filter-job").value = options.some(([id]) => id === current) ? current : "all";
    }
    $("filter-job").disabled = Boolean(ui.blind);
  }
  function renderReview() {
    renderFilters();
    const f = filters();
    const scope = scopeTakes();
    const visible = scope.filter(take => matches(take, f));
    const explicit = f.check === "fail" || f.review === "rejected" || $("show-hidden").checked;
    // Line blocks, in group and phrase order.
    const groupOrder = allGroups();
    const phraseOrder = new Map(data.phrases.map((p, i) => [p.id, i]));
    const lines = new Map();
    for (const take of visible) {
      const key = lineKey(take);
      if (!lines.has(key)) lines.set(key, []);
      lines.get(key).push(take);
    }
    const ordered = [...lines.entries()].sort(([, a], [, b]) =>
      (groupOrder.indexOf(a[0].group) - groupOrder.indexOf(b[0].group))
      || ((phraseOrder.get(a[0].phrase_id) ?? 1e9) - (phraseOrder.get(b[0].phrase_id) ?? 1e9))
      || (data.candidates.indexOf(a[0]) - data.candidates.indexOf(b[0])));
    if (ui.blind) for (const take of visible) if (!ui.blind.has(take.id)) ui.blind.set(take.id, Math.random());
    let hiddenCount = 0;
    const nodes = [];
    const seenCards = new Set();
    for (const [key, takes] of ordered) {
      const all = data.candidates.filter(c => lineKey(c) === key);
      const sorted = ui.blind ? [...takes].sort((a, b) => ui.blind.get(a.id) - ui.blind.get(b.id)) : takes;
      const revealed = explicit || ui.revealedLines.has(key);
      const shown = [];
      let hidden = 0;
      for (const take of sorted) {
        // Never collapse the take being reviewed or one with an unsaved note.
        const pinned = take.id === ui.current || ui.notes.has(take.id) || ui.revealedTakes.has(take.id);
        if (!revealed && !pinned && isHiddenByDefault(take)) { hidden += 1; continue; }
        shown.push(take);
      }
      hiddenCount += hidden;
      const block = lineBlock(key, all, takes, hidden, revealed);
      const cardNodes = shown.map((take, index) => { seenCards.add(take.id); return takeCard(take, all, ui.blind ? String.fromCharCode(65 + (index % 26)) : null); });
      reconcile(block.body, cardNodes);
      nodes.push(block.node);
    }
    for (const id of [...cards.keys()]) if (!seenCards.has(id)) cards.delete(id);
    for (const key of [...blocks.keys()]) if (!lines.has(key)) blocks.delete(key);
    if (!nodes.length) {
      const any = data.candidates.length;
      nodes.push(h("div", {class: "empty-state"},
        h("h3", {}, any ? "No takes match these filters" : "Takes will appear here"),
        h("p", {}, any ? "Change the filters above to see other takes." : "Select lines and generate, or let an agent run `voice-io responses generate`; new takes show up here without reloading.")));
    }
    reconcile($("lines-review"), nodes);
    const pending = scope.filter(c => c.status === "pending").length;
    $("take-count").textContent = scope.length
      ? `${plural(visible.length, "take")} shown of ${scope.length} · ${pending} awaiting review · ${scope.filter(c => c.status === "kept").length} kept · ${scope.filter(c => c.published).length} published${hiddenCount ? ` · ${hiddenCount} rejected collapsed` : ""}`
      : "No takes yet.";
    renderComparison(scope);
    if (ui.current && !document.querySelector(`.take-card[data-id="${ui.current}"]`)) ui.current = null;
    for (const node of document.querySelectorAll(".take-card")) node.classList.toggle("current", node.dataset.id === ui.current);
    syncPlayer();
  }
  function lineBlock(key, all, takes, hidden, revealed) {
    const phrase = byId(data.phrases, all[0].phrase_id);
    const text = all[0].text;
    const counts = {
      kept: all.filter(c => c.status === "kept").length,
      fail: all.filter(c => checkStatus(c) === "fail").length,
      pending: all.filter(c => c.status === "pending").length,
    };
    const showGroup = filters().group === "all";
    const sig = JSON.stringify([text, all[0].group, phrase?.text, phrase?.archived, counts, all.length, takes.length, hidden, revealed, ui.revealedLines.has(key), showGroup, data.tags]);
    let block = blocks.get(key);
    if (!block) {
      const body = h("div", {class: "take-grid"});
      const header = h("header", {class: "line-header"});
      const footer = h("div", {class: "line-footer"});
      const node = h("section", {class: "line-block", "aria-label": `Takes of ${text}`}, header, body, footer);
      block = {node, header, body, footer, sig: null};
      blocks.set(key, block);
    }
    if (block.sig !== sig) {
      block.sig = sig;
      const notes = [];
      if (!phrase) notes.push("This line was removed.");
      else if (phrase.archived) notes.push("Archived line.");
      if (phrase && phrase.text !== text) notes.push(h("span", {}, "Edited since; the line now reads ", lineText(phrase.text)));
      replace(block.header, 
        h("div", {class: "line-title"}, showGroup ? h("span", {class: "pill"}, groupLabel(all[0].group)) : null, h("h3", {}, lineText(text))),
        h("p", {class: "line-meta"}, [plural(all.length, "take"), `${counts.pending} awaiting review`, `${counts.kept} kept`, counts.fail && `${counts.fail} failed check`].filter(Boolean).join(" · ")),
        notes.length ? h("p", {class: "line-note"}, ...notes.map(n => [n, " "])) : null,
      );
      replace(block.footer, );
      if (hidden || (ui.revealedLines.has(key) && !$("show-hidden").checked)) {
        const toggle = h("button", {type: "button", class: "text-button", "data-key": `reveal-${key}`}, hidden ? `Show ${plural(hidden, "rejected take")}` : "Collapse rejected takes");
        toggle.addEventListener("click", () => {
          if (ui.revealedLines.has(key)) ui.revealedLines.delete(key); else ui.revealedLines.add(key);
          render();
        });
        add(block.footer, toggle);
      }
    }
    return block;
  }
  function differingControls(take, all) {
    const mine = comparableControls(take);
    if (!mine) return [];
    const others = all.filter(c => c.id !== take.id).map(comparableControls).filter(Boolean);
    if (!others.length) return [];
    const out = [];
    const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    if (others.some(o => !same(o.references, mine.references))) out.push(`references: ${referenceNames(take.settings.references)}`);
    if (others.some(o => o.caption !== mine.caption)) out.push(`caption: ${mine.caption ? `“${mine.caption}”` : "none"}`);
    for (const [field, label] of [["temperature", "temperature"], ["top_p", "top-p"], ["top_k", "top-k"], ["max_frames", "max frames"]]) {
      if (others.some(o => o[field] !== mine[field])) out.push(`${label} ${mine[field]}`);
    }
    return out;
  }
  function takeNumber(take) { return data.candidates.filter(c => c.phrase_id === take.phrase_id).indexOf(take) + 1; }
  function takeCard(take, all, letter) {
    const job = byId(data.jobs, take.job_id);
    const replaces = take.replaces ? byId(data.candidates, take.replaces) : null;
    const replacement = take.replacement_id ? byId(data.candidates, take.replacement_id) : null;
    const unavailable = take.check_state === "queued" && data.checker_status?.state === "unavailable";
    const derived = [letter, takeNumber(take), differingControls(take, all), job && jobName(job), job?.status, replaces && takeNumber(replaces), replacement && takeNumber(replacement), unavailable, beingReplaced().has(take.id), data.references.map(r => [r.id, r.name, r.archived])];
    const sig = JSON.stringify([take, derived, Boolean(ui.blind)]);
    const cached = cards.get(take.id);
    if (cached && cached.sig === sig) return cached.node;
    const node = buildCard(take, all, letter, job, replaces, replacement);
    cards.set(take.id, {sig, node});
    return node;
  }
  function checkBadge(take) {
    const result = checkStatus(take);
    const unavailable = data.checker_status?.state === "unavailable";
    switch (take.check_state) {
      case "done": return h("span", {class: `badge check-${result}`, title: "Automatic check"}, {pass: "Pass", warn: "Warn", fail: "Fail"}[result] || result);
      case "queued": return h("span", {class: "badge check-waiting"}, take.check ? "Recheck waiting" : unavailable ? "Not checked · checker unavailable" : "Waiting for check");
      case "running": return h("span", {class: "badge check-running"}, take.check ? "Rechecking…" : "Checking…");
      case "error": return h("span", {class: "badge check-error"}, "Check error");
      case "skipped": return h("span", {class: "badge check-skipped"}, take.backend === "omnivoice" ? "Not checked (OmniVoice)" : "Not checked");
      default: return h("span", {class: "badge"}, take.check_state);
    }
  }
  function reviewBadge(take) {
    if (take.published) return h("span", {class: "badge review-published"}, "Published");
    if (take.status === "kept") return h("span", {class: "badge review-kept"}, "Kept");
    if (take.status === "rejected") return h("span", {class: "badge review-rejected"}, take.replacement_id ? "Rejected · replaced" : "Rejected");
    return h("span", {class: "badge review-pending"}, "Awaiting review");
  }
  function renderDiff(take, check) {
    const issues = check.issues;
    const out = h("p", {class: "diff", "aria-label": "Line as heard by the checker"});
    for (const seg of check.diff) {
      const title = seg.issue !== null && issues[seg.issue] ? issues[seg.issue].detail : undefined;
      switch (seg.op) {
        case "equal": add(out, seg.expected); break;
        case "missing":
          add(out, h("del", {class: "diff-missing", title: title || "Not heard"}, h("span", {class: "sr-only"}, "missing: "), seg.expected));
          if (seg.heard) add(out, h("ins", {class: "diff-heard", title: "Heard instead"}, h("span", {class: "sr-only"}, "heard: "), seg.heard));
          break;
        case "extra":
          add(out, h("ins", {class: "diff-extra", title: title || "Heard but not in the line"}, h("span", {class: "sr-only"}, "extra: "), seg.heard));
          break;
        case "substitute":
          add(out, h("del", {class: "diff-sub-expected", title: title || "Said differently"}, h("span", {class: "sr-only"}, "expected: "), seg.expected),
            h("ins", {class: "diff-sub-heard", title: title || "Heard instead"}, h("span", {class: "sr-only"}, "heard: "), seg.heard));
          break;
        case "nonverbal":
          add(out, h("span", {class: "diff-nonverbal", title: title || "Nonverbal sound heard differently; listen to confirm"}, h("span", {class: "sr-only"}, "nonverbal: "), seg.expected || seg.heard));
          if (seg.expected && seg.heard) add(out, h("span", {class: "diff-nonverbal-heard", title: "Heard as"}, `(${seg.heard})`));
          break;
        default: add(out, seg.expected || seg.heard);
      }
    }
    return out;
  }
  function issueList(take, check) {
    const issues = check.issues.map((issue, index) => ({...issue, index})).sort((a, b) => SEVERITY[a.severity] - SEVERITY[b.severity]);
    if (!issues.length) return null;
    return h("ul", {class: "issues"}, issues.map(issue => {
      const item = h("li", {class: `issue severity-${issue.severity}`},
        h("span", {class: "severity"}, {fail: "Fail", warn: "Warn", info: "Info"}[issue.severity] || issue.severity),
        h("span", {class: "issue-text"}, h("strong", {}, `${ISSUE_LABELS[issue.kind] || issue.kind}: `), issue.detail));
      if (issue.seconds) {
        const at = h("button", {type: "button", class: "time-button", title: "Play from here", "aria-label": `Play from ${issue.seconds[0].toFixed(1)} seconds`}, `${issue.seconds[0].toFixed(1)}–${issue.seconds[1].toFixed(1)} s`);
        at.addEventListener("click", event => { event.stopPropagation(); togglePlay(take.id, take.audio_url, Math.max(0, issue.seconds[0])); });
        add(item, at);
      }
      return item;
    }));
  }
  function checkSection(take) {
    const parts = [];
    const check = take.check;
    if (check) {
      const stale = take.check_state !== "done";
      const wrap = h("div", {class: `check-result${stale ? " stale" : ""}`});
      if (stale) add(wrap, h("p", {class: "muted"}, "Previous result, shown until the recheck finishes:"));
      add(wrap, renderDiff(take, check));
      if (check.heard_text !== check.expected_text) add(wrap, h("p", {class: "heard"}, h("span", {class: "muted"}, "Heard: "), check.heard_text || "(nothing)"));
      add(wrap, issueList(take, check));
      if (check.audio.pitch_hz != null) add(wrap, h("p", {class: "pitch muted", title: "Median pitch of the voiced part of the take"}, `Pitch: ${Math.round(check.audio.pitch_hz)} Hz`));
      parts.push(wrap);
    } else if (take.check_state === "error") {
      parts.push(h("p", {class: "check-error-text"}, take.check_error || "The check could not run."));
    } else {
      parts.push(h("p", {class: "line-plain"}, lineText(take.text)));
    }
    if (take.check_state === "error" && check) parts.push(h("p", {class: "check-error-text"}, take.check_error));
    return parts;
  }
  function buildCard(take, all, letter, job, replaces, replacement) {
    const blind = Boolean(ui.blind);
    const name = letter ? `Take ${letter}` : `Take ${takeNumber(take)}`;
    const card = h("article", {class: "take-card", tabIndex: 0, "data-id": take.id, "data-key": `take-${take.id}`, "data-review": take.published ? "published" : take.status, "data-check": checkStatus(take) || take.check_state, "aria-label": `${name}: ${take.text}`});
    card.addEventListener("focusin", () => setCurrent(take.id));
    card.addEventListener("click", event => { if (event.target === card || !event.target.closest("button, input, textarea, select, a, summary")) card.focus({preventScroll: true}); });
    const bar = h("div", {class: "progress", "data-progress": take.id, title: "Click to play from here"}, h("span", {class: "progress-fill"}));
    bar.addEventListener("click", event => {
      event.stopPropagation();
      const duration = playing === take.id && player.duration ? player.duration : take.seconds;
      togglePlay(take.id, take.audio_url, Math.max(0, event.offsetX / bar.clientWidth * duration));
    });
    add(card, 
      h("header", {class: "take-head"}, h("strong", {}, name), h("span", {class: "muted"}, seconds(take.seconds)), checkBadge(take), reviewBadge(take)),
      h("div", {class: "player-row"}, playButton(take.id, take.audio_url, `Play ${name}`), bar),
      take.processed ? null : h("p", {class: "muted small"}, "Normalisation refused this take (very quiet); the raw audio plays."),
      ...checkSection(take),
    );
    // Controls and provenance (hidden in blind mode).
    if (!blind) {
      const meta = [];
      if (take.backend === "drama") {
        const differs = differingControls(take, all);
        if (differs.length) meta.push(h("p", {class: "differs"}, h("span", {class: "muted"}, "Differs from the other takes: "), differs.join(" · ")));
        const gen = take.generation;
        const seedLine = h("p", {class: "provenance"});
        if (gen) {
          add(seedLine, `Seed ${gen.seed} (${take.settings.seed === -1 ? "random" : `fixed from ${take.settings.seed}`})`);
          const useSeed = h("button", {type: "button", class: "text-button inline", title: "Put this seed in the form"}, "use seed");
          useSeed.addEventListener("click", event => { event.stopPropagation(); $("seed").value = gen.seed; markDirty(); render(); notice(`Seed ${gen.seed} put in the form.`); });
          add(seedLine, " ", useSeed, ` · ${gen.frames} frames · ended by ${gen.finish_reason === "length" ? "frame limit" : "end of speech"}`);
        }
        if (job) add(seedLine, ` · ${jobName(job)}`);
        meta.push(seedLine);
      } else {
        meta.push(h("p", {class: "provenance"}, `OmniVoice take (migrated)${job ? ` · ${jobName(job)}` : ""}`));
      }
      const links = h("p", {class: "provenance"});
      if (replaces) add(links, "Replaces ", jumpLink(replaces), ". ");
      if (replacement) add(links, "Replaced by ", jumpLink(replacement), ".");
      if (links.childNodes.length) meta.push(links);
      add(card, ...meta);
    }
    // Verdict, rating, note.
    const verdict = h("div", {class: "verdict-row"});
    if (take.published) {
      add(verdict, actionButton("Remove from playback", async () => {
        const result = await post("unpublish", {id: take.id});
        publicationNotice(result, "Removed from playback. The kept take is still saved.");
      }, {key: `unpublish-${take.id}`}));
    } else {
      const keep = h("button", {type: "button", class: "verdict keep", "aria-pressed": String(take.status === "kept"), "data-key": `keep-${take.id}`, title: "Keep (K)"}, "Keep");
      const reject = h("button", {type: "button", class: "verdict reject", "aria-pressed": String(take.status === "rejected"), "data-key": `reject-${take.id}`, title: "Reject (R)"}, "Reject");
      keep.addEventListener("click", event => { event.stopPropagation(); setReview(take.id, take.status === "kept" ? "pending" : "kept", false); });
      reject.addEventListener("click", event => { event.stopPropagation(); setReview(take.id, take.status === "rejected" ? "pending" : "rejected", false); });
      add(verdict, keep, reject);
    }
    const stars = h("div", {class: "rating", role: "group", "aria-label": "Rating"});
    for (let value = 1; value <= 5; value += 1) {
      const star = h("button", {type: "button", class: `star${take.rating && value <= take.rating ? " on" : ""}`, "aria-pressed": String(take.rating === value), "aria-label": `Rate ${value} of 5`, title: `Rate ${value} (${value})`, "data-key": `rate-${take.id}-${value}`}, "★");
      star.addEventListener("click", event => { event.stopPropagation(); setRating(take.id, take.rating === value ? null : value); });
      add(stars, star);
    }
    add(verdict, stars);
    add(card, verdict);
    const note = h("textarea", {class: "note", rows: 1, maxLength: 500, placeholder: "Note for the next round (E)", "aria-label": `Note for ${name}`, "data-key": `note-${take.id}`, "data-note": take.id});
    note.value = ui.notes.has(take.id) ? ui.notes.get(take.id) : take.note;
    note.addEventListener("input", () => { ui.notes.set(take.id, note.value); note.classList.toggle("unsaved", note.value !== currentTake(take.id)?.note); });
    note.addEventListener("change", () => saveNote(take.id));
    note.classList.toggle("unsaved", ui.notes.has(take.id) && ui.notes.get(take.id) !== take.note);
    add(card, note);
    // Actions.
    const actions = h("div", {class: "take-actions"});
    if (!["queued", "running"].includes(take.check_state)) {
      add(actions, actionButton(take.check ? "Recheck" : "Check", async () => {
        await post("recheck", {candidate_ids: [take.id]});
        notice(`${name} queued for checking.`);
      }, {cls: "text-button", key: `recheck-${take.id}`}));
    }
    if (take.backend === "drama" && !blind) {
      const copy = h("button", {type: "button", class: "text-button", "data-key": `copy-${take.id}`, title: "Fill the form with this take's controls"}, "Copy controls");
      copy.addEventListener("click", event => { event.stopPropagation(); copyControls(take.settings, name); });
      add(actions, copy);
    }
    if (take.backend === "drama") {
      add(actions, actionButton("More like this", () => {
        const takes = Number($("takes").value);
        if (!Number.isInteger(takes) || takes < 1 || takes > 8) throw new Error("Set takes per line (1–8) in the form first.");
        return generate({like_candidate_id: take.id, takes}, `${plural(takes, "take")} like ${name} queued`);
      }, {cls: "text-button", key: `like-${take.id}`, title: "Same controls as this take, new random seeds; uses the form's takes per line"}));
    }
    if (!take.replacement_id && !take.published && !beingReplaced().has(take.id)) {
      add(actions, actionButton("Replace", () => {
        const controls = readControls();
        return generate({controls, candidate_ids: [take.id]}, `Replacement for ${name} queued with the form's controls`);
      }, {cls: "text-button", key: `replace-${take.id}`, title: "Generate one new take of this line with the form's controls and a random seed"}));
    }
    add(card, actions);
    if (!blind) {
      const details = h("details", {class: "all-controls"}, h("summary", {}, "All controls"), h("p", {}, take.backend === "drama" ? controlsSummary(take.settings) : Object.entries(take.settings).map(([k, v]) => `${k} ${v}`).join(" · ")));
      add(card, details);
    }
    return card;
  }
  function jumpLink(take) {
    const link = h("button", {type: "button", class: "text-button inline"}, `Take ${takeNumber(take)}`);
    link.addEventListener("click", event => {
      event.stopPropagation();
      ui.revealedTakes.add(take.id);
      render();
      const target = document.querySelector(`.take-card[data-id="${take.id}"]`);
      if (target) { target.focus({preventScroll: true}); target.scrollIntoView({block: "center", behavior: "smooth"}); }
      else notice("That take is outside the current filters.", true);
    });
    return link;
  }
  function renderComparison(scope) {
    const body = $("comparison-body");
    if (ui.blind) {
      if (changed("comparison", "blind")) replace(body, h("p", {class: "muted"}, "Hidden in blind mode, because it shows the controls."));
      return;
    }
    const groups = new Map();
    for (const take of scope) {
      const key = controlKey(take);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(take);
    }
    const rows = [...groups.values()].map(takes => {
      const checked = takes.filter(c => checkStatus(c));
      const rated = takes.filter(c => c.rating);
      return {
        sample: takes[0], count: takes.length, checked: checked.length,
        fail: checked.filter(c => checkStatus(c) === "fail").length,
        warn: checked.filter(c => checkStatus(c) === "warn").length,
        kept: takes.filter(c => c.status === "kept").length,
        rating: rated.length ? rated.reduce((sum, c) => sum + c.rating, 0) / rated.length : null, rated: rated.length,
      };
    });
    if (!changed("comparison", [rows.map(r => [controlKey(r.sample), r.count, r.checked, r.fail, r.warn, r.kept, r.rating]), data.references.map(r => r.name)])) return;
    if (!rows.length) { replace(body, h("p", {class: "muted"}, "No takes in the current group and job.")); return; }
    const table = h("table", {class: "comparison-table"},
      h("caption", {class: "sr-only"}, "Takes grouped by identical controls (seed excluded)"),
      h("thead", {}, h("tr", {}, ["Controls (seed excluded)", "Takes", "Fail", "Warn", "Kept", "Mean rating", ""].map(label => h("th", {scope: "col"}, label)))),
      h("tbody", {}, rows.map(row => {
        const use = row.sample.backend === "drama" ? h("button", {type: "button", class: "text-button"}, "Use these") : null;
        use?.addEventListener("click", () => copyControls(row.sample.settings, "the comparison table"));
        return h("tr", {},
          h("th", {scope: "row"}, row.sample.backend === "drama" ? controlsSummary({...row.sample.settings, seed: -1}) : "OmniVoice (migrated)"),
          h("td", {}, String(row.count)),
          h("td", {title: `${row.fail} of ${row.checked} checked`}, percent(row.fail, row.checked)),
          h("td", {title: `${row.warn} of ${row.checked} checked`}, percent(row.warn, row.checked)),
          h("td", {title: `${row.kept} of ${row.count}`}, percent(row.kept, row.count)),
          h("td", {title: `${row.rated} rated`}, row.rating === null ? "—" : row.rating.toFixed(1)),
          h("td", {}, use));
      })));
    replace(body, table, h("p", {class: "muted small"}, "Fail and warn are shares of checked takes; kept is a share of all takes. Covers the group and job chosen above."));
  }
  function publishable() {
    const f = filters();
    return data.candidates.filter(c => c.status === "kept" && !c.published && (f.group === "all" || c.group === f.group));
  }
  function renderPublish() {
    const ready = publishable();
    const scope = filters().group === "all" ? "" : ` in ${groupLabel(filters().group)}`;
    $("publish-count").textContent = ready.length ? `${plural(ready.length, "kept take")} ready for playback${scope}` : `No kept takes to publish${scope}`;
    $("publish").textContent = ready.length > 64 ? "Publish next 64 kept takes" : "Publish kept takes";
    $("publish").disabled = !ready.length;
  }
  function publicationNotice(result, message) {
    if (result.listener_error) notice(`${message} Listener restart failed: ${result.listener_error}`, true);
    else notice(`${message} ${result.listener_updated ? "Listener refreshed." : "Restart your listener to load the change."}`);
  }

  // ---------- review actions ----------
  function currentTake(id) { return data && byId(data.candidates, id); }
  function setCurrent(id) {
    if (ui.current === id) return;
    ui.current = id;
    for (const node of document.querySelectorAll(".take-card")) node.classList.toggle("current", node.dataset.id === id);
  }
  function visibleCards() { return [...document.querySelectorAll("#lines-review .take-card")]; }
  function move(delta) {
    const list = visibleCards();
    if (!list.length) return;
    const index = list.findIndex(node => node.dataset.id === ui.current);
    const next = list[index < 0 ? (delta > 0 ? 0 : list.length - 1) : Math.max(0, Math.min(list.length - 1, index + delta))];
    next.focus({preventScroll: true});
    next.scrollIntoView({block: "nearest", behavior: "smooth"});
  }
  function setReview(id, status, advance) {
    const take = currentTake(id);
    if (!take) return;
    if (take.published) { notice("Remove this take from playback before changing its review.", true); return; }
    if (advance) move(1);
    if (status === "rejected") ui.revealedTakes.add(id);
    take.status = status;
    take.rejected_by = status === "rejected" ? "user" : null;
    render();
    queue(async () => {
      await post("review", {candidate_ids: [id], status});
      notice({kept: "Kept. Publish kept takes when you are ready.", rejected: "Rejected; it stays here for comparison.", pending: "Back to awaiting review."}[status]);
    });
  }
  function setRating(id, rating) {
    const take = currentTake(id);
    if (!take) return;
    take.rating = rating;
    render();
    queue(async () => {
      await post("rate", {candidate_id: id, rating});
      notice(rating ? `Rated ${rating} of 5.` : "Rating cleared.");
    });
  }
  function saveNote(id) {
    const take = currentTake(id);
    if (!take || !ui.notes.has(id)) return;
    const note = ui.notes.get(id);
    if (note === take.note) { ui.notes.delete(id); return; }
    if (note.length > 500) { notice("Notes are limited to 500 characters.", true); return; }
    queue(async () => {
      await post("rate", {candidate_id: id, note});  // leaves the rating alone, even if set elsewhere meanwhile
      if (ui.notes.get(id) === note) ui.notes.delete(id);
      cards.delete(id);
      render();
      notice("Note saved.");
    });
  }

  // ---------- update ----------
  function initialise() {
    const names = allGroups();
    ui.group = names.find(name => data.phrases.some(p => p.group === name && !p.archived)) || names[0] || "";
    fillForm(data.controls);
  }
  function render() {
    if (!data) return;
    preserveFocus(() => {
      renderGroups();
      renderChecker();
      renderJobs();
      renderPhrases();
      renderPalette();
      renderReferences();
      renderForm();
      renderSummary();
      renderReview();
      renderPublish();
    });
  }
  function update(next) {
    const first = !data;
    data = next;
    if (first) initialise();
    render();
  }

  // ---------- events ----------
  $("refresh").addEventListener("click", () => refresh(true).then(() => notice("Workspace refreshed.")).catch(error => notice(error.message, true)));
  $("shortcuts-toggle").addEventListener("click", toggleShortcuts);
  function toggleShortcuts() {
    $("shortcut-help").hidden = !$("shortcut-help").hidden;
    $("shortcuts-toggle").setAttribute("aria-expanded", String(!$("shortcut-help").hidden));
  }
  $("group").addEventListener("change", () => { ui.group = $("group").value; ui.selected.clear(); render(); });
  $("show-archived").addEventListener("change", render);
  $("show-archived-references").addEventListener("change", render);
  $("select-phrases").addEventListener("click", () => {
    const phrases = data.phrases.filter(p => p.group === ui.group && !p.archived);
    const clear = phrases.every(p => ui.selected.has(p.id));
    for (const p of phrases) { if (clear) ui.selected.delete(p.id); else ui.selected.add(p.id); }
    render();
  });
  $("new-phrase").addEventListener("input", () => showWarning($("new-phrase-warning"), tagProblems($("new-phrase").value)));
  $("tag-filter").addEventListener("input", filterPalette);
  $("new-phrase-form").addEventListener("submit", event => {
    event.preventDefault();
    const submit = event.submitter || $("new-phrase-form").querySelector("button[type=submit]");
    perform(submit, async () => {
      const text = $("new-phrase").value.trim();
      if (!text) { $("new-phrase").focus(); throw new Error("Write the line first."); }
      if (!ui.group) throw new Error("There is no response group to add the line to.");
      const result = await post("phrases", {group: ui.group, text});
      $("new-phrase").value = "";
      showWarning($("new-phrase-warning"), []);
      if (result.phrase?.id) ui.selected.add(result.phrase.id);
      render();
      notice(unknownTagNotice(result, "Line added and selected for generation."), Boolean(result.unknown_tags?.length));
    });
  });
  document.addEventListener("focusin", event => {
    if (event.target instanceof HTMLTextAreaElement && event.target.dataset.tagTarget) ui.lastTagTarget = event.target;
  });
  // Reference upload.
  $("reference-form").addEventListener("submit", event => {
    event.preventDefault();
    perform($("upload-reference"), async () => {
      const file = $("reference-file").files[0];
      const name = $("reference-name").value.trim();
      const transcript = $("reference-transcript").value.trim();
      if (!file) { $("reference-file").focus(); throw new Error("Choose a recording first."); }
      if (!file.size || file.size > MAX_UPLOAD) throw new Error("Choose an audio file of at most 10 MB.");
      if (!name) { $("reference-name").focus(); throw new Error("Give the reference a name."); }
      if (!transcript) { $("reference-transcript").focus(); throw new Error("Write the exact words spoken in the recording."); }
      const uploaded = await post("reference-audio", file, true);
      const id = uploaded.reference?.id;
      if (!id) throw new Error("The recording was saved but no reference came back; refresh and edit it.");
      await post("references", {id, name, transcript});
      $("reference-file").value = "";
      $("reference-name").value = "";
      $("reference-transcript").value = "";
      $("reference-upload").open = false;
      notice(`Reference “${name}” saved (${seconds(uploaded.reference.seconds || 0)}). Tick it under References to use it.`);
    });
  });
  // Controls form.
  for (const id of ["caption", ...CONTROL_FIELDS]) {
    $(id).addEventListener("input", () => { markDirty(); renderForm(); });
  }
  $("caption").addEventListener("input", () => {
    $("controls-error").hidden = !/[[\]]/.test($("caption").value);
    $("controls-error").textContent = "The caption cannot contain square brackets; put inline tags in the line text.";
  });
  // Enter in a field must never start a paid generation; only the button does.
  $("controls-form").addEventListener("submit", event => event.preventDefault());
  $("generate").addEventListener("click", () => {
    perform($("generate"), async () => {
      const controls = readControls();
      const phraseIds = data.phrases.filter(p => ui.selected.has(p.id)).map(p => p.id);
      if (!phraseIds.length) throw new Error("Select at least one line.");
      await generate({controls, save_controls: true, phrase_ids: phraseIds}, "Job queued");
      ui.formDirty = false;
      ui.formSaved = "";
      render();
    });
  });
  $("save-controls").addEventListener("click", () => perform($("save-controls"), async () => {
    const controls = readControls();
    await post("controls", {controls});
    ui.formDirty = false;
    ui.formSaved = "";
    render();
    notice("Controls saved as the form's defaults.");
  }));
  // Checker.
  $("checker-device").addEventListener("change", () => {
    const device = $("checker-device").value;
    queue(async () => {
      await post("checker", {device});
      notice(device === "cuda" ? "Checker set to CUDA; it switches before its next take. If CUDA is not set up, switch back to CPU." : "Checker set to CPU; it switches before its next take.");
    });
  });
  $("jobs-more").addEventListener("click", () => { ui.jobsExpanded = !ui.jobsExpanded; render(); });
  // Review filters.
  for (const id of ["filter-group", "filter-check", "filter-review", "filter-job", "show-hidden"]) $(id).addEventListener("change", render);
  $("blind").addEventListener("change", () => {
    ui.blind = $("blind").checked ? new Map() : null;
    cards.clear();
    render();
    notice(ui.blind ? "Blind mode: controls, jobs and take numbers are hidden and takes are shuffled within each line." : "Blind mode off.");
  });
  $("publish").addEventListener("click", () => perform($("publish"), async () => {
    const ids = publishable().slice(0, 64).map(c => c.id);
    const result = await post("publish", {candidate_ids: ids});
    publicationNotice(result, `${plural(ids.length, "kept take")} published to playback.`);
  }));
  // Keyboard review.
  document.addEventListener("keydown", event => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented) return;
    const target = event.target;
    if (target instanceof HTMLTextAreaElement && target.dataset.note) {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        const id = target.dataset.note;
        saveNote(id);
        document.querySelector(`.take-card[data-id="${id}"]`)?.focus({preventScroll: true});
      } else if (event.key === "Escape") {
        event.preventDefault();
        document.querySelector(`.take-card[data-id="${target.dataset.note}"]`)?.focus({preventScroll: true});
      }
      return;
    }
    if (isTyping(target)) return;
    const onCard = target instanceof Element && target.classList.contains("take-card");
    const idle = target === document.body || target === document.documentElement || onCard;
    const key = event.key;
    if (key === "?") { event.preventDefault(); toggleShortcuts(); return; }
    if (key === "n" || key === "N" || (onCard && key === "ArrowDown")) { event.preventDefault(); move(1); return; }
    if (key === "p" || key === "P" || (onCard && key === "ArrowUp")) { event.preventDefault(); move(-1); return; }
    const take = ui.current && currentTake(ui.current);
    if (!take) return;
    if (key === " " && idle) { event.preventDefault(); togglePlay(take.id, take.audio_url); return; }
    if (target instanceof HTMLButtonElement && (key === " " || key === "Enter")) return;
    const lower = key.toLowerCase();
    if (lower === "k") { event.preventDefault(); setReview(take.id, "kept", true); }
    else if (lower === "r") { event.preventDefault(); setReview(take.id, "rejected", true); }
    else if (lower === "u") { event.preventDefault(); setReview(take.id, "pending", false); }
    else if (/^[0-5]$/.test(key)) { event.preventDefault(); setRating(take.id, key === "0" ? null : Number(key)); }
    else if (lower === "e") {
      event.preventDefault();
      const note = document.querySelector(`[data-note="${take.id}"]`);
      if (note) { note.focus(); note.setSelectionRange(note.value.length, note.value.length); }
    }
  });

  refresh(true)
    .then(() => notice(data.candidates.length ? "Workspace ready. Only published takes are used for playback." : "Workspace ready. Add a line and generate, or wait for an agent's takes to appear."))
    .catch(error => notice(error.message, true))
    .finally(schedulePoll);
})();
