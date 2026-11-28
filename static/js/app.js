(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  const CONFIG = JSON.parse($("#config").textContent);
  const SAMPLES = CONFIG.samples;
  const MAX_SIDE = 1024; // uploads are downscaled; enough detail for the detector, small to send
  const PANTRY_KEY = "pic2plate.pantry";

  const state = {
    shots: [],               // {id, url, status: 'loading'|'done'|'error', result, error}
    manual: [],              // ingredient names typed by the user
    dismissed: new Set(),    // scanned ingredients the user removed
    filters: new Set(),
    pantry: new Set(loadPantry()),
  };
  let nextId = 1;

  // ------------------------------------------------------------------ helpers
  function toast(message) {
    const node = $("#toast");
    node.textContent = message;
    node.hidden = false;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => (node.hidden = true), 3500);
  }

  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "style") {
        // Object.assign ignores custom properties like --c, so set each one explicitly.
        for (const [prop, val] of Object.entries(v)) {
          if (prop.startsWith("--")) node.style.setProperty(prop, val);
          else node.style[prop] = val;
        }
      }
      else if (k === "dataset") Object.assign(node.dataset, v);
      else node[k] = v;
    }
    for (const child of children) if (child != null && child !== false) node.append(child);
    return node;
  }

  const pct = (x) => `${Math.round(x * 100)}%`;

  /** Downscale an image Blob to a JPEG no larger than MAX_SIDE on its longest edge. */
  async function shrink(blob) {
    const bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const canvas = el("canvas", { width: Math.round(bitmap.width * scale), height: Math.round(bitmap.height * scale) });
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close?.();
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  }

  // ------------------------------------------------------------------ pantry
  function loadPantry() {
    try {
      const saved = JSON.parse(localStorage.getItem(PANTRY_KEY));
      if (Array.isArray(saved)) return saved;
    } catch { /* ignore */ }
    return CONFIG.defaultPantry;
  }

  function savePantry() {
    localStorage.setItem(PANTRY_KEY, JSON.stringify([...state.pantry]));
    $("#pantry-count").textContent = `${state.pantry.size} assumed`;
  }

  function renderPantry() {
    $$(".staple").forEach((b) => b.setAttribute("aria-pressed", state.pantry.has(b.dataset.item)));
    $("#pantry-count").textContent = `${state.pantry.size} assumed`;
  }

  $$(".staple").forEach((btn) => btn.addEventListener("click", () => {
    const item = btn.dataset.item;
    state.pantry.has(item) ? state.pantry.delete(item) : state.pantry.add(item);
    btn.setAttribute("aria-pressed", state.pantry.has(item));
    savePantry();
  }));
  $("#pantry-reset").addEventListener("click", () => {
    state.pantry = new Set(CONFIG.defaultPantry);
    renderPantry();
    savePantry();
  });
  $("#pantry-none").addEventListener("click", () => {
    state.pantry.clear();
    renderPantry();
    savePantry();
  });

  // ------------------------------------------------------------------ ingredients
  const CERTAINTY = { high: 3, medium: 2, low: 1 };

  /** A short badge for an item: Claude's certainty in hybrid mode, the detector score in local mode. */
  function itemBadge(item) {
    if (item.certainty) return item.certainty;
    return item.confidence != null ? pct(item.confidence) : null;
  }

  function scannedIngredients() {
    // name -> the most confident sighting of it across all photos
    const best = new Map();
    const rank = (i) => (i.certainty ? CERTAINTY[i.certainty] : i.confidence ?? 0);
    for (const shot of state.shots) {
      if (shot.status !== "done") continue;
      for (const item of shot.result.ingredients) {
        const prev = best.get(item.ingredient);
        if (!prev || rank(item) > rank(prev)) best.set(item.ingredient, item);
      }
    }
    for (const name of state.dismissed) best.delete(name);
    return best;
  }

  function currentIngredients() {
    const names = [...scannedIngredients().keys()];
    for (const m of state.manual) if (!names.includes(m)) names.push(m);
    return names;
  }

  function renderChips() {
    const box = $("#chips");
    $$(".chip", box).forEach((c) => c.remove());
    const scanned = scannedIngredients();

    const makeChip = (name, item) => {
      const remove = el("button", { type: "button", textContent: "×", title: `Remove ${name}` });
      remove.setAttribute("aria-label", `Remove ${name}`);
      remove.addEventListener("click", () => removeIngredient(name));
      const badge = item ? itemBadge(item) : null;
      const chip = el("span", { className: item ? `chip ${item.certainty === "low" ? "low" : ""}` : "chip manual" },
        name, badge ? el("small", { textContent: badge }) : null, remove);
      if (item?.detail) chip.title = item.quantity ? `${item.detail} (${item.quantity})` : item.detail;
      return chip;
    };

    for (const [name, item] of scanned) box.append(makeChip(name, item));
    for (const name of state.manual) if (!scanned.has(name)) box.append(makeChip(name, null));

    const count = currentIngredients().length;
    $("#empty-chips").hidden = count > 0;
    $("#clear-all").hidden = count === 0;
    $("#find-button").disabled = count === 0;
  }

  function removeIngredient(name) {
    state.manual = state.manual.filter((m) => m !== name);
    state.dismissed.add(name);
    renderChips();
  }

  function addManual(name) {
    name = name.trim().toLowerCase();
    if (!name) return;
    state.dismissed.delete(name);
    if (!state.manual.includes(name)) state.manual.push(name);
    renderChips();
  }

  // ------------------------------------------------------------------ photos with boxes
  /** An image with its detection boxes drawn on top, letterboxed to fit its container. */
  function annotatedImage(shot, { labels }) {
    const [w, h] = shot.result?.size ?? [1, 1];
    const frame = el("div", {
      className: "frame",
      style: { aspectRatio: `${w} / ${h}`, [w >= h ? "width" : "height"]: "100%" },
    }, el("img", { src: shot.url, alt: "" }));

    for (const obj of shot.result?.objects ?? []) {
      const [x1, y1, x2, y2] = obj.box;
      const box = el("div", {
        className: "box",
        style: {
          left: pct(x1), top: pct(y1), width: pct(x2 - x1), height: pct(y2 - y1),
          "--c": colorFor(shot, obj.ingredient),
        },
      });
      if (labels) box.append(el("span", { textContent: obj.ingredient }));
      frame.append(box);
    }
    return frame;
  }

  const BOX_COLORS = ["#7fe0a6", "#ffb36b", "#8ab4ff", "#f7a1c4", "#c9a3ff", "#6fe3d6", "#ffe066",
                      "#ff8f80", "#b5e86b", "#ffc6a8"];

  /** A stable colour per ingredient within one photo, matching its swatch in the viewer list. */
  function colorFor(shot, name) {
    const names = shot.result.ingredients.map((i) => i.ingredient);
    const i = names.indexOf(name);
    return BOX_COLORS[(i < 0 ? names.length : i) % BOX_COLORS.length];
  }

  function shotSummary(shot) {
    const items = shot.result.ingredients;
    if (!items.length) return ["No food found", "tap to see details"];
    const names = items.map((i) => i.ingredient);
    return [
      names.length > 2 ? `${names.slice(0, 2).join(", ")} +${names.length - 2}` : names.join(", "),
      `${items.length} item${items.length === 1 ? "" : "s"} · ${shot.result.objects.length} boxes`,
    ];
  }

  function renderShot(shot) {
    let li = $(`.shot[data-id="${shot.id}"]`);
    if (!li) {
      li = el("li", { className: "shot", dataset: { id: shot.id } });
      $("#shots").append(li);
    }
    li.className = `shot ${shot.status}`;
    li.replaceChildren();

    const open = el("button", { type: "button", className: "shot-open" });
    open.setAttribute("aria-label", "View detections");
    open.append(shot.status === "done" ? annotatedImage(shot, { labels: false }) : el("img", { src: shot.url, alt: "" }));
    open.disabled = shot.status !== "done";
    open.addEventListener("click", () => openViewer(shot));

    const label = el("div", { className: "shot-label" });
    if (shot.status === "loading") label.textContent = CONFIG.visionMode === "hybrid" ? "Identifying…" : "Detecting…";
    else if (shot.status === "error") label.textContent = shot.error;
    else {
      const [main, sub] = shotSummary(shot);
      if (!shot.result.ingredients.length) li.classList.add("unsure");
      label.append(main, el("small", { textContent: sub }));
    }

    const remove = el("button", { type: "button", className: "shot-remove", textContent: "×" });
    remove.setAttribute("aria-label", "Remove photo");
    remove.addEventListener("click", () => removeShot(shot.id));

    li.append(open, label, remove);
  }

  function removeShot(id) {
    const shot = state.shots.find((s) => s.id === id);
    if (!shot) return;
    URL.revokeObjectURL(shot.url);
    state.shots = state.shots.filter((s) => s.id !== id);
    $(`.shot[data-id="${id}"]`)?.remove();
    renderChips();
  }

  // ------------------------------------------------------------------ viewer
  const viewer = $("#viewer");

  function openViewer(shot) {
    const { ingredients, mode, model } = shot.result;
    $("#viewer-image").replaceChildren(annotatedImage(shot, { labels: true }));

    const list = $("#viewer-list");
    list.replaceChildren();
    for (const item of ingredients) {
      const facts = [item.quantity, item.category].filter(Boolean).join(" · ");
      const located = item.boxes ? `${item.boxes} box${item.boxes === 1 ? "" : "es"}` : "not located in the photo";
      const badge = itemBadge(item);
      list.append(el("li", { className: item.boxes ? "" : "dim" },
        el("span", { className: "swatch", style: { "--c": colorFor(shot, item.ingredient) } }),
        el("div", {},
          el("strong", { textContent: badge ? `${item.ingredient} · ${badge}` : item.ingredient }),
          item.detail ? el("small", { className: "detail", textContent: item.detail }) : null,
          el("small", { textContent: [facts, located].filter(Boolean).join(" · ") }))));
    }

    $("#viewer-summary").textContent = ingredients.length
      ? `${ingredients.length} item${ingredients.length === 1 ? "" : "s"} found`
      : "No food found. Add items by name below the photos.";
    $("#viewer-mode").textContent = mode === "hybrid"
      ? `Identified by ${model}, boxes by OWLv2`
      : "Local mode: OWLv2 with a built-in food vocabulary (no label reading)";
    viewer.showModal();
  }
  $("#viewer-close").addEventListener("click", () => viewer.close());
  viewer.addEventListener("click", (e) => { if (e.target === viewer) viewer.close(); });

  // ------------------------------------------------------------------ analyze
  async function analyze(blob, name = "photo.jpg") {
    let small;
    try {
      small = await shrink(blob);
    } catch {
      toast(`${name} isn't an image we can read.`);
      return;
    }
    const shot = { id: nextId++, url: URL.createObjectURL(small), status: "loading" };
    state.shots.push(shot);
    renderShot(shot);

    const body = new FormData();
    body.append("images", small, name);
    try {
      const res = await fetch("/api/predict", { method: "POST", body });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const result = data.results[0];
      if (result.error) throw new Error(result.error);
      shot.status = "done";
      shot.result = result;
      for (const i of result.ingredients) state.dismissed.delete(i.ingredient);
      if (!result.ingredients.length) toast(`No food found in ${name}. You can add items by name.`);
    } catch (err) {
      shot.status = "error";
      shot.error = "Couldn't analyze";
      toast(`Couldn't analyze ${name}: ${err.message}`);
    }
    if (state.shots.includes(shot)) {
      renderShot(shot);
      renderChips();
    }
  }

  function analyzeFiles(files) {
    const images = [...files].filter((f) => f.type.startsWith("image/"));
    if (!images.length) return toast("Those don't look like images.");
    images.forEach((f) => analyze(f, f.name));
  }

  // ------------------------------------------------------------------ upload + samples
  const dropzone = $("#dropzone");
  $("#file-input").addEventListener("change", (e) => {
    analyzeFiles(e.target.files);
    e.target.value = "";
  });
  ["dragenter", "dragover"].forEach((t) => dropzone.addEventListener(t, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((t) => dropzone.addEventListener(t, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragging");
  }));
  dropzone.addEventListener("drop", (e) => analyzeFiles(e.dataTransfer.files));

  $("#sample-button").addEventListener("click", async () => {
    for (const file of SAMPLES) {
      const res = await fetch(`/static/img/samples/${file}`);
      analyze(await res.blob(), file);
    }
  });

  // ------------------------------------------------------------------ camera
  const video = $("#video");
  let stream = null;

  async function startCamera() {
    const errorEl = $("#camera-error");
    errorEl.textContent = "";
    if (!navigator.mediaDevices?.getUserMedia) {
      errorEl.textContent = "Camera access needs HTTPS or localhost.";
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 } },
      });
      video.srcObject = stream;
      await video.play();
      $("#camera-placeholder").hidden = true;
      $("#shutter").hidden = false;
    } catch (err) {
      errorEl.textContent = err.name === "NotAllowedError"
        ? "Camera permission was denied."
        : "No camera found. Try uploading a photo instead.";
    }
  }

  function stopCamera() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
    $("#camera-placeholder").hidden = false;
    $("#shutter").hidden = true;
  }

  $("#camera-start").addEventListener("click", startCamera);
  $("#shutter").addEventListener("click", () => {
    if (!video.videoWidth) return;
    const canvas = el("canvas", { width: video.videoWidth, height: video.videoHeight });
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => analyze(blob, "camera.jpg"), "image/jpeg", 0.92);
    const cam = $(".camera");
    cam.classList.remove("flash");
    void cam.offsetWidth;
    cam.classList.add("flash");
  });

  $$(".tab").forEach((tab) => tab.addEventListener("click", () => {
    $$(".tab").forEach((t) => {
      t.classList.toggle("active", t === tab);
      t.setAttribute("aria-selected", t === tab);
    });
    $$(".tab-panel").forEach((p) => (p.hidden = p.dataset.panel !== tab.dataset.tab));
    if (tab.dataset.tab === "camera") startCamera();
    else stopCamera();
  }));

  // ------------------------------------------------------------------ ingredient controls
  $("#add-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("#add-input");
    input.value.split(",").forEach(addManual);
    input.value = "";
  });

  $("#clear-all").addEventListener("click", () => {
    state.manual = [];
    for (const name of scannedIngredients().keys()) state.dismissed.add(name);
    renderChips();
  });

  $$(".filter").forEach((btn) => btn.addEventListener("click", () => {
    const key = btn.dataset.filter;
    const on = !state.filters.has(key);
    on ? state.filters.add(key) : state.filters.delete(key);
    btn.setAttribute("aria-pressed", on);
  }));

  // ------------------------------------------------------------------ recipes
  function renderSkeletons(n = 6) {
    const grid = $("#recipe-grid");
    grid.replaceChildren();
    for (let i = 0; i < n; i++) {
      grid.append(el("div", { className: "skeleton" },
        el("div", { className: "s-img" }), el("div", { className: "s-line" }), el("div", { className: "s-line short" })));
    }
  }

  function renderRecipes(recipes) {
    const grid = $("#recipe-grid");
    grid.replaceChildren();
    if (!recipes.length) {
      grid.append(el("div", { className: "empty-state" },
        el("strong", { textContent: "No matches yet" }),
        "Try adding a few more ingredients or removing a dietary filter."));
      return;
    }
    const tpl = $("#recipe-template");
    recipes.forEach((r, i) => {
      const card = tpl.content.firstElementChild.cloneNode(true);
      card.style.animationDelay = `${i * 50}ms`;
      $(".recipe-media", card).href = r.url;
      const img = $("img", card);
      if (r.image) {
        img.src = r.image;
        img.alt = r.title;
      } else img.remove();
      if (!r.missed.length) $(".recipe-media", card).append(el("span", { className: "ready", textContent: "Ready to cook" }));
      const link = $("h3 a", card);
      link.href = r.url;
      link.textContent = r.title;

      const meta = [`Uses ${r.used.length} of your items`];
      if (r.pantry.length) meta.push(`${r.pantry.length} from pantry`);
      if (r.minutes) meta.push(`${r.minutes} min`);
      $(".recipe-meta", card).textContent = meta.join(" · ");

      const uses = $(".recipe-uses", card);
      r.used.forEach((u) => uses.append(el("span", { className: "tag", textContent: u.toLowerCase() })));

      const need = $(".recipe-need", card);
      if (r.missed.length) {
        const shown = r.missed.slice(0, 4).map((m) => m.toLowerCase()).join(", ");
        need.textContent = `Still need: ${shown}${r.missed.length > 4 ? ` +${r.missed.length - 4} more` : ""}`;
      } else need.textContent = "You have everything for this one.";
      grid.append(card);
    });
  }

  $("#find-button").addEventListener("click", async () => {
    const btn = $("#find-button");
    const ingredients = currentIngredients();
    const status = $("#recipes-status");
    const original = btn.innerHTML;
    btn.disabled = true;
    btn.replaceChildren(el("span", { className: "spinner" }), "Finding recipes…");
    status.textContent = `Searching with ${ingredients.join(", ")}…`;
    renderSkeletons();
    $("#recipes").scrollIntoView({ behavior: "smooth" });

    try {
      const res = await fetch("/api/recipes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ingredients, filters: [...state.filters], pantry: [...state.pantry] }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      renderRecipes(data.recipes);
      status.textContent = data.recipes.length
        ? `${data.recipes.length} recipes: most of your items first, then fewest to buy.`
        : "Nothing matched.";
    } catch (err) {
      $("#recipe-grid").replaceChildren();
      status.textContent = "Something went wrong.";
      toast(err.message);
    } finally {
      btn.innerHTML = original;
      btn.disabled = currentIngredients().length === 0;
    }
  });

  // ------------------------------------------------------------------ misc
  const header = $(".site-header");
  addEventListener("scroll", () => header.classList.toggle("scrolled", scrollY > 8), { passive: true });

  renderPantry();
  renderChips();
})();
