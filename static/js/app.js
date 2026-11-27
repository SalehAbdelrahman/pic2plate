(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  const SAMPLES = ["carrots", "yellow-onion", "potato", "red-bell-pepper"];
  const MAX_SIDE = 640; // photos are downscaled before upload; the model only needs 224px

  const state = {
    shots: [],               // {id, url, status: 'loading'|'done'|'error', predictions, error}
    manual: [],              // ingredient names typed by the user
    dismissed: new Set(),    // scanned ingredients the user removed
    filters: new Set(),
  };
  let nextId = 1;

  // ------------------------------------------------------------------ helpers
  function toast(message) {
    const el = $("#toast");
    el.textContent = message;
    el.hidden = false;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => (el.hidden = true), 3500);
  }

  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    Object.assign(node, props);
    for (const child of children) if (child != null) node.append(child);
    return node;
  }

  /** Downscale an image Blob to a JPEG no larger than MAX_SIDE on its longest edge. */
  async function shrink(blob) {
    const bitmap = await createImageBitmap(blob);
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const canvas = el("canvas", { width: Math.round(bitmap.width * scale), height: Math.round(bitmap.height * scale) });
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close?.();
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  }

  // ------------------------------------------------------------------ ingredients
  function scannedIngredients() {
    const best = new Map();
    for (const shot of state.shots) {
      if (shot.status !== "done") continue;
      for (const p of shot.predictions) {
        if (!p.confident) continue; // unsure guesses are shown on the photo, not added
        const prev = best.get(p.ingredient);
        if (!prev || p.confidence > prev) best.set(p.ingredient, p.confidence);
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

    const makeChip = (name, confidence) => {
      const remove = el("button", { type: "button", textContent: "×", title: `Remove ${name}` });
      remove.setAttribute("aria-label", `Remove ${name}`);
      remove.addEventListener("click", () => removeIngredient(name));
      return el("span", { className: confidence == null ? "chip manual" : "chip" },
        name,
        confidence == null ? null : el("small", { textContent: `${Math.round(confidence * 100)}%` }),
        remove);
    };

    for (const [name, conf] of scanned) box.append(makeChip(name, conf));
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

  // ------------------------------------------------------------------ shots
  function renderShot(shot) {
    let li = $(`.shot[data-id="${shot.id}"]`);
    if (!li) {
      li = el("li", { className: "shot" });
      li.dataset.id = shot.id;
      const remove = el("button", { type: "button", className: "shot-remove", textContent: "×" });
      remove.setAttribute("aria-label", "Remove photo");
      remove.addEventListener("click", () => removeShot(shot.id));
      li.append(el("img", { src: shot.url, alt: "" }), el("div", { className: "shot-label" }), remove);
      $("#shots").append(li);
    }
    li.className = `shot ${shot.status}`;
    const label = $(".shot-label", li);
    label.replaceChildren();
    if (shot.status === "loading") label.textContent = "Analyzing…";
    else if (shot.status === "error") label.textContent = shot.error;
    else {
      const top = shot.predictions[0];
      const pct = `${Math.round(top.confidence * 100)}%`;
      if (top.confident) {
        label.append(top.ingredient, el("small", { textContent: `${top.label.replace(/-/g, " ")} · ${pct}` }));
      } else {
        li.classList.add("unsure");
        label.append("Not sure", el("small", { textContent: `best guess: ${top.ingredient} · ${pct}` }));
      }
      $("img", li).alt = top.ingredient;
    }
  }

  function removeShot(id) {
    const shot = state.shots.find((s) => s.id === id);
    if (!shot) return;
    URL.revokeObjectURL(shot.url);
    state.shots = state.shots.filter((s) => s.id !== id);
    $(`.shot[data-id="${id}"]`)?.remove();
    renderChips();
  }

  async function analyze(blob, name = "photo.jpg") {
    let small;
    try {
      small = await shrink(blob);
    } catch {
      toast(`${name} isn't an image we can read.`);
      return;
    }
    const shot = { id: nextId++, url: URL.createObjectURL(small), status: "loading", predictions: [] };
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
      shot.predictions = result.predictions;
      for (const p of result.predictions) state.dismissed.delete(p.ingredient);
      if (!result.predictions.some((p) => p.confident)) {
        toast(`Not sure what's in ${name}. Add it by name below if you know.`);
      }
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
    for (const name of SAMPLES) {
      const res = await fetch(`/static/img/samples/${name}.jpg`);
      analyze(await res.blob(), `${name}.jpg`);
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

  // ------------------------------------------------------------------ pantry controls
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
      const media = $(".recipe-media", card);
      media.href = r.url;
      const img = $("img", card);
      if (r.image) {
        img.src = r.image;
        img.alt = r.title;
      } else img.remove();
      const link = $("h3 a", card);
      link.href = r.url;
      link.textContent = r.title;

      const meta = [];
      meta.push(`Uses ${r.used.length} of your ingredients`);
      if (r.missed.length) meta.push(`${r.missed.length} more needed`);
      if (r.minutes) meta.push(`${r.minutes} min`);
      $(".recipe-meta", card).textContent = meta.join(" · ");

      const uses = $(".recipe-uses", card);
      r.used.slice(0, 4).forEach((u) => uses.append(el("span", { className: "tag", textContent: u.toLowerCase() })));
      if (r.used.length > 4) uses.append(el("span", { className: "tag more", textContent: `+${r.used.length - 4}` }));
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
        body: JSON.stringify({ ingredients, filters: [...state.filters] }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      renderRecipes(data.recipes);
      status.textContent = data.recipes.length
        ? `${data.recipes.length} recipes, best matches first.`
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

  renderChips();
})();
