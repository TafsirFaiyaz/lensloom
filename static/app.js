/* LensLoom Local Web UI — Vanilla JS (Zero Build Step, 100% Offline) */

const state = {
  tab: "gallery",
  config: null,
  filtersMeta: null,
  filters: {
    category: "",
    country: "",
    city: "",
    year_month: "",
    event_id: "",
    social_tag: "",
    person: "",
    scene_tag: "",
    anime_title: "",
    game_title: "",
    only_blurry: false,
    only_bursts: false,
    only_duplicates: false,
    q: "",
  },
  galleryItems: [],
  galleryTotal: 0,
  galleryOffset: 0,
  galleryLimit: 80,
  reviewItems: [],
  reviewIndex: 0,
  calibrationItems: [],
  scanEventSource: null,
  organizeInPlace: true,
};

const CATEGORY_COLORS = {
  me: "#60a5fa",
  others: "#38bdf8",
  quran_hadith: "#34d399",
  quotes: "#a78bfa",
  memes: "#fbbf24",
  prompts: "#818cf8",
  documents_receipts: "#fb923c",
  notes_study: "#2dd4bf",
  code_ui: "#22d3ee",
  anime: "#f472b6",
  games: "#a3e635",
  chats_web: "#67e8f9",
  scenery_objects: "#4ade80",
  wallpapers_art: "#c084fc",
  uncategorized: "#94a3b8",
};

function categoryColor(key) {
  return CATEGORY_COLORS[key] || "#94a3b8";
}

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), 3200);
}

async function api(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function selectFolderNative(title) {
  // Prefer native pywebview OS dialog when running as a desktop app.
  if (window.pywebview && window.pywebview.api && window.pywebview.api.select_folder) {
    try {
      const picked = await window.pywebview.api.select_folder(title);
      return picked || "";
    } catch (_) {
      // Fall through to backend helper.
    }
  }
  const res = await api("/api/browse-folder", { method: "POST" });
  if (res.error) showToast(res.error);
  return res.path || "";
}

async function checkVlmStatus() {
  const pill = $("vlmStatusPill");
  if (!pill) return;
  try {
    const h = await api("/api/health?check_ollama=true");
    if (h.ollama && h.ollama.reachable && h.ollama.model_available) {
      pill.textContent = "VLM Ready";
      pill.className = "vlm-pill online";
      pill.title = "Local Ollama VLM ready (100% offline)";
    } else {
      pill.textContent = "VLM Offline (Passes 0–2 OK)";
      pill.className = "vlm-pill offline";
      pill.title = (h.ollama && h.ollama.error) || "Start Ollama & pull qwen2.5vl:3b for Pass 3";
    }
  } catch (_) {
    pill.textContent = "Local Mode";
  }
}

/* === Initialization === */

async function init() {
  state.config = await api("/api/config");
  bindEvents();
  await refreshFilters();
  await loadGallery(true);
  await checkOngoingScan();
  checkVlmStatus();
}

function bindEvents() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Debounced FTS5 search
  let searchTimer = null;
  $("searchInput").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.filters.q = e.target.value.trim();
      if (state.tab !== "gallery") switchTab("gallery");
      loadGallery(true);
    }, 220);
  });

  // Sidebar dropdowns & toggles
  const selectMap = [
    ["filterCountry", "country"],
    ["filterCity", "city"],
    ["filterMonth", "year_month"],
    ["filterEvent", "event_id"],
    ["filterSocial", "social_tag"],
    ["filterPerson", "person"],
    ["filterScene", "scene_tag"],
    ["filterAnime", "anime_title"],
    ["filterGame", "game_title"],
  ];
  for (const [elId, key] of selectMap) {
    $(elId).addEventListener("change", (e) => {
      state.filters[key] = e.target.value;
      loadGallery(true);
    });
  }

  $("toggleBlurry").addEventListener("change", (e) => {
    state.filters.only_blurry = e.target.checked;
    loadGallery(true);
  });
  $("toggleBursts").addEventListener("change", (e) => {
    state.filters.only_bursts = e.target.checked;
    loadGallery(true);
  });
  $("toggleDuplicates").addEventListener("change", (e) => {
    state.filters.only_duplicates = e.target.checked;
    loadGallery(true);
  });

  $("clearFiltersBtn").addEventListener("click", resetFilters);
  $("loadMoreBtn").addEventListener("click", () => loadGallery(false));

  // Scan drawer
  $("openScanBtn").addEventListener("click", () => $("scanDrawer").classList.toggle("hidden"));
  $("closeScanBtn").addEventListener("click", () => $("scanDrawer").classList.add("hidden"));
  $("browseFolderBtn").addEventListener("click", async () => {
    try {
      const picked = await selectFolderNative("Select Source Photo Folder (Read-Only)");
      if (picked) $("scanFolderInput").value = picked;
    } catch (err) {
      showToast(err.message);
    }
  });
  $("startScanBtn").addEventListener("click", startScan);
  $("classifyPendingBtn").addEventListener("click", classifyPendingOnly);
  $("vlmStatusPill").addEventListener("click", checkVlmStatus);

  // Face calibration slider
  $("thresholdSlider").addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    $("thresholdVal").textContent = val.toFixed(2);
    renderCalibrationGrid(val);
  });
  $("applyThresholdBtn").addEventListener("click", applyCalibrationThreshold);
  $("openMeRefsBtn").addEventListener("click", async () => {
    try {
      await api("/api/open-folder", {
        method: "POST",
        body: JSON.stringify({ path: "data/me_refs" }),
      });
    } catch (err) {
      showToast(err.message);
    }
  });

  // Organize / Export modal & top-bar quick Undo
  $("openExportBtn").addEventListener("click", openExportModal);
  $("topUndoBtn").addEventListener("click", undoLastExport);
  $("modeInPlaceBtn").addEventListener("click", () => setOrganizeMode(true));
  $("modeSeparateBtn").addEventListener("click", () => setOrganizeMode(false));
  $("browseExportBtn").addEventListener("click", async () => {
    try {
      const picked = await selectFolderNative("Select Export Destination Folder");
      if (picked) $("exportDestInput").value = picked;
    } catch (err) {
      showToast(err.message);
    }
  });
  $("openExportFolderBtn").addEventListener("click", async () => {
    try {
      const dest = $("exportDestInput").value.trim() || "sorted";
      await api("/api/open-folder", {
        method: "POST",
        body: JSON.stringify({ path: dest }),
      });
    } catch (err) {
      showToast(err.message);
    }
  });
  $("previewExportBtn").addEventListener("click", previewExport);
  $("runExportBtn").addEventListener("click", runExport);
  $("undoExportBtn").addEventListener("click", undoLastExport);

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const inp = $("exportTemplateInput");
      const sep = inp.value && !inp.value.endsWith("/") ? "/" : "";
      inp.value = `${inp.value}${sep}${btn.dataset.tpl}`;
    });
  });

  // Modal close handlers
  document.querySelectorAll("[data-close]").forEach((el) => {
    el.addEventListener("click", () => $(el.dataset.close).classList.add("hidden"));
  });

  // Review Queue keyboard shortcuts (1-9, 0, Left/Right, Esc)
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      $("lightboxModal").classList.add("hidden");
      $("exportModal").classList.add("hidden");
      return;
    }
    const tag = (e.target && e.target.tagName) || "";
    if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
    if (state.tab !== "review" || !state.reviewItems.length) return;

    if (e.key === "ArrowRight") {
      state.reviewIndex = (state.reviewIndex + 1) % state.reviewItems.length;
      renderReviewCurrent();
      return;
    }
    if (e.key === "ArrowLeft") {
      state.reviewIndex = (state.reviewIndex - 1 + state.reviewItems.length) % state.reviewItems.length;
      renderReviewCurrent();
      return;
    }
    const cats = (state.filtersMeta && state.filtersMeta.categories) || [];
    const pressed = e.key.toLowerCase();
    const matched = cats.find((c) => c.hotkey && c.hotkey.toLowerCase() === pressed);
    if (matched) {
      e.preventDefault();
      assignReviewLabel(matched.key);
    }
  });
}

function switchTab(tabName) {
  state.tab = tabName;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  $("viewGallery").classList.toggle("hidden", tabName !== "gallery");
  $("viewReview").classList.toggle("hidden", tabName !== "review");
  $("viewCalibration").classList.toggle("hidden", tabName !== "calibration");
  $("sidebar").classList.toggle("hidden", tabName !== "gallery");

  if (tabName === "gallery") loadGallery(true);
  if (tabName === "review") loadReviewQueue();
  if (tabName === "calibration") loadCalibration();
}

/* === Filters Sidebar === */

async function refreshFilters() {
  const data = await api("/api/filters");
  state.filtersMeta = data;
  $("reviewCountBadge").textContent = data.review_count;
  $("blurryCount").textContent = data.blurry_count;
  $("burstCount").textContent = data.burst_count;
  $("dupCount").textContent = data.duplicate_count;

  if ($("statTotal")) $("statTotal").textContent = data.total_images;
  if ($("statReview")) $("statReview").textContent = data.review_count;
  if ($("statEvents")) $("statEvents").textContent = data.events.length;
  if ($("statQuality")) $("statQuality").textContent = `${data.burst_count} / ${data.blurry_count}`;

  const list = $("categoryList");
  const allBtn = `
    <button class="cat-item ${state.filters.category === "" ? "active" : ""}" data-cat="">
      <span class="cat-left"><span class="cat-dot" style="background:linear-gradient(135deg,#60a5fa,#2dd4bf)"></span>All Photos</span>
      <span class="count">${data.total_images}</span>
    </button>`;
  const catBtns = data.categories
    .map(
      (c) => `
      <button class="cat-item ${state.filters.category === c.key ? "active" : ""}" data-cat="${escapeHtml(c.key)}">
        <span class="cat-left"><span class="cat-dot" style="background:${categoryColor(c.key)}"></span>${escapeHtml(c.display_name)}</span>
        <span class="count">${c.count}</span>
      </button>`
    )
    .join("");
  list.innerHTML = allBtn + catBtns;

  list.querySelectorAll(".cat-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filters.category = btn.dataset.cat;
      refreshFilters();
      loadGallery(true);
    });
  });

  populateSelect("filterCountry", "All Countries", data.countries, state.filters.country);
  populateSelect("filterCity", "All Cities", data.cities, state.filters.city);
  populateSelect("filterMonth", "All Months", data.year_months, state.filters.year_month);
  populateSelect("filterEvent", "All Trips / Events", data.events, state.filters.event_id);
  populateSelect("filterPerson", "All Named People", data.people, state.filters.person);
  populateSelect("filterScene", "All Scene Tags", data.scene_tags, state.filters.scene_tag);
  populateSelect("filterAnime", "All Anime Series", data.anime_titles || [], state.filters.anime_title);
  populateSelect("filterGame", "All Games", data.game_titles || [], state.filters.game_title);

  const topUndo = $("topUndoBtn");
  if (topUndo) {
    if (data.active_undo_run) {
      topUndo.textContent = `Undo (#${data.active_undo_run.id})`;
      topUndo.classList.remove("hidden");
    } else {
      topUndo.classList.add("hidden");
    }
  }
}

function populateSelect(elId, defaultLabel, pairs, selectedVal) {
  const sel = $(elId);
  const opts = [`<option value="">${defaultLabel}</option>`].concat(
    pairs.map(
      ([val, count]) =>
        `<option value="${escapeHtml(val)}" ${val === selectedVal ? "selected" : ""}>${escapeHtml(val)} (${count})</option>`
    )
  );
  sel.innerHTML = opts.join("");
}

function resetFilters() {
  state.filters = {
    category: "",
    country: "",
    city: "",
    year_month: "",
    event_id: "",
    social_tag: "",
    person: "",
    scene_tag: "",
    anime_title: "",
    game_title: "",
    only_blurry: false,
    only_bursts: false,
    only_duplicates: false,
    q: "",
  };
  $("searchInput").value = "";
  $("toggleBlurry").checked = false;
  $("toggleBursts").checked = false;
  $("toggleDuplicates").checked = false;
  $("filterSocial").value = "";
  refreshFilters();
  loadGallery(true);
}

/* === Gallery === */

async function loadGallery(reset = true) {
  if (reset) {
    state.galleryOffset = 0;
    state.galleryItems = [];
  }
  const params = new URLSearchParams();
  params.set("limit", String(state.galleryLimit));
  params.set("offset", String(state.galleryOffset));
  for (const [k, v] of Object.entries(state.filters)) {
    if (typeof v === "boolean") {
      if (v) params.set(k, "true");
    } else if (v) {
      params.set(k, v);
    }
  }

  const data = await api(`/api/images?${params.toString()}`);
  state.galleryTotal = data.total;
  state.galleryItems = reset ? data.items : state.galleryItems.concat(data.items);
  state.galleryOffset = state.galleryItems.length;

  renderGallery();
}

function renderGallery() {
  $("galleryStats").textContent = `Showing ${state.galleryItems.length} of ${state.galleryTotal} images`;

  const chips = [];
  for (const [k, v] of Object.entries(state.filters)) {
    if (v) chips.push(`<span class="chip">${escapeHtml(k)}: ${escapeHtml(v)}</span>`);
  }
  $("activeFilterChips").innerHTML = chips.join("");

  const grid = $("galleryGrid");
  if (!state.galleryItems.length) {
    grid.innerHTML = "";
    $("galleryEmpty").classList.remove("hidden");
    $("loadMoreBtn").classList.add("hidden");
    return;
  }
  $("galleryEmpty").classList.add("hidden");

  grid.innerHTML = state.galleryItems
    .map((item) => {
      const conf = item.confidence != null ? `${Math.round(item.confidence * 100)}%` : "—";
      const badgeClass = item.manual_label
        ? "pill pill-manual"
        : item.status === "review"
        ? "pill pill-review"
        : "pill";
      const loc = item.location_city !== "Unknown" ? item.location_city : item.year_month || "";
      const flags = [];
      if (item.is_blurry) flags.push('<span class="flag flag-blur">Blurry</span>');
      if (item.burst_group_id) flags.push(`<span class="flag flag-burst">${escapeHtml(item.burst_group_id)}</span>`);
      if (item.is_duplicate) flags.push('<span class="flag flag-dup">Duplicate</span>');
      if (item.social_tag && item.social_tag !== "no_people") {
        flags.push(`<span class="flag">${escapeHtml(item.social_tag)}</span>`);
      }
      if (item.anime_title && item.anime_title !== "Unknown") {
        flags.push(`<span class="flag" style="color:#f9a8d4;background:rgba(244,114,182,0.16);">${escapeHtml(item.anime_title)}</span>`);
      }
      if (item.game_title && item.game_title !== "Unknown") {
        flags.push(`<span class="flag" style="color:#bef264;background:rgba(163,230,53,0.16);">${escapeHtml(item.game_title)}</span>`);
      }
      return `
        <article class="photo-card" data-id="${item.id}">
          <div class="photo-thumb-wrap">
            <img loading="lazy" src="${item.thumb_url}" alt="${escapeHtml(item.file_name)}" />
            <div class="card-badges">
              <span class="${badgeClass}"><span class="cat-dot" style="background:${categoryColor(item.effective_label)}"></span>${escapeHtml(item.effective_label)}</span>
              <span class="pill">${conf}</span>
            </div>
          </div>
          <div class="card-body">
            <div class="card-title" title="${escapeHtml(item.file_name)}">${escapeHtml(item.file_name)}</div>
            <div class="card-meta">
              <span>${escapeHtml(loc)}</span>
              <span>${escapeHtml(item.status)}</span>
            </div>
            <div class="card-flags">${flags.join("")}</div>
          </div>
        </article>`;
    })
    .join("");

  grid.querySelectorAll(".photo-card").forEach((card) => {
    card.addEventListener("click", () => openLightbox(Number(card.dataset.id)));
  });

  $("loadMoreBtn").classList.toggle("hidden", state.galleryItems.length >= state.galleryTotal);
}

/* === Lightbox === */

async function openLightbox(imageId) {
  const item = await api(`/api/images/${imageId}`);
  $("lbTitle").textContent = item.file_name;
  $("lbImage").src = item.file_url;

  const cats = (state.filtersMeta && state.filtersMeta.categories) || [];
  const catOptions = cats
    .map(
      (c) =>
        `<option value="${escapeHtml(c.key)}" ${c.key === item.effective_label ? "selected" : ""}>${escapeHtml(c.display_name)}</option>`
    )
    .join("");

  $("lbMeta").innerHTML = `
    <div class="kv"><span>Effective Category</span><strong>${escapeHtml(item.effective_label)}</strong></div>
    <div class="kv"><span>Predicted / Confidence</span><span>${escapeHtml(item.pred_label || "none")} (${item.confidence != null ? Math.round(item.confidence * 100) + "%" : "—"})</span></div>
    <div class="kv"><span>Status</span><span>${escapeHtml(item.status)}</span></div>
    <div class="kv"><span>Taken At (${escapeHtml(item.timestamp_source || "")})</span><span>${escapeHtml(item.taken_at || "Unknown")}</span></div>
    <div class="kv"><span>Location (${escapeHtml(item.location_source)})</span><span>${escapeHtml(item.location_city)}, ${escapeHtml(item.location_country)}</span></div>
    <div class="kv"><span>Event</span><span>${escapeHtml(item.event_id || "—")}</span></div>
    <div class="kv"><span>Faces / Social</span><span>${item.face_count ?? "—"} · ${escapeHtml(item.social_tag || "—")} ${item.me_similarity != null ? `(me=${item.me_similarity})` : ""}</span></div>
    <div class="kv"><span>Named People</span><span>${escapeHtml(item.people_tags.join(", ") || "—")}</span></div>
    <div class="kv"><span>Scene Tags</span><span>${escapeHtml(item.scene_tags.join(", ") || "—")}</span></div>
    <div class="kv"><span>Anime Series (${escapeHtml(item.anime_title_source || "none")})</span><strong>${escapeHtml(item.anime_title || "Unknown")}</strong></div>
    <div class="kv"><span>Game Title (${escapeHtml(item.game_title_source || "none")})</span><strong>${escapeHtml(item.game_title || "Unknown")}</strong></div>
    <div class="kv"><span>Blur Score</span><span>${item.blur_score ?? "—"} ${item.is_blurry ? "(Blurry)" : "(Sharp)"}</span></div>
    <div>
      <label class="filter-title">Manual Category Override (always wins)</label>
      <div class="input-row" style="margin-top:6px;">
        <select id="lbManualSelect">${catOptions}</select>
        <button id="lbSaveLabelBtn" class="btn btn-primary" type="button">Save</button>
      </div>
    </div>
    <div>
      <label class="filter-title">Anime Series Title (Exported via {anime_title})</label>
      <div class="input-row" style="margin-top:6px;">
        <input id="lbAnimeInput" type="text" value="${escapeHtml(item.anime_title === "Unknown" ? "" : item.anime_title)}" placeholder="e.g. Wistoria: Wand and Sword" />
        <button id="lbSaveAnimeBtn" class="btn btn-secondary" type="button">Save Anime</button>
      </div>
    </div>
    <div>
      <label class="filter-title">Game Title (Exported via {game_title})</label>
      <div class="input-row" style="margin-top:6px;">
        <input id="lbGameInput" type="text" value="${escapeHtml(item.game_title === "Unknown" ? "" : item.game_title)}" placeholder="e.g. Elden Ring, Ocarina of Time" />
        <button id="lbSaveGameBtn" class="btn btn-secondary" type="button">Save Game</button>
      </div>
    </div>
    <div class="input-row">
      <button id="lbRevealBtn" class="btn btn-secondary" type="button" style="width:100%;">Reveal in File Explorer</button>
    </div>
    ${item.reason ? `<div><div class="filter-title">Reason</div><div class="meta-box">${escapeHtml(item.reason)}</div></div>` : ""}
    ${item.ocr_text ? `<div><div class="filter-title">Extracted OCR Text</div><div class="meta-box">${escapeHtml(item.ocr_text)}</div></div>` : ""}
  `;

  $("lbRevealBtn").addEventListener("click", async () => {
    try {
      await api(`/api/images/${imageId}/reveal`, { method: "POST" });
    } catch (err) {
      showToast(err.message);
    }
  });

  $("lbSaveLabelBtn").addEventListener("click", async () => {
    const label = $("lbManualSelect").value;
    await api(`/api/images/${imageId}/label`, {
      method: "PATCH",
      body: JSON.stringify({ manual_label: label, update_manual_label: true }),
    });
    showToast(`Saved manual label: ${label}`);
    $("lightboxModal").classList.add("hidden");
    await refreshFilters();
    await loadGallery(true);
  });

  $("lbSaveAnimeBtn").addEventListener("click", async () => {
    const title = $("lbAnimeInput").value.trim();
    await api(`/api/images/${imageId}/label`, {
      method: "PATCH",
      body: JSON.stringify({
        anime_title: title || "Unknown",
        update_manual_label: false,
        update_anime_title: true,
      }),
    });
    showToast(`Saved anime series: ${title || "Unknown"}`);
    $("lightboxModal").classList.add("hidden");
    await refreshFilters();
    await loadGallery(true);
  });

  $("lbSaveGameBtn").addEventListener("click", async () => {
    const title = $("lbGameInput").value.trim();
    await api(`/api/images/${imageId}/label`, {
      method: "PATCH",
      body: JSON.stringify({
        game_title: title || "Unknown",
        update_manual_label: false,
        update_game_title: true,
      }),
    });
    showToast(`Saved game title: ${title || "Unknown"}`);
    $("lightboxModal").classList.add("hidden");
    await refreshFilters();
    await loadGallery(true);
  });

  $("lightboxModal").classList.remove("hidden");
}

/* === Review Queue === */

async function loadReviewQueue() {
  const data = await api("/api/images?review_queue=true&limit=250");
  state.reviewItems = data.items;
  state.reviewIndex = 0;
  renderReviewCurrent();
}

function renderReviewCurrent() {
  const stage = $("reviewStage");
  if (!state.reviewItems.length) {
    stage.innerHTML = "";
    $("reviewStats").textContent = "0 items remaining";
    $("reviewEmpty").classList.remove("hidden");
    return;
  }
  $("reviewEmpty").classList.add("hidden");
  if (state.reviewIndex >= state.reviewItems.length) state.reviewIndex = 0;

  const item = state.reviewItems[state.reviewIndex];
  $("reviewStats").textContent = `Item ${state.reviewIndex + 1} of ${state.reviewItems.length} needing review`;

  const cats = (state.filtersMeta && state.filtersMeta.categories) || [];
  const buttonsHtml = cats
    .map(
      (c) => `
      <button class="hotkey-btn" data-label="${escapeHtml(c.key)}" type="button">
        <span class="hotkey-key">${escapeHtml(c.hotkey || "·")}</span>
        <span>${escapeHtml(c.display_name)}</span>
      </button>`
    )
    .join("");

  stage.innerHTML = `
    <div class="review-photo-box">
      <img src="${item.file_url}" alt="${escapeHtml(item.file_name)}" />
    </div>
    <div class="review-panel">
      <div>
        <div style="font-weight:700;font-size:15px;">${escapeHtml(item.file_name)}</div>
        <div class="muted" style="font-size:12px;">
          Predicted: <strong>${escapeHtml(item.pred_label || "none")}</strong> ·
          Confidence: <strong>${item.confidence != null ? Math.round(item.confidence * 100) + "%" : "—"}</strong> ·
          Faces: ${item.face_count ?? "—"}
        </div>
      </div>
      <div class="hotkey-grid">${buttonsHtml}</div>
      ${item.reason ? `<div><div class="filter-title">Model Reason</div><div class="meta-box">${escapeHtml(item.reason)}</div></div>` : ""}
      ${item.ocr_text ? `<div><div class="filter-title">OCR Text</div><div class="meta-box">${escapeHtml(item.ocr_text)}</div></div>` : ""}
      <div class="input-row">
        <button id="revPrevBtn" class="btn btn-secondary" type="button">← Previous</button>
        <button id="revNextBtn" class="btn btn-secondary" type="button">Skip →</button>
      </div>
    </div>`;

  stage.querySelectorAll(".hotkey-btn").forEach((btn) => {
    btn.addEventListener("click", () => assignReviewLabel(btn.dataset.label));
  });
  $("revPrevBtn").addEventListener("click", () => {
    state.reviewIndex = (state.reviewIndex - 1 + state.reviewItems.length) % state.reviewItems.length;
    renderReviewCurrent();
  });
  $("revNextBtn").addEventListener("click", () => {
    state.reviewIndex = (state.reviewIndex + 1) % state.reviewItems.length;
    renderReviewCurrent();
  });
}

async function assignReviewLabel(categoryKey) {
  const item = state.reviewItems[state.reviewIndex];
  if (!item) return;
  await api(`/api/images/${item.id}/label`, {
    method: "PATCH",
    body: JSON.stringify({ manual_label: categoryKey }),
  });
  showToast(`Assigned '${categoryKey}' to ${item.file_name}`);
  state.reviewItems.splice(state.reviewIndex, 1);
  renderReviewCurrent();
  refreshFilters();
}

/* === Face Calibration === */

async function loadCalibration() {
  const data = await api("/api/calibration?limit=200");
  state.calibrationItems = data.items;
  const thresh = data.me_similarity_threshold;
  $("thresholdSlider").value = thresh.toFixed(2);
  $("thresholdVal").textContent = thresh.toFixed(2);
  renderCalibrationGrid(thresh);
}

function renderCalibrationGrid(threshold) {
  const grid = $("calibrationGrid");
  if (!state.calibrationItems.length) {
    grid.innerHTML = "";
    $("calibrationEmpty").classList.remove("hidden");
    $("calPreviewCounts").textContent = "0 scored photos";
    return;
  }
  $("calibrationEmpty").classList.add("hidden");

  let meCnt = 0;
  let otherCnt = 0;
  grid.innerHTML = state.calibrationItems
    .map((item) => {
      const sim = Number(item.me_similarity);
      const isMe = sim >= threshold;
      if (isMe) meCnt++;
      else otherCnt++;
      const pct = Math.max(0, Math.min(100, Math.round(sim * 100)));
      return `
        <div class="cal-card ${isMe ? "is-me" : "is-other"}">
          <div class="photo-thumb-wrap">
            <img loading="lazy" src="${item.thumb_url}" alt="${escapeHtml(item.file_name)}" />
            <div class="card-badges">
              <span class="pill ${isMe ? "pill-manual" : ""}">${isMe ? "ME" : "OTHERS"}</span>
              <span class="pill">${sim.toFixed(3)}</span>
            </div>
          </div>
          <div class="cal-score-bar"><div class="cal-score-fill" style="width:${pct}%"></div></div>
          <div class="card-body">
            <div class="card-title">${escapeHtml(item.file_name)}</div>
            <div class="card-meta"><span>Faces: ${item.face_count ?? 1}</span><span>${escapeHtml(item.effective_label)}</span></div>
          </div>
        </div>`;
    })
    .join("");
  $("calPreviewCounts").textContent = `${meCnt} ME · ${otherCnt} OTHERS`;
}

async function applyCalibrationThreshold() {
  const val = parseFloat($("thresholdSlider").value);
  const res = await api("/api/calibration/threshold", {
    method: "POST",
    body: JSON.stringify({
      me_similarity_threshold: val,
      persist_to_yaml: true,
      reapply_to_db: true,
    }),
  });
  showToast(`Saved threshold ${res.me_similarity_threshold} & updated ${res.updated_rows} photos`);
  await refreshFilters();
  await loadCalibration();
}

/* === Background Scan + Live SSE Progress === */

async function startScan() {
  const folder = $("scanFolderInput").value.trim();
  const passes = Array.from(document.querySelectorAll(".pass-check"))
    .filter((cb) => cb.checked)
    .map((cb) => Number(cb.value));

  try {
    await api("/api/scan/start", {
      method: "POST",
      body: JSON.stringify({
        folders: folder ? [folder] : [],
        passes,
        use_gpu: $("scanGpuCheck").checked,
      }),
    });
    $("scanDrawer").classList.add("hidden");
    subscribeScanProgress();
  } catch (err) {
    showToast(err.message);
  }
}

async function classifyPendingOnly() {
  try {
    await api("/api/scan/start", {
      method: "POST",
      body: JSON.stringify({
        folders: [],
        passes: [2, 3],
        use_gpu: $("scanGpuCheck").checked,
      }),
    });
    $("scanDrawer").classList.add("hidden");
    subscribeScanProgress();
  } catch (err) {
    showToast(err.message);
  }
}

async function checkOngoingScan() {
  const snap = await api("/api/scan/status");
  if (snap.running) subscribeScanProgress();
}

function subscribeScanProgress() {
  $("progressBanner").classList.remove("hidden");
  if (state.scanEventSource) state.scanEventSource.close();

  const es = new EventSource("/api/scan/events");
  state.scanEventSource = es;
  let lastLiveRefresh = 0;

  es.onmessage = async (ev) => {
    const snap = JSON.parse(ev.data);
    const stepStr = snap.total > 0 ? ` (${snap.current}/${snap.total})` : "";
    $("progressStage").textContent = `${snap.stage}${stepStr}`;
    $("progressText").textContent = snap.message;
    $("progressPct").textContent = `${Math.round(snap.percent || 0)}%`;
    $("progressFill").style.width = `${Math.round(snap.percent || 0)}%`;

    const now = Date.now();
    if (snap.running && now - lastLiveRefresh > 4000) {
      lastLiveRefresh = now;
      refreshFilters().catch(() => {});
    }

    if (!snap.running) {
      es.close();
      state.scanEventSource = null;
      if (snap.stage === "done") {
        const p3 = snap.summary && snap.summary.pass3;
        const errNote = p3 && p3.errors > 0 ? ` (${p3.errors} VLM errors — click Classify Pending to retry)` : "";
        showToast(`Scan & classification complete!${errNote}`);
        await refreshFilters();
        if (state.tab === "gallery") await loadGallery(true);
        if (state.tab === "review") await loadReviewQueue();
        if (state.tab === "calibration") await loadCalibration();
        setTimeout(() => $("progressBanner").classList.add("hidden"), 2500);
      } else if (snap.stage === "error") {
        showToast(`Scan failed: ${snap.error}`);
      }
    }
  };
  es.onerror = () => {
    es.close();
    state.scanEventSource = null;
  };
}

/* === Organize / Export & Undo Modal === */

function setOrganizeMode(inPlace) {
  state.organizeInPlace = inPlace;
  $("modeInPlaceBtn").classList.toggle("active", inPlace);
  $("modeSeparateBtn").classList.toggle("active", !inPlace);

  const sourceRoot = (state.filtersMeta && state.filtersMeta.active_source_root) || "";
  if (inPlace) {
    $("exportDestLabel").textContent = "Target Folder (Same Scanned Folder)";
    $("exportDestInput").value = sourceRoot || "";
    $("exportModeField").classList.add("hidden");
    $("modeHelperText").innerHTML =
      "Moves classified photos into category &amp; sub-category folders right inside your scanned folder on disk. Fully reversible anytime via <strong>Undo</strong>.";
    $("runExportBtn").textContent = "Organize Folder Now";
  } else {
    $("exportDestLabel").textContent = "Destination Folder";
    if (!$("exportDestInput").value || $("exportDestInput").value === sourceRoot) {
      $("exportDestInput").value = "sorted";
    }
    $("exportModeField").classList.remove("hidden");
    $("modeHelperText").innerHTML =
      "Keeps your source folder untouched and writes sorted copies or links into a separate destination folder. Also reversible via <strong>Undo</strong>.";
    $("runExportBtn").textContent = "Execute Export";
  }
}

async function openExportModal() {
  $("exportModal").classList.remove("hidden");
  $("exportStatusMsg").classList.add("hidden");
  setOrganizeMode(state.organizeInPlace);
  await refreshExportRuns();
  await previewExport();
}

function buildExportPayload() {
  const sourceRoot = (state.filtersMeta && state.filtersMeta.active_source_root) || "";
  return {
    dest_root: $("exportDestInput").value.trim() || (state.organizeInPlace ? sourceRoot : "sorted"),
    mode: state.organizeInPlace ? "move" : $("exportModeSelect").value,
    in_place: state.organizeInPlace,
    template_override: $("exportTemplateInput").value.trim() || null,
    include_review: $("exportIncludeReview").checked,
    include_exported: $("exportIncludeExported").checked,
    fallback_to_copy: true,
  };
}

async function previewExport() {
  try {
    const data = await api("/api/export/preview", {
      method: "POST",
      body: JSON.stringify(buildExportPayload()),
    });
    $("previewCountLabel").textContent = `(${data.total} files -> ${data.dest_root})`;
    const list = $("exportPreviewList");
    if (!data.sample.length) {
      list.innerHTML = '<div class="muted">No eligible images to export with current options.</div>';
      return;
    }
    list.innerHTML = data.sample
      .map(
        (it) =>
          `<div class="preview-row">[${escapeHtml(it.primary_label)}] ${escapeHtml(it.source_path)} &rarr; <strong>${escapeHtml(it.dest_path)}</strong></div>`
      )
      .join("");
  } catch (err) {
    showToast(err.message);
  }
}

async function runExport() {
  try {
    const res = await api("/api/export/execute", {
      method: "POST",
      body: JSON.stringify(buildExportPayload()),
    });
    const banner = $("exportStatusMsg");
    banner.textContent = `Export run #${res.run_id ?? "-"} complete (${res.requested_mode}): exported ${res.exported}, fallback copies ${res.fallback_copies}, errors ${res.errors}.`;
    banner.classList.remove("hidden");
    await refreshExportRuns();
    await refreshFilters();
    if (state.tab === "gallery") await loadGallery(true);
  } catch (err) {
    showToast(err.message);
  }
}

async function undoLastExport() {
  try {
    const res = await api("/api/export/undo", {
      method: "POST",
      body: JSON.stringify({}),
    });
    const msg = `Undid run #${res.run_id} (${res.mode}): restored ${res.restored}, removed ${res.removed_links_or_copies}, pruned ${res.pruned_dirs} empty folders.`;
    const banner = $("exportStatusMsg");
    if (banner) {
      banner.textContent = msg;
      banner.classList.remove("hidden");
    }
    showToast(msg);
    await refreshExportRuns();
    await refreshFilters();
    if (state.tab === "gallery") await loadGallery(true);
  } catch (err) {
    showToast(err.message);
  }
}

async function refreshExportRuns() {
  const data = await api("/api/export/runs");
  const list = $("exportRunsList");
  if (!data.runs.length) {
    list.innerHTML = '<div class="muted">No export runs recorded yet.</div>';
    return;
  }
  list.innerHTML = data.runs
    .map(
      (r) => `
      <div class="run-row">
        <span>#${r.id} · ${escapeHtml(r.mode)} · ${r.item_count} files → ${escapeHtml(r.dest_root)}</span>
        <span>${r.undone_at ? "UNDONE" : "ACTIVE"}</span>
      </div>`
    )
    .join("");
}

init();
