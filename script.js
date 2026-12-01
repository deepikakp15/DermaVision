const obs = new IntersectionObserver((entries) => {
  entries.forEach((e) => {
    if (e.isIntersecting) e.target.classList.add("visible");
  });
});
document.querySelectorAll(".reveal").forEach((el) => obs.observe(el));

// ─── ANALYSIS TOOL ───
let currentImageDataUrl = null;
let currentImageObjectUrl = null;
let analysisRunId = 0;
let activeAnalysisRunId = null;
let imageSelectionRunId = 0;
let threeModulesPromise = null;
let acneDetectorAvailable = false;
let acneInferenceRunId = 0;
let featureAttentionRunId = 0;
let acneRecommendedConfidence = 0.15;
let activePhotoSessionId = null;
let photoSessionRequest = null;
let currentAnalysisResult = null;
let analysisSucceeded = false;
let reconstructionSucceeded = false;
let recommendationsAvailable = false;
let recommendationRequestForImage = null;
const savedPhotoObjectUrls = new Set();
const acneOverlayOpacity = 0.35;
const featureAttentionLabels = {
  pigmentation: "Pigmentation",
  redness: "Redness",
  pores: "Pores",
  wrinkles: "Wrinkles",
};
const facePhotos = { front: null, left: null, right: null };
let faceViewer = null;
let immersiveState = null;
let faceReconstructionRunId = 0;
let activeFaceReconstructionRunId = null;
let currentAcneDetection = { status: "not_run", result: null };
let featureOverlayOpacity = 1;
let selectedHeatmapFeature = null;
const recommendationPanelRoot = document.getElementById("recommendation-panel");
const recommendationPanel =
  recommendationPanelRoot && window.DermaVisionRecommendationPanel?.initialize
    ? window.DermaVisionRecommendationPanel.initialize(recommendationPanelRoot)
    : null;
const nutritionInsights =
  recommendationPanelRoot && window.DermaVisionNutritionInsights?.initialize
    ? window.DermaVisionNutritionInsights.initialize(recommendationPanelRoot)
    : null;
const ayurvedicTreatment =
  window.DermaVisionAyurvedicTreatment?.initialize?.() || null;

function initializeDashboardLayout() {
  const main = document.querySelector(".dashboard-main");
  const reconstruct = document.getElementById("reconstruct");
  const analysis = document.getElementById("face-upload-workspace");
  const hero = document.querySelector(".hero.hero-lab");
  const viewer = document.getElementById("face-viewer-wrap");
  const viewerSlot = document.getElementById("dashboard-viewer-slot");
  const viewerCard = document.querySelector(".dashboard-viewer-card");
  const insights = document.querySelector(".dashboard-insights-card");
  const results = document.getElementById("results-section");
  if (
    !main ||
    !reconstruct ||
    !analysis ||
    !hero ||
    !viewer ||
    !viewerSlot ||
    !viewerCard ||
    !insights ||
    !results
  ) {
    throw new Error("The dashboard layout is missing a required content slot.");
  }
  const resultsNavigation = document.createElement("nav");
  resultsNavigation.className = "analysis-results-navigation";
  resultsNavigation.id = "analysis-results-navigation";
  resultsNavigation.setAttribute("aria-label", "Analysis results");
  resultsNavigation.hidden = true;
  resultsNavigation.innerHTML = `
    <button type="button" data-results-view="face-view" aria-pressed="true">Face View</button>
    <button type="button" data-results-view="heatmaps" aria-pressed="false">Heatmaps</button>
    <button type="button" data-results-view="nutrition" aria-pressed="false">Nutrition Insights</button>
    <button type="button" data-results-view="treatment" aria-pressed="false">Treatment Guidance</button>
  `;
  main.prepend(resultsNavigation);
  const pages = Object.fromEntries(
    [
      ["home", "Home"],
      ["face-view", "Face View"],
      ["pore-defender", "Pore Defender"],
      ["skin-simulator", "Skin Simulator"],
      ["heatmaps", "Heatmaps"],
      ["nearby-dermatologists", "Nearby Dermatologists"],
    ].map(([id, title]) => {
      const page = document.createElement("section");
      page.className = "app-page";
      page.id = `page-${id}`;
      page.dataset.page = id;
      page.setAttribute("aria-label", title);
      page.innerHTML = `<header class="app-page-heading"><span>DERMAVISION · SKIN INTELLIGENCE</span><h1>${title}</h1></header><div class="app-page-content"></div>`;
      main.append(page);
      return [id, page];
    }),
  );
  const content = (name) => pages[name].querySelector(".app-page-content");
  if (pages["pore-defender"]) {
    const game = document.createElement("div");
    game.id = "pore-defender-app";
    game.className = "pore-defender-app";
    game.innerHTML = `
      <div class="pore-defender-intro">
        <div>
          <span class="pore-defender-kicker">SKIN SCIENCE MINI-GAME</span>
          <h2>Protect the pore</h2>
          <p>Clear incoming oil and dead skin particles before they reach the pore opening.</p>
        </div>
        <button type="button" class="pore-defender-close-intro">Got it</button>
      </div>
    `;
    content("pore-defender").append(game);
    window.PoreDefender?.mount(game);
  }
  if (pages["skin-simulator"]) {
    const simulator = document.createElement("div");
    simulator.className = "skin-simulator-app";
    content("skin-simulator").append(simulator);
    window.SkinSimulator?.mount(simulator);
  }
  hero.querySelector(".hero-orbit-field")?.remove();
  hero.querySelector(".hero-bg")?.remove();
  hero.querySelector(".hero-grid")?.remove();
  hero.querySelector(".hero-bottom-line")?.remove();
  hero.querySelector(".hero-trust-row")?.remove();
  const homeActions = hero.querySelector(".hero-actions");
  if (homeActions)
    homeActions.querySelectorAll("a").forEach((link, index) => {
      if (index === 0) {
        link.href = "#page-face-view";
        link.dataset.pageLink = "face-view";
      } else link.remove();
    });
  pages.home.querySelector(".app-page-heading").remove();
  content("home").append(hero);
  content("face-view").append(analysis);
  analysis.querySelector(".section-tag")?.remove();
  analysis.querySelector(".section-title")?.remove();
  const faceCaptureTools = document.createElement("div");
  faceCaptureTools.className = "analysis-face-capture-tools";
  [
    "face-visualization-status",
    "face-reconstruction-error",
    "face-reconstruct-btn",
    "face-reconstruction-status",
    "face-reconstruction-progress",
  ].forEach((id) => {
    const element = document.getElementById(id);
    if (element) faceCaptureTools.append(element);
  });
  const faceLayout = document.createElement("div");
  faceLayout.className = "face-page-layout";
  faceLayout.classList.toggle(
    "face-page-layout--with-insights",
    !insights.hidden,
  );
  faceLayout.append(viewerCard, insights);
  viewerSlot.append(viewer);
  content("face-view").append(faceLayout);
  reconstruct.hidden = true;

  document.getElementById("upload-zone")?.setAttribute("hidden", "");
  const fileInput = document.getElementById("file-input");
  if (fileInput) document.body.append(fileInput);
  faceCaptureTools.hidden = true;

  const openPhotoPicker = () => window.openPhotoSourcePicker();
  const viewerEmpty = document.getElementById("dashboard-viewer-empty");
  viewerEmpty?.setAttribute("role", "button");
  viewerEmpty?.setAttribute("tabindex", "0");
  viewerEmpty?.addEventListener("click", openPhotoPicker);
  viewerEmpty?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openPhotoPicker();
    }
  });
  viewerCard.addEventListener("dragover", (event) => {
    event.preventDefault();
    viewerCard.classList.add("face-drop-active");
  });
  viewerCard.addEventListener("dragleave", () => viewerCard.classList.remove("face-drop-active"));
  viewerCard.addEventListener("drop", (event) => {
    event.preventDefault();
    viewerCard.classList.remove("face-drop-active");
    const file = event.dataTransfer?.files?.[0];
    if (file) void handleFile(file);
  });
  document.getElementById("dashboard-viewer-retry")?.addEventListener("click", (event) => {
    event.stopPropagation();
    openPhotoPicker();
  });

  const analysisOverview = document.getElementById("analysis-overview");
  const metrics = document.getElementById("metrics-grid");
  const recommendation = document.getElementById("recommendation-panel");
  const disclaimer = results.querySelector(".results-disclaimer");
  const heatmapPanel = document.querySelector(".dashboard-heatmaps-card");
  const acnePanel = document.querySelector(".dashboard-acne-card");
  const clinicsPanel = document.querySelector(".dashboard-clinics-card");
  const faceSections = document.createElement("div");
  faceSections.className = "face-analysis-sections";
  faceSections.hidden = true;
  faceSections.innerHTML = "";
  const overviewSection = document.createElement("section");
  overviewSection.className = "face-analysis-section";
  overviewSection.id = "face-overview";
  overviewSection.innerHTML = "<h2>Skin Analysis Overview</h2>";
  if (analysisOverview) {
    const empty = document.createElement("p");
    empty.className = "page-empty-state";
    empty.id = "overview-empty";
    empty.textContent =
      "Upload a portrait and run the existing image analysis to see its returned summary.";
    overviewSection.append(empty, analysisOverview);
  }
  const scoresSection = document.createElement("section");
  scoresSection.className = "face-analysis-section";
  scoresSection.id = "face-scores";
  scoresSection.innerHTML = "<h2>Image Category Scores</h2>";
  if (metrics) {
    const empty = document.createElement("p");
    empty.className = "page-empty-state";
    empty.id = "scores-empty";
    empty.textContent =
      "Scores will appear when the analysis returns image-category results.";
    scoresSection.append(empty, metrics);
  }
  if (disclaimer) scoresSection.append(disclaimer);
  if (recommendation) {
    const guidanceSection = document.createElement("section");
    guidanceSection.className = "face-analysis-section";
    guidanceSection.id = "face-guidance";
    guidanceSection.append(recommendation);
    faceSections.append(guidanceSection);
  }
  faceSections.prepend(scoresSection);
  faceSections.prepend(overviewSection);
  const faceSectionNav = faceSections.querySelector(".face-section-nav");
  if (faceSectionNav) faceSections.prepend(faceSectionNav);
  content("face-view").append(faceSections);
  results.querySelector(".results-kicker")?.remove();

  if (heatmapPanel) {
    const preview = document.createElement("div");
    preview.className = "heatmap-source-preview";
    const previewImage = document.getElementById("preview-img");
    const overlays = document.getElementById("feature-2d-overlays");
    const selectionStatus = document.createElement("p");
    selectionStatus.className = "heatmap-selection-status";
    selectionStatus.id = "heatmap-selection-status";
    selectionStatus.setAttribute("role", "status");
    selectionStatus.setAttribute("aria-live", "polite");
    selectionStatus.textContent =
      "Choose an available heatmap to view it over the original photo.";
    const emptyState = document.createElement("p");
    emptyState.className = "heatmap-preview-empty";
    emptyState.textContent =
      "Upload a portrait in Face View to view its source photo and available overlays.";
    if (previewImage) preview.append(previewImage);
    if (overlays) preview.append(overlays);
    preview.append(selectionStatus);
    preview.append(emptyState);
    content("heatmaps").append(preview, heatmapPanel);
  }
  if (acnePanel)
    faceSections.insertBefore(
      acnePanel,
      faceSections.querySelector("#face-guidance"),
    );
  if (clinicsPanel) {
    clinicsPanel.classList.add("clinics-page-card");
    content("nearby-dermatologists").append(clinicsPanel);
  }
  heatmapPanel?.classList.add("dedicated-content-card");
  acnePanel?.classList.add("dedicated-content-card");

  document.querySelectorAll("[data-page-link]").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      navigateDashboardPage(link.dataset.pageLink);
    });
  });
  window.addEventListener("hashchange", () => {
    const requestedPage = window.location.hash.match(/^#page-([a-z-]+)$/)?.[1];
    if (requestedPage && pages[requestedPage]) {
      activateDashboardPage(requestedPage, pages);
    }
  });
  const requestedPage = window.location.hash.match(/^#page-([a-z-]+)$/)?.[1];
  activateDashboardPage(
    pages[requestedPage] && requestedPage !== "heatmaps"
      ? requestedPage
      : "face-view",
    pages,
  );

  document
    .querySelectorAll("[data-open-upload]:not(#dashboard-viewer-retry)")
    .forEach((button) => button.addEventListener("click", openPhotoPicker));
  resultsNavigation.addEventListener("click", (event) => {
    const button = event.target.closest("[data-results-view]");
    if (!button || !analysisSucceeded || !reconstructionSucceeded) return;
    const view = button.dataset.resultsView;
    resultsNavigation.querySelectorAll("[data-results-view]").forEach((tab) => {
      tab.setAttribute("aria-pressed", String(tab === button));
    });
    if (view === "heatmaps") {
      navigateDashboardPage("heatmaps");
      return;
    }
    navigateDashboardPage("face-view");
    requestAnimationFrame(() => {
      const guidanceMode =
        view === "nutrition"
          ? "nutrition"
          : view === "treatment"
            ? "treatment"
            : null;
      if (guidanceMode) {
        document
          .querySelector(`[data-guidance-mode-tab="${guidanceMode}"]`)
          ?.click();
      }
      const target =
        view === "face-view"
          ? document.querySelector(".dashboard-viewer-card")
          : document.getElementById("recommendation-panel");
      target?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
  const clinicTrigger = document.getElementById("clinic-search-open");
  const clinicContent = document.querySelector(
    "#page-nearby-dermatologists .clinics-page-card",
  );
  if (clinicTrigger && clinicContent) {
    const clinicActions = document.createElement("div");
    clinicActions.className = "clinic-page-actions";
    clinicContent.prepend(clinicActions);
    clinicActions.append(clinicTrigger);
  }
  const photoPreview = document.getElementById("preview-img");
  const heatmapSource = document.querySelector(".heatmap-source-preview");
  if (photoPreview && heatmapSource && !photoPreview.src) {
    photoPreview.alt = "Uploaded source photo used for heatmap overlays";
  }
  document
    .getElementById("dashboard-acne-photo")
    ?.addEventListener("load", () =>
      renderDashboardAcneMarkers(currentAcneDetection.result),
    );
  setHeatmapPreviewState(Boolean(currentImageDataUrl));
  updateResultsNavigation();
}

function activateDashboardPage(page, pages) {
  document.body.dataset.page = page;
  Object.entries(pages).forEach(([name, section]) => {
    section.hidden = name !== page;
  });
  document.querySelectorAll("[data-page-link]").forEach((link) => {
    const active = link.dataset.pageLink === page;
    link.classList.toggle("active", active);
    if (link.matches(".sidebar-link"))
      link.setAttribute("aria-current", active ? "page" : "false");
  });
  document
    .getElementById("page-face-view")
    ?.classList.toggle("face-view-active", page === "face-view");
  resizeFaceViewer();
  if (page === "face-view") {
    renderDashboardAcneMarkers(currentAcneDetection.result);
  }
  window.PoreDefender?.setActive(page === "pore-defender");
  window.SkinSimulator?.setActive(page === "skin-simulator");
  requestAnimationFrame(resizeFaceViewer);
}

function navigateDashboardPage(page) {
  if (!page) return;
  if (page === "heatmaps" && (!analysisSucceeded || !reconstructionSucceeded))
    return;
  const hash = `#page-${page}`;
  if (window.location.hash === hash) {
    const pages = Object.fromEntries(
      [...document.querySelectorAll(".app-page")].map((section) => [
        section.dataset.page,
        section,
      ]),
    );
    activateDashboardPage(page, pages);
    return;
  }
  window.location.hash = hash;
}

function setHeatmapPreviewState(hasImage) {
  const preview = document.querySelector(".heatmap-source-preview");
  if (!preview) return;
  preview.classList.toggle("has-image", hasImage);
  const selectionStatus = document.getElementById("heatmap-selection-status");
  if (selectionStatus && !hasImage) {
    selectionStatus.textContent =
      "Choose an available heatmap to view it over the original photo.";
  }
}

initializeDashboardLayout();
void refreshRecommendationAvailability();

function updateImmersiveAcneMetrics() {
  const result = currentAcneDetection.result;
  const count = document.getElementById("immersive-acne-count");
  const note = document.getElementById("immersive-acne-note");
  const display = buildAcneAnalysisDisplay(currentAcneDetection.status, result);
  if (count) count.textContent = display.count;
  if (note) note.textContent = display.message;
  const dashboardCount = document.getElementById("dashboard-acne-count");
  const dashboardNote = document.getElementById("dashboard-acne-note");
  if (dashboardCount) dashboardCount.textContent = display.count;
  if (dashboardNote) dashboardNote.textContent = display.message;
  renderDashboardAcneMarkers(result);
  setImmersiveStatus(
    currentAcneDetection.status === "pending"
      ? "Checking acne markers"
      : currentAcneDetection.status === "complete"
        ? "Analysis complete"
        : "Face view ready",
  );
}

function setImmersiveStatus(message) {
  const status = document.getElementById("immersive-status");
  if (status) status.textContent = message;
}

function setImmersiveView(view) {
  const photo = document.getElementById("immersive-photo");
  const viewer = document.getElementById("immersive-viewer");
  if (!photo || !viewer) return;
  const showPhoto = view === "photo";
  photo.hidden = !showPhoto;
  viewer.hidden = showPhoto;
  document.querySelectorAll("[data-immersive-view]").forEach((button) => {
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.immersiveView === view),
    );
  });
  if (!showPhoto) requestAnimationFrame(resizeFaceViewer);
}

function resizeFaceViewer() {
  const canvas = document.getElementById("face-viewer-canvas");
  if (!canvas || !faceViewer?.renderer) return;
  const { width, height } = canvas.getBoundingClientRect();
  if (width <= 0 || height <= 0) return;
  faceViewer.renderer.setSize(width, height, false);
  faceViewer.camera.aspect = width / height;
  faceViewer.camera.updateProjectionMatrix();
  faceViewer.fitCameraToModel?.({ resetView: false });
}

function moveWorkspaceElement(element, destination, movedElements) {
  if (!element || !destination || element.parentElement === destination) return;
  const marker = document.createComment("workspace element position");
  element.parentNode.insertBefore(marker, element);
  destination.append(element);
  movedElements.push({ element, marker });
}

function restoreWorkspaceElements(movedElements) {
  [...movedElements].reverse().forEach(({ element, marker }) => {
    if (marker.parentNode) marker.parentNode.insertBefore(element, marker);
    marker.remove();
  });
}

function setAnalysisWorkspaceStatus(message, state = "idle") {
  const status = document.getElementById("workspace-analysis-status");
  if (!status) return;
  status.textContent = message;
  status.dataset.state = state;
}

function setFaceWorkspaceState(state, message) {
  const panel = document.getElementById("immersive-face-state");
  const title = document.getElementById("immersive-face-state-title");
  const detail = document.getElementById("immersive-face-state-message");
  const retry = document.getElementById("immersive-face-retry");
  const dashboardEmpty = document.getElementById("dashboard-viewer-empty");
  const dashboardTitle = document.getElementById(
    "dashboard-viewer-state-title",
  );
  const dashboardMessage = document.getElementById(
    "dashboard-viewer-state-message",
  );
  const dashboardRetry = document.getElementById("dashboard-viewer-retry");
  if (dashboardEmpty) dashboardEmpty.hidden = state === "ready";
  if (dashboardTitle) {
    dashboardTitle.textContent =
      state === "error"
        ? "Face view unavailable"
        : state === "loading"
          ? "Preparing your face view"
          : "Your face view";
  }
  if (dashboardMessage) dashboardMessage.textContent = message;
  if (dashboardRetry) {
    dashboardRetry.hidden = state !== "error";
    dashboardRetry.textContent =
      state === "error" ? "Retry reconstruction" : "Choose a photo";
  }
  if (!panel || !title || !detail) return;
  panel.hidden = state === "ready";
  panel.dataset.state = state;
  title.textContent =
    state === "error" ? "Face view unavailable" : "Preparing your face view";
  detail.textContent = message;
  if (retry) retry.hidden = state !== "error";
}

function setWorkspaceTab(name) {
  document.querySelectorAll("[data-analysis-tab]").forEach((tab) => {
    const selected = tab.dataset.analysisTab === name;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  });
  document.querySelectorAll("[data-analysis-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.analysisPanel !== name;
  });
}

function enterImmersiveAnalysis({ allowPending = false } = {}) {
  const results = document.getElementById("results-section");
  const viewer = document.getElementById("face-viewer-wrap");
  if (
    (!faceViewer?.model && !allowPending) ||
    immersiveState ||
    !results ||
    results.style.display === "none" ||
    !currentImageDataUrl
  )
    return;
  const workspace = document.createElement("div");
  workspace.className = "immersive-workspace";
  workspace.innerHTML = `
    <header class="immersive-topbar">
      <div class="immersive-brand">
        <span class="immersive-mark" aria-hidden="true">DV</span>
        <div class="immersive-brand-copy">
          <strong>DermaVision</strong>
          <span>SKIN ANALYSIS STUDIO</span>
        </div>
      </div>
      <div class="immersive-actions" aria-label="Analysis workspace controls">
        <div class="immersive-view-switch" role="group" aria-label="Choose analysis view">
          <button type="button" data-immersive-view="photo" aria-pressed="false">SOURCE</button>
          <button type="button" data-immersive-view="surface" aria-pressed="true">FACE VIEW</button>
        </div>
        <button type="button" class="immersive-exit" id="immersive-exit" aria-label="Return to photo upload">
          CHANGE PHOTO
        </button>
      </div>
    </header>
    <div class="immersive-content">
      <main class="immersive-stage" aria-label="Face visualization">
        <div class="immersive-stage-head">
          <div>
            <span class="immersive-live-dot" aria-hidden="true"></span>
            <span id="immersive-status" role="status" aria-live="polite">FACE VIEW</span>
          </div>
          <span class="immersive-stage-meta">INTERACTIVE FACE VIEW</span>
        </div>
        <div class="immersive-viewer" id="immersive-viewer">
          <div id="immersive-face-state" class="immersive-face-state" role="status" aria-live="polite">
            <span class="spinner" aria-hidden="true"></span>
            <strong id="immersive-face-state-title">Preparing your face view</strong>
            <span id="immersive-face-state-message">Reconstruction is running independently from image analysis.</span>
            <button type="button" id="immersive-face-retry" hidden>Retry reconstruction</button>
          </div>
        </div>
        <figure class="immersive-photo" id="immersive-photo" hidden>
          <img alt="Uploaded portrait used for this analysis">
          <figcaption>ORIGINAL CAPTURE</figcaption>
        </figure>
        <div class="immersive-stage-foot">
          <span>DRAG TO ROTATE <i></i> SCROLL TO ZOOM</span>
          <span class="immersive-stage-note">Approximate visual cues</span>
        </div>
      </main>
      <aside class="immersive-metrics" aria-label="Analysis workspace">
        <p id="workspace-analysis-status" class="workspace-analysis-status" role="status" aria-live="polite">Analysis is starting…</p>
        <nav class="analysis-sidebar-tabs" role="tablist" aria-label="Analysis sections">
          <button type="button" role="tab" id="workspace-tab-overview" data-analysis-tab="overview" aria-selected="true">Overview</button>
          <button type="button" role="tab" id="workspace-tab-scores" data-analysis-tab="scores" aria-selected="false">Scores</button>
          <button type="button" role="tab" id="workspace-tab-appearance" data-analysis-tab="appearance" aria-selected="false">Visual maps</button>
          <button type="button" role="tab" id="workspace-tab-acne" data-analysis-tab="acne" aria-selected="false">Acne</button>
          <button type="button" role="tab" id="workspace-tab-guidance" data-analysis-tab="guidance" aria-selected="false">Guidance</button>
          <button type="button" role="tab" id="workspace-tab-clinics" data-analysis-tab="clinics" aria-selected="false">Clinics</button>
        </nav>
        <div class="analysis-sidebar-content">
          <section class="analysis-sidebar-panel" data-analysis-panel="overview" role="tabpanel" aria-labelledby="workspace-tab-overview">
            <div id="workspace-overview-content"></div>
            <p class="workspace-panel-note">Image-category scores are not diagnoses, severity measurements, or probabilities of having a condition.</p>
          </section>
          <section class="analysis-sidebar-panel" data-analysis-panel="scores" role="tabpanel" aria-labelledby="workspace-tab-scores" hidden>
            <div class="immersive-results-heading"><span>IMAGE CATEGORY SCORES</span></div>
            <div class="immersive-results-detail" id="immersive-results-detail"></div>
          </section>
          <section class="analysis-sidebar-panel" data-analysis-panel="appearance" role="tabpanel" aria-labelledby="workspace-tab-appearance" hidden>
            <h2>Visual maps</h2>
            <p class="workspace-panel-note">Only available model-produced overlays are shown. Unavailable maps are not inferred or substituted.</p>
            <div id="workspace-appearance-controls" class="workspace-control-list"></div>
            <p id="workspace-appearance-status" class="workspace-panel-note" role="status" aria-live="polite">Checking overlay availability…</p>
          </section>
          <section class="analysis-sidebar-panel" data-analysis-panel="acne" role="tabpanel" aria-labelledby="workspace-tab-acne" hidden>
            <section class="immersive-acne-card" aria-labelledby="immersive-acne-title">
              <h2 id="immersive-acne-title">Acne analysis</h2>
              <p class="immersive-acne-count" id="immersive-acne-count">—</p>
              <p class="immersive-acne-note" id="immersive-acne-note" role="status" aria-live="polite">Acne markers are unavailable for this image.</p>
            </section>
            <div id="workspace-acne-controls" class="workspace-control-list"></div>
            <p id="workspace-acne-status" class="workspace-panel-note" role="status" aria-live="polite">Acne detection is pending.</p>
          </section>
          <section class="analysis-sidebar-panel" data-analysis-panel="guidance" role="tabpanel" aria-labelledby="workspace-tab-guidance" hidden>
            <div id="workspace-guidance-content"></div>
          </section>
          <section class="analysis-sidebar-panel" data-analysis-panel="clinics" role="tabpanel" aria-labelledby="workspace-tab-clinics" hidden>
            <h2>Nearby dermatologists</h2>
            <p class="workspace-panel-note">Location is requested only when you start a search. Coordinates are used only for that request and are not saved by DermaVision. Google Maps is an external service.</p>
            <div id="workspace-clinic-content"></div>
          </section>
        </div>
      </aside>
    </div>
  `;
  const marker = document.createComment("immersive workspace position");
  results.append(marker, workspace);
  const content = workspace.querySelector("#immersive-results-detail");
  const viewerSlot = workspace.querySelector("#immersive-viewer");
  const movedElements = [];
  const children = [...results.children].filter(
    (child) =>
      child !== workspace &&
      child !== marker &&
      child.id !== "immersive-analysis-btn",
  );
  children.forEach((child) => {
    const destination =
      child.id === "metrics-grid"
        ? content
        : child.id === "recommendation-panel"
          ? workspace.querySelector("#workspace-guidance-content")
          : workspace.querySelector("#workspace-overview-content");
    destination.append(child);
  });
  workspace.querySelector(".immersive-metrics").scrollTop = 0;
  moveWorkspaceElement(
    document.querySelector("[data-face-layer='texture']"),
    viewer.querySelector(".face-view-controls"),
    movedElements,
  );
  const appearanceControls = workspace.querySelector(
    "#workspace-appearance-controls",
  );
  document
    .querySelectorAll(
      "[data-feature-attention], #feature-attention-status, #feature-attention-opacity-control",
    )
    .forEach((element) =>
      moveWorkspaceElement(element, appearanceControls, movedElements),
    );
  const acneControls = workspace.querySelector("#workspace-acne-controls");
  [
    document.getElementById("acne-detection-toggle"),
    document.getElementById("acne-detection-status"),
  ].forEach((element) =>
    moveWorkspaceElement(element, acneControls, movedElements),
  );
  const viewerMarker = document.createComment("face viewer position");
  viewer.parentNode.insertBefore(viewerMarker, viewer);
  viewerSlot.append(viewer);
  const photo = workspace.querySelector(".immersive-photo img");
  photo.src = currentImageDataUrl;
  immersiveState = {
    results,
    workspace,
    marker,
    children,
    movedElements,
    viewer,
    viewerMarker,
    focusReturn: document.activeElement,
    previousSceneBackground: faceViewer?.scene?.background?.clone?.() || null,
  };
  if (faceViewer?.scene) {
    faceViewer.scene.background = new faceViewer.THREE.Color("#173a57");
  }
  results.classList.add("immersive-active");
  document.body.classList.add("immersive-open");
  document.documentElement.classList.add("immersive-open");
  workspace.querySelector("#immersive-exit").addEventListener("click", () => {
    removeImage();
  });
  workspace
    .querySelector("#immersive-face-retry")
    .addEventListener("click", () => void createFaceView());
  workspace
    .querySelectorAll("[data-immersive-view]")
    .forEach((button) =>
      button.addEventListener("click", () =>
        setImmersiveView(button.dataset.immersiveView),
      ),
    );
  workspace.querySelectorAll("[data-analysis-tab]").forEach((tab) => {
    tab.addEventListener("click", () =>
      setWorkspaceTab(tab.dataset.analysisTab),
    );
    tab.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key))
        return;
      event.preventDefault();
      const tabs = [...workspace.querySelectorAll("[data-analysis-tab]")];
      const currentIndex = tabs.indexOf(tab);
      const nextIndex =
        event.key === "Home"
          ? 0
          : event.key === "End"
            ? tabs.length - 1
            : (currentIndex +
                (event.key === "ArrowRight" ? 1 : tabs.length - 1)) %
              tabs.length;
      tabs[nextIndex].focus();
      setWorkspaceTab(tabs[nextIndex].dataset.analysisTab);
    });
  });
  setWorkspaceTab("overview");
  if (faceViewer?.model) {
    setFaceWorkspaceState(
      "ready",
      "Your reconstructed face is ready. Drag to rotate and scroll to zoom.",
    );
  } else {
    setFaceWorkspaceState(
      "loading",
      "Face reconstruction is running alongside image analysis.",
    );
  }
  updateImmersiveAcneMetrics();
  setImmersiveStatus(
    currentAcneDetection.result
      ? "Analysis complete"
      : "Face view ready · checking acne markers",
  );
  setImmersiveView("surface");
  workspace.querySelector("#immersive-exit").focus();
  requestAnimationFrame(() => {
    workspace.querySelector(".immersive-metrics").scrollTop = 0;
    resizeFaceViewer();
  });
}

function exitImmersiveAnalysis() {
  if (!immersiveState) return;
  const {
    results,
    workspace,
    marker,
    children,
    movedElements,
    viewer,
    viewerMarker,
    focusReturn,
    previousSceneBackground,
  } = immersiveState;
  results.classList.remove("immersive-active");
  children.forEach((child) => results.insertBefore(child, marker));
  marker.remove();
  restoreWorkspaceElements(movedElements);
  workspace.remove();
  viewerMarker.parentNode.insertBefore(viewer, viewerMarker);
  viewerMarker.remove();
  document.body.classList.remove("immersive-open");
  document.documentElement.classList.remove("immersive-open");
  immersiveState = null;
  if (previousSceneBackground && faceViewer?.scene) {
    faceViewer.scene.background = previousSceneBackground;
  }
  const frame = viewer.querySelector(".face-viewer-frame");
  faceViewer?.resizeObserver?.disconnect();
  if (frame) faceViewer?.resizeObserver?.observe(frame);
  requestAnimationFrame(resizeFaceViewer);
  if (focusReturn instanceof HTMLElement && focusReturn.isConnected) {
    focusReturn.focus();
  }
}

function showReconstructionState() {
  if (window.location.hash !== "#reconstruct") return;
  document
    .getElementById("reconstruct")
    ?.scrollIntoView({ behavior: "smooth", block: "start" });
}

const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_FILE_BYTES = 15 * 1024 * 1024;

let cameraStream = null;
let cameraRequestId = 0;
let capturedPhotoUrl = null;

function stopPhotoCamera() {
  cameraRequestId += 1;
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }
  const video = document.getElementById("photo-camera-video");
  if (video) video.srcObject = null;
}

function resetPhotoCameraView() {
  stopPhotoCamera();
  if (capturedPhotoUrl) {
    URL.revokeObjectURL(capturedPhotoUrl);
    capturedPhotoUrl = null;
  }
  const captured = document.getElementById("photo-camera-captured");
  const video = document.getElementById("photo-camera-video");
  if (captured) captured.hidden = true;
  if (video) video.hidden = false;
  document.getElementById("photo-camera-loading")?.setAttribute("hidden", "");
  document.getElementById("photo-camera-capture")?.removeAttribute("disabled");
  document.getElementById("photo-camera-retake")?.setAttribute("hidden", "");
  document.getElementById("photo-camera-gallery-fallback")?.setAttribute("hidden", "");
}

function openGalleryPicker() {
  const dialog = document.getElementById("photo-source-dialog");
  if (dialog?.open) dialog.close();
  stopPhotoCamera();
  const input = document.getElementById("file-input");
  if (!input) return;
  input.value = "";
  input.click();
}

function showPhotoPicker() {
  const dialog = document.getElementById("photo-source-dialog");
  if (!dialog) return;
  document.getElementById("photo-source-choice").hidden = false;
  document.getElementById("photo-camera-view").hidden = true;
  resetPhotoCameraView();
  if (typeof dialog.showModal === "function") {
    if (!dialog.open) dialog.showModal();
  }
}

window.openPhotoSourcePicker = showPhotoPicker;

function cameraErrorMessage(error) {
  if (error?.name === "NotAllowedError" || error?.name === "PermissionDeniedError") {
    return "Camera permission was denied. Allow camera access in your browser settings, or use gallery instead.";
  }
  if (error?.name === "NotFoundError" || error?.name === "DevicesNotFoundError") {
    return "No camera was found on this device. You can use gallery instead.";
  }
  if (error?.name === "NotReadableError" || error?.name === "TrackStartError") {
    return "The camera is unavailable or in use by another app. Close other camera apps or use gallery.";
  }
  return "The camera could not be started. Please check browser permissions and camera access, or use gallery instead.";
}

async function requestPhotoCamera(constraints) {
  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  const requestId = cameraRequestId;
  if (requestId !== cameraRequestId) {
    stream.getTracks().forEach((track) => track.stop());
    return null;
  }
  return stream;
}

async function startPhotoCamera() {
  const video = document.getElementById("photo-camera-video");
  const loading = document.getElementById("photo-camera-loading");
  const message = document.getElementById("photo-camera-message");
  const fallback = document.getElementById("photo-camera-gallery-fallback");
  const capture = document.getElementById("photo-camera-capture");
  const requestId = ++cameraRequestId;

  stopPhotoCamera();
  cameraRequestId = requestId;
  loading?.removeAttribute("hidden");
  message.classList.remove("is-error");
  message.textContent = "";
  fallback?.setAttribute("hidden", "");
  capture.disabled = true;

  if (!window.isSecureContext) {
    message.textContent = "Camera access requires HTTPS or localhost. Use gallery instead, or open DermaVision from a secure origin.";
    message.classList.add("is-error");
    fallback?.removeAttribute("hidden");
    loading?.setAttribute("hidden", "");
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    message.textContent = "This browser does not support camera capture. Please use gallery instead.";
    message.classList.add("is-error");
    fallback?.removeAttribute("hidden");
    loading?.setAttribute("hidden", "");
    return;
  }

  try {
    let stream;
    try {
      stream = await requestPhotoCamera({
        audio: false,
        video: {
          facingMode: { ideal: "user" },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
      });
    } catch (error) {
      stream = await requestPhotoCamera({ audio: false, video: true });
    }
    if (requestId !== cameraRequestId || !stream) return;
    cameraStream = stream;
    video.srcObject = stream;
    await video.play();
    loading?.setAttribute("hidden", "");
    capture.disabled = false;
  } catch (error) {
    if (requestId !== cameraRequestId) return;
    stopPhotoCamera();
    message.textContent = cameraErrorMessage(error);
    message.classList.add("is-error");
    fallback?.removeAttribute("hidden");
    loading?.setAttribute("hidden", "");
  }
}

function openPhotoCamera() {
  document.getElementById("photo-source-choice").hidden = true;
  document.getElementById("photo-camera-view").hidden = false;
  resetPhotoCameraView();
  void startPhotoCamera();
}

async function capturePhoto() {
  const video = document.getElementById("photo-camera-video");
  const canvas = document.getElementById("photo-camera-canvas");
  const capture = document.getElementById("photo-camera-capture");
  const message = document.getElementById("photo-camera-message");
  if (!video?.videoWidth || !video?.videoHeight || !canvas) {
    message.textContent = "The live preview is not ready yet. Please wait a moment.";
    message.classList.add("is-error");
    return;
  }
  capture.disabled = true;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext("2d");
  context.save();
  context.translate(canvas.width, 0);
  context.scale(-1, 1);
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  context.restore();
  stopPhotoCamera();
  video.hidden = true;

  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
  if (!blob) {
    message.textContent = "A photo could not be captured. Please try again.";
    message.classList.add("is-error");
    capture.disabled = false;
    return;
  }
  const file = new File([blob], `dermavision-photo-${Date.now()}.jpg`, { type: "image/jpeg" });
  const preview = document.getElementById("photo-camera-captured");
  capturedPhotoUrl = URL.createObjectURL(blob);
  preview.src = capturedPhotoUrl;
  preview.hidden = false;
  document.getElementById("photo-camera-retake").hidden = false;
  document.getElementById("photo-source-dialog")?.close();
  stopPhotoCamera();
  void handleFile(file);
}

const photoSourceDialog = document.getElementById("photo-source-dialog");
photoSourceDialog?.addEventListener("close", resetPhotoCameraView);
photoSourceDialog?.addEventListener("cancel", (event) => {
  event.preventDefault();
  stopPhotoCamera();
  photoSourceDialog.close();
});
photoSourceDialog?.addEventListener("click", (event) => {
  if (event.target === photoSourceDialog) {
    stopPhotoCamera();
    photoSourceDialog.close();
  }
});
document.getElementById("photo-source-close")?.addEventListener("click", () => photoSourceDialog?.close());
document.getElementById("photo-source-camera")?.addEventListener("click", openPhotoCamera);
document.getElementById("photo-source-gallery")?.addEventListener("click", openGalleryPicker);
document.getElementById("photo-camera-gallery-fallback")?.addEventListener("click", openGalleryPicker);
document.getElementById("photo-camera-cancel")?.addEventListener("click", () => photoSourceDialog?.close());
document.getElementById("photo-camera-capture")?.addEventListener("click", capturePhoto);
document.getElementById("photo-camera-retake")?.addEventListener("click", () => {
  document.getElementById("photo-camera-retake").hidden = true;
  document.getElementById("photo-camera-captured").hidden = true;
  if (capturedPhotoUrl) {
    URL.revokeObjectURL(capturedPhotoUrl);
    capturedPhotoUrl = null;
  }
  document.getElementById("photo-camera-video").hidden = false;
  void startPhotoCamera();
});
window.addEventListener("pagehide", stopPhotoCamera);

function showUploadError(message) {
  const el = document.getElementById("upload-error");
  if (el) {
    el.textContent = message;
    el.style.display = "block";
  }
  const dashboardEmpty = document.getElementById("dashboard-viewer-empty");
  const dashboardTitle = document.getElementById("dashboard-viewer-state-title");
  const dashboardMessage = document.getElementById("dashboard-viewer-state-message");
  if (dashboardEmpty) dashboardEmpty.hidden = false;
  if (dashboardTitle) dashboardTitle.textContent = "Upload could not start";
  if (dashboardMessage) dashboardMessage.textContent = message;
}

function clearUploadError() {
  const el = document.getElementById("upload-error");
  if (el) {
    el.style.display = "none";
    el.textContent = "";
  }
}

function storedPhotoSessionId() {
  if (activePhotoSessionId) return activePhotoSessionId;
  try {
    activePhotoSessionId = sessionStorage.getItem("dermavision-photo-session");
  } catch {
    activePhotoSessionId = null;
  }
  return activePhotoSessionId;
}

async function ensurePhotoSession() {
  const existingSession = storedPhotoSessionId();
  if (existingSession) return existingSession;
  if (!photoSessionRequest) {
    photoSessionRequest = (async () => {
      const response = await fetch(`${faceApiBaseUrl()}/api/photos/session`, {
        method: "POST",
        cache: "no-store",
      });
      const result = await readApiResponse(response);
      if (
        typeof result.session_id !== "string" ||
        !/^[A-Za-z0-9_-]{43}$/.test(result.session_id)
      ) {
        throw new Error(
          "The photo storage service returned an invalid session.",
        );
      }
      activePhotoSessionId = result.session_id;
      try {
        sessionStorage.setItem(
          "dermavision-photo-session",
          activePhotoSessionId,
        );
      } catch {
        // Keep the session in memory when browser storage is unavailable.
      }
      return activePhotoSessionId;
    })();
  }
  try {
    return await photoSessionRequest;
  } finally {
    photoSessionRequest = null;
  }
}

async function photoApiRequest(path, options = {}) {
  const sessionId = await ensurePhotoSession();
  const headers = new Headers(options.headers || {});
  headers.set("X-DermaVision-Session", sessionId);
  return fetch(`${faceApiBaseUrl()}${path}`, { ...options, headers });
}

function clearSavedPhotoPreviews() {
  for (const objectUrl of savedPhotoObjectUrls) URL.revokeObjectURL(objectUrl);
  savedPhotoObjectUrls.clear();
}

async function loadSavedPhotos() {
  const list = document.getElementById("saved-photos-list");
  const status = document.getElementById("saved-photos-status");
  if (!list || !status) return;
  if (!storedPhotoSessionId()) {
    list.replaceChildren();
    status.textContent = "";
    return;
  }
  clearSavedPhotoPreviews();
  list.replaceChildren();
  status.textContent = "Loading saved photos…";
  try {
    const response = await photoApiRequest("/api/photos", {
      cache: "no-store",
    });
    const result = await readApiResponse(response);
    const photos = Array.isArray(result.photos) ? result.photos : [];
    if (!photos.length) {
      status.textContent = "";
      return;
    }
    for (const photo of photos) {
      const item = document.createElement("li");
      item.style.cssText =
        "border: 1px solid rgba(26, 23, 20, 0.12); padding: 8px; min-width: 0;";
      const image = document.createElement("img");
      image.alt = "Privately saved portrait";
      image.style.cssText =
        "display: block; width: 100%; aspect-ratio: 1; object-fit: cover; background: var(--cream);";
      const actions = document.createElement("div");
      actions.style.cssText =
        "display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-top: 8px;";
      const created = document.createElement("time");
      const createdDate = new Date(photo.created_at);
      created.textContent = Number.isNaN(createdDate.getTime())
        ? "Saved photo"
        : createdDate.toLocaleDateString();
      created.style.cssText = "font: 10px var(--mono); color: var(--muted);";
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "Delete";
      remove.className = "btn-secondary";
      remove.style.margin = "0";
      remove.setAttribute("aria-label", "Delete saved photo");
      remove.addEventListener("click", () => deleteSavedPhoto(photo.id));
      actions.append(created, remove);
      if (photo.training_consent_at) {
        const withdraw = document.createElement("button");
        withdraw.type = "button";
        withdraw.textContent = "Withdraw training consent";
        withdraw.className = "btn-secondary";
        withdraw.style.margin = "0";
        withdraw.addEventListener("click", () =>
          revokeSavedPhotoTrainingConsent(photo.id),
        );
        actions.append(withdraw);
      }
      item.append(image, actions);
      if (photo.analysis_result && typeof photo.analysis_result === "object") {
        const analysis = photo.analysis_result;
        const savedResult = document.createElement("details");
        savedResult.style.cssText =
          "margin-top: 8px; padding: 8px; background: var(--pale-blue, #eef5f7); border-radius: 8px;";
        const summary = document.createElement("summary");
        summary.textContent = `Saved analysis · ${analysis.predicted_category || "scores available"}`;
        summary.style.cssText = "cursor: pointer; font: 11px var(--mono);";
        const explanation = document.createElement("p");
        explanation.textContent =
          "Uncalibrated image-category scores; not diagnoses or severity estimates.";
        explanation.style.cssText =
          "margin: 8px 0; font: 10px/1.5 var(--mono);";
        savedResult.append(summary, explanation);
        const predictions = Array.isArray(analysis.predictions)
          ? analysis.predictions
          : [];
        if (predictions.length) {
          const scores = document.createElement("ul");
          scores.style.cssText =
            "margin: 0; padding-left: 18px; font: 10px/1.6 var(--mono);";
          predictions.forEach((prediction) => {
            if (
              typeof prediction?.category !== "string" ||
              typeof prediction?.probability !== "number"
            )
              return;
            const score = document.createElement("li");
            score.textContent = `${prediction.category}: ${prediction.probability.toFixed(4)}`;
            scores.append(score);
          });
          savedResult.append(scores);
        }
        if (photo.analysis_model_version) {
          const modelVersion = document.createElement("p");
          modelVersion.textContent = `Model: ${photo.analysis_model_version}`;
          modelVersion.style.cssText =
            "margin: 8px 0 0; font: 9px var(--mono);";
          savedResult.append(modelVersion);
        }
        if (photo.analyzed_at) {
          const analyzedAt = document.createElement("time");
          analyzedAt.dateTime = photo.analyzed_at;
          analyzedAt.textContent = `Analyzed ${new Date(photo.analyzed_at).toLocaleString()}`;
          analyzedAt.style.cssText =
            "display: block; margin-top: 4px; font: 9px var(--mono);";
          savedResult.append(analyzedAt);
        }
        item.append(savedResult);
      }
      list.append(item);
      try {
        const photoResponse = await photoApiRequest(
          `/api/photos/${encodeURIComponent(photo.id)}`,
          { cache: "no-store" },
        );
        if (!photoResponse.ok)
          throw new Error(`Photo retrieval failed (${photoResponse.status}).`);
        const objectUrl = URL.createObjectURL(await photoResponse.blob());
        savedPhotoObjectUrls.add(objectUrl);
        image.src = objectUrl;
      } catch (error) {
        image.alt = "A saved photo could not be displayed.";
        console.error("Could not retrieve saved photo.", error);
      }
    }
    status.textContent = `${photos.length} privately stored photo${photos.length === 1 ? "" : "s"}.`;
  } catch (error) {
    console.warn("Saved photos could not be loaded.", error);
    status.textContent = "Saved photos are temporarily unavailable.";
  }
}

async function deleteSavedPhoto(photoId) {
  const status = document.getElementById("saved-photos-status");
  status.textContent = "Deleting saved photo…";
  try {
    const response = await photoApiRequest(
      `/api/photos/${encodeURIComponent(photoId)}`,
      {
        method: "DELETE",
      },
    );
    const result = await readApiResponse(response);
    if (result.deleted !== true)
      throw new Error("The photo was not confirmed deleted.");
    await loadSavedPhotos();
    if (result.model_rollback_required) {
      status.textContent =
        "Photo, database records, and local opt-in dataset copies were deleted. Restart the backend to load the previous model.";
    }
  } catch (error) {
    console.warn("Could not delete the saved photo.", error);
    status.textContent = "Photo could not be deleted. Please try again.";
  }
}

async function revokeSavedPhotoTrainingConsent(photoId) {
  const status = document.getElementById("saved-photos-status");
  status.textContent = "Withdrawing model-development consent…";
  try {
    const response = await photoApiRequest(
      `/api/photos/${encodeURIComponent(photoId)}/training-consent`,
      { method: "DELETE" },
    );
    const result = await readApiResponse(response);
    if (result.revoked !== true)
      throw new Error("Training consent was not confirmed as withdrawn.");
    await loadSavedPhotos();
    if (result.model_rollback_required) {
      status.textContent =
        "Training consent was withdrawn and dataset copies revoked. Restart the backend to load the previous model.";
    } else {
      status.textContent =
        "Model-development consent withdrawn. The private photo remains available for Face View.";
    }
  } catch (error) {
    console.warn("Could not withdraw photo training consent.", error);
    status.textContent = "Consent could not be withdrawn. Please try again.";
  }
}

function handleDrop(e) {
  e.preventDefault();
  const zone = document.getElementById("upload-zone");
  if (zone) {
    zone.style.borderColor = "rgba(26,23,20,0.18)";
    zone.style.background = "var(--cream)";
  }
  const file = e.dataTransfer?.files?.[0];
  if (file) void handleFile(file);
}

function handleFileFromPicker(input) {
  const file = input.files?.[0];
  input.value = "";
  void handleFile(file);
}

function validateFile(file) {
  if (!file) return "No file was selected.";
  const extensionAllowed = /\.(jpe?g|png|webp)$/i.test(file.name || "");
  if (!ALLOWED_TYPES.includes(file.type) && !(extensionAllowed && !file.type)) {
    return "Please upload a JPG, PNG, or WEBP image.";
  }
  if (file.size > MAX_FILE_BYTES) {
    return "That image is too large. Please use a file under 15MB.";
  }
  return null;
}

let photoSelectionInProgress = false;
async function handleFile(file) {
  if (photoSelectionInProgress) return;
  const validationError = validateFile(file);
  if (validationError) {
    showUploadError(validationError);
    return;
  }

  photoSelectionInProgress = true;
  exitImmersiveAnalysis();
  clearUploadError();
  const selectionId = ++imageSelectionRunId;
  analysisRunId += 1;
  activeAnalysisRunId = null;
  faceReconstructionRunId += 1;
  activeFaceReconstructionRunId = null;

  try {
    recommendationPanel?.clearSelection();
    nutritionInsights?.clearInsight();
    currentAnalysisResult = null;
    analysisSucceeded = false;
    reconstructionSucceeded = false;
    recommendationRequestForImage = null;
    updateResultsNavigation();
    currentImageDataUrl = null;
    if (currentImageObjectUrl) URL.revokeObjectURL(currentImageObjectUrl);
    currentImageObjectUrl = null;
    facePhotos.front = null;
    updateFaceButton();
    resetResults();
    const fullView = document.getElementById("dashboard-full-view");
    if (fullView) fullView.hidden = true;
    const overviewEmpty = document.getElementById("overview-empty");
    if (overviewEmpty) overviewEmpty.hidden = false;
    const scoresEmpty = document.getElementById("scores-empty");
    if (scoresEmpty) scoresEmpty.hidden = false;
    const overallCopy = document.getElementById("dashboard-overall-copy");
    if (overallCopy) overallCopy.textContent =
      "Upload a portrait to see the image-category findings returned for your photo.";
    document.querySelectorAll("[data-insight]").forEach((card) => {
      card.querySelector("b").textContent = "—";
      card.querySelector("small").textContent = "Waiting for analysis";
    });
    const acneCount = document.getElementById("dashboard-acne-count");
    if (acneCount) acneCount.textContent = "—";
    const acneNote = document.getElementById("dashboard-acne-note");
    if (acneNote) acneNote.textContent = "Waiting for analysis";
    const heatmapList = document.getElementById("dashboard-heatmap-list");
    if (heatmapList) heatmapList.innerHTML =
      '<p class="dashboard-card-empty">Visual maps appear only when returned for the uploaded photo.</p>';
    document.getElementById("dashboard-acne-classifications")?.replaceChildren();
    document.getElementById("dashboard-acne-markers")?.replaceChildren();
    const zone = document.getElementById("upload-zone");
    if (zone) {
      zone.style.opacity = "0.6";
      zone.style.pointerEvents = "none";
    }

    const dashboardEmpty = document.getElementById("dashboard-viewer-empty");
    const dashboardTitle = document.getElementById("dashboard-viewer-state-title");
    const dashboardMessage = document.getElementById("dashboard-viewer-state-message");
    if (dashboardEmpty) dashboardEmpty.hidden = false;
    if (dashboardTitle) dashboardTitle.textContent = "Preparing your face view";
    if (dashboardMessage) dashboardMessage.textContent = "Analyzing the portrait and reconstructing the 3D face…";

    currentImageObjectUrl = URL.createObjectURL(file);
    currentImageDataUrl = currentImageObjectUrl;
    const previewImage = document.getElementById("preview-img");
    if (previewImage) previewImage.src = currentImageDataUrl;
    setHeatmapPreviewState(true);
    const acnePhoto = document.getElementById("dashboard-acne-photo");
    if (acnePhoto) {
      acnePhoto.src = currentImageDataUrl;
      acnePhoto.hidden = false;
    }
    const acnePhotoEmpty = document.getElementById("dashboard-acne-photo-empty");
    if (acnePhotoEmpty) acnePhotoEmpty.hidden = true;
    setFacePhoto("front", file);
    setAnalysisWorkspaceStatus(
      "Image analysis and face reconstruction are processing…",
      "loading",
    );
    const resultsSection = document.getElementById("results-section");
    if (resultsSection) resultsSection.style.display = "none";
    void runAnalysis(file, selectionId);
    void createFaceView();
  } catch (err) {
    if (selectionId !== imageSelectionRunId) return;
    console.error(err);
    console.error("Could not start image analysis.", err);
    showUploadError(
      "This portrait could not be processed. Please try another image.",
    );
  } finally {
    photoSelectionInProgress = false;
    const zone = document.getElementById("upload-zone");
    if (zone) {
      zone.style.opacity = "1";
      zone.style.pointerEvents = "auto";
    }
  }
}

function removeImage() {
  exitImmersiveAnalysis();
  imageSelectionRunId += 1;
  analysisRunId += 1;
  activeAnalysisRunId = null;
  currentAnalysisResult = null;
  analysisSucceeded = false;
  reconstructionSucceeded = false;
  updateResultsNavigation();
  recommendationPanel?.clearSelection();
  nutritionInsights?.clearInsight();
  currentImageDataUrl = null;
  if (currentImageObjectUrl) URL.revokeObjectURL(currentImageObjectUrl);
  currentImageObjectUrl = null;
  facePhotos.front = null;
  const fileInput = document.getElementById("file-input");
  if (fileInput) fileInput.value = "";
  const previewImage = document.getElementById("preview-img");
  if (previewImage) previewImage.src = "";
  setHeatmapPreviewState(false);
  document.getElementById("dashboard-acne-photo").removeAttribute("src");
  document.getElementById("dashboard-acne-photo").hidden = true;
  document.getElementById("dashboard-acne-photo-empty").hidden = false;
  if (faceButton) faceButton.textContent = "Create face view";
  if (faceStatus) faceStatus.textContent = "Upload a portrait above to create a face view.";
  if (faceError) faceError.style.display = "none";
  if (faceProgress) faceProgress.style.display = "none";
  updateFaceButton();
  document.getElementById("preview-section").style.display = "none";
  document.getElementById("results-section").style.display = "none";
  clearSurface();
  clearUploadError();
  resetResults();

  const zone = document.getElementById("upload-zone");
  zone.style.display = "block";
  setTimeout(() => {
    zone.scrollIntoView({ behavior: "smooth", block: "center" });
  }, 50);
}

function resetResults() {
  clearSurface();
  resetAnalysisResults();
}

function resetAnalysisResults() {
  const score = document.getElementById("image-category-score");
  if (score) score.textContent = "—";
  const bar = document.getElementById("image-category-bar");
  if (bar) bar.style.width = "0%";
  const grade = document.getElementById("severity-grade");
  if (grade) grade.textContent = "—";
  const summary = document.getElementById("severity-summary");
  if (summary) summary.textContent =
    "Image-category results appear here when analysis is complete.";
  const badge = document.getElementById("severity-badge");
  if (badge) {
    badge.textContent = "Pending";
    badge.style.background = "rgba(26,23,20,0.06)";
    badge.style.color = "var(--muted)";
  }
}

async function readApiResponse(response) {
  const responseText = await response.text();
  let body = null;
  if (responseText) {
    try {
      body = JSON.parse(responseText);
    } catch (error) {
      const responseType = response.headers.get("content-type") || "";
      const isHtml =
        responseType.includes("text/html") ||
        /^\s*<!doctype html|^\s*<html/i.test(responseText);
      if (response.ok) {
        throw new Error(
          `The analysis API returned non-JSON data (${response.status}).`,
        );
      }
      const detail = isHtml
        ? "the frontend server returned an HTML page instead of an API response"
        : responseText.trim().slice(0, 180);
      throw new Error(
        `API request failed (${response.status}): ${detail || response.statusText}`,
      );
    }
  }
  if (!response.ok) {
    const detail = body?.detail || body?.error;
    const message = Array.isArray(detail)
      ? detail
          .map((item) => {
            if (typeof item === "string") return item;
            if (item && typeof item === "object") {
              const location = Array.isArray(item.loc)
                ? `${item.loc.slice(-1)[0]}: `
                : "";
              return `${location}${item.msg || item.message || "Invalid request."}`;
            }
            return String(item);
          })
          .join("; ")
      : typeof detail === "string"
        ? detail
        : detail && typeof detail === "object"
          ? detail.msg || detail.message || "The server rejected the request."
          : `Request failed (${response.status})`;
    throw new Error(message);
  }
  if (!body || typeof body !== "object") {
    throw new Error(
      "The analysis API returned an empty or invalid JSON response.",
    );
  }
  return body;
}

function configuredApiBaseUrl() {
  const requestedBase = new URLSearchParams(window.location.search).get("api");
  if (!requestedBase) return null;
  let parsedBase;
  try {
    parsedBase = new URL(requestedBase);
  } catch (error) {
    throw new Error("The API URL in the ?api= parameter is invalid.");
  }
  if (!["http:", "https:"].includes(parsedBase.protocol)) {
    throw new Error("The API URL must use HTTP or HTTPS.");
  }
  return parsedBase.origin;
}

function defaultApiBaseUrl() {
  const isLocalFrontend =
    window.location.protocol === "file:" ||
    ["localhost", "127.0.0.1", "::1"].includes(window.location.hostname);
  if (isLocalFrontend) return "http://127.0.0.1:8000";
  if (["http:", "https:"].includes(window.location.protocol)) {
    return window.location.origin;
  }
  return "http://127.0.0.1:8000";
}

async function resolveApiBaseUrl() {
  const requestedBase = configuredApiBaseUrl();
  const candidates = requestedBase ? [requestedBase] : [];
  const localApiBaseUrl = "http://127.0.0.1:8000";
  const isLocalFrontend = defaultApiBaseUrl() === localApiBaseUrl;
  if (
    !requestedBase &&
    !isLocalFrontend &&
    ["http:", "https:"].includes(window.location.protocol)
  ) {
    candidates.push(window.location.origin);
  }
  if (
    !requestedBase &&
    isLocalFrontend &&
    !candidates.includes(localApiBaseUrl)
  ) {
    candidates.push(localApiBaseUrl);
  }

  let lastError;
  for (const baseUrl of candidates) {
    try {
      const response = await fetch(`${baseUrl}/health`, {
        cache: "no-store",
      });
      const health = await readApiResponse(response);
      if (health.status === "healthy" && health.model_loaded) {
        return baseUrl;
      }
      lastError = new Error(
        health.model_loaded
          ? "The analysis backend did not report a healthy status."
          : "The analysis backend is running, but its analysis model is not loaded.",
      );
    } catch (error) {
      lastError = error;
    }
  }

  if (requestedBase) {
    throw new Error(
      `Could not connect to the DermaVision API at ${candidates[0]}. ${lastError?.message || "Check the API URL and backend health."}`,
    );
  }
  const localHint = isLocalFrontend
    ? " Start the backend and try ?api=http://127.0.0.1:8000 if it uses a different address."
    : " Configure the API origin with ?api=https://your-api-host.";
  throw new Error(
    `Could not find a healthy DermaVision API.${localHint} ${lastError?.message || ""}`.trim(),
  );
}

function resetFeatureAttentionControls(
  message = "Upload a portrait to check available overlays.",
) {
  selectedHeatmapFeature = null;
  for (const [name, label] of Object.entries(featureAttentionLabels)) {
    const button = document.querySelector(`[data-feature-attention="${name}"]`);
    if (button) {
      button.disabled = true;
      button.setAttribute("aria-disabled", "true");
      button.setAttribute("aria-pressed", "false");
      button.textContent = `${label} · awaiting analysis`;
      button.title = "Available after the image is analyzed.";
    }
    const legend = document.querySelector(`[data-legend-feature="${name}"]`);
    if (legend) legend.hidden = true;
  }
  document.querySelectorAll("[data-heatmap-feature]").forEach((card) => {
    card.classList.remove("is-active");
    card.setAttribute("aria-pressed", "false");
  });
  const selectionStatus = document.getElementById("heatmap-selection-status");
  if (selectionStatus) {
    selectionStatus.textContent =
      "Choose an available heatmap to view it over the original photo.";
  }
  const status = document.getElementById("feature-attention-status");
  if (status) status.textContent = message;
  const workspaceStatus = document.getElementById(
    "workspace-appearance-status",
  );
  if (workspaceStatus) workspaceStatus.textContent = message;
  document.querySelectorAll("[data-feature-2d-overlay]").forEach((overlay) => {
    overlay.hidden = true;
    overlay.removeAttribute("src");
  });
}

function clearSurface() {
  faceReconstructionRunId += 1;
  activeFaceReconstructionRunId = null;
  acneInferenceRunId += 1;
  featureAttentionRunId += 1;
  currentAcneDetection = { status: "not_run", result: null };
  updateImmersiveAcneMetrics();
  const viewerWrap = document.getElementById("face-viewer-wrap");
  if (viewerWrap) viewerWrap.style.display = "none";
  const status = document.getElementById("acne-detection-status");
  if (status)
    status.textContent = "Create a face view to check for acne markers.";
  resetFeatureAttentionControls();
  if (faceViewer?.model) {
    faceViewer.scene.remove(faceViewer.model);
    disposeModel(faceViewer.model);
    faceViewer.model = null;
    faceViewer.renderer.render(faceViewer.scene, faceViewer.camera);
  }
}

function disposeModel(model) {
  const textures = new Set(
    [model.userData?.baseTexture, model.userData?.overlayTexture].filter(
      Boolean,
    ),
  );
  const geometries = new Set();
  const materials = new Set();
  model.traverse((object) => {
    if (object.geometry) geometries.add(object.geometry);
    const ownedMaterials = [
      ...(Array.isArray(object.material) ? object.material : [object.material]),
      ...(object.userData.faceSourceMaterials || []),
      ...(object.userData.faceBaseMaterials || []),
      ...(object.userData.faceSolidMaterials || []),
      ...(object.userData.faceWireframeMaterials || []),
    ];
    ownedMaterials
      .filter(Boolean)
      .forEach((material) => materials.add(material));
  });
  materials.forEach((material) => {
    if (material.map) textures.add(material.map);
    if (material.alphaMap) textures.add(material.alphaMap);
  });
  geometries.forEach((geometry) => geometry.dispose());
  materials.forEach((material) => material.dispose());
  textures.forEach((texture) => texture.dispose());
}

function loadThreeModules() {
  if (!threeModulesPromise) {
    threeModulesPromise = Promise.all([
      import("three"),
      import("three/addons/controls/OrbitControls.js"),
      import("three/addons/loaders/GLTFLoader.js"),
    ]).then(([THREE, controlsModule, loaderModule]) => ({
      THREE,
      OrbitControls: controlsModule.OrbitControls,
      GLTFLoader: loaderModule.GLTFLoader,
    }));
  }
  return threeModulesPromise;
}

function updateResultsNavigation() {
  const ready =
    Boolean(currentImageDataUrl) &&
    analysisSucceeded &&
    reconstructionSucceeded;
  const navigation = document.getElementById("analysis-results-navigation");
  if (navigation) navigation.hidden = !ready;
  document
    .querySelector(".face-analysis-sections")
    ?.toggleAttribute("hidden", !ready);
  const results = document.getElementById("results-section");
  if (results) results.style.display = ready ? "block" : "none";
  const insights = document.querySelector(".dashboard-insights-card");
  if (insights) {
    insights.hidden = !ready;
    document
      .querySelector(".face-page-layout")
      ?.classList.toggle("face-page-layout--with-insights", ready);
  }
  const dashboardDetails = document.querySelector(".dashboard-bottom-grid");
  if (dashboardDetails) dashboardDetails.hidden = !ready;
  const immersiveButton = document.getElementById("immersive-analysis-btn");
  if (immersiveButton) immersiveButton.hidden = !ready;
  const fullViewButton = document.getElementById("dashboard-full-view");
  if (fullViewButton) fullViewButton.hidden = !ready;
  const heatmapsLink = document.querySelector('[data-page-link="heatmaps"]');
  if (heatmapsLink) heatmapsLink.hidden = !ready;
  const recommendationsTab = navigation?.querySelector(
    '[data-results-view="recommendations"]',
  );
  if (recommendationsTab) {
    recommendationsTab.hidden = !ready || !recommendationsAvailable;
  }
}

async function refreshRecommendationAvailability() {
  try {
    const capabilities = await requestFaceApi(
      "/api/treatment-recommendations/capabilities",
    );
    recommendationsAvailable =
      capabilities.available === true &&
      Number(capabilities.indexed_passages) > 0;
  } catch (error) {
    recommendationsAvailable = false;
    console.info("Source-backed recommendations are unavailable.", error);
  }
  updateResultsNavigation();
}

async function loadSupportingRecommendations() {
  if (!recommendationsAvailable || !analysisSucceeded || !currentAnalysisResult)
    return;
  const section = document.getElementById("face-recommendations");
  const status = section?.querySelector(".recommendation-results-status");
  const list = section?.querySelector(".recommendation-results-list");
  if (!section || !status || !list) return;
  const resultSnapshot = currentAnalysisResult;
  const imageSnapshot = currentImageDataUrl;
  const predictions = Array.isArray(resultSnapshot.predictions)
    ? resultSnapshot.predictions
    : [];
  const best = predictions.reduce(
    (current, row) =>
      !current || Number(row?.probability) > Number(current?.probability)
        ? row
        : current,
    null,
  );
  const concernByCategory = {
    acne: "acne",
    "inflammatory acne": "acne",
    "non inflammatory acne black heads": "acne",
    "non inflammatory acne white heads": "acne",
    pigmentation: "pigmentation",
    "dark spots": "pigmentation",
    redness: "redness",
    wrinkles: "wrinkles",
    pores: "pores",
  };
  const concern = concernByCategory[String(best?.category || "").toLowerCase()];
  if (!concern) {
    status.textContent =
      "No matching category was returned for recommendations.";
    return;
  }
  if (recommendationRequestForImage === imageSnapshot) return;
  recommendationRequestForImage = imageSnapshot;
  status.textContent = "Loading source-backed recommendations…";
  list.replaceChildren();
  try {
    const result = await requestFaceApi("/api/treatment-recommendations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ concern }),
    });
    if (
      currentAnalysisResult !== resultSnapshot ||
      currentImageDataUrl !== imageSnapshot
    )
      return;
    const recommendations = Array.isArray(result.recommendations)
      ? result.recommendations
      : [];
    status.textContent =
      result.status === "supported" && recommendations.length
        ? `Source-backed guidance for ${result.concern_label || concern}. This is not a diagnosis.`
        : result.message ||
          "No reviewed recommendations are available for this category.";
    for (const recommendation of recommendations) {
      const article = document.createElement("article");
      const text = document.createElement("p");
      text.textContent = String(recommendation.text || "");
      article.append(text);
      for (const caution of Array.isArray(recommendation.safety_cautions)
        ? recommendation.safety_cautions
        : []) {
        const note = document.createElement("p");
        note.textContent = `Safety: ${String(caution)}`;
        article.append(note);
      }
      list.append(article);
    }
    for (const passage of Array.isArray(result.supporting_passages)
      ? result.supporting_passages
      : []) {
      let source;
      try {
        source = new URL(passage.source_url);
      } catch {
        continue;
      }
      if (source.protocol !== "https:") continue;
      const citation = document.createElement("a");
      citation.textContent = String(
        passage.source_title || passage.reference || "Supporting source",
      );
      citation.href = source.href;
      citation.target = "_blank";
      citation.rel = "noopener noreferrer";
      list.append(citation);
    }
  } catch (error) {
    console.warn("Source-backed recommendations could not be loaded.", error);
    status.textContent =
      "Recommendations could not be loaded. Please try again later.";
  }
}

async function encodeImageFile(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(
      ...bytes.subarray(offset, offset + chunkSize),
    );
  }
  return btoa(binary);
}

async function runAnalysis(file, selectionId) {
  if (!file || activeAnalysisRunId !== null) return;
  const runId = ++analysisRunId;
  activeAnalysisRunId = runId;
  resetAnalysisResults();
  document.getElementById("metrics-grid").replaceChildren();
  setAnalysisWorkspaceStatus("Analyzing image categories…", "loading");
  const waitingState = document.getElementById("waiting-state");
  document.getElementById("img-overlay").style.display = "flex";
  waitingState.style.display = "none";
  try {
    const result = await requestFaceApi("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: await encodeImageFile(file),
        mediaType: file.type,
      }),
    });
    if (runId !== analysisRunId || selectionId !== imageSelectionRunId) return;
    if (!Array.isArray(result.predictions) || result.predictions.length === 0) {
      throw new Error("No image-category predictions were returned.");
    }
    currentAnalysisResult = result;
    renderResults(result);
    analysisSucceeded = true;
    updateResultsNavigation();
    setAnalysisWorkspaceStatus("Image-category analysis is ready.", "success");
  } catch (error) {
    if (runId !== analysisRunId || selectionId !== imageSelectionRunId) return;
    console.error(error);
    const failureReason =
      error instanceof Error && error.message.trim()
        ? error.message.trim()
        : "The backend returned an unknown analysis error.";
    const failureMessage = `Image analysis could not be completed: ${failureReason}`;
    analysisSucceeded = false;
    updateResultsNavigation();
    waitingState.style.display = "flex";
    waitingState.replaceChildren();
    waitingState.textContent = failureMessage;
    document.getElementById("dashboard-overall-copy").textContent =
      failureMessage;
    document.querySelectorAll("[data-insight]").forEach((card) => {
      card.querySelector("b").textContent = "—";
      card.querySelector("small").textContent = "Analysis unavailable";
    });
    showUploadError(failureMessage);
    setAnalysisWorkspaceStatus(failureMessage, "error");
  } finally {
    if (runId === analysisRunId) {
      activeAnalysisRunId = null;
      document.getElementById("img-overlay").style.display = "none";
    }
  }
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => {
    const entities = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };
    return entities[character];
  });
}

function renderResults(result) {
  const immersiveButton = document.getElementById("immersive-analysis-btn");
  if (immersiveButton) immersiveButton.hidden = true;
  const predictions = result.predictions || [];
  renderDashboardInsights(predictions);
  const best = predictions.reduce(
    (current, prediction) =>
      !current || Number(prediction?.probability) > Number(current?.probability)
        ? prediction
        : current,
    null,
  );
  recommendationPanel?.selectFromClassScores(
    result.five_category_classification?.class_scores,
  );
  window.DermaVisionAyurvedicTreatment?.updateScores(
    result.five_category_classification?.class_scores,
  );
  nutritionInsights?.updateFromAnalysis(result);
  updateImmersiveAcneMetrics();
  const topConfidence = modelConfidenceDisplay(best?.probability);
  document.getElementById("image-category-score").textContent =
    topConfidence.label;
  document.getElementById("image-category-bar").style.width =
    topConfidence.percent + "%";
  document.getElementById("severity-grade").textContent = best
    ? formatCategoryName(best.category)
    : "No prediction";
  document.getElementById("severity-summary").textContent = best
    ? "Scores are uncalibrated folder-category outputs, not clinical probabilities, diagnosis, severity, or skin coverage."
    : "No image-category scores are available.";
  const badge = document.getElementById("severity-badge");
  badge.textContent = "Uncalibrated category score";
  badge.style.background = "rgba(26,23,20,0.06)";
  badge.style.color = "var(--muted)";

  const grid = document.getElementById("metrics-grid");
  grid.innerHTML = "";
  predictions.forEach((prediction) => {
    const confidence = modelConfidenceDisplay(prediction.probability);
    grid.innerHTML +=
      '<div class="category-score-card">' +
      '<div class="category-score-name">' +
      escapeHtml(formatCategoryName(prediction.category)) +
      "</div>" +
      '<div class="category-score-value">' +
      confidence.label +
      "</div>" +
      '<div class="category-score-track"><div class="category-score-fill" style="width:' +
      confidence.percent +
      '%;"></div></div></div>';
  });
  document.getElementById("overview-empty").hidden = true;
  document.getElementById("scores-empty").hidden = predictions.length > 0;
  renderDashboardAcneClassifications(predictions);
  document.getElementById("dashboard-acne-photo").src =
    currentImageDataUrl || "";
  document.getElementById("dashboard-acne-photo").hidden = !currentImageDataUrl;
  document.getElementById("dashboard-acne-photo-empty").hidden =
    Boolean(currentImageDataUrl);
}

function renderDashboardAcneClassifications(predictions) {
  const container = document.getElementById("dashboard-acne-classifications");
  if (!container) return;
  container.replaceChildren();
  const acneCategories = predictions.filter((prediction) =>
    String(prediction.category || "")
      .toLowerCase()
      .includes("acne"),
  );
  if (!acneCategories.length) {
    const empty = document.createElement("p");
    empty.className = "dashboard-card-empty";
    empty.textContent = "No acne-specific image-category scores were returned.";
    container.append(empty);
    return;
  }
  acneCategories.forEach((prediction) => {
    const row = document.createElement("div");
    row.className = "acne-classification-row";
    const name = document.createElement("span");
    name.textContent = formatCategoryName(prediction.category);
    const score = document.createElement("strong");
    score.textContent = modelConfidenceDisplay(prediction.probability).label;
    row.append(name, score);
    container.append(row);
  });
}

function renderDashboardAcneMarkers(result) {
  const container = document.getElementById("dashboard-acne-markers");
  if (!container) return;
  container.replaceChildren();
  const image = document.getElementById("dashboard-acne-photo");
  if (
    currentAcneDetection.status !== "complete" ||
    !Array.isArray(result?.detections) ||
    !image?.naturalWidth ||
    !image.naturalHeight
  ) {
    return;
  }
  const frame = container.getBoundingClientRect();
  if (!frame.width || !frame.height) return;
  const scale = Math.min(
    frame.width / image.naturalWidth,
    frame.height / image.naturalHeight,
  );
  const imageWidth = image.naturalWidth * scale;
  const imageHeight = image.naturalHeight * scale;
  const offsetX = (frame.width - imageWidth) / 2;
  const offsetY = (frame.height - imageHeight) / 2;
  result.detections.forEach((detection) => {
    const [x1, y1, x2, y2] = detection.bbox_xyxy_normalized;
    const marker = document.createElement("span");
    marker.className = "dashboard-acne-marker";
    marker.setAttribute("aria-label", "Detected acne lesion");
    marker.style.left = `${((offsetX + x1 * imageWidth) / frame.width) * 100}%`;
    marker.style.top = `${((offsetY + y1 * imageHeight) / frame.height) * 100}%`;
    marker.style.width = `${(((x2 - x1) * imageWidth) / frame.width) * 100}%`;
    marker.style.height = `${(((y2 - y1) * imageHeight) / frame.height) * 100}%`;
    container.append(marker);
  });
}

function renderDashboardInsights(predictions) {
  const categories = predictions.map((prediction) => ({
    name: String(prediction.category || "").toLowerCase(),
    confidence: modelConfidenceDisplay(prediction.probability),
  }));
  const matches = {
    redness: (name) => name.includes("redness"),
    pigmentation: (name) =>
      name.includes("pigmentation") || name.includes("dark spot"),
    pores: (name) => name.includes("pore"),
    acne: (name) => name.includes("acne"),
  };
  document.querySelectorAll("[data-insight]").forEach((card) => {
    const category = categories.find((item) =>
      matches[card.dataset.insight](item.name),
    );
    const value = card.querySelector("b");
    const detail = card.querySelector("small");
    if (!category) {
      value.textContent = "—";
      detail.textContent = "Not returned by this analysis";
      return;
    }
    value.textContent = category.confidence.label;
    detail.textContent = "Image-category score";
  });
  const overall = document.getElementById("dashboard-overall-copy");
  overall.textContent = categories.length
    ? `${categories.length} image-category score${categories.length === 1 ? "" : "s"} returned. Scores are uncalibrated and are not diagnoses or severity measurements.`
    : "No image-category scores were returned for this photo.";
}

function renderDashboardHeatmaps() {
  const list = document.getElementById("dashboard-heatmap-list");
  if (!list) return;
  const overlays = [
    ...document.querySelectorAll("[data-feature-2d-overlay]"),
  ].filter(
    (overlay) =>
      overlay instanceof HTMLImageElement &&
      overlay.getAttribute("src")?.startsWith("data:image/"),
  );
  list.replaceChildren();
  if (!overlays.length) {
    const empty = document.createElement("p");
    empty.className = "dashboard-card-empty";
    empty.textContent = currentImageDataUrl
      ? "No usable visual heatmaps were returned for this photo."
      : "Upload a portrait to view available visual heatmaps.";
    list.append(empty);
    return;
  }
  overlays.forEach((overlay) => {
    const feature = overlay.getAttribute("data-feature-2d-overlay");
    if (!Object.hasOwn(featureAttentionLabels, feature)) return;
    const card = document.createElement("button");
    card.type = "button";
    card.className = "dashboard-heatmap-item";
    card.dataset.heatmapFeature = feature;
    card.setAttribute(
      "aria-pressed",
      String(selectedHeatmapFeature === feature),
    );
    if (selectedHeatmapFeature === feature) card.classList.add("is-active");
    card.setAttribute(
      "aria-label",
      `Show ${overlay.alt.replace(/ visual overlay$/, "")} overlay`,
    );
    const thumbnail = document.createElement("span");
    thumbnail.className = "dashboard-heatmap-thumbnail";
    thumbnail.setAttribute("aria-hidden", "true");
    const photo = document.createElement("img");
    photo.className = "dashboard-heatmap-photo";
    photo.alt = "";
    photo.src = currentImageDataUrl || "";
    const image = document.createElement("img");
    image.className = "dashboard-heatmap-overlay";
    image.src = overlay.getAttribute("src");
    image.alt = "";
    image.addEventListener(
      "error",
      () => {
        image.hidden = true;
        card.disabled = true;
        card.setAttribute(
          "aria-label",
          `${overlay.alt} image could not be loaded`,
        );
      },
      { once: true },
    );
    thumbnail.append(photo, image);
    const label = document.createElement("span");
    label.textContent = overlay.alt.replace(/ visual overlay$/, "");
    card.append(thumbnail, label);
    card.addEventListener("click", () => setSelectedHeatmap(feature));
    list.append(card);
  });
}

function setSelectedHeatmap(name) {
  const sourceOverlay = document.querySelector(
    `[data-feature-2d-overlay="${name}"]`,
  );
  const source = sourceOverlay?.getAttribute("src");
  if (!source?.startsWith("data:image/")) return;

  selectedHeatmapFeature = name;
  for (const [featureName, label] of Object.entries(featureAttentionLabels)) {
    const visible = featureName === name;
    const state = faceViewer?.model?.userData?.featureAttention?.[featureName];
    if (state) state.visible = visible && state.available;
    const button = document.querySelector(
      `[data-feature-attention="${featureName}"]`,
    );
    if (button) {
      button.setAttribute("aria-pressed", String(visible));
      button.textContent = `${label} · overlay${visible ? " · on" : ""}`;
    }
    const imageOverlay = document.querySelector(
      `[data-feature-2d-overlay="${featureName}"]`,
    );
    if (imageOverlay) imageOverlay.hidden = !visible;
  }
  document.querySelectorAll("[data-heatmap-feature]").forEach((card) => {
    const active = card.dataset.heatmapFeature === name;
    card.classList.toggle("is-active", active);
    card.setAttribute("aria-pressed", String(active));
  });
  const selectionStatus = document.getElementById("heatmap-selection-status");
  if (selectionStatus) {
    selectionStatus.textContent = `${featureAttentionLabels[name]} visual candidate map shown over the uploaded photo.`;
  }
  applyFaceDisplayOptions();
}

document
  .getElementById("immersive-analysis-btn")
  ?.addEventListener("click", enterImmersiveAnalysis);
window.addEventListener("hashchange", showReconstructionState);
document.querySelectorAll('a[href="#reconstruct"]').forEach((link) => {
  link.addEventListener("click", () => {
    if (window.location.hash === "#reconstruct") {
      showReconstructionState();
    }
  });
});
if (window.location.hash === "#reconstruct") {
  requestAnimationFrame(showReconstructionState);
}
document.addEventListener("keydown", (event) => {
  if (!immersiveState) return;
  if (event.key === "Escape") {
    exitImmersiveAnalysis();
    return;
  }
  if (event.key !== "Tab") return;
  const focusable = [
    ...immersiveState.workspace.querySelectorAll(
      'button:not([disabled]):not([hidden]), [href], input:not([disabled]), [tabindex]:not([tabindex="-1"])',
    ),
  ].filter((element) => element.getClientRects().length > 0);
  if (!focusable.length) return;
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
});

const faceCapability = document.getElementById("face-visualization-status");
const faceStatus = document.getElementById("face-reconstruction-status");
const faceError = document.getElementById("face-reconstruction-error");
const faceButton = document.getElementById("face-reconstruct-btn");
const faceProgress = document.getElementById("face-reconstruction-progress");

function faceApiBaseUrl() {
  return configuredApiBaseUrl() || defaultApiBaseUrl();
}

async function requestFaceApi(path, options = {}) {
  const baseUrl = faceApiBaseUrl();
  let response;
  try {
    response = await fetch(`${baseUrl}${path}`, options);
  } catch (error) {
    if (error instanceof TypeError) {
      throw new Error(
        `Could not reach the DermaVision API at ${baseUrl}. Start the backend or check its URL, network access, and CORS settings.`,
      );
    }
    throw error;
  }
  return readApiResponse(response).catch((err) => {
    console.error("API request failed:", err);
    throw err;
  });
}

let clinicMapRequestId = 0;

function setClinicSearchStatus(message, state = "idle") {
  const status = document.getElementById("clinic-search-status");
  if (!status) return;
  status.textContent = message;
  status.dataset.state = state;
}

function initializeClinicSearch() {
  const trigger = document.getElementById("clinic-search-open");
  if (!trigger || trigger.dataset.clinicInitialized === "true") return;
  trigger.dataset.clinicInitialized = "true";

  const fallback = document.getElementById("clinic-map-fallback");
  const mapsSearchUrl = (coordinates) => {
    const url = new URL("https://www.google.com/maps/search/");
    url.searchParams.set("api", "1");
    url.searchParams.set(
      "query",
      coordinates
        ? `dermatologists within 5 km of ${coordinates.latitude}, ${coordinates.longitude}`
        : "dermatologists near me",
    );
    if (coordinates) url.searchParams.set("zoom", "13");
    return url.href;
  };

  trigger.addEventListener("click", () => {
    const requestId = ++clinicMapRequestId;
    trigger.disabled = true;
    const fallbackUrl = mapsSearchUrl(null);
    if (fallback) {
      fallback.href = fallbackUrl;
      fallback.hidden = false;
    }

    let mapsWindow = null;
    try {
      mapsWindow = window.open(fallbackUrl, "_blank");
      if (mapsWindow) mapsWindow.opener = null;
    } catch (error) {
      console.warn("Google Maps could not be opened automatically.", error);
    }

    const useFallback = (message) => {
      if (requestId === clinicMapRequestId) {
        setClinicSearchStatus(message, "error");
        trigger.disabled = false;
      }
    };

    if (!window.isSecureContext) {
      useFallback(
        "Current location needs a secure connection. Use the Google Maps link to search manually.",
      );
      return;
    }
    if (!navigator.geolocation) {
      useFallback(
        "This browser does not provide location access. Use the Google Maps link to search manually.",
      );
      return;
    }

    setClinicSearchStatus(
      mapsWindow
        ? "Google Maps is open. Requesting your current location to focus the search."
        : "Allow location access to focus the Google Maps search. If a new tab was blocked, use the link below.",
      "loading",
    );

    try {
      navigator.geolocation.getCurrentPosition(
        (position) => {
          if (requestId !== clinicMapRequestId) return;
          const { latitude, longitude } = position.coords;
          if (
            !Number.isFinite(latitude) ||
            !Number.isFinite(longitude) ||
            latitude < -90 ||
            latitude > 90 ||
            longitude < -180 ||
            longitude > 180
          ) {
            useFallback(
              "Your browser returned an invalid location. Use the Google Maps link to search manually.",
            );
            return;
          }
          const destination = mapsSearchUrl({ latitude, longitude });
          if (mapsWindow && !mapsWindow.closed)
            mapsWindow.location.href = destination;
          if (fallback) fallback.href = destination;
          setClinicSearchStatus(
            mapsWindow && !mapsWindow.closed
              ? "Google Maps is focused on your current location. Search results may extend beyond about 5 km and are not verified by DermaVision."
              : "Your location is ready. Open the Google Maps link below; results may extend beyond about 5 km and are not verified by DermaVision.",
            "success",
          );
          trigger.disabled = false;
        },
        (error) => {
          if (requestId !== clinicMapRequestId) return;
          const denied =
            error.code === 1 || error.code === error.PERMISSION_DENIED;
          const timedOut = error.code === 3 || error.code === error.TIMEOUT;
          useFallback(
            denied
              ? "Location permission was denied. The Google Maps link is available for a manual search."
              : timedOut
                ? "Your location request timed out. Use the Google Maps link to search manually."
                : "Your current location is unavailable. Use the Google Maps link to search manually.",
          );
        },
        { enableHighAccuracy: false, maximumAge: 0, timeout: 12000 },
      );
    } catch (error) {
      console.warn("Could not request browser location.", error);
      useFallback(
        "Location could not be requested. Use the Google Maps link to search manually.",
      );
    }
  });
}

initializeClinicSearch();

function setFaceError(message) {
  if (!faceError) return;
  faceError.textContent = message;
  faceError.style.display = "block";
}

async function updateFaceCapability() {
  try {
    const result = await requestFaceApi("/api/reconstruct-face/capabilities", {
      cache: "no-store",
    });
    const capability = result.face_reconstruction;
    if (faceCapability) faceCapability.textContent = capability?.available
      ? "Face visualization is ready."
      : "Face visualization is unavailable.";
  } catch (error) {
    console.error("Could not check face visualization availability.", error);
    if (faceCapability) faceCapability.textContent =
      "Face visualization availability could not be checked.";
  }
}

void updateFaceCapability();

async function updateAcneDetectorCapability() {
  const status = document.getElementById("acne-detection-status");
  const toggle = document.getElementById("acne-detection-toggle");
  if (!status || !toggle) return;
  try {
    const capability = await requestFaceApi("/api/acne-detector/capabilities", {
      cache: "no-store",
    });
    if (
      Number.isFinite(capability.default_confidence) &&
      capability.default_confidence >= 0 &&
      capability.default_confidence <= 1
    ) {
      acneRecommendedConfidence = capability.default_confidence;
    }
    if (!capability.available) {
      acneDetectorAvailable = false;
      toggle.disabled = true;
      toggle.setAttribute("aria-disabled", "true");
      status.textContent = "Acne markers are unavailable.";
      toggle.title = "Acne markers are unavailable for this image.";
      return;
    }
    acneDetectorAvailable = true;
    status.textContent = "Acne markers are available.";
    toggle.title = "Toggle acne markers.";
  } catch (error) {
    console.error("Could not check acne marker availability.", error);
    acneDetectorAvailable = false;
    toggle.disabled = true;
    toggle.setAttribute("aria-disabled", "true");
    status.textContent = "Acne markers are unavailable.";
    toggle.title = "Acne markers are unavailable for this image.";
  }
}

void updateAcneDetectorCapability();

async function addAcneOverlay(response, expectedModel, runId) {
  if (!response.uv_overlay_png) {
    throw new Error("No marker image was returned.");
  }
  if (!faceViewer || faceViewer.model !== expectedModel) return false;
  const { THREE } = await loadThreeModules();
  const texture = await new THREE.TextureLoader().loadAsync(
    `data:image/png;base64,${response.uv_overlay_png}`,
  );
  if (
    !faceViewer ||
    faceViewer.model !== expectedModel ||
    runId !== acneInferenceRunId
  ) {
    texture.dispose();
    return false;
  }
  texture.flipY = false;
  texture.colorSpace = THREE.NoColorSpace;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;

  clearAcneOverlay(expectedModel);
  const overlayMaterials = [];
  for (const mesh of expectedModel.userData.meshes) {
    const sourceMaterials = Array.isArray(mesh.material)
      ? mesh.material
      : [mesh.material];
    const materials = sourceMaterials.map(
      () =>
        new THREE.MeshBasicMaterial({
          color: 0xff7868,
          alphaMap: texture,
          transparent: true,
          opacity: acneOverlayOpacity,
          depthTest: true,
          depthWrite: false,
          polygonOffset: true,
          polygonOffsetFactor: -1,
          polygonOffsetUnits: -1,
          side: THREE.DoubleSide,
        }),
    );
    const overlayMesh = new THREE.Mesh(
      mesh.geometry,
      materials.length === 1 ? materials[0] : materials,
    );
    overlayMesh.renderOrder = 1;
    overlayMesh.frustumCulled = mesh.frustumCulled;
    overlayMesh.name = "Acne detection UV overlay";
    mesh.add(overlayMesh);
    mesh.userData.acneOverlayMesh = overlayMesh;
    overlayMaterials.push(...materials);
  }
  expectedModel.userData.acneOverlayTexture = texture;
  expectedModel.userData.acneOverlayMaterials = overlayMaterials;
  expectedModel.userData.acneDetections = response.detections;
  expectedModel.userData.display.acneOverlay = true;
  applyFaceDisplayOptions();
  return true;
}

function clearAcneOverlay(model) {
  if (!model) return;
  for (const mesh of model.userData.meshes || []) {
    const overlayMesh = mesh.userData.acneOverlayMesh;
    if (overlayMesh) {
      mesh.remove(overlayMesh);
      const materials = Array.isArray(overlayMesh.material)
        ? overlayMesh.material
        : [overlayMesh.material];
      materials.forEach((material) => material.dispose());
      delete mesh.userData.acneOverlayMesh;
    }
  }
  model.userData.acneOverlayTexture?.dispose();
  delete model.userData.acneOverlayTexture;
  delete model.userData.acneOverlayMaterials;
  model.userData.acneDetections = [];
  if (model.userData.display) model.userData.display.acneOverlay = false;
}

async function attachFeatureAttentionMaps(response, expectedModel, runId) {
  const { THREE } = faceViewer;
  const labels = featureAttentionLabels;
  const expectedClassMapping = {
    pigmentation: "pigmentation",
    redness: "Redness",
    pores: "pores",
    wrinkles: "wrinkles",
  };
  const statusElement = document.getElementById("feature-attention-status");
  if (
    response?.success !== true ||
    response.analysis_type !== "experimental_image_evidence_candidates" ||
    !response.channels ||
    !response.feature_class_mapping ||
    response.source_coordinate_space !==
      "EXIF-oriented uploaded image pixels" ||
    !Number.isInteger(response.uv_size) ||
    Object.entries(expectedClassMapping).some(
      ([channel, className]) =>
        response.feature_class_mapping[channel] !== className,
    ) ||
    !faceViewer ||
    faceViewer.model !== expectedModel ||
    runId !== featureAttentionRunId
  ) {
    throw new Error("The feature-attention response did not match this face.");
  }

  const candidates = Object.keys(labels).filter((name) => {
    const channel = response.channels[name];
    const spatialMap = channel?.spatial_map;
    const method = spatialMap?.method || channel?.localization;
    const projectedMapAvailable =
      channel?.available === true &&
      (!spatialMap || spatialMap.available === true) &&
      typeof channel.source_map_png === "string" &&
      typeof channel.uv_map_png === "string" &&
      channel.uv_size === response.uv_size &&
      response.uv_projection_used === true;
    const experimentalAppearanceCandidate =
      method === "experimental_image_evidence_candidates" &&
      channel?.spatial_map?.available === true &&
      spatialMap?.status === "experimental_candidate_regions";
    return (
      projectedMapAvailable &&
      experimentalAppearanceCandidate &&
      typeof channel.source_overlay_png === "string" &&
      typeof channel.uv_overlay_png === "string"
    );
  });
  const textures = [];
  for (const name of candidates) {
    try {
      const texture = await new THREE.TextureLoader().loadAsync(
        `data:image/png;base64,${response.channels[name].uv_overlay_png}`,
      );
      textures.push([name, texture]);
    } catch (error) {
      console.error(`Could not load the ${name} visual overlay.`, error);
    }
  }
  const available = textures.map(([name]) => name);
  if (
    !faceViewer ||
    faceViewer.model !== expectedModel ||
    runId !== featureAttentionRunId
  ) {
    textures.forEach(([, texture]) => texture.dispose());
    return;
  }

  const states = {};
  for (const name of Object.keys(labels)) {
    const channel = response.channels[name];
    const button = document.querySelector(`[data-feature-attention="${name}"]`);
    const state = {
      available: available.includes(name),
      sourceOverlay: channel?.source_overlay_png || null,
      visible: false,
      meshes: [],
    };
    states[name] = state;
    const overlayContainer = document.getElementById("feature-2d-overlays");
    if (overlayContainer) {
      let sourceOverlay = overlayContainer.querySelector(
        `[data-feature-2d-overlay="${name}"]`,
      );
      if (!sourceOverlay) {
        sourceOverlay = document.createElement("img");
        sourceOverlay.className = "feature-2d-overlay";
        sourceOverlay.setAttribute("data-feature-2d-overlay", name);
        sourceOverlay.alt = `${labels[name]} visual overlay`;
        overlayContainer.appendChild(sourceOverlay);
      }
      sourceOverlay.src = state.sourceOverlay
        ? `data:image/png;base64,${state.sourceOverlay}`
        : "";
      sourceOverlay.hidden = true;
    }
    if (!button) continue;

    button.disabled = !state.available;
    button.setAttribute("aria-disabled", String(!state.available));
    button.setAttribute("aria-pressed", "false");
    if (state.available) {
      button.textContent = `${labels[name]} · overlay`;
      button.title = "Toggle this visual overlay.";
      document.querySelector(`[data-legend-feature="${name}"]`).hidden = false;
    } else {
      button.textContent = `${labels[name]} · unavailable`;
      button.title = "This visual overlay is unavailable for the image.";
      document.querySelector(`[data-legend-feature="${name}"]`).hidden = true;
    }
  }

  for (const [name, texture] of textures) {
    texture.flipY = false;
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.magFilter = THREE.LinearFilter;
    texture.minFilter = THREE.LinearMipmapLinearFilter;
    texture.generateMipmaps = true;
    texture.needsUpdate = true;
    for (const mesh of expectedModel.userData.meshes || []) {
      const materials = [
        new THREE.MeshBasicMaterial({
          map: texture,
          transparent: true,
          opacity: featureOverlayOpacity,
          depthTest: true,
          depthWrite: false,
          polygonOffset: true,
          polygonOffsetFactor: -1,
          polygonOffsetUnits: -1,
          side: THREE.DoubleSide,
        }),
      ];
      const overlay = new THREE.Mesh(mesh.geometry, materials[0]);
      overlay.renderOrder = 2;
      overlay.frustumCulled = mesh.frustumCulled;
      overlay.name = `${labels[name]} visual overlay`;
      overlay.visible = false;
      mesh.add(overlay);
      mesh.userData.featureAttentionOverlays ||= {};
      mesh.userData.featureAttentionOverlays[name] = overlay;
      states[name].meshes.push(overlay);
    }
    states[name].texture = texture;
  }
  expectedModel.userData.featureAttention = states;
  expectedModel.userData.featureAttentionResponse = response;
  applyFaceDisplayOptions();

  const availableLabels = available.map((name) => labels[name]);
  const withheldLabels = Object.keys(labels).filter(
    (name) => !states[name].available,
  );
  const message = availableLabels.length
    ? `Visual overlays available for ${availableLabels.join(", ")}.${withheldLabels.length ? ` Not available for ${withheldLabels.join(", ")}.` : ""}`
    : "Visual overlays are unavailable for this image.";
  statusElement.textContent = message;
  renderDashboardHeatmaps();
  const workspaceStatus = document.getElementById(
    "workspace-appearance-status",
  );
  if (workspaceStatus) workspaceStatus.textContent = message;
  const opacityControl = document.getElementById("feature-attention-opacity");
  if (opacityControl) opacityControl.disabled = available.length === 0;
}

async function detectAndProjectFeatureAttention(photo, reconstruction) {
  const expectedModel = faceViewer?.model;
  const runId = ++featureAttentionRunId;
  const status = document.getElementById("feature-attention-status");
  const workspaceStatus = document.getElementById(
    "workspace-appearance-status",
  );
  status.textContent = "Checking visual overlays…";
  if (workspaceStatus)
    workspaceStatus.textContent = "Checking available visual overlays…";
  if (
    !expectedModel ||
    !photo ||
    typeof reconstruction.projection !== "string"
  ) {
    status.textContent = "Visual overlays are unavailable for this image.";
    if (workspaceStatus) workspaceStatus.textContent = status.textContent;
    return;
  }

  const form = new FormData();
  form.append("image", photo, photo.name);
  form.append("projection", reconstruction.projection);
  try {
    const response = await requestFaceApi("/api/hybrid-skin-maps", {
      method: "POST",
      body: form,
    });
    if (
      runId !== featureAttentionRunId ||
      photo !== facePhotos.front ||
      faceViewer?.model !== expectedModel
    )
      return;
    await attachFeatureAttentionMaps(response, expectedModel, runId);
  } catch (error) {
    if (runId !== featureAttentionRunId || faceViewer?.model !== expectedModel)
      return;
    console.error("Could not load visual overlays.", error);
    status.textContent = "Visual overlays are unavailable for this image.";
    if (workspaceStatus) workspaceStatus.textContent = status.textContent;
    for (const name of Object.keys(featureAttentionLabels)) {
      const button = document.querySelector(
        `[data-feature-attention="${name}"]`,
      );
      if (!button) continue;
      button.disabled = true;
      button.setAttribute("aria-disabled", "true");
      button.textContent = `${featureAttentionLabels[name]} · unavailable`;
      document.querySelector(`[data-legend-feature="${name}"]`).hidden = true;
    }
  }
}

function validateAcneDetections(result, confidence) {
  if (
    result?.class_mapping?.["0"] !== "acne_lesion" ||
    !Number.isFinite(result.confidence_threshold) ||
    Math.abs(result.confidence_threshold - confidence) > 1e-6 ||
    result.coordinate_space !== "EXIF-oriented uploaded image pixels" ||
    !Array.isArray(result.detections) ||
    result.detection_count !== result.detections.length
  ) {
    throw new Error("The acne API returned an invalid detection response.");
  }
  for (const detection of result.detections) {
    const box = detection.bbox_xyxy_normalized;
    if (
      detection.class_id !== 0 ||
      detection.class_name !== "acne_lesion" ||
      !Number.isFinite(detection.confidence) ||
      detection.confidence < confidence ||
      !Array.isArray(box) ||
      box.length !== 4 ||
      box.some(
        (coordinate) =>
          !Number.isFinite(coordinate) || coordinate < 0 || coordinate > 1,
      ) ||
      box[2] <= box[0] ||
      box[3] <= box[1]
    ) {
      throw new Error(
        "The acne API returned malformed or below-threshold detections.",
      );
    }
  }
}

function setAcneDetectionStatus(message) {
  document.getElementById("acne-detection-status").textContent = message;
  const workspaceStatus = document.getElementById("workspace-acne-status");
  if (workspaceStatus) workspaceStatus.textContent = message;
}

async function detectAndProjectAcne(photo, reconstruction, confidence) {
  const toggle = document.getElementById("acne-detection-toggle");
  const expectedModel = faceViewer?.model;
  const runId = ++acneInferenceRunId;
  currentAcneDetection = { status: "pending", result: null };
  updateImmersiveAcneMetrics();
  clearAcneOverlay(expectedModel);
  toggle.disabled = true;
  toggle.setAttribute("aria-disabled", "true");
  toggle.setAttribute("aria-pressed", "false");
  toggle.textContent = "Checking markers…";
  setAcneDetectionStatus("Checking acne markers…");

  if (!acneDetectorAvailable) {
    currentAcneDetection = { status: "unavailable", result: null };
    updateImmersiveAcneMetrics();
    toggle.textContent = "Acne markers unavailable";
    setAcneDetectionStatus("Acne markers are unavailable for this image.");
    return;
  }
  if (
    !expectedModel ||
    !photo ||
    typeof reconstruction.projection !== "string"
  ) {
    currentAcneDetection = { status: "unavailable", result: null };
    updateImmersiveAcneMetrics();
    toggle.textContent = "Acne markers unavailable";
    setAcneDetectionStatus("Acne markers are unavailable for this image.");
    return;
  }
  expectedModel.userData.acnePhoto = photo;
  expectedModel.userData.acneProjection = reconstruction.projection;

  const form = new FormData();
  form.append("image", photo, photo.name);
  form.append("projection", reconstruction.projection);
  form.append("confidence", confidence.toFixed(2));
  try {
    const result = await requestFaceApi("/api/acne-detections", {
      method: "POST",
      body: form,
    });
    if (
      runId !== acneInferenceRunId ||
      photo !== facePhotos.front ||
      faceViewer?.model !== expectedModel
    )
      return;
    validateAcneDetections(result, confidence);
    currentAcneDetection = { status: "complete", result };
    updateImmersiveAcneMetrics();
    if (result.detections.length === 0) {
      toggle.textContent = "No markers available";
      toggle.title = "No acne markers were returned for this image.";
      setAcneDetectionStatus("No acne markers were returned for this image.");
      return;
    }
    if (!result.uv_overlay_png) {
      toggle.textContent = "Acne markers unavailable";
      toggle.title = "Acne markers are unavailable for this image.";
      expectedModel.userData.acneDetections = result.detections;
      setAcneDetectionStatus("Acne markers are unavailable for this image.");
      return;
    }
    const attached = await addAcneOverlay(result, expectedModel, runId);
    if (!attached || runId !== acneInferenceRunId || photo !== facePhotos.front)
      return;
    toggle.disabled = false;
    toggle.setAttribute("aria-disabled", "false");
    toggle.setAttribute("aria-pressed", "true");
    toggle.textContent = "Acne markers on";
    toggle.title = "Toggle acne markers.";
    setAcneDetectionStatus(
      "Approximate acne markers are shown in the face view.",
    );
  } catch (error) {
    if (
      runId !== acneInferenceRunId ||
      photo !== facePhotos.front ||
      faceViewer?.model !== expectedModel
    )
      return;
    currentAcneDetection = { status: "unavailable", result: null };
    updateImmersiveAcneMetrics();
    console.error("Could not load acne markers.", error);
    toggle.textContent = "Acne markers unavailable";
    toggle.title = "Acne markers are unavailable for this image.";
    setAcneDetectionStatus("Acne markers are unavailable for this image.");
  }
}

document
  .getElementById("acne-detection-toggle")
  ?.addEventListener("click", () => {
    const model = faceViewer?.model;
    if (
      !model?.userData?.display ||
      !Array.isArray(model.userData.acneDetections)
    )
      return;
    model.userData.display.acneOverlay = !model.userData.display.acneOverlay;
    const toggle = document.getElementById("acne-detection-toggle");
    toggle.setAttribute(
      "aria-pressed",
      String(model.userData.display.acneOverlay),
    );
    toggle.textContent = model.userData.display.acneOverlay
      ? "Acne markers on"
      : "Acne markers off";
    applyFaceDisplayOptions();
  });

function updateFaceButton() {
  if (!faceButton) return;
  faceButton.disabled = !facePhotos.front || activeFaceReconstructionRunId !== null;
}

function setFacePhoto(view, file) {
  if (view === "front") {
    exitImmersiveAnalysis();
    clearSurface();
  }
  facePhotos[view] = file;
  if (faceButton) faceButton.textContent = "Create face view";
  updateFaceButton();
  if (faceStatus) faceStatus.textContent = "Portrait ready. Creating your face view…";
}

document
  .getElementById("saved-photos-refresh")
  ?.addEventListener("click", loadSavedPhotos);
if (storedPhotoSessionId()) void loadSavedPhotos();
window.addEventListener("pagehide", clearSavedPhotoPreviews);
async function createFaceView() {
  if (!facePhotos.front || activeFaceReconstructionRunId !== null) return;
  if (faceError) faceError.style.display = "none";
  const runId = ++faceReconstructionRunId;
  activeFaceReconstructionRunId = runId;
  if (faceButton) faceButton.disabled = true;
  if (faceProgress) {
    faceProgress.style.display = "block";
    faceProgress.removeAttribute("value");
  }
  if (faceButton) faceButton.textContent = "Creating face view…";
  const viewerWrap = document.getElementById("face-viewer-wrap");
  if (viewerWrap) viewerWrap.style.display = "none";
  if (faceStatus) faceStatus.textContent = "Preparing your face view…";
  setFaceWorkspaceState(
    "loading",
    "Reconstruction is running independently from image analysis.",
  );
  if (immersiveState) setImmersiveStatus("Reconstructing face");
  const reconstructionPhoto = facePhotos.front;
  try {
    const reconstructionForm = new FormData();
    reconstructionForm.append(
      "image",
      reconstructionPhoto,
      reconstructionPhoto.name,
    );
    const reconstruction = await requestFaceApi("/api/reconstruct-face", {
      method: "POST",
      body: reconstructionForm,
    });
    if (
      runId !== faceReconstructionRunId ||
      reconstructionPhoto !== facePhotos.front
    )
      return;
    if (
      reconstruction.success !== true ||
      typeof reconstruction.model_glb !== "string" ||
      reconstruction.geometry_kind !== "single_view_parametric_estimate" ||
      reconstruction.surface_scope !==
        "photo-visible DECA UV face-and-eye region" ||
      reconstruction.texture_source !==
        "uploaded photograph projected into DECA UV coordinates"
    ) {
      throw new Error(
        "The backend did not return the expected photo-textured facial-surface mesh.",
      );
    }
    document.getElementById("face-viewer-wrap").style.display = "block";
    document.getElementById("face-viewer-loading").hidden = false;
    const loaded = await showFaceEstimate(
      reconstruction,
      () =>
        runId === faceReconstructionRunId &&
        reconstructionPhoto === facePhotos.front,
    );
    if (
      !loaded ||
      runId !== faceReconstructionRunId ||
      reconstructionPhoto !== facePhotos.front
    )
      return;
    if (faceButton) faceButton.textContent = "Rebuild face view";
    const viewerLoading = document.getElementById("face-viewer-loading");
    if (viewerLoading) viewerLoading.hidden = true;
    setFaceWorkspaceState(
      "ready",
      "Your reconstructed face is ready. Drag to rotate and scroll to zoom.",
    );
    const frontPreviewImage = document.querySelector(
      '[data-face-preview="front"] img',
    );
    if (frontPreviewImage) frontPreviewImage.style.display = "none";
    if (faceProgress) faceProgress.value = 65;
    if (faceStatus) faceStatus.textContent = "Face view ready. Checking available overlays…";
    await Promise.allSettled([
      detectAndProjectAcne(
        reconstructionPhoto,
        reconstruction,
        acneRecommendedConfidence,
      ),
      detectAndProjectFeatureAttention(reconstructionPhoto, reconstruction),
    ]).then((outcomes) => {
      outcomes
        .filter((outcome) => outcome.status === "rejected")
        .forEach((outcome) =>
          console.warn(
            "An optional visual overlay could not be prepared.",
            outcome.reason,
          ),
        );
    });
    reconstructionSucceeded = true;
    updateResultsNavigation();
    const immersiveButton = document.getElementById("immersive-analysis-btn");
    immersiveButton.hidden =
      document.getElementById("results-section").style.display === "none";
    document.getElementById("dashboard-full-view").hidden =
      immersiveButton.hidden;
    if (faceProgress) faceProgress.value = 100;
    if (faceStatus) faceStatus.textContent = "Face view ready. Drag to rotate and zoom.";
    if (immersiveState) setImmersiveStatus("Face view ready");
  } catch (error) {
    if (runId !== faceReconstructionRunId) return;
    reconstructionSucceeded = false;
    updateResultsNavigation();
    console.error("Could not prepare face visualization.", error);
    document.getElementById("face-viewer-loading").hidden = true;
    if (!immersiveState) {
      document.getElementById("face-viewer-wrap").style.display = "none";
    }
    if (faceProgress) faceProgress.style.display = "none";
    setFaceError(
      `Face visualization failed: ${error.message || "an unexpected error occurred."} Select Retry face view to try again.`,
    );
    if (faceButton) faceButton.textContent = "Retry face view";
    if (faceStatus) faceStatus.textContent = "Face visualization is unavailable.";
    setFaceWorkspaceState(
      "error",
      error.message || "Reconstruction failed. Retry or choose another photo.",
    );
    if (immersiveState) setImmersiveStatus("Face view unavailable");
  } finally {
    if (activeFaceReconstructionRunId === runId) {
      activeFaceReconstructionRunId = null;
    }
    updateFaceButton();
  }
}

faceButton?.addEventListener("click", () => void createFaceView());

async function showFaceEstimate(reconstruction, isCurrent = () => true) {
  if (
    !reconstruction ||
    reconstruction.success !== true ||
    typeof reconstruction.model_glb !== "string" ||
    reconstruction.model_glb.length === 0
  ) {
    throw new Error(
      "The reconstruction response did not contain a valid textured GLB.",
    );
  }
  if (
    !Number.isInteger(reconstruction.vertices) ||
    reconstruction.vertices < 1 ||
    !Number.isInteger(reconstruction.triangles) ||
    reconstruction.triangles < 1 ||
    !Number.isInteger(reconstruction.texture_resolution) ||
    reconstruction.texture_resolution < 1
  ) {
    throw new Error(
      "The reconstruction response has invalid mesh or texture metadata.",
    );
  }
  const { GLTFLoader, THREE, OrbitControls } = await loadThreeModules();
  if (!isCurrent()) return false;
  const binary = Uint8Array.from(atob(reconstruction.model_glb), (character) =>
    character.charCodeAt(0),
  ).buffer;
  const loader = new GLTFLoader();
  const gltf = await new Promise((resolve, reject) => {
    loader.parse(binary, "", resolve, reject);
  });
  if (!isCurrent()) {
    disposeModel(gltf.scene);
    return false;
  }
  const faceGroup = gltf.scene;
  const faceMesh = [];
  faceGroup.traverse((object) => {
    if (!object.isMesh) return;
    faceMesh.push(object);
    const geometry = object.geometry;
    const position = geometry.getAttribute("position");
    const uv = geometry.getAttribute("uv");
    if (
      !position ||
      position.count === 0 ||
      !uv ||
      uv.count !== position.count ||
      position.array.some((component) => !Number.isFinite(component)) ||
      uv.array.some(
        (component) =>
          !Number.isFinite(component) ||
          component < -1e-5 ||
          component > 1.00001,
      )
    ) {
      throw new Error(
        "The textured DECA mesh has invalid positions or UV correspondence.",
      );
    }
    let normals = geometry.getAttribute("normal");
    let needsNormals = !normals || normals.count !== position.count;
    if (normals && !needsNormals) {
      for (let index = 0; index < normals.count; index += 1) {
        const x = normals.getX(index);
        const y = normals.getY(index);
        const z = normals.getZ(index);
        if (!Number.isFinite(x + y + z) || x * x + y * y + z * z < 1e-12) {
          needsNormals = true;
          break;
        }
      }
    }
    if (needsNormals) {
      geometry.computeVertexNormals();
      normals = geometry.getAttribute("normal");
    }
    if (
      !normals ||
      normals.count !== position.count ||
      normals.array.some((component) => !Number.isFinite(component))
    ) {
      throw new Error(
        "The DECA mesh could not produce valid smooth vertex normals.",
      );
    }
    const sourceMaterials = Array.isArray(object.material)
      ? object.material
      : [object.material];
    const hasTexture = sourceMaterials.some((material) =>
      Boolean(material?.map),
    );
    if (!hasTexture) {
      throw new Error(
        "A reconstructed face mesh is missing its baked photo texture.",
      );
    }
    sourceMaterials.forEach((material) => {
      if (material.map) {
        const textureImage = material.map.image;
        const textureWidth =
          textureImage?.naturalWidth ||
          textureImage?.videoWidth ||
          textureImage?.width;
        const textureHeight =
          textureImage?.naturalHeight ||
          textureImage?.videoHeight ||
          textureImage?.height;
        if (!(textureWidth > 0 && textureHeight > 0)) {
          throw new Error("The baked face texture could not be decoded.");
        }
        material.map.colorSpace = THREE.SRGBColorSpace;
        material.map.flipY = false;
        material.map.anisotropy = Math.min(
          8,
          faceViewer?.renderer?.capabilities.getMaxAnisotropy() || 1,
        );
      }
    });
    object.userData.faceSourceMaterials = sourceMaterials;
    object.userData.faceBaseMaterials = sourceMaterials.map(
      (material) =>
        new THREE.MeshStandardMaterial({
          color: 0xffffff,
          map: material.map,
          transparent: material.transparent,
          alphaTest: material.alphaTest,
          alphaMap: material.alphaMap,
          opacity: 1,
          side: material.side,
          depthTest: material.depthTest,
          depthWrite: true,
          blending: THREE.NormalBlending,
          metalness: 0,
          roughness: 0.72,
          emissive: 0x000000,
          emissiveIntensity: 0,
          envMapIntensity: 0,
        }),
    );
    object.userData.faceSolidMaterials = sourceMaterials.map(
      () =>
        new THREE.MeshStandardMaterial({
          color: 0xd8c8c0,
          side: THREE.DoubleSide,
          roughness: 0.82,
          metalness: 0,
        }),
    );
  });
  if (
    !faceMesh.length ||
    !faceMesh.some((mesh) =>
      mesh.userData.faceBaseMaterials.some((material) => Boolean(material.map)),
    )
  ) {
    throw new Error("The DECA model did not contain a UV-textured face mesh.");
  }

  faceGroup.userData.display = {
    photoTexture: true,
    wireframe: false,
    acneOverlay: false,
  };
  faceGroup.userData.textureResolution = reconstruction.texture_resolution;

  const canvas = document.getElementById("face-viewer-canvas");
  if (!faceViewer) {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.NoToneMapping;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#050709");
    const camera = new THREE.PerspectiveCamera(35, 1, 0.001, 100);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x7d7774, 0.9));
    const keyLight = new THREE.DirectionalLight(0xfff5ef, 0.8);
    keyLight.position.set(-2, 3, 4);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xffe9e1, 0.32);
    fillLight.position.set(2, 0.5, 3.5);
    scene.add(fillLight);
    const rimLight = new THREE.DirectionalLight(0xffffff, 0.28);
    rimLight.position.set(0, 2, -3);
    scene.add(rimLight);
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.enableZoom = true;
    controls.screenSpacePanning = true;
    controls.minAzimuthAngle = -0.25;
    controls.maxAzimuthAngle = 0.25;
    controls.minPolarAngle = 1.32;
    controls.maxPolarAngle = 1.82;
    const resize = () => {
      const bounds = canvas.getBoundingClientRect();
      if (!bounds.width || !bounds.height) return;
      renderer.setSize(bounds.width, bounds.height, false);
      camera.aspect = bounds.width / bounds.height;
      camera.updateProjectionMatrix();
      faceViewer?.fitCameraToModel?.({ resetView: false });
    };
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas.parentElement);
    faceViewer = {
      THREE,
      camera,
      controls,
      renderer,
      resizeObserver,
      scene,
      model: null,
      homePosition: new THREE.Vector3(0, 0, 3),
      homeDistance: null,
      fitCameraToModel: null,
    };
    const updateCameraClipping = () => {
      const bounds = faceViewer?.model?.userData?.centeredBounds;
      if (!bounds) return;
      const radius = bounds.length() / 2;
      const distance = camera.position.distanceTo(controls.target);
      const near = Math.max(0.0001, distance - radius * 1.01);
      const far = Math.max(near + 1, distance + radius * 2.5);
      if (
        Math.abs(camera.near - near) > 1e-5 ||
        Math.abs(camera.far - far) > 1e-5
      ) {
        camera.near = near;
        camera.far = far;
        camera.updateProjectionMatrix();
      }
    };
    renderer.setAnimationLoop(() => {
      controls.update();
      updateCameraClipping();
      renderer.render(scene, camera);
    });
    resize();
  }

  if (faceViewer.model) {
    faceViewer.scene.remove(faceViewer.model);
    disposeModel(faceViewer.model);
  }
  const bounds = new THREE.Box3().setFromObject(faceGroup);
  const center = bounds.getCenter(new THREE.Vector3());
  const size = bounds.getSize(new THREE.Vector3());
  if (
    !Number.isFinite(size.x + size.y + size.z) ||
    Math.max(size.x, size.y, size.z) <= 0
  ) {
    disposeModel(faceGroup);
    throw new Error("The photo-visible face mesh has invalid or empty bounds.");
  }
  faceGroup.position.sub(center);
  faceGroup.userData.meshes = faceMesh;
  faceGroup.userData.centeredBounds = size.clone();
  faceViewer.scene.add(faceGroup);
  faceViewer.model = faceGroup;
  faceViewer.fitCameraToModel = ({
    resetView = true,
    distance: requestedDistance,
  } = {}) => {
    if (!faceViewer?.model || !faceViewer.model.userData.centeredBounds) return;
    const modelSize = faceViewer.model.userData.centeredBounds;
    const verticalHalfFov = THREE.MathUtils.degToRad(faceViewer.camera.fov / 2);
    const horizontalHalfFov = Math.atan(
      Math.tan(verticalHalfFov) * faceViewer.camera.aspect,
    );
    const fillRatio = 0.72;
    const radius = modelSize.length() / 2;
    const fitDistance =
      Math.max(
        modelSize.y / (2 * Math.tan(verticalHalfFov)),
        modelSize.x / (2 * Math.tan(horizontalHalfFov)),
      ) /
        fillRatio +
      modelSize.z / 2;
    const target = new THREE.Vector3(0, 0, 0);
    const previousFitDistance = faceViewer.homeDistance || fitDistance;
    const currentDistance = faceViewer.camera.position.distanceTo(
      faceViewer.controls.target,
    );
    const viewDirection = resetView
      ? new THREE.Vector3(0, 0, 1)
      : faceViewer.camera.position
          .clone()
          .sub(faceViewer.controls.target)
          .normalize();
    const minDistance = Math.max(radius * 1.08, fitDistance * 0.18);
    const targetDistance = Number.isFinite(requestedDistance)
      ? requestedDistance
      : resetView
        ? fitDistance
        : currentDistance * (fitDistance / previousFitDistance);
    const distance = THREE.MathUtils.clamp(
      targetDistance,
      minDistance,
      fitDistance * 5,
    );
    faceViewer.homeDistance = fitDistance;
    faceViewer.homePosition
      .copy(target)
      .addScaledVector(new THREE.Vector3(0, 0, 1), fitDistance);
    faceViewer.camera.position
      .copy(target)
      .addScaledVector(viewDirection, distance);
    faceViewer.camera.near = Math.max(0.0001, distance - radius * 1.01);
    faceViewer.camera.far = Math.max(
      faceViewer.camera.near + 1,
      distance + radius * 2.5,
    );
    faceViewer.camera.updateProjectionMatrix();
    faceViewer.controls.target.copy(target);
    faceViewer.controls.minDistance = minDistance;
    faceViewer.controls.maxDistance = fitDistance * 5;
    faceViewer.controls.update();
    faceViewer.controls.saveState();
  };
  faceViewer.fitCameraToModel({ resetView: true });
  applyFaceDisplayOptions();
  return true;
}

function applyFaceDisplayOptions() {
  const model = faceViewer?.model;
  const display = model?.userData?.display;
  if (!display) return;
  for (const mesh of model.userData.meshes) {
    mesh.visible = true;
    let materials;
    if (display.wireframe) {
      if (!mesh.userData.faceWireframeMaterials) {
        mesh.userData.faceWireframeMaterials =
          mesh.userData.faceSolidMaterials.map((material) => {
            const wireframe = material.clone();
            wireframe.color.set("#9adff0");
            wireframe.wireframe = true;
            wireframe.transparent = true;
            wireframe.opacity = 0.88;
            return wireframe;
          });
      }
      materials = mesh.userData.faceWireframeMaterials;
    } else {
      materials = display.photoTexture
        ? mesh.userData.faceBaseMaterials
        : mesh.userData.faceSolidMaterials;
    }
    mesh.material = materials.length === 1 ? materials[0] : materials;
    if (mesh.userData.acneOverlayMesh) {
      mesh.userData.acneOverlayMesh.visible =
        display.photoTexture && display.acneOverlay;
    }
    for (const [name, overlay] of Object.entries(
      mesh.userData.featureAttentionOverlays || {},
    )) {
      overlay.visible = Boolean(
        display.photoTexture &&
        model.userData.featureAttention?.[name]?.visible,
      );
    }
  }
  document.querySelectorAll("[data-face-layer]").forEach((button) => {
    const key = button.dataset.faceLayer;
    const active = {
      texture: display.photoTexture,
      wireframe: display.wireframe,
    }[key];
    if (active === undefined) return;
    button.setAttribute("aria-pressed", String(active));
    button.style.background = active ? "var(--ink)" : "";
    button.style.color = active ? "var(--cream)" : "";
  });
}

document.querySelectorAll("[data-face-layer]").forEach((button) =>
  button.addEventListener("click", () => {
    const display = faceViewer?.model?.userData?.display;
    if (!display) return;
    if (button.dataset.faceLayer === "texture") {
      display.photoTexture = !display.photoTexture;
      if (display.photoTexture) display.wireframe = false;
    } else if (button.dataset.faceLayer === "wireframe") {
      display.wireframe = !display.wireframe;
      if (display.wireframe) display.photoTexture = false;
    } else {
      return;
    }
    applyFaceDisplayOptions();
  }),
);

document.querySelectorAll("[data-feature-attention]").forEach((button) =>
  button.addEventListener("click", () => {
    const model = faceViewer?.model;
    const name = button.dataset.featureAttention;
    const state = model?.userData?.featureAttention?.[name];
    if (!state?.available) return;
    const showSelected = !state.visible;
    if (showSelected) {
      setSelectedHeatmap(name);
      return;
    }
    for (const [featureName, featureState] of Object.entries(
      model.userData.featureAttention,
    )) {
      featureState.visible = showSelected && featureName === name;
      const featureButton = document.querySelector(
        `[data-feature-attention="${featureName}"]`,
      );
      if (featureButton) {
        featureButton.setAttribute(
          "aria-pressed",
          String(featureState.visible),
        );
        featureButton.textContent = `${featureAttentionLabels[featureName]} · overlay${featureState.visible ? " · on" : ""}`;
      }
      const imageOverlay = document.querySelector(
        `[data-feature-2d-overlay="${featureName}"]`,
      );
      if (imageOverlay) {
        imageOverlay.hidden = !(
          featureState.visible && featureState.sourceOverlay
        );
      }
    }
    selectedHeatmapFeature = null;
    document.querySelectorAll("[data-heatmap-feature]").forEach((card) => {
      card.classList.remove("is-active");
      card.setAttribute("aria-pressed", "false");
    });
    const selectionStatus = document.getElementById("heatmap-selection-status");
    if (selectionStatus) {
      selectionStatus.textContent =
        "Select a heatmap to show it over the original photo.";
    }
    applyFaceDisplayOptions();
  }),
);

document
  .getElementById("feature-attention-opacity")
  ?.addEventListener("input", (event) => {
    const value = Number(event.currentTarget.value);
    if (!Number.isFinite(value) || value < 0 || value > 100) return;
    featureOverlayOpacity = value / 100;
    document.getElementById("feature-attention-opacity-value").textContent =
      `${Math.round(value)}%`;
    for (const state of Object.values(
      faceViewer?.model?.userData?.featureAttention || {},
    )) {
      for (const overlay of state.meshes) {
        overlay.material.opacity = featureOverlayOpacity;
      }
    }
  });

function restoreFaceCamera(distance) {
  if (!faceViewer) return;
  const controls = faceViewer.controls;
  const enableDamping = controls.enableDamping;
  controls.enableDamping = false;
  controls.reset();
  faceViewer.fitCameraToModel?.({ resetView: true, distance });
  controls.enableDamping = enableDamping;
  controls.saveState();
}

document.querySelectorAll("[data-face-camera]").forEach((button) =>
  button.addEventListener("click", () => {
    if (!faceViewer) return;
    const action = button.dataset.faceCamera;
    if (action === "toggle-3d") {
      faceViewer.controls.enableRotate = !faceViewer.controls.enableRotate;
      button.setAttribute(
        "aria-pressed",
        String(faceViewer.controls.enableRotate),
      );
      return;
    }
    if (action === "zoom-in" || action === "zoom-out") {
      const { camera, controls } = faceViewer;
      const offset = camera.position.clone().sub(controls.target);
      const distance = offset.length();
      if (!distance) return;
      const factor = action === "zoom-in" ? 1 / 1.18 : 1.18;
      const minimum = Math.max(controls.minDistance || 0, camera.near * 2);
      const maximum = Number.isFinite(controls.maxDistance)
        ? controls.maxDistance
        : camera.far / 2;
      const nextDistance = Math.max(
        minimum,
        Math.min(maximum, distance * factor),
      );
      camera.position
        .copy(controls.target)
        .add(offset.multiplyScalar(nextDistance / distance));
      faceViewer.controls.update();
      return;
    }
    if (action === "front") {
      const distance = faceViewer.camera.position.distanceTo(
        faceViewer.controls.target,
      );
      restoreFaceCamera(distance);
      return;
    }
    restoreFaceCamera();
  }),
);
