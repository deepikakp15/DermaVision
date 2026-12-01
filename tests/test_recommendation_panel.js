const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
globalThis.DermaVisionNutritionInsights = require("../nutrition-insights.js");
const {
  CLASSIFIER_CATEGORIES,
  CONCERNS,
  MIN_TREATMENT_CONFIDENCE,
  UNCERTAIN_CLASSIFICATION,
  getHighestConfidenceClassSelection,
  initialize,
  mapCategoryToConcern,
  renderGeneralGuidance,
} = require("../recommendation-panel.js");

function fakePanel() {
  const status = { dataset: {}, textContent: "" };
  const results = { innerHTML: "" };
  const summary = { textContent: "" };
  const guidance = {
    id: "general-guidance-panel",
    attributes: {},
    innerHTML: "",
    setAttribute(name, value) {
      this.attributes[name] = value;
    },
    removeAttribute(name) {
      delete this.attributes[name];
    },
    querySelectorAll() {
      return [];
    },
  };
  const buttons = CONCERNS.map((concern) => ({
    id: `concern-tab-${concern}`,
    dataset: { recommendationConcern: concern },
    attributes: {},
    listeners: {},
    focused: false,
    setAttribute(name, value) {
      this.attributes[name] = value;
    },
    focus() {
      this.focused = true;
    },
    addEventListener(name, callback) {
      this.listeners[name] = callback;
    },
  }));
  return {
    status,
    results,
    summary,
    guidance,
    buttons,
    root: {
      querySelector(selector) {
        if (selector.includes("status")) return status;
        if (selector.includes("results")) return results;
        if (selector.includes("classification-selection")) return summary;
        if (selector.includes("general-guidance")) return guidance;
        return null;
      },
      querySelectorAll() {
        return buttons;
      },
    },
  };
}

test("actual classifier categories map to the five treatment concerns", () => {
  assert.equal(mapCategoryToConcern("inflammatory acne"), "acne");
  assert.equal(mapCategoryToConcern("inflammatory_acne"), "acne");
  assert.equal(
    mapCategoryToConcern("non inflammatory acne black heads"),
    "acne",
  );
  assert.equal(
    mapCategoryToConcern("non_inflammatory_acne_white_heads"),
    "acne",
  );
  assert.equal(mapCategoryToConcern("dark spots"), "pigmentation");
  assert.equal(mapCategoryToConcern("pigmentation"), "pigmentation");
  assert.equal(mapCategoryToConcern("Redness"), "redness");
  assert.equal(mapCategoryToConcern("pores"), "pores");
  assert.equal(mapCategoryToConcern("wrinkles"), "wrinkles");
  assert.equal(mapCategoryToConcern("unknown"), null);
});

test("reports classifier scores without selecting skincare guidance", async () => {
  const scores = {
    wrinkles: 0.02,
    inflammatory_acne: 0.14,
    redness: 0.08,
    pores: 0.04,
    pigmentation: 0.72,
  };
  assert.deepEqual(getHighestConfidenceClassSelection(scores), {
    category: "pigmentation",
    probability: 0.72,
    concern: "pigmentation",
    uncertain: false,
  });
  assert.equal(MIN_TREATMENT_CONFIDENCE, 0.4);
  assert.deepEqual(CLASSIFIER_CATEGORIES, [
    "inflammatory_acne",
    "pigmentation",
    "pores",
    "redness",
    "wrinkles",
  ]);
  const panel = fakePanel();
  const requests = [];
  const ui = initialize(panel.root, (concern) => requests.push(concern));
  ui.selectFromClassScores(scores);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(requests, []);
  assert.match(panel.summary.textContent, /Uncalibrated score: 72%/);
  assert.match(
    panel.summary.textContent,
    /not a diagnosis, condition-presence estimate, severity, or skin coverage/i,
  );
  assert.ok(
    panel.buttons.every(
      (button) => button.attributes["aria-selected"] !== "true",
    ),
  );
  assert.match(panel.guidance.innerHTML, /guidance-routine-grid/);
});

test("missing, invalid, or low classifier scores do not auto-select a concern", async () => {
  for (const scores of [
    null,
    { pigmentation: 0.8 },
    {
      inflammatory_acne: 0.21,
      pigmentation: 0.2,
      pores: 0.19,
      redness: 0.2,
      wrinkles: 0.2,
    },
  ]) {
    const panel = fakePanel();
    const requests = [];
    const ui = initialize(panel.root, async (concern) => {
      requests.push(concern);
      return {};
    });
    ui.selectFromClassScores(scores);
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(requests, []);
    assert.equal(panel.status.textContent, UNCERTAIN_CLASSIFICATION);
    assert.equal(panel.status.dataset.state, "uncertain");
    assert.equal(panel.results.innerHTML, "");
  }
});

test("each concern includes routines, Indian context, safety, and trusted sources", () => {
  for (const concern of CONCERNS) {
    const html = renderGeneralGuidance(concern);
    assert.match(html, /https:\/\/www\.aad\.org\//);
    assert.match(html, /target="_blank"/);
    assert.match(html, /rel="noopener noreferrer"/);
    assert.match(html, /Morning/);
    assert.match(html, /Evening/);
    assert.match(html, /broad-spectrum SPF 30\+/);
    assert.match(html, /hot, humid weather/);
    assert.match(html, /Patch test/);
    assert.match(html, /Patch test new products as directed/);
    assert.match(html, /aria-expanded="false"/);
    assert.match(html, /guidance-help-/);
    assert.match(html, /guidance-context-/);
    assert.match(html, /guidance-home-care-/);
    assert.match(html, /Simple at-home care/);
    assert.match(html, /not homemade treatments or cures/);
    assert.match(html, /guidance-traditional-/);
    assert.match(html, /guidance-safety-/);
    assert.match(html, /guidance-focus/);
    assert.match(html, /Image-classifier results are not a diagnosis/);
    const routines = html.split('<div class="guidance-disclosures">')[0];
    assert.equal((routines.match(/<section class="guidance-routine /g) || []).length, 2);
    assert.equal((routines.match(/<li>/g) || []).length, 5);
  }
  assert.match(renderGeneralGuidance("acne"), /https:\/\/www\.nhs\.uk\//);
});

test("concern tabs support roving focus and arrow-key selection", () => {
  const panel = fakePanel();
  initialize(panel.root);
  let prevented = false;
  panel.buttons[0].listeners.keydown({
    key: "ArrowRight",
    preventDefault() {
      prevented = true;
    },
  });
  assert.equal(prevented, true);
  assert.equal(panel.buttons[1].focused, true);
  assert.equal(panel.buttons[0].attributes["aria-selected"], "false");
  assert.equal(panel.buttons[1].attributes["aria-selected"], "true");
  assert.equal(panel.buttons[0].tabIndex, -1);
  assert.equal(panel.buttons[1].tabIndex, 0);
});

test("general concern guidance has source citations and avoids unverified remedy claims", () => {
  for (const concern of CONCERNS) {
    const html = renderGeneralGuidance(concern);
    assert.match(html, /https:\/\/www\.aad\.org\//);
    assert.match(html, /target="_blank"/);
    assert.match(html, /rel="noopener noreferrer"/);
    assert.match(html, /General information only/);
    assert.doesNotMatch(html, /Charaka|dosage|ingest herbs/i);
  }
  assert.match(renderGeneralGuidance("acne"), /after sweating/i);
  assert.match(
    renderGeneralGuidance("acne"),
    /benzoyl peroxide or salicylic acid/,
  );
  assert.match(
    renderGeneralGuidance("acne"),
    /AAD: Acne diagnosis and treatment/,
  );
  assert.match(renderGeneralGuidance("pigmentation"), /iron oxides/);
  assert.match(
    renderGeneralGuidance("pores"),
    /cannot be permanently closed, eliminated, or shrunk/,
  );
  assert.match(renderGeneralGuidance("redness"), /does not identify its cause/);
  assert.match(
    renderGeneralGuidance("wrinkles"),
    /cannot reverse all skin changes/,
  );
  assert.match(renderGeneralGuidance("pores"), /Multani Mitti/);
  assert.match(renderGeneralGuidance("acne"), /clean, cool damp cloth/);
  assert.match(renderGeneralGuidance("pigmentation"), /Do not apply lemon/);
  assert.match(renderGeneralGuidance("redness"), /kitchen-ingredient masks/);
  assert.match(renderGeneralGuidance("wrinkles"), /hat or scarf/);
  assert.match(renderGeneralGuidance("pores"), /pores cannot be permanently closed/);
});

test("selected guidance includes a compact concern-specific nutrition insight", () => {
  const acne = renderGeneralGuidance("acne");
  assert.match(acne, /class="guidance-nutrition-card"/);
  assert.match(acne, /lower-glycemic/);
  assert.match(acne, /Food examples:/);
  assert.match(acne, /A photo cannot assess nutrient status/);
  assert.match(acne, /rel="noopener noreferrer"/);
  assert.doesNotMatch(acne, /Yauvanapidika|Kapha, Vata/);
});

test("changing concern immediately refreshes local guidance", () => {
  const panel = fakePanel();
  const ui = initialize(panel.root);
  ui.selectConcern("acne");
  assert.match(panel.guidance.innerHTML, /benzoyl peroxide/);
  assert.equal(panel.status.dataset.state, "ready");
  ui.selectConcern("pores");
  assert.match(panel.guidance.innerHTML, /Care for large facial pores/);
  assert.doesNotMatch(panel.guidance.innerHTML, /benzoyl peroxide/);
});

test("a manual concern selection is not overwritten by classifier category output", () => {
  const panel = fakePanel();
  const ui = initialize(panel.root);
  ui.selectConcern("pores");
  const prediction = ui.selectFromClassScores({
    inflammatory_acne: 0.99,
    pigmentation: 0.0025,
    pores: 0.0025,
    redness: 0.0025,
    wrinkles: 0.0025,
  });
  assert.equal(prediction.category, "inflammatory_acne");
  assert.match(panel.guidance.innerHTML, /Care for large facial pores/);
  assert.match(
    panel.summary.textContent,
    /Predicted folder category: inflammatory_acne/,
  );
  assert.match(panel.summary.textContent, /Guidance selected: pores/);
  ui.clearSelection();
  const automatic = ui.selectFromClassScores({
    inflammatory_acne: 0.99,
    pigmentation: 0.0025,
    pores: 0.0025,
    redness: 0.0025,
    wrinkles: 0.0025,
  });
  assert.equal(automatic.category, "inflammatory_acne");
  assert.match(panel.guidance.innerHTML, /guidance-routine-grid/);
  assert.ok(
    panel.buttons.every(
      (button) => button.attributes["aria-selected"] !== "true",
    ),
  );
});

test("Face View initializes the local guidance panel before analysis result handlers", () => {
  const html = fs.readFileSync("index.html", "utf8");
  const app = fs.readFileSync("script.js", "utf8");
  assert.ok(
    html.indexOf('id="recommendation-panel"') >
      html.indexOf('id="results-section"'),
  );
  for (const concern of CONCERNS)
    assert.ok(html.includes(`data-recommendation-concern="${concern}"`));
  assert.match(html, /Your skincare routine/);
  assert.match(html, /Image-classifier results are not a diagnosis/);
  assert.doesNotMatch(html, /Charaka|charaka-review/);
  assert.doesNotMatch(app, /charaka-treatments|charaka-reviews/);
  assert.match(app, /selectFromClassScores\(/);
  assert.ok(
    app.indexOf("const recommendationPanel =") <
      app.indexOf("function renderResults("),
  );
  assert.match(
    app,
    /recommendationPanelRoot && window\.DermaVisionRecommendationPanel\?\.initialize/,
  );
  assert.doesNotMatch(
    html,
    /General skincare and historical sources are kept separate/,
  );
});
