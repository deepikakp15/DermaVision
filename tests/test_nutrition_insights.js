const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const {
  getTopFiveCategory,
  mapCategoryToConcern,
  renderCompactConcernInsight,
  renderConcernInsight,
  selectConcernFromAnalysis,
} = require("../nutrition-insights.js");

const scores = (overrides = {}) => ({
  inflammatory_acne: 0.1,
  pigmentation: 0.2,
  pores: 0.3,
  redness: 0.15,
  wrinkles: 0.25,
  ...overrides,
});

test("ranks only a complete valid five-category probability vector", () => {
  assert.deepEqual(getTopFiveCategory(scores()), {
    concern: "pores",
    source: "ranking",
  });
  assert.equal(getTopFiveCategory(scores({ pores: Number.NaN })), null);
  assert.equal(getTopFiveCategory({ acne: 0.9, redness: 0.1 }), null);
  assert.equal(getTopFiveCategory(scores({ pores: 0.9 })), null);
});

test("uses backend category labels when the five-category vector is unavailable", () => {
  assert.deepEqual(
    selectConcernFromAnalysis({
      five_category_classification: {
        available: false,
        predicted_category: "inflammatory_acne",
      },
      predicted_category: "dark spots",
    }),
    { concern: "pigmentation", source: "label" },
  );
  assert.deepEqual(
    selectConcernFromAnalysis({
      predicted_category: "non inflammatory acne black heads",
    }),
    { concern: "acne", source: "label" },
  );
  assert.equal(
    selectConcernFromAnalysis({ predicted_category: "unknown" }),
    null,
  );
});

test("does not compare the separate eight-category predictions with the five-way scores", () => {
  assert.deepEqual(
    selectConcernFromAnalysis({
      five_category_classification: {
        available: true,
        class_scores: scores({
          redness: 0.5,
          pores: 0.1,
          wrinkles: 0.1,
          pigmentation: 0.2,
          inflammatory_acne: 0.1,
        }),
      },
      predicted_category: "inflammatory acne",
      predictions: [{ category: "inflammatory acne", probability: 0.99 }],
    }),
    { concern: "redness", source: "ranking" },
  );
});

test("selects the highest-scoring supported category from returned predictions", () => {
  assert.deepEqual(
    selectConcernFromAnalysis({
      predictions: [
        { category: "other skin feature", probability: 0.96 },
        { category: "inflammatory acne", probability: 0.61 },
        { category: "redness", probability: 0.83 },
      ],
    }),
    { concern: "redness", source: "ranking" },
  );
});

test("only the selected concern renders and carries explicit non-diagnostic limits", () => {
  const acne = renderConcernInsight({ concern: "acne", source: "ranking" });
  assert.match(acne, /Acne \/ inflammatory acne/);
  assert.match(acne, /Diet evidence is mixed/);
  assert.match(acne, /A photo cannot assess nutrient status/);
  assert.match(acne, /More evidence and context/);
  assert.match(acne, /lower-glycemic/);
  assert.match(acne, /cow&#39;s-milk association/);
  assert.match(acne, /does not show that either is deficient/);
  assert.match(acne, /Yauvanapidika/);
  assert.match(acne, /Kapha, Vata, and Rakta Dhatu/);
  assert.match(
    acne,
    /not established biomedical causes or nutrient deficiencies/,
  );
  assert.doesNotMatch(
    acne,
    /Pigmentation \/ dark spots|Visible pores|Wrinkles \/ fine lines/,
  );

  const pigmentation = renderConcernInsight({
    concern: "pigmentation",
    source: "label",
  });
  assert.match(pigmentation, /post-inflammatory pigmentation/);
  assert.match(pigmentation, /No verified direct classical equivalent/);
  assert.doesNotMatch(pigmentation, /Yauvanapidika|Jara/);

  const redness = renderConcernInsight({ concern: "redness", source: "label" });
  assert.match(redness, /No specific nutrient relationship is established/);
  assert.match(redness, /No verified direct Ayurvedic description/);
  assert.doesNotMatch(redness, /Pitta dosha diagnosis/);

  const pores = renderConcernInsight({ concern: "pores", source: "label" });
  assert.match(pores, /No specific nutrient deficiency can be inferred/);
  assert.match(pores, /No verified direct Ayurvedic equivalent/);

  const wrinkles = renderConcernInsight({
    concern: "wrinkles",
    source: "label",
  });
  assert.match(wrinkles, /Ageing and sun exposure/);
  assert.match(
    wrinkles,
    /do not prove collagen, protein, vitamin, or mineral deficiency/,
  );
  assert.match(
    wrinkles,
    /Jara is a broad traditional Ayurvedic concept of ageing/,
  );
});

test("compact nutrition cards reuse only the selected concern's existing evidence", () => {
  const acne = renderCompactConcernInsight("acne");
  assert.match(acne, /lower-glycemic/);
  assert.match(acne, /Food examples:/);
  assert.match(acne, /A photo cannot assess nutrient status/);
  assert.match(acne, /AAD: Can the right diet get rid of acne/);
  assert.doesNotMatch(acne, /vitamin A|Yauvanapidika|Kapha/);
  assert.equal(renderCompactConcernInsight("unsupported"), "");
});

test("sources use stable scholarly and public-health links", () => {
  const acne = renderConcernInsight({ concern: "acne", source: "ranking" });
  assert.match(acne, /https:\/\/europepmc\.org\/article\/PMC\/3821246/);
  assert.match(
    acne,
    /https:\/\/www\.aad\.org\/public\/diseases\/acne\/causes\/diet/,
  );
  assert.match(
    acne,
    /https:\/\/ods\.od\.nih\.gov\/factsheets\/Zinc-HealthProfessional/,
  );

  const wrinkles = renderConcernInsight({
    concern: "wrinkles",
    source: "label",
  });
  assert.match(wrinkles, /https:\/\/europepmc\.org\/article\/MED\/34015865/);
  for (const html of [acne, wrinkles])
    assert.match(html, /rel="noopener noreferrer"/);
});

test("panel keeps its result-driven integration separate from treatment content", () => {
  const html = fs.readFileSync("index.html", "utf8");
  const app = fs.readFileSync("script.js", "utf8");
  assert.match(html, /data-nutrition-insight-content/);
  assert.match(app, /nutritionInsights\?\.updateFromAnalysis\(result\)/);
  assert.match(html, /Your skincare routine/);
  assert.match(html, /AAD guidance on when to see a dermatologist/);
  assert.match(app, /five_category_classification\?\.class_scores/);
  assert.doesNotMatch(html, /Nutrition score|Deficiency detected|dosha score/i);
});
