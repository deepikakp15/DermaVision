const assert = require("node:assert/strict");
const test = require("node:test");

const {
  formatCategoryName,
  formatModelConfidence,
  modelConfidenceDisplay,
} = require("../model-confidence.js");

test("formats category confidence consistently to one decimal place", () => {
  assert.equal(formatModelConfidence(0.77008482), "77.0%");
  assert.equal(formatModelConfidence(0.168), "16.8%");
  assert.equal(formatModelConfidence(0), "0.0%");
});

test("shows sub-tenth nonzero scores without implying they are zero", () => {
  assert.equal(formatModelConfidence(0.000034415366), "<0.1%");
  assert.equal(formatModelConfidence(0.00049), "<0.1%");
  assert.equal(formatModelConfidence(0.0005), "0.1%");
  assert.deepEqual(modelConfidenceDisplay(0.168), {
    label: "16.8%",
    percent: 16.8,
  });
  assert.equal("semantics" in modelConfidenceDisplay(0.168), false);
});

test("formats probability endpoints consistently", () => {
  assert.equal(formatModelConfidence(1), "100.0%");
  const saturated = modelConfidenceDisplay(0.9999996407212625);
  assert.equal(saturated.label, "100.0%");
  assert.ok(saturated.percent <= 100);
});

test("formats long acne category names for display", () => {
  assert.equal(
    formatCategoryName("non inflammatory acne black heads"),
    "Non-inflammatory acne blackheads",
  );
  assert.equal(
    formatCategoryName("non inflammatory acne white heads"),
    "Non-inflammatory acne whiteheads",
  );
  assert.equal(formatCategoryName("wrinkles"), "wrinkles");
});

test("rejects invalid probability values", () => {
  for (const probability of [
    -0.01,
    1.01,
    Number.NaN,
    Number.POSITIVE_INFINITY,
    "0.5",
    null,
  ]) {
    assert.equal(formatModelConfidence(probability), "—");
    assert.deepEqual(modelConfidenceDisplay(probability), {
      label: "—",
      percent: 0,
    });
  }
});
