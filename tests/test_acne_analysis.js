const assert = require("node:assert/strict");
const test = require("node:test");

const { buildAcneAnalysisDisplay } = require("../acne-analysis.js");

test("shows the returned marker count while AVI inputs are unavailable", () => {
  const result = buildAcneAnalysisDisplay("complete", {
    detection_count: 2,
    detections: [{ id: "marker-1" }, { id: "marker-2" }],
    avi: {
      status: "unavailable",
      score: null,
      missing_inputs: [
        "redness",
        "lesion_density",
        "surface_roughness",
        "hydration",
        "pigmentation",
      ],
    },
  });

  assert.deepEqual(result, {
    count: "2",
    message: "2 acne markers detected in this image.",
  });
});

test("reports no markers without claiming there is no acne", () => {
  assert.deepEqual(
    buildAcneAnalysisDisplay("complete", {
      detection_count: 0,
      detections: [],
      avi: { status: "unavailable", score: null },
    }),
    {
      count: "0",
      message: "No acne markers detected in this image",
    },
  );
});

test("handles pending and unavailable detection states", () => {
  assert.deepEqual(buildAcneAnalysisDisplay("pending", null), {
    count: "—",
    message: "Checking for acne markers.",
  });
  assert.deepEqual(buildAcneAnalysisDisplay("unavailable", null), {
    count: "—",
    message: "Acne marker analysis is unavailable for this image.",
  });
});

test("rejects malformed marker counts instead of displaying them", () => {
  assert.deepEqual(
    buildAcneAnalysisDisplay("complete", {
      detection_count: 3,
      detections: [],
      avi: { score: 100 },
    }),
    {
      count: "—",
      message: "Acne marker analysis is unavailable for this image.",
    },
  );
});
