function buildAcneAnalysisDisplay(status, result) {
  if (status === "pending") {
    return { count: "—", message: "Checking for acne markers." };
  }

  if (
    status !== "complete" ||
    !result ||
    !Array.isArray(result.detections) ||
    !Number.isSafeInteger(result.detection_count) ||
    result.detection_count < 0 ||
    result.detection_count !== result.detections.length
  ) {
    return {
      count: "—",
      message: "Acne marker analysis is unavailable for this image.",
    };
  }

  if (result.detection_count === 0) {
    return {
      count: "0",
      message: "No acne markers detected in this image",
    };
  }

  return {
    count: String(result.detection_count),
    message: `${result.detection_count} acne markers detected in this image.`,
  };
}

if (typeof module === "object" && module.exports) {
  module.exports = { buildAcneAnalysisDisplay };
}
