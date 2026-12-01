function modelConfidenceDisplay(probability) {
  if (
    typeof probability !== "number" ||
    !Number.isFinite(probability) ||
    probability < 0 ||
    probability > 1
  ) {
    return { label: "—", percent: 0 };
  }
  const percentage = probability * 100;
  const roundedPercentage = Number(percentage.toFixed(1));
  return {
    label:
      percentage > 0 && roundedPercentage === 0
        ? "<0.1%"
        : roundedPercentage.toFixed(1) + "%",
    percent: roundedPercentage,
  };
}

function formatModelConfidence(probability) {
  return modelConfidenceDisplay(probability).label;
}

function formatCategoryName(category) {
  return (
    {
      "non inflammatory acne black heads": "Non-inflammatory acne blackheads",
      "non inflammatory acne white heads": "Non-inflammatory acne whiteheads",
    }[category] || category
  );
}

if (typeof module === "object" && module.exports) {
  module.exports = {
    formatCategoryName,
    formatModelConfidence,
    modelConfidenceDisplay,
  };
}
