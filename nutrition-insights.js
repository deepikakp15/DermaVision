(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else {
    root.DermaVisionNutritionInsights = api;
    api.initialize(root.document);
  }
})(typeof globalThis === "object" ? globalThis : this, function () {
  const CLASS_SCORE_KEYS = [
    "inflammatory_acne",
    "pigmentation",
    "pores",
    "redness",
    "wrinkles",
  ];
  const CLASS_TO_CONCERN = {
    inflammatory_acne: "acne",
    pigmentation: "pigmentation",
    pores: "pores",
    redness: "redness",
    wrinkles: "wrinkles",
  };
  const LABEL_TO_CONCERN = {
    acne: "acne",
    "inflammatory acne": "acne",
    "non inflammatory acne black heads": "acne",
    "non inflammatory acne white heads": "acne",
    pigmentation: "pigmentation",
    "dark spots": "pigmentation",
    redness: "redness",
    pores: "pores",
    wrinkles: "wrinkles",
  };
  const NUTRITION_SUMMARIES = {
    acne: "Diet evidence is mixed; a lower-glycemic pattern may help some people.",
    pigmentation: "No food is established as a treatment for dark spots.",
    redness: "No specific nutrition link is established for redness.",
    pores: "No specific nutrition link is established for pore appearance.",
    wrinkles:
      "A varied diet supports general health; food is not established to reverse fine lines.",
  };
  const CONCERNS = {
    acne: {
      title: "Acne / inflammatory acne",
      modern:
        "Acne involves clogged follicles; sebum, hormonal influences, and inflammation can contribute. A photo cannot establish an individual's cause.",
      nutrition:
        "Small studies suggest lower-glycemic eating patterns may help some people, but findings are mixed. Observational studies suggest a possible cow's-milk association; this does not prove cause or justify blanket food bans.",
      nutritionDetail:
        "Zinc and vitamin A have normal physiological roles, but acne does not show that either is deficient. This image cannot assess nutrient status. No supplements are recommended as routine acne treatment here.",
      foods:
        "Dal, beans, eggs, dairy or alternatives, nuts and seeds, vegetables, and whole grains as part of a varied diet.",
      nutrients: [
        {
          name: "Zinc",
          role: "Supports normal immune function and wound healing.",
          foods: "Beans, lentils, nuts, seeds, whole grains, eggs, dairy, and meat.",
          evidence:
            "An acne image score does not show that either is deficient: zinc and vitamin A status cannot be assessed from a photo. Evidence linking diet and acne is limited; do not start supplements based on a photo.",
          sourceIndex: 1,
        },
        {
          name: "Vitamin A",
          role: "Supports normal vision, immune function, and cell growth.",
          foods: "Carrots, pumpkin, leafy greens, eggs, dairy, and fish.",
          evidence:
            "Acne does not show that vitamin A is low. High-dose supplements can be harmful and are not recommended from image results.",
          sourceIndex: 2,
        },
      ],
      ayurveda:
        "Yauvanapidika is a traditional description of acne-like facial eruptions. One Ayurvedic article discusses Kapha, Vata, and Rakta Dhatu in that framework. These are Ayurvedic concepts, not established biomedical causes or nutrient deficiencies; this is not a dosha assessment.",
      nutritionSources: [
        {
          title: "AAD: Can the right diet get rid of acne?",
          description:
            "Small studies and observational dairy findings; the evidence is not conclusive.",
          url: "https://www.aad.org/public/diseases/acne/causes/diet",
        },
        {
          title: "NIH ODS: Zinc",
          description:
            "General zinc functions, food sources, and assessment limitations.",
          url: "https://ods.od.nih.gov/factsheets/Zinc-HealthProfessional/",
        },
        {
          title: "NIH ODS: Vitamin A",
          description:
            "General roles and the risks of excessive preformed vitamin A.",
          url: "https://ods.od.nih.gov/factsheets/VitaminA-HealthProfessional/",
        },
      ],
      modernSources: [
        {
          title: "AAD: What causes acne?",
          description: "Dermatology overview of acne causes.",
          url: "https://www.aad.org/public/diseases/acne/causes",
        },
      ],
      ayurvedaSources: [
        {
          title: "Ayu (2013): Yauvanapidika (acne)",
          description:
            "Peer-reviewed clinical article citing Sushruta Samhita; linked here for terminology and traditional concepts only, not treatment advice.",
          url: "https://europepmc.org/article/PMC/3821246",
        },
      ],
    },
    pigmentation: {
      title: "Pigmentation / dark spots",
      modern:
        "Sun exposure and post-inflammatory pigmentation are possible contributors to dark spots; other causes exist and a photo cannot identify which applies.",
      nutrition:
        "Vitamin C has normal physiological roles, including collagen synthesis. Dark spots do not indicate low vitamin C or another deficiency, and food cannot be claimed to remove pigmentation.",
      nutritionDetail:
        "This is general nutrition context, not a way to assess nutrient status. No food or supplement is presented as a pigmentation treatment.",
      foods:
        "Guava, citrus fruits, tomatoes, vegetables, legumes, and other varied foods.",
      nutrients: [
        {
          name: "Vitamin C",
          role: "Supports collagen formation and normal antioxidant function.",
          foods: "Guava, citrus fruits, tomatoes, peppers, and other vegetables.",
          evidence:
            "Dark spots do not indicate low vitamin C. Food is not established as a treatment for pigmentation.",
          sourceIndex: 0,
        },
      ],
      ayurveda:
        "No verified direct classical equivalent for modern hyperpigmentation was established for this insight. No dosha or cause is inferred from the image.",
      nutritionSources: [
        {
          title: "NIH ODS: Vitamin C",
          description:
            "General physiological roles and food sources of vitamin C.",
          url: "https://ods.od.nih.gov/factsheets/VitaminC-HealthProfessional/",
        },
        {
          title: "NHS: Vitamin C",
          description:
            "General vitamin C information and familiar food sources.",
          url: "https://www.nhs.uk/conditions/vitamins-and-minerals/vitamin-c/",
        },
      ],
      modernSources: [
        {
          title: "AAD: How to fade dark spots",
          description:
            "Sun exposure, post-inflammatory pigmentation, and other possible causes.",
          url: "https://www.aad.org/public/everyday-care/skin-care-secrets/routine/fade-dark-spots",
        },
      ],
      ayurvedaSources: [],
    },
    redness: {
      title: "Redness / inflammatory appearance",
      modern:
        "Redness can reflect irritation or an inflammatory skin condition, and these conditions have different causes. An image cannot diagnose the cause.",
      nutrition:
        "No specific nutrient relationship is established here for generic redness. A face photo cannot show iron, vitamin, or other nutrient deficiency.",
      nutritionDetail:
        "Nutrients are not suggested as a way to treat unexplained redness. Persistent, painful, or worsening symptoms need professional assessment.",
      foods:
        "No concern-specific food is needed. Choose a varied mix of familiar foods that fits your usual meals.",
      nutrients: [],
      ayurveda:
        "No verified direct Ayurvedic description maps this generic image appearance to an inflammatory cause. No Pitta, dosha, or deficiency diagnosis is inferred.",
      nutritionSources: [
        {
          title: "NHS: Vitamins and minerals",
          description:
            "General information on nutrient roles and food sources, not redness diagnosis.",
          url: "https://www.nhs.uk/conditions/vitamins-and-minerals/",
        },
      ],
      modernSources: [
        {
          title: "AAD: Rosacea overview",
          description:
            "Redness can have different causes and needs clinical assessment.",
          url: "https://www.aad.org/public/diseases/rosacea/what-is/overview",
        },
        {
          title: "NHS: Rosacea",
          description: "Symptoms and when to seek medical advice.",
          url: "https://www.nhs.uk/conditions/rosacea/",
        },
      ],
      ayurvedaSources: [],
    },
    pores: {
      title: "Visible pores",
      modern:
        "Visible pore size is influenced by follicle openings, oil production, and individual skin characteristics. A photo cannot establish a nutritional cause.",
      nutrition:
        "No specific nutrient deficiency can be inferred from visible pores. Foods or supplements are not shown to close or shrink pores.",
      nutritionDetail:
        "Pore appearance is a skin feature, not a nutritional measurement. No diet or supplement recommendation is made for it.",
      foods:
        "No pore-specific foods are needed. If useful, include a variety of pulses, vegetables, fruits, whole grains, and protein foods.",
      nutrients: [],
      ayurveda:
        "No verified direct Ayurvedic equivalent for visible pore size was established. No dosha or deficiency mapping is made.",
      nutritionSources: [
        {
          title: "WHO: Healthy diet",
          description:
            "General guidance on variety and balanced eating; not a pore treatment.",
          url: "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
        },
      ],
      modernSources: [
        {
          title: "AAD: What can treat large facial pores?",
          description:
            "Oil, clogged pores, and individual skin characteristics can affect appearance.",
          url: "https://www.aad.org/public/everyday-care/skin-care-secrets/face/treat-large-pores",
        },
      ],
      ayurvedaSources: [],
    },
    wrinkles: {
      title: "Wrinkles / fine lines",
      modern:
        "Ageing and sun exposure can contribute to fine lines and changes in skin structure. A photo cannot identify a nutritional cause.",
      nutrition:
        "Adequate protein and overall nutrition support normal body function. Wrinkles do not prove collagen, protein, vitamin, or mineral deficiency; foods cannot be promised to reverse them.",
      nutritionDetail:
        "Collagen-related nutrients have normal roles, but visible lines are not a test of collagen status. No supplement or high-dose vitamin is recommended here.",
      foods:
        "Pulses, beans, dairy or alternatives, eggs, fish, nuts, seeds, and varied vegetables as part of ordinary meals.",
      nutrients: [
        {
          name: "Protein",
          role: "Provides amino acids needed for normal tissue maintenance.",
          foods: "Beans, lentils, eggs, dairy, fish, nuts, and seeds.",
          evidence:
            "Fine lines do not prove protein deficiency or predict skin response to extra protein.",
          sourceIndex: 0,
        },
        {
          name: "Vitamin C",
          role: "Has a normal role in collagen biosynthesis.",
          foods: "Guava, citrus fruits, tomatoes, peppers, and other vegetables.",
          evidence:
            "This general role does not make vitamin C a wrinkle treatment; a photo cannot assess vitamin status.",
          sourceIndex: 1,
        },
      ],
      ayurveda:
        "Jara is a broad traditional Ayurvedic concept of ageing. It is not a diagnosis of visible fine lines, a proven biomedical cause, or evidence of a dosha imbalance.",
      nutritionSources: [
        {
          title: "WHO: Healthy diet",
          description:
            "General information on varied foods and overall nutrition.",
          url: "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
        },
        {
          title: "NIH ODS: Vitamin C",
          description:
            "Vitamin C's physiological role in collagen biosynthesis; not a wrinkle treatment.",
          url: "https://ods.od.nih.gov/factsheets/VitaminC-HealthProfessional/",
        },
      ],
      modernSources: [
        {
          title: "AAD: Wrinkle remedies",
          description:
            "Sun protection and realistic expectations for skin-care products.",
          url: "https://www.aad.org/public/everyday-care/skin-care-secrets/anti-aging/wrinkle-remedies",
        },
      ],
      ayurvedaSources: [
        {
          title: "A review on the concept of aging in Ayurveda literature",
          description:
            "Scholarly review describing Jara as a traditional broad concept of ageing.",
          url: "https://europepmc.org/article/MED/34015865",
        },
      ],
    },
  };

  function mapCategoryToConcern(label) {
    return (
      LABEL_TO_CONCERN[
        String(label || "")
          .trim()
          .toLowerCase()
          .replace(/[_-]+/g, " ")
          .replace(/\s+/g, " ")
      ] || null
    );
  }

  function getTopFiveCategory(scores) {
    if (!scores || typeof scores !== "object" || Array.isArray(scores))
      return null;
    const keys = Object.keys(scores);
    if (
      keys.length !== CLASS_SCORE_KEYS.length ||
      CLASS_SCORE_KEYS.some(
        (key) => !Object.prototype.hasOwnProperty.call(scores, key),
      )
    )
      return null;
    const values = CLASS_SCORE_KEYS.map((key) => scores[key]);
    if (
      values.some(
        (value) =>
          typeof value !== "number" ||
          !Number.isFinite(value) ||
          value < 0 ||
          value > 1,
      ) ||
      Math.abs(values.reduce((sum, value) => sum + value, 0) - 1) > 1e-3
    )
      return null;

    const topKey = CLASS_SCORE_KEYS.reduce((best, key) =>
      scores[key] > scores[best] ? key : best,
    );
    return { concern: CLASS_TO_CONCERN[topKey], source: "ranking" };
  }

  function selectConcernFromAnalysis(result) {
    const classification = result?.five_category_classification;
    if (classification?.available === true) {
      const ranked = getTopFiveCategory(classification.class_scores);
      if (ranked) return ranked;
    }

    const labels = [];
    if (classification?.available !== false)
      labels.push(classification?.predicted_category);
    labels.push(result?.predicted_category);
    for (const label of labels) {
      const concern = mapCategoryToConcern(label);
      if (concern) return { concern, source: "label" };
    }
    const highestRelevantPrediction = (Array.isArray(result?.predictions)
      ? result.predictions
      : []
    )
      .filter(
        (prediction) =>
          Number.isFinite(prediction?.probability) &&
          prediction.probability >= 0 &&
          prediction.probability <= 1 &&
          mapCategoryToConcern(prediction.category),
      )
      .reduce(
        (best, prediction) =>
          !best || prediction.probability > best.probability
            ? {
                concern: mapCategoryToConcern(prediction.category),
                probability: prediction.probability,
              }
            : best,
        null,
      );
    return highestRelevantPrediction
      ? { concern: highestRelevantPrediction.concern, source: "ranking" }
      : null;
  }

  function escapeHtml(value) {
    return String(value ?? "").replace(
      /[&<>"']/g,
      (character) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[character],
    );
  }

  function renderSources(sources) {
    if (!sources.length) return "";
    return `<ul class="nutrition-evidence-sources">${sources
      .map(
        (source) =>
          `<li><a href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer"><strong>${escapeHtml(source.title)}</strong><span>${escapeHtml(source.description)}</span></a></li>`,
      )
      .join("")}</ul>`;
  }

  function renderLearnMore(copy, sources) {
    if (!copy && !sources.length) return "";
    return `<details><summary>Learn more</summary><div class="nutrition-learn-more">${copy ? `<p>${escapeHtml(copy)}</p>` : ""}${renderSources(sources)}</div></details>`;
  }

  function renderConcernInsight(selection) {
    if (!selection) {
      return `<div class="nutrition-empty-state"><h3>No supported category to select</h3><p>The image result did not include a supported concern label. This photo cannot assess nutrient status, skin causes, or dosha imbalance.</p></div>`;
    }
    const insight = CONCERNS[selection.concern];
    if (!insight) return renderConcernInsight(null);
    const selectionNote =
      selection.source === "ranking"
        ? "Highest supported image category; not a diagnosis or severity estimate."
        : "Supported image category; not a diagnosis or severity estimate.";
    const nutrients = insight.nutrients.length
      ? insight.nutrients
          .map((nutrient) => {
            const source = insight.nutritionSources[nutrient.sourceIndex];
            const sourceLink = source
              ? `<a href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(source.title)}</a>`
              : "";
            return `<section class="nutrition-insight-card nutrition-nutrient-card"><span class="nutrition-card-icon" aria-hidden="true">✦</span><h4>${escapeHtml(nutrient.name)}</h4><p><strong>Role</strong>${escapeHtml(nutrient.role)}</p><p><strong>Food sources</strong>${escapeHtml(nutrient.foods)}</p><p class="nutrition-evidence-note"><strong>Evidence</strong>${escapeHtml(nutrient.evidence)}</p>${sourceLink ? `<p class="nutrition-source-link">${sourceLink}</p>` : ""}</section>`;
          })
          .join("")
      : `<section class="nutrition-insight-card nutrition-no-link-card"><span class="nutrition-card-icon" aria-hidden="true">i</span><h4>No specific nutrient link identified</h4><p>${escapeHtml(insight.nutrition)} Choose a varied diet for general health; this image cannot assess nutrient status.</p></section>`;

    const evidenceSource = insight.nutritionSources[0];
    const evidenceLink = evidenceSource
      ? ` <a href="${escapeHtml(evidenceSource.url)}" target="_blank" rel="noopener noreferrer">Source: ${escapeHtml(evidenceSource.title)}</a>`
      : "";
    const nutritionSummary =
      NUTRITION_SUMMARIES[selection.concern] ||
      "General nutrition information; no nutrient status can be inferred from this image.";
    return `<article class="nutrition-selected-insight"><header class="nutrition-selected-head"><div><span class="nutrition-category-kicker">Image category · general education</span><h3>${escapeHtml(insight.title)}</h3></div><p>${escapeHtml(selectionNote)} A photo cannot assess nutrient status.</p></header><p class="nutrition-evidence-summary"><strong>Nutrition note</strong>${escapeHtml(nutritionSummary)}${evidenceLink}</p><div class="nutrition-insight-grid nutrition-nutrient-grid">${nutrients}</div><details class="nutrition-more-context"><summary>More evidence and context</summary><div class="nutrition-context-grid"><section class="nutrition-insight-card nutrition-modern-card"><h4>Nutrition evidence</h4><p>${escapeHtml(insight.nutrition)}</p>${renderLearnMore("", insight.nutritionSources)}</section><section class="nutrition-insight-card nutrition-modern-card"><h4>Skin context</h4><p>${escapeHtml(insight.modern)}</p>${renderLearnMore("", insight.modernSources)}</section><section class="nutrition-insight-card nutrition-ayurveda-card"><h4>Traditional Ayurvedic interpretation · not biomedical evidence</h4><p>${escapeHtml(insight.ayurveda)}</p>${renderLearnMore("", insight.ayurvedaSources)}</section></div></details></article>`;
  }

  function renderCompactConcernInsight(concern) {
    const insight = CONCERNS[concern];
    if (!insight) return "";
    const source = insight.nutritionSources[0];
    const sourceLink = source
      ? `<a href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(source.title)}</a>`
      : "";
    return `<aside class="guidance-nutrition-card" aria-label="Nutrition insights"><div class="guidance-nutrition-heading"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 4c-8 0-14 3-14 10a6 6 0 0 0 6 6c7 0 10-6 8-16Z"/><path d="M4 21c3-5 7-8 12-11"/></svg><h4>Nutrition insights</h4></div><p>${escapeHtml(insight.nutrition)}</p><p class="guidance-nutrition-foods"><strong>Food examples:</strong> ${escapeHtml(insight.foods)}</p><p class="guidance-nutrition-note">A photo cannot assess nutrient status; no deficiency is implied.</p>${sourceLink ? `<p class="guidance-nutrition-source">${sourceLink}</p>` : ""}</aside>`;
  }

  function initialize(rootNode) {
    const scope = rootNode || document;
    const tabs = [...scope.querySelectorAll("[data-guidance-mode-tab]")];
    const panels = [...scope.querySelectorAll("[data-guidance-mode-panel]")];
    const insightContent = scope.querySelector(
      "[data-nutrition-insight-content]",
    );

    function selectMode(mode) {
      tabs.forEach((tab) => {
        const selected = tab.dataset.guidanceModeTab === mode;
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
      });
      panels.forEach((panel) => {
        const selected = panel.dataset.guidanceModePanel === mode;
        panel.hidden = !selected;
        panel.setAttribute("aria-hidden", String(!selected));
      });
    }

    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () =>
        selectMode(tab.dataset.guidanceModeTab),
      );
      tab.addEventListener("keydown", (event) => {
        let nextIndex = index;
        if (event.key === "ArrowRight" || event.key === "ArrowDown")
          nextIndex = (index + 1) % tabs.length;
        else if (event.key === "ArrowLeft" || event.key === "ArrowUp")
          nextIndex = (index - 1 + tabs.length) % tabs.length;
        else if (event.key === "Home") nextIndex = 0;
        else if (event.key === "End") nextIndex = tabs.length - 1;
        else return;
        event.preventDefault();
        tabs[nextIndex].focus();
        selectMode(tabs[nextIndex].dataset.guidanceModeTab);
      });
    });

    function updateFromAnalysis(result) {
      const selection = selectConcernFromAnalysis(result);
      if (insightContent)
        insightContent.innerHTML = renderConcernInsight(selection);
      return selection;
    }

    function clearInsight() {
      if (insightContent)
        insightContent.innerHTML =
          '<div class="nutrition-empty-state"><h3>Nutrition insights are ready after analysis</h3><p>Upload a photo and run image analysis to see general education linked to a supported result. A photo cannot determine nutrient status or diagnose a deficiency.</p></div>';
    }

    selectMode("treatment");
    clearInsight();
    return { clearInsight, selectMode, updateFromAnalysis };
  }

  return {
    getTopFiveCategory,
    initialize,
    mapCategoryToConcern,
    renderCompactConcernInsight,
    renderConcernInsight,
    selectConcernFromAnalysis,
  };
});
