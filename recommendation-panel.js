(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.DermaVisionRecommendationPanel = api;
})(typeof globalThis === "object" ? globalThis : this, function (root) {
  const CONCERNS = ["acne", "pigmentation", "redness", "wrinkles", "pores"];
  const CLASSIFIER_CATEGORIES = [
    "inflammatory_acne",
    "pigmentation",
    "pores",
    "redness",
    "wrinkles",
  ];
  const MIN_TREATMENT_CONFIDENCE = 0.4;
  const CONCERN_TITLES = {
    acne: "Acne-prone skin",
    pigmentation: "Dark spots and uneven tone",
    redness: "Redness or irritation",
    wrinkles: "Fine lines",
    pores: "Visible pores",
  };
  const UNCERTAIN_CLASSIFICATION =
    "Image-category scores do not select a concern. Choose a tab for general skincare guidance.";
  const CATEGORY_TO_CONCERN = {
    "inflammatory acne": "acne",
    "non inflammatory acne black heads": "acne",
    "non inflammatory acne white heads": "acne",
    acne: "acne",
    pigmentation: "pigmentation",
    "dark spots": "pigmentation",
    redness: "redness",
    pores: "pores",
    wrinkles: "wrinkles",
  };
  const MORNING_ROUTINE = [
    "Rinse or use a gentle cleanser; avoid scrubbing.",
    "Moisturize as tolerated, then apply broad-spectrum SPF 30+ sunscreen. Reapply as directed outdoors.",
  ];
  const INDIA_CONTEXT = [
    "In hot, humid weather, gently cleanse after heavy sweating. Repeated washing and scrubbing can irritate skin.",
    "A lightweight, fragrance-free or non-comedogenic moisturizer may feel more comfortable in humidity; choose by skin response, not a premium brand.",
    "Compare ingredient labels and start with one affordable product. Sunscreen, gentle cleansing, and moisturizer are enough to begin.",
  ];
  const GENERAL_GUIDANCE = {
    acne: {
      summary:
        "Acne can involve clogged pores and inflammation. These general steps do not confirm that a particular person has acne.",
      help: [
        "Wash gently and avoid picking, harsh scrubs, or frequent cleansing.",
        "Over-the-counter benzoyl peroxide may help some acne; salicylic acid can help unclog pores. Choose one to start, follow its label, and expect possible dryness or irritation. Benzoyl peroxide can bleach fabric.",
        "Use a simple moisturizer and sunscreen. More products are not automatically better.",
      ],
      evening:
        "If appropriate, try one product containing benzoyl peroxide or salicylic acid, not both at first. Start gradually according to its label and stop if significant irritation develops.",
      traditional:
        "Neem and aloe are sometimes used in home skincare, but evidence that they treat acne is limited. They can still cause irritation or allergy; they are optional and not a substitute for established care.",
      homeCare: [
        "After sweating in hot or humid weather, rinse or gently cleanse once; pat dry instead of scrubbing.",
        "A clean, cool damp cloth may soothe a tender spot for a few minutes. It does not treat acne; do not squeeze or pick lesions.",
        "Use a simple moisturizer and sunscreen that suit your skin. Change pillowcases regularly if they become oily or sweaty.",
      ],
      sources: [
        {
          title: "AAD: Acne skin-care tips",
          description: "Gentle cleansing and everyday acne-care habits.",
          url: "https://www.aad.org/public/diseases/acne/skin-care/tips",
        },
        {
          title: "NHS: Acne",
          description: "Common treatments and when to seek care.",
          url: "https://www.nhs.uk/conditions/acne/",
        },
        {
          title: "AAD: Acne diagnosis and treatment",
          description: "An overview of evidence-informed acne treatments.",
          url: "https://www.aad.org/public/diseases/acne/derm-treat/treat",
        },
      ],
    },
    pigmentation: {
      summary:
        "Dark marks can have different causes and may take time to fade. A photo or classifier score cannot identify their cause.",
      help: [
        "Daily sun protection helps limit further darkening. Use shade and a hat as well as broad-spectrum sunscreen.",
        "Some people consider products with azelaic acid or niacinamide for uneven tone. Benefits vary; introduce one product gradually and avoid harsh bleaching mixtures.",
        "Tinted sunscreen containing iron oxides may add protection from visible light for some types of pigmentation.",
      ],
      evening:
        "If suitable for you, choose one gentle product with azelaic acid or niacinamide and introduce it slowly. Avoid starting several brightening products together.",
      traditional:
        "Turmeric and sandalwood appear in some traditional routines, but they are not proven to erase dark spots. They may stain, irritate, or trigger allergy; use is optional.",
      homeCare: [
        "Use shade, a hat, or a scarf when outdoors, and apply broad-spectrum sunscreen as directed to help prevent further darkening.",
        "Keep the routine gentle and moisturized while marks settle; avoid rubbing or trying to scrub pigment away.",
        "Do not apply lemon, lime, toothpaste, baking soda, or concentrated spice pastes to dark marks; they can irritate skin and may worsen discoloration.",
      ],
      sources: [
        {
          title: "AAD: How to fade dark spots",
          description:
            "Sun protection and evidence-informed care for dark marks.",
          url: "https://www.aad.org/public/everyday-care/skin-care-secrets/routine/fade-dark-spots",
        },
        {
          title: "NHS: Sunscreen and sun safety",
          description: "Practical sun-protection guidance.",
          url: "https://www.nhs.uk/live-well/seasonal-health/sunscreen-and-sun-safety/",
        },
      ],
    },
    redness: {
      summary:
        "Redness has many possible causes. This guidance does not identify its cause or diagnose rosacea or any other condition.",
      help: [
        "Keep the routine simple: a mild cleanser, a fragrance-free moisturizer, and sun protection.",
        "Avoid rubbing and products that sting. Note possible personal triggers without assuming one cause.",
        "Pause new actives while skin is irritated. A clinician can help with persistent or painful redness.",
      ],
      evening:
        "A concern-specific active is not necessary to start. Prioritize gentle cleansing and moisturizer; ask a dermatologist before treating persistent redness with medicated products.",
      traditional:
        "Aloe or rose water may feel comfortable to some people, but evidence for treating redness is limited. Fragrance and plant ingredients can irritate or cause allergy.",
      homeCare: [
        "Try a clean, cool (not icy) damp cloth briefly for comfort, then pat the skin dry.",
        "Pause products that sting and use a bland, fragrance-free moisturizer if tolerated.",
        "Avoid hot water, vigorous rubbing, and kitchen-ingredient masks; persistent, painful, or worsening redness needs clinical assessment.",
      ],
      sources: [
        {
          title: "AAD: Rosacea skin-care tips",
          description:
            "Gentle skin-care practices; not a way to self-diagnose redness.",
          url: "https://www.aad.org/public/diseases/rosacea/triggers/tips",
        },
        {
          title: "NHS: Rosacea",
          description: "Symptoms and advice on medical assessment.",
          url: "https://www.nhs.uk/conditions/rosacea/",
        },
      ],
    },
    wrinkles: {
      summary:
        "Fine lines are a normal part of skin change. Moisturizer can temporarily soften their appearance, but skincare cannot reverse all skin changes.",
      help: [
        "Broad-spectrum sunscreen, shade, and a hat help protect skin from the sun.",
        "A plain moisturizer can make dry skin feel more comfortable and fine lines look temporarily softer.",
        "You do not need a complex anti-aging routine. Avoid products that sting or promise guaranteed results.",
      ],
      evening:
        "A gentle cleanser and moisturizer are enough to begin. A concern-specific active is optional, not required; ask a dermatologist if you are considering a product that causes irritation or if you have a skin condition.",
      traditional:
        "Aloe or other familiar plant ingredients may be used as optional moisturizers if tolerated, but they are not proven to remove wrinkles and may cause allergy.",
      homeCare: [
        "Use shade, a hat or scarf, and broad-spectrum sunscreen as directed; sun protection is the most useful at-home step for limiting further sun-related skin changes.",
        "A plain moisturizer can ease dryness and temporarily soften the look of fine lines.",
        "Avoid harsh scrubs and homemade lemon or spice mixtures; irritation does not improve wrinkles.",
      ],
      sources: [
        {
          title: "AAD: Wrinkle remedies",
          description: "What common skin-care products can and cannot do.",
          url: "https://www.aad.org/public/everyday-care/skin-care-secrets/anti-aging/wrinkle-remedies",
        },
        {
          title: "NHS: Sunscreen and sun safety",
          description: "Everyday sun protection guidance.",
          url: "https://www.nhs.uk/live-well/seasonal-health/sunscreen-and-sun-safety/",
        },
      ],
    },
    pores: {
      summary:
        "Pores are normal openings in the skin. Their appearance can vary, but pores cannot be permanently closed, eliminated, or shrunk.",
      help: [
        "Gentle cleansing and non-comedogenic products may help reduce the look of oil or buildup without scrubbing.",
        "A product with salicylic acid may help some people with clogged pores; it can irritate, so introduce it gradually.",
        "Moisturizer and sunscreen support a basic routine. Avoid products promising to permanently shrink pores.",
      ],
      evening:
        "If appropriate, try one product with salicylic acid for clogged pores, following its label and starting gradually. It is optional; moisturizer alone is a reasonable start.",
      traditional:
        "Multani Mitti may temporarily absorb surface oil, but it does not permanently tighten or shrink pores and can dry or irritate skin. It is optional, not necessary.",
      homeCare: [
        "Wash gently after heavy sweating and avoid scrubbing, pore strips, or squeezing pores.",
        "A lightweight moisturizer labelled non-comedogenic may feel more comfortable in humid weather.",
        "Avoid lemon, toothpaste, baking soda, and drying clay masks if they leave skin tight or irritated; pores cannot be permanently closed.",
      ],
      sources: [
        {
          title: "AAD: Care for large facial pores",
          description:
            "Gentle care and realistic expectations for pore appearance.",
          url: "https://www.aad.org/public/everyday-care/skin-care-secrets/face/treat-large-pores",
        },
        {
          title: "AAD: Acne skin-care tips",
          description: "Non-comedogenic products and gentle cleansing.",
          url: "https://www.aad.org/public/diseases/acne/skin-care/tips",
        },
      ],
    },
  };

  function configuredConfidenceMinimum() {
    const configured = Number(root.DERMAVISION_TREATMENT_MIN_CONFIDENCE);
    return Number.isFinite(configured) && configured >= 0 && configured <= 1
      ? configured
      : MIN_TREATMENT_CONFIDENCE;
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

  function normalizeCategory(category) {
    return String(category || "")
      .trim()
      .toLowerCase()
      .replace(/[_-]+/g, " ")
      .replace(/\s+/g, " ");
  }

  function mapCategoryToConcern(category) {
    return CATEGORY_TO_CONCERN[normalizeCategory(category)] || null;
  }

  function getHighestConfidenceSelection(predictions) {
    if (!Array.isArray(predictions)) return null;
    const valid = predictions.filter(
      (row) =>
        row &&
        typeof row.category === "string" &&
        Number.isFinite(row.probability) &&
        row.probability >= 0 &&
        row.probability <= 1,
    );
    if (!valid.length) return null;
    const prediction = valid.reduce((best, row) =>
      row.probability > best.probability ? row : best,
    );
    return {
      category: prediction.category,
      probability: prediction.probability,
      concern: mapCategoryToConcern(prediction.category),
    };
  }

  function getHighestConfidenceClassSelection(
    classScores,
    minimum = MIN_TREATMENT_CONFIDENCE,
  ) {
    if (
      !classScores ||
      typeof classScores !== "object" ||
      Array.isArray(classScores)
    )
      return null;
    const names = Object.keys(classScores);
    if (
      names.length !== CLASSIFIER_CATEGORIES.length ||
      CLASSIFIER_CATEGORIES.some(
        (name) => !Object.prototype.hasOwnProperty.call(classScores, name),
      )
    )
      return null;
    const values = CLASSIFIER_CATEGORIES.map(
      (category) => classScores[category],
    );
    if (
      values.some(
        (score) =>
          typeof score !== "number" ||
          !Number.isFinite(score) ||
          score < 0 ||
          score > 1,
      ) ||
      Math.abs(values.reduce((sum, score) => sum + score, 0) - 1) > 1e-3
    )
      return null;
    const category = CLASSIFIER_CATEGORIES.reduce(
      (best, name) => (classScores[name] > classScores[best] ? name : best),
      CLASSIFIER_CATEGORIES[0],
    );
    const probability = classScores[category];
    return {
      category,
      probability,
      concern: mapCategoryToConcern(category),
      uncertain: probability < minimum,
    };
  }

  function renderRoutine(title, icon, steps, className) {
    const items = steps.map((step) => `<li>${escapeHtml(step)}</li>`).join("");
    return `<section class="guidance-routine guidance-routine-${className}"><h4><svg viewBox="0 0 24 24" aria-hidden="true">${icon}</svg>${title}</h4><ol>${items}</ol></section>`;
  }

  function renderDisclosure(id, title, content, icon) {
    return `<section class="guidance-disclosure"><h4><button type="button" class="guidance-disclosure-trigger" data-guidance-disclosure aria-expanded="false" aria-controls="${id}"><span class="guidance-disclosure-title"><svg viewBox="0 0 24 24" aria-hidden="true">${icon}</svg>${title}</span><svg class="guidance-disclosure-chevron" viewBox="0 0 24 24" aria-hidden="true"><path d="m7 10 5 5 5-5"/></svg></button></h4><div class="guidance-disclosure-panel" id="${id}" hidden><div class="guidance-disclosure-panel-inner">${content}</div></div></section>`;
  }

  const SUN_ICON =
    '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/>';
  const MOON_ICON =
    '<path d="M20.2 15.2A8.5 8.5 0 0 1 8.8 3.8 8.5 8.5 0 1 0 20.2 15.2Z"/><path d="M16 4v4m-2-2h4"/>';
  const SPARKLE_ICON =
    '<path d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7L12 3Z"/><path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z"/>';
  const CONTEXT_ICON =
    '<path d="M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20Z"/><path d="M2 12h20M12 2a15 15 0 0 1 0 20M12 2a15 15 0 0 0 0 20"/>';
  const LEAF_ICON =
    '<path d="M20 4c-8 0-14 3-14 10a6 6 0 0 0 6 6c7 0 10-6 8-16Z"/><path d="M4 21c3-5 7-8 12-11"/>';
  const SHIELD_ICON =
    '<path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z"/><path d="m9 12 2 2 4-4"/>';

  function renderGeneralGuidance(concern) {
    const item = GENERAL_GUIDANCE[concern];
    const evening = item
      ? [
          "Cleanse gently, especially after the day or heavy sweating.",
          item.evening,
          "Finish with moisturizer; skip any product that irritates your skin.",
        ]
      : [
          "Cleanse gently, especially after the day or heavy sweating.",
          "Finish with moisturizer; skip any product that irritates your skin.",
        ];
    const routines = `<div class="guidance-routine-grid">${renderRoutine("Morning", SUN_ICON, MORNING_ROUTINE, "morning")}${renderRoutine("Evening", MOON_ICON, evening, "evening")}</div>`;
    if (!item) return routines;

    const nutritionInsight =
      root.DermaVisionNutritionInsights?.renderCompactConcernInsight?.(
        concern,
      ) || "";
    const list = (items, className = "") =>
      `<ul${className ? ` class="${className}"` : ""}>${items
        .map((text) => `<li>${escapeHtml(text)}</li>`)
        .join("")}</ul>`;
    const sources = item.sources
      .map(
        (source) =>
          `<li><a href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer"><span class="guidance-source-copy"><strong>${escapeHtml(source.title)}</strong><span>${escapeHtml(source.description)}</span></span><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 4h6v6m0-6-9 9"/><path d="M18 13v6a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h6"/></svg></a></li>`,
      )
      .join("");
    const disclosures = [
      renderDisclosure(
        `guidance-help-${concern}`,
        "What may help",
        `<p>${escapeHtml(item.summary)}</p>${list(item.help)}`,
        SPARKLE_ICON,
      ),
      renderDisclosure(
        `guidance-context-${concern}`,
        "Indian skincare context",
        list(INDIA_CONTEXT),
        CONTEXT_ICON,
      ),
      renderDisclosure(
        `guidance-home-care-${concern}`,
        "Simple at-home care",
        `<p>General information only: low-risk comfort and routine ideas, not homemade treatments or cures. Natural or kitchen ingredients can irritate skin and cause allergy.</p>${list(item.homeCare)}`,
        LEAF_ICON,
      ),
      renderDisclosure(
        `guidance-traditional-${concern}`,
        "Optional traditional context",
        `<p class="guidance-tradition">${escapeHtml(item.traditional)}</p>`,
        LEAF_ICON,
      ),
      renderDisclosure(
        `guidance-safety-${concern}`,
        "Safety and sources",
        `<p>Patch test new products as directed and introduce one active at a time. Avoid starting several actives together. Natural ingredients can still irritate or cause allergy. Avoid lemon juice, abrasive scrubs, undiluted essential oils, and ice directly on skin. Do not self-treat with oral herbal formulations or supplements. Seek a dermatologist for severe or painful acne, scarring, persistent irritation, or concerns that do not improve.</p><ul class="guidance-sources">${sources}</ul>`,
        SHIELD_ICON,
      ),
    ].join("");

    return `<div class="guidance-content"><header class="guidance-focus"><span>Selected concern</span><h4>${escapeHtml(CONCERN_TITLES[concern])}</h4><p>${escapeHtml(item.summary)}</p></header>${routines}${nutritionInsight}<p class="guidance-safety-note">Image-classifier results are not a diagnosis.</p><details class="guidance-more"><summary>Evidence, safety and additional context</summary><div class="guidance-disclosures">${disclosures}</div></details></div>`;
  }

  function initialize(rootElement) {
    const rootNode = rootElement || document;
    const status = rootNode.querySelector("[data-recommendation-status]");
    const buttons = [
      ...rootNode.querySelectorAll("[data-recommendation-concern]"),
    ];
    const results = rootNode.querySelector("[data-recommendation-results]");
    const classifierSummary = rootNode.querySelector(
      "[data-classification-selection]",
    );
    const guidance = rootNode.querySelector("[data-general-guidance]");
    let classifierSelection = null;
    let manualConcern = null;

    function updateClassifierSummary(selectedConcern = null) {
      if (!classifierSummary) return;
      if (!classifierSelection) {
        classifierSummary.textContent = manualConcern
          ? `No classifier category is available. Manually selected guidance: ${manualConcern}.`
          : "No classifier category is available. Choose a concern for general guidance.";
        return;
      }
      const confidence = `${Math.round(classifierSelection.probability * 100)}%`;
      const activeConcern = manualConcern || selectedConcern;
      const selected = activeConcern
        ? ` · Guidance selected: ${CONCERNS.includes(activeConcern) ? activeConcern : "none"}`
        : "";
      classifierSummary.textContent = `Predicted folder category: ${classifierSelection.category} · Uncalibrated score: ${confidence}; not a diagnosis, condition-presence estimate, severity, or skin coverage${selected}`;
    }

    function selectConcern(concern, { manual = true } = {}) {
      if (!CONCERNS.includes(concern)) return null;
      if (manual) manualConcern = concern;
      if (guidance) guidance.innerHTML = renderGeneralGuidance(concern);
      if (guidance) wireDisclosures();
      if (status) {
        status.dataset.state = "ready";
        status.textContent = `General ${concern} skincare guidance. This is not medical advice.`;
      }
      updateClassifierSummary(concern);
      buttons.forEach((button, index) => {
        const selected = button.dataset.recommendationConcern === concern;
        button.setAttribute("aria-selected", String(selected));
        button.tabIndex = selected ? 0 : -1;
        if (selected && guidance) {
          const tab = button.id;
          if (tab && guidance.id)
            guidance.setAttribute?.("aria-labelledby", tab);
        }
      });
      return concern;
    }

    function selectFromPredictions(predictions) {
      classifierSelection = getHighestConfidenceSelection(predictions);
      updateClassifierSummary(manualConcern);
      return classifierSelection;
    }

    function selectFromClassScores(classScores) {
      classifierSelection = getHighestConfidenceClassSelection(
        classScores,
        configuredConfidenceMinimum(),
      );
      if (
        !classifierSelection ||
        classifierSelection.uncertain ||
        !classifierSelection.concern
      ) {
        classifierSelection = null;
        if (guidance && !manualConcern)
          guidance.innerHTML = renderGeneralGuidance(null);
        if (status && !manualConcern) {
          status.dataset.state = "uncertain";
          status.textContent = UNCERTAIN_CLASSIFICATION;
        }
        updateClassifierSummary(manualConcern);
        return null;
      }
      if (status && !manualConcern) {
        status.dataset.state = "ready";
        status.textContent = UNCERTAIN_CLASSIFICATION;
      }
      updateClassifierSummary(manualConcern);
      return classifierSelection;
    }

    function wireDisclosures() {
      (
        guidance?.querySelectorAll?.("[data-guidance-disclosure]") || []
      ).forEach((button) => {
        button.addEventListener("click", () => {
          const panel = guidance.querySelector(
            `#${button.getAttribute("aria-controls")}`,
          );
          if (!panel) return;
          const expanded = button.getAttribute("aria-expanded") !== "true";
          button.setAttribute("aria-expanded", String(expanded));
          if (expanded) {
            panel.hidden = false;
            requestAnimationFrame(() => {
              if (button.getAttribute("aria-expanded") === "true")
                panel.classList.add("is-open");
            });
          } else {
            const wasOpen = panel.classList.contains("is-open");
            panel.classList.remove("is-open");
            const reducedMotion =
              root.matchMedia?.("(prefers-reduced-motion: reduce)").matches ||
              false;
            if (!wasOpen || reducedMotion) {
              panel.hidden = true;
            } else {
              setTimeout(() => {
                if (button.getAttribute("aria-expanded") === "false")
                  panel.hidden = true;
              }, 230);
            }
          }
        });
      });
    }

    buttons.forEach((button, index) => {
      button.tabIndex = index === 0 ? 0 : -1;
      button.setAttribute("aria-selected", "false");
      button.addEventListener("click", () => {
        selectConcern(button.dataset.recommendationConcern);
      });
      button.addEventListener("keydown", (event) => {
        let nextIndex = index;
        if (event.key === "ArrowRight" || event.key === "ArrowDown")
          nextIndex = (index + 1) % buttons.length;
        else if (event.key === "ArrowLeft" || event.key === "ArrowUp")
          nextIndex = (index - 1 + buttons.length) % buttons.length;
        else if (event.key === "Home") nextIndex = 0;
        else if (event.key === "End") nextIndex = buttons.length - 1;
        else return;
        event.preventDefault();
        buttons[nextIndex].focus?.();
        selectConcern(buttons[nextIndex].dataset.recommendationConcern);
      });
    });

    if (guidance) {
      guidance.innerHTML = renderGeneralGuidance(null);
    }
    function clearSelection() {
      classifierSelection = null;
      manualConcern = null;
      if (guidance) guidance.innerHTML = renderGeneralGuidance(null);
      if (status) {
        status.dataset.state = "ready";
        status.textContent =
          "Choose a concern to view general skincare guidance.";
      }
      if (results) results.innerHTML = "";
      updateClassifierSummary();
      guidance?.removeAttribute?.("aria-labelledby");
      guidance?.setAttribute?.("aria-label", "General skincare routines");
      buttons.forEach((button, index) => {
        button.setAttribute("aria-selected", "false");
        button.tabIndex = index === 0 ? 0 : -1;
      });
    }

    return {
      selectConcern,
      selectFromPredictions,
      selectFromClassScores,
      clearSelection,
    };
  }

  return {
    CLASSIFIER_CATEGORIES,
    CONCERNS,
    MIN_TREATMENT_CONFIDENCE,
    UNCERTAIN_CLASSIFICATION,
    configuredConfidenceMinimum,
    getHighestConfidenceClassSelection,
    getHighestConfidenceSelection,
    initialize,
    mapCategoryToConcern,
    renderGeneralGuidance,
  };
});
