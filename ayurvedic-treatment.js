(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  root.DermaVisionAyurvedicTreatment = api;
})(typeof globalThis === "object" ? globalThis : this, function (root) {
  const evidenceLibrary = [
    {
      id: "aloe",
      names: "Aloe vera / Ghritkumari",
      concerns: ["acne", "redness"],
      icon: "◒",
      traditional:
        "Traditionally applied as a cooling, soothing skin preparation.",
      research:
        "A randomized trial investigated 50% Aloe vera gel plus 0.05% tretinoin versus tretinoin plus vehicle for mild to moderate acne. The combination reduced lesion scores and some irritation; this does not establish that aloe alone treats acne.",
      status: "Clinical study of a specific combination",
      limitations:
        "Evidence was for an Aloe vera and tretinoin combination, not homemade aloe gel alone. Fresh or fragranced preparations may irritate or sensitize some skin.",
      sources: [{ label: "Hajheydari et al., 2014", url: "https://pubmed.ncbi.nlm.nih.gov/23336746/" }],
    },
    {
      id: "neem",
      names: "Neem / Nim / Azadirachta indica",
      concerns: ["acne"],
      icon: "❋",
      traditional:
        "Used in Indian household and personal-care traditions for acne-like eruptions and cleansing.",
      research:
        "Dermatology reviews describe laboratory and limited clinical evidence for selected neem extracts, especially antibacterial, anti-inflammatory, and wound-healing properties. The evidence does not identify homemade neem paste as a proven acne treatment.",
      status: "Preliminary research",
      limitations:
        "Neem products vary greatly in concentration and formulation. Concentrates, oils, and extracts can cause irritation or allergy; do not ingest topical products or apply essential oil undiluted.",
      sources: [{ label: "Neem in dermatology review", url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC8906293/" }],
    },
    {
      id: "turmeric",
      names: "Turmeric / Haldi / Curcuma longa",
      concerns: ["acne", "pigmentation", "redness"],
      icon: "✦",
      traditional:
        "Included in household pastes and ubtan-style cosmetic traditions.",
      research:
        "Traditional ubtan formulations containing turmeric, chickpea flour, and sandalwood showed in-vitro antioxidant, SPF, and tyrosinase inhibition activity. A human acne trial separately studied standardized Ayurvedic oral and external formulations; results cannot be generalized to turmeric or homemade pastes.",
      status: "Limited clinical evidence",
      limitations:
        "Laboratory activity and standardized formulation trials are not proof that homemade turmeric paste treats acne or pigmentation. Turmeric can stain strongly and may irritate or trigger allergy.",
      sources: [
        { label: "Traditional ubtan formulation, 2016", url: "https://pubmed.ncbi.nlm.nih.gov/27416804/" },
        { label: "Ayurvedic acne formulations, 2001", url: "https://pubmed.ncbi.nlm.nih.gov/11585696/" },
      ],
    },
    {
      id: "ubtan",
      names: "Ubtan — turmeric, chickpea flour & sandalwood",
      concerns: ["pigmentation", "wrinkles"],
      icon: "✺",
      traditional:
        "A traditional Indian cosmetic mask used for cleansing and skin ritual practices.",
      research:
        "Researchers prepared and standardized four ubtan formulations from varied proportions of turmeric, chickpea, and sandalwood. Optimized UF-1 was evaluated for antioxidant, SPF, and in-vitro tyrosinase inhibition properties; it was not tested as a human treatment for pigmentation.",
      status: "Preliminary research",
      limitations:
        "This laboratory formulation study does not prove homemade ubtan reduces dark spots or wrinkles. Scrubbing can cause irritation, and a paste may stain skin or clothing.",
      sources: [{ label: "Biswas et al., 2016", url: "https://pubmed.ncbi.nlm.nih.gov/27416804/" }],
    },
    {
      id: "ayurvedic-formulations",
      names: "Standardized Ayurvedic oral & external acne preparations",
      concerns: ["acne"],
      icon: "✣",
      traditional:
        "Specific standardized dermatological preparations have been developed from herbs described in classical Ayurvedic sources.",
      research:
        "A 4-week randomized, double-blind, placebo-controlled Phase II trial in 53 people studied standardized oral and external Ayurvedic preparations for acne. The combination treatment reportedly performed better than oral treatment alone.",
      status: "Clinical study of a specific formulation",
      limitations:
        "The abstract does not establish the exact ingredients, doses, or safety profile used in this web library. These results cannot be generalized to individual herbs, improvised homemade mixtures, or oral supplements.",
      sources: [{ label: "Lalla et al., 2001", url: "https://pubmed.ncbi.nlm.nih.gov/11585696/" }],
    },
    {
      id: "sandalwood",
      names: "Sandalwood / Chandan / Santalum album",
      concerns: ["pigmentation", "redness"],
      icon: "◇",
      traditional:
        "Traditionally used in cooling pastes and cosmetic preparations.",
      research:
        "Sandalwood is included in traditional ubtan formulations studied for antioxidant and in-vitro tyrosinase inhibition. Human evidence supporting sandalwood paste for dark spots or redness is insufficient.",
      status: "Preliminary research",
      limitations:
        "Ubtan laboratory activity cannot be treated as proof of a homemade cosmetic benefit. Essential oils and fragranced products can irritate sensitive skin; choose fragrance-free caution where possible.",
      sources: [{ label: "Traditional ubtan formulation, 2016", url: "https://pubmed.ncbi.nlm.nih.gov/27416804/" }],
    },
    {
      id: "multani",
      names: "Multani mitti / Fuller's earth",
      concerns: ["pores", "acne"],
      icon: "⬡",
      traditional:
        "Used in traditional cleansing face packs, including practices reported for oily or acne-affected skin.",
      research:
        "Fuller's earth was among products caregivers reported using for pediatric acne in the 2020 observational household-practice study. The study measured reported practices, not efficacy.",
      status: "Traditional use",
      limitations:
        "Reported household use does not demonstrate benefit. Repeated drying masks can disrupt the skin barrier and worsen irritation.",
      sources: [
        { label: "Gupta et al., 2020 observational study", url: "https://pubmed.ncbi.nlm.nih.gov/32761779/" },
        { label: "Indian household remedies review", url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC10718121/" },
      ],
    },
    {
      id: "besan-honey",
      names: "Besan / gram flour & honey",
      concerns: ["acne", "pigmentation", "pores"],
      icon: "●",
      traditional:
        "Besan is commonly used in household cleansing pastes; honey is sometimes used for moisturizing or soothing traditions.",
      research:
        "Gram flour was reported in household acne practices and is part of ubtan in a laboratory skin-care formulation study. Reviews mention honey as a traditional dermatological household ingredient, but neither practice establishes a proven facial acne or pigmentation treatment.",
      status: "Traditional use",
      limitations:
        "Besan can be abrasive when scrubbed and dries some skin. Honey may sting or irritate; products sold for wound care are different from table honey. Patch testing does not guarantee safety.",
      sources: [
        { label: "Household practices, 2020", url: "https://pubmed.ncbi.nlm.nih.gov/32761779/" },
        { label: "Household remedies review", url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC10718121/" },
      ],
    },
    {
      id: "rose-water",
      names: "Rose water / Gulab jal",
      concerns: ["redness", "wrinkles"],
      icon: "❀",
      traditional:
        "Used as a gentle-feeling cosmetic water or fragrance in traditional skincare.",
      research:
        "Available evidence does not establish a well-defined clinical benefit for facial redness or wrinkles. It is often discussed for cosmetic comfort, not as a cure.",
      status: "Traditional use",
      limitations:
        "Products can contain fragrance or preservatives that irritate sensitive skin. Evidence of benefit is insufficient.",
      sources: [{ label: "Indian household remedies review", url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC10718121/" }],
    },
    {
      id: "unani-kalf",
      names: "Tila-e-Kalf (Unani formulation)",
      concerns: ["pigmentation"],
      icon: "▦",
      traditional:
        "A Unani pharmacopoeial topical formulation traditionally used for Kalf (melasma).",
      research:
        "An 8-week randomized controlled study compared Tila-e-Kalf, containing lentil, bitter almond, and fig, with 4% hydroquinone for epidermal melasma. The study reported similar MASI improvement with fewer adverse reports in the formulation group.",
      status: "Clinical study of a specific formulation",
      limitations:
        "This is Unani research, not Ayurveda. A small single study of a specific prepared formulation does not prove benefit from homemade lentil, almond, or fig pastes. Bitter almond and figs may also irritate or trigger allergy.",
      sources: [{ label: "Tila-e-Kalf randomized trial, 2023", url: "https://pubmed.ncbi.nlm.nih.gov/37654999/" }],
    },
  ];

  const safetyCards = [{
    id: "citrus",
    names: "Lemon / lime juice or peel",
    icon: "!",
    traditional: "Occasionally used in household skin-brightening traditions.",
    research: "Citrus facial use is not supported by evidence cited here. Lemon or lime was reported among household practices in the observational study, but that study did not prove it works or is safe.",
    status: "Traditional use",
    limitations: "Avoid on facial skin: direct citrus can sting, irritate, and cause phytophotodermatitis (painful sun-induced blistering or dark marks) and allergic contact dermatitis.",
    sources: [{ label: "Household practices observational study", url: "https://pubmed.ncbi.nlm.nih.gov/32761779/" }],
  }];

  const categories = [
    ["all", "General library"],
    ["acne", "Inflammatory acne"],
    ["pigmentation", "Pigmentation"],
    ["redness", "Redness"],
    ["pores", "Pores & oil"],
    ["wrinkles", "Wrinkles & texture"],
  ];

  const PERSONALIZED_ORDER = {
    acne: ["aloe", "neem", "ayurvedic-formulations"],
    pigmentation: ["ubtan", "turmeric", "sandalwood"],
    redness: ["aloe", "rose-water", "sandalwood"],
    pores: ["multani", "besan-honey"],
    wrinkles: ["rose-water", "ubtan"],
  };
  const CONCERN_NAMES = {
    acne: "Inflammatory acne",
    pigmentation: "Pigmentation / dark spots",
    redness: "Redness",
    pores: "Pores / oily appearance",
    wrinkles: "Wrinkles / texture",
  };
  let analysisScores = null;

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;").replaceAll("'", "&#039;");
  }

  function rankPersonalizedConcerns(scores) {
    if (!scores || typeof scores !== "object" || Array.isArray(scores)) return [];
    const rows = Object.keys(CONCERN_NAMES).map((concern) => ({
      concern,
      label: CONCERN_NAMES[concern],
      score: scores[concern === "acne" ? "inflammatory_acne" : concern],
    })).filter((row) =>
      typeof row.score === "number" &&
      Number.isFinite(row.score) &&
      row.score >= 0 &&
      row.score <= 1
    );
    if (rows.length !== 5) return [];
    rows.sort((a, b) => b.score - a.score);
    const selected = rows.slice(0, 2);
    const boundary = selected[1]?.score;
    rows.slice(2).forEach((row) => {
      if (Math.abs(row.score - boundary) < 1e-9) selected.push(row);
    });
    return selected;
  }

  function sourceMarkup(sources) {
    return sources.map((source) =>
      `<a href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(source.label)} <span aria-hidden="true">↗</span></a>`,
    ).join("");
  }

  function cardMarkup(item) {
    const shortTraditional = {
      aloe: "Traditionally used as a cooling, soothing preparation.",
      neem: "Traditionally used in cleansing practices for eruptions.",
      turmeric: "Traditionally used in household and ubtan-style pastes.",
      ubtan: "Traditionally used as an Indian cleansing and cosmetic mask.",
      "ayurvedic-formulations": "Specific studied preparations are distinct from homemade herbs.",
      sandalwood: "Traditionally used in cooling cosmetic pastes.",
      multani: "Traditionally used in cleansing packs for oily skin.",
      "besan-honey": "Traditionally used in household cleansing preparations.",
      "rose-water": "Traditionally used as a gentle-feeling cosmetic water.",
      "unani-kalf": "A specific Unani preparation was traditionally used for melasma.",
    };
    const compactResearch = {
      aloe: "Aloe with tretinoin was studied for acne; aloe alone is not proven.",
      neem: "Reviews describe limited laboratory and clinical neem evidence.",
      turmeric: "Lab and formulation studies exist; homemade paste benefits are unproved.",
      ubtan: "A lab study found antioxidant and tyrosinase activity, not human pigmentation benefit.",
      "ayurvedic-formulations": "A small clinical study tested specific preparations, not individual homemade herbs.",
      sandalwood: "Included in lab ubtan research; human benefit evidence is insufficient.",
      multani: "Household use was reported, but the observational study did not test efficacy.",
      "besan-honey": "Traditional use is reported; clinical benefit for acne or pigmentation is unproved.",
      "rose-water": "Evidence for facial redness or wrinkles remains insufficient.",
      "unani-kalf": "One Unani formulation trial showed results similar to hydroquinone; homemade pastes are unstudied.",
    };
    const safetyTips = {
      aloe: "Patch test; stop if irritation occurs.",
      neem: "Avoid undiluted oils and concentrated extracts.",
      turmeric: "Can stain or irritate; patch test first.",
      ubtan: "Avoid vigorous scrubbing or drying masks.",
      "ayurvedic-formulations": "Use only clinician-reviewed, labeled products.",
      sandalwood: "Patch test fragranced oils or pastes.",
      multani: "May over-dry; avoid frequent use.",
      "besan-honey": "May irritate; patch test without aggressive scrubbing.",
      "rose-water": "Fragrance or preservatives may irritate sensitive skin.",
    };
    const safety = safetyTips[item.id];
    return `<article class="ayurvedic-remedy-card ayurvedic-remedy-card--${escapeHtml(item.id)}">
      <div class="ayurvedic-botanical-art" aria-hidden="true"><span></span><i></i><b></b></div>
      <div class="ayurvedic-card-top">
        <div><h3>${escapeHtml(item.names)}</h3><span class="ayurvedic-evidence-status">${escapeHtml(item.status)}</span></div>
      </div>
      <p class="ayurvedic-remedy-traditional">${escapeHtml(shortTraditional[item.id] || item.traditional)}</p>
      ${safety ? `<p class="ayurvedic-remedy-safety">${escapeHtml(safety)}</p>` : ""}
      <details>
        <summary><span>Explore</span><b aria-hidden="true">+</b></summary>
        <div class="ayurvedic-card-details">
          <p><strong>Research:</strong> ${escapeHtml(compactResearch[item.id] || item.research)}</p>
          ${safety ? `<p><strong>Safety:</strong> ${escapeHtml(safety)}</p>` : ""}
          <nav class="ayurvedic-citations" aria-label="Sources">${sourceMarkup(item.sources)}</nav>
        </div>
      </details>
    </article>`;
  }

  function initialize() {
    const section = root.document.getElementById("ayurvedic-treatment-section");
    const launch = root.document.getElementById("open-ayurvedic-guidance");
    const content = section?.querySelector("[data-ayurvedic-content]");
    if (!section || !launch || !content) return null;

    function getTopConcerns() {
      return rankPersonalizedConcerns(analysisScores);
    }

    function render() {
      const concerns = getTopConcerns();
      if (!concerns.length) {
        content.innerHTML =
          '<div class="ayurvedic-personalized"><h3>Your Traditional Skincare Guide</h3>' +
          '<p class="ayurvedic-empty">Reliable analysis scores are unavailable. This general educational view does not make a personalized recommendation.</p></div>' +
          '<div class="ayurvedic-safety-note"><strong>Do not apply lemon or lime to facial skin.</strong> Citrus can cause irritation and sun-induced skin injury.</div>';
        return;
      }
      const sections = concerns.map((row, index) => {
        const ids = PERSONALIZED_ORDER[row.concern] || [];
        const cards = ids.map((id) => evidenceLibrary.find((item) => item.id === id)).filter(Boolean).slice(0, 3);
        const remedies = cards.length
          ? cards.map((item) => cardMarkup(item)).join("")
          : '<p class="ayurvedic-empty">Reliable household-remedy evidence is insufficient for a specific recommendation.</p>';
        return `<section class="ayurvedic-personalized-section" style="--section-order:${index}">
          <header><div><span>PRIORITY ${index + 1}</span><h3>${escapeHtml(row.label)}</h3></div><strong>${(row.score * 100).toFixed(row.score * 100 % 1 ? 1 : 0)}%</strong></header>
          <div class="ayurvedic-remedy-list">${remedies}</div>
        </section>`;
      }).join("");
      content.innerHTML =
        '<div class="ayurvedic-personalized"><h3>Your Traditional Skincare Guide</h3>' +
        '<p>These traditional options relate to image-category scores, not a diagnosis or severity estimate. Lemon/lime should not be applied to facial skin.</p></div>' +
        sections +
        '<p class="ayurvedic-result-disclaimer">Image-category scores are not diagnoses. Seek professional assessment for persistent, severe, painful, or worsening skin concerns.</p>';
    }

    function open() {
      if (!section.hidden) return;
      render();
      section.hidden = false;
      launch.setAttribute("aria-expanded", "true");
      launch.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    launch.addEventListener("click", open);
    content.addEventListener("click", (event) => {
      const summary = event.target.closest?.("summary");
      const details = summary?.closest("details");
      if (!details || !content.contains(details)) return;
      event.preventDefault();
      const shouldOpen = !details.open;
      content.querySelectorAll(".ayurvedic-remedy-card details[open]").forEach((openDetails) => {
        openDetails.open = false;
      });
      details.open = shouldOpen;
    });
    return { open, render, updateScores(scores) {
      analysisScores = scores && typeof scores === "object" ? scores : null;
      if (!section.hidden) render();
    }};
  }

  let initializedPanel = null;
  function initializeOnce() {
    initializedPanel = initialize() || initializedPanel;
    return initializedPanel;
  }

  return {
    evidenceLibrary,
    initialize: initializeOnce,
    rankPersonalizedConcerns,
    updateScores(scores) {
      return (initializedPanel || initializeOnce())?.updateScores(scores);
    },
  };
});
