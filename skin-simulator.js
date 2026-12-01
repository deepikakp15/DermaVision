(function () {
  "use strict";

  const scenarios = {
    pore: {
      label: "Pore & Acne",
      stages: ["Healthy pore", "Sebum buildup", "Opening narrows", "Inflammatory response", "Illustrative acne lesion"],
      takeaways: [
        "A clear follicle provides room for oil to move toward the surface.",
        "Oil and shed cells can mix and accumulate inside the follicular canal.",
        "Accumulated material can obstruct the opening and enlarge the follicle.",
        "Surrounding tissue may become red or swollen as inflammation develops.",
        "The final view illustrates one possible acne-lesion appearance, not a diagnosis.",
      ],
      learn: "Sebaceous follicles link an oil gland to the skin surface. Acne can involve several factors, including cell shedding, sebum, inflammation, and the skin microbiome; bacteria do not cause every lesion.",
    },
    barrier: {
      label: "Skin Barrier",
      stages: ["Organized barrier", "Beginning disruption", "Visible gaps", "Moisture loss", "Barrier reorganizes"],
      takeaways: ["Corneocytes and lipid layers form a closely organized outer barrier.", "Illustrative stress begins to loosen the lipid arrangement.", "Gaps may allow more visible water movement toward the surface.", "The model shows gradual moisture loss, not a measured water level.", "The arrangement relaxes back toward its organized state."],
      learn: "The stratum corneum is composed of flattened corneocytes and intercellular lipids. Barrier comfort varies with environment, skin sensitivity, and repeated exposure to irritants.",
    },
    pigmentation: {
      label: "Pigmentation",
      stages: ["Basal melanin activity", "Pigment transfer", "Even distribution", "Focal accumulation", "Localized pattern"],
      takeaways: ["Melanocytes sit near the basal epidermis and produce melanin.", "Melanin granules can be transferred to surrounding keratinocytes.", "An even pattern represents broadly distributed pigment.", "Higher focal intensity concentrates pigment in a visible area.", "Distribution patterns can vary widely and this is not a measurement."],
      learn: "Pigment distribution depends on melanocyte activity, transfer to keratinocytes, turnover, sun exposure, and inflammation. Visible dark spots may resolve or persist differently between people.",
    },
    hydration: {
      label: "Hydration",
      stages: ["Moisture layer", "Water enters cells", "Balanced retention", "Water loss", "Dry surface"],
      takeaways: ["The illustration begins with water held above and between skin cells.", "Droplets move toward the epidermal spaces.", "A balanced state represents retained moisture between cells.", "Reduced barrier support allows visible water movement outward.", "A dry appearance does not quantify or predict an individual's hydration."],
      learn: "Natural moisturizing factors and lipids help limit water loss. Humidity, cleansing, temperature, barrier function, and skin conditions can all affect the feel and appearance of dryness.",
    },
    aging: {
      label: "Skin Aging",
      stages: ["Dense collagen network", "Fibers align", "Gradual fragmentation", "Reduced support", "Illustrative renewed density"],
      takeaways: ["The dermis is represented by a dense, organized collagen network.", "Elastin fibers provide a separate spring-like visual contribution.", "Fragmentation is shown as shorter, less organized fibers.", "Less fiber support creates a softer, less taut surface profile.", "This educational cycle does not model or predict a person's skin."],
      learn: "Collagen and elastin contribute to dermal structure, but skin aging is influenced by many factors including genetics and ultraviolet exposure. Appearance and elasticity vary substantially.",
    },
  };

  function mount(root) {
    if (!root || root.dataset.mounted === "true") return;
    root.dataset.mounted = "true";
    root.innerHTML = `
      <div class="skin-sim-heading-copy">
        <p>Explore how skin biology works through interactive simulations.</p>
        <span>Illustrative educational model · not a diagnosis or prediction</span>
      </div>
      <div class="skin-sim-layout">
        <aside class="skin-sim-controls" aria-label="Simulation controls">
          <div class="skin-sim-scenarios" role="tablist" aria-label="Skin scenarios"></div>
          <div class="skin-sim-option-row" data-sim-options></div>
          <button type="button" class="skin-sim-reset">Restart animation</button>
        </aside>
        <section class="skin-sim-stage" aria-label="Interactive skin cross-section">
          <div class="skin-sim-canvas-wrap">
            <canvas class="skin-sim-canvas" aria-label="Animated skin cross-section"></canvas>
            <span class="skin-sim-view-label">ANATOMICAL SIMULATION</span>
            <div class="skin-sim-timeline" aria-label="Animation stages"></div>
            <div class="skin-sim-player">
              <button type="button" data-sim-action="pause" aria-label="Pause animation">Ⅱ</button>
              <button type="button" data-sim-action="restart" aria-label="Restart animation">↻</button>
              <label><span>Speed</span><input data-sim-speed type="range" min="50" max="160" value="100"><output>1×</output></label>
            </div>
          </div>
          <div class="skin-sim-explanation">
            <div><span class="skin-sim-state-name"></span><p></p></div>
            <button type="button" class="skin-sim-learn" aria-expanded="false">Learn more <span aria-hidden="true">+</span></button>
          </div>
          <div class="skin-sim-more" hidden></div>
        </section>
      </div>`;

    const state = { scenario: "pore", stage: 0, progress: 0, oil: 58, barrier: 86, melanin: 58, moisture: 72, collagen: 68, active: true, paused: false, speed: 1, lastTime: 0 };
    const canvas = root.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    const scenarioList = root.querySelector(".skin-sim-scenarios");
    const options = root.querySelector("[data-sim-options]");
    const timeline = root.querySelector(".skin-sim-timeline");
    const explanation = root.querySelector(".skin-sim-explanation p");
    const stateName = root.querySelector(".skin-sim-state-name");
    const more = root.querySelector(".skin-sim-more");
    const learn = root.querySelector(".skin-sim-learn");
    let animationFrame = 0;
    let destroyed = false;

    function slider(label, key, low, high) {
      return `<label class="skin-sim-slider"><span><b>${label}</b><output>${state[key]}%</output></span><input type="range" min="0" max="100" value="${state[key]}" data-sim-control="${key}" aria-label="${label}"><small><em>${low}</em><em>${high}</em></small></label>`;
    }

    function renderScenarioButtons() {
      scenarioList.innerHTML = Object.entries(scenarios).map(([key, item]) => `<button type="button" class="skin-sim-scenario${key === state.scenario ? " active" : ""}" data-scenario="${key}" role="tab" aria-selected="${key === state.scenario}">${item.label}</button>`).join("");
      scenarioList.querySelectorAll("[data-scenario]").forEach((button) => button.addEventListener("click", () => selectScenario(button.dataset.scenario)));
    }

    function renderOptions() {
      if (state.scenario === "pore") options.innerHTML = slider("Oil production", "oil", "Lower", "Higher");
      else if (state.scenario === "barrier") options.innerHTML = slider("Barrier integrity", "barrier", "Disrupted", "Intact");
      else if (state.scenario === "pigmentation") options.innerHTML = slider("Pigment concentration", "melanin", "Even", "Focal");
      else if (state.scenario === "hydration") options.innerHTML = slider("Surface moisture", "moisture", "Low", "High");
      else options.innerHTML = slider("Illustrative collagen density", "collagen", "Lower", "Higher");
      options.querySelectorAll("[data-sim-control]").forEach((input) => input.addEventListener("input", () => {
        state[input.dataset.simControl] = Number(input.value);
        input.closest(".skin-sim-slider").querySelector("output").textContent = `${input.value}%`;
      }));
    }

    function renderTimeline() {
      const names = scenarios[state.scenario].stages;
      timeline.innerHTML = names.map((name, index) => `<span class="${index === state.stage ? "active" : index < state.stage ? "complete" : ""}" title="${name}"></span>`).join("");
    }

    function selectScenario(key) {
      state.scenario = key;
      state.stage = 0;
      state.progress = 0;
      state.lastTime = performance.now();
      scenarioList.querySelectorAll("[data-scenario]").forEach((button) => {
        const active = button.dataset.scenario === key;
        button.classList.toggle("active", active);
        button.setAttribute("aria-selected", String(active));
      });
      more.hidden = true;
      learn.setAttribute("aria-expanded", "false");
      learn.lastElementChild.textContent = "+";
      renderOptions();
      renderTimeline();
      updateText();
      draw();
    }

    function updateText() {
      const item = scenarios[state.scenario];
      stateName.textContent = item.stages[state.stage];
      explanation.textContent = item.takeaways[state.stage];
      more.textContent = item.learn;
      renderTimeline();
    }

    function reset() {
      if (state.scenario === "pore") Object.assign(state, { oil: 58 });
      if (state.scenario === "barrier") state.barrier = 86;
      if (state.scenario === "pigmentation") state.melanin = 58;
      if (state.scenario === "hydration") state.moisture = 72;
      if (state.scenario === "aging") state.collagen = 68;
      state.stage = 0;
      state.progress = 0;
      state.paused = false;
      updatePlayer();
      renderOptions();
      updateText();
    }

    function updatePlayer() {
      const button = root.querySelector('[data-sim-action="pause"]');
      button.textContent = state.paused ? "▶" : "Ⅱ";
      button.setAttribute("aria-label", state.paused ? "Resume animation" : "Pause animation");
    }

    function setupBase(w, h) {
      ctx.clearRect(0, 0, w, h);
      const surface = h * .28;
      const dermis = h * .69;
      const gradient = ctx.createLinearGradient(0, 0, 0, h);
      gradient.addColorStop(0, "#eef7f7");
      gradient.addColorStop(.28, "#f7d6c8");
      gradient.addColorStop(.66, "#dda18f");
      gradient.addColorStop(1, "#c9817d");
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, w, h);

      ctx.fillStyle = "rgba(255, 255, 255, .16)";
      ctx.beginPath();
      ctx.moveTo(0, surface);
      ctx.bezierCurveTo(w * .18, surface - 12, w * .38, surface + 9, w * .56, surface - 3);
      ctx.bezierCurveTo(w * .74, surface - 11, w * .87, surface + 8, w, surface - 2);
      ctx.lineTo(w, surface + 34);
      ctx.bezierCurveTo(w * .72, surface + 20, w * .4, surface + 45, 0, surface + 31);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = "rgba(107, 71, 76, .14)";
      for (let row = 0; row < 7; row++) {
        for (let col = 0; col < 16; col++) {
          const x = (col + .5) * w / 16;
          const y = surface + 22 + row * 23 + (col % 2) * 4;
          ctx.beginPath();
          ctx.ellipse(x, y, 13, 7, -.08, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.fillStyle = "#526981";
      ctx.font = "700 10px Geist, sans-serif";
      ctx.fillText("EPIDERMIS", w * .04, surface + 20);
      ctx.fillText("DERMIS", w * .04, dermis + 25);
      return { surface, dermis };
    }

    function drawPore(w, h, base, time) {
      const cx = w * .51;
      const stageLocal = state.stage;
      const stageProgress = state.progress;
      const oil = state.oil / 100;
      const entrance = base.surface;
      const depth = h * (.56 + stageLocal * .012);
      const openness = .95 - Math.min(1, stageLocal / 4) * .63;
      const swelling = stageLocal >= 3 ? (stageLocal === 4 ? 30 : 20) * stageProgress : stageLocal === 3 ? 8 : 0;

      ctx.save();
      ctx.shadowColor = "rgba(104, 70, 74, .16)";
      ctx.shadowBlur = 16;
      ctx.fillStyle = "#fff0e8";
      ctx.beginPath();
      ctx.ellipse(cx, entrance, 31 * openness, 11, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      ctx.strokeStyle = "#7c6068";
      ctx.lineWidth = 17;
      ctx.beginPath();
      ctx.moveTo(cx - 26 * openness, entrance + 4);
      ctx.bezierCurveTo(cx - 23, entrance + 70, cx - 16, depth - 45, cx - 7, depth);
      ctx.lineTo(cx + 12, depth);
      ctx.bezierCurveTo(cx + 16, entrance + 145, cx + 23, entrance + 65, cx + 26 * openness, entrance + 4);
      ctx.stroke();
      ctx.strokeStyle = "#e2aea0";
      ctx.lineWidth = 10;
      ctx.stroke();

      const glandLeft = cx + w * .12;
      ctx.fillStyle = "#dba66d";
      ctx.beginPath();
      ctx.ellipse(glandLeft, depth - 62, 51, 31, -.24, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#eec174";
      ctx.beginPath();
      ctx.arc(glandLeft - 20, depth - 66, 12, 0, Math.PI * 2);
      ctx.arc(glandLeft + 2, depth - 75, 13, 0, Math.PI * 2);
      ctx.arc(glandLeft + 26, depth - 58, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#c78e67";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(glandLeft - 4, depth - 58);
      ctx.quadraticCurveTo(cx + 3, depth - 35, cx + 2, entrance + 92);
      ctx.stroke();

      const build = Math.min(1, stageLocal / 3 + (oil - .5) * .08);
      const particles = 6 + Math.floor(10 * oil);
      for (let i = 0; i < particles; i++) {
        const route = ((i / particles + time * .00012 * (1 + oil)) % 1);
        const y = entrance + 25 + route * (depth - entrance - 30);
        const wobble = Math.sin(i * 2.4 + time * .002) * 5;
        ctx.fillStyle = i % 3 === 0 ? "#d5b46f" : "#efca73";
        ctx.beginPath();
        ctx.arc(cx + wobble + Math.sin(i) * 7, y, 3.5 + (i % 2), 0, Math.PI * 2);
        ctx.fill();
      }
      if (stageLocal >= 1) {
        ctx.fillStyle = "#d1a37a";
        for (let i = 0; i < 8 + stageLocal * 3; i++) {
          const y = entrance + 38 + i * 8 * .72;
          ctx.beginPath();
          ctx.arc(cx + Math.sin(i * 3.1) * (6 + stageLocal * 2), y, 3.5 + build * 2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      if (stageLocal >= 2) {
        ctx.fillStyle = "#be8e68";
        ctx.beginPath();
        ctx.ellipse(cx, entrance + 38, 15 + stageLocal * 2, 20 + stageLocal * 3, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#fff0e8";
        ctx.beginPath();
        ctx.ellipse(cx, entrance + 16, 19 - stageLocal * 2, 6, 0, 0, Math.PI * 2);
        ctx.fill();
      }
      if (stageLocal >= 3) {
        const glow = ctx.createRadialGradient(cx, entrance + 58, 5, cx, entrance + 58, 45 + swelling);
        glow.addColorStop(0, "rgba(205, 91, 102, .9)");
        glow.addColorStop(1, "rgba(205, 91, 102, 0)");
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(cx, entrance + 58, 46 + swelling, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "#4e708e";
      ctx.font = "700 9px Geist, sans-serif";
      ctx.fillText("HAIR FOLLICLE", cx + 38, entrance + 92);
      ctx.fillText("SEBACEOUS GLAND", glandLeft + 48, depth - 68);
      ctx.restore();
    }

    function drawBarrier(w, h, base, time) {
      const disruption = 1 - state.barrier / 100;
      const wave = Math.sin(time * .0015) * 4;
      ctx.save();
      for (let row = 0; row < 4; row++) {
        for (let col = 0; col < 11; col++) {
          const gap = disruption * (row * 7 + col % 4 * 5);
          const x = w * .12 + col * w * .075 + Math.sin(col + row) * gap;
          const y = base.surface + 9 + row * 16 + wave * disruption;
          ctx.fillStyle = row % 2 ? "#efc1ad" : "#f7d8c7";
          ctx.strokeStyle = "#c8897a";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(x, y, w * .058, 13, 5);
          ctx.fill();
          ctx.stroke();
          if (disruption > .12) {
            ctx.strokeStyle = "rgba(91, 183, 196, .55)";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(x + w * .025, y + 13);
            ctx.lineTo(x + w * .025 + gap * .5, y + 24 + gap);
            ctx.stroke();
          }
        }
      }
      ctx.strokeStyle = `rgba(82, 183, 191, ${.75 - disruption * .3})`;
      for (let i = 0; i < 9; i++) {
        const x = w * .15 + i * w * .09;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x, base.surface + 78 - disruption * 22);
        ctx.bezierCurveTo(x + 20, base.surface + 70 + wave, x + 30, base.surface + 84, x + 52, base.surface + 76);
        ctx.stroke();
      }
      ctx.fillStyle = "#4e708e";
      ctx.font = "700 9px Geist, sans-serif";
      ctx.fillText("CORNEOCYTES", w * .04, base.surface + 112);
      ctx.fillText("LIPID LAYERS", w * .73, base.surface + 112);

      const drops = 4 + Math.round(disruption * 14);
      for (let i = 0; i < drops; i++) {
        const p = (i / drops + time * .00008) % 1;
        ctx.fillStyle = "rgba(72, 185, 205, .72)";
        ctx.beginPath();
        ctx.arc(w * (.13 + i * .07), base.surface + 130 + p * h * .25, 3 + (i % 3), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    function drawPigmentation(w, h, base, time) {
      const focal = state.melanin / 100;
      ctx.save();
      ctx.fillStyle = "#d7a078";
      ctx.fillRect(0, base.surface + 6, w, 52);
      ctx.fillStyle = "#815b7d";
      ctx.strokeStyle = "#684a6a";
      ctx.lineWidth = 1.4;
      for (let i = 0; i < 8; i++) {
        const x = w * (.16 + i * .095);
        ctx.beginPath();
        ctx.ellipse(x, base.surface + 74, 17, 10, -.08, 0, Math.PI * 2);
        ctx.fillStyle = "#765673";
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#4c3b59";
        ctx.beginPath();
        ctx.arc(x + 4, base.surface + 74, 5, 0, Math.PI * 2);
        ctx.fill();
        const cells = Math.round(3 + focal * 8);
        for (let j = 0; j < cells; j++) {
          const center = i > 2 && i < 6 ? w * (.38 + focal * .08 * Math.sin(j)) : x;
          const tx = center + Math.sin(j * 1.7 + time * .0004) * (2 + focal * 9);
          const ty = base.surface + 32 + (j % 4) * 10;
          ctx.fillStyle = i > 2 && i < 6 ? "#60422f" : "#98704b";
          ctx.globalAlpha = .45 + focal * .55;
          ctx.beginPath();
          ctx.arc(tx, ty, 3 + focal * 3 * (j % 2), 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#4e708e";
      ctx.font = "700 9px Geist, sans-serif";
      ctx.fillText("MELANOCYTES", w * .05, base.surface + 94);
      ctx.fillText("KERATINOCYTES", w * .72, base.surface + 50);
      ctx.restore();
    }

    function drawHydration(w, h, base, time) {
      const moisture = state.moisture / 100;
      ctx.save();
      ctx.fillStyle = "rgba(190, 230, 232, .42)";
      ctx.fillRect(0, base.surface + 1, w, h * .28);
      for (let row = 0; row < 7; row++) {
        for (let col = 0; col < 10; col++) {
          const x = w * .08 + col * w * .09;
          const y = base.surface + 20 + row * 25;
          ctx.fillStyle = row % 2 ? "#efc4b4" : "#f5d3c7";
          ctx.strokeStyle = "#cc8f86";
          ctx.beginPath();
          ctx.roundRect(x, y, w * .07, 17, 8);
          ctx.fill();
          ctx.stroke();
        }
      }
      const dropCount = 5 + Math.round(moisture * 19);
      for (let i = 0; i < dropCount; i++) {
        const direction = moisture < .35 ? 1 : -1;
        const p = (i / dropCount + time * .00006 * direction + 1) % 1;
        ctx.fillStyle = `rgba(64, 181, 199, ${.45 + moisture * .5})`;
        ctx.beginPath();
        ctx.arc(w * (.08 + (i * 31 % 80) / 100 * .8), base.surface + 8 + p * h * .38, 2.5 + moisture * 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "#4e708e";
      ctx.font = "700 9px Geist, sans-serif";
      ctx.fillText("MOISTURE-RETAINING LAYER", w * .04, base.surface - 8);
      ctx.restore();
    }

    function drawAging(w, h, base, time) {
      const density = state.collagen / 100;
      ctx.save();
      const rows = 9;
      for (let row = 0; row < rows; row++) {
        const y = base.dermis + 22 + row * h * .035;
        const fiberCount = 3 + Math.round(density * 6);
        for (let i = 0; i < fiberCount; i++) {
          const x = w * (.1 + i * .105);
          ctx.strokeStyle = `rgba(88, 119, 145, ${.35 + density * .55})`;
          ctx.lineWidth = 1.3 + density * 1.4;
          ctx.beginPath();
          ctx.moveTo(x, y);
          const fragment = 1 - density * .65;
          ctx.bezierCurveTo(x + w * .04, y - 14 * fragment, x + w * .07, y + 16 + fragment * 8, x + w * (.09 + density * .025), y + Math.sin(row + time * .001) * 5);
          ctx.stroke();
        }
      }
      ctx.strokeStyle = "rgba(217, 143, 152, .78)";
      ctx.lineWidth = 1.5;
      for (let i = 0; i < 7; i++) {
        const x = w * (.12 + i * .11);
        const y = base.dermis + 50 + (i % 3) * 18;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.bezierCurveTo(x + w * .05, y - 22, x + w * .08, y + 23, x + w * .13, y - 4);
        ctx.stroke();
      }
      ctx.fillStyle = "#4e708e";
      ctx.font = "700 9px Geist, sans-serif";
      ctx.fillText("COLLAGEN FIBERS", w * .04, base.dermis + 12);
      ctx.fillText("ELASTIN FIBERS", w * .72, base.dermis + 34);
      ctx.restore();
    }

    function draw() {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(rect.width * ratio);
      canvas.height = Math.round(rect.height * ratio);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      const base = setupBase(rect.width, rect.height);
      if (state.scenario === "pore") drawPore(rect.width, rect.height, base, performance.now());
      else if (state.scenario === "barrier") drawBarrier(rect.width, rect.height, base, performance.now());
      else if (state.scenario === "pigmentation") drawPigmentation(rect.width, rect.height, base, performance.now());
      else if (state.scenario === "hydration") drawHydration(rect.width, rect.height, base, performance.now());
      else drawAging(rect.width, rect.height, base, performance.now());
    }

    function animate(time) {
      if (destroyed) return;
      if (state.active && !state.paused) {
        const elapsed = Math.min(40, time - (state.lastTime || time));
        state.lastTime = time;
        state.progress += elapsed / 3100 * state.speed;
        if (state.progress >= 1) {
          state.progress = 0;
          state.stage = (state.stage + 1) % scenarios[state.scenario].stages.length;
          updateText();
        }
        draw();
      } else {
        state.lastTime = time;
      }
      animationFrame = requestAnimationFrame(animate);
    }

    root.querySelector(".skin-sim-reset").addEventListener("click", reset);
    root.querySelector('[data-sim-action="pause"]').addEventListener("click", () => { state.paused = !state.paused; updatePlayer(); });
    root.querySelector('[data-sim-action="restart"]').addEventListener("click", reset);
    root.querySelector("[data-sim-speed]").addEventListener("input", (event) => {
      state.speed = Number(event.target.value) / 100;
      event.target.nextElementSibling.textContent = `${state.speed.toFixed(1)}×`;
    });
    learn.addEventListener("click", () => {
      const open = more.hidden;
      more.hidden = !open;
      learn.setAttribute("aria-expanded", String(open));
      learn.lastElementChild.textContent = open ? "−" : "+";
    });

    renderScenarioButtons();
    renderOptions();
    updateText();
    const observer = new ResizeObserver(draw);
    observer.observe(root);
    root.__skinSimulator = {
      state,
      draw,
      destroy() { destroyed = true; observer.disconnect(); cancelAnimationFrame(animationFrame); },
    };
    animationFrame = requestAnimationFrame(animate);
  }

  function setActive(active) {
    document.querySelectorAll(".skin-simulator-app").forEach((root) => {
      if (!root.__skinSimulator) return;
      root.__skinSimulator.state.active = active;
      if (active && root.__skinSimulator.state.paused === false) {
        root.__skinSimulator.state.lastTime = performance.now();
        root.__skinSimulator.draw();
      }
    });
  }

  window.SkinSimulator = { mount, setActive };
})();
