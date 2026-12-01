(function () {
  "use strict";

  const FACTS = [
    "Acne can develop when hair follicles become clogged with oil and dead skin cells.",
    "Scrubbing too hard can irritate skin and may worsen acne.",
    "Acne is influenced by several factors; it is not simply caused by dirty skin.",
    "Gentle cleansing and consistent skin care help avoid unnecessary irritation."
  ];
  let root = null;
  let canvas = null;
  let context = null;
  let frame = 0;
  let active = false;
  let running = false;
  let paused = false;
  let ended = false;
  let lastTime = 0;
  let elapsed = 0;
  let spawnTimer = 0;
  let score = 0;
  let clog = 0;
  let particles = [];
  let bursts = [];
  let resizeObserver = null;
  let reducedMotion = false;
  let introSeen = false;

  function buildUI() {
    root.innerHTML = `
      <div class="pore-defender-layout">
        <section class="pore-defender-board">
          <div class="pore-defender-hud">
            <div><span>TIME</span><strong data-pore-time>60</strong></div>
            <div><span>SCORE</span><strong data-pore-score>0</strong></div>
            <div class="pore-defender-clog-wrap">
              <span>Pore clogging</span>
              <div class="pore-defender-meter" role="progressbar" aria-label="Pore clogging" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
                <i data-pore-clog></i>
              </div>
            </div>
          </div>
          <div class="pore-defender-canvas-wrap">
            <canvas class="pore-defender-canvas" aria-label="Pore Defender game area"></canvas>
            <div class="pore-defender-status" data-pore-status>Tap particles to clear them</div>
            <div class="pore-defender-overlay" data-pore-overlay>
              <div class="pore-defender-overlay-card">
                <span data-pore-overlay-kicker>60 SECOND CHALLENGE</span>
                <h2 data-pore-overlay-title>Ready to defend?</h2>
                <p data-pore-overlay-copy>Clear oil droplets and dead skin cells before they reach the pore.</p>
                <button type="button" data-pore-start>Start game</button>
              </div>
            </div>
          </div>
          <div class="pore-defender-actions">
            <button type="button" data-pore-pause disabled>Pause</button>
            <button type="button" data-pore-restart>Restart</button>
          </div>
        </section>
        <aside class="pore-defender-guide">
          <span class="pore-defender-kicker">FIELD GUIDE</span>
          <h3>Know your blockers</h3>
          <div class="pore-defender-legend">
            <div><i class="oil-key"></i><span><strong>Oil droplet</strong>Tap to clear excess oil</span></div>
            <div><i class="skin-key"></i><span><strong>Dead skin cell</strong>Tap loose surface cells</span></div>
          </div>
          <div class="pore-defender-fact">
            <span>SKIN SCIENCE</span>
            <p data-pore-fact></p>
          </div>
          <p class="pore-defender-disclaimer">A playful skin-science activity, not a diagnosis or prevention tool.</p>
        </aside>
      </div>`;
    canvas = root.querySelector(".pore-defender-canvas");
    context = canvas.getContext("2d");
    root.querySelector("[data-pore-fact]").textContent = FACTS[0];
    reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    bindEvents();
    resizeCanvas();
    draw();
  }

  function bindEvents() {
    root.querySelector("[data-pore-start]").addEventListener("click", start);
    root.querySelector("[data-pore-pause]").addEventListener("click", togglePause);
    root.querySelector("[data-pore-restart]").addEventListener("click", restart);
    canvas.addEventListener("pointerdown", hitParticle);
    resizeObserver = new ResizeObserver(resizeCanvas);
    resizeObserver.observe(canvas.parentElement);
  }

  function resizeCanvas() {
    if (!canvas) return;
    const bounds = canvas.parentElement.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(320, Math.floor(bounds.width * ratio));
    canvas.height = Math.max(280, Math.floor(bounds.height * ratio));
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    context?.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  function reset() {
    cancelAnimationFrame(frame);
    frame = 0;
    particles = [];
    bursts = [];
    elapsed = 0;
    spawnTimer = 0;
    score = 0;
    clog = 0;
    paused = false;
    ended = false;
    updateHud();
  }

  function start() {
    reset();
    running = true;
    root.querySelector("[data-pore-overlay]").hidden = true;
    root.querySelector("[data-pore-pause]").disabled = false;
    root.querySelector("[data-pore-pause]").textContent = "Pause";
    lastTime = performance.now();
    frame = requestAnimationFrame(loop);
  }

  function restart() {
    start();
  }

  function togglePause() {
    if (!running || ended) return;
    paused = !paused;
    const button = root.querySelector("[data-pore-pause]");
    button.textContent = paused ? "Resume" : "Pause";
    root.querySelector("[data-pore-status]").textContent = paused ? "Game paused" : "Tap particles to clear them";
    if (paused) {
      cancelAnimationFrame(frame);
      frame = 0;
    } else {
      lastTime = performance.now();
      frame = requestAnimationFrame(loop);
    }
  }

  function loop(now) {
    if (!running || paused || !active) return;
    const delta = Math.min((now - lastTime) / 1000, 0.05);
    lastTime = now;
    elapsed += delta;
    spawnTimer -= delta;
    if (spawnTimer <= 0) {
      spawnParticle();
      const difficulty = Math.min(1, elapsed / 60);
      spawnTimer = 0.72 - difficulty * 0.16 + Math.random() * 0.14;
      if (difficulty > 0.45 && Math.random() < 0.28 + difficulty * 0.22) {
        spawnParticle();
      }
      while (particles.length < Math.floor(3 + difficulty * 3) && Math.random() < 0.2 * difficulty) {
        spawnParticle();
      }
    }
    update(delta);
    draw();
    if (elapsed >= 60 || clog >= 100) {
      finish(clog >= 100);
      return;
    }
    frame = requestAnimationFrame(loop);
  }

  function spawnParticle() {
    const width = canvas.clientWidth;
    const type = Math.random() < 0.58 ? "oil" : "skin";
    const skin = type === "skin";
    const radius = skin ? 13 + Math.random() * 3 : 13 + Math.random() * 4;
    const safeMargin = radius + 18;
    const playableWidth = Math.max(1, width - safeMargin * 2);
    const speedVariation = 0.88 + Math.random() * 0.24;
    const progressMultiplier = 1 + Math.min(0.18, elapsed / 60 * 0.18);
    particles.push({
      x: safeMargin + Math.random() * playableWidth,
      y: -24,
      radius,
      type,
      speed: (309 + Math.random() * 36) * progressMultiplier * speedVariation * (skin ? 0.88 : 1),
      drift: (Math.random() - 0.5) * 18,
      phase: Math.random() * Math.PI * 2
    });
  }

  function update(delta) {
    const height = canvas.clientHeight;
    const poreX = canvas.clientWidth / 2;
    const poreY = height - 43;
    particles.forEach((particle) => {
      particle.y += particle.speed * delta;
      particle.x += particle.drift * delta;
      particle.phase += delta * 3;
      if (particle.y >= poreY - 4) {
        particle.x += (poreX - particle.x) * delta * 1.8;
      }
    });
    for (let i = particles.length - 1; i >= 0; i--) {
      if (particles[i].y > poreY + 12) {
        particles.splice(i, 1);
        clog = Math.min(100, clog + 14);
        root.querySelector("[data-pore-status]").textContent = "The pore is collecting blockage";
        if (clog >= 100) root.classList.add("pore-defender-inflamed");
        updateHud();
      }
    }
    bursts.forEach((burst) => {
      burst.life -= delta;
      burst.y -= delta * 18;
    });
    bursts = bursts.filter((burst) => burst.life > 0);
  }

  function hitParticle(event) {
    if (!running || paused || ended || !active) return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    let closest = -1;
    let closestDistance = 34 * 34;
    particles.forEach((particle, index) => {
      const distance = (particle.x - x) ** 2 + (particle.y - y) ** 2;
      if (distance < closestDistance) {
        closestDistance = distance;
        closest = index;
      }
    });
    if (closest < 0) return;
    event.preventDefault();
    const particle = particles.splice(closest, 1)[0];
    score += 10;
    bursts.push({ x: particle.x, y: particle.y, life: reducedMotion ? 0.25 : 0.55, score: "+10" });
    root.querySelector("[data-pore-status]").textContent = particle.type === "oil" ? "Oil cleared +10" : "Surface cells cleared +10";
    updateHud();
  }

  function drawBackground(width, height) {
    const gradient = context.createLinearGradient(0, 0, 0, height);
    gradient.addColorStop(0, "#102842");
    gradient.addColorStop(0.62, "#183f60");
    gradient.addColorStop(1, "#8fb3c5");
    context.fillStyle = gradient;
    context.fillRect(0, 0, width, height);

    context.strokeStyle = "rgba(176, 221, 235, 0.13)";
    context.lineWidth = 1;
    for (let y = 34; y < height; y += 34) {
      context.beginPath();
      context.moveTo(0, y);
      context.bezierCurveTo(width * 0.25, y + 12, width * 0.7, y - 12, width, y + 5);
      context.stroke();
    }
  }

  function drawPore(width, height) {
    const x = width / 2;
    const y = height - 43;
    const pulse = reducedMotion ? 0 : Math.sin(performance.now() / 500) * 2;
    context.save();
    context.shadowColor = clog >= 70 ? "#ef9a8b" : "#66dbe5";
    context.shadowBlur = clog >= 70 ? 18 : 10;
    context.fillStyle = clog >= 70 ? "#6e485b" : "#17354d";
    context.beginPath();
    context.ellipse(x, y, 48 + pulse, 23 + pulse * 0.5, 0, 0, Math.PI * 2);
    context.fill();
    context.shadowBlur = 0;
    context.strokeStyle = clog >= 70 ? "rgba(255, 177, 157, .75)" : "rgba(118, 225, 235, .6)";
    context.lineWidth = 4;
    context.beginPath();
    context.ellipse(x, y, 38, 14, 0, 0, Math.PI * 2);
    context.stroke();
    context.fillStyle = "#071523";
    context.beginPath();
    context.ellipse(x, y + 2, 25, 9, 0, 0, Math.PI * 2);
    context.fill();
    context.restore();
  }

  function draw() {
    if (!canvas || !context) return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    context.clearRect(0, 0, width, height);
    drawBackground(width, height);
    particles.forEach((particle) => {
      context.save();
      context.translate(particle.x, particle.y);
      context.shadowBlur = reducedMotion ? 0 : 12;
      context.shadowColor = particle.type === "oil" ? "#f5c979" : "#c7d0df";
      if (particle.type === "oil") {
        context.fillStyle = "#eabf67";
        context.beginPath();
        context.arc(0, 0, particle.radius, 0, Math.PI * 2);
        context.fill();
        context.fillStyle = "rgba(255,255,255,.62)";
        context.beginPath();
        context.arc(-particle.radius * 0.3, -particle.radius * 0.35, particle.radius * 0.28, 0, Math.PI * 2);
        context.fill();
      } else {
        context.fillStyle = "#c9d2df";
        context.beginPath();
        for (let i = 0; i < 6; i++) {
          const angle = i * Math.PI / 3;
          const radius = i % 2 ? particle.radius * 0.82 : particle.radius;
          const x = Math.cos(angle) * radius;
          const y = Math.sin(angle) * radius;
          i === 0 ? context.moveTo(x, y) : context.lineTo(x, y);
        }
        context.closePath();
        context.fill();
      }
      context.restore();
    });
    bursts.forEach((burst) => {
      context.fillStyle = `rgba(111, 224, 235, ${Math.max(0, burst.life / 0.55)})`;
      context.font = "700 13px sans-serif";
      context.textAlign = "center";
      context.fillText(burst.score, burst.x, burst.y);
    });
    drawPore(width, height);
  }

  function updateHud() {
    if (!root) return;
    root.querySelector("[data-pore-time]").textContent = String(Math.max(0, 60 - Math.floor(elapsed)));
    root.querySelector("[data-pore-score]").textContent = String(score);
    root.querySelector("[data-pore-clog]").style.width = `${clog}%`;
    const meter = root.querySelector("[data-pore-clog]").parentElement;
    meter.setAttribute("aria-valuenow", String(clog));
    root.classList.toggle("pore-defender-warning", clog >= 70);
  }

  function finish(inflamed) {
    running = false;
    ended = true;
    cancelAnimationFrame(frame);
    frame = 0;
    if (inflamed) {
      root.classList.add("pore-defender-inflamed");
      window.setTimeout(() => root.classList.remove("pore-defender-inflamed"), reducedMotion ? 300 : 900);
    }
    const overlay = root.querySelector("[data-pore-overlay]");
    overlay.hidden = false;
    root.querySelector("[data-pore-overlay-kicker]").textContent = inflamed ? "PORE CLOGGED" : "ROUND COMPLETE";
    root.querySelector("[data-pore-overlay-title]").textContent = inflamed ? "The pore became clogged" : "Pore protected";
    root.querySelector("[data-pore-overlay-copy]").textContent = `${score / 10} particles cleared. ${FACTS[Math.floor(Math.random() * FACTS.length)]}`;
    root.querySelector("[data-pore-start]").textContent = "Play again";
    root.querySelector("[data-pore-pause]").disabled = true;
  }

  window.PoreDefender = {
    mount(element) {
      root = element;
      buildUI();
      return { setActive: window.PoreDefender.setActive };
    },
    setActive(value) {
      active = value;
      if (!active) {
        cancelAnimationFrame(frame);
        frame = 0;
        if (running && !ended && !paused) {
          paused = true;
          const button = root.querySelector("[data-pore-pause]");
          if (button) button.textContent = "Resume";
          root.querySelector("[data-pore-status]").textContent = "Game paused";
        }
        resizeObserver?.disconnect();
      } else if (resizeObserver && canvas) {
        resizeObserver.observe(canvas.parentElement);
        resizeCanvas();
        draw();
      }
    },
    leave() {
      active = false;
      running = false;
      cancelAnimationFrame(frame);
      frame = 0;
      resizeObserver?.disconnect();
    }
  };
})();
