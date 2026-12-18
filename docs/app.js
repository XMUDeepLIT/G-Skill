/* Interactive Animations & Exact Paper Data Engine for G-Skill Project Page */
(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const reducedMotionMQ = window.matchMedia
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : { matches: false };

  function prefersReducedMotion() {
    return !!reducedMotionMQ.matches;
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function bindActivate(el, handler) {
    if (!el) return;
    el.addEventListener("click", handler);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        handler(e);
      }
    });
  }

  function setGroupPressed(buttons, activeBtn) {
    buttons.forEach((btn) => {
      const isActive = btn === activeBtn;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
    });
  }

  function syncScrollableTable(wrap) {
    if (!wrap) return;
    const shell = wrap.closest(".table-shell");
    const maxScroll = Math.max(0, wrap.scrollWidth - wrap.clientWidth);
    const hasOverflow = maxScroll > 3;
    const isScrolled = wrap.scrollLeft > 2;
    const canScrollRight = hasOverflow && wrap.scrollLeft < maxScroll - 2;
    if (shell) {
      shell.classList.toggle("is-overflowing", hasOverflow);
      shell.classList.toggle("is-scrolled", isScrolled);
      shell.classList.toggle("can-scroll-right", canScrollRight);
      const hint = shell.previousElementSibling;
      if (hint && hint.classList.contains("table-scroll-hint")) {
        hint.classList.toggle("visible", hasOverflow);
      }
    }
  }

  function initScrollableTables() {
    const wraps = Array.from(document.querySelectorAll(".table-shell > .data-table-wrap"));
    if (!wraps.length) return;
    wraps.forEach((wrap) => {
      let raf = 0;
      wrap.addEventListener(
        "scroll",
        () => {
          if (raf) return;
          raf = requestAnimationFrame(() => {
            raf = 0;
            syncScrollableTable(wrap);
          });
        },
        { passive: true }
      );
      syncScrollableTable(wrap);
    });
    const syncAll = () => wraps.forEach(syncScrollableTable);
    window.addEventListener("resize", syncAll, { passive: true });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(syncAll);
    }
    requestAnimationFrame(syncAll);
  }

  function onFirstVisible(el, callback) {
    if (!el) return;
    if (prefersReducedMotion() || !("IntersectionObserver" in window)) {
      callback();
      return;
    }
    let fired = false;
    const io = new IntersectionObserver(
      (entries) => {
        if (fired) return;
        for (const entry of entries) {
          if (entry.isIntersecting) {
            fired = true;
            io.disconnect();
            callback();
            break;
          }
        }
      },
      { threshold: 0.12 }
    );
    io.observe(el);
  }

  /**
   * Visibility-gated requestAnimationFrame loop:
   * runs ONLY when the element is in/near the viewport, the tab is visible,
   * not paused, not CSS-hidden, and prefers-reduced-motion is not active.
   */
  function createVisibilityLoop(targetEl, onFrame, opts = {}) {
    let rafId = 0;
    let inView = !("IntersectionObserver" in window);
    let paused = false;
    let forceActive = false;

    const isEligible = () => {
      if (paused || prefersReducedMotion()) return false;
      if (document.visibilityState === "hidden") return false;
      if (!forceActive && !inView) return false;
      if (opts.isHidden && opts.isHidden()) return false;
      return true;
    };

    const step = (now) => {
      rafId = 0;
      if (!isEligible()) return;
      onFrame(now);
      if (isEligible()) {
        rafId = requestAnimationFrame(step);
      }
    };

    const sync = () => {
      if (isEligible()) {
        if (!rafId) {
          if (opts.onResume) opts.onResume(performance.now());
          rafId = requestAnimationFrame(step);
        }
      } else if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };

    if ("IntersectionObserver" in window && targetEl) {
      const io = new IntersectionObserver(
        (entries) => {
          inView = entries.some((e) => e.isIntersecting);
          sync();
        },
        { rootMargin: "140px 0px" }
      );
      io.observe(targetEl);
    }

    document.addEventListener("visibilitychange", sync);
    if (reducedMotionMQ.addEventListener) {
      reducedMotionMQ.addEventListener("change", () => {
        if (prefersReducedMotion()) {
          if (rafId) {
            cancelAnimationFrame(rafId);
            rafId = 0;
          }
          onFrame(performance.now(), true);
        } else {
          sync();
        }
      });
    }
    if (opts.watchResize) {
      window.addEventListener("resize", sync, { passive: true });
    }

    // Render an initial static frame immediately (ensures crisp state under reduced-motion too)
    onFrame(performance.now(), true);
    sync();

    return {
      setPaused(next) {
        paused = !!next;
        sync();
      },
      setForceActive(next) {
        forceActive = !!next;
        sync();
      },
      renderOnce() {
        onFrame(performance.now(), true);
      },
    };
  }

  /* =========================================================================
   * 0. HERO AMBIENT GRAPH CONSTELLATION (Subtle Background Pulses)
   * ========================================================================= */
  (function initHeroAmbient() {
    const svg = document.getElementById("hero-graph-bg");
    const layer = document.getElementById("hero-ambient-packets");
    if (!svg || !layer) return;

    const specs = [
      { id: "hg-l1", color: "#2E87EE", speed: 0.08, phase: 0.0 },
      { id: "hg-l2", color: "#0D9488", speed: 0.09, phase: 0.45 },
      { id: "hg-r1", color: "#6801CA", speed: 0.08, phase: 0.25 },
      { id: "hg-r2", color: "#F56301", speed: 0.09, phase: 0.7 },
    ];
    const items = specs
      .map((s) => {
        const path = document.getElementById(s.id);
        if (!path) return null;
        const dot = svgEl("circle", { r: 3.4, fill: s.color, opacity: "0.45" });
        layer.appendChild(dot);
        return { path, len: path.getTotalLength(), speed: s.speed, phase: s.phase, dot };
      })
      .filter(Boolean);

    createVisibilityLoop(
      svg.closest("section") || svg,
      (now, isStatic) => {
        const t = isStatic && prefersReducedMotion() ? 2.5 : now / 1000;
        for (const it of items) {
          const u = (t * it.speed + it.phase) % 1;
          const pt = it.path.getPointAtLength(u * it.len);
          it.dot.setAttribute("cx", pt.x.toFixed(1));
          it.dot.setAttribute("cy", pt.y.toFixed(1));
          it.dot.setAttribute("opacity", (0.42 * Math.sin(u * Math.PI)).toFixed(2));
        }
      },
      {
        watchResize: true,
        isHidden: () => window.getComputedStyle(svg).display === "none",
      }
    );
  })();

  /* =========================================================================
   * 1. ANIMATED FIGURE 1 — MOTIVATION (1:1 Paper Figure 1 + Live Motion)
   * ========================================================================= */
  (function initMotivation() {
    const svg = document.getElementById("svg-motivation");
    const layer = document.getElementById("mot-particles");
    if (!svg || !layer) return;

    const flowPaths = Array.from(svg.querySelectorAll(".mot-flow-path"));
    const particles = flowPaths.map((path, idx) => {
      const side = path.dataset.side || "left";
      const row = path.dataset.row || "rep";
      const color = path.dataset.color || (side === "right" ? "#6801CA" : "#64748B");
      const len = path.getTotalLength();
      const speed = side === "right" ? (len < 30 ? 0.85 : 0.58) : row === "con" ? 0.22 : 0.3;
      const r = side === "right" ? 3.8 : 3.2;
      const halo = svgEl("circle", { r: r * 1.75, fill: color, opacity: "0.2" });
      const dot = svgEl("circle", { r, fill: color, stroke: "#fff", "stroke-width": "1.1" });
      layer.appendChild(halo);
      layer.appendChild(dot);
      return { path, len, speed, phase: (idx * 0.27) % 1, row, halo, dot };
    });

    const llmIcon = document.getElementById("mot-icon-llm");
    const fxIcon = document.getElementById("mot-icon-fx");
    const upgradeIcon = document.getElementById("mot-icon-upgrade");
    const evictIcon = document.getElementById("mot-icon-evict");
    const xIcon = document.getElementById("mot-icon-x");
    const refreshIcon = document.getElementById("mot-icon-refresh");
    const denseIcon = document.getElementById("mot-icon-dense");

    let activeFilter = "all";

    const loop = createVisibilityLoop(svg, (now, isStatic) => {
      const reduced = isStatic && prefersReducedMotion();
      const t = reduced ? 0.5 : now / 1000;

      for (const p of particles) {
        const u = reduced ? 0.5 : (t * p.speed + p.phase) % 1;
        const pt = p.path.getPointAtLength(u * p.len);
        const dim = activeFilter !== "all" && p.row !== activeFilter;
        const vis = dim ? 0.1 : Math.sin(u * Math.PI);
        p.dot.setAttribute("cx", pt.x.toFixed(1));
        p.dot.setAttribute("cy", pt.y.toFixed(1));
        p.dot.setAttribute("opacity", Math.max(0.05, vis).toFixed(2));
        p.halo.setAttribute("cx", pt.x.toFixed(1));
        p.halo.setAttribute("cy", pt.y.toFixed(1));
        p.halo.setAttribute("opacity", (Math.max(0, vis) * 0.24).toFixed(2));
      }

      if (reduced) {
        if (llmIcon) llmIcon.removeAttribute("transform");
        if (fxIcon) fxIcon.setAttribute("opacity", "1");
        if (upgradeIcon) upgradeIcon.removeAttribute("transform");
        if (evictIcon) evictIcon.setAttribute("opacity", "0.40");
        if (xIcon) xIcon.setAttribute("opacity", "1");
        if (refreshIcon) refreshIcon.removeAttribute("transform");
        if (denseIcon) denseIcon.removeAttribute("transform");
        return;
      }

      if (llmIcon) {
        const bob = Math.sin(t * 2.4) * 2.2;
        llmIcon.setAttribute("transform", `translate(0, ${bob.toFixed(2)})`);
      }
      if (fxIcon) {
        fxIcon.setAttribute("opacity", (0.76 + 0.24 * Math.sin(t * 3.1)).toFixed(2));
      }
      if (upgradeIcon) {
        const lift = -Math.abs(Math.sin(t * 2.6)) * 3.2;
        upgradeIcon.setAttribute("transform", `translate(0, ${lift.toFixed(2)})`);
      }
      if (evictIcon && xIcon) {
        const fade = 0.25 + 0.35 * (0.5 + 0.5 * Math.cos(t * 1.8));
        evictIcon.setAttribute("opacity", fade.toFixed(2));
        xIcon.setAttribute("opacity", (0.65 + 0.35 * Math.sin(t * 3.6)).toFixed(2));
      }
      if (refreshIcon) {
        const deg = (t * 55) % 360;
        refreshIcon.setAttribute("transform", `rotate(${deg.toFixed(1)} 155 705)`);
      }
      if (denseIcon) {
        const sc = 1 + 0.035 * Math.sin(t * 2.2);
        denseIcon.setAttribute("transform", `translate(510 680) scale(${sc.toFixed(3)}) translate(-510 -680)`);
      }
    });

    const btns = Array.from(document.querySelectorAll("#mot-controls .seg-btn"));
    const rows = {
      rep: document.getElementById("mot-row-rep"),
      con: document.getElementById("mot-row-con"),
      evo: document.getElementById("mot-row-evo"),
    };
    const cards = {
      rep: document.getElementById("mot-card-rep"),
      con: document.getElementById("mot-card-con"),
      evo: document.getElementById("mot-card-evo"),
    };

    function setFilter(mode) {
      activeFilter = mode;
      btns.forEach((b) => {
        const isActive = b.dataset.mot === mode;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-pressed", String(isActive));
      });
      Object.entries(rows).forEach(([k, el]) => {
        if (el) el.classList.toggle("dimmed", mode !== "all" && mode !== k);
      });
      Object.entries(cards).forEach(([k, el]) => {
        if (!el) return;
        const isFocus = mode === k;
        el.classList.toggle("active-focus", isFocus);
        el.classList.toggle("dimmed", mode !== "all" && !isFocus);
        el.setAttribute("aria-pressed", String(isFocus));
      });
      loop.renderOnce();
    }

    btns.forEach((btn) => btn.addEventListener("click", () => setFilter(btn.dataset.mot)));
    Object.entries(cards).forEach(([k, el]) => {
      bindActivate(el, () => setFilter(activeFilter === k ? "all" : k));
    });
  })();

  /* =========================================================================
   * 2. ANIMATED FIGURE 2 — 1:1 PAPER 5-STAGE G-SKILL FRAMEWORK + LIVE MOTION
   * ========================================================================= */
  (function initFramework() {
    const svg = document.getElementById("svg-framework");
    const packetLayer = document.getElementById("fw-packets");
    if (!svg || !packetLayer) return;

    const stageWrap = svg.parentElement;
    const figCard = svg.closest(".fig-card");
    const liveDot = figCard ? figCard.querySelector(".live-dot") : null;

    const flowPaths = Array.from(svg.querySelectorAll(".fw-flow-path"));
    const packets = [];
    flowPaths.forEach((path, idx) => {
      const len = path.getTotalLength();
      if (len < 6) return;
      const srcStage = Number(path.dataset.srcStage || path.dataset.stage || 0);
      const tgtStage = Number(path.dataset.tgtStage || srcStage);
      const color = path.dataset.color || "#6801CA";
      const count = len > 240 ? 2 : 1;
      const speed = len > 240 ? 0.34 : len > 90 ? 0.48 : 0.72;
      for (let i = 0; i < count; i++) {
        const halo = svgEl("circle", { r: 8.0, fill: color, opacity: "0.22" });
        const core = svgEl("circle", { r: 4.4, fill: color, stroke: "#fff", "stroke-width": "1.5" });
        packetLayer.appendChild(halo);
        packetLayer.appendChild(core);
        packets.push({ path, len, speed, phase: (i / count + idx * 0.13) % 1, srcStage, tgtStage, halo, core });
      }
    });

    const shortNodes = Array.from(svg.querySelectorAll(".fw-short-node"));
    const helpBars = Array.from(svg.querySelectorAll(".fw-help-bar")).map((el, i) => ({
      el,
      base: parseFloat(el.dataset.baseW || el.getAttribute("width") || "30"),
      phase: i * 0.7,
    }));
    const newNodes = Array.from(svg.querySelectorAll(".fw-new-node"));
    const flames = Array.from(svg.querySelectorAll(".fw-flame"));

    let playing = true;
    let simTime = 0;
    let lastTs = performance.now();
    let focusedStage = 0;

    const loop = createVisibilityLoop(
      stageWrap || svg,
      (now, isStatic) => {
        const reduced = isStatic && prefersReducedMotion();
        if (!isStatic) {
          const dt = Math.min(0.05, Math.max(0, (now - lastTs) / 1000));
          lastTs = now;
          if (playing) simTime += dt;
        }

        for (const p of packets) {
          const u = reduced ? 0.5 : (simTime * p.speed + p.phase) % 1;
          const pt = p.path.getPointAtLength(u * p.len);
          const related = focusedStage === 0 || p.srcStage === focusedStage || p.tgtStage === focusedStage;
          const vis = related ? Math.sin(u * Math.PI) : 0.0;
          p.core.setAttribute("cx", pt.x.toFixed(1));
          p.core.setAttribute("cy", pt.y.toFixed(1));
          p.core.setAttribute("opacity", related ? Math.max(0.06, vis).toFixed(2) : "0");
          p.halo.setAttribute("cx", pt.x.toFixed(1));
          p.halo.setAttribute("cy", pt.y.toFixed(1));
          p.halo.setAttribute("opacity", related ? (Math.max(0, vis) * 0.28).toFixed(2) : "0");
        }

        if (shortNodes.length) {
          const waveIdx = reduced ? -1 : Math.floor((simTime * 2.4) % 5);
          shortNodes.forEach((n, idx) => {
            const active = idx % 5 === waveIdx;
            n.setAttribute("fill-opacity", active ? "0.78" : "0.35");
            n.setAttribute("stroke-width", active ? "3.2" : "2.0");
          });
        }

        helpBars.forEach((b) => {
          const delta = reduced ? 0 : Math.min(6.0, b.base * 0.14) * Math.sin(simTime * 2.1 + b.phase);
          b.el.setAttribute("width", Math.max(6, b.base + delta).toFixed(1));
        });

        newNodes.forEach((n, i) => {
          const op = reduced ? 0.35 : 0.28 + 0.38 * (0.5 + 0.5 * Math.sin(simTime * 2.6 + i * 0.6));
          n.setAttribute("fill-opacity", op.toFixed(2));
        });

        flames.forEach((f, i) => {
          const op = reduced ? 1 : 0.78 + 0.22 * Math.sin(simTime * 5.2 + i * 1.4);
          f.setAttribute("opacity", op.toFixed(2));
        });
      },
      {
        onResume: (now) => {
          lastTs = now;
        },
      }
    );

    const narratives = {
      0: {
        tag: "Closed Loop",
        bg: "var(--purple-tint)",
        fg: "var(--purple-deep)",
        text: "Rollout trajectories merge into per-task graphs (Stage 1), derive shortest-path Task Skills (Stage 2) and helpfulness-ranked Step Skills (Stage 3), evolve in place as new rollouts arrive (Stage 4), and guide RL training via BM25 retrieval (Stage 5).",
      },
      1: {
        tag: "Stage 1 · Aggregation",
        bg: "var(--blue-tint)",
        fg: "var(--blue-deep)",
        text: "Multiple rollouts for the same task merge shared environment states into one persistent directed state-transition graph G = (S, E), preserving cross-trajectory branching and shared subgoals.",
      },
      2: {
        tag: "Stage 2 · Task Skill",
        bg: "var(--orange-tint)",
        fg: "var(--orange-deep)",
        text: "Reverse BFS from the terminal success node s* computes exact shortest goal distances d(s). Extracting a minimum-length path from s1 to s* yields a concise Task Skill, often shorter than any single observed rollout.",
      },
      3: {
        tag: "Stage 3 · Step Skill",
        bg: "var(--purple-tint)",
        fg: "var(--purple-deep)",
        text: "For every goal-reaching state s, observed actions are scored by helpfulness H(s, a) = d(s) - d(s') and ranked into a Top-K Step Skill, giving fine-grained state-level action guidance.",
      },
      4: {
        tag: "Stage 4 · Skill Evolution",
        bg: "var(--teal-tint)",
        fg: "var(--teal-deep)",
        text: "New rollout groups expand each persistent graph incrementally. Reverse BFS recomputes distances in milliseconds so Task Skills shorten and Step Skill action bars expand or re-rank in place.",
      },
      5: {
        tag: "Stage 5 · Agentic RL Loop",
        bg: "var(--red-tint)",
        fg: "var(--red-deep)",
        text: "During interaction, BM25 retrieves relevant Task and Step Skills from other tasks (excluding the current task graph) to condition the policy. New rollouts feed back into Stage 1, co-evolving skills and policy.",
      },
    };

    const stageBtns = Array.from(document.querySelectorAll("#fw-stage-btns .seg-btn"));
    const stageGroups = [1, 2, 3, 4, 5].map((i) => document.getElementById(`fw-stage-${i}`));
    const connItems = Array.from(svg.querySelectorAll(".fw-conn-item"));
    const legendGroup = document.getElementById("fw-legend");
    const narrativeBox = document.getElementById("fw-narrative");

    function selectStage(stage) {
      focusedStage = stage;
      stageBtns.forEach((b) => {
        const isActive = Number(b.dataset.stage) === stage;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-pressed", String(isActive));
      });
      stageGroups.forEach((g, idx) => {
        if (!g) return;
        const isSelected = idx + 1 === stage;
        g.classList.toggle("dimmed", stage !== 0 && !isSelected);
        g.setAttribute("aria-pressed", String(isSelected));
      });
      if (legendGroup) legendGroup.classList.toggle("dimmed", stage !== 0);
      connItems.forEach((item) => {
        const src = Number(item.dataset.srcStage || 0);
        const tgt = Number(item.dataset.tgtStage || 0);
        const related = stage === 0 || src === stage || tgt === stage;
        item.classList.toggle("dimmed", !related);
      });
      const info = narratives[stage];
      if (narrativeBox && info) {
        narrativeBox.innerHTML = `<div class="stage-narrative-text"><span class="stage-tag" style="background:${info.bg}; color:${info.fg};">${info.tag}</span>${info.text}</div>`;
      }
      loop.renderOnce();
    }

    stageBtns.forEach((b) => b.addEventListener("click", () => selectStage(Number(b.dataset.stage))));
    stageGroups.forEach((g, idx) => {
      bindActivate(g, () => selectStage(focusedStage === idx + 1 ? 0 : idx + 1));
    });

    const playBtn = document.getElementById("fw-play-btn");
    if (playBtn) {
      playBtn.addEventListener("click", () => {
        playing = !playing;
        playBtn.textContent = playing ? "Pause" : "Play";
        playBtn.setAttribute("aria-pressed", String(!playing));
        if (liveDot) liveDot.classList.toggle("paused", !playing);
        loop.setPaused(!playing);
      });
    }

    // Fullscreen Lightbox for Figure 2
    const zoomBtn = document.getElementById("fw-zoom-btn");
    const lightbox = document.getElementById("fw-lightbox");
    const lightboxBody = document.getElementById("fw-lightbox-body");
    const lightboxClose = document.getElementById("fw-lightbox-close");
    let lastFocusedBeforeModal = null;

    function openLightbox() {
      if (!lightbox || !lightboxBody || !stageWrap) return;
      lastFocusedBeforeModal = document.activeElement;
      lightboxBody.appendChild(svg);
      lightbox.hidden = false;
      document.body.style.overflow = "hidden";
      loop.setForceActive(true);
      if (lightboxClose) lightboxClose.focus();
    }

    function closeLightbox() {
      if (!lightbox || lightbox.hidden || !stageWrap) return;
      stageWrap.appendChild(svg);
      lightbox.hidden = true;
      document.body.style.overflow = "";
      loop.setForceActive(false);
      if (lastFocusedBeforeModal && lastFocusedBeforeModal.focus) {
        lastFocusedBeforeModal.focus();
      }
    }

    if (zoomBtn) zoomBtn.addEventListener("click", openLightbox);
    if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
    if (lightbox) {
      lightbox.addEventListener("click", (e) => {
        if (e.target === lightbox) closeLightbox();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !lightbox.hidden) closeLightbox();
      });
    }
  })();

  /* =========================================================================
   * 3. ANIMATED FIGURE 3 — LIVE ALFWORLD EVOLUTION WALKTHROUGH
   * ========================================================================= */
  (function initEvoCase() {
    const svg = document.getElementById("svg-evo-case");
    const pktLayer = document.getElementById("ec-packets");
    if (!svg || !pktLayer) return;

    const evoCard = svg.closest(".fig-card");
    const oldTop = document.getElementById("ec-edge-old-top");
    const oldBot = document.getElementById("ec-edge-old-bot");
    const newTop = document.getElementById("ec-edge-new-top");
    const newBot = document.getElementById("ec-edge-new-bot");

    const newEls = [
      document.getElementById("ec-new-branch"),
      document.getElementById("ec-node-countertop"),
      document.getElementById("ec-new-callout"),
      document.getElementById("ec-new-len"),
    ];
    const startD = document.getElementById("ec-start-d");
    const oldBg = document.getElementById("ec-old-badge-bg");
    const oldTxt = document.getElementById("ec-old-badge-txt");
    const pillTask = document.getElementById("ec-pill-task");
    const pillStep = document.getElementById("ec-pill-step");
    const cardR1 = document.getElementById("ec-card-r1");
    const cardR2 = document.getElementById("ec-card-r2");
    const btns = Array.from(document.querySelectorAll("#evo-controls .seg-btn"));

    const pktOld = svgEl("circle", { r: 5.5, fill: "#64748B", stroke: "#fff", "stroke-width": "1.5" });
    const pktNew = svgEl("circle", { r: 6.0, fill: "#0D9488", stroke: "#fff", "stroke-width": "1.5" });
    pktLayer.appendChild(pktOld);
    pktLayer.appendChild(pktNew);

    function setPillText(el, lead, body) {
      if (!el) return;
      el.textContent = "";
      const span = svgEl("tspan", { class: "svg-display" });
      span.textContent = lead;
      el.appendChild(span);
      el.appendChild(document.createTextNode(body));
    }

    let mode = "auto";
    let currentRound = 2;
    let autoElapsed = 3.6;
    let lastTs = performance.now();
    let userHovering = false;

    function applyRound(r) {
      currentRound = r;
      const showNew = r === 2;
      newEls.forEach((el) => {
        if (el) el.style.opacity = showNew ? "1" : "0.14";
      });
      if (cardR1 && cardR2) {
        cardR1.style.opacity = showNew ? "0.72" : "1";
        cardR1.style.boxShadow = showNew ? "none" : "0 4px 16px rgba(46, 135, 238, 0.16)";
        cardR1.style.transform = showNew ? "translateX(0)" : "translateX(3px)";
        cardR1.setAttribute("aria-pressed", String(!showNew));
        cardR2.style.opacity = showNew ? "1" : "0.52";
        cardR2.style.boxShadow = showNew ? "0 4px 16px rgba(13, 148, 136, 0.18)" : "none";
        cardR2.style.transform = showNew ? "translateX(3px)" : "translateX(0)";
        cardR2.setAttribute("aria-pressed", String(showNew));
      }
      if (startD) startD.textContent = showNew ? "d = 8 \u2192 6" : "d = 8";
      if (oldBg && oldTxt) {
        if (showNew) {
          oldBg.setAttribute("fill", "#FEF2F2");
          oldBg.setAttribute("stroke", "#F87171");
          oldTxt.setAttribute("fill", "#B91C1C");
          oldTxt.textContent = "H: +1 \u2192 \u22121";
        } else {
          oldBg.setAttribute("fill", "#EFF6FF");
          oldBg.setAttribute("stroke", "#2E87EE");
          oldTxt.setAttribute("fill", "#1D4ED8");
          oldTxt.textContent = "H = +1";
        }
      }
      setPillText(
        pillTask,
        showNew ? "Task Skill:" : "Task Skill (Round 1):",
        showNew ? " 8 \u2192 6 actions (cabinet \u2192 countertop)" : " 8 actions via cabinet"
      );
      setPillText(
        pillStep,
        showNew ? "Step Skill (s\u2081):" : "Step Skill (s\u2081, Round 1):",
        showNew ? " countertop (+1) > cabinet (\u22121)" : " cabinet (+1)"
      );
      pktNew.setAttribute("visibility", showNew ? "visible" : "hidden");
    }

    function setMode(nextMode) {
      mode = nextMode;
      btns.forEach((x) => {
        const isActive = x.dataset.evo === nextMode;
        x.classList.toggle("active", isActive);
        x.classList.toggle("teal", isActive);
        x.setAttribute("aria-pressed", String(isActive));
      });
      if (mode === "r1") applyRound(1);
      if (mode === "r2") applyRound(2);
    }

    const oldLen1 = oldTop.getTotalLength();
    const oldLen2 = oldBot.getTotalLength();
    const newLen1 = newTop.getTotalLength();
    const newLen2 = newBot.getTotalLength();

    function moveAlongTwo(dot, p1, l1, p2, l2, u) {
      const pt =
        u < 0.5
          ? p1.getPointAtLength((u / 0.5) * l1)
          : p2.getPointAtLength(((u - 0.5) / 0.5) * l2);
      dot.setAttribute("cx", pt.x.toFixed(1));
      dot.setAttribute("cy", pt.y.toFixed(1));
    }

    applyRound(2);

    const loop = createVisibilityLoop(
      evoCard || svg,
      (now, isStatic) => {
        const reduced = isStatic && prefersReducedMotion();
        if (!isStatic) {
          const dt = Math.min(0.05, Math.max(0, (now - lastTs) / 1000));
          lastTs = now;
          if (mode === "auto" && !userHovering) {
            autoElapsed += dt;
            const phase = autoElapsed % 7.2 < 3.2 ? 1 : 2;
            if (phase !== currentRound) applyRound(phase);
          }
        }
        const t = reduced ? 0.85 : now / 1000;
        moveAlongTwo(pktOld, oldTop, oldLen1, oldBot, oldLen2, (t * 0.34) % 1);
        if (currentRound === 2) {
          moveAlongTwo(pktNew, newTop, newLen1, newBot, newLen2, (t * 0.44 + 0.2) % 1);
        }
      },
      {
        onResume: (now) => {
          lastTs = now;
        },
      }
    );

    if (evoCard) {
      evoCard.addEventListener("pointerenter", () => {
        userHovering = true;
      });
      evoCard.addEventListener("pointerleave", () => {
        userHovering = false;
      });
      evoCard.addEventListener("focusin", () => {
        userHovering = true;
      });
      evoCard.addEventListener("focusout", (e) => {
        if (!evoCard.contains(e.relatedTarget)) userHovering = false;
      });
    }

    btns.forEach((b) => {
      b.addEventListener("click", () => {
        setMode(b.dataset.evo);
        loop.renderOnce();
      });
    });

    bindActivate(cardR1, () => {
      setMode("r1");
      loop.renderOnce();
    });
    bindActivate(cardR2, () => {
      setMode("r2");
      loop.renderOnce();
    });
  })();

  /* =========================================================================
   * 4. INTERACTIVE MAIN RESULTS & ABLATIONS (Exact Table 1 & Table 2 Data)
   * ========================================================================= */
  (function initResults() {
    const MAIN_DATA = {
      qwen25: {
        label: "Qwen2.5-3B-Instruct",
        groups: [
          {
            title: "w/o RL Training",
            rows: [
              { name: "Base Model", color: "#94A3B8", alf: [22.4, 1.6], ws_s: [6.1, 1.3], ws_r: [2.5, 1.8], sub: [55.4, 11.1, 6.4, 32.3, 8.8, 7.5] },
            ],
          },
          {
            title: "GRPO-based Methods",
            rows: [
              { name: "GRPO", color: "#64748B", alf: [76.9, 3.0], ws_s: [74.9, 3.3], ws_r: [62.8, 3.4], sub: [93.7, 93.3, 66.4, 64.6, 81.3, 48.3] },
              { name: "SkillRL", color: "#F56301", alf: [66.1, 1.8], ws_s: [70.4, 2.3], ws_r: [55.3, 2.1], sub: [77.1, 76.3, 68.8, 61.5, 47.5, 50.8] },
              { name: "D2Skill", color: "#2E87EE", alf: [72.4, 1.6], ws_s: [71.9, 2.4], ws_r: [54.4, 4.7], sub: [89.1, 77.8, 60.8, 67.7, 75.0, 55.0] },
              { name: "Skill1", color: "#0D9488", alf: [82.9, 0.7], ws_s: [50.4, 2.1], ws_r: [37.8, 2.3], sub: [96.6, 94.1, 58.4, 66.2, 93.8, 77.5] },
              { name: "G-Skill w/ GRPO", color: "#6801CA", ours: true, alf: [83.4, 1.2], ws_s: [92.6, 2.0], ws_r: [89.4, 2.0], sub: [84.0, 86.7, 81.6, 76.9, 85.0, 83.3] },
            ],
          },
          {
            title: "GraphGPO-based Methods",
            rows: [
              { name: "GraphGPO", color: "#475569", alf: [86.1, 2.1], ws_s: [83.3, 1.9], ws_r: [73.8, 2.5], sub: [93.7, 94.8, 83.2, 69.2, 77.5, 83.3] },
              { name: "G-Skill w/ GraphGPO", color: "#6801CA", ours: true, alf: [87.9, 0.9], ws_s: [97.0, 1.1], ws_r: [92.8, 1.4], sub: [88.6, 92.6, 90.4, 86.2, 91.3, 77.5] },
            ],
          },
        ],
      },
      qwen3: {
        label: "Qwen3-4B-Instruct-2507",
        groups: [
          {
            title: "w/o RL Training",
            rows: [
              { name: "Base Model", color: "#94A3B8", alf: [26.0, 1.0], ws_s: [16.4, 5.0], ws_r: [3.4, 1.7], sub: [58.9, 13.3, 6.4, 23.1, 32.5, 10.0] },
            ],
          },
          {
            title: "GRPO-based Methods",
            rows: [
              { name: "GRPO", color: "#64748B", alf: [38.7, 2.3], ws_s: [60.5, 15.9], ws_r: [48.4, 10.5], sub: [80.0, 23.7, 15.2, 21.5, 43.8, 25.8] },
              { name: "SkillRL", color: "#F56301", alf: [61.3, 4.2], ws_s: [65.3, 10.8], ws_r: [53.4, 8.5], sub: [81.7, 60.0, 59.2, 76.9, 36.3, 43.3] },
              { name: "D2Skill", color: "#2E87EE", alf: [64.3, 1.2], ws_s: [59.8, 5.5], ws_r: [45.3, 4.6], sub: [88.6, 75.6, 55.2, 56.9, 71.3, 25.0] },
              { name: "Skill1", color: "#0D9488", alf: [49.4, 1.9], ws_s: [23.3, 2.7], ws_r: [10.6, 2.6], sub: [64.6, 41.5, 38.4, 56.9, 53.8, 40.8] },
              { name: "G-Skill w/ GRPO", color: "#6801CA", ours: true, alf: [77.6, 2.3], ws_s: [86.7, 1.5], ws_r: [74.7, 2.8], sub: [89.1, 83.7, 76.0, 49.2, 73.8, 73.3] },
            ],
          },
          {
            title: "GraphGPO-based Methods",
            rows: [
              { name: "GraphGPO", color: "#475569", alf: [88.3, 0.8], ws_s: [65.0, 2.4], ws_r: [55.3, 1.4], sub: [97.1, 93.3, 78.4, 81.5, 83.8, 86.7] },
              { name: "G-Skill w/ GraphGPO", color: "#6801CA", ours: true, alf: [91.9, 1.1], ws_s: [91.6, 1.6], ws_r: [83.4, 0.9], sub: [96.6, 94.8, 78.4, 100.0, 86.3, 95.0] },
            ],
          },
        ],
      },
    };

    const ABLATION_DATA = [
      { name: "GRPO", color: "#64748B", comp: ["–", "–", "–", "–", "–"], alf: [76.9, 3.0], score: [74.9, 3.3], succ: [62.8, 3.4] },
      { name: "Single-Trajectory Skill", color: "#2E87EE", comp: ["–", "✓", "–", "–", "BM25"], alf: [73.4, 2.7], score: [90.1, 0.8], succ: [85.3, 0.9] },
      { name: "G-Skill (Full)", color: "#6801CA", ours: true, comp: ["✓", "✓", "✓", "✓", "BM25"], alf: [83.4, 1.2], score: [92.6, 2.0], succ: [89.4, 2.0] },
      { name: "w/o Task Skill", color: "#9333EA", comp: ["✓", "–", "✓", "✓", "BM25"], alf: [70.4, 2.4], score: [89.6, 3.9], succ: [84.1, 2.8] },
      { name: "w/o Step Skill", color: "#F56301", comp: ["✓", "✓", "–", "✓", "BM25"], alf: [76.4, 3.1], score: [91.4, 1.3], succ: [84.1, 2.8] },
      { name: "w/o Graph Evolution", color: "#0D9488", comp: ["✓", "✓", "✓", "–", "BM25"], alf: [79.6, 1.8], score: [89.3, 1.4], succ: [82.5, 1.3] },
      { name: "w/ Random Retrieval", color: "#F87171", comp: ["✓", "✓", "✓", "✓", "Random"], alf: [75.7, 2.8], score: [75.1, 3.6], succ: [69.1, 3.7] },
    ];

    let view = "main";
    let modelKey = "qwen25";
    let metricKey = "alfworld";
    let hasRevealed = false;

    const chartEl = document.getElementById("results-chart");
    const tableWrap = document.getElementById("results-table-wrap");
    const subControls = document.getElementById("res-sub-controls");
    const modelTabs = document.getElementById("res-model-tabs");
    const metricTabs = document.getElementById("res-metric-tabs");
    const captionEl = document.getElementById("results-caption");
    if (!chartEl || !tableWrap) return;

    function renderBarRow(name, color, mean, sd, ours) {
      const left = Math.max(0, mean - sd);
      const right = Math.min(100, mean + sd);
      return `
        <div class="bar-row">
          <div class="bar-name ${ours ? "ours" : ""}">
            <span class="bar-dot" style="background:${color};"></span>
            <span>${name}</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" data-w="${mean}" style="width:0%; background:${ours ? "linear-gradient(90deg, #7C3AED, #6801CA)" : color}; opacity:${ours ? "1" : "0.78"};"></div>
            <div class="bar-whisker" data-l="${left}" data-w="${Math.max(0.4, right - left)}" style="left:0%; width:0%;"></div>
          </div>
          <div class="bar-val ${ours ? "ours" : ""}">${mean.toFixed(1)} <span class="sd">&plusmn;${sd.toFixed(1)}</span></div>
        </div>
      `;
    }

    function applyBarWidths() {
      chartEl.querySelectorAll(".bar-fill").forEach((el) => {
        el.style.width = el.dataset.w + "%";
      });
      chartEl.querySelectorAll(".bar-whisker").forEach((el) => {
        el.style.left = el.dataset.l + "%";
        el.style.width = el.dataset.w + "%";
      });
    }

    function animateBars() {
      if (!hasRevealed) return;
      requestAnimationFrame(applyBarWidths);
    }

    function render() {
      if (view === "ablation") {
        subControls.style.display = "flex";
        if (modelTabs) modelTabs.style.display = "none";
        metricTabs.style.display = "inline-flex";
        const ablField = metricKey === "alfworld" ? "alf" : metricKey === "webshop_score" ? "score" : "succ";
        const ablLabel =
          metricKey === "alfworld"
            ? "ALFWorld All (%)"
            : metricKey === "webshop_score"
            ? "WebShop Score (0–100)"
            : "WebShop Success Rate (%)";
        let html = `<div class="bar-row group-header">${ablLabel} &middot; Qwen2.5-3B + GRPO Ablations</div>`;
        for (const r of ABLATION_DATA) {
          html += renderBarRow(r.name, r.color, r[ablField][0], r[ablField][1], r.ours);
        }
        chartEl.innerHTML = html;
        animateBars();

        tableWrap.innerHTML = `
          <table class="data-table ablation-table">
            <thead>
              <tr><th><span class="col-method">Method</span></th><th>Graph Agg.</th><th>Task</th><th>Step</th><th>Evolution</th><th>Retrieval</th><th>ALFWorld All</th><th>WebShop Score</th><th>WebShop Succ.</th></tr>
            </thead>
            <tbody>
              ${ABLATION_DATA.map((r) => `
                <tr class="${r.ours ? "ours-row" : ""}">
                  <td><span class="col-method">${r.name}</span></td>
                  <td>${r.comp[0]}</td><td>${r.comp[1]}</td><td>${r.comp[2]}</td><td>${r.comp[3]}</td><td>${r.comp[4]}</td>
                  <td><strong>${r.alf[0].toFixed(1)}</strong> <span class="table-sd">&plusmn;${r.alf[1].toFixed(1)}</span></td>
                  <td><strong>${r.score[0].toFixed(1)}</strong> <span class="table-sd">&plusmn;${r.score[1].toFixed(1)}</span></td>
                  <td><strong>${r.succ[0].toFixed(1)}</strong> <span class="table-sd">&plusmn;${r.succ[1].toFixed(1)}</span></td>
                </tr>
              `).join("")}
            </tbody>
          </table>`;
        tableWrap.scrollLeft = 0;
        syncScrollableTable(tableWrap);
        captionEl.innerHTML = "<strong>Table 2 (Ablations):</strong> On ALFWorld, graph-derived Task Skills outperform single-trajectory skills (76.4% vs. 73.4%), while only combining Task and Step Skills clears GRPO (83.4% vs. 76.9%; w/o Task drops to 70.4%). Freezing graphs drops ALFWorld to 79.6% and WebShop to 82.5%, and random retrieval erases gains on both benchmarks.";
        return;
      }

      subControls.style.display = "flex";
      if (modelTabs) modelTabs.style.display = "inline-flex";
      metricTabs.style.display = view === "subtasks" ? "none" : "inline-flex";
      const data = MAIN_DATA[modelKey];

      if (view === "subtasks") {
        const cats = ["Pick", "Clean", "Cool", "Look", "Heat", "Pick2"];
        const grpoOurs = data.groups[1].rows.find((r) => r.ours);
        const ggOurs = data.groups[2].rows.find((r) => r.ours);
        const grpoBase = data.groups[1].rows[0];
        const ggBase = data.groups[2].rows[0];

        const series = [
          { row: grpoBase, bg: "#94A3B8", fg: "#64748B", weight: 500, label: "GRPO" },
          { row: grpoOurs, bg: "#2E87EE", fg: "#1D4ED8", weight: 600, label: "G-Skill w/ GRPO" },
          { row: ggBase, bg: "#475569", fg: "#475569", weight: 500, label: "GraphGPO" },
          { row: ggOurs, bg: "#6801CA", fg: "#581C87", weight: 700, label: "G-Skill w/ GraphGPO" },
        ];

        let html = `<div class="bar-row group-header">${data.label} &middot; ALFWorld Per-Family Success Rate (%)</div>`;
        cats.forEach((cat, idx) => {
          html += `
            <div class="bar-row subtask-row">
              <div class="bar-name ours">${cat}</div>
              <div class="subtask-bars">
                ${series
                  .map((s) => {
                    const val = s.row.sub[idx];
                    return `
                      <div class="subtask-item">
                        <div class="bar-track">
                          <div class="bar-fill" data-w="${val}" style="width:0%; background:${s.bg};" title="${s.label}: ${val.toFixed(1)}%"></div>
                        </div>
                        <span class="subtask-num" style="color:${s.fg}; font-weight:${s.weight};">${val.toFixed(1)}</span>
                      </div>`;
                  })
                  .join("")}
              </div>
            </div>`;
        });
        html += `<div class="subtask-legend">
          ${series.map((s) => `<span><span class="bar-dot" style="background:${s.bg};"></span>${s.label}</span>`).join("")}
        </div>`;
        chartEl.innerHTML = html;
        animateBars();
      } else {
        const field = metricKey === "alfworld" ? "alf" : metricKey === "webshop_score" ? "ws_s" : "ws_r";
        let html = "";
        for (const grp of data.groups) {
          html += `<div class="bar-row group-header">${data.label} &middot; ${grp.title}</div>`;
          for (const r of grp.rows) {
            html += renderBarRow(r.name, r.color, r[field][0], r[field][1], r.ours);
          }
        }
        chartEl.innerHTML = html;
        animateBars();
      }

      const allRows = data.groups
        .map(
          (grp) => `
        <tr class="subhead"><td colspan="10"><span class="subhead-label">${grp.title}</span></td></tr>
        ${grp.rows
          .map(
            (r) => `
          <tr class="${r.ours ? "ours-row" : ""}">
            <td><span class="col-method">${r.name}</span></td>
            ${r.sub.map((v) => `<td>${v.toFixed(1)}</td>`).join("")}
            <td><strong>${r.alf[0].toFixed(1)}</strong> <span class="table-sd">&plusmn;${r.alf[1].toFixed(1)}</span></td>
            <td><strong>${r.ws_s[0].toFixed(1)}</strong> <span class="table-sd">&plusmn;${r.ws_s[1].toFixed(1)}</span></td>
            <td><strong>${r.ws_r[0].toFixed(1)}</strong> <span class="table-sd">&plusmn;${r.ws_r[1].toFixed(1)}</span></td>
          </tr>
        `
          )
          .join("")}
      `
        )
        .join("");

      tableWrap.innerHTML = `
        <table class="data-table main-results-table">
          <thead>
            <tr>
              <th><span class="col-method">Method <span class="th-model-sub">(${data.label})</span></span></th>
              <th>Pick</th><th>Clean</th><th>Cool</th><th>Look</th><th>Heat</th><th>Pick2</th>
              <th>ALFWorld All</th><th>WebShop Score</th><th>WebShop Succ.</th>
            </tr>
          </thead>
          <tbody>${allRows}</tbody>
        </table>`;
      tableWrap.scrollLeft = 0;
      syncScrollableTable(tableWrap);
      captionEl.innerHTML = "<strong>Table 1 (Interactive):</strong> Five-seed test means &plusmn; SD. G-Skill achieves the highest overall success in both GRPO and GraphGPO groups across both benchmarks and backbones.";
    }

    const viewBtns = Array.from(document.querySelectorAll("#res-view-tabs .seg-btn"));
    const modelBtns = Array.from(document.querySelectorAll("#res-model-tabs .seg-btn"));
    const metricBtns = Array.from(document.querySelectorAll("#res-metric-tabs .seg-btn"));

    viewBtns.forEach((b) => {
      b.addEventListener("click", () => {
        setGroupPressed(viewBtns, b);
        view = b.dataset.view;
        hasRevealed = true;
        render();
      });
    });
    modelBtns.forEach((b) => {
      b.addEventListener("click", () => {
        setGroupPressed(modelBtns, b);
        modelKey = b.dataset.model;
        hasRevealed = true;
        render();
      });
    });
    metricBtns.forEach((b) => {
      b.addEventListener("click", () => {
        setGroupPressed(metricBtns, b);
        metricKey = b.dataset.metric;
        hasRevealed = true;
        render();
      });
    });

    render();
    onFirstVisible(chartEl, () => {
      hasRevealed = true;
      animateBars();
    });
  })();

  /* =========================================================================
   * 4B. INTERACTIVE FIGURE 4 — SHARED-PCA REFERENCE TASK DISTRIBUTIONS
   * ========================================================================= */
  (function initFig4Pca() {
    const DATA = window.GSKILL_FIG4_DATA;
    if (!DATA) return;

    const gridEl = document.getElementById("pca-grid");
    const canvases = {
      d2: document.getElementById("pca-canvas-d2"),
      s1: document.getElementById("pca-canvas-s1"),
      gs: document.getElementById("pca-canvas-gs"),
    };
    if (!canvases.d2 || !canvases.s1 || !canvases.gs) return;

    const axesLabel = document.getElementById("pca-axes-label");
    const subEls = {
      d2: document.getElementById("pca-sub-d2"),
      s1: document.getElementById("pca-sub-s1"),
      gs: document.getElementById("pca-sub-gs"),
    };
    const testTagEl = document.getElementById("pca-test-tag");
    const testCounterEl = document.getElementById("pca-test-counter");
    const testTextEl = document.getElementById("pca-test-text");
    const nnGridEl = document.getElementById("pca-nn-grid");
    const prevBtn = document.getElementById("pca-prev-btn");
    const nextBtn = document.getElementById("pca-next-btn");
    const randBtn = document.getElementById("pca-rand-btn");
    const pinBtn = document.getElementById("pca-pin-btn");

    const BANK_META = {
      d2: { rgb: "46, 135, 238", hex: "#2E87EE", deep: "#1D4ED8", ours: false },
      s1: { rgb: "13, 148, 136", hex: "#0D9488", deep: "#065F46", ours: false },
      gs: { rgb: "104, 1, 202", hex: "#6801CA", deep: "#581C87", ours: true },
    };

    const panelState = {
      d2: { w: 0, h: 0, dpr: 1, cache: document.createElement("canvas"), cacheReady: false },
      s1: { w: 0, h: 0, dpr: 1, cache: document.createElement("canvas"), cacheReady: false },
      gs: { w: 0, h: 0, dpr: 1, cache: document.createElement("canvas"), cacheReady: false },
    };

    let env = "webshop";
    let activeTestIdx = DATA[env].defaultTest || 0;
    let pinned = false;
    let morphStart = performance.now();
    const MORPH_MS = 560;

    function project(x, y, bounds, w, h) {
      const [xmin, xmax, ymin, ymax] = bounds;
      const pad = 12;
      const px = pad + ((x - xmin) / (xmax - xmin)) * (w - pad * 2);
      const py = pad + (1 - (y - ymin) / (ymax - ymin)) * (h - pad * 2);
      return [px, py];
    }

    function invalidateCaches() {
      ["d2", "s1", "gs"].forEach((bk) => {
        panelState[bk].cacheReady = false;
      });
    }

    function measurePanel(bk) {
      const canvas = canvases[bk];
      const st = panelState[bk];
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return false;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.round(rect.width * dpr);
      const ch = Math.round(rect.height * dpr);
      if (canvas.width !== cw || canvas.height !== ch || st.w !== rect.width || st.h !== rect.height || st.dpr !== dpr) {
        canvas.width = cw;
        canvas.height = ch;
        st.cache.width = cw;
        st.cache.height = ch;
        st.w = rect.width;
        st.h = rect.height;
        st.dpr = dpr;
        st.cacheReady = false;
      }
      return true;
    }

    function drawStaticBase(ctx, bk, ease) {
      const cfg = DATA[env];
      const bank = cfg.banks[bk];
      const meta = BANK_META[bk];
      const st = panelState[bk];
      const { w, h, dpr } = st;
      const bounds = cfg.bounds;

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const [ox, oy] = project(0, 0, bounds, w, h);

      // Origin crosshairs
      ctx.strokeStyle = "#E2E8F0";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ox, 0);
      ctx.lineTo(ox, h);
      ctx.moveTo(0, oy);
      ctx.lineTo(w, oy);
      ctx.stroke();

      // Reference description dots
      const pts = bank.pts;
      const nPts = pts.length / 2;
      const dotR = env === "webshop" ? (bk === "gs" ? 3.2 : 3.6) : 3.1;
      const dotAlpha = bk === "gs" ? 0.34 : bk === "s1" && env === "alfworld" ? 0.38 : 0.46;
      ctx.fillStyle = `rgba(${meta.rgb}, ${dotAlpha})`;
      for (let i = 0; i < nPts; i++) {
        const [tx, ty] = project(pts[i * 2], pts[i * 2 + 1], bounds, w, h);
        const px = ease < 1 ? ox + (tx - ox) * ease : tx;
        const py = ease < 1 ? oy + (ty - oy) * ease : ty;
        ctx.beginPath();
        ctx.arc(px, py, dotR, 0, Math.PI * 2);
        ctx.fill();
      }

      // Unseen test description hollow diamonds
      const tests = cfg.tests;
      const dSize = 3.9;
      ctx.strokeStyle = "rgba(30, 41, 59, 0.78)";
      ctx.lineWidth = 1.15;
      for (let i = 0; i < tests.length; i++) {
        const [px, py] = project(tests[i].x, tests[i].y, bounds, w, h);
        ctx.beginPath();
        ctx.moveTo(px, py - dSize);
        ctx.lineTo(px + dSize, py);
        ctx.lineTo(px, py + dSize);
        ctx.lineTo(px - dSize, py);
        ctx.closePath();
        ctx.stroke();
      }

      ctx.restore();
    }

    function updatePinUI() {
      if (testTagEl) {
        testTagEl.textContent = pinned ? "\u25C7 Pinned Test Task" : "\u25C7 Active Test Task";
        testTagEl.classList.toggle("pinned", pinned);
      }
      if (pinBtn) {
        pinBtn.textContent = pinned ? "Unpin" : "Pin";
        pinBtn.classList.toggle("active", pinned);
        pinBtn.setAttribute("aria-pressed", String(pinned));
      }
    }

    function updateInspector() {
      const cfg = DATA[env];
      const item = cfg.tests[activeTestIdx];
      if (!item) return;
      updatePinUI();
      if (testCounterEl) {
        testCounterEl.textContent = `#${activeTestIdx + 1} / ${cfg.tests.length}`;
      }
      if (testTextEl) testTextEl.textContent = item.t;
      if (nnGridEl) {
        nnGridEl.innerHTML = ["d2", "s1", "gs"]
          .map((bk) => {
            const bank = cfg.banks[bk];
            const meta = BANK_META[bk];
            const [, dist, refText] = item.nn[bk];
            const safeRef = escapeHtml(refText);
            return `
              <div class="pca-nn-card ${meta.ours ? "ours" : ""}" role="button" tabindex="0" aria-expanded="false" style="border-top-color:${meta.hex};" title="Click to expand or collapse full reference text">
                <div class="pca-nn-head">
                  <span class="pca-nn-name" style="color:${meta.deep};">${bank.name}</span>
                  <span class="pca-nn-sim" style="color:${meta.deep};">PCA dist ${dist.toFixed(3)}</span>
                </div>
                <div class="pca-nn-text">${safeRef}</div>
              </div>
            `;
          })
          .join("");
        nnGridEl.querySelectorAll(".pca-nn-card").forEach((card) => {
          bindActivate(card, () => {
            const exp = card.classList.toggle("expanded");
            card.setAttribute("aria-expanded", String(exp));
          });
        });
      }
    }

    function drawPanel(bk, now, isStatic) {
      const st = panelState[bk];
      if (!st.w || !st.h) {
        if (!measurePanel(bk)) return;
      }

      const canvas = canvases[bk];
      const cfg = DATA[env];
      const bank = cfg.banks[bk];
      const meta = BANK_META[bk];
      const ctx = canvas.getContext("2d");
      const { w, h, dpr } = st;
      const bounds = cfg.bounds;

      const reduced = isStatic && prefersReducedMotion();
      const rawP = reduced ? 1 : Math.min(1, (now - morphStart) / MORPH_MS);
      const ease = 1 - Math.pow(1 - rawP, 3);

      if (ease < 1) {
        drawStaticBase(ctx, bk, ease);
      } else {
        if (!st.cacheReady) {
          drawStaticBase(st.cache.getContext("2d"), bk, 1);
          st.cacheReady = true;
        }
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(st.cache, 0, 0);
        ctx.restore();
      }

      // Spotlight active test diamond & nearest stored reference
      const active = cfg.tests[activeTestIdx];
      if (!active) return;

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const [ax, ay] = project(active.x, active.y, bounds, w, h);
      const [nnIdx] = active.nn[bk];
      const pts = bank.pts;
      const [rx, ry] = project(pts[nnIdx * 2], pts[nnIdx * 2 + 1], bounds, w, h);

      // Glowing dashed tether line from test diamond -> nearest stored reference
      ctx.save();
      ctx.strokeStyle = meta.hex;
      ctx.lineWidth = 2.0;
      ctx.setLineDash([4, 3]);
      ctx.lineDashOffset = reduced ? 0 : -(now / 45) % 14;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(rx, ry);
      ctx.stroke();
      ctx.restore();

      // Highlighted nearest reference node + pulsing halo
      const pulse = reduced ? 0.5 : 0.5 + 0.5 * Math.sin(now / 260);
      ctx.fillStyle = `rgba(${meta.rgb}, ${(0.22 + 0.16 * pulse).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(rx, ry, 7.5 + pulse * 2.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = meta.hex;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(rx, ry, 4.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Highlighted active test diamond
      const ad = 5.6;
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      ctx.moveTo(ax, ay - ad);
      ctx.lineTo(ax + ad, ay);
      ctx.lineTo(ax, ay + ad);
      ctx.lineTo(ax - ad, ay);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.restore();
    }

    function drawAll(now, isStatic) {
      drawPanel("d2", now, isStatic);
      drawPanel("s1", now, isStatic);
      drawPanel("gs", now, isStatic);
    }

    function pickNearestTest(canvas, clientX, clientY, shouldPin) {
      if (!shouldPin && pinned) return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const mx = clientX - rect.left;
      const my = clientY - rect.top;
      const cfg = DATA[env];
      let bestI = activeTestIdx;
      let bestD2 = Infinity;
      for (let i = 0; i < cfg.tests.length; i++) {
        const [px, py] = project(cfg.tests[i].x, cfg.tests[i].y, cfg.bounds, rect.width, rect.height);
        const d2 = (px - mx) * (px - mx) + (py - my) * (py - my);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestI = i;
        }
      }
      const changed = bestI !== activeTestIdx || (shouldPin && !pinned);
      activeTestIdx = bestI;
      if (shouldPin) pinned = true;
      if (changed) {
        updateInspector();
        loop.renderOnce();
      }
    }

    ["d2", "s1", "gs"].forEach((bk) => {
      const c = canvases[bk];
      c.addEventListener("pointermove", (e) => {
        if (e.pointerType === "touch") return;
        pickNearestTest(c, e.clientX, e.clientY, false);
      });
      c.addEventListener("pointerdown", (e) => pickNearestTest(c, e.clientX, e.clientY, true));
    });

    if ("ResizeObserver" in window) {
      const ro = new ResizeObserver(() => {
        ["d2", "s1", "gs"].forEach((bk) => measurePanel(bk));
        loop.renderOnce();
      });
      ["d2", "s1", "gs"].forEach((bk) => ro.observe(canvases[bk]));
    } else {
      window.addEventListener(
        "resize",
        () => {
          ["d2", "s1", "gs"].forEach((bk) => measurePanel(bk));
          loop.renderOnce();
        },
        { passive: true }
      );
    }

    function switchEnv(newEnv) {
      env = newEnv;
      const cfg = DATA[env];
      activeTestIdx = cfg.defaultTest || 0;
      pinned = false;
      morphStart = performance.now();
      invalidateCaches();
      if (axesLabel) axesLabel.textContent = `Shared PCA axes: PC1 ${cfg.pc1.toFixed(1)}%, PC2 ${cfg.pc2.toFixed(1)}%`;
      ["d2", "s1", "gs"].forEach((bk) => {
        const b = cfg.banks[bk];
        if (subEls[bk]) subEls[bk].textContent = `(${b.raw.toLocaleString()} skills from ${b.unique.toLocaleString()} tasks)`;
      });
      updateInspector();
    }

    if (prevBtn) {
      prevBtn.addEventListener("click", () => {
        const n = DATA[env].tests.length;
        activeTestIdx = (activeTestIdx - 1 + n) % n;
        pinned = true;
        updateInspector();
        loop.renderOnce();
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", () => {
        const n = DATA[env].tests.length;
        activeTestIdx = (activeTestIdx + 1) % n;
        pinned = true;
        updateInspector();
        loop.renderOnce();
      });
    }
    if (randBtn) {
      randBtn.addEventListener("click", () => {
        const n = DATA[env].tests.length;
        if (n <= 1) return;
        let next = activeTestIdx;
        while (next === activeTestIdx) next = Math.floor(Math.random() * n);
        activeTestIdx = next;
        pinned = true;
        updateInspector();
        loop.renderOnce();
      });
    }
    if (pinBtn) {
      pinBtn.addEventListener("click", () => {
        pinned = !pinned;
        updatePinUI();
      });
    }

    const pcaTabs = Array.from(document.querySelectorAll("#pca-env-tabs .seg-btn"));
    pcaTabs.forEach((b) => {
      b.addEventListener("click", () => {
        setGroupPressed(pcaTabs, b);
        switchEnv(b.dataset.pca);
        loop.renderOnce();
      });
    });

    switchEnv("webshop");
    const loop = createVisibilityLoop(gridEl || canvases.gs, drawAll);
  })();

  /* =========================================================================
   * 5. INTERACTIVE NEAREST-REFERENCE QUANTILE CURVE (Exact Paper CSV Data!)
   * ========================================================================= */
  (function initCoverage() {
    const QUANTILES = {
      webshop: {
        title: "WebShop (64 test tasks)",
        ymin: 0.70,
        ymax: 1.01,
        banks: [
          { name: "G-Skill", color: "#6801CA", dash: "", width: 3.0, distinct: 1528, total: "1,528 T + 25,652 S", qs: [0.7917,0.9688,0.9758,0.9827,0.9882,0.9905,0.9941,0.9952,0.9956,0.9964,0.9968,0.9971,0.9974,0.9976,0.9979,0.9981,0.9986,0.9988,0.9989,0.9991,0.9994] },
          { name: "D2Skill", color: "#2E87EE", dash: "7 5", width: 2.3, distinct: 305, total: "310 T + 311 S", qs: [0.7481,0.8173,0.8603,0.8855,0.8979,0.926,0.9585,0.9705,0.9757,0.9786,0.987,0.9905,0.9937,0.995,0.9961,0.9967,0.9972,0.9976,0.9981,0.9982,0.9993] },
          { name: "Skill1", color: "#0D9488", dash: "3 4", width: 2.4, distinct: 48, total: "49 T", qs: [0.7381,0.7599,0.7804,0.7957,0.8172,0.8539,0.8775,0.8856,0.8891,0.896,0.9,0.9118,0.9264,0.9331,0.943,0.9505,0.962,0.9707,0.9896,0.9952,0.9983] },
        ],
      },
      alfworld: {
        title: "ALFWorld (140 test games)",
        ymin: 0.68,
        ymax: 1.01,
        banks: [
          { name: "G-Skill", color: "#6801CA", dash: "", width: 3.0, distinct: 663, total: "1,351 T + 44,982 S", qs: [0.8583,0.8975,0.907,0.9198,0.9261,0.9317,0.9358,0.9391,0.9422,0.944,0.9492,0.9529,0.9543,0.9571,0.9638,0.9678,0.9782,0.9821,0.9849,0.9868,0.9922] },
          { name: "Skill1", color: "#0D9488", dash: "3 4", width: 2.4, distinct: 525, total: "5,000 T", qs: [0.8353,0.8694,0.8897,0.898,0.9071,0.9143,0.9259,0.9316,0.9359,0.9391,0.9446,0.9505,0.9533,0.955,0.9597,0.9663,0.9729,0.9792,0.9836,0.9865,0.9922] },
          { name: "D2Skill", color: "#2E87EE", dash: "7 5", width: 2.3, distinct: 226, total: "309 T + 309 S", qs: [0.6965,0.8077,0.8378,0.8487,0.8632,0.8694,0.8787,0.8877,0.8938,0.8966,0.9044,0.9144,0.9204,0.9279,0.9393,0.9433,0.9494,0.9528,0.9615,0.9711,0.9885] },
        ],
      },
    };

    const svg = document.getElementById("svg-quantile");
    const readout = document.getElementById("pct-readout");
    const slider = document.getElementById("pct-slider");
    const cardsEl = document.getElementById("pct-cards");
    const covBars = document.getElementById("cov-bars");
    const covTitle = document.getElementById("cov-bank-title");
    const covTop = document.getElementById("cov-bank-top");
    if (!svg) return;

    let env = "webshop";
    let currentPct = 50;
    let covRevealed = false;
    const pad = { l: 54, r: 22, t: 44, b: 44 };
    const W = 500, H = 330;
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    let cursorNodes = null;
    let cardValEls = [];

    function xMap(p) { return pad.l + (p / 100) * pw; }
    function yMap(v, ymin, ymax) { return pad.t + (1 - (v - ymin) / (ymax - ymin)) * ph; }

    function interpVal(qs, pct) {
      const f = Math.max(0, Math.min(20, pct / 5));
      const i0 = Math.floor(f);
      const i1 = Math.min(20, Math.ceil(f));
      const t = f - i0;
      return qs[i0] * (1 - t) + qs[i1] * t;
    }

    function updateCursor(pct) {
      currentPct = Math.max(0, Math.min(100, Math.round(pct)));
      const cfg = QUANTILES[env];
      const sx = xMap(currentPct);
      if (readout) readout.textContent = `p${currentPct}`;
      if (slider && Number(slider.value) !== currentPct) slider.value = String(currentPct);

      if (cursorNodes) {
        const pillX = Math.max(pad.l + 22, Math.min(W - pad.r - 22, sx));
        cursorNodes.line.setAttribute("x1", sx.toFixed(1));
        cursorNodes.line.setAttribute("x2", sx.toFixed(1));
        cursorNodes.pill.setAttribute("x", (pillX - 20).toFixed(1));
        cursorNodes.label.setAttribute("x", pillX.toFixed(1));
        cursorNodes.label.textContent = `p${currentPct}`;

        const revBanks = [...cfg.banks].reverse();
        cursorNodes.dots.forEach((dot, idx) => {
          const val = interpVal(revBanks[idx].qs, currentPct);
          const py = yMap(val, cfg.ymin, cfg.ymax);
          dot.setAttribute("cx", sx.toFixed(1));
          dot.setAttribute("cy", py.toFixed(1));
        });
      }

      if (cardValEls.length === cfg.banks.length) {
        cfg.banks.forEach((b, idx) => {
          cardValEls[idx].textContent = interpVal(b.qs, currentPct).toFixed(3);
        });
      }
    }

    function animateCovBars() {
      if (!covRevealed || !covBars) return;
      requestAnimationFrame(() => {
        covBars.querySelectorAll(".mech-bar-fill").forEach((el) => {
          el.style.width = el.dataset.w + "%";
        });
      });
    }

    function renderBaseChart() {
      const cfg = QUANTILES[env];
      let out = `<text x="${pad.l + pw / 2}" y="16" text-anchor="middle" class="svg-display" font-size="13.5" fill="#1E293B">${cfg.title}</text>`;
      const yTicks = [0.70, 0.80, 0.90, 1.00];
      for (const yt of yTicks) {
        if (yt < cfg.ymin) continue;
        const y = yMap(yt, cfg.ymin, cfg.ymax);
        out += `<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="#E2E8F0" stroke-width="1"/>`;
        out += `<text x="${pad.l - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" class="svg-mono" font-size="10.5" fill="#64748B">${yt.toFixed(2)}</text>`;
      }
      for (const xt of [0, 25, 50, 75, 100]) {
        const x = xMap(xt);
        out += `<line x1="${x.toFixed(1)}" y1="${pad.t}" x2="${x.toFixed(1)}" y2="${H - pad.b}" stroke="#F1F5F9" stroke-width="1"/>`;
        out += `<text x="${x.toFixed(1)}" y="${H - pad.b + 16}" text-anchor="middle" class="svg-mono" font-size="10.5" fill="#64748B">${xt}</text>`;
      }
      out += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#94A3B8" stroke-width="1.3"/>`;
      out += `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#94A3B8" stroke-width="1.3"/>`;
      out += `<text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" class="svg-serif" font-size="11.5" fill="#475569">Percentile within each bank (drag curve or slider)</text>`;
      out += `<text x="16" y="${pad.t + ph / 2}" text-anchor="middle" transform="rotate(-90 16 ${pad.t + ph / 2})" class="svg-serif" font-size="11.5" fill="#475569">Cosine similarity</text>`;

      const gs = cfg.banks[0];
      const gsAreaPts = gs.qs.map((v, i) => `${xMap(i * 5).toFixed(1)},${yMap(v, cfg.ymin, cfg.ymax).toFixed(1)}`).join(" ");
      out += `<polygon fill="#6801CA" fill-opacity="0.06" points="${xMap(0).toFixed(1)},${(H - pad.b).toFixed(1)} ${gsAreaPts} ${xMap(100).toFixed(1)},${(H - pad.b).toFixed(1)}"/>`;

      for (const b of [...cfg.banks].reverse()) {
        const pts = b.qs.map((v, i) => `${xMap(i * 5).toFixed(1)},${yMap(v, cfg.ymin, cfg.ymax).toFixed(1)}`).join(" ");
        out += `<polyline fill="none" stroke="${b.color}" stroke-width="${b.width}" ${b.dash ? `stroke-dasharray="${b.dash}"` : ""} stroke-linecap="round" stroke-linejoin="round" points="${pts}"/>`;
      }

      out += `<rect x="${W - 134}" y="${H - pad.b - 76}" width="108" height="66" rx="7" fill="rgba(255,255,255,0.92)" stroke="#CBD5E1" stroke-width="1"/>`;
      cfg.banks.forEach((b, i) => {
        const ly = H - pad.b - 58 + i * 20;
        out += `<line x1="${W - 124}" y1="${ly}" x2="${W - 100}" y2="${ly}" stroke="${b.color}" stroke-width="${b.width}" ${b.dash ? `stroke-dasharray="${b.dash}"` : ""}/>`;
        out += `<text x="${W - 94}" y="${ly + 4}" class="svg-display" font-size="11" fill="${b.color}">${b.name}</text>`;
      });

      out += `<g id="q-cursor" style="pointer-events:none;"></g>`;
      out += `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair;"/>`;
      svg.innerHTML = out;

      // Build reusable cursor SVG nodes once per environment switch
      const cursorLayer = document.getElementById("q-cursor");
      if (cursorLayer) {
        const line = svgEl("line", { y1: pad.t, y2: H - pad.b, stroke: "#6801CA", "stroke-width": "1.4", "stroke-dasharray": "4 3", opacity: "0.72" });
        const pill = svgEl("rect", { y: pad.t - 20, width: 40, height: 17, rx: 5, fill: "#6801CA" });
        const label = svgEl("text", { y: pad.t - 8, "text-anchor": "middle", class: "svg-mono", "font-size": "10", "font-weight": "700", fill: "#fff" });
        cursorLayer.appendChild(line);
        cursorLayer.appendChild(pill);
        cursorLayer.appendChild(label);
        const dots = [...cfg.banks].reverse().map((b) => {
          const c = svgEl("circle", { r: 5.2, fill: b.color, stroke: "#fff", "stroke-width": "1.8" });
          cursorLayer.appendChild(c);
          return c;
        });
        cursorNodes = { line, pill, label, dots };
      }

      if (cardsEl) {
        cardsEl.innerHTML = cfg.banks
          .map(
            (b) => `
            <div class="pct-card" style="border-top-color:${b.color};">
              <div class="pct-card-name" style="color:${b.color};">${b.name}</div>
              <div class="pct-card-val"></div>
            </div>
          `
          )
          .join("");
        cardValEls = Array.from(cardsEl.querySelectorAll(".pct-card-val"));
      }

      const maxD = Math.max(...cfg.banks.map((b) => b.distinct));
      covTitle.textContent = `Distinct Source Tasks Retained (${env === "webshop" ? "WebShop" : "ALFWorld"})`;
      covTop.textContent = `${cfg.banks[0].distinct.toLocaleString()} tasks`;
      if (covBars.dataset.env !== env) {
        covBars.dataset.env = env;
        covBars.innerHTML = cfg.banks
          .map(
            (b) => `
          <div style="margin-bottom:0.65rem;">
            <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.12rem 0.5rem; font-size:0.78rem; margin-bottom:0.22rem;">
              <strong style="color:${b.color};">${b.name}</strong>
              <span class="svg-mono" style="color:var(--text-sub);">${b.distinct.toLocaleString()} unique tasks <span style="color:var(--muted);">(${b.total})</span></span>
            </div>
            <div class="mech-bar"><div class="mech-bar-fill nonzero" data-w="${((b.distinct / maxD) * 100).toFixed(1)}" style="width:0%; background:${b.color};"></div></div>
          </div>
        `
          )
          .join("");
        animateCovBars();
      }

      updateCursor(currentPct);
    }

    function handlePointer(clientX) {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const svgX = ((clientX - rect.left) / rect.width) * W;
      const pct = ((svgX - pad.l) / pw) * 100;
      updateCursor(pct);
    }

    svg.addEventListener("pointermove", (e) => handlePointer(e.clientX));
    svg.addEventListener("pointerdown", (e) => handlePointer(e.clientX));
    svg.addEventListener(
      "touchmove",
      (e) => {
        if (e.touches && e.touches[0]) handlePointer(e.touches[0].clientX);
      },
      { passive: true }
    );

    if (slider) {
      slider.addEventListener("input", () => updateCursor(Number(slider.value)));
    }

    const covTabs = Array.from(document.querySelectorAll("#cov-env-tabs .seg-btn"));
    covTabs.forEach((b) => {
      b.addEventListener("click", () => {
        setGroupPressed(covTabs, b);
        env = b.dataset.cov;
        covRevealed = true;
        renderBaseChart();
      });
    });

    renderBaseChart();
    onFirstVisible(covBars, () => {
      covRevealed = true;
      animateCovBars();
    });
  })();

  /* =========================================================================
   * 6. INTERACTIVE EVOLUTION MECHANISM BREAKDOWN (Exact Table 5 Data)
   * ========================================================================= */
  (function initMechanism() {
    const MECH = {
      alfworld: [
        { title: "Within-Graph Shortcuts (Task Skills)", stat: "30.3%", pct: 30.3, color: "#F56301", desc: "410 / 1,351 Task Skills are strictly shorter than every single successful rollout (saving up to 8 actions)." },
        { title: "Revisited Task Skills Shortened", stat: "29.9%", pct: 29.9, color: "#2E87EE", desc: "103 / 344 eligible Task Skills become shorter in later rounds as new rollouts expand the persistent graph." },
        { title: "Step Skills Revised Across Rounds", stat: "25.5%", pct: 25.5, color: "#6801CA", desc: "2,877 / 11,262 eligible Top-3 Step Skills update their displayed action rankings (2,560 candidate pools gain actions)." },
        { title: "Step-Only Revisions (Task Unchanged)", stat: "57.9%", pct: 57.9, color: "#0D9488", desc: "1,665 / 2,877 revised Step Skills refine local state decisions while the Task Skill text stays unchanged, aligning with the 83.4% → 79.6% drop under frozen graphs." },
      ],
      webshop: [
        { title: "Within-Graph Shortcuts (Task Skills)", stat: "0.4%", pct: 0.4, color: "#F56301", desc: "6 / 1,528 Task Skills shorten (max 2 actions saved) because WebShop episodes are only 3–4 steps long." },
        { title: "Step Skills via New Cross-Round Goal Links", stat: "1,308 (5.1%)", pct: 5.1, color: "#2E87EE", desc: "Later rollouts connect 1,308 previously non-goal-reaching states to the goal across 25,652 total Step Skills (5.1%)." },
        { title: "Step Skills Revised Across Rounds", stat: "13.0%", pct: 13.0, color: "#6801CA", desc: "258 / 1,992 eligible Top-3 Step Skills change (287 candidate pools gain actions; 62 change helpfulness scores)." },
        { title: "Step-Only Revisions (Task Unchanged)", stat: "48.8%", pct: 48.8, color: "#0D9488", desc: "126 / 258 revised Step Skills refine local decisions without changing the Task Skill, explaining the 89.4% → 82.5% drop when freezing graphs." },
      ],
    };

    const grid = document.getElementById("mech-grid");
    if (!grid) return;

    let revealed = false;

    function animateMechBars() {
      if (!revealed) return;
      requestAnimationFrame(() => {
        grid.querySelectorAll(".mech-bar-fill").forEach((el) => {
          el.style.width = el.dataset.w + "%";
        });
      });
    }

    function render(env) {
      grid.innerHTML = MECH[env]
        .map(
          (m) => `
        <div class="mech-card">
          <div class="mech-head">
            <span class="mech-title">${m.title}</span>
            <span class="mech-stat" style="color:${m.color};">${m.stat}</span>
          </div>
          <div class="mech-bar"><div class="mech-bar-fill ${m.pct > 0 ? "nonzero" : ""}" data-w="${m.pct}" style="width:0%; background:${m.color};"></div></div>
          <div class="mech-desc">${m.desc}</div>
        </div>
      `
        )
        .join("");
      animateMechBars();
    }

    const mechTabs = Array.from(document.querySelectorAll("#mech-env-tabs .seg-btn"));
    mechTabs.forEach((b) => {
      b.addEventListener("click", () => {
        setGroupPressed(mechTabs, b);
        revealed = true;
        render(b.dataset.mech);
      });
    });

    render("alfworld");
    onFirstVisible(grid, () => {
      revealed = true;
      animateMechBars();
    });
  })();

  /* =========================================================================
   * 6B. ANIMATED OVERHEAD TELEMETRY BAR (Table 4), KPI COUNT-UP & NAV SPY
   * ========================================================================= */
  (function initOverheadAnim() {
    const svg = document.getElementById("svg-overhead");
    const barLlm = document.getElementById("ov-bar-llm");
    const barS1 = document.getElementById("ov-bar-s1");
    const pulseGroup = document.getElementById("ov-bfs-pulses");
    if (!svg || !barLlm || !barS1 || !pulseGroup) return;

    const pulses = Array.from({ length: 6 }, (_, i) => {
      const r = svgEl("rect", {
        x: 175,
        y: 112,
        width: 34,
        height: 16,
        rx: 4,
        fill: i % 2 === 0 ? "#6801CA" : "#0D9488",
        opacity: "0.85",
      });
      pulseGroup.appendChild(r);
      return { el: r, phase: i / 6 };
    });

    createVisibilityLoop(svg, (now, isStatic) => {
      const reduced = isStatic && prefersReducedMotion();
      const t = reduced ? 2.4 : now / 1000;
      const uLlm = reduced ? 0.82 : (t * 0.16) % 1;
      barLlm.setAttribute("width", (36 + 484 * uLlm).toFixed(1));
      const uS1 = reduced ? 0.56 : (t * 0.25 + 0.3) % 1;
      barS1.setAttribute("width", (36 + 484 * uS1).toFixed(1));
      for (const p of pulses) {
        const u = (t * 1.45 + p.phase) % 1;
        p.el.setAttribute("x", (177 + u * 482).toFixed(1));
        p.el.setAttribute("opacity", (0.25 + 0.7 * Math.sin(u * Math.PI)).toFixed(2));
      }
    });
  })();

  (function initKpiCountUp() {
    const els = document.querySelectorAll(".kpi-num[data-count]");
    if (!els.length) return;
    const animateOne = (el) => {
      if (el.dataset.animated) return;
      el.dataset.animated = "1";
      const target = parseFloat(el.dataset.count);
      const suffix = el.dataset.suffix || "";
      const isInt = Number.isInteger(target);
      if (target === 0 || prefersReducedMotion()) {
        el.textContent = (isInt ? String(Math.round(target)) : target.toFixed(1)) + suffix;
        return;
      }
      const start = performance.now();
      const dur = 950;
      function step(now) {
        const p = Math.min(1, (now - start) / dur);
        const eased = 1 - Math.pow(1 - p, 3);
        const val = target * eased;
        el.textContent = (isInt ? Math.round(val) : val.toFixed(1)) + suffix;
        if (p < 1) requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    };
    if ("IntersectionObserver" in window && !prefersReducedMotion()) {
      const io = new IntersectionObserver(
        (entries) => {
          entries.forEach((e) => {
            if (e.isIntersecting) {
              animateOne(e.target);
              io.unobserve(e.target);
            }
          });
        },
        { threshold: 0.25 }
      );
      els.forEach((el) => io.observe(el));
    } else {
      els.forEach(animateOne);
    }
  })();

  (function initNavSpy() {
    const links = Array.from(document.querySelectorAll(".nav-links a[href^='#']"));
    const navBar = document.querySelector(".nav-links");
    const sections = links
      .map((a) => document.getElementById(a.getAttribute("href").slice(1)))
      .filter(Boolean);
    if (!sections.length) return;

    let currentId = "";
    const setActive = (id) => {
      if (id === currentId) return;
      currentId = id;
      links.forEach((a) => {
        const isMatch = id !== "" && a.getAttribute("href") === `#${id}`;
        a.classList.toggle("active", isMatch);
        if (isMatch && navBar && navBar.scrollWidth > navBar.clientWidth) {
          const targetLeft = a.offsetLeft - (navBar.clientWidth - a.offsetWidth) / 2;
          navBar.scrollTo({
            left: Math.max(0, targetLeft),
            behavior: prefersReducedMotion() ? "auto" : "smooth",
          });
        }
      });
    };

    let rafPending = false;
    const onScroll = () => {
      if (rafPending) return;
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        const offset = 130;
        let active = "";
        for (const sec of sections) {
          if (sec.getBoundingClientRect().top <= offset) active = sec.id;
        }
        if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24) {
          active = sections[sections.length - 1].id;
        }
        setActive(active);
      });
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll, { passive: true });
    onScroll();
  })();

  /* Citation BibTeX copy with fallback for non-HTTPS / file:// preview */
  function copyTextFallback(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    ta.style.pointerEvents = "none";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {
      ok = false;
    }
    document.body.removeChild(ta);
    return ok;
  }

  document.querySelectorAll(".copy-bib-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.copy);
      if (!target) return;
      const text = target.textContent || "";
      const old = btn.dataset.origLabel || btn.textContent;
      btn.dataset.origLabel = old;

      const showFeedback = (ok) => {
        btn.textContent = ok ? "Copied!" : "Copy failed";
        clearTimeout(Number(btn.dataset.timerId || 0));
        btn.dataset.timerId = String(setTimeout(() => (btn.textContent = old), 1500));
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(
          () => showFeedback(true),
          () => showFeedback(copyTextFallback(text))
        );
      } else {
        showFeedback(copyTextFallback(text));
      }
    });
  });

  initScrollableTables();
})();
