/**
 * EpiDetect frontend.
 * Signal loading, prediction, explainability images, and the hero EEG monitor.
 */

// Same origin in production (Flask serves this page and the API together);
// localhost:5000 during local development.
const API = (location.hostname === "localhost" || location.hostname === "127.0.0.1")
  ? "http://localhost:5000"
  : location.origin;

const C = {
  text: "#0e1013", muted: "#656a73", grid: "#eef0f2",
  accent: "#3a5cdb", danger: "#e5484d", success: "#2f9e64", inset: "#f5f6f8",
};

const loadingOverlay = document.getElementById("loadingOverlay");
const loadingText = document.getElementById("loadingText");
const chartWrapper = document.getElementById("chartWrapper");
const btnAnalyze = document.getElementById("btnAnalyze");
const resultDisplay = document.getElementById("resultDisplay");
const confSection = document.getElementById("confidenceSection");
const chartTag = document.getElementById("chartTag");

const xai = {
  waterfall: [document.getElementById("waterfallImg"), document.getElementById("waterfallPlaceholder")],
  shap: [document.getElementById("shapImg"), document.getElementById("shapPlaceholder")],
  importance: [document.getElementById("gradcamImg"), document.getElementById("gradcamPlaceholder")],
  perm: [document.getElementById("permImg"), document.getElementById("permPlaceholder")],
  shapBar: [document.getElementById("shapBarImg"), document.getElementById("shapBarPlaceholder")],
};

let eegChart = null;
let currentEEG = null;

// ---------- EEG waveform (result panel) ----------

function renderEEGChart(values, isSeizure = null) {
  chartWrapper.style.display = "block";
  const ctx = document.getElementById("eegChart").getContext("2d");
  if (eegChart) eegChart.destroy();

  const color = isSeizure === true ? C.danger : isSeizure === false ? C.success : C.accent;

  eegChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: values.map((_, i) => i),
      datasets: [{
        data: values,
        borderColor: color,
        backgroundColor: color + "14",
        borderWidth: 1,
        pointRadius: 0,
        tension: 0.2,
        fill: true,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 400 },
      interaction: { mode: "index", intersect: false },
      scales: {
        x: {
          ticks: { color: C.muted, maxTicksLimit: 8, font: { size: 10 } },
          grid: { color: C.grid },
          title: { display: true, text: "Sample", color: C.muted, font: { size: 10 } },
        },
        y: {
          ticks: { color: C.muted, font: { size: 10 } },
          grid: { color: C.grid },
          title: { display: true, text: "Amplitude (norm.)", color: C.muted, font: { size: 10 } },
        },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#fff", titleColor: C.text, bodyColor: C.text,
          borderColor: C.grid, borderWidth: 1,
          callbacks: { label: (c) => ` ${c.parsed.y.toFixed(4)}` },
        },
      },
    },
  });

  btnAnalyze.disabled = false;
  if (chartTag) chartTag.textContent = `${values.length} samples · 173.61 Hz`;
}

// ---------- confidence ring ----------

function renderConfidenceRing(pct, isSeizure) {
  const ctx = document.getElementById("confidenceRing").getContext("2d");
  const cx = 66, cy = 66, r = 52, lw = 9;
  ctx.clearRect(0, 0, 132, 132);

  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, 2 * Math.PI);
  ctx.strokeStyle = C.inset;
  ctx.lineWidth = lw;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + (pct / 100) * 2 * Math.PI);
  ctx.strokeStyle = isSeizure ? C.danger : C.success;
  ctx.lineWidth = lw;
  ctx.lineCap = "round";
  ctx.stroke();

  ctx.fillStyle = C.text;
  ctx.font = "700 21px Inter, -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(`${pct.toFixed(0)}%`, cx, cy);
}

// Ease the ring from 0 up to the final confidence.
function animateRing(target, isSeizure) {
  if (prefersReducedMotion()) { renderConfidenceRing(target, isSeizure); return; }
  const dur = 900, t0 = performance.now();
  (function step(t) {
    const p = Math.min((t - t0) / dur, 1);
    const eased = 1 - Math.pow(1 - p, 3);
    renderConfidenceRing(target * eased, isSeizure);
    if (p < 1) requestAnimationFrame(step);
  })(t0);
}

// ---------- prediction ----------

function renderResult(data) {
  const isSeizure = data.prediction === "Seizure";

  resultDisplay.innerHTML = `
    <div class="verdict ${isSeizure ? "seizure" : "normal"}">
      <span class="v-dot"></span>
      <div>
        <div class="v-label">${isSeizure ? "Seizure detected" : "No seizure detected"}</div>
        <div class="v-sub">${isSeizure
          ? "Epileptiform activity is present in this segment."
          : "This segment shows non-seizure activity."}</div>
      </div>
    </div>`;

  if (currentEEG) renderEEGChart(currentEEG, isSeizure);

  confSection.style.display = "flex";
  animateRing(data.confidence, isSeizure);

  revealExplain();
  loadXAIImages();

  if (data.shap_waterfall_img) {
    showImage(xai.waterfall, `data:image/png;base64,${data.shap_waterfall_img}`);
  }
}

// The explainability section is hidden until the first prediction, then it
// slides into view below the result.
function revealExplain() {
  const sec = document.getElementById("explain");
  if (!sec || sec.dataset.shown) return;
  sec.dataset.shown = "1";
  sec.style.display = "";
  sec.querySelectorAll(".reveal, .stagger").forEach((el) => el.classList.add("in"));
}

function showImage([img, ph], src) { img.src = src; img.style.display = "block"; ph.style.display = "none"; }
function hideImage([img, ph]) { img.style.display = "none"; ph.style.display = "block"; }

async function loadXAIImages() {
  const jobs = [
    ["/xai/shap", xai.shap],
    ["/xai/importance", xai.importance],
    ["/xai/permutation", xai.perm],
    ["/xai/shap-bar", xai.shapBar],
  ];
  for (const [path, target] of jobs) {
    try {
      const res = await fetch(`${API}${path}?t=${Date.now()}`);
      if (res.ok) showImage(target, URL.createObjectURL(await res.blob()));
    } catch { /* keep placeholder */ }
  }
}

// ---------- actions ----------

async function analyzeSignal() {
  if (!currentEEG) return;
  showOverlay("Analyzing signal…");
  try {
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ eeg: Array.from(currentEEG) }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderResult(data);
  } catch (err) {
    resultDisplay.innerHTML = `<div class="result-empty" style="color:var(--red)">${err.message || "Analysis failed."}</div>`;
  } finally {
    hideOverlay();
  }
}

async function loadDemo(isSeizure) {
  showOverlay(isSeizure ? "Loading seizure sample…" : "Loading normal sample…");
  try {
    const res = await fetch(`${API}/demo?seizure=${isSeizure}&seed=${Math.floor(Math.random() * 50)}`);
    const data = await res.json();
    if (!data.eeg_values || !data.eeg_values.length) throw new Error("No signal returned.");
    currentEEG = data.eeg_values;
    renderEEGChart(currentEEG);
    clearResult(true);
  } catch (err) {
    resultDisplay.innerHTML = `<div class="result-empty" style="color:var(--red)">${err.message}</div>`;
  } finally {
    hideOverlay();
  }
}

function clearResult(signalLoaded = false) {
  resultDisplay.innerHTML = `<div class="result-empty">${signalLoaded
    ? "Signal ready. Click Run analysis."
    : "Load a signal to see the prediction."}</div>`;
  confSection.style.display = "none";
  Object.values(xai).forEach(hideImage);
}

// ---------- file upload ----------

async function handleFile(file) {
  if (!file) return;
  if (!/\.(csv|txt)$/i.test(file.name)) { alert("Please upload a .csv or .txt file."); return; }
  showOverlay(`Loading ${file.name}…`);
  try {
    const nums = parseSignal(await file.text());
    if (!nums.length) throw new Error("No numeric values found.");
    currentEEG = nums;
    renderEEGChart(currentEEG);
    clearResult(true);
    if (chartTag) chartTag.textContent = file.name;
  } catch (err) {
    alert(`Could not read file: ${err.message}`);
  } finally {
    hideOverlay();
  }
}

function parseSignal(text) {
  const nums = [];
  for (const line of text.trim().split(/\r?\n/)) {
    for (const cell of line.split(/[,\t\s]+/)) {
      const v = parseFloat(cell);
      if (!isNaN(v)) nums.push(v);
    }
  }
  return nums;
}

// ---------- hero EEG monitor ----------

function animateHeroEEG() {
  const canvas = document.getElementById("heroEEG");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();
  window.addEventListener("resize", resize);

  const N = 260;
  const buf = new Array(N).fill(0);
  let t = 0;

  function sample() {
    let v = Math.sin(t * 0.30) * 0.18 + Math.sin(t * 0.12) * 0.12 + (Math.random() - 0.5) * 0.07;
    const ph = t % 48;                                    // periodic spike-and-wave
    if (ph < 4) v += Math.exp(-Math.pow(ph - 1.6, 2) / 0.5) * 0.92;
    if (ph >= 4 && ph < 13) v -= Math.exp(-Math.pow(ph - 8, 2) / 7) * 0.30;
    return v;
  }

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight, mid = h / 2;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(14,16,19,0.045)";
    ctx.lineWidth = 1;
    for (let x = w % 26; x < w; x += 26) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = mid % 26; y < h; y += 26) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

    buf.push(sample()); buf.shift(); t += 1;

    const amp = h * 0.34;
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const x = (i / (N - 1)) * w;
      const y = mid - buf[i] * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.stroke();

    const ly = mid - buf[N - 1] * amp;
    ctx.beginPath();
    ctx.arc(w - 2, ly, 3.2, 0, 2 * Math.PI);
    ctx.fillStyle = C.accent;
    ctx.fill();

    requestAnimationFrame(draw);
  }
  draw();
}

// ---------- overlay ----------

function showOverlay(msg) { loadingText.textContent = msg; loadingOverlay.style.display = "flex"; }
function hideOverlay() { loadingOverlay.style.display = "none"; }

// ---------- interactions ----------

function prefersReducedMotion() {
  return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

// Count a number up from 0 when it scrolls into view.
function countUp(el) {
  if (el.dataset.done) return;
  el.dataset.done = "1";
  const to = parseFloat(el.dataset.count);
  const dec = parseInt(el.dataset.decimals || "0", 10);
  const suf = el.dataset.suffix || "";
  const finalTxt = to.toFixed(dec) + suf;
  // Skip the animation (and just show the final value) when motion is reduced
  // or the tab is backgrounded, where requestAnimationFrame is paused.
  if (prefersReducedMotion() || document.hidden) { el.textContent = finalTxt; return; }
  const dur = 1100, t0 = performance.now();
  (function tick(t) {
    const p = Math.min((t - t0) / dur, 1);
    const eased = 1 - Math.pow(1 - p, 3);
    el.textContent = (to * eased).toFixed(dec) + suf;
    if (p < 1) requestAnimationFrame(tick);
    else el.textContent = finalTxt;
  })(t0);
}

// Reveal-on-scroll + trigger the count-ups and bar fills inside each element.
function setupReveal() {
  const targets = [...document.querySelectorAll(".reveal, .stagger")];
  const activate = (el) => {
    if (el.classList.contains("in")) return;
    el.classList.add("in");
    el.querySelectorAll("[data-count]").forEach(countUp);
    el.querySelectorAll(".m-fill[data-w]").forEach((f) => { f.style.width = f.dataset.w + "%"; });
  };
  const inView = (el) => {
    const r = el.getBoundingClientRect();
    return r.top < (window.innerHeight || 800) + 80 && r.bottom > 0;
  };
  if (!("IntersectionObserver" in window)) { targets.forEach(activate); return; }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) { activate(e.target); io.unobserve(e.target); }
    });
  }, { threshold: 0.14, rootMargin: "0px 0px -40px 0px" });
  targets.forEach((el) => io.observe(el));
  // Safety net: never leave on-screen content hidden if the observer's first
  // callback is delayed (also covers reduced-motion / edge browsers).
  window.addEventListener("load", () => targets.forEach((el) => { if (inView(el)) activate(el); }));
  setTimeout(() => targets.forEach((el) => { if (inView(el)) activate(el); }), 1200);
}

// Click any plot to open it full-size.
function setupLightbox() {
  const box = document.getElementById("lightbox");
  if (!box) return;
  const big = box.querySelector("img");
  document.addEventListener("click", (e) => {
    const img = e.target.closest(".gallery figure img, .xai-figure img");
    if (img && img.getAttribute("src")) {
      big.src = img.src;
      box.classList.add("open");
    } else if (e.target === box || e.target === big) {
      box.classList.remove("open");
    }
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") box.classList.remove("open"); });
}

// Thin progress bar that tracks scroll depth.
function setupScrollProgress() {
  const bar = document.getElementById("scrollProgress");
  if (!bar) return;
  const onScroll = () => {
    const h = document.documentElement.scrollHeight - window.innerHeight;
    bar.style.width = (h > 0 ? (window.scrollY / h) * 100 : 0) + "%";
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

// Highlight the nav link for the section currently in view.
function setupScrollSpy() {
  const links = [...document.querySelectorAll('.nav a[href^="#"]')];
  if (!links.length) return;
  const sections = links.map((l) => document.querySelector(l.getAttribute("href"))).filter(Boolean);
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        links.forEach((l) => l.classList.toggle("active", l.getAttribute("href") === "#" + e.target.id));
      }
    });
  }, { threshold: 0.4 });
  sections.forEach((s) => io.observe(s));
}

// ---------- init ----------

document.addEventListener("DOMContentLoaded", () => {
  animateHeroEEG();
  setupReveal();
  setupLightbox();
  setupScrollProgress();
  setupScrollSpy();

  if (btnAnalyze) {
    document.getElementById("btnDemoSeizure").addEventListener("click", () => loadDemo(true));
    document.getElementById("btnDemoNormal").addEventListener("click", () => loadDemo(false));
    btnAnalyze.addEventListener("click", analyzeSignal);

    document.getElementById("fileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));

    const zone = document.getElementById("uploadZone");
    zone.addEventListener("click", () => document.getElementById("fileInput").click());
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag-over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag-over");
      handleFile(e.dataTransfer.files[0]);
    });
  }

  document.querySelectorAll('.nav a[href^="#"], a.scroll-link').forEach((link) => {
    link.addEventListener("click", (e) => {
      const target = link.getAttribute("href");
      if (target && target.startsWith("#")) {
        e.preventDefault();
        document.querySelector(target)?.scrollIntoView({ behavior: "smooth" });
      }
    });
  });
});
