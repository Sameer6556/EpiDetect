// Loads a recording, draws it, and asks the model about it. The model runs here in the browser.

import { analyse, load } from "./model.js"

const RATE = 173.61   // values per second in the Bonn recordings
const LENGTH = 4097   // values in one recording, about 23.6 seconds
const SAMPLES = {
  seizure: ["S003", "S017", "S022", "S027", "S039"],
  normal: ["F008", "F011", "N007", "O003", "Z003"],
}

const $ = (id) => document.getElementById(id)
const canvas = $("trace")
const controls = [$("seizure"), $("normal"), $("open")]

let signal = null   // the numbers on screen
let label = null    // what the dataset says: "seizure", "normal", or null for your own file
let model = null    // the model, once it has been asked for
let turn = Math.floor(Math.random() * 5)   // which sample comes next

// ---- the trace

function draw() {
  if (!signal) return
  const { width, height } = canvas.getBoundingClientRect()
  const sharp = window.devicePixelRatio || 1
  canvas.width = width * sharp
  canvas.height = height * sharp
  const c = canvas.getContext("2d")
  c.scale(sharp, sharp)

  const left = 48, right = width - 1, top = 10, bottom = height - 28
  const peak = roundUp(signal.reduce((most, v) => Math.max(most, Math.abs(v)), 1))
  const x = (i) => left + (i / (signal.length - 1)) * (right - left)
  const y = (v) => (top + bottom) / 2 - (v / peak) * ((bottom - top) / 2)

  c.font = '13px "Libre Franklin", Arial, sans-serif'
  c.fillStyle = "#5c5c5c"
  c.strokeStyle = "#d6d6d6"
  c.lineWidth = 1

  c.textAlign = "right"
  c.textBaseline = "middle"
  for (const v of [peak, 0, -peak]) {
    line(c, left, Math.round(y(v)) + 0.5, right, Math.round(y(v)) + 0.5)
    c.fillText(String(v).replace("-", "\u2212"), left - 8, y(v))
  }

  c.textBaseline = "top"
  for (let s = 0; s * RATE < signal.length; s += 5) {
    c.textAlign = s ? "center" : "left"
    line(c, Math.round(x(s * RATE)) + 0.5, bottom, Math.round(x(s * RATE)) + 0.5, bottom + 5)
    c.fillText(`${s} s`, x(s * RATE), bottom + 9)
  }

  c.strokeStyle = "#1b1b1b"
  c.lineJoin = "round"
  c.beginPath()
  signal.forEach((v, i) => c.lineTo(x(i), y(v)))
  c.stroke()
}

function line(c, x1, y1, x2, y2) {
  c.beginPath()
  c.moveTo(x1, y1)
  c.lineTo(x2, y2)
  c.stroke()
}

// 437 becomes 500, so the scale has round numbers
function roundUp(v) {
  const size = 10 ** Math.floor(Math.log10(v))
  return [1, 2, 5, 10].map((n) => n * size).find((n) => n >= v)
}

// ---- choosing a recording

function show(values, dataset, ...caption) {
  signal = values
  label = dataset
  $("seizure").setAttribute("aria-pressed", dataset === "seizure")
  $("normal").setAttribute("aria-pressed", dataset === "normal")
  $("caption").replaceChildren(...caption)
  $("result").hidden = true
  $("run").disabled = false
  say("")
  draw()
}

async function loadSample(kind) {
  busy(true)
  say("Loading")
  try {
    const name = SAMPLES[kind][turn++ % SAMPLES[kind].length]
    const res = await fetch(`samples/${kind}/${name}.txt`)
    if (!res.ok) throw new Error(`${name} gave ${res.status}`)
    const values = numbers(await res.text()).slice(0, LENGTH)
    const source = document.createElement("a")
    source.href = "https://doi.org/10.34810/data490"
    source.textContent = "Bonn dataset"
    show(values, kind, `Recording ${name} from the `, source, `, labelled ${kind}. ${seconds(values)} seconds.`)
  } catch {
    say("The recording didn't load. Check your connection and try again.", true)
  } finally {
    busy(false)
  }
}

async function loadFile(file) {
  if (!file) return
  const values = numbers(await file.text())
  if (values.length < LENGTH - 1) {
    say(`${file.name} has ${values.length} numbers. The model needs ${LENGTH}, from one EEG channel at ${RATE} Hz.`, true)
    return
  }
  const used = values.slice(0, LENGTH)
  if (used.every((v) => v === used[0])) {
    say(`${file.name} is a flat line, so there's nothing to analyse.`, true)
    return
  }
  show(used, null, values.length > LENGTH ? `${file.name}, the first ${seconds(used)} seconds.` : `${file.name}, ${seconds(used)} seconds.`)
}

const numbers = (text) => text.split(/[\s,;]+/).map(Number.parseFloat).filter(Number.isFinite)
const seconds = (values) => (values.length / RATE).toFixed(1)

// ---- asking the model

async function answer() {
  busy(true)
  $("result").hidden = true
  try {
    say("Getting the model ready. It's 3.6 MB and only downloads once.")
    const ready = await getModel()
    say("Analysing")
    await new Promise((done) => setTimeout(done, 20))  // time to show that message
    showAnswer(analyse(signal, ready))
    say("")
  } catch {
    say("The model didn't load. Check your connection and try again, or use a newer browser.", true)
  } finally {
    busy(false)
  }
}

// Downloads the model once, 3.6 MB. If that fails, the next click tries again.
function getModel() {
  model ??= load("model.bin").catch((problem) => {
    model = null
    throw problem
  })
  return model
}

function showAnswer({ prediction, confidence, reasons }) {
  const seizure = prediction === "Seizure"
  $("answer").textContent = seizure ? "Seizure" : "No seizure"
  $("answer").classList.toggle("seizure", seizure)

  let detail = `${confidence}% confidence.`
  if (label) {
    const same = (label === "seizure") === seizure
    detail += ` The dataset ${same ? "agrees" : "disagrees"}: it labels this recording ${label}.`
  }
  $("detail").textContent = detail

  const biggest = Math.max(...reasons.map((r) => Math.abs(r.effect)))
  $("reasons").replaceChildren(...reasons.map((r) => reason(r, biggest)))
  $("result").hidden = false
}

function reason({ feature, effect }, biggest) {
  const [name, summary] = readable(feature)
  const row = document.createElement("li")

  const text = document.createElement("span")
  text.textContent = name
  const small = document.createElement("small")
  small.textContent = summary
  text.append(small)

  const bar = document.createElement("span")
  bar.className = effect < 0 ? "bar down" : "bar"
  bar.style.setProperty("--size", `${(Math.abs(effect) / biggest) * 50}%`)
  bar.append(document.createElement("i"))

  const value = document.createElement("span")
  value.className = "value"
  value.textContent = `${effect < 0 ? "\u2212" : "+"}${Math.abs(effect * 100).toFixed(1)}`

  row.append(text, bar, value)
  return row
}

// "Max | DWT D1 (gamma 43-87Hz) Wavelet Entropy" becomes "Wavelet entropy, 43 to 87 Hz" and "highest segment"
function readable(feature) {
  const summaries = {
    Mean: "average of the 16 segments", Median: "median of the 16 segments",
    Max: "highest of the 16 segments", Min: "lowest of the 16 segments",
    Std: "spread across the 16 segments", IQR: "middle spread across the 16 segments",
  }
  const words = {
    "Coeff Var": "Variation", "Std Dev": "Standard deviation", "Zero-Cross Rate": "Zero crossing rate",
    "Mean Abs Dev": "Mean absolute deviation", "Median Abs Dev": "Median absolute deviation",
    "Mean Abs Value": "Mean absolute value", "Max Abs": "Largest value", "Min Abs": "Smallest value",
    "Delta/Beta Ratio": "Delta to beta ratio", "Theta/Alpha Ratio": "Theta to alpha ratio", "Slow/Fast Ratio": "Slow to fast ratio",
    "Higuchi Fractal Dim": "Higuchi fractal dimension", "Zero-Crossing Rate": "Zero crossing rate",
    "Perm Entropy (ord 3)": "Permutation entropy, order 3", "Perm Entropy (ord 4)": "Permutation entropy, order 4",
    "DFA": "Detrended fluctuation", "Max": "Maximum", "Min": "Minimum",
  }
  const [summary, measure] = feature.split(" | ")
  const band = measure.match(/^DWT \w+ \(\w+ (\d+)-(\d+)Hz\) (.+)$/)
  const plain = band ? band[3] : measure
  let name = words[plain] || plain.replace(" (abs)", "").replace(" (rel)", ", share of total")
  name = name.replace(/ (Entropy|Power|Range|Ratio|Frequency|Exponent|Length|Mean|Variance|Complexity|Mobility|Spread|Edge)\b/g, (w) => w.toLowerCase())
  return [band ? `${name}, ${band[1]} to ${band[2]} Hz` : name, summaries[summary] || summary]
}

// ---- small helpers

function busy(on) {
  controls.forEach((b) => { b.disabled = on })
  $("run").disabled = on || !signal
}

function say(text, problem = false) {
  $("status").textContent = text
  $("status").classList.toggle("problem", problem)
}

$("seizure").addEventListener("click", () => loadSample("seizure"))
$("normal").addEventListener("click", () => loadSample("normal"))
$("open").addEventListener("click", () => $("file").click())
$("file").addEventListener("change", (e) => { loadFile(e.target.files[0]); e.target.value = "" })
$("run").addEventListener("click", answer)
window.addEventListener("resize", draw)
document.fonts?.ready.then(draw)

loadSample("seizure")
getModel().catch(() => {})  // start early, so it's ready by the time someone clicks
