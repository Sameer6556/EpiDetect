// Loads a recording, draws it, and asks the model about it. The model runs here in the browser.

import { analyse, load } from "./model.js"
import { grouped } from "./words.js"

const RATE = 173.61   // values per second in the Bonn recordings
const LENGTH = 4097   // values in one recording, about 23.6 seconds
const SAMPLES = {
  seizure: ["S003", "S017", "S022", "S027", "S039"],
  normal: ["F008", "F011", "N007", "O003", "Z003"],
}

const $ = (id) => document.getElementById(id)
const canvas = $("trace")

let signal = null   // the numbers on screen
let model = null    // the model, once it has been asked for
let turn = 0        // goes up with every recording, so a slow answer to an old one is dropped

// ---- the trace

function draw() {
  if (!signal) return
  const { width, height } = canvas.getBoundingClientRect()
  const sharp = window.devicePixelRatio || 1
  canvas.width = width * sharp
  canvas.height = height * sharp
  const c = canvas.getContext("2d")
  c.scale(sharp, sharp)

  const left = 50, right = width - 1, top = 10, bottom = height - 28
  const peak = roundUp(signal.reduce((most, v) => Math.max(most, Math.abs(v)), 1))
  const x = (i) => left + (i / (signal.length - 1)) * (right - left)
  const y = (v) => (top + bottom) / 2 - (v / peak) * ((bottom - top) / 2)

  c.font = '14px "Nunito Sans", Arial, sans-serif'
  c.fillStyle = "#615873"
  c.strokeStyle = "#ddd3ea"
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

  c.strokeStyle = "#4b2a7b"
  c.lineWidth = 1.2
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

const numbers = (text) => text.split(/[\s,;]+/).map(Number.parseFloat).filter(Number.isFinite)
const seconds = (values) => `${(values.length / RATE).toFixed(1)} seconds`

function show(values, name, ...from) {
  signal = values
  $("name").textContent = name
  $("from").replaceChildren(...from)
  document.querySelectorAll(".sample").forEach((b) => b.setAttribute("aria-pressed", name === `Sample ${b.dataset.name}`))
  draw()
}

async function openSample(name) {
  const kind = SAMPLES.seizure.includes(name) ? "seizure" : "normal"
  const mine = ++turn
  try {
    const res = await fetch(`samples/${kind}/${name}.txt`)
    if (!res.ok) throw new Error(`${name} gave ${res.status}`)
    const values = numbers(await res.text()).slice(0, LENGTH)
    if (mine !== turn) return
    const source = document.createElement("a")
    source.href = "legal.html#credits"
    source.textContent = "Bonn EEG dataset"
    show(values, `Sample ${name}`, `${seconds(values)} from the `, source)
    history.replaceState(null, "", `#${name}`)
    await answer(mine, kind)
  } catch {
    if (mine === turn) problem("The sample didn't load. Check your connection and try again.")
  }
}

async function openFile(file) {
  if (!file) return
  const mine = ++turn
  const values = numbers(await file.text())
  if (values.length < LENGTH - 1) {
    return problem(`${file.name} has ${values.length.toLocaleString("en-US")} numbers. EpiDetect needs ${LENGTH.toLocaleString("en-US")}, which is 23.6 seconds of one EEG channel at ${RATE} Hz.`)
  }
  const used = values.slice(0, LENGTH)
  if (used.every((v) => v === used[0])) return problem(`${file.name} is a flat line, so there's nothing to look at.`)
  show(used, file.name, values.length > LENGTH ? `the first ${seconds(used)}` : seconds(used))
  history.replaceState(null, "", location.pathname)
  await answer(mine)
}

// ---- asking the model

async function answer(mine, kind) {
  $("answer").hidden = true
  $("problem").hidden = true
  try {
    if (!model?.ready) busy("Getting the model ready. This is only needed once.")
    const ready = await getModel()
    if (mine !== turn) return
    busy("")
    showAnswer(analyse(signal, ready), kind)
  } catch {
    if (mine === turn) problem("The model didn't load. Check your connection and try again, or use a newer browser.")
  }
}

// Downloads the model once, 3.6 MB. If that fails, the next recording tries again.
function getModel() {
  model ??= load("model.bin", (share) => { $("loaded").style.width = `${share * 100}%` }).then((m) => { model.ready = true; return m }, (error) => {
    model = null
    throw error
  })
  return model
}

const ICONS = {
  seizure: '<svg viewBox="0 0 34 34" aria-hidden="true"><circle cx="17" cy="17" r="17" fill="currentColor"/><path d="M17 8v11" stroke="#fff" stroke-width="3.6" stroke-linecap="round"/><circle cx="17" cy="25" r="2.3" fill="#fff"/></svg>',
  normal: '<svg viewBox="0 0 34 34" aria-hidden="true"><circle cx="17" cy="17" r="17" fill="currentColor"/><path d="M9.5 17.5l5.3 5.3L25 12" fill="none" stroke="#fff" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
}

function showAnswer({ prediction, confidence, effects }, kind) {
  const found = prediction === "Seizure" ? "seizure" : "normal"
  $("verdict").className = `verdict ${found}`
  $("verdict").innerHTML = ICONS[found]
  $("verdict").append(found === "seizure" ? "Seizure" : "No seizure")
  $("level").style.width = `${confidence}%`
  $("sure").textContent = `${confidence}% sure`

  const truth = { seizure: "This recording was made during a seizure.", normal: "There was no seizure in this recording." }
  $("agrees").textContent = kind
    ? `${kind === found ? "That's right." : "That's wrong."} ${truth[kind]}`
    : "This is a research tool. It can be wrong, so please don't use it as a diagnosis."

  const reasons = grouped(effects).slice(0, 5)
  const biggest = Math.abs(reasons[0].effect)
  $("reasons").replaceChildren(...reasons.map((r) => {
    const row = document.createElement("li")
    row.title = r.exact
    const bar = document.createElement("div")
    bar.className = r.effect < 0 ? "bar down" : "bar"
    bar.style.setProperty("--size", `${(Math.abs(r.effect) / biggest) * 50}%`)
    bar.append(document.createElement("i"))
    const side = document.createElement("span")
    side.className = "skip"
    side.textContent = r.effect < 0 ? ", speaks against a seizure" : ", speaks for a seizure"
    row.append(r.text, side, bar)
    return row
  }))
  $("answer").hidden = false
}

// ---- small helpers

function busy(text) {
  $("status").hidden = !text
  $("doing").textContent = text
}

function problem(text) {
  busy("")
  $("answer").hidden = true
  $("problem").textContent = text
  $("problem").hidden = false
  $("problem").scrollIntoView({ block: "nearest" })
}

async function listSamples() {
  const pictures = await fetch("samples/thumbs.json").then((r) => r.json()).catch(() => ({}))
  for (const kind of ["seizure", "normal"]) for (const name of SAMPLES[kind]) {
    const b = document.createElement("button")
    b.type = "button"
    b.className = "sample"
    b.dataset.name = name
    b.setAttribute("aria-pressed", $("name").textContent === `Sample ${name}`)
    b.innerHTML = `${name}<svg viewBox="0 0 96 32" aria-hidden="true"><path d="${pictures[name] ?? "M0 16h96"}"/></svg>`
    b.addEventListener("click", () => {
      openSample(name)
      if (innerWidth <= 980) document.querySelector(".reading").scrollIntoView()   // on a small screen the answer is further down
    })
    $(kind).append(b)
  }
}

$("open").addEventListener("click", () => $("file").click())
$("file").addEventListener("change", (e) => { openFile(e.target.files[0]); e.target.value = "" })
addEventListener("dragover", (e) => { e.preventDefault(); $("open").classList.add("over") })
addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("open").classList.remove("over") })
addEventListener("drop", (e) => { e.preventDefault(); $("open").classList.remove("over"); openFile(e.dataTransfer.files[0]) })
addEventListener("resize", draw)
document.fonts?.ready.then(draw)

listSamples()
const asked = location.hash.slice(1)
openSample([...SAMPLES.seizure, ...SAMPLES.normal].includes(asked) ? asked : "S022")
