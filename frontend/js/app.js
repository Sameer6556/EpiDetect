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

  c.font = '13px Montserrat, Arial, sans-serif'
  c.fillStyle = "#625c5f"
  c.strokeStyle = "#e8dfdc"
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

  c.strokeStyle = "#6f5488"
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
  $("trace").hidden = !values
  document.querySelectorAll(".rec").forEach((r) => {
    if (name === `Sample ${r.dataset.name}`) r.setAttribute("aria-current", "true")
    else r.removeAttribute("aria-current")
  })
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
    show(values, `Sample ${name}`, seconds(values))
    await answer(mine, kind)
  } catch {
    if (mine === turn) problem("The sample didn't load. Check your connection and try again.")
  }
}

async function openFile(file) {
  const mine = ++turn
  const values = numbers(await file.text())
  if (mine !== turn) return
  history.replaceState(null, "", location.pathname)
  $("check").scrollIntoView()
  const wrong = values.length < LENGTH - 1
    ? `This file has ${values.length.toLocaleString("en-US")} numbers. EpiDetect needs ${LENGTH.toLocaleString("en-US")}, which is 23.6 seconds of one EEG channel at ${RATE} Hz.`
    : values.every((v) => v === values[0]) ? "This file is a flat line, so there's nothing to look at." : ""
  if (wrong) {
    show(null, file.name)
    return problem(wrong)
  }
  const used = values.slice(0, LENGTH)
  show(used, file.name, values.length > LENGTH ? `the first ${seconds(used)}` : seconds(used))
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
  $("says").className = `says ${found}`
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
    const text = document.createElement("span")
    text.textContent = r.text
    const bar = document.createElement("div")
    bar.className = r.effect < 0 ? "size down" : "size"
    bar.style.setProperty("--size", `${(Math.abs(r.effect) / biggest) * 100}%`)
    bar.append(document.createElement("i"))
    const side = document.createElement("span")
    side.className = "skip"
    side.textContent = r.effect < 0 ? ", points away from a seizure" : ", points to a seizure"
    text.append(side)
    row.append(text, bar)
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
}

const input = $("file")
const drop = $("open")
const choose = () => input.click()
drop.addEventListener("click", choose)
document.querySelector(".pill").addEventListener("click", (e) => { e.preventDefault(); choose() })
input.addEventListener("change", () => { if (input.files[0]) openFile(input.files[0]); input.value = "" })
addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over") })
addEventListener("dragleave", (e) => { if (!e.relatedTarget) drop.classList.remove("over") })
addEventListener("drop", (e) => {
  e.preventDefault()
  drop.classList.remove("over")
  if (e.dataTransfer.files[0]) openFile(e.dataTransfer.files[0])
})
addEventListener("resize", draw)
document.fonts?.ready.then(draw)

// the address says which sample is open: every sample is a link like #S022
const asked = () => [...SAMPLES.seizure, ...SAMPLES.normal].find((name) => name === location.hash.slice(1))
function go() {
  if (!asked()) return
  openSample(asked())
  $("check").scrollIntoView()
}
addEventListener("hashchange", go)
document.addEventListener("click", (e) => {                        // a second click on the open one leads back to it
  const link = e.target.closest?.("a")
  if (link && asked() && link.hash === location.hash) $("check").scrollIntoView()
})
if (asked()) go()
else openSample("S022")
