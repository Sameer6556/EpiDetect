// Runs the trained model in the browser. backend/export_model.py saves it to model.bin:
// eight types of model, each trained with five random seeds. The average of all 40 scores is the answer.

import { clean, measure } from "./features.js"

// ---- opening the file

export async function load(url, progress = () => {}) {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`The model file gave ${res.status}`)
  const size = Number(res.headers.get("content-length")) || 3.6e6
  let got = 0
  const counted = new TransformStream({
    transform(chunk, out) {
      got += chunk.length
      progress(Math.min(got / size, 1))
      out.enqueue(chunk)
    },
  })
  const unzipped = res.body.pipeThrough(counted).pipeThrough(new DecompressionStream("gzip"))
  return unpack(await new Response(unzipped).arrayBuffer())
}

const TYPES = { u1: Uint8Array, u2: Uint16Array, u4: Uint32Array, f4: Float32Array, f8: Float64Array }

// The file is the length of a JSON description, the description, then the arrays it points to
export function unpack(buffer) {
  const length = new DataView(buffer).getUint32(0, true)
  const text = new TextDecoder().decode(new Uint8Array(buffer, 4, length))
  return JSON.parse(text, (_, v) => (v?.type ? new TYPES[v.type](buffer, 4 + length + v.at, v.length) : v))
}

// ---- the answer

export function analyse(signal, model) {
  const x = prepare(signal, model)
  const probability = average(scores(x, model).flat())
  const seizure = probability >= model.threshold

  const effects = explain(model.seeds[0].rf, x)
  const order = model.names.map((_, i) => i).sort((p, q) => Math.abs(effects[q]) - Math.abs(effects[p]))
  return {
    prediction: seizure ? "Seizure" : "Normal",
    probability,
    confidence: Math.round((seizure ? probability : 1 - probability) * 1000) / 10,
    reasons: order.slice(0, 8).map((i) => ({ feature: model.names[i], effect: effects[i] })),
    effects: model.names.map((feature, i) => ({ feature, effect: effects[i] })),
  }
}

// The chosen features, on the scale the model was trained on
export function prepare(signal, model) {
  const all = measure(clean(signal, model.filter))
  return Float64Array.from(model.chosen, (f, i) => (all[f] - model.mean[i]) / model.scale[i])
}

// One row for each seed, with the eight scores in it. 1 means seizure.
export function scores(x, model) {
  const single = Float32Array.from(x)  // these trees compare single precision numbers
  const away = distances(x, model.knn)
  const neighbours = nearest(away, model.knn)
  return model.seeds.map((m) => [
    boosted(m.hgb, x),
    forest(m.rf, single),
    forest(m.et, single),
    supportVectors(m.svm, away),
    network(m.mlp, x),
    boosted(m.gb, single),
    boosted(m.ada, single),
    neighbours,
  ])
}

const average = (a) => a.reduce((s, v) => s + v, 0) / a.length
const sigmoid = (v) => 1 / (1 + Math.exp(-v))

// ---- trees

const LEAF = 65535

// Walk down every tree and add up the leaves. The left child is the next node.
function addTrees({ feature, value, jump, roots }, x) {
  let total = 0
  for (let node of roots) {
    while (feature[node] !== LEAF) node += x[feature[node]] <= value[node] ? 1 : jump[node]
    total += value[node]
  }
  return total
}

const forest = (trees, x) => addTrees(trees, x) / trees.roots.length  // random forest, extra trees
const boosted = (trees, x) => sigmoid(trees.start + addTrees(trees, x))  // both gradient boostings, AdaBoost

// ---- neural network

function network(layers, x) {
  let values = x
  layers.forEach(({ weights, bias }, l) => {
    const next = Float64Array.from(bias)
    values.forEach((v, i) => {
      if (v !== 0) for (let o = 0; o < next.length; o++) next[o] += v * weights[i * next.length + o]
    })
    values = l < layers.length - 1 ? next.map((v) => Math.max(v, 0)) : next
  })
  return sigmoid(values[0])
}

// ---- models that compare with the training recordings

// Squared distance to each training recording
function distances(x, { rows }) {
  return Float64Array.from({ length: rows.length / x.length }, (_, r) => {
    let s = 0
    for (let i = 0; i < x.length; i++) s += (x[i] - rows[r * x.length + i]) ** 2
    return s
  })
}

// The closest five vote, and closer ones count for more
function nearest(away, { seizure, neighbours }) {
  const closest = Array.from(away.keys()).sort((p, q) => away[p] - away[q]).slice(0, neighbours)
  const exact = closest.filter((r) => away[r] === 0)
  if (exact.length) return average(exact.map((r) => seizure[r]))
  let yes = 0, all = 0
  for (const r of closest) {
    const weight = 1 / Math.sqrt(away[r])
    yes += weight * seizure[r]
    all += weight
  }
  return yes / all
}

function supportVectors({ rows, weights, start, gamma, a, b }, away) {
  let side = start
  rows.forEach((r, i) => { side += weights[i] * Math.exp(-gamma * away[r]) })
  const normal = Math.min(Math.max(sigmoid(-(side * a + b)), 1e-7), 1 - 1e-7)
  return 1 - settle(normal)
}

// scikit-learn's SVM library doesn't use that probability as it is. It gets close to it in
// a few steps and stops early, so this does the same steps to end on the same number.
function settle(normal) {
  const r = [[0, normal], [1 - normal, 0]]
  const q = [[r[1][0] ** 2, -r[1][0] * r[0][1]], [-r[1][0] * r[0][1], r[0][1] ** 2]]
  const p = [0.5, 0.5]
  for (let round = 0; round < 100; round++) {
    const qp = [0, 1].map((t) => q[t][0] * p[0] + q[t][1] * p[1])
    let total = p[0] * qp[0] + p[1] * qp[1]
    if (Math.max(Math.abs(qp[0] - total), Math.abs(qp[1] - total)) < 0.0025) break
    for (const t of [0, 1]) {
      const move = (total - qp[t]) / q[t][t]
      p[t] += move
      total = (total + move * (move * q[t][t] + 2 * qp[t])) / (1 + move) / (1 + move)
      for (const j of [0, 1]) {
        qp[j] = (qp[j] + move * q[t][j]) / (1 + move)
        p[j] /= 1 + move
      }
    }
  }
  return p[0]
}

// ---- why

// SHAP values for the random forest: how far each feature moved its score.
//
// Each leaf is worked out on its own. For every feature on the way to the leaf, `known` is 1 if this
// recording goes the leaf's way and 0 if it doesn't, and `unknown` is the share of training data that
// goes that way. A feature's effect is what changes when it goes from unknown to known, averaged over
// every order the features could be revealed in.
export function explain({ feature, value, jump, roots, reached }, x) {
  const single = Float32Array.from(x)
  const effects = new Float64Array(x.length)

  function visit(node, path) {
    if (feature[node] === LEAF) {
      if (value[node] > 0) shareOut(value[node], path, effects)
      return
    }
    const f = feature[node]
    const goesLeft = single[f] <= value[node]
    for (const [child, taken] of [[node + 1, goesLeft], [node + jump[node], !goesLeft]]) {
      const share = reached[child] / reached[node]
      const before = path.find((step) => step.f === f) || { known: 1, unknown: 1 }
      const step = { f, known: taken ? before.known : 0, unknown: before.unknown * share }
      visit(child, [...path.filter((s) => s.f !== f), step])
    }
  }
  for (const root of roots) visit(root, [])
  return effects.map((v) => v / roots.length)
}

function shareOut(leaf, path, effects) {
  const n = path.length
  for (const { f, known, unknown } of path) {
    // ways[k] adds up every choice of k known features among the others
    let ways = [1]
    for (const other of path) {
      if (other.f === f) continue
      const next = new Array(ways.length + 1).fill(0)
      ways.forEach((w, k) => {
        next[k] += w * other.unknown
        next[k + 1] += w * other.known
      })
      ways = next
    }
    // a group of k comes up in one of n * (n - 1 choose k) orders
    let orders = 1 / n
    let total = 0
    ways.forEach((w, k) => {
      total += w * orders
      orders *= (k + 1) / (n - 1 - k)
    })
    effects[f] += (known - unknown) * total * leaf
  }
}
