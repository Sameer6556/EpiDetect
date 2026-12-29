// Cleans a recording and measures it. Gives the same 720 numbers, in the same order,
// as backend/preprocessing/preprocess.py and backend/features/extract.py.

const RATE = 173.61      // values per second in the Bonn recordings
const SEGMENTS = 16
const TINY = 1e-12       // keeps divisions and logs away from zero

// ---- small statistics

const sum = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s }
const mean = (a) => sum(a) / a.length
const sorted = (a) => Float64Array.from(a).sort()
const biggest = (a) => { let m = a[0]; for (let i = 1; i < a.length; i++) m = Math.max(m, a[i]); return m }
const smallest = (a) => { let m = a[0]; for (let i = 1; i < a.length; i++) m = Math.min(m, a[i]); return m }
const steps = (a) => Float64Array.from({ length: a.length - 1 }, (_, i) => a[i + 1] - a[i])
const entropy = (shares) => -sum(shares.map((p) => p * Math.log2(p + TINY)))

// average of (value - mean) to some power: 2 gives the variance
function moment(a, power) {
  const m = mean(a)
  let s = 0
  for (let i = 0; i < a.length; i++) s += (a[i] - m) ** power
  return s / a.length
}
const variance = (a) => moment(a, 2)
const spread = (a) => Math.sqrt(variance(a))
const rms = (a) => Math.sqrt(mean(a.map((v) => v * v)))

// value at a share q of the way through a sorted list
function quantile(list, q) {
  const at = q * (list.length - 1)
  const low = Math.floor(at)
  return low + 1 < list.length ? list[low] + (list[low + 1] - list[low]) * (at - low) : list[low]
}
const median = (a) => quantile(sorted(a), 0.5)
const middleSpread = (a) => { const s = sorted(a); return quantile(s, 0.75) - quantile(s, 0.25) }

// skewness and kurtosis, corrected for sample size. A flat line has neither.
function shape(a) {
  const n = a.length
  const m2 = moment(a, 2)
  if (m2 <= (Number.EPSILON * mean(a)) ** 2) return { skew: NaN, kurtosis: NaN }
  return {
    skew: (Math.sqrt((n - 1) * n) / (n - 2)) * (moment(a, 3) / m2 ** 1.5),
    kurtosis: (((n * n - 1) * moment(a, 4)) / m2 ** 2 - 3 * (n - 1) ** 2) / (n - 2) / (n - 3),
  }
}

// how often the signal changes sign
function crossings(a) {
  let count = 0
  for (let i = 1; i < a.length; i++) if (Math.sign(a[i]) !== Math.sign(a[i - 1])) count++
  return count / a.length
}

// slope of the best straight line through some points
function slope(x, y) {
  const mx = mean(x), my = mean(y)
  let top = 0, bottom = 0
  for (let i = 0; i < x.length; i++) {
    top += (x[i] - mx) * (y[i] - my)
    bottom += (x[i] - mx) ** 2
  }
  return top / bottom
}

// running total of the distance from the mean
function drift(a) {
  const m = mean(a)
  let s = 0
  return a.map((v) => (s += v - m))
}

// ---- cleaning

// Keep 0.5 to 85 Hz, then set the mean to 0 and the spread to 1.
export function clean(signal, filter) {
  // Both ends are extended by their own reflection, so the filter has settled before the recording starts
  const n = signal.length
  const extra = 3 * filter.b.length
  const long = new Float64Array(n + 2 * extra)
  long.set(signal, extra)
  for (let i = 0; i < extra; i++) {
    long[i] = 2 * signal[0] - signal[extra - i]
    long[extra + n + i] = 2 * signal[n - 1] - signal[n - 2 - i]
  }

  // Forwards then backwards, so nothing moves in time
  for (let pass = 0; pass < 2; pass++) {
    runFilter(long, filter)
    long.reverse()
  }

  const kept = long.slice(extra, extra + n)
  const m = mean(kept), s = spread(kept)
  return s > 0 ? kept.map((v) => (v - m) / s) : kept
}

function runFilter(x, { b, a, start }) {
  const memory = Float64Array.from(start, (v) => v * x[0])
  const last = memory.length - 1
  for (let n = 0; n < x.length; n++) {
    const input = x[n]
    const output = memory[0] + b[0] * input
    for (let i = 0; i < last; i++) memory[i] = memory[i + 1] + input * b[i + 1] - output * a[i + 1]
    memory[last] = input * b[last + 1] - output * a[last + 1]
    x[n] = output
  }
}

// ---- wavelet: 5 bands, 15 numbers each

const LOW = [
  -0.010597401784997278, 0.032883011666982945, 0.030841381835986965, -0.18703481171888114,
  -0.027983769416983849, 0.63088076792959036, 0.71484657055254153, 0.23037781330885523,
]
const HIGH = LOW.map((_, k) => (-1) ** k * LOW[LOW.length - 1 - k])

// Slide a filter along the signal and keep every second value
function halve(x, filter) {
  return Float64Array.from({ length: Math.ceil((x.length + filter.length - 1) / 2) }, (_, i) => {
    let s = 0
    for (let k = 0; k < filter.length; k++) {
      const at = 2 * i - k
      if (at >= 0 && at < x.length) s += filter[k] * x[at]
    }
    return s
  })
}

// Split into slow and fast parts four times. Slowest band first.
function wavelet(segment) {
  const bands = []
  let slow = segment
  for (let level = 0; level < 4; level++) {
    bands.unshift(halve(slow, HIGH))
    slow = halve(slow, LOW)
  }
  bands.unshift(slow)
  return bands.flatMap(bandFeatures)
}

function bandFeatures(c) {
  const size = c.map(Math.abs)
  const squares = c.map((v) => v * v)
  const energy = sum(squares)
  const m = mean(c)
  const { skew, kurtosis } = shape(c)
  return [
    m,
    biggest(c),
    smallest(c),
    variance(c),
    entropy(squares.map((v) => v / (energy + TINY))),
    energy,
    biggest(size),
    smallest(size),
    spread(c),
    kurtosis,
    skew,
    Math.sqrt(mean(squares)),
    crossings(c),
    mean(c.map((v) => Math.abs(v - m))),
    spread(c) / (Math.abs(m) + TINY),
  ]
}

// ---- time: 17 numbers

function timeFeatures(x) {
  const change = steps(x)
  const mobility = Math.sqrt(variance(change) / (variance(x) + TINY))
  const complexity = Math.sqrt(variance(steps(change)) / (variance(change) + TINY)) / (mobility + TINY)
  const teager = Float64Array.from({ length: x.length - 2 }, (_, i) => Math.abs(x[i + 1] ** 2 - x[i] * x[i + 2]))
  const middle = median(x)
  const { skew, kurtosis } = shape(x)
  return [
    mean(x),
    spread(x),
    variance(x),
    biggest(x),
    smallest(x),
    biggest(x) - smallest(x),
    kurtosis,
    skew,
    rms(x),
    crossings(x),
    mean(x.map(Math.abs)),
    mobility,
    complexity,
    sum(change.map(Math.abs)),
    mean(teager),
    middleSpread(x),
    median(x.map((v) => Math.abs(v - middle))),
  ]
}

// ---- frequency: 22 numbers

const BANDS = [[0.5, 4], [4, 8], [8, 13], [13, 30], [30, 85]]  // delta, theta, alpha, beta, gamma

function frequencyFeatures(x) {
  const n = x.length
  const wave = Float64Array.from({ length: n }, (_, i) => Math.cos((2 * Math.PI * i) / n))
  const quarter = n / 4  // a sine is a cosine a quarter turn later

  // How strong each frequency is
  const count = n / 2 - 1
  const freq = Float64Array.from({ length: count }, (_, i) => (i + 1) * (1 / (n * (1 / RATE))))
  const power = Float64Array.from({ length: count }, (_, i) => {
    let across = 0, up = 0
    for (let t = 0; t < n; t++) {
      const turn = (i + 1) * t
      across += x[t] * wave[turn % n]
      up += x[t] * wave[(turn + 3 * quarter) % n]
    }
    return across * across + up * up
  })

  const total = sum(power) + TINY
  const share = power.map((p) => p / total)
  const upTo = (part) => {  // the frequency with this part of the power below it
    let s = 0
    const at = share.findIndex((p) => (s += p) >= part)
    return freq[at < 0 ? count - 1 : at]
  }

  const band = BANDS.map(([low, high]) => sum(power.filter((_, i) => freq[i] >= low && freq[i] < high)))
  const [delta, theta, alpha, beta] = band
  const centre = sum(power.map((p, i) => freq[i] * p)) / total

  return [
    total,
    freq[power.indexOf(biggest(power))],
    sum(share.map((p, i) => freq[i] * p)),
    upTo(0.5),
    entropy(share),
    ...band.flatMap((p) => [p, p / total]),
    theta / (alpha + TINY),
    delta / (beta + TINY),
    (delta + theta) / (alpha + beta + TINY),
    upTo(0.95),
    upTo(0.85),
    centre,
    Math.sqrt(sum(power.map((p, i) => (freq[i] - centre) ** 2 * p)) / total),
  ]
}

// ---- nonlinear: 6 numbers

// How often short patterns that match keep matching one step later. Uses the first 100 values.
function sampleEntropy(segment) {
  const x = segment.slice(0, 100)
  const near = 0.2 * spread(x)
  if (near < 1e-10) return 0

  const matches = (length) => {
    let count = 0
    for (let i = 0; i < x.length - length; i++) {
      for (let j = 0; j < x.length - length; j++) {
        let k = 0
        while (k < length && Math.abs(x[i + k] - x[j + k]) < near) k++
        if (k === length && i !== j) count++
      }
    }
    return count
  }
  const short = matches(2)
  return short > 0 ? -Math.log((matches(3) + TINY) / (short + TINY)) : 0
}

// How varied the ups and downs are: 0 for one repeated pattern, 1 when all are equally common
function permutationEntropy(x, order) {
  const seen = new Map()
  const total = x.length - order + 1
  for (let i = 0; i < total; i++) {
    const ranks = Array.from({ length: order }, (_, k) => k).sort((p, q) => x[i + p] - x[i + q]).join()
    seen.set(ranks, (seen.get(ranks) || 0) + 1)
  }
  const patterns = order === 3 ? 6 : 24
  return entropy([...seen.values()].map((c) => c / total)) / Math.log2(patterns)
}

// Detrended fluctuation: how the wobble around a straight line grows with the window
const WINDOWS = [4, 5, 6, 7, 8, 9, 11, 12, 14, 17, 19, 23, 26, 30, 35, 41, 47, 55, 63]

function fluctuation(x) {
  const path = drift(x)
  const sizes = [], wobbles = []
  for (const size of WINDOWS) {
    const count = Math.floor(path.length / size)
    const centre = (size - 1) / 2
    let left = 0
    for (let w = 0; w < count; w++) {
      const part = path.subarray(w * size, (w + 1) * size)
      const m = mean(part)
      let along = 0, across = 0
      for (let i = 0; i < size; i++) {
        along += (part[i] - m) * (i - centre)
        across += (i - centre) ** 2
      }
      for (let i = 0; i < size; i++) left += (part[i] - m - (along / across) * (i - centre)) ** 2
    }
    const wobble = Math.sqrt(left / (count * size))
    if (wobble > 0) {
      sizes.push(Math.log(size))
      wobbles.push(Math.log(wobble))
    }
  }
  return sizes.length < 3 ? 0.5 : slope(sizes, wobbles)
}

// Higuchi fractal dimension: how the length of the curve grows when it's measured in smaller steps
function fractalDimension(x) {
  const n = x.length
  const scales = [], lengths = []
  for (let step = 1; step <= 8; step++) {
    const found = []
    for (let first = 1; first <= step; first++) {
      const points = Math.floor((n - first) / step)
      if (points < 2) continue
      let walked = 0
      for (let i = 1; i < points; i++) walked += Math.abs(x[first + i * step] - x[first + (i - 1) * step])
      found.push((walked * (n - 1)) / (step * points * step + TINY))
    }
    const length = found.length ? mean(found) : TINY
    if (length > 0) {
      scales.push(Math.log(1 / step))
      lengths.push(Math.log(length))
    }
  }
  return scales.length < 3 ? 1 : slope(scales, lengths)
}

function nonlinearFeatures(x) {
  return [
    sampleEntropy(x),
    permutationEntropy(x, 3),
    permutationEntropy(x, 4),
    fluctuation(x),
    fractalDimension(x),
    spread(drift(x)) / (Math.sqrt(x.length) + TINY),
  ]
}

// ---- all 720: 120 for each segment, then 6 summaries across the segments

export function measure(signal) {
  const size = Math.floor(signal.length / SEGMENTS)
  const segments = Array.from({ length: SEGMENTS }, (_, i) => {
    const x = signal.slice(i * size, (i + 1) * size)
    return [...wavelet(x), ...timeFeatures(x), ...frequencyFeatures(x), ...nonlinearFeatures(x)]
  })

  const summaries = [mean, spread, biggest, smallest, median, middleSpread]
  const features = summaries.flatMap((summary) =>
    segments[0].map((_, f) => {
      const values = segments.map((s) => s[f])
      return values.some(Number.isNaN) ? 0 : summary(values)
    }))
  return features.map((v) => (Number.isFinite(v) ? v : 0))
}
