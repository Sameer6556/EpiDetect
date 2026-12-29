// Plain words for what the model measures. It knows names like "Max | DWT D1 (gamma 43-87Hz) Wavelet Entropy",
// which is the highest of 16 pieces, the band from 43 to 87 Hz, and the measure.

const WAVES = { 0: "slowest waves", 5: "slow waves", 11: "medium waves", 22: "fast waves", 43: "fastest waves" }

const strong = (w) => `How strong the ${w} are`
const IN_BAND = {
  "Wavelet Entropy": (w) => `How evenly the ${w} are spread out`,
  "Kurtosis": (w) => `How spiky the ${w} are`,
  "Skewness": (w) => `How lopsided the ${w} are`,
  "Zero-Cross Rate": (w) => `How quickly the ${w} go up and down`,
  "Coeff Var": (w) => `How much the ${w} vary`,
  "Mean": (w) => `The average level of the ${w}`,
  "Max": (w) => `The highest peak of the ${w}`,
  "Max Abs": (w) => `The highest peak of the ${w}`,
  "Min": (w) => `The lowest dip of the ${w}`,
  "Min Abs": (w) => `How close to zero the ${w} get`,
  "Variance": strong, "Energy": strong, "Std Dev": strong, "RMS": strong, "Mean Abs Dev": strong,
}

const WHOLE = {
  "Signal Mean": "The average level of the signal",
  "Signal Std": "How far the signal swings", "Signal Variance": "How far the signal swings", "RMS": "How far the signal swings",
  "Mean Abs Value": "How far the signal swings", "IQR": "How far the signal swings", "Median Abs Dev": "How far the signal swings",
  "Signal Max": "The highest peak", "Signal Min": "The lowest dip", "Peak-to-Peak Range": "From the lowest dip to the highest peak",
  "Kurtosis": "How spiky the signal is", "Skewness": "How lopsided the signal is",
  "Zero-Crossing Rate": "How often the signal crosses zero", "Line Length": "How much the line moves up and down",
  "Hjorth Mobility": "How fast the signal changes", "Hjorth Complexity": "How much the shape of the waves changes",
  "Total Power": "The strength of all waves together",
  "Delta Power (abs)": "How strong the slowest waves are", "Delta Power (rel)": "The share of the slowest waves",
  "Theta Power (abs)": "How strong the slow waves are", "Theta Power (rel)": "The share of the slow waves",
  "Alpha Power (abs)": "How strong the medium waves are", "Alpha Power (rel)": "The share of the medium waves",
  "Beta Power (abs)": "How strong the fast waves are", "Beta Power (rel)": "The share of the fast waves",
  "Gamma Power (abs)": "How strong the fastest waves are", "Gamma Power (rel)": "The share of the fastest waves",
  "Delta/Beta Ratio": "Slow waves compared with fast ones", "Slow/Fast Ratio": "Slow waves compared with fast ones",
  "Theta/Alpha Ratio": "Slow waves compared with medium ones",
  "Peak Frequency": "The speed of the strongest waves", "Median Frequency": "The usual speed of the waves",
  "Spectral Edge 95%": "How fast the waves get", "Spectral Spread": "How many speeds the waves have",
  "Sample Entropy": "How hard the signal is to predict",
  "Perm Entropy (ord 3)": "How mixed the ups and downs are", "Perm Entropy (ord 4)": "How mixed the ups and downs are",
  "DFA": "How long a pattern carries on", "Hurst Exponent": "How long a pattern carries on",
  "Higuchi Fractal Dim": "How jagged the line is",
}

const EXACT = {
  "Coeff Var": "coefficient of variation", "Std Dev": "standard deviation", "Zero-Cross Rate": "zero crossing rate",
  "Mean Abs Dev": "mean absolute deviation", "Median Abs Dev": "median absolute deviation", "Max Abs": "largest value",
  "Min Abs": "smallest value", "Max": "maximum", "Min": "minimum", "RMS": "RMS", "IQR": "IQR",
  "DFA": "detrended fluctuation analysis", "Higuchi Fractal Dim": "Higuchi fractal dimension", "Hurst Exponent": "Hurst exponent",
  "Hjorth Mobility": "Hjorth mobility", "Hjorth Complexity": "Hjorth complexity",
  "Perm Entropy (ord 3)": "permutation entropy", "Perm Entropy (ord 4)": "permutation entropy",
}

function split(feature) {
  const measure = feature.split(" | ")[1]
  const band = measure.match(/^DWT \w+ \(\w+ (\d+)-(\d+)Hz\) (.+)$/)
  return band ? { from: band[1], to: band[2], measure: band[3] } : { measure }
}

export function plain(feature) {
  const { from, measure } = split(feature)
  return (from === undefined ? WHOLE[measure] : IN_BAND[measure]?.(WAVES[from])) ?? exact(feature)
}

export function exact(feature) {
  const { from, to, measure } = split(feature)
  const name = EXACT[measure] ?? measure.replace(" (abs)", "").replace(" (rel)", ", share of the total").toLowerCase()
  const text = from === undefined ? name : `${name}, ${from} to ${to} Hz`
  return text[0].toUpperCase() + text.slice(1)
}

// Several features measure the same thing in slightly different ways. Their effects add up.
export function grouped(effects) {
  const groups = new Map()
  for (const { feature, effect } of effects) {
    const text = plain(feature)
    const group = groups.get(text) ?? { text, effect: 0, top: 0, exact: "" }
    group.effect += effect
    if (Math.abs(effect) > group.top) Object.assign(group, { top: Math.abs(effect), exact: exact(feature) })
    groups.set(text, group)
  }
  return [...groups.values()].sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect))
}
