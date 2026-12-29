// Runs the web page's model on the signals it is given and prints the answers. test_browser.py uses it.

import { readFileSync } from "node:fs"
import { gunzipSync } from "node:zlib"
import { analyse, unpack } from "../../frontend/js/model.js"

const file = gunzipSync(readFileSync(new URL("../../frontend/model.bin", import.meta.url)))
const model = unpack(new Uint8Array(file).buffer)
const signals = JSON.parse(readFileSync(0, "utf8"))
console.log(JSON.stringify(signals.map((signal) => analyse(signal, model))))
