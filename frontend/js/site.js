// On every page: the menus at the top, the menu button on small screens, the row of samples, and links to a question.
const nav = document.getElementById("nav")
const burger = document.querySelector(".burger")
const menus = [...nav.querySelectorAll("button[aria-controls]")]

const show = (which) => menus.forEach((b) => b.setAttribute("aria-expanded", b === which))
function whole(on) {
  nav.classList.toggle("open", on)
  burger.setAttribute("aria-expanded", on)
  if (!on) show(null)
}

burger.addEventListener("click", () => whole(!nav.classList.contains("open")))
menus.forEach((b) => b.addEventListener("click", () => show(b.getAttribute("aria-expanded") === "true" ? null : b)))
nav.addEventListener("click", (e) => { if (e.target.closest("a")) whole(false) })
document.addEventListener("click", (e) => { if (!e.target.closest(".head")) whole(false) })
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return
  const open = menus.find((b) => b.getAttribute("aria-expanded") === "true")
  if (open) { show(null); open.focus() } else if (nav.classList.contains("open")) { whole(false); burger.focus() }
})
nav.addEventListener("focusout", (e) => { if (e.relatedTarget && !nav.contains(e.relatedTarget) && e.relatedTarget !== burger) whole(false) })

// a link to a question opens it
function question() {
  const wanted = document.getElementById(location.hash.slice(1))
  if (wanted?.tagName === "DETAILS") wanted.open = true
}
addEventListener("hashchange", question)
question()

const belt = document.querySelector(".belt ul")
if (belt) {
  const [back, on] = document.querySelectorAll(".arrow")
  const ends = () => {
    back.disabled = belt.scrollLeft < 8
    on.disabled = belt.scrollLeft > belt.scrollWidth - belt.clientWidth - 8
  }
  const step = (way) => belt.scrollBy({ left: way * (belt.clientWidth - 60), behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" })
  back.addEventListener("click", () => step(-1))
  on.addEventListener("click", () => step(1))
  belt.addEventListener("scroll", ends, { passive: true })
  addEventListener("resize", ends)
  ends()
}
