// The falling ball beside the question: a drop drawn to scale and played in real time, with its
// position marked at equal time intervals, like a strobe photograph. It illustrates the answer
// the engine gave (same height, same acceleration); the landing speed it shows is the engine's.

const NS = "http://www.w3.org/2000/svg";
const TOP = 24;
const GROUND = 560;
const X = 150;
const still = window.matchMedia("(prefers-reduced-motion: reduce)");

const svg = document.querySelector("#drop svg");
const caption = document.getElementById("drop-caption");
let frame = 0;
let last = null;

function add(tag, attrs, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  svg.append(node);
  return node;
}

// The smallest 1, 2 or 5 times a power of ten that divides `span` into at most `most` parts.
function niceStep(span, most) {
  const power = 10 ** Math.floor(Math.log10(span / most));
  return [1, 2, 5, 10].map((m) => m * power).find((step) => span / step <= most + 1e-9);
}

const tidy = (n) => String(Number(n.toPrecision(3)));

/** Draw and play a drop. `metres` and `g` are SI; `speed` is the engine's landing speed. */
export function play({ metres, g, speed }) {
  if (!(metres > 0) || !(g > 0)) return;
  last = { metres, g, speed };
  cancelAnimationFrame(frame);
  svg.replaceChildren();
  const y = (d) => TOP + (d / metres) * (GROUND - TOP);
  const total = Math.sqrt((2 * metres) / g);

  // The ruler, in metres above the ground.
  add("line", { class: "ruler", x1: 52, x2: 52, y1: TOP, y2: GROUND });
  const step = niceStep(metres, 10);
  for (let h = 0; h <= metres * 1.0001; h += step) {
    const at = y(metres - h);
    add("line", { class: "ruler", x1: 52, x2: 62, y1: at, y2: at });
    add("text", { x: 44, y: at + 4.5, "text-anchor": "end" }, h === 0 ? "0 m" : tidy(h));
  }
  const floor = GROUND + 10;
  add("line", { class: "ground", x1: 52, x2: 400, y1: floor, y2: floor });
  for (let x = 64; x <= 400; x += 14) {
    add("line", { class: "hatch", x1: x, x2: x - 10, y1: floor + 2, y2: floor + 12 });
  }

  // One flash per interval, each with its time and speed.
  const flash = niceStep(total, 7);
  const flashes = [];
  for (let i = 0; i * flash < total - flash * 0.15; i++) {
    const t = i * flash;
    const at = y(0.5 * g * t * t);
    const label = Math.max(at, flashes.length ? flashes.at(-1).label + 15 : 0);
    flashes.push({ t, label, nodes: [
      add("circle", { class: "ghost", cx: X, cy: at, r: 9 }),
      add("text", { class: "t", x: X + 34, y: label + 4.5 }, `${tidy(t)} s`),
      add("text", { x: X + 86, y: label + 4.5 }, i ? `${tidy(g * t)} m/s` : "let go"),
    ] });
  }
  const ball = add("circle", { class: "ball", cx: X, r: 10 });
  const impact = add("text", { class: "impact", x: X + 34, y: GROUND + 2 }, `${tidy(speed)} m/s`);

  const rate = Math.max(1, total / 6);
  const pace = rate > 1 ? `Played at ${tidy(rate)} times real speed.` : "In real time.";
  caption.textContent = `${tidy(metres)} m, to scale, no air. One flash every ${tidy(flash)} s. ${pace}`;

  const show = (t) => {
    ball.setAttribute("cy", y(Math.min(0.5 * g * t * t, metres)));
    for (const f of flashes) for (const n of f.nodes) n.classList.toggle("off", f.t > t);
    impact.classList.toggle("off", t < total);
  };
  if (still.matches) return show(total);
  show(0);
  let start = null;
  const tick = (now) => {
    start ??= now + 350; // a beat before it lets go
    const t = Math.max(0, ((now - start) / 1000) * rate);
    show(Math.min(t, total));
    if (t < total) frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}

document.getElementById("drop-again").addEventListener("click", () => last && play(last));
