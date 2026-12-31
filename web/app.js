// The Ask Physics page: boots the Python engine in a worker when the visitor
// goes to ask something, sends questions, and renders the answer. Every string
// from the question or the engine goes in through textContent, never innerHTML.

import { play } from "./drop.js";
import { SAMPLE } from "./sample.js";

const form = document.getElementById("ask-form");
const input = document.getElementById("question");
const button = document.getElementById("ask-button");
const result = document.getElementById("result");
const engineLine = document.getElementById("engine");
const engineText = document.getElementById("engine-text");

const STATUS = {
  answered: "Answered",
  degraded: "No answer yet",
  refused: "Can't be answered",
};
const ORIGIN = { given: "from your question", constant: "constant", assumption: "assumed" };
const REDIRECT_MARKER = " A close question that can be answered:";

let worker = null;
let nextId = 0;
const pending = new Map();

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function setEngine(state, text) {
  engineLine.className = `engine ${state}`;
  engineText.textContent = text;
}

function startEngine() {
  if (worker) return;
  worker = new Worker("worker.js", { type: "module" });
  setEngine("booting", "Starting Python…");
  worker.onmessage = ({ data }) => {
    if (data.type === "status") {
      setEngine("booting", `Step ${data.step} of ${data.total}: ${data.text}…`);
    } else if (data.type === "ready") {
      const d = data.info.data;
      setEngine(
        "ready",
        `Engine ready: askphysics ${data.info.version} with ${d.equations} equations, running on your device.`,
      );
      document.getElementById("version").textContent = data.info.version;
    } else if (data.type === "answer" || data.type === "error") {
      const settle = pending.get(data.id);
      if (data.type === "error") {
        setEngine("failed", `Engine error: ${data.message}`);
        if (settle) settle.reject(new Error(data.message));
      } else if (settle) {
        settle.resolve(data.payload);
      }
      pending.delete(data.id);
    }
  };
  worker.onerror = (event) => setEngine("failed", `Engine crashed: ${event.message || "unknown error"}`);
  worker.postMessage({ type: "boot" });
}

function askEngine(question) {
  startEngine();
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ type: "ask", id, question });
  });
}

function row(rows, label, ...nodes) {
  rows.append(el("dt", "", label));
  const dd = el("dd");
  dd.append(...nodes);
  rows.append(dd);
}

function list(items, className) {
  const ul = el("ul", className);
  for (const item of items) ul.append(el("li", "", item));
  return ul;
}

// The page's planner is a stand-in (the Fermi models need PyTorch), and it names itself in its
// messages. Its explanation only repeats the rows above it, so an answer leaves it out.
const standIn = (text) => /FakeLLMClient/.test(text);

function equation(eq) {
  const line = el("div");
  if (eq.math) line.append(el("span", "eq-math", eq.math));
  // Each equation opens its docs page (ids are lowercase words and digits).
  if (/^[a-z0-9_]+$/.test(eq.id)) {
    const link = el("a", "eq-id", eq.name);
    link.href = `/docs/${eq.id}/`;
    line.append(link);
  } else {
    line.append(el("span", "eq-id", eq.name));
  }
  if (eq.source) line.append(el("span", "eq-src", eq.source));
  return line;
}

function given(k) {
  const line = el("div", "input-row");
  line.append(el("span", "val", `${k.symbol} = ${k.value} ${k.unit}`), el("span", "tag", ORIGIN[k.origin] || k.origin));
  return line;
}

function renderCard({ answer, display }) {
  const card = el("article", `card ${answer.status}`);
  const head = el("div", "card-head");
  head.append(el("span", "badge", STATUS[answer.status]));
  card.append(head, el("p", "question", answer.question));

  if (display.result) {
    const big = el("div", "big", `${display.result.value} `);
    big.append(el("span", "unit", display.result.unit));
    card.append(big);
  }

  const rows = el("dl", "rows");
  if (display.inputs.length) row(rows, "Given", ...display.inputs.map(given));
  if (display.equations.length) row(rows, "Equation", ...display.equations.map(equation));

  if (answer.status === "refused" && answer.redirect) {
    row(rows, "Why", display.why || answer.explanation.split(REDIRECT_MARKER)[0]);
    const redirect = el("button", "redirect", answer.redirect);
    redirect.type = "button";
    redirect.addEventListener("click", () => submit(answer.redirect));
    row(rows, "Try instead", redirect);
  } else if (!standIn(answer.explanation)) {
    row(rows, answer.status === "answered" ? "In words" : "Why", answer.explanation);
  }
  if (answer.status === "degraded" && answer.caveats.some(standIn)) {
    row(rows, "On this page", "The planner here only handles dropped objects. Everything else waits for the Fermi models, which ship with v0.4.");
  }

  if (answer.assumptions.length) row(rows, "Assuming", list(answer.assumptions));
  if (answer.status === "answered") {
    row(rows, "Confidence", `${answer.confidence.score.toFixed(2)} out of 1, ${answer.confidence.label}`);
  }
  const caveats = answer.caveats.filter((c) => !standIn(c));
  if (caveats.length) row(rows, "Caveats", list(caveats, "caveats"));

  card.append(rows);
  return card;
}

// Drop the ball from the answer's own height, when the answer is a drop from rest.
function animate({ answer }) {
  const value = (symbol) => answer.inputs.find((k) => k.symbol === symbol);
  const [d, a, v0] = [value("d"), value("a"), value("v0")];
  const drop = answer.status === "answered" && answer.equations_used.some((e) => e.id === "kin_v_squared");
  if (drop && d?.unit === "m" && a?.unit === "m/s^2" && v0?.value === 0) {
    play({ metres: d.value, g: a.value, speed: answer.final_value });
  }
}

async function submit(question) {
  question = question.trim();
  if (!question) return;
  input.value = question;
  button.disabled = true;
  button.textContent = "Solving…";
  result.replaceChildren(el("p", "engine", "Solving…"));
  try {
    const payload = await askEngine(question);
    result.replaceChildren(renderCard(payload));
    animate(payload);
  } catch (error) {
    result.replaceChildren(el("p", "error", `Something broke: ${error.message}. Reload the page to retry.`));
  } finally {
    button.disabled = false;
    button.textContent = "Ask";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  submit(input.value || input.placeholder);
});

for (const chip of document.querySelectorAll("#examples button")) {
  chip.addEventListener("click", () => submit(chip.textContent));
}

// Load the ~15 MB engine only once the visitor goes to ask something.
input.addEventListener("focus", startEngine, { once: true });

// Until then, the page shows a real answer.
result.replaceChildren(renderCard(SAMPLE));
animate(SAMPLE);

for (const copy of document.querySelectorAll(".copy")) {
  copy.addEventListener("click", async () => {
    const text = copy.previousElementSibling.textContent;
    try {
      await navigator.clipboard.writeText(text);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Select it";
    }
    setTimeout(() => (copy.textContent = "Copy"), 1500);
  });
}
