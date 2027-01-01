import { busy, choices, getJson, h, intro, paintGrey, slider, statusLine } from "../lib.js";

export function render(main) {
  let label = 7, frames = [], steps = [], timer = 0;
  const status = statusLine();
  const tiles = Array.from({ length: 16 }, () => h("canvas", { width: 28, height: 28 }));
  const sheet = h("div", { class: "tiles", role: "img", "aria-label": "Sixteen generated pictures" }, tiles);
  const pickers = h("div");
  const stepCount = slider("Steps", { min: 4, max: 40, step: 1, value: 20 });
  const guidance = slider("Follow the label", { min: 1, max: 6, step: 0.5, value: 2, format: (v) => `${v.toFixed(1)}x` });
  const seed = h("input", { type: "number", min: "0", max: "4294967295", value: "1", required: true });
  const scrub = h("input", { type: "range", min: "0", max: "0", value: "0", disabled: true, "aria-label": "Position between noise and finished picture" });
  const position = h("output", {}, "");

  const paint = (index) => {
    tiles.forEach((tile, i) => paintGrey(tile, frames[index], i * 784));
    scrub.value = String(index); position.textContent = `step ${steps[index]} of ${steps.at(-1)}`;
  };
  scrub.addEventListener("input", () => { clearInterval(timer); paint(Number(scrub.value)); });
  const play = () => {
    clearInterval(timer);
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return paint(frames.length - 1);
    let index = 0; paint(0);
    timer = setInterval(() => { if (++index >= frames.length) clearInterval(timer); else paint(index); }, 110);
  };
  const create = h("button", { onclick: () => {
    if (!seed.reportValidity()) return;
    busy(create, status, "Making sixteen pictures.", async () => {
      const body = await getJson("genai/images", { json: { label, count: 16, steps: stepCount.value, guidance: guidance.value, seed: Number(seed.value) } });
      frames = body.frames.map((frame) => Uint8Array.from(atob(frame), (c) => c.charCodeAt(0)));
      steps = body.frame_steps; scrub.max = String(frames.length - 1); scrub.disabled = false; play();
    });
  } }, "Make pictures");

  main.append(
    intro("Image maker", "Pick a subject. The model starts from random noise and, at each step, moves every pixel a little closer to a picture."),
    h("div", { class: "split" },
      h("div", { class: "stack" }, pickers, stepCount.node, guidance.node,
        h("label", { class: "field" }, h("span", {}, "Seed"), seed),
        h("p", { class: "soft small" }, "The same seed and settings always give the same pictures."),
        h("div", { class: "row" }, create, h("button", { class: "quiet", onclick: () => { seed.value = String(Math.floor(Math.random() * 1e6)); create.click(); } }, "Surprise me")), status.node),
      h("div", { class: "stack" }, sheet, h("label", { class: "field" }, h("span", {}, "From noise to picture", position), scrub))));
  getJson("genai/classes").then((body) => {
    pickers.append(choices("Subject", body.classes.map((name, i) => [i, name]), label, (value) => { label = value; create.click(); }));
    create.click();
  }).catch(status.fail);
  return () => clearInterval(timer);
}
