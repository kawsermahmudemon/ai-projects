import { getJson, h, percent } from "../lib.js";
import { drawingPad } from "./pad.js";

const PROJECTS = [
  ["digits", "Digits", "Reads handwritten digits and shows which strokes it relied on.", (r) => `${percent(r.digits_accuracy, 2)} right on 10,000 test digits`],
  ["vision", "Vision", "Finds objects, faces and body poses in photos or from your camera, and edits the background.", () => "8 modes, live camera"],
  ["images", "Image maker", "Turns noise into pictures of digits and clothes, step by step.", (r) => `${(r.images_parameters / 1e6).toFixed(2)} million parameters, trained from scratch`],
  ["writer", "Writer", "A small language model that writes like Shakespeare and shows every choice it makes.", (r) => `${(r.writer_parameters / 1e6).toFixed(2)} million parameters, trained from scratch`],
  ["tables", "Tables", "Trains models on your spreadsheet and tells you honestly how good they are.", () => "3 models compared on every table"],
  ["text", "Text", "Finds the mood, topic, names and key sentences in a text.", (r) => `Topics ${percent(r.topics_accuracy, 1)}, mood ${percent(r.sentiment_accuracy, 1)} right on test sets`],
  ["chat", "Chat", "Answers questions from your documents, in English or Bangla, and shows the source.", () => "PDF, text and Markdown"],
];

export function render(main) {
  const drawing = drawingPad();
  const results = new Map(PROJECTS.map(([id]) => [id, h("span", { class: "soft" })]));
  main.append(
    h("section", { class: "hero" },
      h("div", { class: "stack" }, drawing.pad, h("div", { class: "row" }, h("button", { class: "quiet", onclick: drawing.clear }, "Clear the pad"))),
      h("div", { class: "stack" },
        h("h1", {}, "Seven AI projects you can try right here"),
        h("p", {}, "Start with the pad. A network trained for this page reads your handwriting as soon as you lift the pen."),
        drawing.verdict, drawing.status.node)),
    h("section", {}, h("h2", {}, "All projects"),
      h("ul", { class: "index" }, PROJECTS.map(([id, title, text]) =>
        h("li", {}, h("a", { href: `#/${id}` }, h("b", {}, title), h("span", {}, text), results.get(id)))))));
  getJson("overview").then((overview) => {
    for (const [id, , , describe] of PROJECTS) results.get(id).textContent = describe(overview);
  }).catch(() => {});
}
