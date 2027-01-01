import { filePicker, getJson, h, intro, percent, shrinkPhoto } from "../lib.js";
import { drawingPad, explanation } from "./pad.js";

export function render(main) {
  const why = explanation();
  const drawing = drawingPad(why.show);
  const facts = h("section", { class: "stack below" });
  main.append(
    intro("Digits", "Draw one digit, or use a photo of one on plain paper. The network scales it to the size it was trained on and names it."),
    h("div", { class: "split drawing" },
      h("div", { class: "stack" }, drawing.pad,
        h("div", { class: "row" }, h("button", { class: "quiet", onclick: drawing.clear }, "Clear the pad"),
          filePicker("Use a photo", "image/*", async (file) => { drawing.clear(); drawing.recognise(await shrinkPhoto(file)); }))),
      h("div", { class: "stack" }, drawing.verdict, drawing.status.node, why.node)),
    facts);
  getJson("digits/metrics").then((m) => {
    const mistakes = m.confusion_matrix.flatMap((row, truth) => row.map((count, guess) => ({ truth, guess, count })))
      .filter((cell) => cell.truth !== cell.guess).sort((a, b) => b.count - a.count).slice(0, 4);
    facts.append(h("h2", {}, "How good is it?"),
      h("p", {}, `It read ${percent(m.test_accuracy, 2)} of 10,000 test digits correctly and got ${m.test_errors} wrong. The network has ${m.parameters.toLocaleString("en")} parameters.`),
      h("p", { class: "soft" }, `Most common mistakes: ${mistakes.map((c) => `${c.truth} read as ${c.guess} (${c.count} times)`).join(", ")}.`));
  }).catch(() => {});
}
