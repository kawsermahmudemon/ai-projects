import { bars, busy, getJson, h, intro, percent, statusLine } from "../lib.js";

const EXAMPLES = {
  "A review": "I wanted to love this phone. The screen is gorgeous and the camera is brilliant, but the battery is awful and the support team was rude. I would not buy it again.",
  "A news story": "Researchers at the University of Dhaka said on Monday that a new satellite system can warn farmers of floods up to five days in advance. The system combines rainfall data from NASA with river sensors in northern Bangladesh. In a trial last year, warnings reached 40,000 families by text message. Most of them moved their cattle and grain before the water arrived. The team now hopes to cover the whole country by 2028. The project received $2 million from the World Bank. Engineers are still working on places where mobile coverage is weak.",
};
const KINDS = { PERSON: "person", ORG: "organisation", GPE: "place", LOC: "place", DATE: "date", TIME: "time", MONEY: "money", PERCENT: "percentage", NORP: "group", CARDINAL: "number", ORDINAL: "rank", QUANTITY: "amount", FAC: "building", EVENT: "event", PRODUCT: "product", WORK_OF_ART: "title", LAW: "law", LANGUAGE: "language" };

export function render(main) {
  const status = statusLine();
  const input = h("textarea", { rows: "10", maxlength: "20000", placeholder: "Paste English text here" });
  input.value = EXAMPLES["A review"];
  const output = h("div", { class: "stack" });
  const analyse = h("button", { onclick: () => busy(analyse, status, "Reading the text.", async () => {
    const text = input.value;
    const [body, summary] = await Promise.all([
      getJson("nlp/analyse", { json: { text } }),
      getJson("nlp/summary", { json: { text, sentences: 2 } }).catch((error) => { if (error.status === 422) return null; throw error; }),
    ]);
    output.replaceChildren(...report(text, body, summary));
  }) }, "Analyse the text");
  main.append(
    intro("Text", "Paste a review, an article or a message in English."),
    h("div", { class: "split" },
      h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "Your text"), input),
        h("div", { class: "row" }, analyse, Object.entries(EXAMPLES).map(([title, text]) => h("button", { class: "quiet", onclick: () => { input.value = text; analyse.click(); } }, title))), status.node),
      output));
  analyse.click();
}

function report(text, body, summary) {
  const { sentiment, topic, entities, keywords } = body;
  const parts = [];
  const known = sentiment.label !== "unknown";
  parts.push(h("section", { class: "tight" }, h("h2", {}, "Mood"),
    h("p", { class: `answer ${sentiment.label}` }, known ? sentiment.label[0].toUpperCase() + sentiment.label.slice(1) : "Cannot tell"),
    known ? h("p", { class: "soft" }, `${percent(sentiment.scores.positive)} positive, ${percent(sentiment.scores.negative)} negative`) : h("p", { class: "soft" }, "None of these words appeared in the training text. The model reads English only."),
    known && wordEffects(text, sentiment)));
  if (topic.label !== "unknown") parts.push(h("section", { class: "tight" }, h("h2", {}, "News topic"),
    bars(Object.entries(topic.scores).sort((a, b) => b[1] - a[1]).map(([label, value], i) => ({ label, value, tone: i ? "" : "top" })), { labelWidth: "11.5rem", max: 1 })));
  if (summary) parts.push(h("section", { class: "tight" }, h("h2", {}, "Key sentences"), summary.sentences.map((s) => h("p", {}, s.text))));
  if (entities.length) parts.push(h("section", { class: "tight" }, h("h2", {}, "Names, places and numbers"), markEntities(text, entities)));
  if (keywords.length) parts.push(h("section", { class: "tight" }, h("h2", {}, "Keywords"), h("p", {}, keywords.map((k) => k.text).join(", "))));
  return parts;
}

/** Tint single words by how strongly they pushed towards positive (green) or negative (red). */
function wordEffects(text, sentiment) {
  const winner = sentiment.scores.positive >= sentiment.scores.negative ? 1 : -1;
  const effects = new Map(sentiment.reasons.filter((r) => !r.text.includes(" ")).map((r) => [r.text, r.effect * winner]));
  const top = Math.max(...[...effects.values()].map(Math.abs), 1e-9);
  const pieces = text.split(/([\p{L}\p{N}]+(?:['\u2019][\p{L}\p{N}]+)?)/u).map((piece) => {
    const effect = effects.get(piece.toLowerCase().replace("\u2019", "'"));
    return effect === undefined ? piece : h("mark", { class: effect > 0 ? "up" : "down", vars: { "--force": `${Math.round(15 + (Math.abs(effect) / top) * 45)}%` } }, piece);
  });
  return h("div", { class: "tight" }, h("p", { class: "marked" }, pieces), h("p", { class: "soft small" }, "Green words made the text look positive, red words negative."));
}

function markEntities(text, entities) {
  // Python counts characters, JavaScript counts UTF-16 units, so work on whole characters.
  const characters = [...text];
  const pieces = [];
  let position = 0;
  for (const entity of entities) {
    pieces.push(characters.slice(position, entity.start).join(""), h("mark", {}, entity.text, h("small", {}, KINDS[entity.label] ?? entity.label.toLowerCase())));
    position = entity.end;
  }
  return h("p", { class: "marked" }, pieces, characters.slice(position).join(""));
}
