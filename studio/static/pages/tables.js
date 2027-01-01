import { bars, busy, call, filePicker, formData, getJson, h, intro, percent, statusLine } from "../lib.js";

const TITLES = { titanic: "Titanic passengers", iris: "Iris flowers", diabetes: "Diabetes progression" };
const TARGETS = { titanic: "Survived", iris: "species", diabetes: "progression" };
const MEASURES = { accuracy: "Accuracy", balanced_accuracy: "Balanced accuracy", macro_f1: "F1, averaged over classes", rmse: "Typical error (RMSE)", mae: "Average error (MAE)", r2: "Variation explained (R\u00b2)" };
const share = (name) => ["accuracy", "balanced_accuracy", "macro_f1", "r2"].includes(name);
const show = (name, value) => (share(name) ? percent(value, 1) : value.toPrecision(4));

export function render(main) {
  let source = null;
  const status = statusLine(), trainStatus = statusLine();
  const samples = h("div", { class: "row" });
  const overview = h("div", { class: "stack" }), report = h("div", { class: "stack" });

  const load = async (next, target) => {
    status.say("Reading the table."); report.replaceChildren(); overview.replaceChildren();
    try {
      const body = await getJson("automl/profile", { form: formData(next) });
      source = next; status.say(); trainStatus.say();
      const names = body.columns.map((c) => c.name);
      const select = h("select", {}, names.map((name) => h("option", { value: name, selected: name === (target ?? names.at(-1)) }, name)));
      const start = h("button", { onclick: () => busy(start, trainStatus, "Training three models with cross-validation. This can take up to a minute.", async () => {
        report.replaceChildren();
        const request = { ...source, target: select.value };
        renderReport(await getJson("automl/train", { form: formData(request) }), request, report);
      }) }, "Train the models");
      overview.append(
        h("h2", {}, `${body.rows.toLocaleString("en")} rows, ${names.length} columns`),
        h("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": "First rows of the table" }, h("table", {},
          h("thead", {}, h("tr", {}, names.map((name) => h("th", { scope: "col" }, name)))),
          h("tbody", {}, body.preview.map((row) => h("tr", {}, names.map((name) => h("td", { title: String(row[name] ?? "") }, String(row[name] ?? "\u2013")))))))),
        h("div", { class: "row" }, h("label", { class: "field" }, h("span", {}, "Column to predict"), select)),
        h("div", { class: "row" }, start), trainStatus.node);
    } catch (error) { status.fail(error); }
  };

  main.append(
    intro("Tables", "Add a CSV file, pick the column you want to predict, and three models compete. The winner is then tested once on rows it has never seen."),
    h("div", { class: "stack" }, h("div", { class: "row" }, filePicker("Add a CSV file", ".csv,text/csv", (file) => load({ file })), samples), status.node, overview, report));
  getJson("automl/samples").then((body) => samples.append(...body.samples.map((name) =>
    h("button", { class: "quiet", onclick: () => load({ sample: name }, TARGETS[name]) }, TITLES[name] ?? name)))).catch(status.fail);
}

function renderReport(r, request, target) {
  const status = statusLine();
  const answer = h("p", { class: "answer", role: "status" });
  const inputs = r.fields.map((field) => {
    const control = !field.number && field.options.length
      ? h("select", {}, field.options.map((option) => h("option", { selected: option === String(field.example) }, option)))
      : h("input", field.number ? { type: "number", step: "any" } : { type: "text" });
    if (field.example !== null && control.tagName === "INPUT") control.value = field.example;
    return { field, control };
  });
  const ask = h("button", {}, "Predict");
  const save = h("button", { type: "button", class: "quiet", onclick: () => busy(save, status, "Preparing the file.", async () => {
    const url = URL.createObjectURL(await (await call("automl/download", { form: formData(request) })).blob());
    h("a", { href: url, download: "model.joblib" }).click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }) }, "Download the model");
  const form = h("form", { class: "stack", onsubmit: (event) => {
    event.preventDefault();
    busy(ask, status, "Predicting.", async () => {
      const row = Object.fromEntries(inputs.map(({ field, control }) => [field.name, control.value === "" ? null : field.number ? Number(control.value) : control.value]));
      const [result] = (await getJson("automl/predict", { form: formData({ ...request, rows: JSON.stringify([row]) }) })).predictions;
      answer.textContent = result.confidence === undefined ? `${r.target}: ${Number(result.prediction).toPrecision(4)}` : `${r.target}: ${result.prediction} (${percent(result.confidence)} sure)`;
    });
  } }, h("div", { class: "fields" }, inputs.map(({ field, control }) => h("label", { class: "field" }, h("span", {}, field.name), control))), h("div", { class: "row" }, ask, save), status.node, answer);
  const better = r.metric === "balanced_accuracy";
  const important = r.importance.filter(([, value]) => value > 0).slice(0, 8);
  target.append(
    h("h2", {}, `${r.best} won`),
    ...r.warnings.map((text) => h("p", { class: "note" }, text)),
    h("div", { class: "split" },
      h("div", { class: "stack" },
        h("h3", {}, `Test on ${r.rows[1].toLocaleString("en")} unseen rows`),
        h("table", { class: "wrap" }, h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Measure"), h("th", { scope: "col" }, "This model"), h("th", { scope: "col" }, "Simple guess"))),
          h("tbody", {}, Object.entries(r.test).map(([name, value]) => h("tr", {}, h("th", { scope: "row" }, MEASURES[name]), h("td", {}, show(name, value)), h("td", {}, show(name, r.baseline[name])))))),
        h("p", { class: "soft small" }, better ? "The simple guess always answers with the most common class." : "The simple guess always answers with the average."),
        h("h3", {}, better ? "Balanced accuracy in cross-validation, higher is better" : "Error in cross-validation, lower is better"),
        bars(r.leaderboard.map((row, i) => ({ label: row.model, value: row.score, text: show(r.metric, row.score), tone: i ? "" : "top" })), { labelWidth: "10rem", max: better ? 1 : undefined })),
      h("div", { class: "stack" },
        h("h3", {}, "Columns that mattered most"),
        important.length ? bars(important.map(([name, value], i) => ({ label: name, value, text: better ? percent(value, 1) : value.toPrecision(3), tone: i ? "" : "top" })), { labelWidth: "9rem" }) : h("p", { class: "soft" }, "No column improved the predictions."),
        h("p", { class: "soft small" }, "How much worse the score gets when a column is shuffled."),
        Object.keys(r.dropped).length > 0 && h("details", {}, h("summary", {}, `${Object.keys(r.dropped).length} columns were not used`), h("ul", { class: "plain" }, Object.entries(r.dropped).map(([name, reason]) => h("li", {}, h("b", {}, name), h("span", { class: "soft" }, reason))))),
        r.confusion.length > 0 && r.classes.length <= 10 && h("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": "Confusion matrix" }, h("table", { class: "matrix" },
          h("thead", {}, h("tr", {}, h("th", {}, "Truth \\ predicted"), r.classes.map((name) => h("th", { scope: "col" }, name)))),
          h("tbody", {}, r.confusion.map((row, i) => h("tr", {}, h("th", { scope: "row" }, r.classes[i]), row.map((count, j) => h("td", { class: i === j ? "hit" : "" }, String(count)))))))))),
    h("h2", {}, "Try your own values"), form);
  target.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}
