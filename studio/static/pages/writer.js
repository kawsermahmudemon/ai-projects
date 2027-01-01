import { bars, call, getJson, h, intro, percent, slider, statusLine } from "../lib.js";

const visible = (text) => text.replaceAll("\n", "\u21b5").replaceAll(" ", "\u2423") || "(part of a letter)";

export function render(main) {
  let request = null;
  const status = statusLine();
  const prompt = h("textarea", { rows: "3", maxlength: "2000" });
  prompt.value = "ROMEO:";
  const temperature = slider("Temperature", { min: 0, max: 1.5, step: 0.1, value: 0.8, format: (v) => v.toFixed(1) });
  const nucleus = slider("Consider the likeliest", { min: 0.1, max: 1, step: 0.05, value: 0.95, format: (v) => percent(v) });
  const length = slider("Length", { min: 20, max: 300, step: 10, value: 150, format: (v) => `${v} tokens` });
  const script = h("div", { class: "script", "aria-label": "Generated text" });
  const detail = h("div", { class: "tight" }, h("p", { class: "soft" }, "Select any word in the text to see what else the model considered."));
  const facts = h("p", { class: "soft small" });

  // Real buttons cannot contain a line break, so tokens are spans. One Tab stop, then arrow keys.
  const inspect = (button, token) => {
    script.querySelector("[aria-pressed=true]")?.setAttribute("aria-pressed", "false");
    script.querySelector("[tabindex='0']")?.setAttribute("tabindex", "-1");
    button.setAttribute("aria-pressed", "true"); button.setAttribute("tabindex", "0");
    detail.replaceChildren(h("h3", {}, `The model picked "${visible(token.text)}", which it gave ${percent(token.p, 1)}`),
      bars(token.top.map(([text, p]) => ({ label: visible(text), value: p, text: percent(p, 1), tone: text === token.text ? "top" : "" })), { max: 1, labelWidth: "7rem" }));
  };
  const write = h("button", { onclick: async () => {
    if (request) { request.abort(); return; }
    request = new AbortController();
    write.textContent = "Stop"; status.say("Writing.");
    script.replaceChildren(h("span", { class: "given" }, prompt.value));
    try {
      const response = await call("llm/generate", { json: { prompt: prompt.value, temperature: temperature.value, top_p: nucleus.value, max_new_tokens: length.value }, signal: request.signal });
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      for (let buffer = ""; ;) {
        const { done, value } = await reader.read();
        if (done) break;
        const lines = (buffer + value).split("\n");
        buffer = lines.pop();
        for (const line of lines) {
          const token = JSON.parse(line);
          // Yellow marks doubt: the less likely the choice, the stronger the colour.
          const button = h("span", { role: "button", tabindex: script.children.length > 1 ? "-1" : "0", "aria-pressed": "false", vars: { "--doubt": `${Math.round((1 - token.p) ** 2 * 60)}%` } }, token.text);
          button.addEventListener("click", () => inspect(button, token));
          button.addEventListener("keydown", (event) => {
            const next = { ArrowRight: button.nextElementSibling, ArrowLeft: button.previousElementSibling }[event.key];
            if (next?.getAttribute("role") === "button") { event.preventDefault(); next.focus(); next.click(); }
            if (event.key === "Enter" || event.key === " ") { event.preventDefault(); inspect(button, token); }
          });
          script.append(button);
        }
      }
      status.say("Finished.");
    } catch (error) { if (error.name === "AbortError") status.say("Stopped."); else status.fail(error); }
    finally { request = null; write.textContent = "Write"; }
  } }, "Write");

  main.append(
    intro("Writer", "This model learned English from the plays of Shakespeare and nothing else. It gets the style right, not the sense."),
    h("div", { class: "split" },
      h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "Opening words"), prompt), temperature.node, nucleus.node, length.node,
        h("div", { class: "row" }, write), status.node, facts),
      h("div", { class: "stack" }, script, h("p", { class: "soft small" }, "Stronger yellow means the model was less sure of that word."), detail)));
  getJson("llm/metrics").then((m) => {
    facts.textContent = `${m.parameters.toLocaleString("en")} parameters. On unseen text its perplexity is ${m.test_perplexity.toFixed(0)}: at each step it is about as unsure as if it chose between ${m.test_perplexity.toFixed(0)} equally likely tokens out of ${m.config.vocab_size}.`;
  }).catch(() => {});
  return () => request?.abort();
}
