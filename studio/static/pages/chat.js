import { busy, filePicker, formData, getJson, h, intro, percent, statusLine } from "../lib.js";

const QUESTIONS = ["What is overfitting?", "How does attention work?", "মেশিন লার্নিং কী?"];

export function render(main) {
  // The conversation and the documents live in this page only. Each question carries what the server needs.
  let topic = "", history = [], documents = [];
  const status = statusLine();
  const log = h("div", { class: "log", role: "log", "aria-label": "Conversation" });
  const list = h("ul", { class: "plain" });
  const input = h("input", { type: "text", maxlength: "2000", required: true, "aria-label": "Your question", placeholder: "Ask a question", autocomplete: "off" });
  const send = h("button", {}, "Send");

  const say = (who, ...content) => {
    log.append(h("div", { class: who }, content));
    log.scrollTop = log.scrollHeight;
  };
  const setDocuments = (next) => {
    documents = next; topic = "";
    list.replaceChildren(...(documents.length
      ? documents.map(({ name }) => h("li", {}, h("span", {}, name), h("button", { class: "quiet", "aria-label": `Remove ${name}`, onclick: () => setDocuments(documents.filter((d) => d.name !== name)) }, "Remove")))
      : [h("li", { class: "soft" }, "None yet. Answers come from the built-in notes about AI.")]));
  };
  const ask = (question) => busy(send, status, "Looking for an answer.", async () => {
    say("you", question);
    const reply = await getJson("chat/messages", { json: { message: question, topic, documents, history } });
    topic = reply.topic;
    history = [...history, { question, answer: reply.text.slice(0, 5000) }].slice(-3);
    say("bot", reply.text, reply.sources.length > 0 && h("details", {},
      h("summary", {}, `Source: ${[reply.sources[0].source, reply.sources[0].heading].filter(Boolean).join(", ")}`),
      reply.sources.map((s) => h("blockquote", {}, h("b", {}, [s.source, s.heading].filter(Boolean).join(", ")), h("p", {}, s.text), h("p", { class: "soft small" }, `Covers ${percent(s.score)} of the question`)))));
  });
  const add = (file) => busy(send, status, `Reading ${file.name}.`, async () => {
    if (documents.length >= 5 && !documents.some((d) => d.name === file.name)) throw new Error("You can add five documents. Remove one first.");
    const { name, text, shortened } = await getJson("chat/documents", { form: formData({ file }) });
    setDocuments([...documents.filter((d) => d.name !== name), { name, text }]);
    say("bot", shortened ? `${name} is very long, so I read only the first part. Ask me about it.` : `I have read ${name}. Ask me about it.`);
  });

  main.append(
    intro("Chat", "Ask about AI, or add a document and ask about that. Every answer quotes its source, and when nothing fits the bot says so."),
    h("div", { class: "chat" },
      h("div", {}, log,
        h("form", { class: "composer", onsubmit: (event) => {
          event.preventDefault();
          const question = input.value.trim();
          if (question && !send.disabled) { input.value = ""; ask(question); }
        } }, input, send), status.node),
      h("aside", { class: "stack" }, h("h2", {}, "Your documents"), list,
        filePicker("Add a document", ".pdf,.txt,.md", add),
        h("h3", {}, "Questions to try"), h("div", { class: "row" }, QUESTIONS.map((q) => h("button", { class: "quiet", onclick: () => { if (!send.disabled) ask(q); } }, q))))));
  setDocuments([]);
  say("bot", "Hello! What would you like to know?");
}
