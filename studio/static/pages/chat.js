import { busy, call, filePicker, formData, getJson, h, intro, percent, statusLine } from "../lib.js";

const QUESTIONS = ["What is overfitting?", "How does attention work?", "মেশিন লার্নিং কী?"];

export function render(main) {
  let session = null;
  const status = statusLine();
  const log = h("div", { class: "log", role: "log", "aria-label": "Conversation" });
  const documents = h("ul", { class: "plain" });
  const input = h("input", { type: "text", maxlength: "2000", required: true, "aria-label": "Your question", placeholder: "Ask a question", autocomplete: "off" });
  const send = h("button", {}, "Send");

  const start = async () => (session ??= (await getJson("chat/sessions", { method: "POST" })).session);
  /** Run a request in the current conversation, starting a new one when the old one has expired. */
  const inSession = async (path, options) => {
    try { return await getJson(path, { ...options, headers: { "X-Session": await start() } }); }
    catch (error) {
      if (error.status !== 404) throw error;
      session = null; listDocuments([]);
      return getJson(path, { ...options, headers: { "X-Session": await start() } });
    }
  };
  const say = (who, ...content) => {
    const node = h("div", { class: who }, content);
    log.append(node); log.scrollTop = log.scrollHeight;
  };
  const listDocuments = (names) => documents.replaceChildren(...(names.length
    ? names.map((name) => h("li", {}, h("span", {}, name), h("button", { class: "quiet", "aria-label": `Remove ${name}`, onclick: async () => {
      try { listDocuments((await inSession(`chat/documents/${encodeURIComponent(name)}`, { method: "DELETE" })).documents); } catch (error) { status.fail(error); }
    } }, "Remove")))
    : [h("li", { class: "soft" }, "None yet. Answers come from the built-in notes about AI.")]));
  const ask = (question) => busy(send, status, "Looking for an answer.", async () => {
    say("you", question);
    const reply = await inSession("chat/messages", { json: { message: question } });
    say("bot", reply.text, reply.sources.length > 0 && h("details", {},
      h("summary", {}, `Source: ${[reply.sources[0].source, reply.sources[0].heading].filter(Boolean).join(", ")}`),
      reply.sources.map((s) => h("blockquote", {}, h("b", {}, [s.source, s.heading].filter(Boolean).join(", ")), h("p", {}, s.text), h("p", { class: "soft small" }, `Covers ${percent(s.score)} of the question`)))));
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
      h("aside", { class: "stack" }, h("h2", {}, "Your documents"), documents,
        filePicker("Add a document", ".pdf,.txt,.md", (file) => busy(send, status, `Reading ${file.name}.`, async () => {
          const body = await inSession("chat/documents", { form: formData({ file }) });
          listDocuments(body.documents); say("bot", `I have read ${body.name}. Ask me about it.`);
        })),
        h("h3", {}, "Questions to try"), h("div", { class: "row" }, QUESTIONS.map((q) => h("button", { class: "quiet", onclick: () => { if (!send.disabled) ask(q); } }, q))))));
  listDocuments([]);
  say("bot", "Hello! What would you like to know?");
  return () => { if (session) call("chat/sessions", { method: "DELETE", headers: { "X-Session": session } }).catch(() => {}); };
}
