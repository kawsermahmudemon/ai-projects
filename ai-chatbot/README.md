# Chat

A chatbot that answers from documents and always shows the passage behind the answer. It understands questions in English
and Bangla, and when nothing fits it says so instead of inventing something.

## Use it

```bash
python -m chatbot
python -m chatbot --document report.pdf --document rules.md
```

Without documents it knows a set of notes about AI, in `chatbot/knowledge/`. As soon as you add documents, it answers from
those only.

## How it works

1. **Read.** PDF, text and Markdown files are cut at headings and paragraphs into passages of about 700 characters.
2. **Search.** Passages are ranked with BM25, a formula that rewards rare words. A misspelt word is matched to the closest
   known one, so "machne lerning" still works.
3. **Decide.** The score says how much of the question a passage covers. Words that appear nowhere lower it. Below a
   threshold the bot admits that it does not know.
4. **Answer.** The sentences that fit best are quoted, together with their source. "Tell me more" and "why does it matter?"
   are understood as follow-ups.

## Answers written by a language model

By default the bot quotes. It can also let a language model write the answer from the passages it found. Any server with an
OpenAI-compatible chat endpoint works, for example [Ollama](https://ollama.com) on your own computer:

```bash
ollama pull llama3.2
CHATBOT_LLM_URL=http://localhost:11434/v1 CHATBOT_LLM_MODEL=llama3.2 ai-studio
```

Set `CHATBOT_LLM_KEY` if the service needs a key. Questions and passages are then sent to that server. If it cannot be
reached, the bot goes back to quoting.

## Limits

- The search compares words, not meanings. "How do I get my money back?" does not find a passage that only says "refund".
- Scanned PDFs contain pictures instead of text and need OCR first.
- A Bangla question finds only Bangla text, and an English question only English text.
