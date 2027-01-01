import json

import httpx
import pytest
from chatbot import MAX_DOCUMENTS, ChatBot
from chatbot.documents import extract_text
from chatbot.llm import LanguageModel
from chatbot.search import Index, Passage, split_document

from shared import InputError


def make_pdf(text: str) -> bytes:
    """The smallest valid PDF with one line of text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj%s endobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % o for o in offsets)
    start = len(out)
    return (
        out
        + b"xref\n0 6\n0000000000 65535 f \n"
        + table
        + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % start
    )


@pytest.fixture
def bot() -> ChatBot:
    return ChatBot(language_model=lambda: None)


@pytest.mark.parametrize(
    ("question", "heading"),
    [
        ("What is overfitting?", "Overfitting"),
        ("whats machne lerning", "Machine learning"),
        ("explain RAG", "Retrieval-augmented generation (RAG)"),
        ("difference between precision and recall", "Accuracy, precision and recall"),
        ("মেশিন লার্নিং কী?", "মেশিন লার্নিং কী"),
        ("ডিপ লার্নিং কাকে বলে", "ডিপ লার্নিং কী"),
    ],
)
def test_finds_the_right_note(bot: ChatBot, question: str, heading: str) -> None:
    reply = bot.reply(question)
    assert reply.kind == "answer" and reply.sources[0]["heading"] == heading


@pytest.mark.parametrize("question", ["How do I bake bread?", "capital of France", "ঢাকার আবহাওয়া কেমন", "???"])
def test_admits_when_it_does_not_know(bot: ChatBot, question: str) -> None:
    reply = bot.reply(question)
    assert reply.kind == "unknown" and reply.sources == []


def test_small_talk_needs_the_whole_phrase(bot: ChatBot) -> None:
    assert bot.reply("Hello!").kind == "small_talk"
    assert bot.reply("ধন্যবাদ").kind == "small_talk"
    assert bot.reply("hello, what is overfitting").kind == "answer"


def test_follow_up_uses_the_previous_topic(bot: ChatBot) -> None:
    bot.reply("What is overfitting?")
    assert bot.reply("tell me more").sources[0]["heading"] == "Overfitting"
    assert bot.reply("why does it matter?").sources[0]["heading"] == "Overfitting"


def test_documents_replace_the_built_in_notes(bot: ChatBot) -> None:
    bot.add_document(
        "rules.md", "# Library\n\nBooks can be kept for 14 days. The fine is 5 taka per day.\n\n# Gym\n\nOpen at 6."
    )
    reply = bot.reply("How much is the fine?")
    assert "5 taka" in reply.text and reply.sources[0]["source"] == "rules.md"
    assert "14 days" in bot.reply("how long can I keep the books?").text
    assert bot.reply("What is overfitting?").kind == "unknown"
    bot.remove_document("rules.md")
    assert bot.reply("What is overfitting?").kind == "answer"


def test_number_of_documents_is_limited(bot: ChatBot) -> None:
    for i in range(MAX_DOCUMENTS):
        bot.add_document(f"{i}.txt", "some text")
    bot.add_document("0.txt", "replacing is allowed")
    with pytest.raises(InputError):
        bot.add_document("one-more.txt", "text")


def test_long_text_is_split_without_losing_words() -> None:
    text = "# Title\n\n" + " ".join(f"Sentence number {i} is here." for i in range(200)) + "\n\n" + "x" * 2000
    passages = split_document("a", text)
    assert all(len(p.text) <= 760 for p in passages)
    joined = "".join(p.text for p in passages)
    assert all(f"number {i} is" in joined for i in range(200)) and joined.count("x") == 2000
    assert {p.heading for p in passages} == {"Title"}


def test_empty_index() -> None:
    assert Index([]).search("anything") == []
    assert Index([Passage("a", "", "words here")]).search("the") == []


def test_reads_pdf_and_text() -> None:
    assert "Refunds take ten days" in extract_text("a.PDF", make_pdf("Refunds take ten days"))
    assert extract_text("a.txt", "\ufeffবাংলা".encode()) == "বাংলা"


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("a.pdf", b"%PDF-1.4 broken"),
        ("a.exe", b"MZ"),
        ("a.txt", b"\xff\xfe\x00"),
        ("a.txt", b"  "),
        ("a.pdf", make_pdf("")),
    ],
)
def test_bad_documents_are_refused(name: str, payload: bytes) -> None:
    with pytest.raises(InputError):
        extract_text(name, payload)


def test_language_model_receives_passages_and_its_answer_is_used(monkeypatch) -> None:
    seen = {}

    def post(url: str, **request) -> httpx.Response:
        seen.update(url=url, **request)
        body = {"choices": [{"message": {"content": "It memorises examples [1]."}}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    bot = ChatBot(language_model=lambda: LanguageModel("http://llm.test/v1", "m", "secret"))
    reply = bot.reply("What is overfitting?")
    assert reply.generated and reply.text == "It memorises examples [1]."
    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert "memorised" in json.dumps(seen["json"]) and seen["headers"]["Authorization"] == "Bearer secret"


@pytest.mark.parametrize("failure", [httpx.ConnectError("down"), httpx.Response(500), httpx.Response(200, json={})])
def test_falls_back_to_quoting_when_the_language_model_fails(monkeypatch, failure) -> None:
    def post(url: str, **_) -> httpx.Response:
        if isinstance(failure, Exception):
            raise failure
        failure.request = httpx.Request("POST", url)
        return failure

    monkeypatch.setattr(httpx, "post", post)
    reply = ChatBot(language_model=lambda: LanguageModel("http://llm.test", "m")).reply("What is overfitting?")
    assert reply.kind == "answer" and not reply.generated and "memorised" in reply.text


def test_no_language_model_by_default(monkeypatch) -> None:
    monkeypatch.delenv("CHATBOT_LLM_URL", raising=False)
    assert LanguageModel.from_environment() is None
