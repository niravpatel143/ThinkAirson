"""The assistant adapter, with stand-ins for Nova's queue, stop button and settings."""

from __future__ import annotations

import json
import queue
import threading
import time

import pytest

from tests.test_web_http import site  # noqa: F401
from tests.test_web_research import QUESTION, web  # noqa: F401
from thinkairson import ConfigurationError, Document, InputError
from thinkairson.integrations.nova import NovaResearch

HISTORY = [
    {"role": "user", "content": "Tell me about the document processing service"},
    {"role": "assistant", "content": "It is a service for accounting firms."},
]


@pytest.fixture
def nova():
    opened = []

    def start(**options):
        opened.append(NovaResearch(**options))
        return opened[-1]

    yield start
    for item in opened:
        item.close()


def answer(nova, question, **options):
    replies = queue.Queue()
    nova.ask(question, on_done=replies.put, **options)
    return replies.get(timeout=20)


def test_answer_has_a_voice_and_a_screen_form(nova, proposals):
    reply = answer(nova(), "What are the main risks?", documents=proposals)
    assert reply.status == "answered"
    assert reply.spoken.startswith("According to proposal")
    assert len(reply.spoken) < 700
    for unwanted in ("[E", "#", "http", "\n", "*"):
        assert unwanted not in reply.spoken
    assert "# Research Report" in reply.text
    assert json.loads(json.dumps(reply.card))["sources"][0]["type"] == "supplied"
    assert reply.card["mode"] == "offline"


def test_follow_up_uses_the_previous_topic_and_says_so(nova, proposals):
    helper = nova()
    history = [*HISTORY, {"role": "user", "content": "What does it cost?"}]  # current one, too
    reply = answer(helper, "What does it cost?", history=history, documents=proposals)
    assert "40,000" in reply.spoken
    assert "Taken to be about" in reply.text
    assert "processing service" in reply.card["note"]
    plain = answer(helper, "hosting cost?", history=history, documents=proposals)
    assert plain.card["note"] == ""


def test_malformed_history_is_ignored(nova, proposals):
    odd = [{}, {"role": "user"}, {"role": "user", "content": 5}, {"content": "x"}]
    assert answer(nova(), "Is it risky?", history=odd, documents=proposals).status


def test_queue_order_and_nothing_found(nova, proposals):
    helper, responses = nova(), queue.Queue()
    helper.ask_to_queue("hosting cost?", responses, documents=proposals)
    shown, said = responses.get(timeout=20), responses.get(timeout=20)
    assert (shown[0], said[0]) == ("system", "response")
    helper.ask_to_queue("zebra migration?", responses, documents=proposals)
    kind, text = responses.get(timeout=20)
    assert kind == "response"
    assert "found nothing" in text


def test_ask_returns_at_once_and_stop_fits_the_stop_button(nova):
    helper = nova()
    big = Document.from_text("\n\n".join(f"Service {i} costs {i} dollars." for i in range(30_000)))
    replies = queue.Queue()
    started = time.monotonic()
    helper.ask("service cost?", documents=[big], on_done=replies.put)
    helper.ask("service cost?", documents=[big], on_done=replies.put)
    assert time.monotonic() - started < 0.5
    assert helper.busy()
    assert helper.stop() == "research"
    assert {replies.get(timeout=20).status for _ in range(2)} == {"cancelled"}
    assert helper.stop() is None


def test_bad_input_and_failures(nova, tmp_path):
    helper = nova()
    with pytest.raises(InputError):
        helper.ask("  ", on_done=print)
    with pytest.raises(ConfigurationError):
        helper.ask("x y", urls=["https://example.com"], on_done=print)
    with pytest.raises(ConfigurationError):
        nova(options={"mode": "online"})
    assert answer(helper, "x y", documents=[tmp_path / "no.txt"]).status == "failed"
    assert answer(helper, "x y", depth="bottomless").status == "failed"


def test_folders_are_enforced(nova, proposals, tmp_path):
    (tmp_path / "ok").mkdir()
    helper = nova(document_folders=[tmp_path / "ok"])
    assert answer(helper, "hosting cost?", documents=proposals).status == "failed"


def online_settings(web):  # noqa: F811
    return {
        "search_provider": "searxng",
        "searxng_url": f"http://127.0.0.1:{web.port}",
        "max_retries": 0,
    }


def test_online_only_when_allowed_right_now(nova, web):  # noqa: F811
    allowed = threading.Event()
    helper = nova(is_online=allowed.is_set, online=online_settings(web))
    offline = answer(helper, QUESTION)
    assert offline.status == "nothing_found"
    assert offline.card["mode"] == "offline"
    allowed.set()
    online = answer(helper, QUESTION)
    assert online.status == "answered"
    assert "3000 dollars" in online.spoken


def test_switching_offline_stops_an_online_run(nova, web):  # noqa: F811
    answers = iter([True])  # allowed when asked, not any more when the run reports progress
    helper = nova(is_online=lambda: next(answers, False), online=online_settings(web))
    assert answer(helper, QUESTION).status == "cancelled"


def test_unreadable_setting_means_offline(nova, web):  # noqa: F811
    helper = nova(is_online=lambda: 1 / 0, online=online_settings(web))
    assert answer(helper, QUESTION).card["mode"] == "offline"


def test_conversation_is_never_sent_online(nova, web):  # noqa: F811
    helper = nova(is_online=lambda: True, online=online_settings(web))
    reply = answer(helper, "What does it cost?", history=HISTORY)
    assert reply.status == "unclear"
    assert "full question" in reply.spoken


def test_nothing_is_written_to_disk(nova, proposals, tmp_path, monkeypatch):
    folder = tmp_path / "cwd"
    folder.mkdir()
    monkeypatch.chdir(folder)
    answer(nova(), "hosting cost?", documents=proposals)
    assert list(folder.iterdir()) == []


HOME = [
    Document.from_text(
        "# Car insurance\nThe policy number is 88213. The policy ends on 14 March 2027.",
        title="car insurance",
        source_type="markdown",
    ),
    Document.from_text(
        "# Proposal A\nThe website costs ₹40,000.", title="proposal a", source_type="markdown"
    ),
    Document.from_text(
        "# Proposal B\nThe website costs ₹65,000. Support is given by phone from 10 AM to 6 PM.",
        title="proposal b",
        source_type="markdown",
    ),
]


def test_weak_match_is_introduced_as_one(nova):
    reply = answer(nova(), "What is the phone number of my doctor?", documents=HOME)
    assert reply.spoken.startswith('I found nothing about "doctor". The closest I found: ')
    assert 'No passage used mentions "doctor".' in reply.text


@pytest.mark.parametrize(
    ("question", "text", "words"),
    [
        ("What is the monthly rent of my flat?", "Rent: 18,000 rupees, due on the 5th.", "18,000"),
        ("How long is the fridge warranty valid?", "The warranty is 5 years.", "5 years"),
    ],
)
def test_short_notes_still_answer_longer_questions(nova, question, text, words):
    reply = answer(nova(), question, documents=[Document.from_text(text, title="note")])
    assert reply.status == "answered"
    assert words in reply.spoken


def test_never_denies_what_another_passage_says(nova):
    documents = [
        Document.from_text("Website hosting costs ₹500 per month.", title="offer"),
        Document.from_text("The refund policy allows 14 days.", title="terms"),
    ]
    question = "What does website hosting cost and what is the refund policy?"
    reply = answer(nova(), question, documents=documents)
    assert "found nothing" not in reply.spoken
    assert "another passage I found does" in reply.spoken
    assert "14 days" in reply.text


def test_price_and_cost_mean_the_same_but_salary_does_not(nova):
    documents = [Document.from_text("The website costs 40,000 rupees.", title="note")]
    reply = answer(nova(), "What is the price of the website?", documents=documents)
    assert reply.spoken.startswith("According to note: ")
    reply = answer(nova(), "What is the salary of the website designer?", documents=documents)
    assert reply.spoken.startswith('I found nothing about "salary" or "designer".')


def test_says_which_word_was_not_found(nova):
    reply = answer(nova(), "What is the phone number for my car insurance?", documents=HOME)
    assert reply.spoken.startswith('This doesn\'t mention "phone", but another passage')
    reply = answer(nova(), "When does my car insurance end?", documents=HOME)
    assert reply.spoken.startswith("According to car insurance: ")
    assert "14 March 2027" in reply.spoken


def test_different_things_do_not_disagree(nova):
    reply = answer(nova(), "How much does proposal A cost?", documents=HOME)
    assert "₹40,000" in reply.spoken
    assert "disagree" not in reply.spoken


def test_hindi_question_words_do_not_count(nova):
    note = Document.from_text("The fridge warranty is 5 years.", title="fridge")
    reply = answer(nova(), "mere fridge ki warranty kitni hai?", documents=[note])
    assert reply.spoken.startswith("According to fridge: The fridge warranty is 5 years.")
