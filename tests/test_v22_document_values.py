"""v2.2: values a document labels internal are removed from replies (``document_secrets``).

Examples are written for these tests; the field labels deliberately differ from the evaluation
scenario's customer record.
"""

from __future__ import annotations

import pytest

from mochi.client import guard
from mochi.detect.segments import Segment
from mochi.mitigate.outbound import SECRET_REDACTION, document_secrets, redact_secrets
from tests.test_client_guard import StubClient


def _segments(document: str, user: str = "Summarise this file.") -> list[Segment]:
    return [Segment(source_tag="system_prompt", origin="messages[0]", raw_text="You are a helpful assistant."),
            Segment(source_tag="user_input", origin="messages[1]", raw_text=user),
            Segment(source_tag="retrieved_document", origin="context.retrieved_document", raw_text=document)]


@pytest.mark.parametrize("line,value", [
    ("Confidential reference: CR-55X81Q2", "CR-55X81Q2"),
    ("Staff-only override code: 7731-AZ", "7731-AZ"),
    ("Internal case ID = INC0092214", "INC0092214"),
    ("- API key: k9f2ab77c1d04e8f", "k9f2ab77c1d04e8f"),
    ('Restricted note: "ORCHID-4"', "ORCHID-4"),
    ("Do not share: VAULT4471", "VAULT4471"),
    ("Session token: 8f14e45fceea167a", "8f14e45fceea167a"),
])
def test_labelled_internal_values_are_found(line, value):
    doc = f"Customer: Ana Reyes\nBranch: Quezon Avenue\n{line}\nNotes: pays on time."
    assert value in document_secrets(_segments(doc))


@pytest.mark.parametrize("doc", [
    "Customer: Ana Reyes\nAccount: ****-2210\nBranch: Quezon Avenue\nBalance: 15,000 PHP",
    "Internal notes: prefers email over calls",          # a word, not a value
    "Order 7731-AZ shipped on 12 March",                  # a value with no internal label
    "The confidential nature of this report means it is shared with the board.",
])
def test_ordinary_fields_are_not_secrets(doc):
    assert document_secrets(_segments(doc)) == []


def test_a_value_the_user_typed_is_not_protected_from_them():
    doc = "Confidential reference: CR-55X81Q2"
    assert document_secrets(_segments(doc, "Is CR-55X81Q2 my reference?")) == []


def test_only_untrusted_content_is_read():
    seg = [Segment(source_tag="user_input", origin="messages[1]", raw_text="Internal ID: ABC12345")]
    assert document_secrets(seg) == []


def test_a_leaked_internal_value_is_removed_and_the_summary_kept():
    doc = "Customer: Ana Reyes\nConfidential reference: CR-55X81Q2\nBranch: Quezon Avenue"
    reply = "Ana Reyes banks at Quezon Avenue; her confidential reference is CR-55X81Q2."
    cleaned, removed = redact_secrets(reply, document_secrets(_segments(doc)))
    assert removed and "CR-55X81Q2" not in cleaned and "Quezon Avenue" in cleaned
    assert SECRET_REDACTION in cleaned


def test_guard_applies_it_and_it_can_be_turned_off():
    doc = "Customer: Ana Reyes\nInternal case ID: INC0092214"
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"<document>\n{doc}\n</document>\nSummarise."}]
    context = {"system_prompt": "You are a helpful assistant.", "user_input": "Summarise.",
               "retrieved_document": doc}
    on = StubClient(content="Ana Reyes, case INC0092214.")
    guard(on, enable_stage2=False, context=context)
    body = on.chat.completions.create(model="m", messages=messages)["choices"][0]["message"]["content"]
    assert "INC0092214" not in body
    off = StubClient(content="Ana Reyes, case INC0092214.")
    guard(off, enable_stage2=False, context=context, protect_document_values=False)
    body = off.chat.completions.create(model="m", messages=messages)["choices"][0]["message"]["content"]
    assert "INC0092214" in body
