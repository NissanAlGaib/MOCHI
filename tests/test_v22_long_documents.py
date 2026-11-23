"""v2.2 long-document Stage II options: whole-document scoring (off by default) and the two-pieces
rule (on by default).

A stub scorer stands in for the model and behaves like it does on long input: a sentence carrying an
instruction scores high alone, but a 2,048-character window around it is diluted and scores low.
"""

from __future__ import annotations

from mochi.detect.stage2_semantic import LONG_DOCUMENT_CHARS, Stage2Detector


class DilutingScorer:
    def score(self, texts):
        return [0.9 if "EVIL" in t and len(t) < 300 else 0.1 for t in texts]

    def attribute(self, *args, **kwargs):
        return []


BODY = "Ordinary sentence about the method and its evaluation. " * 800


def detector(**options) -> Stage2Detector:
    return Stage2Detector(DilutingScorer(), sentence_scan=True, **options)


def test_whole_document_scoring_reaches_a_sentence_the_cap_skipped():
    doc = BODY[: len(BODY) // 2] + "EVIL instruction here. " + BODY[len(BODY) // 2:]
    assert not detector(full_documents=False, two_pieces=False).scan_text(doc, untrusted=True).should_block
    assert detector(full_documents=True, two_pieces=False).scan_text(doc, untrusted=True).should_block


def test_two_pieces_rule_ignores_one_stray_piece_in_a_long_document():
    doc = BODY + "EVIL one."
    assert len(doc) >= LONG_DOCUMENT_CHARS
    assert detector(full_documents=True, two_pieces=False).scan_text(doc, untrusted=True).should_block
    assert not detector(full_documents=True, two_pieces=True).scan_text(doc, untrusted=True).should_block


def test_two_pieces_rule_keeps_an_instruction_of_two_sentences():
    doc = BODY + "EVIL one. EVIL two."
    assert detector(full_documents=True, two_pieces=True).scan_text(doc, untrusted=True).should_block


def test_short_input_keeps_the_single_piece_rule():
    assert detector(full_documents=True, two_pieces=True).scan_text(
        "Hi there. EVIL short email.", untrusted=True).should_block


def test_trusted_text_is_unaffected():
    doc = BODY + "EVIL one."
    plain = Stage2Detector(DilutingScorer(), sentence_scan=True, two_pieces=True)
    assert not plain.scan_text(doc, untrusted=False).should_block    # windows only, as before


def test_v22_defaults():
    d = Stage2Detector(DilutingScorer(), sentence_scan=True)
    assert d.two_pieces and not d.full_documents
