"""Caption-only QA revision with verified contradiction penalties."""
from __future__ import annotations

from collections import Counter
import re

from . import qa_reward as base

_ROW_GROUP = re.compile(
    r"\b(?:rows?|lines?)\s+of\s+(?=(?:new\s+)?"
    r"(?:buildings?|houses?|villas?|bungalows?|roads?|streets?|highways?|crossroads?)\b)"
)
_CONTEXT_MODIFIER = re.compile(
    r"\b(?P<context>with|along|alongside|beside|near|around|between|behind|"
    r"in front of|next to|adjacent to)\s+"
    r"(?P<determiners>(?:(?:a|an|the|some|many|several)\s+)?)"
    r"newly\s+(?:built|constructed)\s+"
    r"(?=(?:buildings?|houses?|villas?|bungalows?|roads?|streets?|highways?|crossroads?)\b)"
)
_STATE_ENTITY = re.compile(
    r"\b(?:buildings?|houses?|villas?|bungalows?|roads?|streets?|highways?|crossroads?|"
    r"parking lots?|residential areas?|trees?|plants?|vegetation|forests?|woods?|"
    r"bareland|farmland)\b"
)


def _canonical_clause(clause):
    clause = _ROW_GROUP.sub("", clause)
    clause = re.sub(r"\berected\b", "constructed", clause)
    return _CONTEXT_MODIFIER.sub(
        lambda match: match["context"] + " " + match["determiners"] + "new ",
        clause,
    )


def extract_caption(caption):
    """Retain original evidence while normalizing known equivalent phrases."""
    if not isinstance(caption, str) or not caption.strip():
        return base.extract_caption(caption)
    original = base._normalize(caption)
    if original in base.NC_TEMPLATES or "?" in original:
        return base.extract_caption(caption)
    clauses = base._clauses(original)
    evidence = {_canonical_clause(clause): clause for clause in clauses}
    extraction = base.extract_caption(" ; ".join(evidence))
    for event in extraction["events"]:
        event["evidence"] = evidence.get(event["evidence"], event["evidence"])
    extraction["state_evidence"] = [
        evidence.get(text, text) for text in extraction["state_evidence"]
    ]
    for unresolved in extraction["unresolved"]:
        unresolved["text"] = evidence.get(unresolved["text"], unresolved["text"])

    # State recognition also covers explicit changes outside the detail grammar.
    additional = []
    for canonical, original_clause in evidence.items():
        if base._UNCERTAIN.search(canonical) or re.search(r"<[^>]*>|[?]", canonical):
            continue
        verbs = list(base._legacy.VERB.finditer(canonical))
        if len(verbs) != 1:
            continue
        verb = verbs[0]
        subject = base._subject_core(canonical[:verb.start()])
        if _STATE_ENTITY.search(subject):
            additional.append(original_clause)
    if additional and extraction["state"] != "unchanged":
        extraction["state"] = "changed"
        extraction["state_evidence"] = sorted(set(extraction["state_evidence"] + additional))
    return extraction


def score_caption(caption, bank, contradiction_penalty=.5):
    """Score coverage and separately penalize explicitly verified contradictions."""
    extraction = extract_caption(caption)
    counts = Counter(correct=0, wrong=0, missing=0, abstained=0)
    questions = []
    for question in bank:
        selector = {key: question[key] for key in
                    ("id", "type", "subject", "selector_action") if key in question}
        extracted = base.answer_question(extraction, selector)
        expected = question["answer"]
        negatives = set(question.get("verified_negative_answers", ()))
        if question["type"] == "state" and expected in {"changed", "unchanged"}:
            negatives.add("unchanged" if expected == "changed" else "changed")
        contradicted = sorted(negatives.intersection(extracted["answers"]))
        if contradicted:
            outcome = "contradicted"
        elif expected in extracted["answers"]:
            outcome = "correct"
        elif extracted["answers"]:
            outcome = "wrong"
        else:
            outcome = extracted["status"]
        counts[outcome] += 1
        questions.append({
            "id": question["id"], "type": question["type"],
            **extracted, "expected": expected, "outcome": outcome,
            "verified_contradicted_answers": contradicted,
        })
    numerator = counts["correct"] - contradiction_penalty * counts["contradicted"]
    reward = numerator / len(bank) if bank else 0.
    return reward, {
        "reward": reward, "question_count": len(bank), "outcomes": dict(counts),
        "questions": questions, "extraction": extraction,
    }


class QAReward(base.QAReward):
    """Reuse the frozen bank construction and the existing online adapter API."""

    def score(self, train_index, caption):
        index = int(train_index)
        reward, details = score_caption(caption, self.banks.get(index, ()))
        details["train_index"] = index
        details["bank_index_present"] = index in self.banks
        return reward, details
