"""Frozen caption-only QA extraction and fixed-denominator reward.

The extractor sees caption text and neutral event selectors. Expected answers
are used only by score_caption. The closed grammar deliberately abstains when
an event or its location cannot be bound reliably.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import re

from . import legacy_event_parse as _legacy

NC_TEMPLATES = (
    "there is no difference",
    "the two scenes seem identical",
    "the scene is the same as before",
    "no change has occurred",
    "almost nothing has changed",
)
OBJECTS = {"1": "road", "2": "building"}
ACTIONS = {"appear": "added", "disappear": "removed", "change": "other"}
STATE_QUESTION = {
    "id": "state",
    "type": "state",
    "text": "Does the caption report a structural change?",
    "choices": ["changed", "unchanged", "unmentioned"],
}
_SPATIAL = re.compile(r"\b(?:left|right|top|upper|bottom|lower|centre|center|middle)\b")
_UNCERTAIN = re.compile(
    r"\b(?:not|never|without|no|may|might|could|would|should|perhaps|maybe)\b"
    r"|\b(?:seems?|appears?)\s+to\b"
)
_EXTRA_CONTEXT = re.compile(r"\b(?:by|next to|adjacent to|close to|surrounded by)\b")
_LANDMARK = re.compile(
    r"\b(?:in|on|at|to|of|for)\s+"
    r"(?:(?:a|an|the|some|new|old|wide|small|large)\s+){0,4}"
    + _legacy.ENT.pattern
)
_RELATIVE = re.compile(
    r"\b(?:left|right|top|upper|bottom|lower|centre|center|middle)\b"
    r"(?:\s+(?:side|part|region|corner))?\s+of\s+"
    r"(?:(?:a|an|the|some|new|old|wide|small|large)\s+){0,4}"
    + _legacy.ENT.pattern
)
_GENERIC_CHANGE = re.compile(
    r"^(?:the\s+)?(?:scene|images?|area)\s+(?:has|have)\s+changed$"
    r"|^(?:some|several|many|a few)\s+(?:structural\s+)?changes?\s+"
    r"(?:have|has)\s+(?:occurred|appeared)$"
)


def _normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip(" .,!;")


def _subject_core(text):
    """Stop before contextual landmarks, preserving full-image directions."""
    cuts = [
        match.start()
        for pattern in (_legacy.CONTEXT, _EXTRA_CONTEXT, _LANDMARK)
        if (match := pattern.search(text))
    ]
    return text[:min(cuts)] if cuts else text


def _targets(text):
    core = _subject_core(text)
    mentions = list(_legacy.ENT.finditer(core))
    for first, second in zip(mentions, mentions[1:]):
        if not re.search(r"\band\b|,", core[first.end():second.start()]):
            return [], core
    objects = sorted({
        "road" if _legacy.ROAD.fullmatch(mention.group()) else "building"
        for mention in mentions
    })
    return objects, core


def _clauses(text):
    """Split separate predicates without splitting coordinated object nouns."""
    output = []
    for clause in re.split(r"[.;]|\b(?:while|but)\b", text):
        verbs = list(_legacy.VERB.finditer(clause))
        boundaries = []
        for first, second in zip(verbs, verbs[1:]):
            gap = clause[first.end():second.start()]
            joins = list(re.finditer(r"\band\b|,", gap))
            for join in reversed(joins):
                tail = gap[join.end():]
                if _legacy.ENT.search(tail):
                    boundaries.append(first.end() + join.start())
                    break
        start = 0
        for end in boundaries:
            output.append(clause[start:end].strip(" ,"))
            join = re.match(r"(?:and\b|,)\s*", clause[end:])
            start = end + len(join.group())
        output.append(clause[start:].strip(" ,"))
    return [re.sub(r"^and\s+", "", item) for item in output if item]


def _event_location(prefix, suffix):
    if _RELATIVE.search(prefix + " " + suffix):
        return None, "abstained"
    prefix, suffix = _subject_core(prefix), _subject_core(suffix)
    text = prefix + " " + suffix
    region = _legacy.location(text)
    if region != "all":
        return region, "answered"
    return None, "abstained" if _SPATIAL.search(text) else "missing"


def _parse_clause(clause):
    """Return explicit bound events, leaving unclear syntax unresolved."""
    if re.search(r"<[^>]*>|[?]", clause) or _UNCERTAIN.search(clause):
        return [], "uncertain_or_malformed_clause"
    verbs = list(_legacy.VERB.finditer(clause))
    if len(verbs) != 1:
        return [], "unrecognized_predicate"
    verb = verbs[0]
    prefix, suffix = clause[:verb.start()], clause[verb.end():]
    subjects, subject_core = _targets(prefix)
    action = verb.group()
    transition = action in {
        "replaced by", "turned into", "turn into", "turns into",
        "replace", "replaces", "replaced",
    }
    if transition:
        results, result_core = _targets(suffix)
        if not subjects or not results:
            return [], "unresolved_transition"
        passive = action == "replaced by" or "into" in action
        sides = [
            (subjects, "removed" if passive else "added"),
            (results, "added" if passive else "removed"),
        ]
        region, location_status = _event_location(prefix, suffix)
    else:
        if not subjects and re.search(r"\b(?:new|newly)\s*$", prefix):
            subjects, subject_core = _targets(suffix)
            prefix = ""
        if not subjects:
            return [], "unrecognized_event_subject"
        # Reuse the legacy action inventory only after target and scope checks.
        parsed = _legacy.parse(subject_core + " " + action)
        categories = {claim["action"] for claim in parsed["claims"]}
        if len(categories) != 1:
            return [], "unrecognized_event_action"
        sides = [(subjects, ACTIONS[categories.pop()])]
        region, location_status = _event_location(prefix, suffix)
    events = [
        {
            "object": obj,
            "action": direction,
            "location": region,
            "location_status": location_status,
            "evidence": clause,
        }
        for objects, direction in sides
        for obj in objects
    ]
    return events, None


def extract_caption(caption):
    """Extract evidence using only caption text, with no image or truth inputs."""
    if not isinstance(caption, str) or not caption.strip():
        return {
            "state": None, "state_evidence": [], "events": [],
            "unresolved": [], "empty": True,
        }
    text = _normalize(caption)
    # These five dataset templates must precede the legacy predicate parser.
    if text in NC_TEMPLATES:
        return {
            "state": "unchanged", "state_evidence": [caption.strip()],
            "events": [], "unresolved": [], "empty": False,
        }
    if "?" in text:
        return {
            "state": None, "state_evidence": [], "events": [],
            "unresolved": [{"text": text, "reason": "question_only_or_question_text"}],
            "empty": False,
        }
    events, unchanged, generic, unresolved = [], [], [], []
    for clause in _clauses(text):
        if clause in NC_TEMPLATES or (
            _legacy.GLOBAL_NO.search(clause) and not _legacy.ENT.search(clause)
        ):
            unchanged.append(clause)
            continue
        if _GENERIC_CHANGE.fullmatch(clause):
            generic.append(clause)
            continue
        found, reason = _parse_clause(clause)
        events.extend(found)
        if reason:
            unresolved.append({"text": clause, "reason": reason})
    changed = [item["evidence"] for item in events] + generic
    if changed and unchanged:
        state, evidence = None, []
        unresolved.append({"text": text, "reason": "conflicting_change_state"})
    elif changed:
        state, evidence = "changed", sorted(set(changed))
    elif unchanged:
        state, evidence = "unchanged", unchanged
    else:
        state, evidence = None, []
    return {
        "state": state, "state_evidence": evidence, "events": events,
        "unresolved": unresolved, "empty": False,
    }


def _bind_selectors(row, questions):
    facts = {fact["id"]: fact for fact in row.get("facts", [])}
    bound = deepcopy(questions)
    for question in bound:
        if question["type"] != "location":
            continue
        fact = facts.get(question.get("requires", "location"), {})
        if fact:
            question.setdefault("subject", fact.get("object"))
            question.setdefault("selector_action", fact.get("action"))
    return bound


def prepare_question_bank(row, verified_fact_ids):
    """Freeze eligible questions before scoring any candidate caption.

    State is label-derived. Detailed questions require independently verified
    fact IDs. A location selector names the object and event being asked about.
    """
    verified = set(verified_fact_ids)
    questions = [
        question for question in row.get("questions", [])
        if question["type"] == "state" or question.get("requires") in verified
    ]
    if "changeflag" in row:
        if row["changeflag"] not in (0, 1):
            raise ValueError("changeflag must be 0 or 1")
        answer = "changed" if row["changeflag"] else "unchanged"
        states = [question for question in questions if question["type"] == "state"]
        if states and any(question.get("answer") != answer for question in states):
            raise ValueError("State answer disagrees with changeflag")
        if not states:
            questions.insert(0, {
                **deepcopy(STATE_QUESTION), "answer": answer,
                "source": "LEVIR-CC changeflag",
            })
        if not row["changeflag"]:
            questions = [question for question in questions if question["type"] == "state"]
    ids = [question["id"] for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Question IDs must be unique within an image")
    return _bind_selectors(row, questions)


def answer_question(extraction, selector):
    """Return evidence-bound answer sets without consulting expected answers."""
    kind = selector["type"]
    events = extraction["events"]
    if kind == "state":
        answers = [extraction["state"]] if extraction["state"] else []
        evidence = extraction["state_evidence"]
    elif kind == "object":
        answers = sorted({event["object"] for event in events})
        evidence = [event["evidence"] for event in events]
    elif kind in {"action", "location"}:
        subject = selector.get("subject")
        events = [event for event in events if event["object"] == subject]
        if not subject:
            return {"answers": [], "evidence": [], "status": "abstained",
                    "reason": "missing_object_selector"}
        if kind == "action":
            answers = sorted({event["action"] for event in events})
        else:
            action = selector.get("selector_action")
            if not action:
                return {"answers": [], "evidence": [], "status": "abstained",
                        "reason": "missing_event_selector"}
            events = [event for event in events if event["action"] == action]
            answers = sorted({event["location"] for event in events if event["location"]})
        evidence = [event["evidence"] for event in events if
                    kind != "location" or event["location"]]
    else:
        return {"answers": [], "evidence": [], "status": "abstained",
                "reason": "unsupported_question_type"}
    if answers:
        return {"answers": answers, "evidence": sorted(set(evidence)), "status": "answered"}
    ambiguous_location = kind == "location" and any(
        event["location_status"] == "abstained" for event in events
    )
    status = "abstained" if extraction["unresolved"] or ambiguous_location else "missing"
    return {"answers": [], "evidence": [], "status": status}


def score_caption(caption, bank):
    """Return (mean correct, details), using the same bank for every candidate."""
    extraction = extract_caption(caption)
    questions, counts = [], Counter(correct=0, wrong=0, missing=0, abstained=0)
    for question in bank:
        # Neither the answer nor reference metadata reaches answer_question.
        selector = {key: question[key] for key in
                    ("id", "type", "subject", "selector_action") if key in question}
        extracted = answer_question(extraction, selector)
        expected = question["answer"]
        if expected in extracted["answers"]:
            outcome = "correct"
        elif extracted["answers"]:
            outcome = "wrong"
        else:
            outcome = extracted["status"]
        counts[outcome] += 1
        questions.append({
            "id": question["id"], "type": question["type"],
            **extracted, "expected": expected, "outcome": outcome,
        })
    reward = counts["correct"] / len(bank) if bank else 0.0
    return reward, {
        "reward": reward, "question_count": len(bank),
        "outcomes": dict(counts), "questions": questions, "extraction": extraction,
    }


class QAReward:
    """Online SCST adapter for frozen per-image rows keyed by train_index."""

    def __init__(self, bank_rows):
        self.banks = {}
        for row in bank_rows:
            index = int(row["train_index"])
            if index in self.banks:
                raise ValueError(f"Duplicate train_index {index}")
            # Pre-filtered banks may omit verification metadata. Raw B0 rows
            # should provide verified_fact_ids or call prepare_question_bank.
            if "verified_fact_ids" in row:
                verified = row["verified_fact_ids"]
            else:
                verified = {question.get("requires") for question in row.get("questions", [])}
            self.banks[index] = prepare_question_bank(row, verified)

    def score(self, train_index, caption):
        index = int(train_index)
        reward, details = score_caption(caption, self.banks.get(index, ()))
        details["train_index"] = index
        details["bank_index_present"] = index in self.banks
        return reward, details


def _checks():
    state = {**STATE_QUESTION, "answer": "unchanged"}
    row = {
        "train_index": 4, "changeflag": 1,
        "facts": [
            {"id": "event", "object": "building", "action": "added"},
            {"id": "location", "object": "building", "action": "added", "region": "left"},
        ],
        "questions": [
            {**STATE_QUESTION, "answer": "changed"},
            {"id": "object", "type": "object", "requires": "event", "answer": "building"},
            {"id": "action", "type": "action", "requires": "event",
             "subject": "building", "answer": "added"},
            {"id": "location", "type": "location", "requires": "location",
             "subject": "building", "answer": "left"},
        ],
    }
    bank = prepare_question_bank(row, {"event", "location"})
    checks = []

    def check(name, actual, expected):
        checks.append({"name": name, "passed": actual == expected,
                       "actual": actual, "expected": expected})

    def summary(caption):
        reward, details = score_caption(caption, bank)
        return {"reward": reward, **details["outcomes"]}

    for template in NC_TEMPLATES:
        check("nc_template_" + template.replace(" ", "_"),
              score_caption(template.upper() + " . ", [state])[0], 1.0)
    for name, caption in (("none", None), ("empty", ""), ("spaces", "   ")):
        check("absent_caption_" + name, score_caption(caption, bank)[0], 0.0)
    check("question_only", score_caption(STATE_QUESTION["text"], bank)[0], 0.0)
    check("complete", summary("a house was built on the left"),
          {"reward": 1.0, "correct": 4, "wrong": 0, "missing": 0, "abstained": 0})
    check("partial", summary("a house was built"),
          {"reward": .75, "correct": 3, "wrong": 0, "missing": 1, "abstained": 0})
    check("opposite_action", summary("a house was removed on the left"),
          {"reward": .5, "correct": 2, "wrong": 1, "missing": 1, "abstained": 0})
    check("opposite_location", summary("a house was built on the right"),
          {"reward": .75, "correct": 3, "wrong": 1, "missing": 0, "abstained": 0})
    check("coordinated_targets", sorted({
        event["object"] for event in extract_caption("houses and roads built")["events"]
    }), ["building", "road"])
    check("partial_multiobject_credit", score_caption("houses and roads built", bank)[0], .75)
    check("contextual_road_not_target", sorted({
        event["object"] for event in
        extract_caption("a house was built along a road")["events"]
    }), ["building"])
    check("contextual_houses_not_target", sorted({
        event["object"] for event in
        extract_caption("a road with houses was built")["events"]
    }), ["road"])
    check("landmark_direction_not_event_location",
          score_caption("a house was built near a road on the left", bank)[0], .75)
    check("relative_location_not_global_location",
          score_caption("a house was built to the left of a road", bank)[0], .75)
    check("relative_subject_location_not_global_location",
          score_caption("a house to the left of a road was built", bank)[0], .75)
    check("nearby_landmark_direction_not_event_location",
          score_caption("a house was built next to a road on the left", bank)[0], .75)
    check("full_image_location_retained",
          score_caption("a house on the left side of the image was built", bank)[0], 1.0)
    check("postpositive_event_and_location",
          score_caption("there are newly built houses on the left", bank)[0], 1.0)
    mixed = "houses were built on the left and houses were removed on the right"
    check("mixed_events", [
        [event["object"], event["action"], event["location"]]
        for event in extract_caption(mixed)["events"]
    ], [["building", "added", "left"], ["building", "removed", "right"]])
    check("mixed_events_added_location", score_caption(mixed, bank)[0], 1.0)
    removed_right = deepcopy(bank[-1])
    removed_right.update(selector_action="removed", answer="right")
    check("mixed_events_removed_location", score_caption(mixed, [removed_right])[0], 1.0)
    added_right = deepcopy(bank[-1])
    added_right["answer"] = "right"
    check("no_location_borrowed_from_other_event", score_caption(mixed, [added_right])[0], 0.0)
    check("malformed_clause", score_caption("houses <UNK> built on the left", bank)[0], 0.0)
    check("uncoordinated_targets_abstain",
          score_caption("houses roads built on the left", bank)[0], 0.0)
    check("noun_only_abstains", score_caption("new houses on the left", bank)[0], 0.0)
    check("uncertain_claim_abstains",
          score_caption("houses might be built on the left", bank)[0], 0.0)
    original_answers = score_caption("houses built on the left", bank)[1]["questions"]
    altered = deepcopy(bank)
    for question in altered:
        question["answer"] = "incorrect_control"
    altered_answers = score_caption("houses built on the left", altered)[1]["questions"]
    check("expected_answer_does_not_reach_extractor",
          [record["answers"] for record in altered_answers],
          [record["answers"] for record in original_answers])
    reordered = deepcopy(bank)
    for question in reordered:
        question["choices"] = list(reversed(question.get("choices", ["a", "b"])))
    check("option_order_invariant",
          score_caption("houses built on the left", reordered)[0], 1.0)
    check("fixed_denominator", [
        score_caption(caption, bank)[1]["question_count"]
        for caption in ("", "houses built", "houses built on the left")
    ], [4, 4, 4])
    check("extra_detail_does_not_increase_reward",
          score_caption("houses built on the left and roads removed on the right", bank)[0],
          score_caption("houses built on the left", bank)[0])
    check("unverified_facts_excluded", len(prepare_question_bank(row, set())), 1)
    adapter = QAReward([row, {"train_index": 8, "changeflag": 0}])
    check("online_adapter", adapter.score(4, "houses built on the left")[0], 1.0)
    check("state_derived_for_alltrain_row", adapter.score(8, NC_TEMPLATES[1])[0], 1.0)
    check("no_bank_index_zero_extra", adapter.score(999, "houses built on the left")[0], 0.0)
    check("no_bank_denominator_zero", adapter.score(999, "houses built")[1]["question_count"], 0)
    return checks


