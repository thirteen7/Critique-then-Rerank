"""Caption-only event binding with confirmed, absent and unknown fact states."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import re

from . import qa_reward as legacy
from . import qa_reward_v2 as syntax

OBJECT_PATTERNS = {
    "building": r"buildings?|houses?|villas?|bungalows?|factories|factory|warehouses?",
    "road": r"roads?|streets?|highways?|crossroads?",
    "vegetation": r"vegetation|trees?|plants?|forests?|woods?|grass(?:land)?|shrub(?:s|land)?",
    "water": r"lakes?|ponds?|pools?|rivers?|water",
    "bareland": r"bareland|bare land|open space",
    "farmland": r"farmland|farm land|cropland|fields?",
    "parking": r"parking lots?|parking areas?",
}
ENTITY = re.compile(r"\b(?:" + "|".join(OBJECT_PATTERNS.values()) + r")\b")
OBJECTS = {key: re.compile(r"^(?:" + pattern + r")$") for key, pattern in OBJECT_PATTERNS.items()}
ADD = re.compile(r"^(?:" + legacy._legacy.ADD + r"|erected|planted)$")
REMOVE = re.compile(r"^(?:" + legacy._legacy.REMOVE + r"|cleared|cut down|cut|deforested)$")
VERB = re.compile(
    r"\b(?:" + legacy._legacy.ADD + "|" + legacy._legacy.REMOVE + "|"
    + legacy._legacy.MODIFY
    + r"|replaced by|replaces?|replaced|turned into|turns? into|erected|planted|cleared|cut down|deforested)\b"
)
LANDMARK = re.compile(
    r"\b(?P<relation>near|beside|around|along|alongside|next to|adjacent to|"
    r"on (?:both|either) sides? of)\s+(?:(?:a|an|the|some|many|new|old)\s+)*"
    r"(?P<object>" + "|".join(OBJECT_PATTERNS.values()) + r")\b"
)


def object_name(text):
    return next((key for key, pattern in OBJECTS.items() if pattern.fullmatch(text)), None)


def split_clauses(text):
    result = []
    for clause in re.split(r"[.;]|\b(?:while|but)\b", text):
        verbs = list(VERB.finditer(clause))
        boundaries = []
        for first, second in zip(verbs, verbs[1:]):
            gap = clause[first.end():second.start()]
            for join in reversed(list(re.finditer(r"\band\b|,", gap))):
                if ENTITY.search(gap[join.end():]):
                    boundaries.append(first.end() + join.start())
                    break
        start = 0
        for end in boundaries:
            result.append(clause[start:end].strip(" ,"))
            separator = re.match(r"(?:and\b|,)\s*", clause[end:])
            start = end + len(separator.group())
        result.append(clause[start:].strip(" ,"))
    return [re.sub(r"^and\s+", "", value) for value in result if value]


def subject_objects(prefix):
    core = legacy._subject_core(prefix)
    # "a road with houses built along it" binds the reduced predicate to houses.
    contexts = list(re.finditer(r"\bwith\b", prefix))
    if contexts:
        tail = prefix[contexts[-1].end():]
        if ENTITY.search(tail) and not re.search(r"\b(?:is|are|was|were|has|have|been|being)\b", tail):
            core = legacy._subject_core(tail)
    mentions = list(ENTITY.finditer(core))
    for left, right in zip(mentions, mentions[1:]):
        if object_name(left.group()) != object_name(right.group()) and not re.search(
            r"\band\b|,", core[left.end():right.start()]
        ):
            return [], core
    return sorted({object_name(match.group()) for match in mentions}), core


def event_location(prefix, suffix):
    region, status = legacy._event_location(prefix, suffix)
    landmarks = list(LANDMARK.finditer(prefix + " " + suffix))
    relation = None
    if len(landmarks) == 1:
        relation = "near:" + object_name(landmarks[0]["object"])
    return region, status, relation


def parse_clause(clause):
    # A trailing unknown token does not erase an already completed predicate.
    cleaned = re.sub(r"(?:\s+<unk>)+$", "", clause)
    if re.search(r"<[^>]*>|[?]", cleaned) or legacy._UNCERTAIN.search(cleaned):
        return [], "uncertain_or_malformed_clause"
    cleaned = syntax._canonical_clause(cleaned)
    verbs = list(VERB.finditer(cleaned))
    if len(verbs) != 1:
        return [], "unrecognized_predicate"
    verb = verbs[0]
    prefix, suffix = cleaned[:verb.start()], cleaned[verb.end():]
    subjects, _ = subject_objects(prefix)
    action = verb.group()
    transition = action in {
        "replaced by", "turned into", "turn into", "turns into", "replace", "replaces", "replaced",
    }
    if transition:
        results, _ = subject_objects(suffix)
        if not subjects or not results:
            return [], "unresolved_transition"
        passive = action == "replaced by" or "into" in action
        sides = [
            (subjects, "removed" if passive else "added"),
            (results, "added" if passive else "removed"),
        ]
    else:
        if not subjects and re.search(r"\b(?:new|newly)\s*$", prefix):
            subjects, _ = subject_objects(suffix)
            prefix = ""
        if not subjects:
            return [], "unrecognized_event_subject"
        direction = "added" if ADD.fullmatch(action) else "removed" if REMOVE.fullmatch(action) else "other"
        sides = [(subjects, direction)]
    region, status, relation = event_location(prefix, suffix)
    return [
        {
            "object": subject, "action": direction, "location": region,
            "location_status": status, "relation": relation, "evidence": clause,
        }
        for subjects, direction in sides for subject in subjects
    ], None


def extract_caption(caption):
    if not isinstance(caption, str) or not caption.strip():
        return legacy.extract_caption(caption)
    text = legacy._normalize(caption)
    if text in legacy.NC_TEMPLATES or "?" in text:
        return legacy.extract_caption(caption)
    events, unchanged, generic, unresolved = [], [], [], []
    for clause in split_clauses(text):
        if clause in legacy.NC_TEMPLATES or (
            legacy._legacy.GLOBAL_NO.search(clause) and not ENTITY.search(clause)
        ):
            unchanged.append(clause)
            continue
        if legacy._GENERIC_CHANGE.fullmatch(clause):
            generic.append(clause)
            continue
        parsed, reason = parse_clause(clause)
        events.extend(parsed)
        if reason:
            unresolved.append({"text": clause, "reason": reason})
    changed = [event["evidence"] for event in events] + generic
    if changed and unchanged:
        state, evidence = None, []
        unresolved.append({"text": text, "reason": "conflicting_change_state"})
    elif changed:
        state, evidence = "changed", sorted(set(changed))
    elif unchanged:
        state, evidence = "unchanged", unchanged
    else:
        state, evidence = None, []
    unique = {}
    for event in events:
        key = (event["object"], event["action"], event["location"], event["relation"])
        unique.setdefault(key, event)
    return {
        "state": state, "state_evidence": evidence, "events": list(unique.values()),
        "unresolved": unresolved, "empty": False,
    }


def event_key(event):
    return (
        event["object"], event["action"],
        event.get("location") or event.get("region") or None, event.get("relation") or None,
    )


def prepare_row(row):
    """Combine verified legacy positives and negatives while retaining unknowns."""
    output = {
        "train_index": int(row["train_index"]), "name": row.get("name"),
        "changeflag": int(row["changeflag"]), "events": [],
    }
    verified = set(row.get("verified_fact_ids", ()))
    for fact in row.get("facts", ()):
        if fact["id"] in verified and fact.get("object") in OBJECTS and fact.get("action"):
            output["events"].append({
                **deepcopy(fact), "location": fact.get("region"), "status": "confirmed",
                "source": fact.get("source") or "legacy_verified_fact_ids",
                "legacy_fact_id": fact["id"],
            })
    verified_negatives = set(row.get("verified_negative_event_ids", ()))
    for fact in row.get("negative_events", ()):
        if fact["id"] in verified_negatives:
            output["events"].append({
                **deepcopy(fact), "status": "absent",
                "source": fact.get("source") or "legacy_verified_negative_event_ids",
            })
    output["events"].extend(deepcopy(row.get("events", ())))
    grouped = {}
    for event in output["events"]:
        assert event["status"] in ("confirmed", "absent", "unknown")
        assert event.get("source") or event["status"] == "unknown"
        records = event.get("conflicting_records", [event])
        grouped.setdefault(event_key(event), []).extend(records)
    output["events"] = []
    for records in grouped.values():
        statuses = {record["status"] for record in records} - {"unknown"}
        if len(statuses) > 1:
            selected = {
                **records[-1], "status": "unknown",
                "conflicting_records": records,
            }
        else:
            status = next(iter(statuses), "unknown")
            selected = next(record for record in reversed(records) if record["status"] == status)
        output["events"].append(selected)
    # A verified local event implies its global existential event. Conflicting
    # global absence is therefore unresolved instead of penalizing a true claim.
    for absent in output["events"]:
        if absent["status"] != "absent":
            continue
        conflicts = [
            positive for positive in output["events"]
            if positive["status"] == "confirmed"
            and event_credit(absent, positive, require_location=True) == 1.
        ]
        if conflicts:
            absent["status"] = "unknown"
            absent["conflict_reason"] = "verified_positive_implies_event_presence"
    return output


def event_credit(target, extracted, require_location=False):
    if target["object"] != extracted["object"] or target["action"] != extracted["action"]:
        return 0.
    target_region = target.get("location") or target.get("region")
    actual_region = extracted.get("location")
    target_relation, actual_relation = target.get("relation"), extracted.get("relation")
    if target_region not in (None, "all") and actual_region not in (None, target_region):
        return 0.
    if target_relation and actual_relation not in (None, target_relation):
        return 0.
    missing_location = (
        target_region not in (None, "all") and actual_region is None
        or target_relation and actual_relation is None
    )
    if require_location and missing_location:
        return 0.
    return .75 if missing_location else 1.


def score_caption(caption, row):
    extracted = extract_caption(caption)
    expected = "changed" if row["changeflag"] else "unchanged"
    state = 0. if extracted["state"] is None else 1. if extracted["state"] == expected else -1.
    confirmed = [event for event in row["events"] if event["status"] == "confirmed"]
    located_types = {
        (event["object"], event["action"]) for event in confirmed
        if event.get("location") not in (None, "all") or event.get("relation")
    }
    positives = [
        event for event in confirmed
        if (event["object"], event["action"]) not in located_types
        or event.get("location") not in (None, "all") or event.get("relation")
    ]
    negatives = [event for event in row["events"] if event["status"] == "absent"]
    credits = [
        max((event_credit(event, claim) for claim in extracted["events"]), default=0.)
        for event in positives
    ]
    contradicted = [
        event for event in negatives if any(
            event_credit(event, claim, require_location=True) == 1. for claim in extracted["events"]
        )
    ]
    unknown_claims = [
        claim for claim in extracted["events"] if not any(
            event_credit(event, claim, require_location=True) == 1.
            for event in positives + negatives
        )
    ]
    coverage = sum(credits) / len(positives) if positives else 0.
    state_weight = .2 if positives else 1.
    penalty = float(bool(contradicted))
    reward = state_weight * state + (1 - state_weight) * coverage - penalty
    return reward, {
        "reward": reward, "state_score": state, "state_weight": state_weight,
        "event_coverage": coverage, "positive_events": len(positives),
        "positive_credits": credits, "contradicted_events": contradicted,
        "negative_penalty": penalty, "unknown_claims": unknown_claims,
        "extraction": extracted,
    }


class EventReward:
    def __init__(self, rows):
        self.rows = {}
        for row in rows:
            prepared = prepare_row(row)
            if prepared["train_index"] in self.rows:
                raise ValueError("Duplicate train index in event bank")
            self.rows[prepared["train_index"]] = prepared

    def score(self, train_index, caption):
        return score_caption(caption, self.rows[int(train_index)])


def checks():
    row = {
        "train_index": 0, "changeflag": 1, "events": [
            {"id": "build", "object": "building", "action": "added", "status": "confirmed", "source": "fixture"},
            {"id": "road", "object": "road", "action": "added", "status": "confirmed", "source": "fixture"},
            {"id": "demolish", "object": "building", "action": "removed", "status": "absent", "source": "fixture"},
        ],
    }
    reward = EventReward([row])
    tests = []

    def check(name, passed):
        tests.append({"name": name, "passed": bool(passed)})
        assert passed, name

    good = reward.score(0, "many houses are built around the lake")[0]
    bad = reward.score(0, "villas are removed and a road appear on bareland")[0]
    check("confirmed_false_event_loses_to_correct_partial", good > bad)
    check("object_alone_earns_no_event_credit", reward.score(0, "houses were removed")[1]["event_coverage"] == 0.)
    check("reduced_relative_binds_houses", extract_caption("a road with houses built along the road")["events"][0]["object"] == "building")
    check("finite_verb_preserves_main_subject", extract_caption("a road with houses was built")["events"][0]["object"] == "road")
    check("trailing_unknown_keeps_completed_event", reward.score(0, "many houses are built around the lake <UNK>")[0] == good)
    vegetation = extract_caption("trees have been removed and houses have been built")["events"]
    check("vegetation_and_building_actions_bound", {(event["object"], event["action"]) for event in vegetation} == {("vegetation", "removed"), ("building", "added")})
    transition = extract_caption("vegetation was replaced by houses")["events"]
    check("transition_direction", {(event["object"], event["action"]) for event in transition} == {("vegetation", "removed"), ("building", "added")})
    unknown = deepcopy(row)
    unknown["events"][-1]["status"] = "unknown"
    unknown_reward = EventReward([unknown])
    check("unknown_event_has_zero_penalty", unknown_reward.score(0, "houses were removed")[1]["negative_penalty"] == 0.)
    check("unknown_addition_cannot_borrow_object_credit", unknown_reward.score(0, "villas were removed and a road appeared")[0] == good)
    located = deepcopy(row)
    located["events"] = [{
        "id": "left_building", "object": "building", "action": "added",
        "location": "left", "status": "confirmed", "source": "fixture",
    }]
    located_reward = EventReward([located])
    check("wrong_event_cannot_supply_location", located_reward.score(
        0, "houses were built on the right and roads appeared on the left",
    )[1]["event_coverage"] == 0.)
    check("partial_location_gets_partial_credit", located_reward.score(0, "houses were built")[1]["event_coverage"] == .75)
    check("full_location_gets_full_credit", located_reward.score(0, "houses were built on the left")[1]["event_coverage"] == 1.)
    check("duplicate_claim_does_not_increase_score", reward.score(
        0, "houses were built and houses were built",
    )[0] == reward.score(0, "houses were built")[0])
    located["events"].append(deepcopy(row["events"][0]))
    check("atomic_and_located_fact_count_once", EventReward([located]).score(
        0, "houses were built on the left",
    )[1]["positive_events"] == 1)
    conflict = deepcopy(row)
    conflict["events"] = [
        row["events"][0], {**row["events"][0], "status": "absent"}, row["events"][0],
    ]
    check("conflict_is_order_independent", prepare_row(conflict)["events"][0]["status"] == "unknown")
    check("conflict_survives_repeated_preparation", prepare_row(
        prepare_row(conflict),
    )["events"][0]["status"] == "unknown")
    for template in legacy.NC_TEMPLATES:
        check("true_NC_" + template, score_caption(
            template, {"changeflag": 0, "events": []},
        )[0] == 1.)
        check("false_NC_" + template, reward.score(0, template)[0] < 0.)
    return tests
