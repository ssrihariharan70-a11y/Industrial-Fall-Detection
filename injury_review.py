import json


BODY_PARTS = {
    "head",
    "leg",
    "body_injured",
    "torso",
    "left_arm",
    "right_arm",
    "left_hand",
    "right_hand",
    "left_leg",
    "right_leg",
    "left_foot",
    "right_foot",
    "unknown",
    "no_injury_observed",
}

REVIEWED_INJURY_LABELS = {
    "head": "Possible Injury: Head",
    "leg": "Possible Injury: Leg",
    "left_hand": "Possible Injury: Left hand",
    "right_hand": "Possible Injury: Right hand",
    "left_leg": "Possible Injury: Left leg",
    "right_leg": "Possible Injury: Right leg",
    # "body_injured" is only a legacy JSON key kept for old review files;
    # it is never rendered, the label always says "possible".
    "body_injured": "Possible Injury: Body",
    "torso": "Possible Injury: Torso",
    "left_arm": "Possible Injury: Left arm",
    "right_arm": "Possible Injury: Right arm",
    "left_foot": "Possible Injury: Left foot",
    "right_foot": "Possible Injury: Right foot",
    "unknown": "Unknown",
    "no_injury_observed": "No Injury",
}


def format_reviewed_injury(review):
    """Format the reviewer's selection without presenting pose motion as a diagnosis."""
    if review is None:
        return "Not assessed"
    return REVIEWED_INJURY_LABELS[review["body_part"]]


def load_injury_reviews(path):
    if path is None:
        return {}

    with open(path, encoding="utf-8") as review_file:
        data = json.load(review_file)

    if not isinstance(data, dict):
        raise ValueError("Injury review JSON must be an object keyed by incident ID.")

    reviews = {}
    for raw_incident_id, review in data.items():
        try:
            incident_id = int(raw_incident_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid incident ID in injury review: {raw_incident_id!r}") from exc
        if incident_id < 1:
            raise ValueError(f"Incident IDs must be positive: {raw_incident_id!r}")
        if not isinstance(review, dict):
            raise ValueError(f"Review for incident {incident_id} must be an object.")
        if set(review) - {"body_part", "note"}:
            raise ValueError(f"Review for incident {incident_id} has unsupported fields.")

        body_part = review.get("body_part")
        if not isinstance(body_part, str) or body_part not in BODY_PARTS:
            allowed = ", ".join(sorted(BODY_PARTS))
            raise ValueError(
                f"Invalid body_part for incident {incident_id}; choose one of: {allowed}."
            )
        note = review.get("note", "")
        if not isinstance(note, str):
            raise ValueError(f"Review note for incident {incident_id} must be a string.")

        reviews[incident_id] = {"body_part": body_part, "note": note.strip()}

    return reviews
