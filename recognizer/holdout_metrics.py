"""Score the frozen helmet-number holdout using the original spatial criterion."""

from collections import Counter


def contains_center(region, box):
    left, top, right, bottom = region
    x1, y1, x2, y2 = box
    return left <= (x1 + x2) / 2 <= right and top <= (y1 + y2) / 2 <= bottom


def proposal_matches(box, truth):
    left, top, right, bottom = box
    x1, y1, x2, y2 = truth
    intersection = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    smaller_area = min((right - left) * (bottom - top), (x2 - x1) * (y2 - y1))
    return intersection >= 0.5 * smaller_area and (
        contains_center(box, truth) or contains_center(truth, box)
    )


def evaluate(run, reference, geometry):
    frames = run["frames"]
    labels = reference["frames"]
    if run["dataset_id"] != reference["dataset_id"] or set(frames) != set(labels) or set(frames) != set(geometry):
        raise ValueError("Run, reference and geometry must cover the same dataset and frames")
    other_carriers = {
        (item["frame_id"], item["number"]): item["carrier"]
        for item in reference["verified_other_carriers"]
    }
    counts = Counter({
        "readable_helmet_frames": 0,
        "control_frames": 0,
        "accepted_readings": 0,
        "frames_with_exact_helmet_read": 0,
        "missed_helmet_frames": 0,
        "missed_without_matching_proposal": 0,
        "missed_after_localization": 0,
        "extra_photo_number_pairs": 0,
        "wrong_photo_number_pairs": 0,
        "wrong_pairs_on_control_frames": 0,
        "verified_nonhelmet_pairs": 0,
    })
    details = {}
    for frame_id, frame in frames.items():
        label = labels[frame_id]
        plates = geometry[frame_id]["plates"]
        readings = frame["readings"]
        if (label["status"], len(label["boxes"])) not in (("empty", 0), ("reviewed", 1)):
            raise ValueError(f"Unexpected reference status or box count on {frame_id}")
        counts["accepted_readings"] += len(readings)
        truth = label["boxes"][0] if label["boxes"] else None
        values = sorted({reading["number"] for reading in readings})
        localized = {
            index for index, plate in enumerate(plates)
            if truth and proposal_matches(plate["box"], truth["box"])
        }
        correct = bool(truth and any(
            reading["number"] == truth["number"]
            and reading["proposal_index"] in localized
            and contains_center(truth["box"], reading["box"])
            for reading in readings
        ))
        missed = None
        if truth:
            counts["readable_helmet_frames"] += 1
            if correct:
                counts["frames_with_exact_helmet_read"] += 1
            else:
                missed = "after_localization" if localized else "without_matching_proposal"
                counts["missed_helmet_frames"] += 1
                counts[f"missed_{missed}"] += 1
        else:
            counts["control_frames"] += 1

        extras = []
        for number in values:
            if truth and number == truth["number"]:
                continue
            counts["extra_photo_number_pairs"] += 1
            carrier = other_carriers.get((frame_id, number))
            if carrier:
                counts["verified_nonhelmet_pairs"] += 1
            else:
                counts["wrong_photo_number_pairs"] += 1
                if not truth:
                    counts["wrong_pairs_on_control_frames"] += 1
            extras.append({"number": number, "verified_other_carrier": carrier})
        details[frame_id] = {
            "filename": frame["filename"],
            "reference_number": truth["number"] if truth else None,
            "predicted_numbers": values,
            "exact_helmet_read": correct,
            "miss": missed,
            "extra_numbers": extras,
        }
    return {
        "schema_version": 1,
        "run_id": run["run_id"],
        "dataset_id": run["dataset_id"],
        "summary": {"frames": len(frames), **counts},
        "frames": details,
    }
