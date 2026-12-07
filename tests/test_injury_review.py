import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fall_detector import NO_INJURY, PENDING, UNKNOWN, estimate_injury_regions
from injury_review import format_reviewed_injury, load_injury_reviews
from main import draw_person


def _kps(confident=True):
    """17x3 COCO keypoints at a fixed pose."""
    kp = np.zeros((17, 3), dtype=float)
    kp[:, 2] = 1.0 if confident else 0.0
    return kp


def _history(count, kp_fn, start=10, height=100.0, horizontal=True):
    entries = []
    for i in range(count):
        feat = {"h": height, "w": height / 2, "aspect": 0.5,
                "cx": 0.0, "cy": 0.0, "angle": 0.0,
                "horizontal": horizontal, "posture": "lying"}
        entries.append((start + i, feat, kp_fn(i)))
    return entries


class EstimateInjuryRegionsTests(unittest.TestCase):
    def test_pending_until_the_observation_window_ends(self):
        history = _history(3, lambda i: _kps())
        status, regions = estimate_injury_regions(
            history, confirmed_frame_idx=10, frame_idx=12,
            feat=history[-1][1], min_frames=10,
        )
        self.assertEqual(status, PENDING)
        self.assertEqual(regions, [])

    def test_still_regions_are_reported_as_possible_injury(self):
        history = _history(11, lambda i: _kps())   # no keypoint movement at all
        status, regions = estimate_injury_regions(
            history, confirmed_frame_idx=10, frame_idx=20,
            feat=history[-1][1], min_frames=10,
        )
        self.assertTrue(status.startswith("Possible Injury:"))
        self.assertIn("Right arm", regions)
        self.assertIn("Left leg", regions)
        self.assertIn("Body", regions)
        self.assertIn("Back", regions)   # torso still + person is lying

    def test_moving_regions_report_no_injury(self):
        def moving(i):
            kp = _kps()
            kp[:, 1] += 5.0 * i     # 5 px/frame on a 100 px box = 0.05 > threshold
            return kp

        history = _history(11, moving)
        status, regions = estimate_injury_regions(
            history, confirmed_frame_idx=10, frame_idx=20,
            feat=history[-1][1], min_frames=10,
        )
        self.assertEqual(status, NO_INJURY)
        self.assertEqual(regions, [])

    def test_no_pose_means_unknown_not_an_injury(self):
        history = _history(11, lambda i: None)
        status, regions = estimate_injury_regions(
            history, confirmed_frame_idx=10, frame_idx=20,
            feat=history[-1][1], min_frames=10,
        )
        self.assertEqual(status, UNKNOWN)
        self.assertEqual(regions, [])

    def test_only_confident_keypoints_count(self):
        def arm_only(i):
            kp = _kps(confident=False)
            kp[[8, 10], 2] = 1.0     # elbow + wrist only (6 is shared with Body)
            return kp

        history = _history(11, arm_only)
        status, regions = estimate_injury_regions(
            history, confirmed_frame_idx=10, frame_idx=20,
            feat=history[-1][1], min_frames=10,
        )
        self.assertEqual(regions, ["Right arm"])
        self.assertTrue(status.startswith("Possible Injury:"))

    def test_back_is_not_guessed_when_the_person_is_not_lying(self):
        history = _history(11, lambda i: _kps(), horizontal=False)
        status, regions = estimate_injury_regions(
            history, confirmed_frame_idx=10, frame_idx=20,
            feat=history[-1][1], min_frames=10,
        )
        self.assertIn("Body", regions)
        self.assertNotIn("Back", regions)


class InjuryReviewTests(unittest.TestCase):
    def test_loads_reviewer_body_part_and_note(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "reviews.json")
            with open(path, "w", encoding="utf-8") as review_file:
                json.dump({"1": {"body_part": "left_leg", "note": "reviewed"}}, review_file)

            self.assertEqual(
                load_injury_reviews(path),
                {1: {"body_part": "left_leg", "note": "reviewed"}},
            )

    def test_rejects_invalid_reviewer_body_part(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "reviews.json")
            with open(path, "w", encoding="utf-8") as review_file:
                json.dump({"1": {"body_part": "spine"}}, review_file)

            with self.assertRaisesRegex(ValueError, "Invalid body_part"):
                load_injury_reviews(path)

    def test_accepts_requested_injury_categories_and_formats_them(self):
        categories = {
            "head": "Possible Injury: Head",
            "leg": "Possible Injury: Leg",
            "left_hand": "Possible Injury: Left hand",
            "right_hand": "Possible Injury: Right hand",
            "left_leg": "Possible Injury: Left leg",
            "right_leg": "Possible Injury: Right leg",
            "body_injured": "Possible Injury: Body",
        }
        for body_part, expected in categories.items():
            with self.subTest(body_part=body_part):
                with tempfile.TemporaryDirectory() as directory:
                    path = os.path.join(directory, "reviews.json")
                    with open(path, "w", encoding="utf-8") as review_file:
                        json.dump({"1": {"body_part": body_part}}, review_file)
                    review = load_injury_reviews(path)[1]
                self.assertEqual(format_reviewed_injury(review), expected)

    def test_unreviewed_injury_is_not_presented_as_none(self):
        self.assertEqual(format_reviewed_injury(None), "Not assessed")

    def test_review_labels_never_claim_a_diagnosis(self):
        for label in (
            "Possible Injury: Head", "Possible Injury: Left leg",
            "Unknown", "No Injury",
        ):
            self.assertNotIn("injured", label.lower())
            self.assertNotIn("fracture", label.lower())


class DrawPersonTests(unittest.TestCase):
    @staticmethod
    def _person():
        return {
            "box": np.array([10, 100, 100, 220]),
            "id": 41,
            "keypoints": None,
            "conf": 0.9,
        }

    def test_confirmed_card_shows_id_fall_and_reviewed_injury(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        feat = {"posture": "lying", "angle": 80, "injury_status": "Pending"}
        review = {"body_part": "left_leg", "note": "Responder review"}

        with patch("main.cv2.rectangle"), patch("main.cv2.putText") as put_text:
            draw_person(frame, self._person(), "confirmed", feat, review)

        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("ID: 041", labels)
        self.assertIn("Fall detection: Fall Detected", labels)
        self.assertIn("Injury: Possible Injury: Left leg", labels)

    def test_confirmed_card_shows_pending_estimate_without_review(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        feat = {"posture": "lying", "injury_status": "Pending"}

        with patch("main.cv2.rectangle"), patch("main.cv2.putText") as put_text:
            draw_person(frame, self._person(), "confirmed", feat)

        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("Injury: Pending", labels)

    def test_normal_status_card_does_not_claim_no_injury(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        with patch("main.cv2.rectangle"), patch("main.cv2.putText") as put_text:
            draw_person(frame, self._person(), "normal", {"injury_status": "Not assessed"})

        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("Fall detection: No Fall", labels)
        self.assertIn("Injury: Not assessed", labels)

    def test_lines_are_in_the_required_order(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        feat = {"posture": "lying", "injury_status": "No Injury"}

        with patch("main.cv2.rectangle"), patch("main.cv2.putText") as put_text:
            draw_person(frame, self._person(), "confirmed", feat)

        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertEqual(
            [l for l in labels if l.startswith(("ID:", "Fall detection:", "Injury:"))],
            ["ID: 041", "Fall detection: Fall Detected", "Injury: No Injury"],
        )


if __name__ == "__main__":
    unittest.main()
