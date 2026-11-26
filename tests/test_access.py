import sqlite3
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from facegate.session import Attempt, Observation
from facegate.store import Profile, ProfileStore

OWNER, OTHER, STRANGER = np.eye(128, dtype=np.float32)[:3]
REFERENCE = np.tile(OWNER, (10, 1))
SECOND_REFERENCE = np.tile(OTHER, (10, 1))
GALLERY = (Profile(1, "Алия", REFERENCE), Profile(2, "Данияр", SECOND_REFERENCE))
NEUTRAL = Observation(embedding=OWNER, pad=0.95)
GESTURES = {
    "left": Observation(embedding=OWNER, yaw=-23),
    "right": Observation(embedding=OWNER, yaw=23),
    "nod": Observation(embedding=OWNER, pitch=-18),
    "mouth": Observation(embedding=OWNER, jaw=0.85),
}


class CameraSequence:
    def __init__(
        self, profiles=GALLERY, *, enrolling=False, member=OWNER, yaw=0, pitch=0, actions=None
    ):
        self.attempt = Attempt(1.0, profiles, enrolling=enrolling)
        if actions is not None:
            self.attempt.actions = actions
        self.time = 1.0
        self.neutral = Observation(embedding=member, pad=0.95, yaw=yaw, pitch=pitch)
        self.gestures = {
            key: replace(move, embedding=member, yaw=move.yaw + yaw, pitch=move.pitch + pitch)
            for key, move in GESTURES.items()
        }

    def send(self, observation, frames=1):
        for _ in range(frames):
            self.time += 0.17
            result = self.attempt.observe(observation, self.time, self.time + 0.03)
        return result

    def pass_steps(self):
        self.send(self.neutral, 5)
        for move in self.attempt.actions:
            self.send(self.neutral, 5)
            self.send(self.gestures[move], 3)
            self.send(self.neutral, 3)


class AccessTests(unittest.TestCase):
    def test_each_member_identified_only_after_final_check(self):
        for member, profile in zip((OWNER, OTHER), GALLERY):
            with self.subTest(profile=profile.name):
                feed = CameraSequence(member=member)
                self.assertEqual(len(set(feed.attempt.actions)), 2)
                self.assertIn("mouth", feed.attempt.actions)
                feed.pass_steps()
                self.assertEqual(feed.attempt.stage, "final")
                self.assertFalse(feed.send(feed.neutral, 4).outcome)
                result = feed.send(feed.neutral)
                self.assertEqual(result.outcome, "verified")
                self.assertEqual(result.step, 2)
                self.assertEqual(result.identity.id, profile.id)
                self.assertEqual(result.identity.name, profile.name)

    def test_live_unknown_identity_denied(self):
        feed = CameraSequence()
        self.assertEqual(feed.send(Observation(embedding=STRANGER, pad=0.98), 5).outcome, "denied")

    def test_low_pad_denied_at_start_and_end(self):
        low_pad = Observation(embedding=OWNER, pad=0.05)
        initial = CameraSequence()
        self.assertFalse(initial.send(low_pad, 5).outcome)
        self.assertEqual(initial.send(low_pad, 80).outcome, "denied")
        feed = CameraSequence()
        feed.pass_steps()
        self.assertFalse(feed.send(low_pad, 5).outcome)
        self.assertEqual(feed.send(low_pad, 80).outcome, "denied")

    def test_enrollment_can_recover_after_initial_lighting_fails_passive_check(self):
        feed = CameraSequence((), enrolling=True, yaw=19, pitch=-13)
        self.assertFalse(feed.send(replace(feed.neutral, pad=None), 6).outcome)
        self.assertFalse(feed.send(replace(feed.neutral, pad=0.05), 5).outcome)
        self.assertEqual(feed.attempt.stage, "baseline")
        feed.pass_steps()
        self.assertEqual(feed.send(feed.neutral, 5).outcome, "enrolled")

    def test_generated_challenge_always_has_mouth_and_two_distinct_head_movements(self):
        for _ in range(20):
            actions = Attempt(1.0, (), enrolling=True).actions
            self.assertEqual(len(set(actions)), 3)
            self.assertIn("mouth", actions)
            self.assertTrue(set(actions) <= {"left", "right", "nod", "mouth"})

    def test_motionless_face_and_wrong_action_do_not_complete_challenge(self):
        for observation in (NEUTRAL, GESTURES["right"]):
            with self.subTest(observation=observation.yaw):
                feed = CameraSequence(actions=["mouth", "left"])
                feed.send(NEUTRAL, 10)
                self.assertEqual(feed.send(observation, 85).outcome, "denied")
                self.assertEqual(feed.attempt.step, 0)

    def test_opening_mouth_alone_cannot_complete_login_in_any_order(self):
        for direction in ("left", "right", "nod"):
            for order in ([direction, "mouth"], ["mouth", direction]):
                with self.subTest(order=order):
                    feed = CameraSequence(actions=order)
                    feed.send(NEUTRAL, 10)
                    for _ in range(8):
                        feed.send(GESTURES["mouth"], 3)
                        feed.send(NEUTRAL, 6)
                    self.assertNotEqual(feed.attempt.stage, "final")
                    self.assertLess(feed.attempt.step, 2)
                    self.assertEqual(feed.send(NEUTRAL, 10).outcome, "denied")

    def test_head_action_requires_a_separate_movement_with_relaxed_jaw(self):
        feed = CameraSequence(actions=["left", "mouth"])
        feed.send(NEUTRAL, 10)
        feed.send(replace(GESTURES["left"], jaw=GESTURES["mouth"].jaw), 6)
        self.assertEqual(feed.attempt.phase, "move")
        self.assertEqual(feed.attempt.step, 0)

    def test_face_change_denied_after_matching_baseline(self):
        feed = CameraSequence()
        feed.send(NEUTRAL, 7)
        self.assertEqual(feed.send(Observation(embedding=OTHER, yaw=-25), 8).outcome, "denied")

    def test_same_face_is_tracked_through_a_gradual_turn_and_checked_on_return(self):
        feed = CameraSequence((), enrolling=True, actions=["left", "nod", "mouth"])
        box = (0.3, 0.22, 0.30, 0.46)
        neutral = replace(NEUTRAL, box=box)
        feed.send(neutral, 10)

        def head_turn(yaw, score):
            vector = score * OWNER + np.sqrt(1 - score**2) * STRANGER
            return Observation(embedding=vector, box=box, yaw=yaw)

        feed.send(head_turn(-9, 0.83))
        feed.send(head_turn(-17, 0.54))
        feed.send(head_turn(-23, 0.29), 3)
        self.assertEqual(feed.attempt.phase, "return")
        feed.send(head_turn(-16, 0.54))
        feed.send(neutral, 3)
        self.assertEqual(feed.attempt.step, 1)

    def test_unrelated_face_with_plausible_pose_and_box_cannot_complete_a_turn(self):
        feed = CameraSequence((), enrolling=True, actions=["left", "nod", "mouth"])
        box = (0.3, 0.22, 0.30, 0.46)
        feed.send(replace(NEUTRAL, box=box), 10)
        impostor = 0.25 * OWNER + np.sqrt(1 - 0.25**2) * OTHER
        result = feed.send(Observation(embedding=impostor, box=box, yaw=-15), 8)
        self.assertEqual(result.outcome, "denied")
        self.assertEqual(feed.attempt.step, 0)

    def test_a_single_additional_face_detection_does_not_end_registration(self):
        feed = CameraSequence((), enrolling=True)
        feed.send(NEUTRAL, 4)
        self.assertFalse(feed.send(Observation(issue="multiple")).outcome)
        self.assertEqual(feed.attempt.samples, [])
        feed.pass_steps()
        self.assertEqual(feed.send(NEUTRAL, 5).outcome, "enrolled")

    def test_reappearing_second_face_still_aborts(self):
        feed = CameraSequence()
        extra = Observation(issue="multiple")
        for observation in (extra, NEUTRAL, extra):
            self.assertFalse(feed.send(observation).outcome)
        self.assertEqual(feed.send(extra).outcome, "denied")

    def test_short_loss_of_landmarks_resumes_current_action(self):
        feed = CameraSequence((), enrolling=True, actions=["left", "nod", "mouth"])
        feed.send(NEUTRAL, 10)
        self.assertEqual(feed.attempt.phase, "move")
        feed.send(GESTURES["left"])
        self.assertFalse(feed.send(Observation(issue="landmarks")).outcome)
        self.assertEqual(feed.attempt.phase, "move")
        self.assertIsNone(feed.attempt.held_since)
        feed.send(GESTURES["left"], 3)
        feed.send(NEUTRAL, 3)
        self.assertEqual(feed.attempt.step, 1)

    def test_sustained_face_loss_denies_the_attempt(self):
        feed = CameraSequence()
        feed.send(NEUTRAL, 10)
        missing = Observation(issue="missing")
        self.assertFalse(feed.send(missing, 6).outcome)
        self.assertEqual(feed.send(missing, 4).outcome, "denied")

    def test_camera_dropout_fails_closed(self):
        feed = CameraSequence()
        feed.send(NEUTRAL, 7)
        self.assertEqual(feed.attempt.check_time(feed.time + 4).outcome, "denied")

    def test_delayed_observations_do_not_advance_attempt(self):
        feed = CameraSequence()
        for _ in range(5):
            feed.time += 0.17
            feed.attempt.observe(NEUTRAL, feed.time, feed.time + 0.9)
        self.assertEqual(feed.attempt.stage, "baseline")
        self.assertEqual(len(feed.attempt.samples), 0)

    def test_enrollment_stores_multiple_samples_and_requires_live_steps(self):
        feed = CameraSequence(enrolling=True, member=STRANGER)
        feed.pass_steps()
        result = feed.send(feed.neutral, 5)
        self.assertEqual(result.outcome, "enrolled")
        self.assertIsNone(result.identity)
        self.assertEqual(result.samples.shape, (10, 128))
        np.testing.assert_array_equal(result.samples, np.tile(STRANGER, (10, 1)))

    def test_existing_face_cannot_register_again(self):
        feed = CameraSequence(enrolling=True, member=OTHER)
        result = feed.send(feed.neutral, 5)
        self.assertEqual(result.outcome, "denied")
        self.assertIn("существующим профилем", result.detail)

    def test_similar_rankings_are_rejected(self):
        ambiguous = (OWNER + OTHER) / np.sqrt(2)
        feed = CameraSequence()
        result = feed.send(Observation(embedding=ambiguous, pad=0.98), 5)
        self.assertEqual(result.outcome, "denied")
        self.assertIn("несколькими профилями", result.detail)

    def test_final_check_cannot_switch_to_another_profile(self):
        alternative = OWNER + OTHER * 1.2
        alternative /= np.linalg.norm(alternative)
        feed = CameraSequence()
        feed.pass_steps()
        result = feed.send(Observation(embedding=alternative, pad=0.98), 5)
        self.assertEqual(result.outcome, "denied")
        self.assertIn("изменилось распознанное лицо", result.detail)

    def test_empty_gallery_allows_enrollment_and_denies_login(self):
        enrollment = CameraSequence((), enrolling=True)
        enrollment.pass_steps()
        self.assertEqual(enrollment.send(NEUTRAL, 5).outcome, "enrolled")
        self.assertEqual(CameraSequence(()).send(NEUTRAL, 5).outcome, "denied")


class StoreTests(unittest.TestCase):
    def test_persistence_rename_delete_and_shared_lockout(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = ProfileStore(directory)
            self.assertEqual(store.profiles(), [])
            store.enroll("  Алия  ", REFERENCE)
            store.enroll("Данияр", SECOND_REFERENCE)
            for _ in range(3):
                store.failed()
            store.database.close()
            store.lock.close()

            reopened = ProfileStore(directory)
            first, second = reopened.profiles()
            self.assertEqual(first.name, "Алия")
            np.testing.assert_array_equal(first.embeddings, REFERENCE)
            np.testing.assert_array_equal(second.embeddings, SECOND_REFERENCE)
            self.assertGreater(reopened.wait_seconds(), 0)
            reopened.erase(first.id)
            reopened.rename(second.id, "Данияр А")
            self.assertEqual(
                [(profile.id, profile.name) for profile in reopened.profiles()],
                [(second.id, "Данияр А")],
            )
            self.assertGreater(reopened.wait_seconds(), 0)
            reopened.clear_failures()
            self.assertEqual(reopened.wait_seconds(), 0)
            reopened.database.close()
            reopened.lock.close()

    def test_duplicate_and_invalid_names_do_not_replace_existing_profiles(self):
        with TemporaryDirectory() as temporary:
            store = ProfileStore(Path(temporary))
            store.enroll("Алия А", REFERENCE)
            for name in ("  алия  а ", "", "Имя\u202e", "x" * 41):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    store.enroll(name, SECOND_REFERENCE)
            (profile,) = store.profiles()
            np.testing.assert_array_equal(profile.embeddings, REFERENCE)
            store.database.close()
            store.lock.close()

    def test_old_database_migrates_once_without_changing_face_or_lockout(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            database = sqlite3.connect(directory / "profile.sqlite3")
            database.execute(
                "CREATE TABLE owner (id INTEGER PRIMARY KEY, version INTEGER, embeddings BLOB)"
            )
            database.execute(
                "INSERT INTO owner VALUES (1, 1, ?)", (REFERENCE.astype("<f4").tobytes(),)
            )
            database.execute(
                "CREATE TABLE limiter (id INTEGER PRIMARY KEY, failures INTEGER, until REAL)"
            )
            database.execute("INSERT INTO limiter VALUES (1, 2, 0)")
            database.commit()
            database.close()

            for _ in range(2):
                store = ProfileStore(directory)
                (profile,) = store.profiles()
                self.assertEqual(profile.name, "Владелец")
                np.testing.assert_array_equal(profile.embeddings, REFERENCE)
                self.assertEqual(
                    store.database.execute("SELECT failures FROM limiter").fetchone()[0], 2
                )
                store.database.close()
                store.lock.close()


if __name__ == "__main__":
    unittest.main()
