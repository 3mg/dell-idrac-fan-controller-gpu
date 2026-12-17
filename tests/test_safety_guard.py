import unittest
from unittest.mock import Mock, patch

from safety_guard import Action, Deadline, FanGuard


class FanGuardTests(unittest.TestCase):
    def setUp(self):
        clock = patch("safety_guard.time.monotonic", return_value=0)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.auto = Mock()
        self.check = Mock(return_value=True)
        self.apply = Mock(return_value=True)
        self.guard = FanGuard(self.auto, self.check, self.apply)

    def send(self, value):
        self.clock.return_value += 1
        self.guard.sample(self.clock.return_value, value)

    def test_idle_renews_without_spamming_and_resumes(self):
        self.send(300)
        for _ in range(25):
            self.send(Action.IDLE)
        self.assertEqual(self.auto.call_count, 2)
        self.assertTrue(self.guard.confirmed)
        self.send(350)
        self.assertTrue(self.guard.manual)
        self.assertEqual(self.apply.call_count, 2)

    def test_failure_is_sticky(self):
        self.send(100)
        self.send(Action.FAULT)
        self.send(Action.IDLE)
        self.send(100)
        self.assertTrue(self.guard.tripped and self.guard.confirmed)
        self.apply.assert_called_once_with(100)

    def test_idle_failed_readback_latches_and_retries(self):
        self.send(200)
        self.check.return_value = None
        self.send(Action.IDLE)
        self.assertTrue(self.guard.tripped and not self.guard.confirmed)
        self.check.return_value = True
        self.send(300)
        self.assertTrue(self.guard.tripped and self.guard.confirmed)
        self.apply.assert_called_once_with(200)

    def test_startup_failure_never_enables_manual(self):
        self.auto.side_effect = TimeoutError
        guard = FanGuard(self.auto, self.check, self.apply)
        self.auto.side_effect = None
        self.clock.return_value = 1
        guard.sample(1, 200)
        self.assertTrue(guard.tripped and guard.confirmed)
        self.apply.assert_not_called()

    def test_expired_deadline_ignores_fresh_sample(self):
        self.send(400)
        self.clock.return_value = 21
        self.guard.sample(21, 100)
        self.assertTrue(self.guard.tripped and self.guard.confirmed)
        self.apply.assert_called_once_with(400)

    def test_timeout_during_write(self):
        def slow(_):
            self.clock.return_value += 21
            return True

        self.apply.side_effect = slow
        self.send(300)
        self.assertTrue(self.guard.tripped and self.guard.confirmed)

    def test_invalid_times_and_deadlines(self):
        for ttl in (True, float("nan"), 0, float("inf"), -1):
            with self.assertRaises(ValueError):
                Deadline(ttl)
        self.clock.return_value = 2
        for stamp in (True, -1, 0, 3, float("nan")):
            with self.assertRaises(ValueError):
                self.guard.deadline.renew(stamp)

    def test_apply_requires_success(self):
        self.apply.return_value = False
        self.send(300)
        self.assertTrue(self.guard.tripped and self.guard.confirmed)

    def test_denied_auto_never_trusts_old_readback(self):
        self.auto.return_value = False
        self.check.reset_mock()
        self.guard.trip()
        self.assertFalse(self.guard.confirmed)
        self.check.assert_not_called()

    def test_failed_write_recovers_once_and_blocks_reentry(self):
        self.apply.side_effect = TimeoutError
        self.send(400)
        self.send(500)
        self.apply.assert_called_once_with(400)
        self.assertTrue(self.guard.tripped and self.guard.confirmed)
