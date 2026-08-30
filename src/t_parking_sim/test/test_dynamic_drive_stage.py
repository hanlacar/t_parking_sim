import math
import unittest

from cmd_vel_to_lidar_cmd import convert_command


class TestDynamicDriveStage(unittest.TestCase):
    def command(self, speed, steering_deg):
        wheel_base = 0.73
        angular = speed / wheel_base * math.tan(math.radians(steering_deg))
        return convert_command(
            speed, angular, wheel_base, 27.0, 27, 0.01,
            1.0, -1.0, 2.0, 5.0)

    def test_forward_straight_is_stage_two(self):
        self.assertEqual(self.command(0.229, 0.0).drive_stage, 2.0)
        self.assertEqual(self.command(0.229, 4.0).drive_stage, 2.0)
        self.assertEqual(self.command(0.229, 4.9).drive_stage, 2.0)

    def test_forward_turn_is_stage_one(self):
        self.assertEqual(self.command(0.229, 5.0).drive_stage, 1.0)
        self.assertEqual(self.command(0.229, -27.0).drive_stage, 1.0)

    def test_reverse_remains_stage_minus_one(self):
        self.assertEqual(self.command(-0.20, 0.0).drive_stage, -1.0)
        self.assertEqual(self.command(-0.20, 12.0).drive_stage, -1.0)


if __name__ == '__main__':
    unittest.main()
