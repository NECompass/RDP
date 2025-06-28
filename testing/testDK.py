import numpy as np
import os
import sys
import unittest

import rdplib.robot as rb

# Python 3.10 is the minimum version required for this project
assert sys.version_info >= (3, 10)


class TestDK(unittest.TestCase):

    def setUp(self):
        self.robot = rb.robot_factory(os.path.join('robot_config_files', 'ABB_GoFa.yaml'))

    def test_position_calculation(self):
        robot = self.robot
        q = np.array([0, -np.pi/2, 0, 0, 0, 0])
        robot.calculate_positions(q)
        expected_positions = np.array([0.571, 0.0, 0.634])
        np.testing.assert_allclose(robot.r_TCP__0, expected_positions, err_msg='Position test failed!', rtol=1e-2, atol=1e-4)

    def test_velocity_calculation(self):
        ###Workspace Start###
        ### helpful functions could be the following
        robot = self.robot
        q = np.copy(robot.q_home)
        dot_q = np.array([0, 0, 0, 0, 0, 1])

        robot.calculate_positions(q)
        robot.calculate_velocities(dot_q)

        excepted_velocities = np.zeros((3,))
        np.testing.assert_allclose(robot.v_TCP__0, excepted_velocities, err_msg='Velocity test failed!', rtol=1e-2, atol=1e-4)
        ###Workspace End###

    def test_acceleration_calculation(self):
        robot = self.robot
        q = np.zeros((robot.size,))
        dot_q = np.array([0, 0, 0, 0, 0, 0])
        ddot_q = np.array([0, 0, 0, 0, 0, 1])

        robot.calculate_positions(q)
        robot.calculate_velocities(dot_q)
        robot.calculate_accelerations(ddot_q)

        expected_accelerations = np.zeros((3,))
        np.testing.assert_allclose(robot.a_TCP__0, expected_accelerations, err_msg='Acceleration test failed!', rtol=1e-2, atol=1e-4)

    def test_jacobis_calculation(self):
        robot = self.robot
        q = np.zeros((robot.size,))
        robot.calculate_positions(q)
        robot.calculate_jacobis()

        J = np.vstack([robot.J_TTCP__0, robot.J_RTCP__0])
        self.assertEqual(J.shape, (6, robot.size))
        self.assertTrue(np.all(np.isfinite(J)))
        self.assertGreaterEqual(np.linalg.matrix_rank(J), 5)
        np.testing.assert_allclose(robot.v_TCP__0, robot.J_TTCP__0 @ robot.dot_q, rtol=1e-2, atol=1e-4, err_msg='Jacobi test failed!')