import numpy as np
import os
import matplotlib.pyplot as plt
import sys
from scipy.spatial.transform import Rotation as R

import rdplib.ik as ik
import rdplib.plot_helpers as ph
from rdplib.planning.PTP import PTP_quintic
import rdplib.robot as rb

# Python 3.10 is the minimum version required for this project
assert sys.version_info >= (3, 10)

# create robot
robot = rb.robot_factory(os.path.join('robot_config_files','ABB_GoFa.yaml'))

# read waypoints
waypoints_r_TCP__0 = np.genfromtxt(os.path.join('planning_input','tum','waypoints_r_TCP.csv'), delimiter=',')
waypoints_A_N0 = np.genfromtxt(os.path.join('planning_input','tum','waypoints_A_N0.csv'), delimiter=',')
numwaypoints = np.size(waypoints_r_TCP__0,0)

# Add home position as first and last waypoint
home_position = robot.q_home
# Calculate TCP position and orientation for home position
robot.calculate_positions(home_position)
home_r_TCP__0 = robot.r_TCP__0
home_A_N0 = robot.links[-1].A_i0  # Get A_N0 from the last link's orientation

# Insert home position at beginning and end
waypoints_r_TCP__0 = np.vstack([home_r_TCP__0, waypoints_r_TCP__0, home_r_TCP__0])
waypoints_A_N0 = np.vstack([home_A_N0.flatten(), waypoints_A_N0, home_A_N0.flatten()])
numwaypoints = np.size(waypoints_r_TCP__0,0)

# calculate waypoints in jointspace
waypoints_jointspace = np.zeros((numwaypoints,robot.size))
# use position based IK solver
ik_solver_positions_dls = ik.IKSolverPositionDLS()
q_start = robot.q_home
for i in range(numwaypoints):
    waypoints_jointspace[i,:] = ik_solver_positions_dls.calculate_joint_angles(robot, \
        waypoints_r_TCP__0[i,:], \
        np.reshape(waypoints_A_N0[i,:],(3,3)), \
        q_start)
    q_start = waypoints_jointspace[i,:]

# Define phases and their parameters
phases = [
    # Phase 1: Home to first point (PTP jointspace, fast)
    {'start_idx': 0, 'end_idx': 1, 'method': 'PTPJOINTSPACE', 'speed': 'fast'},
    
    # Phase 2: First to second point (PTP jointspace, slow)
    {'start_idx': 1, 'end_idx': 2, 'method': 'PTPJOINTSPACE', 'speed': 'slow'},
    
    # Phase 3: Second to second last point (PTP workspace, slow)
    {'start_idx': 2, 'end_idx': numwaypoints-2, 'method': 'PTPWORKSPACE', 'speed': 'slow'},
    
    # Phase 4: Second last to last point (PTP jointspace, slow)
    {'start_idx': numwaypoints-2, 'end_idx': numwaypoints-1, 'method': 'PTPJOINTSPACE', 'speed': 'slow'},
    
    # Phase 5: Last point to home (PTP jointspace, fast)
    {'start_idx': numwaypoints-1, 'end_idx': numwaypoints, 'method': 'PTPJOINTSPACE', 'speed': 'fast'}
]

# Time settings for fast and slow movements
fast_time = 0.5  # seconds per segment for fast movements
slow_time = 1.0  # seconds per segment for slow movements

# Initialize results
all_T = np.array([])
all_q = np.zeros((robot.size, 0))
all_dot_q = np.zeros((robot.size, 0))
all_ddot_q = np.zeros((robot.size, 0))
all_r_TCP__0 = np.zeros((3, 0))
all_v_TCP__0 = np.zeros((3, 0))
all_ddot_W = np.zeros((3, 0))

# Process each phase
for phase in phases:
    start_idx = phase['start_idx']
    end_idx = phase['end_idx']
    method = phase['method']
    speed = phase['speed']
    
    # Determine number of segments in this phase
    num_segments = end_idx - start_idx
    
    # Set time per segment based on speed
    if speed == 'fast':
        T_part = np.ones(num_segments) * fast_time
    else:
        T_part = np.ones(num_segments) * slow_time
    
    # Time step for discretization
    dt = 0.004  # [s]
    
    # Select waypoints for this phase
    if method in ['PTPJOINTSPACE', 'SPLINEJOINTSPACE', 'BLENDSJOINTSPACE']:
        phase_waypoints = waypoints_jointspace[start_idx:end_idx+1, :]
    else:
        phase_waypoints = waypoints_r_TCP__0[start_idx:end_idx+1, :]
    
    # Plan trajectory for this phase
    if method == 'PTPJOINTSPACE':
        [T, q, dot_q, ddot_q] = PTP_quintic(phase_waypoints, T_part, dt)
        r_TCP__0 = np.zeros((3, len(T)))
        v_TCP__0 = np.zeros((3, len(T)))
        ddot_W = np.zeros((3, len(T)))
        
        # Direct kinematics for joint space planning
        for i in range(len(T)):
            robot.calculate_positions(q[:,i])
            robot.calculate_velocities(dot_q[:,i])
            r_TCP__0[:,i] = robot.r_TCP__0
            v_TCP__0[:,i] = robot.v_TCP__0
    
    elif method == 'PTPWORKSPACE':
        [T, r_TCP__0, v_TCP__0, ddot_W] = PTP_quintic(phase_waypoints, T_part, dt)
        q = np.zeros((robot.size, len(T)))
        dot_q = np.zeros((robot.size, len(T)))
        ddot_q = np.zeros((robot.size, len(T)))
        
        # Inverse kinematics for workspace planning
        W_solver = np.diag([10.0, 10.0, 10.0, 10.0, 1.0, 1.0])
        solver = ik.IKSolverVelocity(W_solver,
                        k_position=10.0,
                        k_orientation=10.0,
                        dt=dt,
                        alpha = 10,
                        opt=ik.IKOptions.COMFORT)
        
        # Set initial position and jacobian
        robot.calculate_positions(waypoints_jointspace[start_idx,:])
        robot.calculate_jacobis()
        
        for i, t in enumerate(T):
            [q_ik, dot_q_ik] = solver.calculate_ik_rmc(robot, v_TCP__0[:,i], r_TCP__0[:,i],
                                                 np.zeros((3)), np.reshape(waypoints_A_N0[start_idx,:], (3,3)))
            q[:,i] = q_ik
            dot_q[:,i] = dot_q_ik
            robot.calculate_positions(q_ik)
            robot.calculate_velocities(dot_q_ik)
            robot.calculate_jacobis()
    
    # Adjust time to be continuous
    if len(all_T) > 0:
        T = T + all_T[-1]
    
    # Concatenate results
    all_T = np.concatenate([all_T, T])
    all_q = np.hstack([all_q, q])
    all_dot_q = np.hstack([all_dot_q, dot_q])
    all_ddot_q = np.hstack([all_ddot_q, ddot_q])
    all_r_TCP__0 = np.hstack([all_r_TCP__0, r_TCP__0])
    all_v_TCP__0 = np.hstack([all_v_TCP__0, v_TCP__0])
    all_ddot_W = np.hstack([all_ddot_W, ddot_W])

# Prepare data for the viewer
totalsteps = len(all_T)
data = np.zeros((totalsteps, 12*robot.size+1))
data_egm = np.zeros((totalsteps, 8))  # Data for EGM controller

for i in range(totalsteps):
    robot.calculate_positions(all_q[:,i])
    robot.calculate_velocities(all_dot_q[:,i])
    
    # save data for the viewer
    for l in range(robot.size):
        data[i,0] = all_T[i]
        data[i,l*12+1:l*12+4] = np.transpose(robot.links[l].r_i__0)
        data[i,l*12+4:l*12+13] = np.reshape(np.transpose(robot.links[l].A_i0),(1,9))
    
    # build array for the ABB controller
    quaternion = R.from_matrix(robot.links[-1].A_i0).as_quat()
    data_egm[i,0] = all_T[i]
    data_egm[i,1:4] = 1000 * robot.r_TCP__0  # Convert to mm
    data_egm[i,4] = quaternion[3]  # Scalar part of quaternion
    data_egm[i,5:8] = quaternion[0:3]  # Vector part of quaternion

# write data to files
np.savetxt('trajectory.csv', data, delimiter="\t", fmt='%.4f')
np.savetxt('egm_trajectory.csv', data_egm, delimiter=",", fmt='%.4f')

# visualization
# path in workspace
ph.plot_cartesian_trajectory_with_points(all_r_TCP__0, waypoints_r_TCP__0)
# joint angles
ph.plot_angles(all_q, all_T, 'q', 'joint angles', 'rad')
# joint velocity
ph.plot_angles(all_dot_q, all_T, 'q', 'joint velocity', 'rad/s')
# joint acceleration
ph.plot_angles(all_ddot_q, all_T, 'q', 'joint acceleration', 'rad/s²')
# position of TCP
ph.plot_cartesian_trajectory(all_r_TCP__0, all_T, 'r_TCP', 'Position of TCP', 'm')
# velocity of TCP
ph.plot_cartesian_trajectory(all_v_TCP__0, all_T, 'v_TCP', 'Velocity of TCP', 'm/s')
# acceleration of TCP
ph.plot_angles(all_ddot_W, all_T, 'a_TCP', 'Acceleration of TCP', 'm/s²')
plt.show()