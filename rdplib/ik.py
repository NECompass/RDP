from enum import Enum
from numpy.linalg import inv
import numpy as np
from scipy.spatial.transform import Rotation as R

from .robot import Robot

IKOptions = Enum('IKOptions', ['COMFORT', 'LIMIT', 'BOTH'])

class IKSolverVelocity:
    """Solver for Velocity Inverse kinematics with the method \
    Resolved Motion Rate Control and Automatic Supervisory Control

    In the following size = number of DoFs of the robot

    Attributes
    ----------
    W : np.array((size,size))
        quadratic weighting matrix

    W_inv: np.array((size,size))
        inverse of the quadratic weighting matrix \\
        calculated once in the constructor \\
        *attention*: if you change W, you have to recompute W_inv

    k_position: float
        gain for the translation drift compensation

    k_orientation: float
        gain for the rotational drift compensation

    alpha: float
        weighting alpha for Automatic Supervisory Control

    dt: float
        time step in seconds

    opt: IKOptions
        only relevant for Automatic Supervisory Control
    """

    W : np.array
    W_inv: np.array
    k_position : float
    k_orientation: float
    alpha: float
    dt: float
    opt : IKOptions

    def __init__(self, W: np.array, k_position: float, dt: float, \
                 k_orientation: float, alpha: float = 1.0, opt=IKOptions.LIMIT) -> None:
        self.W = W
        self.W_inv = inv(W)
        self.k_position = k_position
        self.k_orientation = k_orientation
        self.alpha = alpha
        self.dt = dt
        self.opt = opt

    def H_LIMIT(self, rob: Robot) -> float:
        """
        Calculation of the quality function to avoid joint limits

        Parameters
        ----------
        rob : Robot
            robot object with current values for position

        Returns
        ---------
        H: float
            value of the quality function
        """


        ###Workspace Start###
        ## H = sum( (q - q_min)^2 + (q - q_max)^2 ) / (q_max - q_min)^2
        # Ein weiterer häufig Anwengungsfall sind Straffunktionen in Nähe von Gelenkgrenzen der Arbeitsbereiche der Gelenk. 
        # Durch Einführung einer Funktion H, die Nahe am Rand des Arbeitsbereichs stark wächst, können verletzungen der Grenzen oft vermieden werden.

        q = rob.q  # current joint positions
        H = 0.0
        for i in range(len(q)):
            range_sq = (self.q_max[i] - self.q_min[i])**2
            H += ((q[i] - self.q_min[i])**2 + (q[i] - self.q_max[i])**2) / range_sq

        return H
    
        ###Workspace End###

    def grad_H_LIMIT(self, rob: Robot) -> np.array:
        """Calculation of the gradient of the quality function to avoid joint limits

        Parameters
        ----------
        rob : Robot
            robot object with current values for position

        Returns
        ---------
        grad_H: np.array((n))
            gradient of the quality function
        """


        ###Workspace Start###
        # grad_H = 2*(q - q_min + q - q_max) / (q_max - q_min)^2

        q = rob.q
        grad_H = np.zeros_like(q)
        for i in range(len(q)):
            range_sq = (self.q_max[i] - self.q_min[i])**2
            grad_H[i] = 2*(q[i] - self.q_min[i] + q[i] - self.q_max[i]) / range_sq
        return grad_H
        ###Workspace End###

    def H_COMFORT(self, rob: Robot) -> float:
        """Calculation of the quality function for favoring a comfort joint angle position

        Parameters
        ----------
        rob : Robot
            robot object with current values for position

        Returns
        ---------
        H: float
            value of the quality function
        """


        ###Workspace Start###
        # H = 0.5 (q - q_comfort)^2
        q = rob.q
        H = np.sum(0.5 * (q - self.q_comfort)**2)
        return H
        ###Workspace End###

    def grad_H_COMFORT(self, rob: Robot) -> np.array:
        """Calculation of the gradient of the quality function
        for favoring a comfort joint angle position

        Parameters
        ----------
        rob : Robot
            robot object with current values for position

        Returns
        ---------
        grad_H: np.array((n))
            gradient of the quality function
        """


        ###Workspace Start###
        # grad_H = (q - q_comfort)
        q = rob.q
        grad_H = q - self.q_comfort
        return grad_H
        ###Workspace End###

    def calculate_ik_rmc(self, rob: Robot, v_TCP_d__0: np.array((3)), r_TCP_d__0: np.array((3)), \
                         omega_TCP_d__0:np.array((3)) = np.zeros((3)), A_N0_d:np.array((3,3)) = np.eye(3)) -> list:
        """Calculation of the Inverse Kinematics with the method Resolved Motion Rate Control

        Parameters
        ----------
        rob : Robot
            robot object with current values for position, velocity, and jacobi matrices

        v_TCP_d__0: np.array((3))
            desired velocity of the TCP represented in the fixed cosy 0

        r_TCP_d__0: np.array((3))
            desired position of the TCP represented in the fixed cosy 0

        omega_TCP_d__0: np.array((3))
            desired angular velocity of the TCP represented in the fixed cosy 0

        A_N0_d: np.array((3,3))
            desired orientation of the tool represented as a basis transform matrix from 0 to the cosy of the last body
        """


        ###Workspace Start###
        # jacobi matrix for the workspace
        J = np.vstack((rob.J_TTCP__0, rob.J_RTCP__0))      #[JT JR].T
        # calculate pseudoinverse
        J_pseudo = self.W_inv @ J.T @ np.linalg.inv(J @ self.W_inv @ J.T)
        # calculate effectively desired workspace velocity
        v_eff = v_TCP_d__0 + self.k_position * (r_TCP_d__0 - rob.r_TCP__0)
        R_err = rob.links[-1].A_i0 @ A_N0_d.T              #R_err=A_iNd=A_TCPNd
        w_eff = omega_TCP_d__0 + self.k_orientation * ( rob.links[-1].A_i0.T @ (R.from_matrix(R_err).as_rotvec()))
        ##w_eff = omega_TCP_d__0 + self.k_orientation * (R.from_matrix(R_err).as_rotvec())
        workspace_velocity_eff = np.hstack((v_eff, w_eff)) #[v_eff w_eff]
        # joint velocity
        dot_q = J_pseudo @ workspace_velocity_eff
        # numerical integration to joint position
        q = rob.q + dot_q*self.dt
        ###Workspace End###

        return [q, dot_q, 0.0]  # return joint configuration, joint velocity, and H (not used in RMC)

    def calculate_ik_asc(self, rob: Robot, v_TCP_d__0: np.array((3)), r_TCP_d__0: np.array((3)), \
                         omega_TCP_d__0:np.array((3)) = np.zeros((3)), A_N0_d:np.array((3,3)) = np.eye(3)):
        """Calculation of the Inverse Kinematics with the method Resolved Automatic Supervisory Control

        Parameters
        ----------
        rob : Robot
            robot object with current values for position, velocity, and jacobi matrices

        v_TCP_d__0: np.array((3))
            desired velocity of the TCP represented in the fixed cosy 0

        r_TCP_d__0: np.array((3))
            desired position of the TCP represented in the fixed cosy 0

        omega_TCP_d__0: np.array((3))
            desired angular velocity of the TCP represented in the fixed cosy 0

        A_N0_d: np.array((3,3))
            desired orientation of the tool represented as a basis transform matrix from 0 to the cosy of the last body
        """
        ### Workspace Start ###
        # 1. Auswahl der H-Funktion
        if self.opt == IKOptions.LIMIT:
            grad_H = self.grad_H_LIMIT(rob)
            H = self.H_LIMIT(rob)
        elif self.opt == IKOptions.COMFORT:
            grad_H = self.grad_H_COMFORT(rob)
            H = self.H_COMFORT(rob)
        else:
            grad_H = self.grad_H_LIMIT(rob) + self.grad_H_COMFORT(rob)
            H = self.H_LIMIT(rob) + self.H_COMFORT(rob)

        # 2. Arbeitsraum-Jakobi-Matrix
        J = np.vstack((rob.J_TTCP__0, rob.J_RTCP__0))  # 6×n

        # 3. Effektive gewünschte Geschwindigkeit (wie in RMC)
        v_eff = v_TCP_d__0 + self.k_position * (r_TCP_d__0 - rob.r_TCP__0)
        R_err = rob.links[-1].A_i0 @ A_N0_d.T
        ##w_eff = omega_TCP_d__0 + self.k_orientation * (R.from_matrix(R_err).as_rotvec())
        w_eff = omega_TCP_d__0 + self.k_orientation * ( rob.links[-1].A_i0.T @ (R.from_matrix(R_err).as_rotvec()))
        twist_d = np.hstack((v_eff, w_eff))  # 6×1

        # 4. ASC-Gleichung: Berechnung der gewichteten Pseudoinversen
        J_T = J.T
        J_W_inv = self.W_inv @ J_T  # n×6
        B = J @ J_W_inv             # 6×6
        B_inv = np.linalg.inv(B)
        J_sharp = J_W_inv @ B_inv   # n×6

        # 5. Nullraumprojektor & ASC
        n = rob.q.shape[0]
        N_W = np.eye(n) - J_sharp @ J
        dot_q = J_sharp @ twist_d - self.alpha * N_W @ self.W_inv @ grad_H.T

        # 6. Integration zur neuen Konfiguration
        q = rob.q + dot_q * self.dt

        return [q, dot_q, H]
    ### Workspace End ###


class IKSolverPositionDLS:
    """Solver for Position Inverse kinematics with the Method Damped Least Squares

    Attributes:
    ---------
    maxiter: int
        maximum number of iterations for the line search
    
    maxerror: float
        maximum error

    damping_factor: float
        damping constant
        -> larger value: better stability near singularities, but worse convergence
    
    position_factor: float
        stepsize factor for translation (default: 1.0)

    rotation_factor: float
        stepsize factor for rotation (default: 1.0)
    
    Source:
    ------------
    Buss, Samuel R.
    "Introduction to inverse kinematics with jacobian transpose, 
    pseudoinverse and damped least squares methods."
    IEEE Journal of robotics and Automation 17.1-19 (2004): 16.
    """

    maxiter: int
    maxerror: float
    damping_factor: float
    position_factor: float
    rotation_factor: float

    def __init__(self, maxiter: int = 100, tol: float = 0.01, damping_factor : float = 0.01,
                 position_factor: float = 1.0, rotation_factor: float = 1.0) -> None:
        self.maxiter = maxiter
        self.maxerror = tol
        self.damping_factor = damping_factor
        self.position_factor = position_factor
        self.rotation_factor = rotation_factor
        
    def calculate_joint_angles(self, rob: Robot, r_TCP_d__0: np.array, \
                                A_N0_d: np.array, q_start: np.array) -> np.array:
        """Calculation of the joint angle from the desired position and orientation
        
        Parameters
        ---------
        rob: Robot
            robot object

        r_TCP_d__0: np.array((3))
            desired position of the TCP represented in the fixed cosy 0

        A_N0_d: np.array((3,3))
            desired orientation of the tool represented as a basis transform matrix from 0 to TCP
        
        q_start: np.array((size))
            initial guess for the joint configuration

        Returns
        -------
        q: np.array((size))
            joint configuration
        """
        
        # initializing
        q = np.copy(q_start) # copy start configuration, it gets changed in the loop
        counter = 0 # iteration counter

        while True:

            ###Workspace Start###
            # direct kinematics
            rob.calculate_positions(q)
            # jacobi matrix for the workspace
            rob.calculate_jacobis()
            # pseudoinverse
            J = np.vstack((rob.J_TTCP__0, rob.J_RTCP__0))
            J_pseudo = J.T @ np.linalg.inv(J @ J.T + self.damping_factor**2 * np.eye(6)) ##J_pseudo.shape: (7, 6)
            # calculate error
            pos_error = r_TCP_d__0 - rob.r_TCP__0   #shape: (3,)
            R_err = rob.links[-1].A_i0 @ A_N0_d.T    
            rot_error = R.from_matrix(R_err).as_rotvec() @ rob.links[-1].A_i0.T #shape: (3,)   
            delta_w = np.hstack((self.position_factor * pos_error, self.rotation_factor * rot_error)).reshape(6, 1) #shape: (6, 1)
            # update joint configuration
            delta_q = (J_pseudo @ delta_w).flatten() 
            q += delta_q
            ###Workspace End###

            counter += 1
            # abort if the maximum number of iterations is reached
            if(counter>self.maxiter):
                print('\nwarning: IKSolverPositionDLS reached maximum number of iterations!\n')
                break
            # abort if the accuracy (maxerror) is reached
            if self.position_factor * np.linalg.norm(pos_error) \
                + self.rotation_factor * np.linalg.norm(rot_error) < self.maxerror:
                break

        return q