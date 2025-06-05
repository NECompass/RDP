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
        # J = ...
        # calculate pseudoinverse
        # J_pseudo = ...
        # calculate effectively desired workspace velocity
        # ...
        # workspace_velocity_eff = ...
        # joint velocity
        # dot_q = 
        # numerical integration to joint position
        # q = ...
        ###Workspace End###

        return [q, dot_q]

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


        ###Workspace Start###
        ##Auswaehlen der H-Funktion
        #if self.opt == IKOptions.LIMIT:
        #    grad_H = ...
        #elif self.opt == IKOptions.COMFORT:
        #    grad_H = ...
        #else:
        #    grad_H = ...
        ##Zusammensetzen der Jakobimatrix für den gültigen Arbeitsraum
        #J = ...
        ##Berechnung der neuen Geschwindigkeit dot_q durch Automatic Supervisory Control
        #...
        #...
        ##Berechnung der Position durch numerische Integration
        #q = ...
        #return [q, dot_q]
        ###Workspace End###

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
            # ...
            # jacobi matrix for the workspace
            # ...
            # pseudoinverse
            # ...
            # calculate error
            # ...
            # update joint configuration
            # ...
            # q += ...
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