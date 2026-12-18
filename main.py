"""
CS 3630 Project 6 (Fall 2026): PoseSLAM with ICP -- STUDENT FILE

This file is the Fall 2025 notebook's TODO cells, moved into a module so that
(a) the notebook can `from main import *` and (b) the Webots visualization can
import the same functions live.  Every student TODO keeps its Fall 2025 name,
signature, docstring and marker block (the autograder's `skeleton.py` is this
file with the marker regions emptied).  Provided (non-TODO) code is carried over
verbatim except where noted in instructor/CHANGES_FROM_FALL2025.md.

Layout of this file mirrors the notebook sections:
    Task 1  Mapping (given poses)            TODO 1-3
    Task 2  ICP inner components             TODO 4
    Task 3  Complete ICP                     TODO 5
    Task 4  Pose graph optimization          TODO 6
    Task 5  Skip connections (extra credit)  TODO 7
"""

import os
import gtsam
import numpy as np
from tqdm import trange
import gtsam.utils.plot as gtsam_plot
from sklearn.neighbors import NearestNeighbors
import helpers

# Fall 2026: the scans live next to this file, so the path no longer depends on the
# working directory (the notebook, pytest and the Webots controller all import main.py
# from different folders).  See CHANGES_FROM_FALL2025.md, B2.
LIDAR_FPATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project6_assets", "lidar")

scans_fnames = []
if os.path.isdir(LIDAR_FPATH):
    for file in sorted(os.listdir(LIDAR_FPATH)):
        if file.endswith(".ply"):
            scans_fnames.append(os.path.join(LIDAR_FPATH, file))
if not scans_fnames:
    print(f"WARNING: no .ply scans found in {LIDAR_FPATH}. Keep the project6_assets/ folder next to main.py "
          "(unzip the project where you downloaded it; the 180 Argo AI scans are part of the download).")

# TODO 1:
def transform_cloud_naive(pose, clouda):
    """Transforms each point in a cloud
    given a gtsam.Pose3 transform.

    Args:
        pose (gtsam.Pose3): the transform used on each point in the cloud.
        clouda (a numpy array of shape (3, n)): the cloud that we want to transform

    Returns:
        a numpy array of shape (3, n), where each 3D point is transformed by the pose
    """

    transformed_cloud = None

    # TODO 1
    ############################################################################
    #                             START OF YOUR CODE                           #
    ############################################################################

    transformed_cloud = np.zeros_like(clouda, dtype=float)
    for i in range(clouda.shape[1]):
        transformed_cloud[:, i] = pose.transformFrom(clouda[:, i].astype(float))

    ############################################################################
    #                              END OF YOUR CODE                            #
    ############################################################################
    return transformed_cloud


# TODO 2:
def transform_cloud_numpy(pose, clouda):
    """Transforms each point in a cloud
    given a gtsam.Pose3 transform.

    Args:
        pose (gtsam.Pose3): the transform used on each point in the cloud.
        clouda (a numpy array of shape (3, n)): the cloud that we want to transform

    Returns:
        a numpy array of shape (3, n), where each 3D point is transformed by the pose
    """

    transformed_cloud = None

    # TODO 2
    ############################################################################
    #                             START OF YOUR CODE                           #
    ############################################################################

    R = pose.rotation().matrix()
    t = pose.translation().reshape(3, 1)
    transformed_cloud = R @ clouda + t

    ############################################################################
    #                              END OF YOUR CODE                            #
    ############################################################################

    return transformed_cloud


# TODO: 3
def transform_map(transforms, clouds):
    """Use `transform_cloud_numpy` or GTSAM's `transformFrom` to transform
     each cloud in `clouds` by its pose given in `transforms`.

    Args:
        transforms (a list of gtsam.Pose3 transforms)
        clouds (a list of numpy arrays of shape (3, n))

    Returns:
        transformed clouds (a list of numpy arrays of shape (3, n))
    """
    cloud_map = []
    for i in range(1, len(clouds), 2):
        # TODO 3
        ########################################################################
        #                           START OF YOUR CODE                         #
        ########################################################################

        cloud_map.append(transform_cloud_numpy(transforms[i], clouds[i]))

        ########################################################################
        #                            END OF YOUR CODE                          #
        ########################################################################

    return cloud_map


# TODO 4:
def assign_closest_pairs_naive(clouda, cloudb):
    """Returns a rearranged version of cloudb,
    where index-wise corresponding points in
    clouda and rearranged cloudb are closest
    based on euclidean distance.

    Note: Don't modify clouda or cloudb here.

    Args:
        clouda (a numpy array of shape (3, n)): point cloud A
        cloudb (a numpy array of shape (3, m)): point cloud B

    Returns:
        a numpy array of shape (3, n), where each 3D point is a
        point from cloudb closest to the point at the same index
        in clouda
    """

    closest_points_in_cloudb = None

    # TODO 4
    ############################################################################
    #                             START OF YOUR CODE                           #
    ############################################################################

    # brute force: for each point of a, check its distance to every point of b
    closest_points_in_cloudb = np.zeros((cloudb.shape[0], clouda.shape[1]), dtype=cloudb.dtype)
    for i in range(clouda.shape[1]):
        dists = np.sum((cloudb - clouda[:, i:i + 1]) ** 2, axis=0)
        closest_points_in_cloudb[:, i] = cloudb[:, np.argmin(dists)]

    ############################################################################
    #                              END OF YOUR CODE                            #
    ############################################################################

    return closest_points_in_cloudb


# TODO 5:
def icp(clouda, cloudb, initial_transform=gtsam.Pose3(), max_iterations=25):
    """Runs ICP on two clouds by calling
    all five steps implemented above.
    Iterates until close enough or max
    iterations.

    Returns bTa, a gtsam.Pose3 object representing the transform from frame a to frame b (i.e. it maps points expressed in a into frame b)
    and a list of intermediate transformations of clouda to cloudb (see above for formatting)
    for visualization purposes.

    Args:
        clouda (a numpy array of shape (3, n)): point cloud A
        cloudb (a numpy array of shape (3, n)): point cloud B
        initial_transform (gtsam.Pose3):        the initial estimate of transform
                                                between  couda and cloudb (step 1 of icp)
        max_iterations (int):                   maximum iterations of ICP to run before breaking

    Returns:
        gtsam.Pose3, [series of clouds formatted for visualization]
    """
    cloudb_T_clouda = gtsam.Pose3()
    icp_series = []

    # TODO 5
    ############################################################################
    #                             START OF YOUR CODE                           #
    ############################################################################

    cloudb_T_clouda = initial_transform
    for _ in range(max_iterations):
        # Step 2: transform clouda with the current estimate
        transformed_clouda = transform_cloud_numpy(cloudb_T_clouda, clouda)
        icp_series.append([transformed_clouda, cloudb])
        # Step 3: correspondences
        rearranged_cloudb = helpers.assign_closest_pairs_KDTree(transformed_clouda, cloudb)
        # Step 4: estimate the transform from the original clouda to the matched points
        new_T = helpers.estimate_transform(clouda, rearranged_cloudb)
        # Step 5: stop when the estimate no longer changes
        converged = new_T.equals(cloudb_T_clouda, 1e-2)
        cloudb_T_clouda = new_T
        if converged:
            break

    ############################################################################
    #                              END OF YOUR CODE                            #
    ############################################################################

    return cloudb_T_clouda, icp_series


# TODO 6:
def construct_graph_and_initial_estimates(initial_pose, clouds, prior_noise, icp_noise):
    """Construct a factor graph and initial value estimates using transforms
    generated from aligning point clouds with icp.

    Returns a graph (gtsam.NonlinearFactorGraph) with prior factor on the first
    pose, and the between factors between pairs of clouds, along with our input
    initial_estimates (gtsam.Values) of initial estimates for our vehicle pose
    in world coordinates.

    Args:
        initial_pose (gtsam.Pose3):                the starting pose for the vehicle in world coordinates
        clouds (numpy array of shape (k, 3, n)):   the numpy array with all our point clouds
        prior_noise (gtsam.noiseModel):            noise representing uncertainty for prior factor
        icp_noise (gtsam.noiseModel):              noise representing uncertainty for between factors with icp

    Notes:
        - You can generate the prior factor with gtsam.PriorFactorPose3
        - You can generate relative pose constraint factors with gtsam.BetweenFactorPose3
        - You should use 0, 1, 2, 3 ... as the "names" for the variables representing poses of point clouds
        - For an input with 6 point clouds, your factor graph should contain 6 factors:
            prior factor on pose 0
            between factor on poses (0, 1)
            between factor on poses (1, 2)
            between factor on poses (2, 3)
            between factor on poses (3, 4)
            between factor on poses (4, 5)

    """
    graph = gtsam.NonlinearFactorGraph()
    initial_estimates = gtsam.Values()

    graph.add(gtsam.PriorFactorPose3(0, initial_pose, prior_noise))
    initial_estimates.insert(0, initial_pose)
    factor_pose = initial_pose

    # Add ICP Factors between each pair of clouds
    prev_T = gtsam.Pose3()
    for k in trange(len(clouds) - 1):

        # TODO 6
        ########################################################################
        #                           START OF YOUR CODE                         #
        ########################################################################

        # ICP gives the transform of points from cloud k into cloud k+1 (warm-started)
        T = icp(clouds[k], clouds[k + 1], prev_T)[0]
        prev_T = T
        # the relative vehicle pose (frame k+1 in frame k) is its inverse
        relative_pose = T.inverse()
        graph.add(gtsam.BetweenFactorPose3(k, k + 1, relative_pose, icp_noise))
        factor_pose = factor_pose.compose(relative_pose)
        initial_estimates.insert(k + 1, factor_pose)

        ########################################################################
        #                            END OF YOUR CODE                          #
        ########################################################################

    return graph, initial_estimates


# TODO 7:
def add_skip_connections(graph, clouds, icp_noise):
    """Add skip connections between every non-consecutive state.

    Args:
        graph (gtsam.NonlinearFactorGraph):        the initial factor graph
        clouds (numpy array of shape (k, 3, n)):   the numpy array with all our point clouds
        icp_noise (gtsam.noiseModel):              noise representing uncertainty for between factors with icp
    Returns:
        graph (gtsam.NonlinearFactorGraph): factor graph with skip connections

    Note: If your factor graph has 6 variables like in the previous docstring,
    adding skip connections should result in the following added constraints:
            between factor on poses (0, 2)
            between factor on poses (2, 4)
    """

    prev_T = gtsam.Pose3()
    for k in trange(0, len(clouds) - 2, 2):

        # TODO 7
        ########################################################################
        #                           START OF YOUR CODE                         #
        ########################################################################

        T = icp(clouds[k], clouds[k + 2], prev_T)[0]
        prev_T = T
        graph.add(gtsam.BetweenFactorPose3(k, k + 2, T.inverse(), icp_noise))

        ########################################################################
        #                            END OF YOUR CODE                          #
        ########################################################################

    return graph
