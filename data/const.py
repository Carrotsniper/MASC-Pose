H36M_JOINT_NAMES = [
    'Pelvis', 'Right hip', 'Right knee', 'Right ankle', 'Left hip', 'Left knee', 'Left ankle', 'Spine', 'Thorax',
    'Neck', 'Head', 'Left shoulder', 'Left elbow', 'Left wrist', 'Right shoulder', 'Right elbow', 'Right wrist',
]
# Joints on either side of the body, in matching order
H36M_RIGHT_JOINTS = [1, 2, 3, 14, 15, 16]
H36M_LEFT_JOINTS = [4, 5, 6, 11, 12, 13]

MPI_ROOT_JOINT = 14
MPI_RIGHT_JOINTS = [2, 3, 4, 8, 9, 10]
MPI_LEFT_JOINTS = [5, 6, 7, 11, 12, 13]


def mpi_test_resolution(sequence):
    """Image width and height of an MPI-INF-3DHP test sequence."""
    return (1920, 1080) if sequence in ('TS5', 'TS6') else (2048, 2048)
