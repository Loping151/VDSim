# EndoNeRF "pulling_soft_tissues", used for the experiments in the paper.
# Coordinates (traj, cuboids) are in the normalized simulation domain [0, 2]^3 of the
# thickened model; see docs/trajectory.md for converting a tracked trajectory.
config = {
    "opacity_threshold": 0.1,
    "rotation_degree": [0.0],
    "rotation_axis": [0],
    # 10,000 simulation steps per second of video (25 fps)
    "substep_dt": 1e-4,
    "frame_dt": 4e-2,
    "frame_num": 200,
    # "latex" selects the visco-elastic model (elastic FCR + viscous stress); initial values of the per-particle parameters
    "material": "latex",
    "E": 5e4,
    "nu": 0.4,
    "eta": 5e3,
    "gamma": 1e-2,
    "density": 5e4,
    "g": [0, 0, 0],
    "n_grid": 100,
    "boundary_conditions": [
        {
            # instrument-tissue contact region B^0 driven by the tracked trajectory
            "type": "track",
            "traj": "assets/pulling_traj_transformed.npy",
            "traj_interval": 4e-2,
            "scale": 1.1,
            "size": [0.03, 0.01, 0.1],
        },
        # fixed boundaries: back, bottom, left and right of the tissue
        {
            "type": "cuboid",
            "point": [1, 1, 1.5],
            "size": [2, 2, 0.15],
            "velocity": [0, 0, 0],
            "start_time": 0,
            "end_time": 1e5,
        },
        {
            "type": "cuboid",
            "point": [0.9626988, 1.3591216, 1.1250691],
            "size": [2, 0.1, 2],
            "velocity": [0, 0, 0],
            "start_time": 0,
            "end_time": 1e5,
        },
        {
            "type": "cuboid",
            "point": [0.50326204, 0.9822876, 1.0453526],
            "size": [0.1, 2, 2],
            "velocity": [0, 0, 0],
            "start_time": 0,
            "end_time": 1e5,
        },
        {
            "type": "cuboid",
            "point": [1.4895421, 1.0265651, 1.1966323],
            "size": [0.1, 2, 2],
            "velocity": [0, 0, 0],
            "start_time": 0,
            "end_time": 1e5,
        },
    ],
}
