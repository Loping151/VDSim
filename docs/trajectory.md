# Instrument trajectory

The simulation is driven by the motion of the instrument-tissue contact point: the particles in a
small region around the initial contact point follow the tracked trajectory (boundary condition
`"type": "track"` in the config). The trajectory is a `(T, 3)` array with one 3D point per video
frame, in the coordinates of the reconstructed scene.

`simulation/assets/pulling_traj.npy` is the trajectory used for the `pulling_soft_tissues` clip
(63 frames).

## Estimating a trajectory

Any point tracker can be used. We used [DOT](https://github.com/16lemoing/dot); it is not required.

1. **2D track.** Pick the contact point of the instrument on the tissue and track it through the
   video, giving pixel coordinates `(u_t, v_t)` for every frame.
2. **Lift to 3D.** Read the depth `d_t` at `(u_t, v_t)` from the depth rendered by the reconstructed
   model (`reconstruction/output/<scene>/point_cloud/iteration_5000/depth_rendered/`, 8-bit PNG, written
   at the checkpoint iteration), and back-project with the camera focal length `f` (569.47 for
   EndoNeRF) and the image centre `(W/2, H/2)`:

   ```
   x_t = (u_t - W/2) * d_t / f
   y_t = (v_t - H/2) * d_t / f
   z_t = d_t
   ```

   Save the points as a `(T, 3)` `.npy` file.
3. **Normalize.** Convert the trajectory to the simulation domain of the thickened model:

   ```bash
   cd simulation
   python -m preprocess.transform_traj --model <model_dir> --traj traj.npy --output traj_transformed.npy
   ```

   and set `"traj"` of the `track` boundary condition in the config to the output file.

## Config entries

```python
{
    "type": "track",
    "traj": "assets/pulling_traj_transformed.npy",
    "traj_interval": 4e-2,      # duration of one video frame (25 fps)
    "scale": 1.1,               # scaling of the prescribed velocity
    "size": [0.03, 0.01, 0.1],  # half size of the contact region around the first point
}
```

The size of the contact region is set according to the direction of the instrument. The `cuboid`
boundary conditions with zero velocity fix the borders of the tissue; their coordinates are in the
normalized simulation domain `[0, 2]^3` and can be read from the thickened point cloud after
`transform_traj`'s normalization.

To simulate a new operation, use a new trajectory (for example a manually designed one) and load the
estimated parameters with `--load_param`.
