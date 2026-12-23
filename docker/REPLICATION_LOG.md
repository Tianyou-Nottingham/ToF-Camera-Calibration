---
venue: IROS
year: 2025
repo: Tianyou-Nottingham__ToF-Camera-Calibration
url: https://github.com/Tianyou-Nottingham/ToF-Camera-Calibration
commit: 327ddc3
paper: An Easy Method for Extrinsic Calibration of Camera and Time-of-Flight Sensor
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py, docker/stand_ins/ (rig.py, pyrealsense2.py, serial.py, direction_visualization.py)
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: synthetic (ours; the repository, its history and its links hold no recorded data)
demo: "the authors' capture loop, plane fits, calib_R, calib_T and depth evaluation run on a rendered three-plane target with known extrinsics"
run_command: docker build -t osrr/tianyou-nottingham__tof-camera-calibration:demo . && docker run --rm osrr/tianyou-nottingham__tof-camera-calibration:demo
result: partial
result_detail: "Synthetic data only, demo prints FAIL: with error-free planes and lines calib_R/calib_T recover the known pose exactly, but from rendered images and 5 mm ToF noise the rotation error is 15.7/37.6/19.1 deg and the translation error 234/391/152 mm (seeds 0/1/2; limits 5 deg, 30 mm; on a second computer 15.7/155.4/23.4 deg and 228/906/305 mm); with five small changes of ours it is 1.6/1.2/5.5 deg and 8/23/25 mm; the paper's 96.59 to 67.89 mm RMS could not be checked"
fixes: "missing module direction_visualization supplied; read_serial_data returns 3 values but rs_capture unpacks 2; 4-line Contours entry joined for the parser; TkAgg windows and key presses replaced; undeclared dependencies pinned"
image_size: 676 MB
build_minutes: 1
work_minutes: 46
date: "2026-12-23"
---

## Summary

The method calibrates a camera against an 8x8-zone ToF sensor with two white walls and a chessboard on the floor. It needs a
RealSense camera and a ToF sensor, and the authors published no recordings. We therefore rendered the target ourselves and fed
it to the authors' code through fake camera and serial modules. **All sensor data here are synthetic and ours; none of the
numbers are the paper's results.**

- The closed-form solution is correct: with error-free inputs, `calib_R` and `calib_T` return the known pose (0.0000 deg, 0.000 mm).
- The complete pipeline fails our criterion on all three seeds and on both computers.
- The largest causes are in single steps, not in the method. The most important is the plane fit `Plane.fit_plane`: with coordinates in
  millimetres its optimiser often stops far from the plane, also on exact points, and the result is used without a check.
- With five small changes together (floor fit, wall fit, vanishing point, corner window, all poses in `calib_T`) the rotation error is 1.2 to 5.5 deg and the
  translation error 5 to 25 mm in nine runs (limits 5 deg, 30 mm; one rotation is over). This is a test of ours, not the authors' result.

## Repository

- `calib.py`: capture loop, chessboard and outline detection, vanishing points, `calib_R`, `calib_T`.
- `TOF_RANSAC.py`, `two_plane_fit.py`: plane fits. `utils/rs_depth_eval.py`: RMS depth difference before and after calibration.
- `utils/angle_error.py`: holds plane-fit errors typed in by the authors. It prints means of 0.91, 0.61, 0.28 mm ("ours") and
  7.30, 11.31, 3.02 mm ("direct"). These are constants in the file, not something we reproduced.
- No requirements, tests or data. README mentions a LICENSE file that is not there.

Search for data: the 4 commits contain only Python files, README and `.pyc` files; there is one branch, no release, and the code
reads from the authors' `E:\` and `C:\` folders. The `ToF` repository named in the README returns 404. No other public repository
of the author is described as holding this data. The paper is closed access (OpenAlex) and we found no free copy, so only its abstract was used.

## Steps

1. Pass criterion written before the first run, for 10 random poses, seed 0, 5 mm ToF noise (the sigma in the authors' sample frame):
   (a) at least 8 of 10 poses saved; (b) rotation error at most 5 deg; (c) translation error at most 30 mm; (d) RMS depth difference
   smaller after calibration, using the authors' evaluation. It was not changed.
2. The code does not run as published, even with the hardware modules in place:
   - `ModuleNotFoundError: No module named 'direction_visualization'` (`TOF_RANSAC.py:19`, `two_plane_fit.py:6`). The one function
     used, `refine_by_time`, also exists in `read_data_utils.py`; our module re-exports it.
   - `ValueError: too many values to unpack (expected 2)` in `rs_capture` (`calib.py:246`): `read_serial_data` returns three values
     (`read_data_utils.py:75`). The demo drops the third.
   - The `Contours` entry is written over four lines (`calib.py:375`), but `read_N_and_Vp` parses one line. The demo joins them.
3. Wrote the stand-ins. The reference pose is the authors' own calibration from `utils/rs_depth_eval.py`, with ToF origin
   `T = -t` as `calib_T` implies. The thin dark line around the board is our guess at the target: `contours_detection` needs
   a nested outline (`calib.py:81`).
4. First run: FAIL. Three identical runs of seed 0 gave the same numbers.
5. Looked for the cause, first in our stand-ins (see Findings). Then added two options that do not change the default result:
   - `--close --inspect`: 30 favourable poses (larger squares, unambiguous board ends), keeping only entries where walls and lines look
     perpendicular, as a person at the screen might. Defined after the first failure, before any result of its own. The planned limit of
     20 px per square was not reachable with this pose and became 13 px.
   - `--repairs`: our own corner refinement, vanishing point, wall fit, floor fit and board-end choice, passed to the authors' `calib_R` and
    `calib_T`. Corrected on 2026-12-23: the first version still used `Plane.fit_plane` for the floor, and its translation errors (11 to 552 mm)
    came from that. It also lost poses, because it looked for the board in the unsharpened image.
6. Repeated all runs on a second computer and tested each suspected cause alone (see Findings and the reviewer note).

## Result

Default run (seed 0, first computer; the line about our replacements is not shown):

```
[demo] control, exact planes: rotation error 0.0000 deg, |-t - T_ref| = 0.000 mm
[demo] rs_capture: 7/10 poses saved in 48 s: [2, 3, 4, 5, 7, 8, 9]
[demo] rotation error 15.69 deg (limit 5); identity guess: 19.20 deg
[demo] translation error 234.1 mm (limit 30); zero guess: 149.9 mm
[demo] rs_depth_eval, 7 poses (0 not converged): RMS depth difference 105.93 mm before, 349.42 mm after calibration
[demo] checks: capture=NOT MET, rotation=NOT MET, translation=NOT MET, depth_rms=NOT MET
[demo] RESULT: FAIL
```

All runs, authors' code on synthetic data. The first number is from the first computer, the second from another one with the same image and seeds.
The paper gives only one comparable quantity in its abstract: RMS 96.59 mm before and 67.89 mm after, on real data.

| Scenario | Poses used | Rotation error (deg) | Translation error (mm) | RMS before; after (mm) | With our replacements* |
| --- | --- | --- | --- | --- | --- |
| Primary, seed 0 | 7 of 10 | 15.69 / 15.69 | 234.1 / 227.9 | 105.93; 349.42 / 342.78 | 2.24 deg, 5.6 mm |
| Primary, seed 1 | 8 of 10 | 37.55 / 155.43 | 391.2 / 906.4 | 104.98; 107.29 / undefined | 2.04 deg, 20.7 mm |
| Primary, seed 2 | 6 of 10 | 19.14 / 23.39 | 152.1 / 304.5 | 107.05; 355.12 / 467.57 | 3.51 deg, 19.9 mm |
| Primary, no ToF noise, seed 0 | 7 of 10 | 140.56 / 140.56 | 224.0 / 227.8 | 106.00; undefined | 2.05 deg, 13.9 mm |
| Primary, radial range instead of depth, seed 0 | 7 of 10 | 136.61 / 136.61 | 377.1 / 319.3 | 98.30; undefined | 5.02 deg, 73.6 mm |
| Favourable, seed 0 | 7 of 30 | 8.83 / 8.83 | 76.9 / 110.6 | 141.91; 183.55 / 225.27 | 3.33 deg, 8.1 mm |
| Favourable, seed 1 | 6 of 30 | 6.02 / 6.02 | 137.6 / 74.4 | 134.51; 297.11 / 231.00 | 4.08 deg, 15.3 mm |
| Favourable, no ToF noise, seed 0 | 25 of 30 | 2.26 / 2.26 | 88.8 / 93.3 | 135.63; 107.71 / 105.91 | 2.31 deg, 5.7 mm |

\* Second computer, first three poses, as `calib_T` uses. "Undefined": at least one pose had no zone left to compare.
Guessing "no rotation, no offset" gives 19.20 deg and 149.9 mm. No run of the authors' code passes all four checks.
The same seed can give very different results on the two computers (seed 1). Small numerical differences are amplified by the steps below; we did not trace where
they start.

The replacements of the last column are not always inside the limits (see the next table); the five changes under Findings are better.

With large squares only (at least 13 px, `--close`, 10 poses, no inspection; second computer, run after the first tests) the authors' code does better, and with seed 0 it meets our
limits for rotation and translation. The demo still prints FAIL in all six runs.

| Large squares | Authors' code | Only the wall fit changed (most inliers) | Five changes | `--repairs` |
| --- | --- | --- | --- | --- |
| Seed 0 | 2.56 deg, 26.8 mm | 2.74 deg, 112.6 mm | 3.28 deg, 13.8 mm | 3.06 deg, 41.1 mm |
| Seed 1 | 16.17 deg, 84.7 mm | 2.50 deg, 11.9 mm | 3.10 deg, 8.5 mm | 5.14 deg, 32.5 mm |
| Seed 2 | 15.29 deg, 100.1 mm | 1.73 deg, 58.6 mm | 2.63 deg, 5.4 mm | 10.56 deg, 73.5 mm |
| Seed 3 | 4.69 deg, 269.1 mm | 3.39 deg, 130.8 mm | 2.92 deg, 20.1 mm | 7.49 deg, 42.3 mm |
| Seed 4 | 126.55 deg, 409.8 mm | 4.02 deg, 40.5 mm | 3.84 deg, 9.1 mm | 5.71 deg, 25.5 mm |
| Seed 5 | 4.87 deg, 94.4 mm | 2.74 deg, 198.0 mm | 2.50 deg, 13.4 mm | 4.36 deg, 510.2 mm |

### Findings in the authors' code

Each point was tested alone, with the other steps and the random numbers of the capture unchanged. "Exact" means points computed from the known scene.

- **Plane fit** (`TOF_RANSAC.py`, `fit_plane`): the SLSQP optimiser starts from (0, 0, 1, 0.5) with coordinates in mm and usually stops with
  "Positive directional derivative for linesearch"; `soln.success` is not checked. On exact chessboard points it is wrong by more than 1 deg in 23 of 30
  poses (17 of 30 with SciPy 1.16.3; 23 with 1.10.1, 1.13.1 and 1.15.3), by 40 to 144 deg and 145 to 407 mm. In metres it is right in 20 of 20
  poses (at most 0.11 deg), and an SVD fit is always exact. In the demo the floor normal is wrong by 36 to 69 deg in 6 of 7 poses (seed 0), 5 of 8 (seed 1)
  and 5 of 6 (seed 2). With exact walls, vanishing points and lines and only this floor fit, the translation error is 170 / 325 / 194 mm.
  Five wall points, as in RANSAC, are less affected (5 of 200 fits wrong). A bad fit can be seen in the `error` value of `Plane3c` in `plane_fitting.txt` (18 to 186 mm here).
- **Vanishing point** (`calib.py:156-158`): the test for "point lies on line" uses the norm of a cross product, which is zero for parallel vectors; a point
  lies on a line when the dot product is zero. In our check it chose two adjacent lines in 60 of 60 cases, the worst-conditioned pair. With the dot
  product of unit vectors as the only change, the median error of the vanishing directions goes from 8.5 / 7.4 / 8.7 to 1.2 / 2.9 / 0.4 deg (seeds 0/1/2). A plain
  dot product without normalisation is not enough: seed 0 then gives 159 deg of rotation error.
- **Corner refinement** (`calib.py:52`): OpenCV takes the window as half sizes, so the board size (10, 7) means 21 x 15 px and can reach neighbouring
  corners. This matters only for small squares: when the smallest square is below about 11 px, 21 of 23 images had a corner off by more than 2 px;
  from 11 to 12 px 2 of 19, above 12 px none of 17. A window of (3, 3) had no such error in our three seeds.
- **Wall fit** (`TOF_RANSAC.py:218`): RANSAC keeps the plane with the smallest inlier error, also when it has very few inliers. With "most inliers" as the only
  change, the median normal error goes from 27.5 / 7.8 / 8.2 to 2.7 / 2.8 / 3.4 deg. With large squares this change alone brings the rotation error under
  5 deg in six of six seeds (table above). Without sensor noise the median is similar
  (3.3 against 2.0 deg) but the maximum is 52 against 6 deg. A fit to all points of the wall is as good here
  (2.6 / 2.7 / 2.4 deg), but worse with large squares, probably because some zones are assigned to the wrong wall.
- **No single change is enough** in the primary scenario: rotation and translation error, authors' code otherwise:

  | Change | Seed 0 | Seed 1 | Seed 2 |
  | --- | --- | --- | --- |
  | none | 15.7 deg, 228 mm | 155.4 deg, 906 mm | 23.4 deg, 305 mm |
  | vanishing point, unit dot product | 12.0 deg, 157 mm | 9.3 deg, 237 mm | 9.2 deg, 186 mm |
  | vanishing point, least squares | 179.5 deg, 649 mm | 14.5 deg, 277 mm | 9.3 deg, 176 mm |
  | corner window (3, 3) | 6.1 deg, 181 mm | 11.1 deg, 208 mm | 8.0 deg, 201 mm |
  | wall fit, most inliers | 19.6 deg, 140 mm | 8.9 deg, 234 mm | 17.7 deg, 114 mm |
  | floor fit, SVD | 15.7 deg, 222 mm | 155.4 deg, 875 mm | 23.4 deg, 327 mm |
  | dot product, window, most inliers | 1.6 deg, 144 mm | 1.2 deg, 250 mm | 5.5 deg, 92 mm |
  | the same, floor by SVD | 1.6 deg, 16 mm | 1.2 deg, 18 mm | 5.5 deg, 203 mm |
  | the same, and all poses in `calib_T` (the five changes) | 1.6 deg, 8 mm | 1.2 deg, 23 mm | 5.5 deg, 25 mm |

- **ToF coordinates** (`distance_rectified_fov.py`): x and y are multiplied by cos(alpha), but z is not (it is commented out). For a sensor that reports
  perpendicular distance none should be, for one that reports range all three. In our data (perpendicular, no noise) this adds about 1.5 deg to the wall
  normals (median 2.0 deg, 0.5 deg without the factor). It is a small effect, and we do not know what the authors' sensor reports.
- **Two-plane fit**: `two_planes_fitting` is never called (its only call is commented out). With its defaults on our data the median normal error is
  18 to 97 deg, in mm and in metres, so its fixed starting point probably does not suit our poses. Whether it is the "tailored two-plane fitting algorithm" of the abstract
  is not confirmed.
- **Translation** (`calib.py:725`): the loop runs over `len(N1)` after a transpose, which is always 3, so only the first three poses count. Confirmed: 3, 4, 6 and
  10 poses give the same t, also with random values in poses 4 to 10. Using all poses does not help by itself, but with the
  other changes it avoids large errors when the first three poses are unfavourable (203 against 25 mm, primary seed 2).
- **Board ends** (`calib.py:639-640`): the leftmost and rightmost board corners are taken as the wall ends. That held in 3 of 7, 6 of 8 and 5 of 6 poses. Its effect here is
  small (seed 0: 227 instead of 228 mm), and it is correct when the board is seen from a suitable side.
- **Outliers** (`obstacle_avoidance.py:96`): the result of `np.delete` is discarded, so nothing is removed.
- **Direction of the transform**: `calib_R` and `calib_T` give X_cam = R X_tof - t. `rs_depth_eval` computes R (X_cam - t), which is not the inverse. With the exact output of
  `calib_R` and `calib_T` the RMS rises on our data (99.5 to 160.8 mm, seed 0); with -t it falls to 58.9 mm. This also holds for a rig built with the opposite reading of the
  authors' typed numbers (151.1 to 300.0 mm, and 71.1 mm with -t). So a step between the two scripts may be missing in the release, or our hand-over of (R, t) is not theirs,
  and check (d) could not reward even a perfect calibration. The other three checks do not depend on it.
- **"Before" crop** (`rs_depth_eval.py:105,112`): the calibrated image is cropped to columns 80-559, but the uncalibrated one is read from columns 0-479, so the two RMS values
  are not over the same image area. On our data the "before" value is 99.5 / 102.3 / 94.5 mm with columns 0-479 and 118.4 / 121.9 / 108.6 mm with the centre.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Tianyou-Nottingham__ToF-Camera-Calibration.git
cd Tianyou-Nottingham__ToF-Camera-Calibration
docker build -t osrr/tianyou-nottingham__tof-camera-calibration:demo .
docker run --rm osrr/tianyou-nottingham__tof-camera-calibration:demo
# other rows of the table: --seed N, --noise 0, --radial, --close --inspect --poses 30 (add --repairs for the last column)
docker run --rm osrr/tianyou-nottingham__tof-camera-calibration:demo \
  python docker/run_demo.py --close --inspect --poses 30 --repairs
```

CPU only. The default run takes about 2 minutes and the 30-pose runs about 4 (2 CPUs, machine load 5 to 7). The exit code is 1 on FAIL.

## Limitations / notes

- The authors' poses, target details and operator choices are unknown. With their real recordings the code may do better than here;
  this test does not say that the paper is wrong.
- The published code may differ from the version used for the paper: `calib.py` has a hand-typed R that overrides `calib_R` in a comment.
- Ours: scene, noise, fake devices, key presses, inspection rule, repairs and error measures. Authors': everything imported from
  `calib.py`, `TOF_RANSAC.py`, `two_plane_fit.py`, `read_data_utils.py` and `utils/`, unmodified.
- The reference pose uses the numbers typed in `rs_depth_eval.py` with the convention of `calib_T`. With the opposite reading the ToF sensor would always see the
  floor (at least 15 % of its rays) when the whole board is in the image, so it does not suit this target.
- The single-change tests, the adjacent-line count and the counts of corner errors come from separate check scripts that are not in the image.
- `capture_RGB_ToF.py`, `plot.py` and `obstacle_avoidance.py`'s live loop need the hardware and were not run.

## Reviewer note (2026-12-23)

- Second check on another computer, from a fresh clone of the pull-request branch: seeds 0, 1 and 2 again end with `RESULT: FAIL`, with 15.69 / 155.43 / 23.39 deg and
  227.9 / 906.4 / 304.5 mm. Seed 0 was run twice with the same numbers. The exact control gives 0.0000 deg and 0.000 mm again.
- Corrected in this log: the first version blamed the wall fit and the vanishing point for all of the error and missed the plane fit of the floor, which limits the
  translation once the other steps are corrected. The "repairs" column had the same fault (it reused `fit_plane`) and is replaced. The remark on the corner window now has its condition, and the remark on the
  sign of t is now a question on the direction of the transform.
- Confirmed with small tests: only three poses are used by `calib_T`; the missing module; three return values against two; a four-line `Contours` entry is read as one point, so both lines
  become (0, 0, 0).
