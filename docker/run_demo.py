"""Headless test of the authors' calibration code on a synthetic target.

Authors' code, unmodified: calib.py (rs_capture, read_N_and_Vp, calib_R,
calib_T), TOF_RANSAC.py, two_plane_fit.py, read_data_utils.py and
utils/rs_depth_eval.py. Ours: the scene and the fake devices in stand_ins/,
the "operator" that presses the keys, and the comparison with the reference.
"""
import argparse
import contextlib
import os
import re
import sys
import tempfile
import time
import traceback

import cv2
import matplotlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(HERE, "stand_ins")]

# read_data_utils.py forces the TkAgg window backend; there is no display here.
matplotlib.use("Agg")
matplotlib.use = lambda *args, **kwargs: None

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backend_bases import KeyEvent  # noqa: E402

import rig  # noqa: E402
import calib  # noqa: E402
from TOF_RANSAC import Plane  # noqa: E402
from two_plane_fit import two_planes_fitting  # noqa: E402
from utils import rs_depth_eval  # noqa: E402
from utils.distance_rectified_fov import distance_rectified_fov  # noqa: E402

MAX_ROT_DEG = 5.0
MAX_TRANS_MM = 30.0
MIN_SAVED = 0.8


def angle_deg(a, b):
    cos = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def rotation_error(rot):
    cos = (np.trace(rot.T @ rig.R_REF) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def install_operator(saved):
    """Replace the windows and the person who presses 'p' (save) and 'q' (quit)."""

    def press_save():
        fig = plt.gcf()
        fig.canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", fig.canvas, "p")
        )
        plt.close(fig)
        saved.append(rig.RIG.index // 2)
        time.sleep(1.1)  # files are named by the second

    plt.show = press_save
    cv2.namedWindow = lambda *args: None
    cv2.imshow = lambda *args: None
    cv2.destroyAllWindows = lambda *args: None
    cv2.waitKey = lambda *args: ord("q") if rig.RIG.finished() else -1
    # read_serial_data returns (distances, sigma, mask); rs_capture unpacks two.
    original = calib.read_serial_data
    calib.read_serial_data = lambda *args: original(*args)[:2]


def capture(out_dir, log):
    """Run the authors' interactive capture and return the folder it writes."""
    os.makedirs(os.path.join(out_dir, "calib"))
    previous = os.getcwd()
    os.chdir(out_dir)
    try:
        with contextlib.redirect_stdout(log):
            calib.rs_capture(save=True, contours_collection=True)
    except Exception:  # report a crash of the capture, then judge what was saved
        traceback.print_exc()
    finally:
        os.chdir(previous)
    (folder,) = os.listdir(os.path.join(out_dir, "calib"))
    return os.path.join(out_dir, "calib", folder)


def join_contours(path):
    """The writer spreads 'Contours' over four lines; the reader expects one."""
    with open(path, encoding="utf-8") as src:
        text = src.read()
    joined = path.replace(".txt", "_joined.txt")
    with open(joined, "w", encoding="utf-8") as dst:
        dst.write(re.sub(r"\]\n\s*\[", "] [", text))
    return joined


def solve(data, log):
    vpl, vps, n1, d1, n2, d2, n3, d3, line13, line23 = data
    with contextlib.redirect_stdout(log):
        rot = calib.calib_R(calib.cfg, vpl, vps, n1, n2)
        trans = calib.calib_T(calib.cfg, rot, n1, d1, n2, d2, n3, d3, line13, line23)
    return rot, trans


def exact_data(poses):
    """Error-free planes, vanishing points and lines in the authors' format."""
    out = [[] for _ in range(10)]
    for pose in poses:
        normals, dist = pose.true_planes()
        cam = pose.cam_from_world
        long_vp, short_vp = rig.K @ cam @ [0, -1, 0], rig.K @ cam @ [-1, 0, 0]
        corner, left, right = (
            cam @ (np.array(p, float) - pose.position)
            for p in ([0, 0, 0], [rig.BOARD_X, 0, 0], [0, rig.BOARD_Y, 0])
        )
        swap = [1, 0, 2]  # the authors' ToF normals are (row, column, depth)
        row = (
            long_vp / long_vp[2], short_vp / short_vp[2],
            normals[0][swap], dist[0], normals[1][swap], dist[1],
            cam @ [0, 0, -1], pose.position[2],
            np.cross(corner, left), np.cross(corner, right),
        )
        for column, value in zip(out, row):
            column.append(value)
    return [np.array(column) for column in out]


def depth_rms(folder, rot, trans, log):
    """The authors' depth comparison: mean over the poses of the RMS, in mm."""
    after, before, failed = [], [], 0
    for name in sorted(os.listdir(os.path.join(folder, "depth"))):
        paths = [os.path.join(folder, kind, name) for kind in ("depth", "ToF")]
        try:
            with contextlib.redirect_stdout(log):
                cal, raw, tof, _ = rs_depth_eval.depth_process(*paths, rot, trans)
                scores = rs_depth_eval.eval(cal, raw, tof)
        except RuntimeError:  # curve_fit did not converge; its result is unused
            failed += 1
            continue
        after.append(scores[1])
        before.append(scores[4])
    return np.mean(before), np.mean(after), len(after), failed


def inspect_entries(data):
    """Entries a person watching the plots would keep; the reference is not used."""
    keep = []
    k_inv = np.linalg.inv(rig.K)
    for i, (vpl, vps, n1, n2) in enumerate(zip(data[0], data[1], data[2], data[4])):
        walls = abs(angle_deg(n1, n2) - 90) <= 10
        lines = abs(angle_deg(k_inv @ vpl, k_inv @ vps) - 90) <= 10
        if walls and lines and n1[2] > 0 and n2[2] > 0:
            keep.append(i)
    return keep


def drop_files(folder, keep):
    for kind in ("depth", "ToF", "color"):
        names = sorted(os.listdir(os.path.join(folder, kind)))
        for i, name in enumerate(names):
            if i not in keep:
                os.remove(os.path.join(folder, kind, name))


def compare_fits(folder, poses, saved, log):
    """Angle between fitted and true wall normals for three fits in the repository."""
    errors = {"ToF_RANSAC": [], "two_planes_fitting": [], "fit_plane": []}
    names = sorted(os.listdir(os.path.join(folder, "ToF")))
    for name, index in zip(names, saved):
        zones = np.load(os.path.join(folder, "ToF", name))
        rising = np.gradient(zones, axis=1) > 0
        walls = [
            distance_rectified_fov(
                np.array([[i, j, zones[i, j]] for i, j in np.argwhere(mask)])
            )
            for mask in (rising, ~rising)
        ]
        with contextlib.redirect_stdout(log):
            fits = {
                "ToF_RANSAC": [Plane(np.zeros(3), 0).ToF_RANSAC(w) for w in walls],
                "two_planes_fitting": two_planes_fitting(*walls),
                "fit_plane": [Plane(np.zeros(3), 0).fit_plane(w) for w in walls],
            }
        truth = poses[index].true_planes()[0]
        for key, planes in fits.items():
            for plane, normal in zip(planes, truth):
                errors[key].append(angle_deg(plane.N[[1, 0, 2]], normal))
    return errors


def vanishing_lsq(lines):
    """Least-squares intersection of all lines (ours; find_infinity_point uses two)."""
    rows = np.array([np.cross([*a, 1], [*b, 1]) for a, b in lines])
    rows = rows / np.linalg.norm(rows[:, :2], axis=1)[:, None] @ rig.K
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    point = rig.K @ np.linalg.svd(rows)[2][-1]
    return point / point[2]


def plane_svd(points):
    """Total least-squares plane N.X = d with d > 0 (ours; Plane.fit_plane uses SLSQP)."""
    centre = points.mean(0)
    normal = np.linalg.svd(points - centre)[2][-1]
    normal = normal * np.sign(normal @ centre)
    return normal, normal @ centre


def wall_lines(box):
    """Lines from the top corner to its two neighbours, and whether the reader agrees."""
    ring = box[[0, 2, 1, 3]].astype(float)  # contours_detection stores vertices 0, 2, 1, 3
    top = ring[:, 1].argmin()
    ends = sorted([ring[top - 1], ring[(top + 1) % 4]], key=lambda p: p[0])
    same = ends[0][0] == ring[:, 0].min() and ends[1][0] == ring[:, 0].max()
    points = [np.linalg.inv(rig.K) @ [*p, 1] for p in (ring[top], *ends)]
    return np.cross(points[0], points[1]), np.cross(points[0], points[2]), same


def repaired_data(folder, data, boxes):
    """Our replacements on the saved frames, in the authors' data layout."""
    out = [list(column) for column in data]
    names = sorted(os.listdir(os.path.join(folder, "ToF")))
    images = sorted(os.listdir(os.path.join(folder, "color")))
    if len(names) != len(images):
        raise ValueError("colour and ToF files do not match")
    size = tuple(calib.chessboard_size)
    board = np.zeros((size[0] * size[1], 3), np.float32)
    board[:, :2] = np.mgrid[0:size[0], 0:size[1]].T.reshape(-1, 2) * rig.SQUARE
    good, agree = [], 0
    for i, (name, image) in enumerate(zip(names, images)):
        colour = cv2.imread(os.path.join(folder, "color", image))
        # sharpen as rs_capture does, so that the board is found in the same poses
        blurred = cv2.GaussianBlur(colour, (0, 0), 5)
        grey = cv2.cvtColor(cv2.addWeighted(colour, 1.5, blurred, -0.5, 0), cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(grey, size, None)
        if not found:
            continue
        good.append(i)
        stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(grey, corners, (3, 3), (-1, -1), stop).reshape(-1, 2)
        grid = corners.reshape(size[1], size[0], 2)
        out[0][i] = vanishing_lsq([(r[0], r[-1]) for r in grid])
        out[1][i] = vanishing_lsq([(c[0], c[-1]) for c in grid.swapaxes(0, 1)])
        out[8][i], out[9][i], same = wall_lines(boxes[i])
        agree += same
        _, rvec, tvec = cv2.solvePnP(board, corners, rig.K, None)
        out[6][i], out[7][i] = plane_svd((cv2.Rodrigues(rvec)[0] @ board.T + tvec).T)
        zones = np.load(os.path.join(folder, "ToF", name))
        rising = np.gradient(zones, axis=1) > 0
        for mask, slot in ((rising, 2), (~rising, 4)):
            pts = [[a, b, zones[a, b]] for a, b in np.argwhere(mask)]
            out[slot][i], out[slot + 1][i] = plane_svd(distance_rectified_fov(np.array(pts)))
    print(f"[demo] read_N_and_Vp uses the right board corners in {agree} of {len(good)} poses")
    return [np.array(column)[good] for column in out]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--poses", type=int, default=10)
    parser.add_argument("--noise", type=float, default=5.0, help="ToF noise, mm")
    parser.add_argument("--radial", action="store_true", help="ToF reports range, not depth")
    parser.add_argument("--close", action="store_true", help="only poses with squares >= 13 px")
    parser.add_argument("--inspect", action="store_true", help="drop visibly wrong fits")
    parser.add_argument("--repairs", action="store_true", help="also try our replacements")
    parser.add_argument("--compare-fits", action="store_true")
    args = parser.parse_args()

    out_dir = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="tof_calib_")
    out_dir = tempfile.mkdtemp(prefix=f"seed{args.seed}_noise{args.noise:g}_", dir=out_dir)
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)  # the authors' RANSAC uses the global generator
    poses = rig.sample_poses(args.poses, rng, 13.0 if args.close else 0.0)
    print(f"[demo] SYNTHETIC data (ours): {args.poses} poses, seed {args.seed}, "
          f"ToF noise {args.noise:g} mm, {'radial range' if args.radial else 'z-distance'}"
          f"{', close poses' if args.close else ''}{', inspected' if args.inspect else ''}")

    with open(os.path.join(out_dir, "authors_output.log"), "w", encoding="utf-8") as log:
        rot, trans = solve(exact_data(poses), log)
        for sign in (1, -1):
            gap = np.linalg.norm(sign * trans.ravel() - rig.T_REF)
            print(f"[demo] control, exact planes: rotation error {rotation_error(rot):.4f} deg, "
                  f"|{'+' if sign > 0 else '-'}t - T_ref| = {gap:.3f} mm")

        saved = []
        install_operator(saved)
        rig.RIG.load(poses, rng, args.noise, args.radial)
        start = time.time()
        folder = capture(out_dir, log)
        print(f"[demo] rs_capture: {len(saved)}/{args.poses} poses saved "
              f"in {time.time() - start:.0f} s: {saved}")
        if len(saved) < 3:
            print("[demo] RESULT: FAIL (calib_T needs three poses)")
            return 1

        entries = join_contours(os.path.join(folder, "plane_fitting.txt"))
        data = calib.read_N_and_Vp(entries)
        with open(entries, encoding="utf-8") as src:
            boxes = [np.array(re.findall(r"\d+", line), int).reshape(4, 2)
                     for line in src if line.startswith("Contours")]
        needed = MIN_SAVED * args.poses
        if args.inspect:
            keep = inspect_entries(data)
            print(f"[demo] inspection keeps {len(keep)} of {len(saved)} entries")
            data = [column[keep] for column in data]
            saved = [saved[i] for i in keep]
            boxes = [boxes[i] for i in keep]
            drop_files(folder, keep)
            needed = 8
            if len(saved) < 3:
                print("[demo] RESULT: FAIL (calib_T needs three poses)")
                return 1
        for label, normals, column in (("left", data[2], 0), ("right", data[4], 1)):
            errs = [angle_deg(n[[1, 0, 2]], poses[i].true_planes()[0][column])
                    for n, i in zip(normals, saved)]
            print(f"[demo] {label} wall normal error, deg: {np.round(errs, 1).tolist()}")
        for label, vps, axis in (("long", data[0], [0, -1, 0]), ("short", data[1], [-1, 0, 0])):
            errs = [angle_deg(np.linalg.inv(rig.K) @ v, poses[i].cam_from_world @ axis)
                    for v, i in zip(vps, saved)]
            print(f"[demo] {label} vanishing direction error, deg: {np.round(errs, 1).tolist()}")
        true_floor = [poses[i].cam_from_world @ [0, 0, -1] for i in saved]
        errs = [angle_deg(n, t) for n, t in zip(data[6], true_floor)]
        print(f"[demo] floor normal error, deg: {np.round(errs, 1).tolist()}")
        board = rig.SQUARE * np.stack(np.meshgrid(range(1, 8), range(1, 11), [0]), -1).reshape(-1, 3)
        errs = []
        for pose, normal in zip(poses, (p.cam_from_world @ [0, 0, -1] for p in poses)):
            fit = Plane(np.zeros(3), 0).fit_plane((board - pose.position) @ pose.cam_from_world.T)
            errs.append(angle_deg(fit.N, normal))
        print(f"[demo] control, Plane.fit_plane on exact floor points: {sum(e > 1 for e in errs)} of "
              f"{len(errs)} poses wrong by more than 1 deg")

        rot, trans = solve(data, log)
        rot_err = rotation_error(rot)
        trans_err = float(np.linalg.norm(-trans.ravel() - rig.T_REF))
        print(f"[demo] calib_R:\n{np.round(rot, 4)}")
        print(f"[demo] calib_T: t = {np.round(trans.ravel(), 1)} mm, reference {np.round(-rig.T_REF, 1)}")
        print(f"[demo] rotation error {rot_err:.2f} deg (limit {MAX_ROT_DEG:g}); identity guess: "
              f"{rotation_error(np.eye(3)):.2f} deg")
        print(f"[demo] translation error {trans_err:.1f} mm (limit {MAX_TRANS_MM:g}); zero guess: "
              f"{np.linalg.norm(rig.T_REF):.1f} mm")

        before, after, used, failed = depth_rms(folder, rot, trans, log)
        print(f"[demo] rs_depth_eval, {used} poses ({failed} not converged): RMS depth difference "
              f"{before:.2f} mm before, {after:.2f} mm after calibration")
        _, minus, _, _ = depth_rms(folder, rot, -trans, log)
        print(f"[demo] rs_depth_eval with the sign of t changed: {minus:.2f} mm after calibration")
        _, ideal, _, _ = depth_rms(folder, rig.R_REF, -rig.T_REF.reshape(3, 1), log)
        print(f"[demo] rs_depth_eval with the reference extrinsics: {ideal:.2f} mm, "
              f"sign changed: {depth_rms(folder, rig.R_REF, rig.T_REF.reshape(3, 1), log)[1]:.2f} mm")

        if args.repairs:
            fixed = repaired_data(folder, data, boxes)
            rot_fix, first = solve(fixed, log)
            count = len(fixed[0])
            order = [[(i + k) % count for k in range(3)] for i in range(count)]
            # calib_T reads only three poses, so take the median over groups of three
            groups = [solve([c[g] for c in fixed], log)[1].ravel() for g in order]
            print(f"[demo] with our replacements ({count} poses, not the authors' result): rotation "
                  f"error {rotation_error(rot_fix):.2f} deg, translation error "
                  f"{np.linalg.norm(-first.ravel() - rig.T_REF):.1f} mm (first 3 poses), "
                  f"{np.linalg.norm(-np.median(groups, axis=0) - rig.T_REF):.1f} mm (median of groups)")

        if args.compare_fits:
            for key, errs in compare_fits(folder, poses, saved, log).items():
                print(f"[demo] {key}: normal error median {np.median(errs):.2f}, "
                      f"max {max(errs):.2f} deg over {len(errs)} planes")

    checks = {
        "capture": len(saved) >= needed,
        "rotation": rot_err <= MAX_ROT_DEG,
        "translation": trans_err <= MAX_TRANS_MM,
        "depth_rms": bool(after < before),
    }
    print("[demo] checks: " + ", ".join(f"{k}={'ok' if v else 'NOT MET'}" for k, v in checks.items()))
    print(f"[demo] RESULT: {'PASS' if all(checks.values()) else 'FAIL'}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
