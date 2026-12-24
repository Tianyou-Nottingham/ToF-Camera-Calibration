"""Synthetic camera + ToF rig looking at the three-plane target (stand-in, not the authors' code).

World frame: origin at the corner of the three planes, z up. The right wall is
the plane x=0, the left wall y=0 and the floor z=0. The chessboard lies on the
floor and starts at the corner, with its long lines along the right wall.
Units are millimetres.
"""
import numpy as np

K = np.array([[378.282, 0, 323.395], [0, 378.282, 236.58], [0, 0, 1]])
WIDTH, HEIGHT = 640, 480

# Reference extrinsics: the authors' own calibration, from utils/rs_depth_eval.py.
_R = np.array(
    [
        [0.9812677, -0.04414566, -0.18752294],
        [-0.00818207, 0.96296267, -0.26951058],
        [0.19247532, 0.26599635, 0.94456296],
    ]
)
_U, _, _VT = np.linalg.svd(_R)
R_REF = _U @ _VT
# Points map as X_cam = R_REF @ X_tof + T_REF. calib_T solves for t = -T.
T_REF = -np.array([45.50863735, 39.29209392, -137.2972859])

SQUARE = 15.0  # mm, as in calib.py
FRAME = 3.0  # dark line around the board
MARGIN = 5.0  # white margin between the line and the squares
BOARD_Y = 11 * SQUARE + 2 * (FRAME + MARGIN)  # 10 inner corners, along the right wall
BOARD_X = 8 * SQUARE + 2 * (FRAME + MARGIN)  # 7 inner corners, along the left wall
SHADE = np.array([225.0, 205.0, 235.0])  # right wall, left wall, floor

HALF_FOV = np.tan(np.radians(22.5))


def cast(origin, directions):
    """Return the ray parameter and the index of the plane hit first."""
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.where(directions < 0, -origin / directions, np.inf)
    plane = dist.argmin(axis=-1)
    return np.take_along_axis(dist, plane[..., None], -1)[..., 0], plane


def tof_rays(sub):
    """Rays of sub x sub samples in each zone; shape (8, 8, sub*sub, 3)."""
    n = 8 * sub
    grid = ((np.arange(n) + 0.5) / n * 2 - 1) * HALF_FOV
    x, y = np.meshgrid(grid, grid)
    rays = np.stack([x, y, np.ones_like(x)], -1)
    return rays.reshape(8, sub, 8, sub, 3).swapaxes(1, 2).reshape(8, 8, sub * sub, 3)


class Pose:
    """One placement of the rig in front of the target."""

    def __init__(self, position, target):
        fwd = target - position
        fwd = fwd / np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1])
        right = right / np.linalg.norm(right)
        self.position = position
        self.cam_from_world = np.array([right, np.cross(fwd, right), fwd])
        self.tof_position = position + self.cam_from_world.T @ T_REF

    def square_px(self):
        """Smallest distance in the image between neighbouring inner corners."""
        x, y = np.meshgrid(np.arange(1, 8), np.arange(1, 11), indexing="ij")
        pts = np.stack([x, y, np.zeros_like(x)], -1) * SQUARE + [FRAME + MARGIN, FRAME + MARGIN, 0]
        pix = (pts - self.position) @ self.cam_from_world.T @ K.T
        pix = pix[..., :2] / pix[..., 2:]
        return min(np.linalg.norm(np.diff(pix, axis=a), axis=-1).min() for a in (0, 1))

    def favourable(self, min_px):
        """Large squares, and the wall ends of the board are its left and right extremes."""
        ends = np.array([[BOARD_X, 0, 0], [0, BOARD_Y, 0], [BOARD_X, BOARD_Y, 0]])
        pix = (ends - self.position) @ self.cam_from_world.T @ K.T
        u = pix[:, 0] / pix[:, 2]
        return u[0] < u[2] < u[1] and self.square_px() >= min_px

    def usable(self):
        """Board inside the image, and the ToF sensor sees only the two walls."""
        corners = np.array(
            [[0, 0, 0], [BOARD_X, 0, 0], [0, BOARD_Y, 0], [BOARD_X, BOARD_Y, 0]]
        )
        cam = (corners - self.position) @ self.cam_from_world.T
        if cam[:, 2].min() < 30 or self.tof_position.min() < 30:
            return False
        pix = cam @ K.T
        pix = pix[:, :2] / pix[:, 2:]
        inside = (pix > 12).all() and (pix < [WIDTH - 12, HEIGHT - 12]).all()
        if not inside or pix[:, 1].argmin() != 0:
            return False
        _, plane = cast(self.tof_position, tof_rays(4) @ R_REF.T @ self.cam_from_world)
        return bool((plane < 2).all() and 0.3 < plane.mean() < 0.7)

    def true_planes(self):
        """Normals of left and right wall in the ToF frame, with N.X = d, d > 0."""
        world = np.array([[0.0, -1, 0], [-1.0, 0, 0]])
        dist = np.array([self.tof_position[1], self.tof_position[0]])
        return world @ self.cam_from_world.T @ R_REF, dist

    def tof(self, rng, noise, radial=False):
        """8x8 distances in mm (row 0 at the top), averaged over each zone."""
        rays = tof_rays(8)
        dist, _ = cast(self.tof_position, rays @ R_REF.T @ self.cam_from_world)
        if radial:
            dist = dist * np.linalg.norm(rays, axis=-1)
        zone = dist.mean(-1) + rng.normal(0, noise, (8, 8))
        return np.rint(zone).astype(int)

    def camera(self, rng, oversample=3):
        """Colour image (BGR) and depth image (mm, uint16)."""
        u = (np.arange(WIDTH * oversample) + 0.5) / oversample - 0.5
        v = (np.arange(HEIGHT * oversample) + 0.5) / oversample - 0.5
        uu, vv = np.meshgrid(u, v)
        rays = np.stack(
            [(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1
        )
        dirs = rays @ self.cam_from_world
        depth, plane = cast(self.position, dirs)
        hit = self.position + dirs * depth[..., None]
        grey = SHADE[plane]
        x, y = hit[..., 0], hit[..., 1]
        board = (plane == 2) & (x < BOARD_X) & (y < BOARD_Y)
        edge = np.minimum.reduce([x, y, BOARD_X - x, BOARD_Y - y])
        ix = np.floor((x - FRAME - MARGIN) / SQUARE)
        iy = np.floor((y - FRAME - MARGIN) / SQUARE)
        dark = (ix >= 0) & (ix < 8) & (iy >= 0) & (iy < 11) & ((ix + iy) % 2 == 0)
        grey = np.where(board & (dark | (edge < FRAME)), 25.0, grey)
        shape = (HEIGHT, oversample, WIDTH, oversample)
        grey = grey.reshape(shape).mean((1, 3)) + rng.normal(0, 2, (HEIGHT, WIDTH))
        mid = oversample // 2
        depth = depth[mid::oversample, mid::oversample]
        depth = depth + rng.normal(0, 1, depth.shape)
        colour = np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[..., None], 3, -1)
        return colour, np.clip(depth, 0, 65535).astype(np.uint16)


def sample_poses(count, rng, min_square_px=0.0):
    poses = []
    nearest = [60, 60, 60] if min_square_px else [100, 100, 80]
    while len(poses) < count:
        pose = Pose(
            rng.uniform(nearest, [450, 450, 450]),
            rng.uniform([0, 0, -50], [150, 150, 200]),
        )
        if pose.usable() and (not min_square_px or pose.favourable(min_square_px)):
            poses.append(pose)
    return poses


class Rig:
    """Feeds the fake camera and the fake serial port with the same poses.

    Each pose gives two frames: first a blank image (the operator is still
    placing the rig), then the target. rs_capture averages two ToF frames, so
    both belong to the same pose.
    """

    def __init__(self):
        self.frames = []
        self.index = -1

    def load(self, poses, rng, noise, radial=False):
        blank = np.full((HEIGHT, WIDTH, 3), 200, np.uint8)
        self.frames = []
        self.index = -1
        for pose in poses:
            colour, depth = pose.camera(rng)
            self.frames.append((blank, depth, pose.tof(rng, noise, radial)))
            self.frames.append((colour, depth, pose.tof(rng, noise, radial)))

    def advance(self):
        self.index += 1
        return self.frames[self.index]

    def finished(self):
        return self.index >= len(self.frames) - 1


RIG = Rig()
