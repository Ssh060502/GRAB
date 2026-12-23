"""Optional offline refinement of right Sharpa finger references (simulation only).

Uses the collision meshes of the single-arm CRX URDF. Units in the distance
solver are mm. Requires numpy, scipy, trimesh, python-fcl, osqp>=1 and h5py.
"""
from itertools import combinations
import xml.etree.ElementTree as ET
import numpy as np
from scipy import sparse as sp
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import osqp
import fcl
import trimesh

from crx_sharpa_geometry import FINGERS


def convex(vertices):
    h = ConvexHull(vertices)
    v = vertices[h.vertices].copy()
    h = ConvexHull(v)
    faces = h.simplices.copy()
    a, b, c = v[faces.T]
    inward = (np.cross(b-a, c-a)*h.equations[:, :3]).sum(1) < 0
    faces[inward] = faces[inward, ::-1]
    ids = np.column_stack([np.full(len(faces), 3), faces]).astype(np.int32)
    return fcl.Convex(v, len(faces), ids.ravel())


class Hand:
    def __init__(self, model):
        if model.side != "right":
            raise ValueError("Expected right-hand URDF")
        self.model = model
        self.links, shapes, fingers = [], [], []
        for link in ET.parse(model.path).findall("link"):
            name = link.get("name")
            finger = name.split("_")[1] if name.startswith("right_") else None
            if finger not in FINGERS:
                continue
            for collision in link.findall("collision"):
                mesh = collision.find("geometry/mesh")
                if mesh is None:
                    raise ValueError(f"Expected mesh collision on {name}")
                v = trimesh.load_mesh(model.path.parent / mesh.get("filename")).vertices
                v = np.asarray(v)*np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
                origin = collision.find("origin")
                if origin is not None:
                    angles = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    v = Rotation.from_euler("xyz", angles).apply(v)
                    v += np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                shapes.append(convex(v*1000))
                fingers.append(finger)
                self.links.append(name)
        if set(fingers) != set(FINGERS):
            raise ValueError("Missing finger collision shapes")
        self.objects = [fcl.CollisionObject(s) for s in shapes]
        self.pairs = [(i, j) for i, j in combinations(range(len(shapes)), 2)
                      if fingers[i] != fingers[j]]
        self.request = fcl.DistanceRequest(enable_nearest_points=True)
        self.active = [model.hand_names.index("right_"+f+"_MCP_AA") for f in FINGERS[1:]]
        self.active.append(model.hand_names.index("right_pinky_CMC"))
        self.joints = [model.by_name[model.hand_names[i]] for i in self.active]
        ancestors = {model.root: set()}
        for joint in model.joints:
            ancestors[joint["child"]] = ancestors[joint["parent"]] | {joint["name"]}
        self.mask = np.array([[j["name"] in ancestors[b] for j in self.joints]
                              for b in self.links], float)

    def constraints(self, q, cutoff=5.):
        """Distance Jacobians for near pairs, evaluated from a separated pose."""
        fk = self.model.fk(dict(zip(self.model.hand_names, q)))
        for obj, b in zip(self.objects, self.links):
            obj.setTransform(fcl.Transform(fk[b][:3, :3], 1000*fk[b][:3, 3]))
        axes = np.array([fk[j["child"]][:3, :3] @ j["axis"] for j in self.joints])
        pivots = np.array([fk[j["child"]][:3, 3]*1000 for j in self.joints])
        for i, j in self.pairs:
            res = fcl.DistanceResult()
            d = fcl.distance(self.objects[i], self.objects[j], self.request, res)
            if not np.isfinite(d) or d <= 1e-6:
                yield i, j, -1., None
            elif d < cutoff:
                a, b = res.nearest_points
                n = (b-a)/d
                x, y, z = (a-pivots).T
                grad = (self.mask[j]-self.mask[i]) * (
                    axes[:, 0]*(y*n[2]-z*n[1]) + axes[:, 1]*(z*n[0]-x*n[2])
                    + axes[:, 2]*(x*n[1]-y*n[0]))
                yield i, j, d, grad


def project(ref, limits, speed, rows=None):
    t, n = ref.shape
    eye = sp.eye(t*n, format="csc")
    diff = eye[n:] - eye[:-n]
    accel = diff[n:] - diff[:-n]
    cost = eye + 2*(diff.T@diff)
    low, high = np.tile(limits, (t, 1)).T
    step = np.tile(speed, t-1)
    matrices = [eye, diff]
    lo, hi = [low, -step], [high, step]
    if rows:
        indices, grads, bounds = map(np.array, zip(*rows))
        data = sp.coo_matrix((grads.ravel(), (np.repeat(np.arange(len(rows)), n),
                   (indices[:, None]*n+np.arange(n)).ravel())), shape=(len(rows), t*n))
        matrices.append(data)
        lo.append(bounds)
        hi.append(np.full(len(rows), np.inf))
    solver = osqp.OSQP()
    solver.setup(P=sp.triu(cost+2*(accel.T@accel), format="csc"), q=-cost@ref.ravel(),
                 A=sp.vstack(matrices, format="csc"), l=np.concatenate(lo), u=np.concatenate(hi),
                 verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=20000)
    r = solver.solve()
    if r.info.status != "solved":
        raise RuntimeError(r.info.status)
    return r.x.reshape(ref.shape).clip(*limits.T)


METHOD = "right_cross_digit_hulls_v2_sim_only"


def validate(model, q, fps, control_hz=60):
    """Check the float32 reference and the linearly resampled controller poses."""
    hand = Hand(model)
    lo, hi = model.limits(model.hand_names).T
    speed = model.velocity_limits(model.hand_names)
    q = np.asarray(q, dtype=np.float32)
    times = np.arange(int((len(q)-1)*control_hz/fps)+1, dtype="f4") * np.float32(fps/control_hz)
    i = times.astype(int)
    w = (times - i).astype("f4")[:, None]
    ctrl = q[i]*(1-w) + q[np.minimum(i+1, len(q)-1)]*w
    for rate, frames in ((fps, q), (control_hz, ctrl)):
        if not np.isfinite(frames).all() or (frames < lo-1e-6).any() or (frames > hi+1e-6).any():
            raise ValueError(f"Invalid right finger angles at {rate} Hz")
        if (abs(np.diff(frames, axis=0))*rate > speed+1e-4).any():
            raise ValueError(f"Right finger speed exceeds URDF limits at {rate} Hz")
        for k, row in enumerate(frames):
            for a, b, d, _ in hand.constraints(row, cutoff=.3):
                raise ValueError(f"Insufficient clearance at {rate} Hz frame {k}: "
                                 f"{hand.links[a]} / {hand.links[b]} (<0.3 mm)")
        print(f"[refine] {len(frames)} poses at {rate:g} Hz passed", flush=True)


def refine(model, raw, fps, margin=.85):
    """Fit the whole trajectory, then separate digits with linearized constraints.

    First smooth all finger joints with velocity and position bounds. Keep their
    flexion fixed in the second pass. Start from neutral spread, then approach
    the source angles with damped updates to the four spread joints and pinky
    CMC. Refuse to export if any sampled cross-finger gap is below 0.3 mm.
    """
    raw = np.asarray(raw, dtype=float)
    if (raw.ndim != 2 or len(raw) < 3 or raw.shape[1] != len(model.hand_names)
            or not np.isfinite(raw).all() or not np.isfinite(fps) or fps <= 0):
        raise ValueError("Expected at least three finite right-hand frames and positive fps")
    hand = Hand(model)
    active = hand.active
    limits = model.limits(model.hand_names)
    speed = .95*model.velocity_limits(model.hand_names)/fps
    q = project(raw, limits, speed)
    q[:, active] = 0.
    for it in range(10):
        rows = []
        smallest = np.inf
        for t, row in enumerate(q):
            for i, j, d, grad in hand.constraints(row):
                if grad is None:
                    raise RuntimeError(f"Cannot linearize intersecting pair at frame {t}: "
                                       f"{hand.links[i]} / {hand.links[j]}")
                smallest = min(d, smallest)
                rows.append((t, grad, margin-d+grad@row[active]))
        print(f"[refine] iteration {it}, minimum nearby gap {smallest:.3f} mm", flush=True)
        if it >= 6 and smallest >= .3:
            validate(model, q, fps)
            return q.astype(np.float32)
        x = project(raw[:, active], limits[active], speed[active], rows)
        q[:,active] += .6*(x-q[:,active])
    raise RuntimeError("No separated trajectory found within the iteration budget")


def tip_errors(model, q, targets, palm_positions, palm_rotations):
    local = (targets-palm_positions[:, None, :]) @ palm_rotations
    tips = np.array([model.hand_points(row)[0] for row in q])
    return np.linalg.norm(tips-local, axis=2)


def refine_file(source, out, urdf):
    """Refine an existing CRX H5, preserving the source and its wrist trajectory."""
    from pathlib import Path
    import shutil
    import h5py
    from retarget_crx_sharpa import read_keypoints, urdf_sha256
    from crx_sharpa_geometry import CrxSharpaKinematics

    model = CrxSharpaKinematics(urdf, "right")
    names = model.arm_names + model.hand_names
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    with h5py.File(source, "r") as h:
        if h.attrs.get("right_urdf_sha256") != urdf_sha256(urdf):
            raise ValueError("Right URDF does not match input H5")
        if "right_finger_refinement" in h.attrs:
            raise ValueError("Input already refined")
        diag = h["grab_source/sharpa_diagnostics"]
        if diag["joint_names"].asstr()[:].tolist() != list(names) or h["qpos"].shape[1:] != (2, 28):
            raise ValueError("Unexpected joint layout")
        wrist = h["grab_source/wrist_targets"]
        geometry = (read_keypoints(h, "right")["tips"], wrist["actual_positions"][:],
                    wrist["actual_rotations"][:])
        q = h["qpos"][:, 1, :]
        old = tip_errors(model, q[:, 6:], *geometry)
        np.testing.assert_allclose(old, diag["tip_error_m"][:], atol=1e-6)
        q[:, 6:] = refine(model, q[:, 6:], float(h["fps"][:].max()))
        errors = tip_errors(model, q[:, 6:], *geometry)
    lo, hi = model.limits(names).T
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(source, "rb") as src, out.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    with h5py.File(out, "r+") as h:
        h["qpos"][:, 1, 6:] = q[:, 6:]
        diag = h["grab_source/sharpa_diagnostics"]
        diag["tip_error_m"][:] = errors
        diag["lower_limit"][:] = q-lo < 1e-3
        diag["upper_limit"][:] = hi-q < 1e-3
        h.attrs["right_finger_refinement"] = METHOD
    print(f"Median tip error (mm): {np.median(old)*1000:.3f} -> {np.median(errors)*1000:.3f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--right-urdf", required=True)
    args = parser.parse_args()
    refine_file(args.h5, args.out, args.right_urdf)
