"""Render instance-labeled views of the three native course objects using the Stretch RGB camera."""

import argparse
from itertools import product
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

from .explore_sim import ExploreSim, LABEL_BODIES

LABELS = ("jam_jar", "water_bottle", "milk_container")
SPLITS = ("train", "val", "test")
SUPPORT_GEOMS = {
    "coffee_table": "apt_coffee_table_collision",
    "island": "hull_counter_1_front_group_main",
    "back_counter": "counter_top",
}


def geom_bounds(sim, ids):
    """Conservative world AABB of all specified rotated visual and collision geometry."""
    ids = np.atleast_1d(ids)
    rotations = sim.data.geom_xmat[ids].reshape(-1, 3, 3)
    bounds = sim.model.geom_aabb[ids]
    centers = sim.data.geom_xpos[ids] + (rotations @ bounds[:, :3, None]).squeeze(-1)
    radii = (np.abs(rotations) @ bounds[:, 3:, None]).squeeze(-1)
    return (centers - radii).min(axis=0), (centers + radii).max(axis=0)


def footprint_audit(sim, surface, poses):
    support = sim.model.geom(SUPPORT_GEOMS[surface]).id
    low, high = geom_bounds(sim, support)
    roots = sim.model.body_rootid[sim.model.geom_bodyid]
    occupied = {}
    result = {}
    for label in poses:
        body = sim.model.body(LABEL_BODIES[label]).id
        bounds = geom_bounds(sim, np.flatnonzero(roots == body))
        bottom, top = bounds
        edge = float(min(np.min(bottom[:2] - low[:2]), np.min(high[:2] - top[:2])))
        if edge < 0.01:
            return None
        clutter = []
        for fixture in sim._house.fixtures.values():
            if fixture.high[2] <= high[2] + 0.002 or fixture.low[2] >= top[2] + 0.01:
                continue
            # Signed separation along the most separated horizontal axis.
            gap = float(np.maximum(bottom[:2] - fixture.high[:2], fixture.low[:2] - top[:2]).max())
            clutter.append(gap)
        if clutter and min(clutter) < 0.01:
            return None
        for other_low, other_high in occupied.values():
            if np.maximum(bottom[:2] - other_high[:2], other_low[:2] - top[:2]).max() < 0.01:
                return None
        occupied[label] = bounds
        result[label] = dict(
            support_edge_clearance_m=edge, static_clutter_clearance_m=min(clutter, default=None)
        )
    return result


def checked_arrangement(sim, rng, episode):
    for attempt in range(1, 101):
        surface, center, anchors, poses = arrange(sim, rng, episode)
        for index, label in enumerate(LABELS):
            if label not in poses:
                sim.place_recognition_object(label, 1000.0 + index * 5.0, 1000.0, -5.0)
        support = sim.model.geom(SUPPORT_GEOMS[surface]).id
        if footprint_audit(sim, surface, poses) is None:
            continue
        initial = {label: sim.data.body(LABEL_BODIES[label]).xpos.copy() for label in poses}
        sim._advance(0.5)
        audit = footprint_audit(sim, surface, poses)
        if audit is None:
            continue
        for label in poses:
            body = sim.model.body(LABEL_BODIES[label])
            current = sim.data.body(LABEL_BODIES[label])
            others = []
            for contact in sim.data.contact:
                first, second = contact.geom
                roots = sim.model.body_rootid[sim.model.geom_bodyid[[first, second]]]
                if body.id == roots[0]:
                    others.append(int(second))
                elif body.id == roots[1]:
                    others.append(int(first))
            drift = float(np.linalg.norm(current.xpos - initial[label]))
            tilt = float(np.degrees(np.arccos(np.clip(current.xmat[8], -1, 1))))
            velocity = sim.model.jnt_dofadr[body.jntadr[0]]
            speed = float(np.linalg.norm(sim.data.qvel[velocity : velocity + 3]))
            if set(others) != {support} or drift > 0.006 or speed > 0.015 or tilt > 3.0:
                break
            audit[label].update(
                contact_geom=SUPPORT_GEOMS[surface],
                support_contacts=len(others),
                settle_shift_m=drift,
                speed_m_s=speed,
                tilt_deg=tilt,
                settled_xyz=current.xpos.tolist(),
            )
        else:
            details = dict(proposal=attempt, settle_seconds=0.5, objects=audit)
            return surface, center, anchors, poses, details
    raise RuntimeError(f"No physically valid arrangement for episode {episode}")


def arrange(sim, rng, episode):
    """Return object and camera anchors for a single fixed arrangement."""
    surface = episode % 3
    if surface == 0:
        cx, cy, top = sim._house.coffee_table
        center_x = cx + rng.uniform(-0.19, 0.19)
        center_y = cy + rng.uniform(-0.07, 0.07)
        name = "coffee_table"
    elif surface == 1:
        center_x = rng.uniform(1.22, 2.75)
        center_y = rng.uniform(-4.21, -3.98)
        top, name = 0.92, "island"
    else:
        center_x = rng.uniform(1.38, 3.16)
        center_y = rng.uniform(-0.48, -0.32)
        top, name = 0.92, "back_counter"

    presence = np.ones(len(LABELS), dtype=bool)
    kind = episode % 13
    if kind == 0:
        presence[:] = False
    elif kind in (3, 6, 10):
        presence[rng.integers(0, len(LABELS))] = False
    elif kind in (4, 9):
        presence[:] = False
        presence[rng.integers(0, len(LABELS))] = True
    xs = center_x + rng.permutation([-1, 0, 1]) * rng.uniform(0.16, 0.41)
    anchors = []
    poses = {}
    for i, label in enumerate(LABELS):
        y = center_y + rng.uniform(-0.10, 0.10)
        yaw = rng.uniform(-np.pi, np.pi)
        z = top if presence[i] else -4.0
        sim.place_recognition_object(label, xs[i], y, z, yaw)
        if presence[i]:
            poses[label] = [xs[i], y, z, yaw]
            anchors.append([xs[i], y, top + 0.09])
    return name, np.array([center_x, center_y, top + 0.09]), anchors, poses


def camera_pose(rng, surface, center, anchors, view):
    target = (
        np.array(anchors[rng.integers(len(anchors))]) if anchors and view % 3 else center.copy()
    )
    target[:2] += rng.uniform(-0.10, 0.10, size=2)
    target[2] += rng.uniform(-0.12, 0.12)
    # Back counter faces the negative-y aisle. The island can be viewed from either side.
    side = -1 if surface == "back_counter" else rng.choice([-1, 1])
    if surface == "coffee_table":
        angle = rng.uniform(-np.pi, np.pi)
    else:
        angle = side * np.pi / 2 + rng.uniform(-0.85, 0.85)
    distance = rng.uniform(0.65, 1.20) if view % 3 else rng.uniform(1.25, 2.6)
    origin = center + [distance * np.cos(angle), distance * np.sin(angle), 0.0]
    origin[2] = rng.uniform(1.09, 1.46)
    forward = target - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    # The native imager is sideways, as in ExploreSim.camera(). Rotate after rendering.
    return origin, target, np.column_stack((down, right, -forward))


class Collector:
    def __init__(self, sim, validate_masks=True):
        self.sim = sim
        self.opts = mujoco.MjvOption()
        self.opts.geomgroup[3] = 0
        self.opts.geomgroup[5] = 0
        self.opts.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.renderer = mujoco.Renderer(sim.model, height=480, width=640)
        self.id_renderer = self.renderer
        if validate_masks:
            # Blending encoded IDs at multisampled edges can produce another valid geom ID.
            samples = sim.model.vis.quality.offsamples
            sim.model.vis.quality.offsamples = 0
            try:
                self.id_renderer = mujoco.Renderer(sim.model, height=480, width=640)
            finally:
                sim.model.vis.quality.offsamples = samples
        geom_roots = sim.model.body_rootid[sim.model.geom_bodyid]
        self.geoms = [
            np.where(geom_roots == sim.model.body(LABEL_BODIES[label]).id)[0] for label in LABELS
        ]
        self.marker_geoms = [
            i for i in range(sim.model.ngeom) if sim.model.geom(i).name.startswith("jam_aruco_")
        ]
        self.vertices = {}
        for ids in self.geoms:
            for geom in ids:
                if sim.model.geom_group[geom] != 1:
                    continue
                if sim.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                    vertices = (
                        np.array(list(product((-1, 1), repeat=3))) * sim.model.geom_size[geom]
                    )
                else:
                    assert sim.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                    mesh = sim.model.geom_dataid[geom]
                    start = sim.model.mesh_vertadr[mesh]
                    vertices = sim.model.mesh_vert[start : start + sim.model.mesh_vertnum[mesh]]
                self.vertices[geom] = vertices

    def projected_box(self, ids, origin, rotation, width, height):
        sim = self.sim
        points = []
        for geom in ids:
            if geom not in self.vertices or sim.model.geom_group[geom] != 1:
                continue
            world = self.vertices[geom] @ sim.data.geom_xmat[geom].reshape(3, 3).T
            world += sim.data.geom_xpos[geom]
            points.append((world - origin) @ rotation)
        down, right, back = np.concatenate(points).T
        if np.any(back >= 0):
            raise RuntimeError("Visible labeled object crossed the camera plane")
        # The sensor is rotated upright after rendering, exchanging width and height.
        focal = width / (2 * np.tan(np.radians(sim.model.cam_fovy[sim._cam]) / 2))
        u = (width - 1) / 2 - focal * right / back
        v = (height - 1) / 2 - focal * down / back
        return [
            max(0.0, float(u.min())),
            max(0.0, float(v.min())),
            min(width, float(u.max() + 1)),
            min(height, float(v.max() + 1)),
        ]

    def close(self):
        if self.id_renderer is not self.renderer:
            self.id_renderer.close()
        self.renderer.close()

    def capture(self, origin, rotation, present=None):
        sim = self.sim
        sim.data.cam_xpos[sim._cam] = origin
        sim.data.cam_xmat[sim._cam] = rotation.ravel()
        self.renderer.update_scene(sim.data, camera=sim._cam, scene_option=self.opts)
        rgb = np.rot90(self.renderer.render(), -1).copy()
        mask_renderer = self.id_renderer
        if mask_renderer is not self.renderer:
            mask_renderer.update_scene(sim.data, camera=sim._cam, scene_option=self.opts)
            mask_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            mask_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        mask_renderer.enable_segmentation_rendering()
        try:
            ids = np.rot90(mask_renderer.render(), -1)
        finally:
            mask_renderer.disable_segmentation_rendering()
        geom = np.where(ids[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), ids[:, :, 0], -1)
        instances = []
        for i, label in enumerate(LABELS):
            ys, xs = np.nonzero(np.isin(geom, self.geoms[i]))
            if not len(xs):
                continue
            if present is not None and label not in present:
                raise RuntimeError(f"Unexpected pixels from absent {label}")
            left, top, right, bottom = (
                int(xs.min()),
                int(ys.min()),
                int(xs.max() + 1),
                int(ys.max() + 1),
            )
            projected = None
            if mask_renderer is not self.renderer:
                projected = self.projected_box(
                    self.geoms[i], origin, rotation, rgb.shape[1], rgb.shape[0]
                )
                x0, y0, x1, y1 = projected
                if left < x0 - 2 or top < y0 - 2 or right > x1 + 2 or bottom > y1 + 2:
                    raise RuntimeError(
                        f"{label} segmentation outside projected mesh: "
                        f"{(left,top,right,bottom)} vs {projected}"
                    )
            if len(xs) < 9 or right - left < 3 or bottom - top < 3:
                continue
            location = sim.data.body(LABEL_BODIES[label]).xpos
            instances.append(
                dict(
                    class_id=i,
                    label=label,
                    pixels=len(xs),
                    range_m=float(np.linalg.norm(origin - location)),
                    bbox_xyxy=[left, top, right, bottom],
                )
            )
            if projected is not None:
                instances[-1]["projected_mesh_box_xyxy"] = projected
        return rgb, instances, int(np.isin(geom, self.marker_geoms).sum())


def yolo_annotation(instance, image_width, image_height):
    left, top, right, bottom = instance["bbox_xyxy"]
    center_x = (left + right) / (2 * image_width)
    center_y = (top + bottom) / (2 * image_height)
    width = (right - left) / image_width
    height = (bottom - top) / image_height
    return f'{instance["class_id"]} {center_x:.7f} {center_y:.7f} {width:.7f} {height:.7f}\n'


def generate(out, seed, episodes, views, legacy_placements=False):
    out = out.resolve()
    if (out / "manifest.jsonl").exists() or any(out.glob("images/*/*.jpg")):
        raise FileExistsError(f"Choose an empty dataset destination: {out}")
    for split in SPLITS:
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
    names = ", ".join(json.dumps(label) for label in LABELS)
    (out / "dataset.yaml").write_text(
        f"path: {json.dumps(str(out))}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"names: [{names}]\n"
    )
    with (out / "manifest.jsonl").open("w") as manifest:
        for split_ix, (split, n_episodes, n_views) in enumerate(zip(SPLITS, episodes, views)):
            if not n_episodes:
                continue
            layout = "rearranged" if split == "test" else "original"
            sim = ExploreSim(layout=layout)
            collector = Collector(sim, validate_masks=not legacy_placements)
            try:
                for episode in range(n_episodes):
                    rng = np.random.default_rng(np.random.SeedSequence([seed, split_ix, episode]))
                    audit = None
                    if legacy_placements:
                        surface, center, anchors, positions = arrange(sim, rng, episode)
                        arrangement = f"{split}-{episode:03}"
                    else:
                        surface, center, anchors, positions, audit = checked_arrangement(
                            sim, rng, episode
                        )
                        arrangement = f"{split}-{seed}-{episode:03}"
                    for view in range(n_views):
                        origin, target, rotation = camera_pose(rng, surface, center, anchors, view)
                        pair_id = f"{arrangement}-{view:02}"
                        # Only test uses both versions of exactly the same view.
                        conditions = [True, False] if split == "test" else [bool(rng.integers(2))]
                        for marked in conditions:
                            marker = "on" if marked else "off"
                            sim.set_jar_marker(
                                marked and (legacy_placements or "jam_jar" in positions)
                            )
                            rgb, instances, marker_pixels = collector.capture(
                                origin, rotation, None if legacy_placements else positions
                            )
                            if not legacy_placements and not marked and marker_pixels:
                                raise RuntimeError(f"Removed marker was rendered in {pair_id}")
                            h, w = rgb.shape[:2]
                            stem = f"{pair_id}-{marker}"
                            image = f"images/{split}/{stem}.jpg"
                            Image.fromarray(rgb).save(out / image, quality=94)
                            labels = "".join(yolo_annotation(item, w, h) for item in instances)
                            (out / "labels" / split / f"{stem}.txt").write_text(labels)
                            row = dict(
                                image=image,
                                split=split,
                                arrangement=arrangement,
                                layout=layout,
                                surface=surface,
                                view=view,
                                pair_id=pair_id,
                                marker=marker,
                                marker_pixels=marker_pixels,
                                present=list(positions),
                                object_poses=positions,
                                camera_xyz=origin.tolist(),
                                look_at=target.tolist(),
                                width=w,
                                height=h,
                                instances=instances,
                            )
                            if audit is not None:
                                row["placement_audit"] = audit
                            manifest.write(json.dumps(row) + "\n")
                    manifest.flush()
                    if (episode + 1) % 8 == 0 or episode + 1 == n_episodes:
                        print(f"{split} arrangements: {episode+1}/{n_episodes}", flush=True)
            finally:
                collector.close()
                sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/recognition-data"))
    parser.add_argument("--seed", type=int, default=685)
    parser.add_argument(
        "--legacy-placements",
        action="store_true",
        help="Reproduce the original dataset that supplied the frozen checkpoint's training images.",
    )
    parser.add_argument(
        "--episodes", type=int, nargs=3, default=[64, 12, 16], metavar=("TRAIN", "VAL", "TEST")
    )
    parser.add_argument(
        "--views", type=int, nargs=3, default=[6, 6, 5], metavar=("TRAIN", "VAL", "TEST")
    )
    args = parser.parse_args()
    generate(args.out, args.seed, args.episodes, args.views, args.legacy_placements)
