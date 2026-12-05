"""Bake the known course world's occupancy and RGB-D cloud using calibrated virtual sensors.

Survey poses are sampled in reachable space of the supplied scene. This offline
mapping pass never relocates objects or the robot. Pose registration and room
metadata use the known environment, not a SLAM estimator or a learned classifier.
"""
import argparse
import hashlib
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.ndimage import label
from .course_scene import load_course_scene
from .exploration import FrontierExplorer
from .house import HouseMap, _fixtures
from .pipeline import write_json
from .surface_cloud import SurfaceCloud


def xy_map(xy):
    xy = np.asarray(xy)
    return np.stack((xy[..., 1] + 3.0, 3.04 - xy[..., 0]), axis=-1)


def survey_points(house):
    start = np.array([3.04, -3.0])
    regions, _ = label(house.clearance >= 0.35)
    spawn = tuple(np.rint((start - house.origin) / house.resolution).astype(int))
    if not regions[spawn]:
        raise RuntimeError("Stock robot spawn has insufficient clearance")
    candidates = house.origin + np.argwhere(regions == regions[spawn]) * house.resolution
    poses = [start]
    distance = np.linalg.norm(candidates - start, axis=1)
    while np.max(distance) > 1.65:
        point = candidates[np.argmax(distance)]
        poses.append(point)
        distance = np.minimum(distance, np.linalg.norm(candidates - point, axis=1))
    return poses


def laser(grid, model, data, xy, excluded):
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    dirs = np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=-1)
    geom = np.empty(len(dirs), np.int32)
    ranges = np.empty(len(dirs))
    start = np.r_[xy, 0.25]
    mujoco.mj_multiRay(model, data, start, dirs.ravel(), None, 1, -1, geom, ranges, len(dirs), 12.)
    valid = (ranges > 0) & (ranges <= 12) & ~np.isin(geom, excluded)
    # Only fill directly measured rays with returns. Misses through an open
    # doorway or the outside of a floor slab should never mark a void free.
    ends = grid._cells(xy_map(xy + dirs[valid,:2] * ranges[valid,None]))
    origin = tuple(grid._cells(xy_map(xy)))
    free = np.zeros_like(grid._odds, dtype=np.uint8)
    hits = np.zeros_like(free)
    for end in ends:
        cv2.line(free, origin, tuple(end), 1)
        hits[end[1], end[0]] = 1
    grid._odds[:] = np.clip(grid._odds.astype(int) + np.where(hits, 8, -free.astype(int)), -15, 15)


def body_geoms(model, roots):
    excluded = []
    for i in range(model.ngeom):
        b = model.geom_bodyid[i]
        while b:
            if model.body(b).name in roots:
                excluded.append(i)
                break
            b = model.body_parentid[b]
    return np.array(excluded)


def room_data(house):
    regions = []
    floors = (("kitchen","floor_room_main",[1]), ("hallway","apt_hall_floor",[0,2,3]),
              ("bedroom","apt_bedroom_floor",[1]), ("living room","apt_living_floor",[1]))
    for i,(name,floor,neighbors) in enumerate(floors):
        box = house.fixtures[floor]
        lo, hi = box.low, box.high
        corners = [[lo[0],lo[1]], [hi[0],lo[1]], [hi[0],hi[1]], [lo[0],hi[1]]]
        regions.append(dict(id=i,label=name,center_xy=xy_map(box.center[:2]).tolist(),
                            outline_xy=xy_map(corners).tolist(),neighbors=neighbors,
                            source="course-mjcf-floor",fixture=floor))
    return regions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    source = Path(os.environ.get("CS685_MATERIALS",Path.home()/"ament_ws/src/cs685_fall26_materials"))/"casas/large_house/large_house.xml"
    house = HouseMap(_fixtures(source))
    model, data = load_course_scene()
    before = data.qpos.copy()
    positions = survey_points(house)
    height,width = 176,272
    grid = FrontierExplorer(resolution=0.05)
    cloud = SurfaceCloud(stride=3)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    movable = {"base_link","obj_main","distr_counter_main","distr_cab_main"}
    excluded = body_geoms(model,movable)
    excluded_set = set(excluded)
    # Camera-only visibility changes on the MjvScene exclude movable bodies
    # from the static cloud. All original qpos, meshes and contacts stay intact.
    count = 0
    with mujoco.Renderer(model,height=height,width=width) as renderer:
        for i,xy in enumerate(positions):
            laser(grid,model,data,xy,excluded)
            for angle in range(0,360,60):
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.azimuth, cam.elevation, cam.distance = angle, -14., .1
                cam.lookat[:] = [*xy,1.14]
                renderer.update_scene(data,camera=cam,scene_option=options)
                # Move visual instances of dynamic bodies out of the view;
                # ray data uses the explicit geom filter above.
                for g in renderer.scene.geoms[:renderer.scene.ngeom]:
                    if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in excluded_set:
                        g.pos[2] -= 1000
                c=renderer.scene.camera
                position=(c[0].pos+c[1].pos)*.5
                forward,up=c[0].forward,c[0].up
                right=np.cross(forward,up)
                opt=np.eye(4)
                world_to_map=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
                opt[:3,:3]=world_to_map@np.column_stack((right,-up,forward))
                opt[:3,3]=[*xy_map(position[:2]),position[2]]
                focal=height*c[0].frustum_near/(c[0].frustum_top-c[0].frustum_bottom)
                K=np.array([[focal,0,(width-1)/2],[0,focal,(height-1)/2],[0,0,1]])
                renderer.disable_depth_rendering()
                rgb=renderer.render()
                renderer.enable_depth_rendering()
                depth=renderer.render()
                # 255 is reserved as unclassified; RGB is directly rendered.
                cloud.add(rgb,depth,np.full_like(depth,255,dtype=np.uint8),
                          np.full_like(depth,255,dtype=np.uint8),K,opt,(0.,0.,0.))
                count+=1
            print(f"Scan {i+1}/{len(positions)}; {len(cloud.voxels)} colored voxels",flush=True)
    assert np.array_equal(data.qpos,before)
    grid.save(out)
    cloud.save(out)
    rooms=room_data(house)
    write_json(out/"rooms.json",dict(frame="map",rooms=rooms,household_item_candidates=[]))
    write_json(out/"semantic-map.json",dict(frame="map",tracks=[]))
    write_json(out/"exploration.json",dict(layout="course",status="finished",source=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), map_origin_world=[3.04,-3.,np.pi/2],
        method="Offline calibrated laser and RGB-D survey; simulator poses and floor metadata",
        sensor_origins_world_xy=[p.tolist() for p in positions],rgbd_views=count,
        colored_surface_voxels=len(cloud.voxels),free_cells=int((grid.grid==0).sum()),
        occupied_cells=int((grid.grid==100).sum()),objects_moved=False))


if __name__ == "__main__":
    main()
