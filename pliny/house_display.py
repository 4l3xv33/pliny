"""Publish the voice session's MuJoCo geometry and current body poses for RViz."""

from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray

from .live_ros import PALETTE, _label, _marker


ROOMS = {
    "floor_room_main": "kitchen",
    "apt_living_floor": "living room",
    "apt_bedroom_floor": "bedroom",
    "apt_hall_floor": "hallway",
}


def scene_markers(backend, stamp):
    markers = []
    for ident, (name, box) in enumerate(backend.house.fixtures.items()):
        room = ROOMS.get(name)
        color = PALETTE[room] if room else (0.67, 0.67, 0.72)
        marker = _marker(stamp, "fixtures", ident, Marker.CUBE, color, box.center)
        marker.scale.x, marker.scale.y, marker.scale.z = map(float, box.high - box.low)
        marker.color.a = 0.45 if room else 0.24
        markers.append(marker)
        if room:
            x, y, _ = box.center
            markers.append(_label(stamp, "rooms", ident, room, (x, y, 0.26), color, 0.32))
    for ident, (name, (_, position, _)) in enumerate(backend.stations.items()):
        x, y, z = position
        markers.append(_label(stamp, "stations", ident, name.replace("-", " "),
                              (x, y, z + 0.15), (0.89, 0.91, 0.98), 0.16))
    return MarkerArray(markers=markers)


def body_markers(backend, stamp):
    markers = []
    for ident, (name, label, shape, size, color) in enumerate((
        ("base_link", "Stretch", Marker.ARROW, (0.63, 0.25, 0.25), (0.16, 0.88, 0.99)),
        (backend.jar_body, "jam jar", Marker.CYLINDER, (0.09, 0.09, 0.11), (1.0, 0.54, 0.10)),
    )):
        body = backend.data.body(name)
        x, y, z = body.xpos
        marker = _marker(stamp, "bodies", ident, shape, color, (x, y, z))
        q = marker.pose.orientation
        q.w, q.x, q.y, q.z = map(float, body.xquat)
        marker.scale.x, marker.scale.y, marker.scale.z = size
        markers.extend((marker, _label(stamp, "body_names", ident, label, (x, y, z + 0.4), color, 0.17)))
    return MarkerArray(markers=markers)


def attach_house_display(node, backend):
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
    scene = node.create_publisher(MarkerArray, "/pliny/house/scene", qos)
    bodies = node.create_publisher(MarkerArray, "/pliny/house/bodies", qos)
    scene.publish(scene_markers(backend, node.get_clock().now().to_msg()))
    previous = backend.on_motion

    def update():
        if previous:
            previous()
        if node.context.ok():
            bodies.publish(body_markers(backend, node.get_clock().now().to_msg()))

    backend.on_motion = update
    update()
