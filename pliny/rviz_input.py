"""A command or confirmation submitted by the RViz panel for one live prompt."""
import json
from uuid import uuid4


class RvizInput:
    def __init__(self, node, base):
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        self.node = node
        self.spin = rclpy.spin_once
        self.message_type = String
        retained = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        live = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                          durability=DurabilityPolicy.VOLATILE)
        base = base.rstrip("/")
        self.state = node.create_publisher(String, base + "/state", retained)
        self.subscription = node.create_subscription(String, base + "/submit", self.submit, live)
        self.expected = None
        self.answer = None

    def publish(self, phase, command=""):
        token = uuid4().hex
        self.expected = token if phase in ("command", "confirm") else None
        state = {"phase": phase, "token": token, "command": command}
        self.state.publish(self.message_type(data=json.dumps(state)))

    def submit(self, message):
        if self.expected is None:
            return
        try:
            reply = json.loads(message.data)
        except (TypeError, ValueError):
            return
        if not isinstance(reply, dict) or reply.get("token") != self.expected:
            return
        text = reply.get("text")
        if isinstance(text, str) and text.strip():
            self.answer = text.strip()
            self.publish("busy")

    def read(self, phase, running, command=""):
        self.answer = None
        self.publish(phase, command)
        while running():
            self.spin(self.node, timeout_sec=0.1)
            if self.answer is not None:
                return self.answer
        raise KeyboardInterrupt
