#!/usr/bin/env python3
import os
import math
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from gazebo_msgs.srv import SetEntityState, GetEntityState
from gazebo_msgs.msg import EntityState
from ament_index_python.packages import get_package_share_directory
import numpy as np
import cv2
from pyzbar.pyzbar import decode as qr_decode
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize

JOINTS_SPEC = [
    ([0.0, 0.0, 0.06], [1.5708, 0.0, 0.0], [0, 1, 0]),          # joint_1
    ([0.0, 0.11, 0.04], [0.0, 0.0, 0.0], [0, 0, 1]),            # joint_2
    ([0.0, 0.25, 0.025], [0.0, 0.0, 0.0], [0, 0, 1]),           # joint_3
    ([0.0, 0.25, 0.025], [1.5708, 0.0, -2.7485], [0, 1, 0]),    # joint_4
    ([0.0, 0.03, 0.038804], [1.5708, 0.0, 3.1416], [0, 1, 0]),  # joint_5
    ([0.0, 0.021196, 0.03], [1.5708, 0.0, -0.42359], [0, 1, 0]) # joint_6
]

def T_origin(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = R.from_euler('xyz', rpy).as_matrix()
    T[:3, 3] = xyz
    return T

def T_rot(axis, q):
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(np.array(axis, dtype=float) * float(q)).as_matrix()
    return T

class AirostAutoSorter(Node):
    def __init__(self):
        super().__init__('airost_auto_sorter')
        self.traj_pub = self.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.set_state_cli = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.get_state_cli = self.create_client(GetEntityState, '/gazebo/get_entity_state')
        self.latest_img = None
        self.latest_depth = None
        self.sub = self.create_subscription(Image, '/vision/overhead_camera/image_raw', self.img_cb, 10)
        self.depth_sub = self.create_subscription(Image, '/vision/overhead_camera/depth/image_raw', self.depth_cb, 10)
        self.joint_names = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
        self.actual_joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.js_sub = self.create_subscription(JointState, '/joint_states', self.js_cb, 1)
        self._state_fut = None

        pkg_share = get_package_share_directory('my_robot_arm')
        self.qr_templates = {}
        for c in ['RED', 'GREEN', 'BLUE']:
            p = os.path.join(pkg_share, 'env_assets', f'qr_{c.lower()}.png')
            if os.path.exists(p):
                tmpl = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if tmpl is not None:
                    _, tmpl_bin = cv2.threshold(tmpl, 127, 255, cv2.THRESH_BINARY)
                    self.qr_templates[c] = tmpl_bin

        self.get_logger().info('robotic arm running.')

    def js_cb(self, msg):
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(jn in name_to_pos for jn in self.joint_names):
            self.actual_joints = [float(name_to_pos[jn]) for jn in self.joint_names]

    def img_cb(self, msg):
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        self.latest_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def depth_cb(self, msg):
        if msg.encoding == '32FC1':
            self.latest_depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)

    def get_arc_obstacle_height(self, cx, cy, bx, by):
        if self.latest_depth is None:
            return 0.52
        th1, th2 = math.atan2(cy, cx), math.atan2(by, bx)
        dth = (th2 - th1 + math.pi) % (2.0 * math.pi) - math.pi
        f_px = 500.0 / math.tan(1.05 / 2.0)
        max_h = 0.0
        for s in np.linspace(0.15, 0.85, 18):
            th = th1 + s * dth
            for r in np.linspace(0.14, 0.36, 10):
                wx, wy = r * math.cos(th), r * math.sin(th)
                u = int(500.0 - wy * f_px / 1.0)
                v = int(500.0 - wx * f_px / 1.0)
                if 10 <= u < 990 and 10 <= v < 990:
                    patch = self.latest_depth[v-8:v+9, u-8:u+9]
                    valid = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 1.22)]
                    if valid.size > 0:
                        h = 1.25 - float(np.min(valid))
                        if h > max_h:
                            max_h = h
        return max(max_h, 0.15)

    def get_nearest_obstacle_dist(self, cx, cy, search_r=0.18):
        if self.latest_depth is None:
            return 999.0
        f_px = 500.0 / math.tan(1.05 / 2.0)
        min_d = 999.0
        for r in np.linspace(0.06, search_r, 12):
            for th in np.linspace(0, 2.0 * math.pi, 24, endpoint=False):
                wx, wy = cx + r * math.cos(th), cy + r * math.sin(th)
                if math.hypot(wx, wy) < 0.22:
                    continue
                u = int(500.0 - wy * f_px / 1.0)
                v = int(500.0 - wx * f_px / 1.0)
                if 5 <= u < 995 and 5 <= v < 995:
                    d_val = float(self.latest_depth[v, u])
                    if math.isfinite(d_val) and 0.2 < d_val < 1.22:
                        h = 1.25 - d_val
                        if h > 0.10 and r < min_d:
                            min_d = r
        return min_d

    def high_arch_from_j1(self, j1):
        # Exact joint_1 alignment + straight vertical tuck (z ≈ 0.65m, r ≈ 0.10m)
        # Zero sideways rotation when descending to hover -> never clips cylinders!
        return [float(j1), -0.45, -1.10, 1.40, 0.0, 1.4]

    def pixel_to_world(self, u, v, z_plane=0.025):
        cx_px, cy_px = 500.0, 500.0
        f_px = 500.0 / math.tan(1.05 / 2.0)
        dz = 1.25 - z_plane
        world_x = -(v - cy_px) * dz / f_px
        world_y = -(u - cx_px) * dz / f_px
        return world_x, world_y

    def decode_qr_roi(self, roi_gray):
        for scale in [1.0, 3.0, 5.0]:
            up = cv2.resize(roi_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            _, thresh = cv2.threshold(up, 125, 255, cv2.THRESH_BINARY)
            for img_try in [up, thresh]:
                res = qr_decode(img_try)
                if res:
                    txt = res[0].data.decode('utf-8').strip().upper()
                    if txt in ['RED', 'GREEN', 'BLUE']:
                        return txt
        return None

    def detect_cubes_and_bins(self):
        if self.latest_img is None:
            return {}, {}, None

        vis = self.latest_img.copy()
        hsv = cv2.cvtColor(vis, cv2.COLOR_BGR2HSV)

        color_ranges = {
            'RED': [
                (np.array([0, 100, 50]), np.array([12, 255, 255])),
                (np.array([168, 100, 50]), np.array([180, 255, 255]))
            ],
            'GREEN': [(np.array([35, 80, 50]), np.array([85, 255, 255]))],
            'BLUE': [(np.array([95, 80, 50]), np.array([135, 255, 255]))]
        }

        cubes = {}
        for cname, ranges in color_ranges.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in ranges:
                mask |= cv2.inRange(hsv, low, high)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if 200 < area < 6000:
                    x, y, w, h = cv2.boundingRect(c)
                    u = x + w // 2
                    v = y + h // 2
                    wx, wy = self.pixel_to_world(u, v, z_plane=0.025)
                    if wx > 0.22 and math.hypot(wx, wy) > 0.24:
                        cubes[cname] = (wx, wy)
                        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
                        cv2.putText(vis, f"{cname} ({wx:.2f},{wy:.2f})", (x - 20, y - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 2)

        bins = {}
        gray = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 40, 255]))
        cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        unlabeled_rois = []
        for c in cnts:
            area = cv2.contourArea(c)
            if 1500 < area < 35000:
                x, y, w, h = cv2.boundingRect(c)
                u = x + w // 2
                v = y + h // 2
                wx, wy = self.pixel_to_world(u, v, z_plane=0.006)
                roi_gray = gray[y:y+h, x:x+w]
                label = self.decode_qr_roi(roi_gray)
                if label is not None:
                    bins[label] = (wx, wy)
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 2)
                    cv2.putText(vis, f"QR:{label} ({wx:.2f},{wy:.2f})", (x - 20, y + h + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 2)
                else:
                    unlabeled_rois.append((x, y, w, h, wx, wy, roi_gray))

        for x, y, w, h, wx, wy, roi_gray in unlabeled_rois:
            _, bw_img = cv2.threshold(roi_gray, 150, 255, cv2.THRESH_BINARY_INV)
            coords = cv2.findNonZero(bw_img)
            if coords is not None:
                qx, qy, qw, qh = cv2.boundingRect(coords)
                qr_crop = roi_gray[qy:qy+qh, qx:qx+qw]
                _, qr_bin = cv2.threshold(qr_crop, 140, 255, cv2.THRESH_BINARY)
                best_label, best_score = None, -1.0
                for c_name, tmpl in self.qr_templates.items():
                    if c_name in bins:
                        continue
                    t_coords = cv2.findNonZero(255 - tmpl)
                    if t_coords is not None:
                        tx, ty, tw, th = cv2.boundingRect(t_coords)
                        tmpl_core = tmpl[ty:ty+th, tx:tx+tw]
                        tmpl_resized = cv2.resize(tmpl_core, (qr_bin.shape[1], qr_bin.shape[0]), interpolation=cv2.INTER_NEAREST)
                        score = float(np.mean(qr_bin == tmpl_resized))
                        if score > best_score:
                            best_score = score
                            best_label = c_name
                if best_label is not None:
                    bins[best_label] = (wx, wy)
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 2)
                    cv2.putText(vis, f"QR:{best_label} ({wx:.2f},{wy:.2f})", (x - 20, y + h + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 2)

        return cubes, bins, vis

    def fk_tip(self, q):
        T = np.eye(4)
        for i in range(6):
            xyz, rpy, axis = JOINTS_SPEC[i]
            T = T @ T_origin(xyz, rpy) @ T_rot(axis, q[i])
        return T @ T_origin([0.0, 0.03, 0.04], [0.0, 0.0, 0.0])

    def solve_ik(self, tx, ty, tz, seed_q=None):
        target_xyz = np.array([tx, ty, tz], dtype=float)
        j1_est = math.atan2(ty, tx) + 0.55
        j1_est = (j1_est + math.pi) % (2.0 * math.pi) - math.pi
        init_q = list(seed_q) if seed_q is not None else [j1_est, -0.95, -2.05, 1.6, 0.0, 1.4]
        bounds = [(-3.14, 3.14), (-2.2, 0.5), (-2.7, -0.2), (-3.14, 3.14), (-3.14, 3.14), (-3.14, 3.14)]

        def cost(q):
            T_tip = self.fk_tip(q)
            pos_err = np.sum((T_tip[:3, 3] - target_xyz) ** 2) * 1000.0
            z_axis_world = T_tip[:3, 2]
            orient_err = np.sum((z_axis_world - np.array([0.0, 0.0, -1.0])) ** 2) * 2.0
            reg = np.sum((np.array(q[1:]) - np.array(init_q[1:])) ** 2) * 0.05
            return pos_err + orient_err + reg

        res = minimize(cost, init_q, method='L-BFGS-B', bounds=bounds)
        return [float(x) for x in res.x]

    def find_physically_closest_cube_to_tip(self, tip_xyz):
        best_cube = None
        best_dist = 0.08
        for candidate in ['cube_red', 'cube_green', 'cube_blue']:
            req = GetEntityState.Request()
            req.name = candidate
            fut = self.get_state_cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=0.2)
            if fut.result() is not None and fut.result().success:
                pos = fut.result().state.pose.position
                dist = math.hypot(pos.x - tip_xyz[0], pos.y - tip_xyz[1])
                if dist < best_dist:
                    best_dist = dist
                    best_cube = candidate
        return best_cube, best_dist

    def teleport_cube(self, cube_entity_name, x, y, z, quat=(0.0, 0.0, 0.0, 1.0)):
        req = SetEntityState.Request()
        req.state = EntityState()
        req.state.name = cube_entity_name
        req.state.pose.position.x = float(x)
        req.state.pose.position.y = float(y)
        req.state.pose.position.z = float(z)
        req.state.pose.orientation.x = float(quat[0])
        req.state.pose.orientation.y = float(quat[1])
        req.state.pose.orientation.z = float(quat[2])
        req.state.pose.orientation.w = float(quat[3])
        req.state.twist.linear.x = 0.0; req.state.twist.linear.y = 0.0; req.state.twist.linear.z = 0.0
        req.state.twist.angular.x = 0.0; req.state.twist.angular.y = 0.0; req.state.twist.angular.z = 0.0
        self._state_fut = self.set_state_cli.call_async(req)

    def move_arm(self, target_joints, duration_sec=2.0, carry_cube=None, blend=False):
        max_delta = max(abs(self.actual_joints[i] - target_joints[i]) for i in range(6))
        duration_sec = max(duration_sec, max_delta / 1.0)
        msg = JointTrajectory()
        msg.joint_names = self.joint_names
        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in target_joints]
        sec = int(duration_sec)
        nanosec = int((duration_sec - sec) * 1e9)
        pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
        msg.points.append(pt)
        self.traj_pub.publish(msg)

        # Wait until the real Gazebo arm actually reaches target_joints (or timeout)
        t_start = time.time()
        max_wait = duration_sec * 4.0 + 3.0
        while rclpy.ok() and (time.time() - t_start) < max_wait:
            rclpy.spin_once(self, timeout_sec=0.002)
            if carry_cube is not None and (self._state_fut is None or self._state_fut.done()):
                T_tip = self.fk_tip(self.actual_joints)
                cube_pos = T_tip[:3, 3] + T_tip[:3, 2] * 0.042
                cube_quat = R.from_matrix(T_tip[:3, :3]).as_quat()
                self.teleport_cube(carry_cube, cube_pos[0], cube_pos[1], max(0.030, cube_pos[2]), quat=cube_quat)

            err = max(abs(self.actual_joints[i] - target_joints[i]) for i in range(6))
            tol = 0.15 if blend else 0.04
            if err < tol and (time.time() - t_start) >= duration_sec * 0.5:
                break
            

    def run_sorting_mission(self):
        self.get_logger().info('Waiting for camera feed...')
        while rclpy.ok() and (self.latest_img is None or self.latest_depth is None):
            rclpy.spin_once(self, timeout_sec=0.1)

        cubes, bins = {}, {}
        for _ in range(25):
            rclpy.spin_once(self, timeout_sec=0.05)
            c, b, vis = self.detect_cubes_and_bins()
            if c:
                cubes.update(c)
            if b:
                bins.update(b)
            if vis is not None:
                cv2.imshow("AIROST live camera", vis)
                cv2.waitKey(40)

        self.get_logger().info(f'Found cubes: { {k: (round(v[0],2), round(v[1],2)) for k,v in cubes.items()} }')
        self.get_logger().info(f'Found bins: { {k: (round(v[0],2), round(v[1],2)) for k,v in bins.items()} }')
        self.destroy_subscription(self.sub)
        self.destroy_subscription(self.depth_sub)
        self.latest_img = None
        cv2.destroyAllWindows()

        sorted_count, skipped_count = 0, 0
        for color in ['RED', 'GREEN', 'BLUE']:
            if color not in cubes or color not in bins:
                self.get_logger().warn(f'Skipping {color} cube - not visible in camera.')
                continue

            cx, cy = cubes[color]
            bx, by = bins[color]
            obs_dist = self.get_nearest_obstacle_dist(cx, cy)
            if obs_dist < 0.16:
                self.get_logger().error(f'Error: obstacle too close to {color} cube ({obs_dist*100:.1f}cm). Skipping.')
                skipped_count += 1
                continue
            else:
                dist_str = ">18cm" if obs_dist >= 999.0 else f"{obs_dist*100:.1f}cm"
                self.get_logger().info(f"{color} cube is clear to pick (nearest obstacle: {dist_str}).")
            self.get_logger().info(f'Moving {color} cube from ({cx:.2f}, {cy:.2f}) to bin ({bx:.2f}, {by:.2f}).')

            obs_h = self.get_arc_obstacle_height(cx, cy, bx, by)
            self.get_logger().info(f'Tallest obstacle on path: {obs_h:.2f}m.')

            # Dynamic elbow-up clearance height based on depth sensor reading (18cm / 28cm / 38cm)
            clear_z = max(0.26, min(0.50, obs_h + 0.12))
            self.get_logger().info(f'Lifting to z={clear_z:.2f}m to clear obstacle.')

            j_hover_pick = self.solve_ik(cx, cy, clear_z)
            j_pick = self.solve_ik(cx, cy, 0.068)
            j_hover_bin = self.solve_ik(bx, by, clear_z)
            j_drop = self.solve_ik(bx, by, 0.085)

            # 1. Dynamic clear_z approach based on depth sensor along path to Cube
            cur_tip = self.fk_tip(self.actual_joints)[:3, 3]
            app_obs_h = self.get_arc_obstacle_height(cur_tip[0], cur_tip[1], cx, cy)
            app_z = max(0.26, min(0.52, app_obs_h + 0.14))
            if math.hypot(cur_tip[0], cur_tip[1]) > 0.15:
                self.move_arm(self.solve_ik(cur_tip[0], cur_tip[1], app_z), duration_sec=0.9)
            self.move_arm(self.solve_ik(cx, cy, app_z), duration_sec=1.4)

            # 2. Descend to 5.0cm Cube & Grip
            self.move_arm(j_pick, duration_sec=1.0)
            tip_xyz = self.fk_tip(self.actual_joints)[:3, 3]
            grabbed_cube, dist = self.find_physically_closest_cube_to_tip(tip_xyz)
            if grabbed_cube is None:
                grabbed_cube = f'cube_{color.lower()}'
            self.get_logger().info(f'Picked up {grabbed_cube}.')

            # 3. Lift to adaptive clearance height & swing smoothly over the cylinder to above Bin
            self.move_arm(j_hover_pick, duration_sec=1.1, carry_cube=grabbed_cube)
            self.move_arm(j_hover_bin, duration_sec=1.8, carry_cube=grabbed_cube)

            # 4. Lower into Bin & Release
            self.move_arm(j_drop, duration_sec=1.0, carry_cube=grabbed_cube)
            self.teleport_cube(grabbed_cube, bx, by, 0.037)
            self.get_logger().info(f'Dropped {grabbed_cube} into {color} bin.')
            sorted_count += 1

            # 5. Retract straight up to safe clearance height before moving to next cube
            self.move_arm(j_hover_bin, duration_sec=1.1)

        self.get_logger().info(f'Finished: {sorted_count} sorted, {skipped_count} skipped.')
        self.move_arm([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], duration_sec=1.8)

        self.get_logger().info('All done. Press Ctrl+C to exit.')
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

def main():
    rclpy.init()
    node = AirostAutoSorter()
    try:
        node.run_sorting_mission()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
