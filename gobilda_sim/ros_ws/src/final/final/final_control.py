import math
import rclpy
import numpy as np

from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TwistStamped  # not TWIST!!!
from nav_msgs.msg import OccupancyGrid


# docker network ls
# docker stop sim_test novnc
# docker rm sim_test novnc
# docker network rm ros
# docker network create ros
# cd to gobilda_sim
# make novnc
# make bash NAME=sim_test
# cd gobilda_sim
# colcon build --symlink-install
# source install/setup.bash
# ros2 launch ros_gz_example_bringup diff_drive.launch.py

# Another terminal:
# docker exec -it sim_test bash
# cd gobilda_sim/ros_ws
# source /opt/ros/humble/setup.bash
# colcon build --symlink-install
# source install/setup.bash
# ros2 run final control


class BumpAndGoNode(Node):

    def __init__(self):

        super().__init__('bump_and_go')

        # pubs and subs
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.on_scan, 10) # scanning
        self.cmd_pub = self.create_publisher(TwistStamped, '/gobilda/cmd_vel', 10)  # moving us forward

        #subscribe to map
        self.map_sub = self.create_subscription(OccupancyGrid, '/occupancy_grid', self.map_callback, 10)

        self.map = None        

        # data storage
        self.last_scan = None
        self.last_count = None
        self.state = 'forward'
        self.back_start_time = None
        self.back_time_sec = 1.5

        # turning stuff
        self.clear_dist = 1.8  # how clear
        self.turn_speed = 0.5 # turn
        self.turn_speed_negative = -0.5 # turn
        self.clear_hits_needed = 1 # make sure its clear
        self.clear_hits = 0

        #timing and settings
        self.timer = self.create_timer(0.5, self.on_tick)
        self.get_logger().info('bump_and_go node started')

        #lidar params
        self.front_deg = 30.0
        self.front_block_dist = 1.2
        self.front_min = None
        self.front_center_rad = -math.radians(30.0) # lidar alignment to account for 30deg yaw

        # rear lidar params
        self.rear_deg = 30.0
        self.rear_block_dist = 0.5
        self.rear_center_rad = self.front_center_rad + math.pi # account for yaw and then 180deg other way

        #Initialize new array
        self.grid_2d = np.full((300, 300), -1, dtype=np.int8)
        
        self.stage = 1

    def on_scan(self, msg: LaserScan):

        self.last_count = len(msg.ranges)
        self.last_scan = msg

    def area_has_100(self, x_initial, y_initial, x_final, y_final):
        # Keep coordinates in-bounds like your fill_area()
        x_initial = np.clip(x_initial, 0, 299)
        y_initial = np.clip(y_initial, 0, 299)
        x_final = np.clip(x_final, 0, 299)
        y_final = np.clip(y_final, 0, 299)

        # Ensure correct ordering
        x_start, x_end = sorted([x_initial, x_final])
        y_start, y_end = sorted([y_initial, y_final])

        # Extract region
        region = self.grid_2d[y_start:y_end+1, x_start:x_end+1]

        # Return True if ANY cell equals 100
        return np.any(region == 100)

    def all_cells_negative_one(self, x_initial, y_initial, x_final, y_final):
        # Clamp coordinates to grid bounds
        x_initial = np.clip(x_initial, 0, 299)
        y_initial = np.clip(y_initial, 0, 299)
        x_final = np.clip(x_final, 0, 299)
        y_final = np.clip(y_final, 0, 299)

        # Ensure correct ordering
        x_min, x_max = sorted([x_initial, x_final])
        y_min, y_max = sorted([y_initial, y_final])

        # Extract region
        region = self.grid_2d[y_min:y_max+1, x_min:x_max+1]

        # Check if all values are -1
        return np.all(region == -1)

    def sector_min(self, scan, deg_half_width, center_rad=0.0):

        # return min value
        w = math.radians(deg_half_width)
        amin, ainc = scan.angle_min, scan.angle_increment

        def idx(angle):
            return max(0, min(len(scan.ranges)-1, int(round((angle - amin)/ainc))))
        
        i0, i1 = idx(center_rad - w), idx(center_rad + w)

        if i1 < i0:
            i0, i1 = i1, i0

        vals = [r for r in scan.ranges[i0:i1+1] if scan.range_min < r < scan.range_max]
        return min(vals) if vals else float('inf')

        # helper to get left and right distances for the hallway centering
    def side_distances(self):
        scan = self.last_scan
        if scan is None:
            return float('inf'), float('inf')

        # lidar yaw offset is already in front_center_rad (-30deg)
        left_center = self.front_center_rad + math.pi / 2.0
        right_center = self.front_center_rad - math.pi / 2.0

        half_width_deg = 25.0

        left_dist = self.sector_min(scan, half_width_deg, left_center)
        right_dist = self.sector_min(scan, half_width_deg, right_center)

        return left_dist, right_dist
        # helper to get angular command to center in hallway
    def center_angular_cmd(self, left_dist, right_dist):
        max_side = 6.0
        if not math.isfinite(left_dist):
            left_dist = max_side
        if not math.isfinite(right_dist):
            right_dist = max_side

        # lidar is ~0.15m to the right of robot center
        d = 0.15
        bias = 2.0 * d # at true center, L - R ≈ bias

        err = (left_dist - right_dist) - bias

        k_p = 0.3
        w = k_p * err

        # clamp
        w = max(min(w, 0.6), -0.6)
        return w

    def map_callback(self, msg: OccupancyGrid):
        width = msg.info.width      # number of columns
        height = msg.info.height    # number of rows

        # Convert to NumPy and reshape back to 2D
        self.grid_2d = np.array(msg.data).reshape(height, width)

    def on_tick(self):

       # figure out if we currently have good lidar data
        have_scan = (
            (self.last_scan is not None) and
            (self.last_count is not None) and
            (self.last_count > 0)
        )

        # startup / sim just launched / lidar not ready yet 
        if (not have_scan) and (self.state == 'forward') and (self.back_start_time is None):

            ts = TwistStamped()
            ts.header.stamp = self.get_clock().now().to_msg()
            ts.header.frame_id = 'base_link'
            ts.twist.linear.x = 0.0
            ts.twist.angular.z = 0.0
            self.get_logger().info('waiting for /scan (startup)...')
            self.cmd_pub.publish(ts)

            return

        # lidar failure after we've already been running 
        if not have_scan:
            self.state = 'stop'

        # dist ahead
        if have_scan:
            self.front_min = self.sector_min(
                self.last_scan,
                self.front_deg,
                self.front_center_rad
            )

            self.get_logger().info(f'front_min: {self.front_min:.2f} m')

        else:
            # lidar is failed, pretend infinite clear ahead
            self.front_min = float('inf')

        ts = TwistStamped()
        ts.header.stamp = self.get_clock().now().to_msg()
        ts.header.frame_id = 'base_link'

        farbox = self.area_has_100(170, 146, 172, 154)
        closebox = self.area_has_100(151, 146, 160, 154)

        if farbox:
            self.get_logger().info('obstacle detected in farbox')
        
        if closebox:
            self.get_logger().info('obstacle detected in closebox')

        if self.state == 'forward':

            if farbox and self.stage == 1:
                ts.twist.linear.x = 0.0 
                ts.twist.angular.z = 0.0
                self.state = 'turn'
                self.stage = 2
                #self.get_logger().info(f'Blocked: front_min={self.front_min:.2f} m -> STOP')

            elif closebox and self.stage == 3:
                ts.twist.linear.x = 0.0 
                ts.twist.angular.z = 0.0
                self.state = 'turn'
                self.stage = 4
                self.get_logger().info('state 4 activated')
                #self.get_logger().info(f'Blocked: front_min={self.front_min:.2f} m -> STOP')

            else:
                left_dist, right_dist = self.side_distances()
                w_center = self.center_angular_cmd(left_dist, right_dist)

                ts.twist.linear.x = 0.75 # forward 0.75m/s
                ts.twist.angular.z = w_center
                self.get_logger().info(f'forward center: L={left_dist:.2f} R={right_dist:.2f} w={w_center:.2f}')

        elif self.state == 'turn':
            self.direction = 'angled'
            if not farbox and self.stage == 2:
                self.state = 'forward'
                self.stage = 3
                self.get_logger().info('moving forward')
            elif not farbox and self.stage == 4 and not self.all_cells_negative_one(170, 146, 172, 154):
                self.state = 'forward'
                self.stage = 5
                self.get_logger().info('state 5 activated')
            else:
                ts.twist.linear.x = 0.0
                if self.stage == 2:
                    ts.twist.angular.z = self.turn_speed
                    self.get_logger().info(f'turning counter-clockwise')

                elif self.stage == 4:
                    ts.twist.angular.z = self.turn_speed_negative
                    self.get_logger().info(f'turning clockwise')

        elif self.state == 'stop':
            ts.twist.linear.x = 0.0
            ts.twist.angular.z = 0.0
            self.get_logger().info('STOP state')

        self.cmd_pub.publish(ts)



def main():

    rclpy.init()

    node = BumpAndGoNode()

    try:

        rclpy.spin(node)

    finally:

        node.destroy_node()

        rclpy.shutdown()
