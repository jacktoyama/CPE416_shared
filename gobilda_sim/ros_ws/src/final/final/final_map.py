import rclpy
import numpy as np
from rclpy.node import Node

# Needed imports
from math import cos, sin, isfinite, pi
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Pose, Point, Quaternion

# docker network ls
# docker stop sim_test novnc
# docker rm sim_test novnc
# docker network rm ros

# docker network create ros
# make novnc
# make bash NAME=sim_test
# cd gobilda_sim
# colcon build --symlink-install
# source install/setup.bash
# ros2 launch ros_gz_example_bringup diff_drive.launch.py

# Another terminal:
# docker exec -it sim_test bash
# cd gobilda_sim/ros_ws
# colcon build --symlink-install
# source install/setup.bash
# source /opt/ros/humble/setup.bash
# ros2 run final map

class LocalCostmap(Node):
    def __init__(self):
        super().__init__('local_costmap')
        print("init")

        # init scan
        self.subscriber_ = self.create_subscription(LaserScan, '/scan', self.laser_callback, 10)
        self.publisher_ = self.create_publisher(OccupancyGrid, '/occupancy_grid', 10)
        self.last_scan = None

        # Map config
        self.map_width = 300            # cells
        self.map_height = 300           # cells
        self.map_resolution = 0.05      # resolution * cells  => 15 m x 15 m map

        # Occupancy conventions
        self.UNKNOWN = -1
        self.FREE = 0
        self.OCCUPIED = 100
        self.ANGLEOFFSET = 0

        # Outgoing OccupancyGrid message (we'll fill .info and .header)
        self.publish_map = OccupancyGrid()
        self._init_map_info()

        # Precompute robot's cell (center of grid)
        self.cx = self.map_width // 2
        self.cy = self.map_height // 2

        # initialize 2d array with correct data type
        self.cell_2d_array = np.full((300, 300), -1, dtype=np.int8)

    ''' Initialize static OccupancyGrid.info and origin so the robot is at the map center. '''
    def _init_map_info(self):
        self.publish_map.info.resolution = self.map_resolution
        self.publish_map.info.width = self.map_width
        self.publish_map.info.height = self.map_height
        self.publish_map.data = [self.UNKNOWN] * (90000)

        # Place (0,0) of the grid so that the robot (base frame origin) is at the center cell.
        # That means the map origin (bottom-left corner in world coords) is shifted negative by half-size.
        origin = Pose()
        origin.position.x = - (self.map_width * self.map_resolution) / 2.0
        origin.position.y = - (self.map_height * self.map_resolution) / 2.0
        origin.position.z = 0.0
        origin.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        self.publish_map.info.origin = origin

        self.publish_map.header.stamp = self.get_clock().now().to_msg()
        self.publish_map.header.frame_id = 'base_link'
        self.publisher_.publish(self.publish_map)

    ''' Location relative to robot (M) -> map indices (mx, my). Returns None if out of bounds. '''
    def world_to_map(self, x_m, y_m):
        # robot is always at (150,150) the center of the grid (0-300,0-300)
        # convert meters to cells: divide by resolution (0.05m per cell)
        #print(x_m)
        mx = int(self.cx + x_m / self.map_resolution)
        my = int(self.cy + y_m / self.map_resolution)
        # if outside the map bounds, return None
        return mx, my

    # Bresenham's Line Algorithm: marks cells as free up to (but not including) the obstacle
    def bresenham_line_algorithm(self, x0, y0, x1, y1):
        dx = abs(x1 - x0)
        sx = 1 if x0 < x1 else -1
        dy = -abs(y1 - y0)
        sy = 1 if y0 < y1 else -1
        error = dx + dy

        
        while True:    
            # Mark current cell as free (will be overwritten to obstacle later if needed)
            if 0 <= x0 < 300 and 0 <= y0 < 300:
                self.cell_2d_array[y0, x0] = self.FREE
                
            # Check if we've reached the endpoint
            if x0 == x1 and y0 == y1:
                break
                
            e2 = error * 2
            if e2 >= dy:
                error = error + dy
                x0 = x0 + sx
            if e2 <= dx:
                error = error + dx
                y0 = y0 + sy

    ''' Cache the most recent LaserScan'''
    def laser_callback(self, msg: LaserScan):
        self.last_scan = msg
        self.build_occupancy_grid()

    
    def fill_area(self, x_initial, y_initial, x_final, y_final):
        x_initial = np.clip(x_initial, 0, 299)
        y_initial = np.clip(y_initial, 0, 299)
        x_final = np.clip(x_final, 0, 299)
        y_final = np.clip(y_final, 0, 299)

        x_start, x_end = sorted([x_initial, x_final])
        y_start, y_end = sorted([y_initial, y_final])

        self.cell_2d_array[y_start:y_end+1, x_start:x_end+1] = 100

    ''' Build and Publish the Occupancy Grid from the most recent LiDAR Scan '''
    def build_occupancy_grid(self):
        if self.last_scan is None:
            return
            
        # Reset the grid for fresh scan
        self.cell_2d_array.fill(-1)
        
        scan = self.last_scan
        
        max_usable_range = 11  # Maximum range for the map
        
        for i in range(len(scan.ranges)):
            range_val = scan.ranges[i]
            
            # Calculate angle for this beam
            angle = scan.angle_min + i * scan.angle_increment

            # Handle invalid or infinite readings
            if not isfinite(range_val) or range_val < 0.0:
                # For infinite readings, raytrace to max range with no obstacle at the end
                x_m = max_usable_range * cos(angle + self.ANGLEOFFSET)
                y_m = max_usable_range * sin(angle + self.ANGLEOFFSET)
                coords = self.world_to_map(x_m, y_m)
                # if coords is not None:
                x_cell, y_cell = coords
                #     # Just raytrace free cells, no obstacle
                self.bresenham_line_algorithm(150, 150, x_cell, y_cell)
            else:
                # Valid reading - there's an obstacle
                    
                # Convert polar to Cartesian
                x_m = range_val * cos(angle + self.ANGLEOFFSET)
                y_m = range_val * sin(angle + self.ANGLEOFFSET)
                
                # Convert to grid coordinates
                coords = self.world_to_map(x_m, y_m)
                x_cell, y_cell = coords

                print(f"obstacle found at ({x_cell},{y_cell})")

                self.bresenham_line_algorithm(150, 150, x_cell, y_cell)
                #set endpoint to be an obstacle
                if 0 <= x_cell < 300 and 0 <= y_cell < 300:
                    print("obstacle added to array")
                    self.cell_2d_array[y_cell, x_cell] = self.OCCUPIED
                    # Mark the endpoint as obstacle
        
        #self.fill_area(210, 135, 230, 165)


        # Flatten and convert to list for publishing
        flattened = self.cell_2d_array.flatten()
        self.publish_map.data = [int(x) for x in flattened]
        
        # Update and publish
        self.publish_map.header.stamp = self.get_clock().now().to_msg()
        self.publish_map.header.frame_id = 'diff_drive/lidar_link'
        self.publisher_.publish(self.publish_map)


def main(args=None):
    rclpy.init(args=args)
    
    local_costmap = LocalCostmap()
    rclpy.spin(local_costmap)
    
    local_costmap.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()