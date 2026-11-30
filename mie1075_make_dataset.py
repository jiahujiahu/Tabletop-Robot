"""Generate 180 labelled synthetic RGB images for the MIE 1075 proposal.

Colab: !python mie1075_make_dataset.py --out /content/mie1075_dataset
The generated labels use YOLO's normalized class x_center y_center width height.
Object IDs from PyBullet's segmentation image are used ONLY to create labels,
not as input to the object detector during training or evaluation.
"""

import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import pybullet as p
import pybullet_data

### defines the dimensions of the images that PyBullet's virtual camera will capture
W, H = 640, 480

### the height of the tabletop in the PyBullet simulation (measured in metres)
TABLE_Z = 0.63

### categories of the objects that the model needs to recognize (class 0, class 1, class 2)
CLASSES = ("cup", "bottle", "box")

### specifications determining how the objects will physically and visually appear in the PyBullet simulation 
### item: (shape, radius, height, (RGBA colors)) with raddius and height in metres
SPECS = {
    "cup": ("cylinder", 0.032, 0.080, (0.15, 0.48, 0.90, 1)),
    "bottle": ("cylinder", 0.022, 0.135, (0.22, 0.72, 0.50, 1)),
    "box": ("box", 0.035, 0.070, (0.85, 0.44, 0.28, 1)),
}

### creates a 3D object inside the PyBullet simulation (can create a cup, bottle or box)
def create_target(name, x, y, yaw):
    """
    The function creates a 3D object (cup, bottle, or box) in the PyBullet simulation using the object's predefined 
    specifications in SPECS. It takes four parameters: name specifies the type of object to create, x and y specify the object's 
    position on the tabletop in meters, and yaw specifies its rotation around the vertical Z-axis in radians. The function 
    creates both the object's collision shape (for physical interactions) and visual shape (for appearance), combines them into a 
    PyBullet body, and returns the object's body ID.
    """
    
    ### retrieving the specifications of the object from the SPECS dictionary and assigning them to the four variables
    shape, radius, height, color = SPECS[name]
    
    ### a cup or a bottle
    if shape == "cylinder":
        ### collision shape is telling PyBullet how an object physically interacts with its surroundings
        collision = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height)
        
        ### visual shape is telling PyBullet how to display that object
        visual = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=color)
        
    ### a box
    else:
        ### PyBullet uses dimensions measured from the center to the edges, thus /2
        half = (radius, radius, height / 2)
        
        ### collision shape is telling PyBullet how an object physically interacts with its surroundings
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        
        ### visual shape is telling PyBullet how to display that object
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
    
    ### combines the collision and visual shapes into a PyBullet body
    ### assigning its mass, position, and orientation, and returns the ID of the created body
    return p.createMultiBody(baseMass=0,                                            ### means static, object  won't move
                             baseCollisionShapeIndex=collision,                     ### defining the collision shape to use
                             baseVisualShapeIndex=visual,                           ### defining the visual shape to use
                             basePosition=(x, y, TABLE_Z + height / 2 + 0.004),     ### the object's position in 3D space
                             baseOrientation=p.getQuaternionFromEuler((0, 0, yaw))) ### sets the object's rotation orientation

### randomize the virtual camera's position
def render(rng):
    """
    The function takes a random number generator (`rng`) as input to slightly randomize the virtual camera's position. It then 
    captures an image of the PyBullet scene and processes the captured data into an RGB color image, a depth buffer, and a 
    segmentation mask. It returns all three outputs for later use in object detection and 3D localization.
    """
    
    ### the 3D position of the virtual camera [x, y, z]
    eye = [0.55 + rng.uniform(-0.07, 0.07),
           -0.50 + rng.uniform(-0.08, 0.08),
           1.55 + rng.uniform(-0.08, 0.08)]
    
    ### the camera's view matrix which tells PyBullet how the camera is positioned and oriented when looking at the scene
    view = p.computeViewMatrix(eye, [0.52, 0.00, TABLE_Z], [0, 0, 1])
    
    ### determines how the 3D scene is projected onto the 2D image
    proj = p.computeProjectionMatrixFOV(60, W / H, 0.1, 3.0)
    
    ### tells PyBullet to capture an image using the virtual camera, savinig the rgba color, depth, and segmentation info
    _, _, rgba, depth, segmentation = p.getCameraImage(W, H, viewMatrix=view, projectionMatrix=proj, renderer=p.ER_TINY_RENDERER)
    
    ### converts the captured image data into a properly shaped NumPy array and extracts the RGB channels
    rgb = np.asarray(rgba, dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
    
    ### converts the segmentation data into a 2D NumPy array containing the object-identification values for each pixel
    mask = np.asarray(segmentation, dtype=np.int32).reshape(H, W)
    
    ### returning the RGB color image, segmentation mask and depth info
    return rgb, mask, depth


def box_from_mask(mask, body_id):
    """
    The function takes a segmentation mask and a specific object's ID as inputs. It identifies all pixels belonging to that 
    object, calculates the object's bounding-box coordinates, and returns the bounding box. If fewer than 25 pixels belong to the 
    object, it returns None to avoid generating a bounding box for an object that is too small to detect reliably
    """
    
    ### finds all pixels in the segmentation mask that belong to the specified object ID 
    ### and stores their row (Y) and column (X) coordinates in ys and xs, respectively
    ys, xs = np.where(mask == body_id)
    
    ### checks whether the object has fewer than 25 pixels and ignores them
    ### if it occupies too few pixels, it might be too small to generate a reliable bounding box
    if len(xs) < 25:
        return None
    
    ### calculate and return the bounding box coordinates surrounding the object
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def main():
    """
    The function runs the entire dataset-generation process. It sets up the output folders and PyBullet simulation, creates 
    objects, captures images, generates YOLO labels, and saves everything into the appropriate folders
    """
    
    ap = argparse.ArgumentParser()                                           ### creating an argument parser
    ap.add_argument("--out", type=Path, default=Path("mie1075_dataset"))     ### setting the output directory
    ap.add_argument("--per-class", type=int, default=60)                     ### setting the number of images per class
    ap.add_argument("--seed", type=int, default=1075)                        ### setting the random seed
    args = ap.parse_args()                                                   ### where parser reads the arguments 
    
    if args.per_class < 20:                        ### checks that at least 20 images are generated per class
        ap.error("Use at least 20 images per class so each split has examples.")
    root = args.out.resolve()                      ### converts the output directory into an absolute path
    rng = random.Random(args.seed)                 ### creates a random number generator using the specified seed
    
    ### creating the train, validation, and test folders for images and labels
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
    
    ### creating the YOLO dataset configuration file, telling YOLO where to find the dataset images and what the class names are
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\n"
        "test: images/test\nnames:\n  0: cup\n  1: bottle\n  2: box\n",
        encoding="utf-8")
    
    ### connects Python script to the PyBullet physics simulation
    client = p.connect(p.DIRECT)
    
    ### checking whether PyBullet connected successfully
    if client < 0:
        raise RuntimeError("Could not start PyBullet")
    ### 
    try:
        ### Set the PyBullet search path (helps PyBullet find that file without us having to provide its full directory)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        
        ### loading the plane (underneath the table) into the PyBullet environment
        p.loadURDF("plane.urdf")
        
        ### creating the table's collision shape (a rectangular box representing the table)
        table_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=(0.52, 0.47, TABLE_Z / 2))
        
        ### creates the visual representation of the table
        table_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=(0.52, 0.47, TABLE_Z / 2), rgbaColor=(0.7, 0.7, 0.7, 1))
        
        ### combines the table's collision and visual shapes and positions it.
        table = p.createMultiBody(0, table_col, table_vis, basePosition=(0.48, 0.05, TABLE_Z / 2))
        
        ### loading the Franka Panda robot with a fixed base
        robot = p.loadURDF("franka_panda/panda.urdf", (0, 0, TABLE_Z), useFixedBase=True)
        
        
        ### set the main robot joints (there a seven here)
        for joint, q in enumerate((0, -0.5, 0, -2.0, 0, 1.5, 0.8)):
            p.resetJointState(robot, joint, q)
        
        ### set the gripper joints (9 and 10 are the two finger joints of the Panda gripper)
        for joint in (9, 10):
            p.resetJointState(robot, joint, 0.04)
        
        ### looping through each object class, defining the class ID and the and the class name
        for cls, name in enumerate(CLASSES):
            
            ### looping through each image for each class specified above
            for i in range(args.per_class):
                
                ### split by generated scene, not by near-duplicate video frame
                ratio = i / args.per_class
                
                ### dataset is divided approximately into 70% training data, 15% validation data, 15% testing data
                split = "train" if ratio < 0.70 else ("val" if ratio < 0.85 else "test")
                
                ### randomizing the table colour to give YOLO model images with slightly different backgrounds
                p.changeVisualShape(table, -1, rgbaColor=(*rng.choice(
                    ((0.72, 0.72, 0.69), (0.55, 0.58, 0.62), (0.76, 0.69, 0.57))), 1))
                
                ### creating an object in a random position and orientation
                body = create_target(name, rng.uniform(0.40, 0.72), rng.uniform(-0.23, 0.13), rng.uniform(-3.14, 3.14))
                
                ### capturing the image 
                rgb, mask, depth = render(rng)
                
                ### calculating the images' bounding box
                bbox = box_from_mask(mask, body)
                
                ### checking whether the object is visible
                if bbox is None:
                    p.removeBody(body)
                    raise RuntimeError(f"Object {name} invisible in scene {i}; adjust camera/placement")
                
                ### converting the bounding box coordinates into YOLO format
                x1, y1, x2, y2 = bbox                             ### unpacks the four bounding box coordinates
                xc, yc = (x1 + x2) / (2 * W), (y1 + y2) / (2 * H) ### calculate bounding box centre (normalized by img W & H)
                bw, bh = (x2 - x1) / W, (y2 - y1) / H             ### calculate normalized width and height of the bounding box
                
                ### creating a filename and saving the RGB image
                stem = f"{name}_{i:03d}"                             ### create filename based on object's class and image number
                Image.fromarray(rgb).save(root / "images" / split / (stem + ".png"))        ### saves the RGB image as a PNG file
                (root / "labels" / split / (stem + ".txt")).write_text(
                    f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")       ### save the YOLO label
                
                ### Save a preview image (with a red rectangle around the object) for each object class
                if i == 0:
                    preview = Image.fromarray(rgb)                                  ### converts the RGB array into a PIL image
                    ImageDraw.Draw(preview).rectangle(bbox, outline="red", width=3) ### draws a red rectangle around the object
                    preview.save(root / f"preview_{name}.png")                      ### saves the preview image
                
                ### remove the object and finish the loops (script generates one object per scene)
                p.removeBody(body)    
                
            ### prints a message after finishing all images for the current class
            print(f"{name}: {args.per_class} images")
        
        ### prints the location where the completed dataset was saved
        print(f"Dataset saved to {root}")
    
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
