from PIL import Image
import numpy as np
import cv2
#import matplotlib.pyplot as plt
import trimesh

image = Image.open("../assets/cats.jpg").convert("RGB")

# Convert RGB to grayscale
rgb = np.asarray(image, dtype=np.float32)

gray = (
    0.299 * rgb[:, :, 0] +
    0.587 * rgb[:, :, 1] +
    0.114 * rgb[:, :, 2]
)

# Normalize brightness
low = np.percentile(gray, 1)
high = np.percentile(gray, 99.9)

brightness = np.clip(
    (gray - low) / (high - low),
    0, 1
)

# Separate diffuse structures and stars
diffuse = cv2.GaussianBlur(
    brightness,
    (0, 0),
    sigmaX=4
)

stars = np.maximum(brightness - diffuse, 0)

# Adjust contrast independently
diffuse = diffuse ** 0.7
stars = stars ** 0.7

# Combine the two layers
height = diffuse * 3 + stars * 1.5

# Normalize the resulting height map
height /= height.max()

# Convert to physical heights (mm)
max_height = 3.0
height *= max_height

scale = 0.4

height = cv2.resize(
    height,
    None,
    fx=scale,
    fy=scale,
    interpolation=cv2.INTER_AREA
)

map_height, map_width = height.shape

model_width = 100.0
model_height = model_width * map_height / map_width
base_thickness = 2.0

# Generate top vertices
vertices = []

for y in range(map_height):
    for x in range(map_width):
        px = x / (map_width - 1) * model_width
        py = y / (map_height - 1) * model_height
        pz = height[y, x] + base_thickness

        vertices.append([px, py, pz])

top_vertices = np.array(vertices)

# Generate bottom vertices
bottom_vertices = top_vertices.copy()
bottom_vertices[:, 2] = 0

vertices = np.vstack([top_vertices, bottom_vertices])

offset = len(top_vertices)

# Generate top faces
faces = []

for y in range(map_height - 1):
    for x in range(map_width - 1):

        a = y * map_width + x
        b = a + 1
        c = a + map_width
        d = c + 1

        # Counter-clockwise winding (positive Z)
        faces.append([a, b, c])
        faces.append([b, d, c])

faces = np.array(faces)

# Generate bottom faces (reverse winding)
bottom_faces = faces[:, ::-1] + offset

faces = np.vstack([faces, bottom_faces])

# Generate side walls
side_faces = []

def add_side(a, b):
    # Reverse winding relative to the original implementation
    side_faces.append([a, b + offset, b])
    side_faces.append([a, a + offset, b + offset])


# Top and bottom edges
for x in range(map_width - 1):
    add_side(x, x + 1)

    add_side(
        (map_height - 1) * map_width + x + 1,
        (map_height - 1) * map_width + x
    )

# Left and right edges
for y in range(map_height - 1):
    add_side(
        (y + 1) * map_width,
        y * map_width
    )

    add_side(
        y * map_width + map_width - 1,
        (y + 1) * map_width + map_width - 1
    )

# IMPORTANT: Actually add the side faces!
faces = np.vstack([faces, side_faces])

# Create mesh
mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=True
)

print("Watertight:", mesh.is_watertight)
print("Winding consistent:", mesh.is_winding_consistent)
print("Volume:", mesh.volume)

mesh.export("Dcats.stl")