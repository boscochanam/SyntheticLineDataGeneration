import cv2
import numpy as np
import random
import os
import math

OUTPUT_DIR = "synthetic_wires_dataset_final_v6"
NUM_IMAGES = 20
IMAGE_SIZE = (640, 640)
NUM_COMPONENTS = (4, 8)
SAFE_BUFFER = 15

os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "labels"), exist_ok=True)

# ==========================================
# 1. GEOMETRY HELPERS
# ==========================================
def intersect(A, B, C, D):
    def ccw(p1, p2, p3):
        return (p3[1]-p1[1]) * (p2[0]-p1[0]) > (p2[1]-p1[1]) * (p3[0]-p1[0])
    return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)

def line_rect_intersection(p1, p2, rect):
    rx, ry, rw, rh = rect
    tl, tr = (rx, ry), (rx + rw, ry)
    bl, br = (rx, ry + rh), (rx + rw, ry + rh)
    return intersect(p1, p2, tl, br) or intersect(p1, p2, tr, bl)

def get_bezier_curve(p0, p1, control_scale=0.15, num_points=40):
    p0 = np.array(p0, dtype=float)
    p1 = np.array(p1, dtype=float)
    vec = p1 - p0
    dist = np.linalg.norm(vec)
    if dist == 0: return np.array([p0, p1], dtype=np.int32)

    perp = np.array([-vec[1], vec[0]]) / dist
    curve_direction = random.choice([1, -1])
    offset = dist * control_scale * random.uniform(0.3, 1.0) * curve_direction
    control_point = (p0 + p1) / 2 + perp * offset

    t = np.linspace(0, 1, num_points)[:, None]
    points = (1-t)**2 * p0 + 2*(1-t)*t * control_point + t**2 * p1

    jitter = np.random.normal(0, 0.4, points.shape)
    points += jitter
    return points.astype(np.int32)

# ==========================================
# 2. NOISE & TEXTURE GENERATORS (UPDATED)
# ==========================================
def apply_unruled_background(canvas):
    h, w, _ = canvas.shape
    base_tone = random.randint(230, 255)
    tint = np.random.randint(-5, 5, 3)
    paper_color = np.clip([base_tone + tint[0], base_tone + tint[1], base_tone + tint[2]], 220, 255)
    canvas[:] = paper_color

    # Base Noise
    noise = np.random.normal(0, 3, (h, w, 3)).astype(np.uint8)
    canvas = cv2.add(canvas, noise)

    # Lighting Gradient
    X, Y = np.meshgrid(np.arange(w), np.arange(h))
    a, b = random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5)
    gradient = a*X + b*Y
    gradient = (gradient - gradient.min()) / (gradient.max() - gradient.min())
    gradient = 0.85 + (0.15 * gradient)
    gradient = np.dstack([gradient]*3)

    return (canvas.astype(float) * gradient).astype(np.uint8)

def add_paper_imperfections(canvas):
    """Adds splats, dust, and distinct stray lines."""
    h, w = canvas.shape[:2]

    # 1. Ink Splats (Blobs)
    for _ in range(random.randint(0, 2)):
        radius = random.randint(2, 8)
        cx, cy = random.randint(0, w), random.randint(0, h)
        tone = random.randint(100, 180) # Faint grey
        overlay = canvas.copy()
        cv2.circle(overlay, (cx, cy), radius, (tone, tone, tone), -1)
        overlay = cv2.GaussianBlur(overlay, (15, 15), 0)
        cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)

    # 2. Dust/Grit (Salt & Pepper)
    for _ in range(random.randint(30, 80)):
        x, y = random.randint(0, w-1), random.randint(0, h-1)
        color = random.randint(80, 150)
        canvas[y, x] = (color, color, color)

    # 3. STRAY MARKS (The requested "Thin Actual Lines")
    # A mix of hairs, pen slips, and faint scratches
    num_marks = random.randint(5, 15)
    for _ in range(num_marks):
        mark_type = random.choice(["hair", "slip", "ghost"])

        sx, sy = random.randint(0, w), random.randint(0, h)

        if mark_type == "hair":
            # Tiny, curvy, very thin
            ex = sx + random.randint(-20, 20)
            ey = sy + random.randint(-20, 20)
            # Control point for curve
            cx = (sx + ex)//2 + random.randint(-5, 5)
            cy = (sy + ey)//2 + random.randint(-5, 5)
            pts = np.array([[sx, sy], [cx, cy], [ex, ey]], np.int32)
            pts = pts.reshape((-1, 1, 2))
            # Draw faint grey
            color = (random.randint(100, 160),)*3
            cv2.polylines(canvas, [pts], False, color, 1, cv2.LINE_AA)

        elif mark_type == "slip":
            # Sharp, straight, short 1px line
            length = random.randint(5, 15)
            angle = random.uniform(0, 2*math.pi)
            ex = int(sx + length * math.cos(angle))
            ey = int(sy + length * math.sin(angle))
            # Draw slightly darker but still noise
            color = (random.randint(80, 140),)*3
            cv2.line(canvas, (sx, sy), (ex, ey), color, 1, cv2.LINE_AA)

        elif mark_type == "ghost":
            # Long, straight, extremely faint (erased guide line)
            ex = sx + random.randint(-100, 100)
            ey = sy + random.randint(-100, 100)
            # Create overlay for transparency
            overlay = canvas.copy()
            cv2.line(overlay, (sx, sy), (ex, ey), (150, 150, 150), 1, cv2.LINE_AA)
            # Blend at 15% opacity
            cv2.addWeighted(overlay, 0.15, canvas, 0.85, 0, canvas)

    return canvas

def apply_texture_mask(stroke_layer, intensity=0.5):
    if intensity <= 0.05: return stroke_layer
    h, w = stroke_layer.shape[:2]
    noise = np.random.randint(0, 255, (h, w), dtype=np.uint8)
    mask = (noise > (255 * intensity)).astype(np.uint8)
    mask_3c = np.dstack([mask]*3)
    return cv2.multiply(stroke_layer, mask_3c)

# ==========================================
# 3. DRAWING LOGIC (With Texture Control)
# ==========================================
def draw_tool_stroke(canvas, points, tool_type):
    stroke_layer = np.zeros_like(canvas)

    # Pencil: High Grain, Faint
    if tool_type == "pencil":
        c = random.randint(90, 130)
        color = (c, c, c)
        cv2.polylines(stroke_layer, [points], False, color, 1, cv2.LINE_AA)
        textured = apply_texture_mask(stroke_layer, intensity=0.65)
        mask = np.any(textured > 0, axis=-1)
        canvas[mask] = cv2.addWeighted(canvas[mask], 0.4, textured[mask], 0.6, 0)

    # Ballpoint: Scratchy, Thin, Railroads
    elif tool_type == "ballpoint":
        if random.random() > 0.5: # Blue
            base_color = (random.randint(120, 160), random.randint(0, 30), random.randint(0, 30))
        else: # Black
            c = random.randint(20, 60); base_color = (c, c, c)

        # Railroad effect
        for i in range(len(points) - 1):
            if random.random() < 0.02: continue
            p1, p2 = tuple(points[i]), tuple(points[i+1])
            cv2.line(stroke_layer, p1, p2, base_color, 1, cv2.LINE_AA)
            if random.random() < 0.3: # Second faint rail
                off = random.randint(-1, 1)
                cv2.line(stroke_layer, (p1[0]+off, p1[1]+off), (p2[0]+off, p2[1]+off), base_color, 1, cv2.LINE_AA)

        textured = apply_texture_mask(stroke_layer, intensity=0.3)
        mask = np.any(textured > 0, axis=-1)
        canvas[mask] = textured[mask]

    # Gel/Marker: Solid, Wet
    elif tool_type == "gel":
        c = random.randint(0, 40)
        color = (c, c, c)
        thickness = random.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0]
        cv2.polylines(stroke_layer, [points], False, color, thickness, cv2.LINE_AA)
        mask = np.any(stroke_layer > 0, axis=-1)
        canvas[mask] = stroke_layer[mask]

# ==========================================
# 4. MAIN GENERATOR
# ==========================================
def generate_sample(img_id):
    canvas = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)

    # 1. Background + NOISE (Trash/Stray Marks)
    canvas = apply_unruled_background(canvas)
    canvas = add_paper_imperfections(canvas) # <-- Added Stray Marks Here

    # 2. Components
    components = []
    attempts = 0
    while len(components) < random.randint(*NUM_COMPONENTS) and attempts < 200:
        w, h = random.randint(50, 130), random.randint(50, 130)
        x, y = random.randint(10, IMAGE_SIZE[0]-w-10), random.randint(10, IMAGE_SIZE[1]-h-10)
        new_rect = (x, y, w, h)
        overlap = False
        for (ex, ey, ew, eh) in components:
            if (x < ex+ew+15 and x+w+15 > ex and y < ey+eh+15 and y+h+15 > ey):
                overlap = True; break
        if not overlap: components.append(new_rect)
        attempts += 1

    if len(components) < 2: return

    # 3. Connections
    potential_edges = []
    comp_centers = [(c[0]+c[2]//2, c[1]+c[3]//2) for c in components]
    for i in range(len(components)):
        for j in range(i + 1, len(components)):
            dist = math.hypot(comp_centers[i][0]-comp_centers[j][0], comp_centers[i][1]-comp_centers[j][1])
            potential_edges.append({'u': i, 'v': j, 'dist': dist})
    potential_edges.sort(key=lambda x: x['dist'])

    accepted_edges = []
    for edge in potential_edges:
        u, v = edge['u'], edge['v']
        rect_u, rect_v = components[u], components[v]
        p1 = (rect_u[0] + rect_u[2]//2 + random.randint(-15,15), rect_u[1] + rect_u[3]//2 + random.randint(-15,15))
        p2 = (rect_v[0] + rect_v[2]//2 + random.randint(-15,15), rect_v[1] + rect_v[3]//2 + random.randint(-15,15))

        clean = True
        for exist in accepted_edges:
            if intersect(p1, p2, exist['p1'], exist['p2']): clean = False; break
        for k, rect in enumerate(components):
            if k == u or k == v: continue
            if line_rect_intersection(p1, p2, rect): clean = False; break

        if clean: accepted_edges.append({'u':u, 'v':v, 'p1':p1, 'p2':p2})

    # 4. Draw Wires & Annotate
    annotations = []
    for edge in accepted_edges:
        p1, p2 = edge['p1'], edge['p2']
        vec = np.array(p2) - np.array(p1)
        length = np.linalg.norm(vec)
        if length == 0: continue
        dir_vec = vec / length

        # Human Imperfection (Overshoot/Undershoot)
        draw_p1 = np.array(p1) - dir_vec * random.uniform(-5, 10)
        draw_p2 = np.array(p2) + dir_vec * random.uniform(-5, 10)

        path = get_bezier_curve(draw_p1, draw_p2)
        tool = random.choices(["gel", "ballpoint", "pencil"], weights=[0.4, 0.4, 0.2])[0]
        draw_tool_stroke(canvas, path, tool)

        # Pose Labels (Left-to-Right Sort)
        if p1[0] < p2[0]: kpts = [p1, p2]
        else: kpts = [p2, p1]

        xs, ys = path[:, 0], path[:, 1]
        bx, by = (np.min(xs)+np.max(xs))/2, (np.min(ys)+np.max(ys))/2
        bw, bh = np.max(xs)-np.min(xs)+10, np.max(ys)-np.min(ys)+10
        Iw, Ih = IMAGE_SIZE
        ann = [0, bx/Iw, by/Ih, bw/Iw, bh/Ih, kpts[0][0]/Iw, kpts[0][1]/Ih, 2, kpts[1][0]/Iw, kpts[1][1]/Ih, 2]
        annotations.append(" ".join(map(str, ann)))

    # 5. Draw Occlusions (Pure White)
    for (x, y, w, h) in components:
        cv2.rectangle(canvas, (x, y), (x+w, y+h), (255, 255, 255), -1)

    # Save
    cv2.imwrite(os.path.join(OUTPUT_DIR, "images", f"{img_id}.jpg"), canvas)
    with open(os.path.join(OUTPUT_DIR, "labels", f"{img_id}.txt"), "w") as f:
        f.write("\n".join(annotations))
    print(f"Saved {img_id}.jpg")

for i in range(NUM_IMAGES):
    generate_sample(i)