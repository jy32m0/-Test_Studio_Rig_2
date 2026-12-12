"""
test_studio_rig_2.py

Blender 5.3.0 (bpy) script that builds a simple studio rig inside a
"Test_Studio_Rig" collection:

  1. A 50 mm, f/2.8 camera framed vertically (9:16) at (0, -3.2, 1.25),
     aimed with a TRACK_TO constraint at an Empty target at (0, 0, 1.0),
     with depth of field focused on that target.
  2. Three-point Area lighting, every light aimed at the target:
       - Key : 450 W, warm (1.0, 0.92, 0.82), 1.2 m square,        at (-2.2, -2.0, 2.4)
       - Fill: 140 W, cool (0.85, 0.92, 1.0), 1.8 m square,        at ( 2.4, -1.8, 1.4)
       - Rim : 320 W, white,                  0.4 m x 1.6 m rect,  at ( 0.8,  2.2, 2.3)
  3. Cycles GPU render settings: 1080 x 1920, 24 fps, 128 samples,
     denoising on, AgX view transform with the Medium High Contrast look.

Re-running the script is safe: it clears the rig collection and rebuilds it,
so nothing is duplicated. Objects outside the collection are left alone.

Run from Blender's Text Editor, or headless:
    blender --background --python test_studio_rig_2.py
"""

import bpy
from mathutils import Vector

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

COLLECTION_NAME = "Test_Studio_Rig"
PREFIX = "Test_Studio_Rig"

TARGET_LOCATION = (0.0, 0.0, 1.0)

CAMERA = {
    "location": (0.0, -3.2, 1.25),
    "lens_mm": 50.0,
    "fstop": 2.8,
    "sensor_width_mm": 36.0,
}

LIGHTS = (
    {
        "name": "Key",
        "location": (-2.2, -2.0, 2.4),
        "energy_w": 450.0,
        "color": (1.0, 0.92, 0.82),
        "shape": "SQUARE",
        "size": 1.2,
    },
    {
        "name": "Fill",
        "location": (2.4, -1.8, 1.4),
        "energy_w": 140.0,
        "color": (0.85, 0.92, 1.0),
        "shape": "SQUARE",
        "size": 1.8,
    },
    {
        "name": "Rim",
        "location": (0.8, 2.2, 2.3),
        "energy_w": 320.0,
        "color": (1.0, 1.0, 1.0),
        "shape": "RECTANGLE",
        "size": 0.4,    # local X
        "size_y": 1.6,  # local Y
    },
)

RENDER = {
    "resolution": (1080, 1920),
    "fps": 24,
    "samples": 128,
    "view_transform": "AgX",
    "look": "AgX - Medium High Contrast",
}

# Tried in order; the first backend with a usable GPU wins.
GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_rig_collection(scene, name):
    """Return the rig collection, creating it and linking it to the scene if needed."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def clear_collection(coll):
    """Delete every object in the collection, plus its now-unused camera/light data."""
    for obj in list(coll.all_objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
            elif isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)


def remove_stale(name, datablocks):
    """Remove a leftover datablock with this exact name so new ones keep clean names."""
    block = datablocks.get(name)
    if block is not None:
        datablocks.remove(block)


def new_object(coll, name, data=None):
    remove_stale(name, bpy.data.objects)
    obj = bpy.data.objects.new(name, data)
    coll.objects.link(obj)
    return obj


def aim_at(obj, target):
    """Point the object's -Z axis at the target, keeping +Y up."""
    con = obj.constraints.new(type="TRACK_TO")
    con.name = "Aim_At_Target"
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    return con


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_target(coll):
    target = new_object(coll, f"{PREFIX}_Target")
    target.empty_display_type = "PLAIN_AXES"
    target.empty_display_size = 0.25
    target.location = TARGET_LOCATION
    return target


def build_camera(coll, target, scene):
    name = f"{PREFIX}_Camera"
    remove_stale(name, bpy.data.cameras)
    cam_data = bpy.data.cameras.new(name)
    cam_data.type = "PERSP"
    cam_data.lens_unit = "MILLIMETERS"
    cam_data.lens = CAMERA["lens_mm"]
    cam_data.sensor_fit = "AUTO"  # sensor width spans the longer (vertical) side
    cam_data.sensor_width = CAMERA["sensor_width_mm"]
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0

    # Depth of field so f/2.8 actually shows in the render.
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = target
    cam_data.dof.aperture_fstop = CAMERA["fstop"]

    cam = new_object(coll, name, cam_data)
    cam.location = CAMERA["location"]
    aim_at(cam, target)
    scene.camera = cam
    return cam


def build_light(coll, target, spec):
    name = f"{PREFIX}_{spec['name']}_Light"
    remove_stale(name, bpy.data.lights)
    light_data = bpy.data.lights.new(name, type="AREA")
    light_data.energy = spec["energy_w"]
    light_data.color = spec["color"]
    light_data.shape = spec["shape"]
    light_data.size = spec["size"]
    if spec["shape"] in {"RECTANGLE", "ELLIPSE"}:
        light_data.size_y = spec["size_y"]

    light = new_object(coll, name, light_data)
    light.location = spec["location"]
    aim_at(light, target)
    return light


# ---------------------------------------------------------------------------
# Render settings
# ---------------------------------------------------------------------------

def enable_gpu():
    """Turn on the first available GPU backend in Cycles preferences.

    Returns the backend name, or None if no GPU could be found (headless
    machines, or builds without GPU support). Rendering then falls back to CPU.
    """
    addon = bpy.context.preferences.addons.get("cycles")
    if addon is None:
        return None
    prefs = addon.preferences

    for backend in GPU_BACKENDS:
        try:
            prefs.compute_device_type = backend
        except (TypeError, ValueError):
            continue  # backend not offered by this build/OS
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if not gpus:
            continue
        for device in prefs.devices:
            device.use = device.type == backend
        return backend

    prefs.compute_device_type = "NONE"
    return None


def configure_render(scene):
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = RENDER["resolution"]
    render.resolution_percentage = 100
    render.pixel_aspect_x = 1.0
    render.pixel_aspect_y = 1.0
    render.fps = RENDER["fps"]
    render.fps_base = 1.0

    cycles = scene.cycles
    backend = enable_gpu()
    cycles.device = "GPU" if backend else "CPU"
    cycles.samples = RENDER["samples"]
    cycles.use_denoising = True

    view = scene.view_settings
    view.view_transform = RENDER["view_transform"]
    view.look = RENDER["look"]
    view.exposure = 0.0
    view.gamma = 1.0

    if backend:
        print(f"[{PREFIX}] Cycles rendering on GPU ({backend}).")
    else:
        print(f"[{PREFIX}] No GPU found; Cycles device set to CPU.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    scene = bpy.context.scene
    coll = get_rig_collection(scene, COLLECTION_NAME)
    clear_collection(coll)

    target = build_target(coll)
    build_camera(coll, target, scene)
    for spec in LIGHTS:
        build_light(coll, target, spec)

    configure_render(scene)
    bpy.context.view_layer.update()
    print(f"[{PREFIX}] Built {len(coll.objects)} objects in '{coll.name}'.")


if __name__ == "__main__":
    main()
