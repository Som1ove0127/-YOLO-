"""Build the original 3D kitchen in Blender and render eight scripted states.

Run with Blender's Python, for example blender --background --python this.py --
--output outputs/kitchen-3d --blend outputs/kitchen-3d/kitchen.blend.
For the optional standby animation use --motion --width 960 --samples 10
--output outputs/kitchen-motion. Copy kitchen-loop.mp4 to src/stove_guard/web/static.
No external models, textures, fonts or network access are required.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/kitchen-3d"))
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--web", action="store_true", help="Export the articulated GLB for the interactive console")
    parser.add_argument("--motion", action="store_true", help="Render the silent standby loop only")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    args.output.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    if args.web:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from export_kitchen_web import export_scene
        export_scene(args.output, bake=not args.preview)
        if args.blend:
            args.blend.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))
        return
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.seed = 42
    scene.cycles.use_animated_seed = False
    try:
        preferences = bpy.context.preferences.addons["cycles"].preferences
        preferences.compute_device_type = "OPTIX"
        preferences.get_devices()
        for device in preferences.devices:
            device.use = device.type == "OPTIX"
        if any(d.use for d in preferences.devices):
            scene.cycles.device = "GPU"
    except Exception as exc:
        print("GPU unavailable, using CPU", str(exc))
    scene.render.resolution_x = args.width
    scene.render.resolution_y = round(args.width * 9 / 16)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    scene.world.color = (.22, .25, .29)
    groups = {"flame": [], "cookware": [], "person": []}

    def material(name, colour, metallic=0, roughness=.45, emission=0):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*colour, 1)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if emission:
            bsdf.inputs["Emission Color"].default_value = (*colour, 1)
            bsdf.inputs["Emission Strength"].default_value = emission
        return mat

    m = {
        "wall": material("Warm porcelain", (.69, .72, .70), roughness=.75),
        "floor": material("Oak floor", (.30, .20, .13), roughness=.65),
        "cabinet": material("Sage cabinet lacquer", (.18, .25, .23), roughness=.38),
        "edge": material("Cabinet dark reveals", (.045, .065, .060)),
        "stone": material("Honed light stone", (.67, .69, .66), roughness=.33),
        "steel": material("Brushed stainless steel", (.53, .57, .59), .88, .27),
        "iron": material("Cast iron", (.026, .031, .032), .55, .48),
        "glass": material("Black ceramic hob", (.012, .022, .026), .3, .16),
        "oven": material("Oven glass", (.018, .027, .034), .5, .22),
        "wood": material("Walnut utensils", (.22, .10, .043), roughness=.5),
        "white": material("Ceramic white", (.8, .81, .76), roughness=.22),
        "oil": material("Olive glass", (.15, .21, .055), .08, .21),
        "leaf": material("Herb leaves", (.095, .24, .085), roughness=.65),
        "tomato": material("Ripe tomato", (.50, .034, .017), roughness=.28),
        "skin": material("Skin", (.53, .31, .21), roughness=.62),
        "shirt": material("Cook teal shirt", (.12, .29, .32), roughness=.8),
        "apron": material("Canvas apron", (.51, .46, .34), roughness=.9),
        "trousers": material("Charcoal trousers", (.035, .051, .061), roughness=.85),
        "hair": material("Dark hair", (.025, .018, .014), roughness=.8),
        "blue": material("Gas blue outer flame", (.008, .10, .8), roughness=.3, emission=2.2),
        "core": material("Gas cyan core", (.035, .55, 1), roughness=.2, emission=3),
    }
    # Procedural texture belongs to surfaces, never changes between frames.
    for name, scale, strength in (("stone", 65, .08), ("wall", 90, .035), ("floor", 5, .12)):
        nodes = m[name].node_tree.nodes
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = scale
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = strength
        bump.inputs["Distance"].default_value = .015
        m[name].node_tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        m[name].node_tree.links.new(bump.outputs["Normal"], nodes.get("Principled BSDF").inputs["Normal"])

    def finish(obj, name, mat, group=None, smooth=False):
        obj.name = name
        obj.data.materials.append(m[mat])
        if smooth:
            for polygon in obj.data.polygons:
                polygon.use_smooth = True
        if group:
            groups[group].append(obj)
        return obj

    def cube(name, loc, size, mat, bevel=.015, group=None):
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        obj = bpy.context.object
        obj.dimensions = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if bevel:
            mod = obj.modifiers.new("Manufactured edge radius", "BEVEL")
            mod.width, mod.segments = bevel, 3
            obj.modifiers.new("Weighted surface normals", "WEIGHTED_NORMAL")
        return finish(obj, name, mat, group)

    def cylinder(name, loc, radius, depth, mat, group=None):
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=radius, depth=depth, location=loc)
        obj = bpy.context.object
        mod = obj.modifiers.new("Rounded rim", "BEVEL")
        mod.width, mod.segments = .006, 3
        obj.modifiers.new("Surface normals", "WEIGHTED_NORMAL")
        return finish(obj, name, mat, group, True)

    def sphere(name, loc, size, mat, group=None):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1, location=loc)
        obj = bpy.context.object
        obj.scale = size
        return finish(obj, name, mat, group, True)

    def tube(name, points, radius, mat, group=None):
        curve = bpy.data.curves.new(name, "CURVE")
        curve.dimensions, curve.bevel_depth, curve.bevel_resolution = "3D", radius, 4
        spline = curve.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for p, xyz in zip(spline.points, points):
            p.co = (*xyz, 1)
        obj = bpy.data.objects.new(name, curve)
        scene.collection.objects.link(obj)
        return finish(obj, name, mat, group)

    def ring(name, loc, major, minor, mat, group=None):
        bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=12,
                                        location=loc, major_radius=major, minor_radius=minor)
        return finish(bpy.context.object, name, mat, group, True)

    cube("Room floor", (0, -.6, -.055), (6.8, 5.2, .1), "floor", .01)
    for x in range(-8, 9):
        cube("Oak board joint", (x * .36, -.6, .001), (.003, 5.2, .002), "wood", 0)
    cube("Back wall", (0, 1.2, 1.65), (5.3, .12, 3.3), "wall")
    cube("Left return wall", (-2.62, .55, 1.65), (.12, 1.4, 3.3), "wall")
    cube("Cabinet carcass", (0, .55, .47), (4.8, 1.05, .90), "edge")
    cube("Recessed plinth", (0, .60, .07), (4.65, .92, .14), "edge")
    cube("Stone countertop", (0, .53, .97), (4.94, 1.18, .075), "stone", .018)
    for x, width in ((-1.91, .84), (-1.02, .84), (.02, 1.12), (1.13, .96), (2.09, .84)):
        if x == .02:
            continue
        cube("Inset cabinet door", (x, -.001, .49), (width, .055, .75), "cabinet", .008)
        tube("Brass cabinet pull", [(x - .13, -.045, .78), (x + .13, -.045, .78)], .009, "steel")
    # Ceramic backsplash with real grout geometry.
    for row in range(4):
        for col in range(13):
            x = -2.39 + col * .4 + (row % 2) * .2
            if x > 2.4:
                continue
            cube("Backsplash tile", (x, 1.125, 1.10 + row * .18), (.392, .025, .172), "stone", .004)
    for x in (-1.78, -1.10, 1.45, 2.13):
        cube("Upper cabinet", (x, .96, 2.25), (.66, .42, .80), "cabinet", .012)
        tube("Upper cabinet pull", [(x + .22, .73, 2.09), (x + .22, .73, 2.27)], .007, "steel")
    cube("Cooker hood", (.15, .78, 1.98), (1.15, .67, .11), "steel", .025)
    cube("Hood chimney", (.15, 1.0, 2.42), (.47, .35, .80), "steel")
    cube("Hood underside", (.15, .72, 1.921), (.89, .39, .012), "iron", .005)
    # Oven front, seals, handle, four physical control knobs.
    cube("Oven steel front", (.02, -.041, .51), (1.10, .06, .77), "steel")
    cube("Oven glass window", (.02, -.079, .44), (.93, .016, .47), "oven", .025)
    cube("Oven interior highlight", (.02, -.09, .48), (.66, .005, .18), "iron", .01)
    tube("Oven handle", [(-.39, -.145, .72), (.43, -.145, .72)], .022, "steel")
    for x in (-.34, -.10, .14, .38):
        knob = cylinder("Oven control", (x, -.10, .83), .037, .035, "iron")
        knob.rotation_euler[0] = math.pi / 2
    cube("Ceramic glass hob", (.15, .43, 1.022), (1.18, .86, .025), "glass", .025)
    burner = (-.11, .17, 1.05)
    for x in (-.11, .52):
        for y in (.17, .69):
            cylinder("Burner base", (x, y, 1.05), .155, .025, "steel")
            cylinder("Burner cap", (x, y, 1.075), .105, .025, "iron")
            ring("Burner port ring", (x, y, 1.071), .119, .007, "iron")
            for angle in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
                ux, uy = math.cos(angle), math.sin(angle)
                tube("Cast iron pan support", [(x + ux * .21, y + uy * .21, 1.06),
                     (x + ux * .15, y + uy * .15, 1.13), (x + ux * .075, y + uy * .075, 1.13)], .012, "iron")
    # Lathed open saucepan with a real wall, bottom, rolled rim and loop handles.
    px, py = burner[:2]
    profile = [(0, 1.134), (.22, 1.134), (.237, 1.15), (.244, 1.40),
               (.234, 1.41), (.227, 1.16), (0, 1.16)]
    verts = [(px + radius * math.cos(j * math.tau / 96), py + radius * math.sin(j * math.tau / 96), z)
             for radius, z in profile for j in range(96)]
    faces = []
    for i in range(len(profile) - 1):
        for j in range(96):
            faces.append((i * 96 + j, i * 96 + (j + 1) % 96, (i + 1) * 96 + (j + 1) % 96, (i + 1) * 96 + j))
    mesh = bpy.data.meshes.new("Saucepan revolved profile")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Stainless saucepan", mesh)
    scene.collection.objects.link(obj)
    finish(obj, obj.name, "steel", "cookware", True)
    ring("Rolled saucepan rim", (px, py, 1.402), .239, .009, "steel", "cookware")
    for direction in (-1, 1):
        x = px + direction * .235
        tube("Saucepan loop handle", [(x, py - .09, 1.33), (x + direction * .12, py - .09, 1.33),
             (x + direction * .14, py + .09, 1.33), (x, py + .09, 1.33)], .014, "steel", "cookware")
    # Each blue flame is a three-dimensional tapered mesh with a separate core.
    for i in range(24):
        angle = math.tau * i / 24
        x, y = px + .127 * math.cos(angle), py + .127 * math.sin(angle)
        for scale, mat in ((1, "blue"), (.48, "core")):
            height = (.07 + .016 * math.sin(i * 2.3)) * scale
            bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=.014 * scale, radius2=.001,
                                            depth=height, location=(x, y, 1.087 + height / 2))
            flame = finish(bpy.context.object, "Blue gas flame", mat, "flame", True)
            flame.rotation_euler[0] = math.sin(angle) * .13
            flame.rotation_euler[1] = -math.cos(angle) * .13
    # Worktop objects, all modelled here.
    cube("End grain chopping board", (1.44, .31, 1.025), (.67, .47, .04), "wood", .035)
    for x in (1.26, 1.39, 1.52):
        sphere("Tomato", (x, .32, 1.096), (.06, .06, .055), "tomato")
    cylinder("Utensil crock", (1.79, .88, 1.13), .11, .25, "white")
    for i in range(3):
        x = 1.73 + i * .055
        tube("Wood spoon stem", [(x, .87, 1.14), (x + .035, .89, 1.49)], .010, "wood")
        sphere("Wood spoon bowl", (x + .035, .89, 1.49), (.035, .012, .06), "wood")
    cylinder("Oil bottle", (1.18, .95, 1.18), .062, .34, "oil")
    cylinder("Oil bottle neck", (1.18, .95, 1.39), .027, .12, "oil")
    cylinder("Oil cap", (1.18, .95, 1.46), .030, .04, "iron")
    # Sink inset, rounded basin and arched faucet.
    cube("Sink rim", (-1.53, .57, 1.015), (.79, .64, .02), "steel", .08)
    cube("Sink dark basin", (-1.53, .57, 1.029), (.65, .50, .018), "iron", .09)
    cube("Sink basin bottom", (-1.53, .59, 1.038), (.49, .32, .008), "steel", .06)
    tube("Curved faucet", [(-1.53, .96, 1.03 + i * .025) for i in range(12)] +
         [(-1.53, .85 + .11 * math.cos(i * math.pi / 16), 1.305 + .11 * math.sin(i * math.pi / 16)) for i in range(17)], .019, "steel")
    cylinder("Herb pot", (2.18, .87, 1.10), .115, .18, "white")
    for i in range(12):
        angle = i * 2.4
        z = 1.25 + .07 * math.sin(i)
        x, y = 2.18 + .11 * math.cos(angle), .87 + .10 * math.sin(angle)
        tube("Herb stalk", [(2.18, .87, 1.17), (x, y, z)], .004, "leaf")
        leaf = sphere("Basil leaf", (x, y, z), (.06, .025, .014), "leaf")
        leaf.rotation_euler = (.3, .4, angle)
    # Model every front-facing feature along local +Y, then rotate the entire
    # cook toward the saucepan. Independent head/body rotations caused the old
    # backward-facing pose, so all parts share this one transform.
    hx, hy = -.55, -.48
    def loft(name, sections, mat):
        vertices = [(hx + rx * math.cos(j * math.tau / 48),
                     hy + cy + ry * math.sin(j * math.tau / 48), z)
                    for z, rx, ry, cy in sections for j in range(48)]
        faces = [(i * 48 + j, i * 48 + (j + 1) % 48,
                  (i + 1) * 48 + (j + 1) % 48, (i + 1) * 48 + j)
                 for i in range(len(sections) - 1) for j in range(48)]
        faces.extend([tuple(reversed(range(48))),
                      tuple((len(sections) - 1) * 48 + j for j in range(48))])
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return finish(obj, name, mat, "person", True)

    def limb(name, a, b, radius, mat, end_radius=None):
        a, b = Vector(a), Vector(b)
        end_radius = radius * .86 if end_radius is None else end_radius
        bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=radius,
                                        radius2=end_radius, depth=(b - a).length,
                                        location=(a + b) / 2)
        obj = finish(bpy.context.object, name, mat, "person", True)
        obj.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
        for point, r in ((a, radius), (b, end_radius)):
            sphere(name + " joint", point, (r, r, r), mat, "person")
        return obj
    for side in (-1, 1):
        hip = (hx + side * .095, hy, .87)
        knee = (hx + side * .11, hy + .018, .49)
        ankle = (hx + side * .12, hy, .115)
        limb("Trouser thigh", hip, knee, .077, "trousers", .066)
        limb("Trouser calf", knee, ankle, .065, "trousers", .049)
        cube("Shoe sole", (ankle[0], hy + .055, .025), (.135, .255, .035), "iron", .015, "person")
        sphere("Shoe toe", (ankle[0], hy + .065, .062), (.067, .128, .043), "hair", "person")
        sphere("Shoe heel", (ankle[0], hy - .018, .087), (.061, .065, .058), "hair", "person")
    loft("Trouser waist", [(.82, .154, .105, 0), (.96, .165, .112, 0)], "trousers")
    loft("Tailored shirt torso", [(.94, .164, .112, 0), (1.06, .166, .117, .005),
         (1.25, .190, .127, .018), (1.38, .202, .113, .025),
         (1.435, .13, .083, .028), (1.46, .06, .055, .028)], "shirt")
    # A connected cloth surface follows the front of the torso and hangs down
    # as a tapered skirt. It is intentionally open at the back, with waist ties.
    apron_rows = [(1.365, .095, .133), (1.24, .123, .151),
                  (1.10, .158, .140), (.94, .175, .128), (.77, .185, .133)]
    vertices = [(hx + width * u, hy + front - .036 * u * u, z)
                for z, width, front in apron_rows for u in (-1, -.5, 0, .5, 1)]
    faces = [(r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c + 1, (r + 1) * 5 + c)
             for r in range(4) for c in range(4)]
    mesh = bpy.data.meshes.new("Apron cloth panels")
    mesh.from_pydata(vertices, [], faces)
    apron = bpy.data.objects.new("Canvas apron", mesh)
    scene.collection.objects.link(apron)
    finish(apron, apron.name, "apron", "person", True)
    apron.modifiers.new("Cloth thickness", "SOLIDIFY").thickness = .004
    for side in (-1, 1):
        tube("Apron neck strap", [(hx + side * .085, hy + .128, 1.36),
             (hx + side * .065, hy + .025, 1.468),
             (hx + side * .055, hy - .05, 1.43)], .008, "apron", "person")
    tube("Apron waist tie", [(hx - .16, hy + .10, 1.10), (hx - .177, hy, 1.10),
         (hx - .12, hy - .109, 1.10), (hx, hy - .12, 1.10),
         (hx + .12, hy - .109, 1.10), (hx + .177, hy, 1.10),
         (hx + .16, hy + .10, 1.10)], .008, "apron", "person")
    tube("Apron back tie ends", [(hx, hy - .125, 1.10),
         (hx + .055, hy - .135, 1.065), (hx + .035, hy - .137, .98)], .008, "apron", "person")
    tube("Apron pocket seam", [(hx - .065, hy + .149, 1.16),
         (hx - .063, hy + .149, 1.08), (hx + .063, hy + .149, 1.08),
         (hx + .065, hy + .149, 1.16)], .002, "wood", "person")
    cylinder("Neck", (hx, hy + .028, 1.49), .049, .105, "skin", "person")
    head_start = len(groups["person"])
    sphere("Head", (hx, hy + .034, 1.635), (.092, .10, .125), "skin", "person")
    sphere("Jaw", (hx, hy + .060, 1.572), (.069, .070, .058), "skin", "person")
    # One scalp shell with a higher front hairline and lower nape.
    hair_vertices = []
    for row in range(17):
        for j in range(48):
            angle = j * math.tau / 48
            edge = 1.49 - .43 * math.sin(angle)
            polar = .001 + (edge - .001) * row / 16
            hair_vertices.append((hx + .095 * math.sin(polar) * math.cos(angle),
                                  hy + .030 + .104 * math.sin(polar) * math.sin(angle),
                                  1.644 + .123 * math.cos(polar)))
    hair_faces = [(r * 48 + j, r * 48 + (j + 1) % 48,
                   (r + 1) * 48 + (j + 1) % 48, (r + 1) * 48 + j)
                  for r in range(16) for j in range(48)]
    hair_mesh = bpy.data.meshes.new("Scalp with front hairline")
    hair_mesh.from_pydata(hair_vertices, [], hair_faces)
    hair = bpy.data.objects.new("Short hair", hair_mesh)
    scene.collection.objects.link(hair)
    finish(hair, hair.name, "hair", "person", True)
    sphere("Nose", (hx, hy + .139, 1.63), (.017, .023, .025), "skin", "person")
    tube("Mouth", [(hx - .018, hy + .129, 1.598),
         (hx + .018, hy + .129, 1.598)], .002, "wood", "person")
    for side in (-1, 1):
        sphere("Ear", (hx + side * .092, hy + .024, 1.63), (.016, .023, .030), "skin", "person")
        sphere("Eye", (hx + side * .035, hy + .128, 1.657), (.007, .004, .005), "hair", "person")
    bpy.context.view_layer.update()
    from mathutils import Matrix
    head_pivot = Vector((hx, hy + .028, 1.51))
    head_tilt = Matrix.Translation(head_pivot) @ Matrix.Rotation(-.20, 4, "X") @ Matrix.Translation(-head_pivot)
    for part in groups["person"][head_start:]:
        part.matrix_world = head_tilt @ part.matrix_world
    for side in (-1, 1):
        shoulder = (hx + side * .185, hy + .023, 1.365)
        sleeve_end = (hx + side * .235, hy + .055, 1.245)
        elbow = (hx + side * .25, hy + .10, 1.14)
        wrist = (hx + side * .20, hy + .35, 1.17)
        limb("Shirt sleeve", shoulder, sleeve_end, .073, "shirt", .060)
        limb("Upper arm", sleeve_end, elbow, .047, "skin", .039)
        limb("Forearm", elbow, wrist, .041, "skin", .029)
        sphere("Hand", (wrist[0], wrist[1] + .037, wrist[2]), (.035, .066, .024), "skin", "person")
        sphere("Thumb", (wrist[0] - side * .033, wrist[1] + .026, wrist[2] - .008),
               (.015, .033, .016), "skin", "person")

    bpy.context.view_layer.update()
    rig = bpy.data.objects.new("Cook shared forward axis", None)
    scene.collection.objects.link(rig)
    rig.location = (hx, hy, 0)
    bpy.context.view_layer.update()
    for part in groups["person"]:
        world = part.matrix_world.copy()
        part.parent = rig
        part.matrix_world = world
    cook_heading = -math.atan2(px - hx, py - hy)
    rig.rotation_euler.z = cook_heading
    bpy.context.view_layer.update()
    forward = rig.matrix_world.to_3x3() @ Vector((0, 1, 0))
    target = Vector((px - hx, py - hy, 0)).normalized()
    assert forward.normalized().dot(target) > .9999, "Cook must face the saucepan"

    bpy.ops.object.camera_add(location=(4.5, -6.8, 4.15))
    camera = bpy.context.object
    camera.rotation_euler = (Vector((0, .30, 1.12)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type, camera.data.lens = "PERSP", 48
    scene.camera = camera
    def light(name, loc, energy, size, colour, target):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.shape, data.size, data.color = energy, "DISK", size, colour
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    light("Large daylight window", (-3, -3, 5), 650, 4, (.88, .94, 1), (0, .3, 1))
    light("Ceiling soft light", (2, 1, 4), 420, 3, (1, .90, .78), (0, .3, 1))
    light("Front fill", (3, -4, 2), 180, 3, (.85, .92, 1), (0, .3, 1))
    light("Hood work light", (.15, .6, 1.91), 18, .7, (1, .90, .75), (.15, .3, 1))
    bpy.context.view_layer.update()
    if args.blend:
        args.blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))

    if args.motion:
        # This camera move is exclusively a cover. Rule playback uses the
        # locked camera and projected boxes calculated below.
        for part in groups["person"]:
            part.hide_render = True
        scene.render.use_persistent_data = True
        scene.render.fps = 20
        scene.frame_start, scene.frame_end = 1, 160
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.ffmpeg.audio_codec = "NONE"
        scene.render.filepath = str((args.output / "kitchen-loop.mp4").resolve())
        scene.cycles.max_bounces = 4
        camera.data.lens = 52
        jets = [(part, part.location.z - 1.087) for part in groups["flame"]]

        def pose(scene, *_):
            phase = math.tau * (scene.frame_current - 1) / scene.frame_end
            angle = .52 + .18 * math.sin(phase)
            focus = Vector((px + .24, py + .04, 1.23))
            distance = 4.25 + .51 * math.cos(phase)
            camera.location = focus + Vector((distance * math.sin(angle),
                                              -distance * math.cos(angle),
                                              1.55 + .41 * math.cos(phase)))
            camera.rotation_euler = (focus - camera.location).to_track_quat("-Z", "Y").to_euler()
            for i, (jet, half_height) in enumerate(jets):
                position = i // 2
                scale = 1 + .14 * math.sin(phase * 17 + position) + .08 * math.cos(phase * 29 + position * 2)
                jet.scale.z = scale
                jet.location.z = 1.087 + half_height * scale

        bpy.app.handlers.frame_change_pre.append(pose)
        try:
            bpy.ops.render.render(animation=True)
        finally:
            bpy.app.handlers.frame_change_pre.remove(pose)
        return

    def bounds(objects):
        coordinates = [world_to_camera_view(scene, camera, obj.matrix_world @ Vector(corner))
                       for obj in objects for corner in obj.bound_box]
        return [max(0, min(c.x for c in coordinates)), max(0, 1 - max(c.y for c in coordinates)),
                min(1, max(c.x for c in coordinates)), min(1, 1 - min(c.y for c in coordinates))]
    boxes = {label: bounds(objects) for label, objects in groups.items()}
    manifest = {"renderer": "Blender " + bpy.app.version_string, "engine": "Cycles",
                "samples": args.samples, "seed": 42, "size": [scene.render.resolution_x, scene.render.resolution_y],
                "purpose": "Original scripted rule demonstration. No model inference or experimental data.",
                "person_pose": {"local_forward": "+Y", "heading_radians": cook_heading,
                                "faces_target": "primary saucepan", "forward_dot_target": forward.dot(target)},
                "boxes_normalized": boxes, "states": {}}
    combinations = [(1, 1, 1)] if args.preview else itertools.product((0, 1), repeat=3)
    for fire, pot, person in combinations:
        key = f"{fire}{pot}{person}"
        for label, enabled in (("flame", fire), ("cookware", pot), ("person", person)):
            for obj in groups[label]:
                obj.hide_render = not enabled
        scene.render.filepath = str((args.output / f"state_{key}.png").resolve())
        bpy.ops.render.render(write_still=True)
        manifest["states"][key] = f"state_{key}.webp"
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("KITCHEN RENDER COMPLETE", args.output.resolve())


if __name__ == "__main__":
    main()
