"""Blender-only builder. Run build_demo_kitchen.py with --web and --output."""
import math

import bpy
from mathutils import Matrix, Vector


def export_scene(output, groups, rig, sphere, cylinder, material):
    """Batch the room by material and keep moving parts in their local frames."""
    enamel = material("Paprika", (.59, .102, .018), .18, .24)
    for obj in groups["cookware"]:
        if obj.name.startswith("Stainless saucepan"):
            obj.data.materials.append(enamel)
            for face in obj.data.polygons:
                if face.index < 288:
                    face.material_index = 1
        obj.location.z += .022
    for obj in list(bpy.context.scene.objects):
        if obj.name.startswith(("Basil leaf", "Herb pot", "Herb stalk")):
            obj.location.x -= 3.18
            obj.location.y -= .13
            if obj.name.startswith("Basil"):
                obj.scale *= 1.45
        if obj.name.startswith(("Tomato", "End grain")):
            obj.location.x -= .255
            obj.location.y -= .065
        if obj.name.startswith(("Wood spoon", "Utensil crock")):
            obj.location.x -= .52
        if obj.name.startswith(("Oil bottle", "Oil cap")):
            obj.location.x -= .285
        if obj.name.startswith("Cast iron pan support"):
            for point in obj.data.splines[0].points[1:]:
                point.co.z += .022
    for i in range(3):
        for j in range(5):
            a = j * math.tau / 5
            leaf = sphere("Calyx", (1.005+i*.13+.011*math.cos(a), .255+.011*math.sin(a), 1.15),
                          (.016, .005, .0025), "leaf")
            leaf.rotation_euler = (.2, .2, a)
    for x, r in ((-.60, .077), (-.425, .06)):
        cylinder("Jar", (x, .90, 1.007+r*1.35), r, r*2.7, "white")
        cylinder("Lid", (x, .90, 1.016+r*2.7), r*1.04, .022, "wood")

    bpy.context.view_layer.update()
    inv = rig.matrix_world.inverted()
    def part(obj):
        if obj in groups["cookware"]:
            return "pot", Matrix.Translation((.11, -.17, -1.156))
        if obj not in groups["person"]:
            return "room", Matrix.Identity(4)
        side = "L" if (inv @ obj.matrix_world.translation).x < 0 else "R"
        for family, key in ((("Trouser thigh",), "thigh"), (("Trouser calf",), "calf"),
                            (("Shoe",), "shoe"), (("Shirt sleeve", "Upper arm"), "arm"),
                            (("Forearm", "Hand", "Thumb"), "forearm")):
            if obj.name.startswith(family):
                return key + side, inv
        return "body", inv

    # Convert curves and apply bevels before batching to retain the edge highlights.
    batches = {}
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in list(bpy.context.scene.objects):
        if obj.type not in {"MESH", "CURVE"} or obj in groups["flame"]:
            continue
        name, transform = part(obj)
        mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph))
        mesh.transform(transform @ obj.matrix_world)
        item = bpy.data.objects.new("part", mesh)
        bpy.context.scene.collection.objects.link(item)
        batches.setdefault(name, []).append(item)
    joined = []
    for name, items in batches.items():
        bpy.ops.object.select_all(action="DESELECT")
        for item in items:
            item.select_set(True)
        bpy.context.view_layer.objects.active = items[0]
        bpy.ops.object.join()
        items[0].name = name
        joined.append(items[0])
    bpy.ops.object.select_all(action="DESELECT")
    for item in joined:
        item.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str((output / "kitchen.glb").resolve()), export_format="GLB",
                              export_yup=True, use_selection=True, export_animations=False,
                              export_texcoords=False, export_normals=True, export_tangents=False)
