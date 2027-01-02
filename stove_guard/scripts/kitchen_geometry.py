"""Procedural Blender geometry in metres. Z is up, the cook faces local +Y."""
from collections import defaultdict
from math import sin, cos, pi, tau, sqrt
from mathutils import Vector, Euler
from mathutils.bvhtree import BVHTree
import bpy

# sRGB swatches, metalness, perceptual roughness
PALETTE = {
    'limewash': ('dedacf', 0, .87), 'grout': ('bcb5a9', 0, .92),
    'tile': ('eee9db', 0, .24), 'stone': ('ece6d9', 0, .34),
    'sage': ('557669', .02, .4), 'pine': ('354f45', 0, .46),
    'walnut': ('995d36', 0, .43), 'ash': ('cb9764', 0, .45),
    'steel': ('c2c3bf', .82, .27), 'brass': ('dcab68', .83, .27),
    'iron': ('262931', .45, .55), 'glass': ('131f25', .32, .15),
    'enamel': ('da4917', .18, .21), 'gasket': ('180f0c', .05, .55),
    'china': ('fff6e3', 0, .25), 'olive': ('57632b', .11, .19),
    'herb': ('518033', 0, .64), 'tomato': ('c52a11', .02, .26),
    'linen': ('f2e4cd', 0, .86), 'weave': ('24635d', 0, .85),
    'skin': ('d69a78', 0, .6), 'hair': ('37221e', 0, .59),
    'denim': ('343b45', 0, .82), 'leather': ('7c4024', 0, .56),
    'daylight': ('f7f7f3', 0, .68),
    'lip': ('ab574a', 0, .6), 'light': ('fff0ce', 0, .22)
}


class Shapes:
    def __init__(self):
        self.part = 'room'
        self.data = defaultdict(lambda: [[], [], [], [], []])
        self.transform = None

    def mesh(self, mat, points, faces, tint=1., smooth=True):
        verts, polys, slots, colors, shading = self.data[self.part]
        b = len(verts)
        verts.extend(self.transform @ Vector(p) if self.transform else Vector(p) for p in points)
        polys.extend(tuple(b+i for i in f) for f in faces)
        slots.extend([mat]*len(faces))
        colors.extend([tint]*len(points))
        shading.extend([smooth]*len(faces))

    def skin(self, mat, rings, tint=1., caps=False, closed=True, smooth=True):
        n = len(rings[0])
        faces = [(a+j, a+(j+1)%n, a+n+(j+1)%n, a+n+j)
                 for a in range(0, (len(rings)-1)*n, n) for j in range(n if closed else n-1)]
        if caps:
            end = (len(rings)-1)*n
            faces.extend([tuple(reversed(range(n))), tuple(range(end, end+n))])
        self.mesh(mat, [p for row in rings for p in row], faces, tint, smooth)

    def loft(self, mat, origin, sections, n=24, tint=1., rot=None, caps=True):
        # (height, half width, half depth, forward offset, lateral offset)
        c = Vector(origin)
        rotation = Euler(rot).to_matrix() if rot else None
        rows = []
        for z, rx, ry, dy, dx in sections:
            row = []
            for j in range(n):
                a = tau*j/n
                p = Vector((dx+rx*cos(a), dy+ry*sin(a), z))
                row.append(c+(rotation @ p if rotation else p))
            rows.append(row)
        self.skin(mat, rows, tint, caps)

    def lathe(self, mat, origin, profile, n=32, tint=1., rot=None):
        self.loft(mat, origin, [(z, max(r,.00005), max(r,.00005), 0, 0) for r,z in profile],
                  n, tint, rot)

    def ball(self, mat, origin, radii, tint=1., rot=None, n=16):
        angles = [-pi/2+.012+(pi-.024)*i/(n//2) for i in range(n//2+1)]
        self.loft(mat, origin, [(radii[2]*sin(a), radii[0]*cos(a), radii[1]*cos(a), 0, 0)
                                for a in angles], n, tint, rot)

    def box(self, mat, center, size, radius=.002, tint=1., rot=None, bevel=None):
        # Rounded rectangular cross sections with a separate lip on the top and bottom.
        x,y,h = (d/2 for d in size)
        r = min(radius,x*.99,y*.99)
        b = min(bevel if bevel is not None else r*.65, r*.96, h*.95)
        rotation = Euler(rot).to_matrix() if rot else None
        rings = []
        steps = 4 if r>.008 else 2
        sections = [(-h,b),(-h+b*.27,b*.27),(-h+b,0),(h-b,0),(h-b*.27,b*.27),(h,b)]
        if radius==0:
            sections = [(-h,0),(h,0)]
            steps = 0
        for z,d in sections:
            ring = []
            for i,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
                for j in range(steps+1):
                    a = (i+j/max(1,steps))*pi/2
                    p = Vector(((x-r)*sx+(r-d)*cos(a),(y-r)*sy+(r-d)*sin(a),z))
                    ring.append(Vector(center)+(rotation @ p if rot else p))
            rings.append(ring)
        self.skin(mat,rings,tint,caps=True,smooth=bool(r))

    def tube(self, mat, points, radius, tint=1., n=8):
        path = list(map(Vector, points))
        rings = []
        u = None
        for i,p in enumerate(path):
            t = (path[min(i+1,len(path)-1)]-path[max(i-1,0)]).normalized()
            if u is None:
                u = t.orthogonal().normalized()
            v = t.cross(u).normalized()
            u = v.cross(t).normalized()
            r = radius[i] if isinstance(radius,(tuple,list)) else radius
            rings.append([p+r*(u*cos(tau*j/n)+v*sin(tau*j/n)) for j in range(n)])
        self.skin(mat,rings,tint,caps=True)

    def export(self, output, bake=True):
        mats = {}
        for name,(rgb,metal,rough) in PALETTE.items():
            colour = [((int(rgb[i:i+2],16)/255+.055)/1.055)**2.4 for i in (0,2,4)]
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            shader = mat.node_tree.nodes.get('Principled BSDF')
            shader.inputs['Base Color'].default_value = (*colour,1)
            shader.inputs['Metallic'].default_value = metal
            shader.inputs['Roughness'].default_value = rough
            mats[name] = mat
        bpy.ops.object.select_all(action='DESELECT')
        for part,(points,faces,slots,colors,shading) in self.data.items():
            mesh = bpy.data.meshes.new(part)
            mesh.from_pydata(points,[],faces)
            names = list(dict.fromkeys(slots))
            for name in names:
                mesh.materials.append(mats[name])
            for face,mat,soft in zip(mesh.polygons,slots,shading):
                face.material_index = names.index(mat)
                face.use_smooth = soft
            mesh.update()
            obj = bpy.data.objects.new(part, mesh)
            bpy.context.scene.collection.objects.link(obj)
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            # Each moving part bakes only its own occlusion, never a frozen shadow
            # from another moving part. Local tint is written in linear light.
            ao = mesh.color_attributes.new(name='COLOR',type='BYTE_COLOR',domain='POINT')
            tree = BVHTree.FromPolygons(points,faces) if bake else None
            length = .10 if part=='room' else .044
            samples = 12
            rays = [(sqrt((j+.5)/samples)*cos(j*2.4),sqrt((j+.5)/samples)*sin(j*2.4),
                     sqrt(1-(j+.5)/samples)) for j in range(samples)]
            for vertex, value, px in zip(mesh.vertices, colors, ao.data):
                occ = 0.
                if tree:
                    normal = vertex.normal
                    p = vertex.co + normal*.0012
                    u = normal.orthogonal().normalized()
                    v = normal.cross(u)
                    for x,y,z in rays:
                        d = tree.ray_cast(p,u*x+v*y+normal*z,length)[3]
                        if d is not None:
                            occ += (1-d/length)
                shade = min(1, value*(1-.73*occ/samples))
                px.color = (shade,shade,shade,1.)
        bpy.ops.export_scene.gltf(filepath=str((output/'kitchen.glb').resolve()),export_format='GLB',
                                  use_selection=True,export_animations=False,export_texcoords=False,
                                  export_vertex_color='ACTIVE',export_normals=True,export_tangents=False)
