"""Run in Blender in place of skeleton/stage.py. Reuse geometry from the detailed reference renderer."""

from pathlib import Path

src = (
    Path("skeleton/stage.py")
    .read_text()
    .split("for idx in range(start, min(stop, len(positions))):")[0]
)
src = src.replace(
    "segments=quality, ring_count=max(7, quality // 2)",
    "segments=max(7,int(quality*.63)), ring_count=max(5,int(quality*.32))",
)
exec(src)
for ob in bpy.context.scene.objects:
    for mod in ob.modifiers:
        if mod.type == "BEVEL":
            mod.segments = 1
        if mod.type == "SUBSURF":
            mod.levels = 1
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
parts = {ob: (bones.index(b), loc) for b, p in fig.items() for ob, loc in p}
vtx = []
tri = []
materials = []
colors = []
start = 0
for ob in sc.objects:
    if ob.type != "MESH":
        continue
    b, loc = parts.get(ob, (0, ob.matrix_world))
    if ob in moving:
        b = 16 + moving.index(ob)
    M = np.array(loc)
    obj = ob.evaluated_get(dg)
    geo = obj.to_mesh()
    geo.calc_loop_triangles()
    V = np.array([v.co[:] for v in geo.vertices]) @ M[:3, :3].T + M[:3, 3]
    N = np.array([v.normal[:] for v in geo.vertices]) @ np.linalg.inv(M[:3, :3])
    N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)
    T = np.array([t.vertices[:] for t in geo.loop_triangles])
    m = geo.materials[0]
    if m.name not in materials:
        materials.append(m.name)
        colors.append(
            m.node_tree.nodes.get("Principled BSDF")
            .inputs["Base Color"]
            .default_value[:3]
        )
    vtx.append(
        np.column_stack(
            (V, N, np.full(len(V), b), np.full(len(V), materials.index(m.name)))
        )
    )
    tri.append(T + start)
    start += len(V)
    obj.to_mesh_clear()
extras = []
for ob in moving:
    b, _ = parts[ob]
    if ob in digits:
        k, i, z, L, d = digits[ob]
        extras.append([b, k, i, z, L, d])
    else:
        extras.append([b, 0, 0, 0, 0, eyes[ob]])
V = np.vstack(vtx).astype("f")
T = np.vstack(tri).astype("i")
print(V.shape, T.shape, materials, extras[:1])
np.savez_compressed(
    out / ("sit.npz" if seat else "stand.npz"),
    vertices=V,
    triangles=T,
    materials=materials,
    colors=colors,
    extras=extras,
)
