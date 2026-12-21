"""Restore immutable prepared-mesh residency without changing CAD or WAPR settings."""

import time, weakref


def ensure_resident(est, mesh):
    try:
        est.renderer.cached_mesh_id(mesh)
        return 0.0
    except RuntimeError as error:
        if "Mesh is not resident" not in str(error):
            raise
    tick = time.perf_counter()
    # Upload exactly this already-centered immutable snapshot. Content-cache hits
    # also need the object-to-ID alias, which the retained renderer omits.
    mesh_id = est.renderer.load_mesh_trimesh(mesh, name="mesh")
    est.renderer._mesh_by_obj[id(mesh)] = (weakref.ref(mesh), int(mesh_id))
    assert est.renderer.cached_mesh_id(mesh) == int(mesh_id)
    return time.perf_counter() - tick
