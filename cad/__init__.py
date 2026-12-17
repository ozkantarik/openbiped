"""Parametric home 3D-printable CAD generator (STL meshes, print plates & manufacturing guide)."""

from __future__ import annotations

from cad.stl_mesh import MeshAudit, TriangleMesh, audit_stl_file, compose_meshes

__all__ = ["MeshAudit", "TriangleMesh", "audit_stl_file", "compose_meshes"]
