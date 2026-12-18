"""Test data of the mesh files (module 2), written by the programs that define the formats.

Needs gmsh (4.12), vtk (9.3), meshio (5.3) and numpy, and the program gmsh 5 for the files embedded_*, polygons_*
and polyhedron_* (version 4.2 of the format), given by the environment variable GMSH5 (these files are left as they
are without it). Run from any
directory:

    python generate.py

The files are written next to this script. The reference files hold one element of each kind, its nodes placed at the
reference coordinates of the format (from gmsh and VTK themselves) mapped to those of the framework, shifted by 3 i
along x for the element i of the lists below (the same lists are in the tests). Every VTK file is read back with VTK
and checked. The counts that the tests check are printed at the end. The prisms and pyramids have reference files of
their own (prisms_pyramids_*), and the incomplete ones files that the tests expect to be refused (incomplete_*).
"""

import os
import re
import subprocess

import gmsh
import meshio
import numpy as np
import vtk

HERE = os.path.dirname(os.path.abspath(__file__))


def path(name):
    return os.path.join(HERE, name)


# --- Gmsh reference elements -----------------------------------------------------------------------------------------

# Gmsh types: points, lines of orders 1 to 10, triangles and quadrangles of orders 1 to 10, the serendipity quadrangles
# of 8 and 12 nodes, tetrahedra of orders 1 to 6, hexahedra of orders 1 to 4, the serendipity hexahedron of 20 nodes.
GMSH_TYPES = ([15] + [1, 8, 26, 27, 28, 62, 63, 64, 65, 66] + [2, 9, 21, 23, 25, 42, 43, 44, 45, 46] +
              [3, 10, 36, 37, 38, 47, 48, 49, 50, 51] + [16, 39] + [4, 11, 29, 30, 31, 71] + [5, 12, 92, 93] + [17])
# Prisms of orders 1 to 5, then pyramids of orders 1 to 5; the incomplete prism of 15 nodes and pyramid of 13 nodes.
GMSH_PRISM_PYRAMID_TYPES = [6, 13, 90, 91, 106] + [7, 14, 118, 119, 120]
GMSH_INCOMPLETE_TYPES = [18, 19]
# Gmsh types of the prisms of orders 3 to 9, which getElementProperties of gmsh 4.12 does not describe.
GMSH_HIGH_PRISMS = {90: 3, 91: 4, 106: 5, 107: 6, 108: 7, 109: 8, 110: 9}


def framework_coordinates(name, u):
    """Gmsh reference coordinates to those of the framework: [-1, 1] -> [0, 1] on lines, quadrangles and hexahedra,
    z in [-1, 1] -> [0, 1] on prisms, and on pyramids the base [-1, 1]^2 -> [0, 1]^2 with the apex (0, 0, 1) kept, so
    x -> (x + 1 - z) / 2 and y -> (y + 1 - z) / 2."""
    if name.startswith(("Line", "Quadrilateral", "Hexahedron")):
        return (u + 1) / 2
    if name.startswith("Prism"):
        return np.column_stack([u[:, 0], u[:, 1], (u[:, 2] + 1) / 2])
    if name.startswith("Pyramid"):
        return np.column_stack([(u[:, 0] + 1 - u[:, 2]) / 2, (u[:, 1] + 1 - u[:, 2]) / 2, u[:, 2]])
    return u


def high_order_prisms():
    """Framework coordinates of the nodes of the Gmsh prisms of orders 3 to 9, in the order of gmsh: the nodes of a
    mesh of one reference prism raised to each order."""
    gmsh.initialize(["-v", "0"])
    gmsh.model.add("prism")
    geo = gmsh.model.geo
    p = [geo.addPoint(0, 0, 0, 10), geo.addPoint(1, 0, 0, 10), geo.addPoint(0, 1, 0, 10)]
    lines = [geo.addLine(p[0], p[1]), geo.addLine(p[1], p[2]), geo.addLine(p[2], p[0])]
    surface = geo.addPlaneSurface([geo.addCurveLoop(lines)])
    geo.extrude([(2, surface)], 0, 0, 1, numElements=[1], recombine=True)
    geo.synchronize()
    gmsh.model.mesh.generate(3)
    out = {}
    for element_type, order in GMSH_HIGH_PRISMS.items():
        gmsh.model.mesh.setOrder(order)
        types, _, nodes = gmsh.model.mesh.getElements(3)
        assert list(types) == [element_type], (types, element_type)
        out[element_type] = np.array([gmsh.model.mesh.getNode(n)[0] for n in nodes[0]])
    gmsh.finalize()
    return out


def gmsh_reference(file_name, version, binary, element_types=GMSH_TYPES):
    prisms = high_order_prisms() if any(t in GMSH_HIGH_PRISMS for t in element_types) else {}
    gmsh.initialize(["-v", "0"])
    gmsh.model.add("reference")
    node = 1
    entity_tags = {0: 0, 1: 0, 2: 0, 3: 0}
    for i, element_type in enumerate(element_types):
        if element_type in prisms:
            dim, num_nodes = 3, len(prisms[element_type])
        else:
            name, dim, order, num_nodes, local, _ = gmsh.model.mesh.getElementProperties(element_type)
            local = np.array(local).reshape(num_nodes, -1) if dim > 0 else np.zeros((1, 1))
        entity_tags[dim] += 1
        tag = gmsh.model.addDiscreteEntity(dim, entity_tags[dim])
        coordinates = np.zeros((num_nodes, 3))
        if element_type in prisms:
            coordinates[:] = prisms[element_type]
        else:
            coordinates[:, :local.shape[1]] = framework_coordinates(name, local)[:, :min(local.shape[1], 3)]
        if dim == 0:
            coordinates[:] = 0
        coordinates[:, 0] += 3 * i
        tags = list(range(node, node + num_nodes))
        node += num_nodes
        gmsh.model.mesh.addNodes(dim, tag, tags, coordinates.flatten().tolist())
        gmsh.model.mesh.addElementsByType(tag, element_type, [i + 1], tags)
        gmsh.model.addPhysicalGroup(dim, [tag], element_type, "type %d" % element_type)
    gmsh.option.setNumber("Mesh.MshFileVersion", version)
    gmsh.option.setNumber("Mesh.Binary", binary)
    gmsh.write(path(file_name))
    gmsh.finalize()


# --- Gmsh meshes with physical groups --------------------------------------------------------------------------------

counts = {}


def physical_counts(prefix):
    """Number of elements of each physical group, and of nodes."""
    for dim, tag in gmsh.model.getPhysicalGroups():
        total = 0
        for entity in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
            types, elements, _ = gmsh.model.mesh.getElements(dim, entity)
            total += sum(len(e) for e in elements)
        counts["%s physical %d %d" % (prefix, dim, tag)] = total
    counts[prefix + " nodes"] = len(gmsh.model.mesh.getNodes()[0])


def disk():
    """Unit disk, curved triangles of order 2; groups: disk 1, circle 2, center 3."""
    gmsh.initialize(["-v", "0"])
    gmsh.model.add("disk")
    gmsh.model.occ.addDisk(0, 0, 0, 1, 1)
    center = gmsh.model.occ.addPoint(0, 0, 0)
    gmsh.model.occ.synchronize()
    gmsh.model.mesh.embed(0, [center], 2, 1)
    circle = [tag for dim, tag in gmsh.model.getBoundary([(2, 1)], oriented=False)]
    gmsh.model.addPhysicalGroup(2, [1], 1, "disk")
    gmsh.model.addPhysicalGroup(1, circle, 2, "circle")
    gmsh.model.addPhysicalGroup(0, [center], 3, "center")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.3)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    physical_counts("disk")
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.write(path("disk_p2.msh"))
    gmsh.finalize()


def square():
    """Unit square: triangles of order 2 on the left half, 8-node quadrangles on the right half; groups: left 1,
    right 2, bottom 3, the left side in groups 4 and 5 (an element in two groups), corner (0, 0) 6."""
    gmsh.initialize(["-v", "0"])
    gmsh.model.add("square")
    left = gmsh.model.occ.addRectangle(0, 0, 0, 0.5, 1)
    right = gmsh.model.occ.addRectangle(0.5, 0, 0, 0.5, 1)
    gmsh.model.occ.fragment([(2, left)], [(2, right)])
    gmsh.model.occ.synchronize()
    eps = 1e-6
    bottom = [t for _, t in gmsh.model.getEntitiesInBoundingBox(-eps, -eps, -eps, 1 + eps, eps, eps, 1)]
    side = [t for _, t in gmsh.model.getEntitiesInBoundingBox(-eps, -eps, -eps, eps, 1 + eps, eps, 1)]
    corner = [t for _, t in gmsh.model.getEntitiesInBoundingBox(-eps, -eps, -eps, eps, eps, eps, 0)]
    gmsh.model.addPhysicalGroup(2, [left], 1, "left")
    gmsh.model.addPhysicalGroup(2, [right], 2, "right")
    gmsh.model.addPhysicalGroup(1, bottom, 3, "bottom")
    gmsh.model.addPhysicalGroup(1, side, 4, "side")
    gmsh.model.addPhysicalGroup(1, side, 5, "side again")
    gmsh.model.addPhysicalGroup(0, corner, 6, "corner")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.25)
    gmsh.model.mesh.setRecombine(2, right)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    physical_counts("square")
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.write(path("square_22.msh"))
    gmsh.option.setNumber("Mesh.Binary", 1)
    gmsh.write(path("square_22_binary.msh"))
    gmsh.finalize()


def cube():
    """Unit cube, tetrahedra of order 1; groups: volume 10, the faces x = 0, x = 1, y = 0, y = 1, z = 0, z = 1 tags 1
    to 6, the edge y = z = 0 tag 7, the corner (0, 0, 0) tag 8."""
    gmsh.initialize(["-v", "0"])
    gmsh.model.add("cube")
    gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
    gmsh.model.occ.synchronize()
    eps = 1e-6
    def entities(dim, box):
        return [t for _, t in gmsh.model.getEntitiesInBoundingBox(*box, dim)]
    gmsh.model.addPhysicalGroup(3, [1], 10, "volume")
    boxes = [(-eps, -eps, -eps, eps, 1 + eps, 1 + eps), (1 - eps, -eps, -eps, 1 + eps, 1 + eps, 1 + eps),
             (-eps, -eps, -eps, 1 + eps, eps, 1 + eps), (-eps, 1 - eps, -eps, 1 + eps, 1 + eps, 1 + eps),
             (-eps, -eps, -eps, 1 + eps, 1 + eps, eps), (-eps, -eps, 1 - eps, 1 + eps, 1 + eps, 1 + eps)]
    for k, box in enumerate(boxes):
        gmsh.model.addPhysicalGroup(2, entities(2, box), k + 1, "face %d" % (k + 1))
    gmsh.model.addPhysicalGroup(1, entities(1, (-eps, -eps, -eps, 1 + eps, eps, eps)), 7, "edge")
    gmsh.model.addPhysicalGroup(0, entities(0, (-eps, -eps, -eps, eps, eps, eps)), 8, "corner")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.4)
    gmsh.model.mesh.generate(3)
    physical_counts("cube")
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 1)
    gmsh.write(path("cube_tet_binary.msh"))
    gmsh.finalize()


def hexahedra():
    """Unit cube, transfinite, hexahedra of 27 nodes; groups: volume 1, face z = 0 tag 2."""
    gmsh.initialize(["-v", "0"])
    gmsh.model.add("hexahedra")
    gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
    gmsh.model.occ.synchronize()
    for dim, tag in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(tag, 4)
    for dim, tag in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(tag)
        gmsh.model.mesh.setRecombine(2, tag)
    gmsh.model.mesh.setTransfiniteVolume(1)
    eps = 1e-6
    bottom = [t for _, t in gmsh.model.getEntitiesInBoundingBox(-eps, -eps, -eps, 1 + eps, 1 + eps, eps, 2)]
    gmsh.model.addPhysicalGroup(3, [1], 1, "volume")
    gmsh.model.addPhysicalGroup(2, bottom, 2, "bottom")
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.setOrder(2)
    physical_counts("hexahedra")
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.write(path("cube_hex27.msh"))
    gmsh.finalize()


def prisms():
    """Unit square of triangles extruded in one layer: prisms; groups: volume 1, bottom triangles 2, sides 3."""
    gmsh.initialize(["-v", "0"])
    gmsh.model.add("prisms")
    gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
    out = gmsh.model.occ.extrude([(2, 1)], 0, 0, 1, numElements=[1], recombine=True)
    gmsh.model.occ.synchronize()
    volume = [t for d, t in out if d == 3]
    sides = [t for d, t in out if d == 2][1:]
    gmsh.model.addPhysicalGroup(3, volume, 1, "volume")
    gmsh.model.addPhysicalGroup(2, [1], 2, "bottom")
    gmsh.model.addPhysicalGroup(2, sides, 3, "sides")
    gmsh.model.mesh.generate(3)
    physical_counts("prisms")
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.write(path("prisms.msh"))
    gmsh.finalize()


# --- VTK reference cells ---------------------------------------------------------------------------------------------

# VTK cells: (type, number of points). Vertex; lines of orders 1, 2, 3, 4, 6; triangles of orders 1 to 5; quadrangles of
# orders 1, 2, the serendipity quadrangle, orders 3, 4, the pixel; tetrahedra of orders 1 to 4; hexahedra of orders 1,
# 2, the serendipity hexahedron, orders 3, 4, the voxel.
VTK_CELLS = ([(1, 1)] + [(3, 2), (21, 3), (68, 4), (68, 5), (68, 7)] +
             [(5, 3), (22, 6), (69, 10), (69, 15), (69, 21)] +
             [(9, 4), (28, 9), (23, 8), (70, 16), (70, 25), (8, 4)] +
             [(10, 4), (24, 10), (71, 20), (71, 35)] +
             [(12, 8), (29, 27), (25, 20), (72, 64), (72, 125), (11, 8)])
# Wedges of orders 1 and 2, the Lagrange wedges of orders 2, 3, 4, the pyramid (VTK 9.3 has no Lagrange pyramid); the
# incomplete quadratic wedge and pyramid.
VTK_PRISM_PYRAMID_CELLS = [(13, 6), (32, 18), (73, 18, (2, 2, 2)), (73, 40, (3, 3, 3)), (73, 75, (4, 4, 4)), (14, 5)]
VTK_INCOMPLETE_CELLS = [(26, 15), (27, 13)]
# VTU only: Lagrange quadrangle and hexahedra with different orders per direction (HigherOrderDegrees).
VTU_CELLS = [(70, 12, (2, 3, 0)), (72, 24, (1, 2, 3)), (72, 24, (3, 1, 2))]

ORDER_OF_POINTS = {68: lambda n: (n - 1, 0, 0), 69: lambda n: next((p, p, 0) for p in range(1, 20) if (p + 1) * (p + 2) // 2 == n),
                   70: lambda n: next((p, p, 0) for p in range(1, 20) if (p + 1) ** 2 == n),
                   71: lambda n: next((p, p, p) for p in range(1, 20) if (p + 1) * (p + 2) * (p + 3) // 6 == n),
                   72: lambda n: next((p, p, p) for p in range(1, 20) if (p + 1) ** 3 == n)}


def degrees_of(cell_type, n):
    """HigherOrderDegrees written with a cell, as the writer of the framework does: the order of each direction."""
    if cell_type in ORDER_OF_POINTS:
        return ORDER_OF_POINTS[cell_type](n)
    linear = {1: (0, 0, 0), 3: (1, 0, 0), 5: (1, 1, 0), 8: (1, 1, 0), 9: (1, 1, 0), 10: (1, 1, 1), 11: (1, 1, 1),
              12: (1, 1, 1), 13: (1, 1, 1), 14: (1, 1, 1), 21: (2, 0, 0), 22: (2, 2, 0), 23: (2, 2, 0), 24: (2, 2, 2),
              25: (2, 2, 2), 26: (2, 2, 2), 27: (2, 2, 2), 28: (2, 2, 0), 29: (2, 2, 2), 32: (2, 2, 2)}
    return linear[cell_type]


def parametric_coordinates(cell_type, n, degrees=None):
    """Parametric coordinates of the points of a VTK cell, in the order of VTK (asked to VTK itself)."""
    points = vtk.vtkPoints()
    for k in range(n):
        points.InsertNextPoint(0.1 * k, 0.01 * k * k, 0.001 * k * k * k)
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points)
    ids = vtk.vtkIdList()
    for k in range(n):
        ids.InsertNextId(k)
    grid.InsertNextCell(cell_type, ids)
    if degrees is not None:
        array = vtk.vtkIntArray()
        array.SetName("HigherOrderDegrees")
        array.SetNumberOfComponents(3)
        array.InsertNextTuple3(*degrees)
        grid.GetCellData().SetHigherOrderDegrees(array)
    p = grid.GetCell(0).GetParametricCoords()
    return np.array([p[3 * k: 3 * k + 3] for k in range(n)], dtype=float)


def vtk_grid(cells, with_degrees, old_hexahedra=False):
    """One cell per entry, at its parametric coordinates shifted by 3 i along x; cell array color = 100 + i, point
    array color = i. old_hexahedra: points of the Lagrange hexahedra in the order of VTK before 9.1."""
    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    cell_colors = vtk.vtkIntArray()
    cell_colors.SetName("color")
    point_colors = vtk.vtkIntArray()
    point_colors.SetName("color")
    degrees_array = vtk.vtkIntArray()
    degrees_array.SetName("HigherOrderDegrees")
    degrees_array.SetNumberOfComponents(3)
    expected = []
    for i, cell in enumerate(cells):
        cell_type, n = cell[0], cell[1]
        degrees = cell[2] if len(cell) > 2 else degrees_of(cell_type, n)
        coordinates = parametric_coordinates(cell_type, n, degrees if len(cell) > 2 else None)
        coordinates[:, 0] += 3 * i
        first = points.GetNumberOfPoints()
        order = list(range(n))
        if old_hexahedra and cell_type == 72:
            nx, ny, nz = degrees[0] - 1, degrees[1] - 1, degrees[2] - 1
            start = 8 + 4 * nx + 4 * ny + 2 * nz
            order[start:start + 2 * nz] = order[start + nz:start + 2 * nz] + order[start:start + nz]
        for k in order:
            points.InsertNextPoint(*coordinates[k])
            point_colors.InsertNextValue(i)
        ids = vtk.vtkIdList()
        for k in range(n):
            ids.InsertNextId(first + k)
        grid.InsertNextCell(cell_type, ids)
        cell_colors.InsertNextValue(100 + i)
        degrees_array.InsertNextTuple3(*degrees)
        expected.append(coordinates)
    grid.SetPoints(points)
    grid.GetCellData().AddArray(cell_colors)
    grid.GetPointData().AddArray(point_colors)
    if with_degrees:
        grid.GetCellData().SetHigherOrderDegrees(degrees_array)
    return grid, expected


def check_vtk_file(reader, file_name, expected):
    """Reads a file back with VTK: every cell must have its points where they were put."""
    reader.SetFileName(path(file_name))
    reader.Update()
    grid = reader.GetOutput()
    assert grid.GetNumberOfCells() == len(expected), file_name
    for i, coordinates in enumerate(expected):
        cell = grid.GetCell(i)
        got = np.array([cell.GetPoints().GetPoint(k) for k in range(cell.GetNumberOfPoints())])
        assert got.shape == coordinates.shape and np.allclose(got, coordinates), (file_name, i)


def vtk_files():
    # VTK 9.3 reads the Lagrange hexahedra of legacy files before version 5.1 in the order of VTK before 9.1, but
    # writes them in its own order whatever the version: the files of version 4.2 are written from points in the old
    # order, which VTK then reads right.
    grid, expected = vtk_grid(VTK_CELLS, False)
    old_grid, _ = vtk_grid(VTK_CELLS, False, old_hexahedra=True)
    for name, binary, version in [("reference_51.vtk", False, 51), ("reference_51_binary.vtk", True, 51),
                                  ("reference_42.vtk", False, 42), ("reference_42_binary.vtk", True, 42)]:
        writer = vtk.vtkUnstructuredGridWriter()
        writer.SetFileName(path(name))
        writer.SetInputData(old_grid if version == 42 else grid)
        writer.SetFileVersion(version)
        if binary:
            writer.SetFileTypeToBinary()
        writer.Write()
        check_vtk_file(vtk.vtkUnstructuredGridReader(), name, expected)
    grid, expected = vtk_grid(VTK_CELLS + VTU_CELLS, True)
    for name, mode in [("reference.vtu", "ascii"), ("reference_base64.vtu", "binary"),
                       ("reference_appended.vtu", "raw"), ("reference_appended_base64.vtu", "base64"),
                       ("reference_compressed.vtu", "compressed")]:
        writer = vtk.vtkXMLUnstructuredGridWriter()
        writer.SetFileName(path(name))
        writer.SetInputData(grid)
        if mode != "compressed":
            writer.SetCompressorTypeToNone()
        if mode == "ascii":
            writer.SetDataModeToAscii()
        elif mode in ("binary", "compressed"):
            writer.SetDataModeToBinary()
        else:
            writer.SetDataModeToAppended()
            writer.SetEncodeAppendedData(1 if mode == "base64" else 0)
        writer.Write()
        check_vtk_file(vtk.vtkXMLUnstructuredGridReader(), name, expected)
    # Version 1.0: the Lagrange hexahedra in the order of VTK before 9.1 (VTK reorders them when it reads the file).
    old, _ = vtk_grid(VTK_CELLS, False, old_hexahedra=True)
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(path("reference_10.vtu"))
    writer.SetInputData(old)
    writer.SetCompressorTypeToNone()
    writer.SetDataModeToAscii()
    writer.Write()
    text = open(path("reference_10.vtu")).read()
    text = re.sub(r'(<VTKFile type="UnstructuredGrid" version=)"[0-9.]+"', r'\1"1.0"', text, count=1)
    open(path("reference_10.vtu"), "w", newline="\n").write(text)
    _, expected = vtk_grid(VTK_CELLS, False)
    check_vtk_file(vtk.vtkXMLUnstructuredGridReader(), "reference_10.vtu", expected)


def vtk_prism_pyramid_files():
    """Wedges and pyramids: legacy 4.2 text and 5.1 binary, VTU text; the incomplete cells in a legacy file."""
    for cells, files in [(VTK_PRISM_PYRAMID_CELLS, [("prisms_pyramids_42.vtk", False, 42),
                                                    ("prisms_pyramids_51_binary.vtk", True, 51)]),
                         (VTK_INCOMPLETE_CELLS, [("incomplete_wedge_pyramid.vtk", False, 51)])]:
        grid, expected = vtk_grid(cells, False)
        for name, binary, version in files:
            writer = vtk.vtkUnstructuredGridWriter()
            writer.SetFileName(path(name))
            writer.SetInputData(grid)
            writer.SetFileVersion(version)
            if binary:
                writer.SetFileTypeToBinary()
            writer.Write()
            check_vtk_file(vtk.vtkUnstructuredGridReader(), name, expected)
    grid, expected = vtk_grid(VTK_PRISM_PYRAMID_CELLS, True)
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(path("prisms_pyramids.vtu"))
    writer.SetInputData(grid)
    writer.SetCompressorTypeToNone()
    writer.SetDataModeToAscii()
    writer.Write()
    check_vtk_file(vtk.vtkXMLUnstructuredGridReader(), "prisms_pyramids.vtu", expected)


# --- Medit -----------------------------------------------------------------------------------------------------------

def medit():
    """The cube of cube_tet_binary.msh written by meshio: the references are the physical tags, and node i has the
    reference i % 7."""
    mesh = meshio.read(path("cube_tet_binary.msh"))
    cells, refs = [], []
    for block, tags in zip(mesh.cells, mesh.cell_data["gmsh:physical"]):
        if block.type in ("tetra", "triangle", "line"):
            cells.append((block.type, block.data))
            refs.append(np.asarray(tags, dtype=int))
    points = np.asarray(mesh.points)
    out = meshio.Mesh(points, cells, point_data={"medit:ref": np.arange(len(points)) % 7},
                      cell_data={"medit:ref": refs})
    meshio.write(path("cube_tet.mesh"), out, file_format="medit")


def cube_p2():
    """Unit cube, tetrahedra of order 2, written by gmsh as MSH 4.1 and as Medit (EdgesP2, TrianglesP2, TetrahedraP2,
    with the physical tags as references); groups: volume 1, the face x = 0 tag 2, the edge y = z = 0 tag 3."""
    gmsh.initialize(["-v", "0"])
    gmsh.model.add("cube_p2")
    gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
    gmsh.model.occ.synchronize()
    eps = 1e-6
    def entities(dim, box):
        return [t for _, t in gmsh.model.getEntitiesInBoundingBox(*box, dim)]
    gmsh.model.addPhysicalGroup(3, [1], 1, "volume")
    gmsh.model.addPhysicalGroup(2, entities(2, (-eps, -eps, -eps, eps, 1 + eps, 1 + eps)), 2, "face x = 0")
    gmsh.model.addPhysicalGroup(1, entities(1, (-eps, -eps, -eps, 1 + eps, eps, eps)), 3, "edge y = z = 0")
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.5)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)  # also what makes gmsh write the Medit keywords of order 2
    gmsh.model.mesh.generate(3)
    physical_counts("cube_p2")
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.write(path("cube_p2.msh"))
    gmsh.option.setNumber("Mesh.SaveElementTagType", 2)
    gmsh.write(path("cube_p2.mesh"))
    gmsh.finalize()


def gmsh_5(source, name, version, binary, *options):
    """Runs the program gmsh 5 on a file and writes the result in a version of the format."""
    subprocess.run([os.environ["GMSH5"], source, "-v", "1", "-setnumber", "Mesh.MshFileVersion", str(version),
                    "-setnumber", "Mesh.Binary", str(binary), "-o", path(name), *options], check=True)


def embedded():
    """The mesh of embedded.geo in the versions 4.1 and 4.2: the same nodes and elements, the entities written
    differently."""
    gmsh_5(path("embedded.geo"), "embedded_41.msh", 4.1, 0, "-3")
    gmsh_5(path("embedded.geo"), "embedded_42.msh", 4.2, 0, "-3")
    gmsh_5(path("embedded.geo"), "embedded_42_binary.msh", 4.2, 1, "-3")


def polytopes():
    """A triangle and a tetrahedron, with two polygons (of 4 nodes with a sub-triangulation, and of 3 nodes) or with a
    polyhedron of 4 triangles. Gmsh reads the text below and writes the files."""
    start = """$MeshFormat
4.2 0 8
$EndMeshFormat
$Entities
0 0 1 1
1 0 0 0 1 1 0 0 0 0
1 0 0 0 1 1 1 0 0 0
$EndEntities
$Nodes
1 4 1 4
3 1 0 4
1 2 3 4
0 0 0 1 0 0 0 1 0 0 0 1
$EndNodes
$Elements
2 2 1 2
2 1 2 1
1 1 2 3
3 1 4 1
2 1 2 3 4
$EndElements
$Polytopes
"""
    polygons = "1 2 3 4\n2 1 34 2\n0 13 19\n3 4 1 2 3 4 2 1 2 3 1 3 4\n4 3 1 2 4 0\n"
    polyhedron = "1 1 3 3\n3 1 35 1\n0 19\n3 4 3 1 3 2 3 1 2 4 3 2 3 4 3 1 4 3 0\n"
    source = path("polytopes_source.msh")
    for name, text in (("polygons", polygons), ("polyhedron", polyhedron)):
        with open(source, "w", newline="\n") as file:
            file.write(start + text + "$EndPolytopes\n")
        for suffix, binary in (("_42.msh", 0), ("_42_binary.msh", 1)):
            gmsh_5(source, name + suffix, 4.2, binary, "-setnumber", "Mesh.SaveAll", "1", "-save")
    os.remove(source)


if __name__ == "__main__":
    gmsh_reference("reference_41.msh", 4.1, 0)
    gmsh_reference("reference_41_binary.msh", 4.1, 1)
    gmsh_reference("reference_22.msh", 2.2, 0)
    gmsh_reference("reference_22_binary.msh", 2.2, 1)
    disk()
    square()
    cube()
    hexahedra()
    prisms()
    if "GMSH5" in os.environ:
        embedded()
        polytopes()
    else:
        print("GMSH5 is not set: the files embedded_*, polygons_* and polyhedron_* are not written")
    gmsh_reference("prisms_pyramids_41.msh", 4.1, 0, GMSH_PRISM_PYRAMID_TYPES)
    gmsh_reference("prisms_pyramids_22_binary.msh", 2.2, 1, GMSH_PRISM_PYRAMID_TYPES)
    gmsh_reference("incomplete_prism_pyramid.msh", 4.1, 0, GMSH_INCOMPLETE_TYPES)
    vtk_files()
    vtk_prism_pyramid_files()
    medit()
    cube_p2()
    for key in sorted(counts):
        print(key, counts[key])
