# 34. Prisms and pyramids

Prisms and pyramids join tetrahedra and hexahedra in 3D meshes. A pyramid fits between the square face of a hexahedron and the triangular faces of tetrahedra, and a prism fits between a triangular face and a square one, so a mesh can go from hexahedra to tetrahedra without a hanging face. Every function of modules 0 to 3 accepts the two shapes, and this section gathers what is particular to them. Lagrange, DG and DG_points exist on both shapes. The vector families (RT, BDM, N1 and N2) do not exist there yet, and they throw.
