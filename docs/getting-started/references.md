# References

This page gives the publications that the guide names by their authors.

## Finite elements

- D. N. Arnold and G. Awanou, *The serendipity family of finite elements*, Foundations of Computational Mathematics 11 (2011), 337-344. [doi:10.1007/s10208-011-9087-3](https://doi.org/10.1007/s10208-011-9087-3). It defines the family `Serendipity` ([Families and classes](../elements/creating/families.md)).
- D. N. Arnold and G. Awanou, *Finite element differential forms on cubical meshes*, Mathematics of Computation (2013). [arXiv:1204.2595](https://arxiv.org/abs/1204.2595). It defines the families `BDM` and `N2` on the hexahedron ([Families and classes](../elements/creating/families.md)).
- M. Bergot, G. Cohen and M. Duruflé, *Higher-order finite elements for hybrid meshes using new nodal pyramidal elements*, Journal of Scientific Computing 42 (2010), 345-381. [doi:10.1007/s10915-009-9334-9](https://doi.org/10.1007/s10915-009-9334-9). It defines the spaces of the pyramid ([Finite elements](../space/prisms-pyramids/elements.md)).
- F. Brezzi, J. Douglas and L. D. Marini, *Two families of mixed finite elements for second order elliptic problems*, Numerische Mathematik 47 (1985), 217-235. [doi:10.1007/BF01389710](https://doi.org/10.1007/BF01389710). It defines the family `BDM` ([Families and classes](../elements/creating/families.md)).
- M. Caliari, S. De Marchi and M. Vianello, *Bivariate polynomial interpolation on the square at new nodal sets*, Applied Mathematics and Computation 165 (2005), 261-274. It introduces the Padua points ([Options](../elements/creating/options.md)).
- M. Caliari, S. De Marchi and M. Vianello, *Bivariate Lagrange interpolation at the Padua points: computational aspects*, Journal of Computational and Applied Mathematics 221 (2008), 284-292. It explains how to compute with the Padua points.
- M. Dubiner, *Spectral methods on triangles and other domains*, Journal of Scientific Computing 6 (1991), 345-390. [doi:10.1007/BF01060030](https://doi.org/10.1007/BF01060030). It gives the orthonormal polynomials of the triangle ([Orthonormal polynomials and 1D tools](../reference/polynomials.md)).
- R. D. Graglia, D. R. Wilton and A. F. Peterson, *Higher order interpolatory vector bases for computational electromagnetics*, IEEE Transactions on Antennas and Propagation 45 (1997), 329-342. It gives the points of `RT_points` and `N1_points` ([Options](../elements/creating/options.md)).
- J.-C. Nédélec, *Mixed finite elements in R3*, Numerische Mathematik 35 (1980), 315-341. It defines the family `N1` ([Families and classes](../elements/creating/families.md)).
- J.-C. Nédélec, *A new family of mixed finite elements in R3*, Numerische Mathematik 50 (1986), 57-81. It defines the family `N2` ([Families and classes](../elements/creating/families.md)).
- P.-A. Raviart and J.-M. Thomas, *A mixed finite element method for 2nd order elliptic problems*, in Mathematical Aspects of Finite Element Methods, Lecture Notes in Mathematics 606, Springer (1977). [doi:10.1007/BFb0064470](https://doi.org/10.1007/BFb0064470). It defines the family `RT` ([Families and classes](../elements/creating/families.md)).

## Quadrature

- Z. A. Worku, J. E. Hicken and D. W. Zingg, *Very high-order symmetric positive-interior quadrature rules on triangles and tetrahedra* (2024). [arXiv:2409.02027](https://arxiv.org/abs/2409.02027). It gives the symmetric rules on the triangle and the tetrahedron ([Quadrature](../reference/quadrature.md)).

## Meshes

- D. N. Arnold, A. Mukherjee and L. Pouly, *Locally adapted tetrahedral meshes using bisection*, SIAM Journal on Scientific Computing 22 (2000), 431-448. [doi:10.1137/S1064827597323373](https://doi.org/10.1137/S1064827597323373). It gives the conforming refinement of the tetrahedra ([Refinement](../mesh/refinement.md)).
- A. Liu and B. Joe, *Relationship between tetrahedron shape measures*, BIT Numerical Mathematics 34 (1994), 268-287. [doi:10.1007/BF01955874](https://doi.org/10.1007/BF01955874). It gives the mean ratio of a cell ([Geometry of cells](../mesh/geometry.md)).

## Constraints

- M. S. Engelman, R. L. Sani and P. M. Gresho, *The implementation of normal and/or tangential boundary conditions in finite element codes for incompressible fluid flow*, International Journal for Numerical Methods in Fluids 2 (1982). [doi:10.1002/fld.1650020302](https://doi.org/10.1002/fld.1650020302). It gives the consistent normal of the no-penetration condition ([Constraints on the fields of a product](../constraints/products.md)).

## Linear algebra

- M. Bebendorf, *Approximation of boundary element matrices*, Numerische Mathematik 86 (2000), 565-589. [doi:10.1007/PL00005410](https://doi.org/10.1007/PL00005410). It introduces the adaptive cross approximation, ACA ([H-matrices](../linalg/h-matrices.md)).
- S. Börm, L. Grasedyck and W. Hackbusch, *Introduction to hierarchical matrices with applications*, Engineering Analysis with Boundary Elements 27 (2003), 405-422. [doi:10.1016/S0955-7997(02)00152-2](https://doi.org/10.1016/S0955-7997%2802%2900152-2). It is an introduction to the H-matrices ([H-matrices](../linalg/h-matrices.md)).
- Y. Saad and M. H. Schultz, *GMRES: a generalized minimal residual algorithm for solving nonsymmetric linear systems*, SIAM Journal on Scientific and Statistical Computing 7 (1986), 856-869. [doi:10.1137/0907058](https://doi.org/10.1137/0907058). It introduces GMRES ([Decompositions, files and GMRES](../linalg/decompositions.md)).

## Waves

- J.-P. Berenger, *A perfectly matched layer for the absorption of electromagnetic waves*, Journal of Computational Physics 114 (1994), 185-200. [doi:10.1006/jcph.1994.1159](https://doi.org/10.1006/jcph.1994.1159). It introduces the perfectly matched layers ([tutorial 9](../tutorials/finite-elements/pml-lens.md)).
- W. C. Chew and W. H. Weedon, *A 3D perfectly matched medium from modified Maxwell's equations with stretched coordinates*, Microwave and Optical Technology Letters 7 (1994), 599-604. [doi:10.1002/mop.4650071304](https://doi.org/10.1002/mop.4650071304). It gives the form of the layers with complex coordinates ([tutorial 9](../tutorials/finite-elements/pml-lens.md)).
- M. J. Grote and I. Sim, *Efficient PML for the wave equation* (2010). [arXiv:1001.0319](https://arxiv.org/abs/1001.0319). It gives the layers of the wave equation in the time domain, with one auxiliary vector field in 2D ([tutorial 10](../tutorials/finite-elements/pml-time-domain.md)).

## Boundary elements

- A. J. Burton and G. F. Miller, *The application of integral equation methods to the numerical solution of some exterior boundary-value problems*, Proceedings of the Royal Society of London A 323 (1971), 201-210. [doi:10.1098/rspa.1971.0097](https://doi.org/10.1098/rspa.1971.0097). It gives the combined equation of acoustics ([Sources and ready-made formulations](../bem/formulations.md)).
- Y. Chang and R. F. Harrington, *A surface formulation for characteristic modes of material bodies*, IEEE Transactions on Antennas and Propagation 25 (1977), 789-795. It is one of the three origins of PMCHWT ([Several interfaces](../bem/several-interfaces.md)).
- C. Johnson and J.-C. Nédélec, *On the coupling of boundary integral and finite element methods*, Mathematics of Computation 35 (1980), 1063-1079. [doi:10.1090/S0025-5718-1980-0583487-9](https://doi.org/10.1090/S0025-5718-1980-0583487-9). It gives the coupling with finite elements ([Coupling with finite elements](../bem/fem-coupling.md)).
- A.-W. Maue, *Zur Formulierung eines allgemeinen Beugungsproblems durch eine Integralgleichung*, Zeitschrift für Physik 126 (1949), 601-618. It gives the form of the hypersingular operator with surface curls ([Boundary operators and their assembly](../bem/boundary-operators.md)).
- A. J. Poggio and E. K. Miller, *Integral equation solutions of three-dimensional scattering problems*, in Computer Techniques for Electromagnetics, Pergamon (1973), 159-264. It is one of the three origins of PMCHWT.
- S. M. Rao, D. R. Wilton and A. W. Glisson, *Electromagnetic scattering by surfaces of arbitrary shape*, IEEE Transactions on Antennas and Propagation 30 (1982), 409-418. It introduces the RWG functions.
- S. A. Sauter and C. Schwab, *Boundary Element Methods*, Springer Series in Computational Mathematics 39, Springer (2011). [doi:10.1007/978-3-540-68093-2](https://doi.org/10.1007/978-3-540-68093-2). It gives the rules of the touching pairs of cells ([Boundary operators and their assembly](../bem/boundary-operators.md)).
- J. A. Stratton and L. J. Chu, *Diffraction theory of electromagnetic waves*, Physical Review 56 (1939), 99-107. [doi:10.1103/PhysRev.56.99](https://doi.org/10.1103/PhysRev.56.99). It gives the fields in a medium from their tangential parts on its boundary ([tutorial 13](../tutorials/boundary-elements/glass-sphere.md)).
- T.-K. Wu and L. L. Tsai, *Scattering from arbitrarily-shaped lossy dielectric bodies of revolution*, Radio Science 12 (1977), 709-718. [doi:10.1029/RS012i005p00709](https://doi.org/10.1029/RS012i005p00709). It is one of the three origins of PMCHWT.
