# MPSim: features in detail

What the program does and how, with the numbers it was checked with. The [README](../README.md) gives the overview, the
[user guide](https://github.com/HyoseokByun-opt/MPSim/releases/latest/download/MPSim-User-Guide-EN.pdf) the full account. A version in brackets says since when a feature exists.

**Contents:** [Structures](#structures) · [Solvers](#solvers) · [Speed, memory and the GPU](#speed-memory-and-the-gpu) · [Analyses](#analyses) · [Studies](#studies) · [Views and reports](#views-and-reports) · [Every analysis](#every-analysis)

## Structures

### Microstructure generation

Spheres, spheroids of two or three axes (needles, platelets, flakes that are not round), cylinders, capsules, cubes,
cuboids, superellipsoids, polyhedra (irregular grains, each with a shape of its own if wanted) and connected networks
with full 3D rotation; normal and log-normal size distributions with bounds, or a measured particle-size distribution
loaded from the analyser's file (by volume or by number). Every dimension beyond the size can have a distribution of
its own, independent of it (a fibre's length, a flake's thickness ratio, a box's edges), and the size can be read as
the volume-equivalent diameter that laser diffraction reports.

Coated and hollow particles, several filler phases in one RVE, pores as a material phase and gas matrices.

Spheres near random close packing are packed by the jamming protocol (overlap energy minimised from random positions
at full size, the size bisected where it does not vanish; C. S. O'Hern et al., Phys. Rev. E 68, 011306 (2003)) and
reach it without overlap - equal spheres jam at 0.639-0.646 (asked at 64 vol%, 62.7), a log-normal size of CV 0.5 0.68
(5.14.0; the growth had stopped at 61.5 and 0.65); spheroids, platelets and rods with their exact contact function (J.
W. Perram, M. S. Wertheim, J. Comput. Phys. 58, 409 (1985)), aligned ones as spheres in a stretched box, cylinders
along one axis with their exact overlap, so that none is shrunk to clear an overlap (random platelets at 55 vol%:
55.0, where clumps of spheres reached 45.7 with 1,063 of 1,134 shrunk); cubes, cuboids and polyhedra - regular ones
and irregular grains like crushed silica - with their exact overlap by separating axes, grown from half their size
with Monte-Carlo moves between the steps (log-normal irregular grains at 62 vol%: 62.0 in 196 s, where clumps reached
59.9 with 721 shrunk in 792 s; random cubes, octahedra and dodecahedra jam at 0.65-0.66, near shaken dice); other
shapes, and polyhedra with them, by rigid-clump relaxation with an exact-shape repair.

Every packing ends with mixing (5.20.0): each particle takes 200 to 15,000 small random moves and turns, and a move after
which it overlaps a neighbour is taken back (hard-particle Monte-Carlo; the overlap test is exact for every shape, by the
walk of Gilbert, Johnson and Keerthi, IEEE J. Robot. Autom. 4, 193 (1988)). Up to 5.19.0 only spheres were mixed. Other
shapes stood where the packing had pushed them, and at 35 to 50 vol% their structures conducted 20 to 54 % too well.
Spheroids that are nearly spheres now conduct as spheres do, within 2 %.

Spheres of very different sizes (a coarse and a fine filler, a wide distribution) are packed largest first, which
takes minutes where growing all of them at once took an hour (alumina 2.4 + 0.3 µm, 50.5 vol% in a 10 µm film: 139 s
against 3,807 s) and leaves the small spheres around the large ones within 4-9 % of the equilibrium of a hard-sphere
mixture, where the growth at once jammed twice as many against them (k<sub>z</sub> 6 % high).

Every structure is drawn again once built to count the voxels that lie in two particles, whatever made it. Particles
may touch, as in a filled compound (the default), or are kept a set number of voxels apart. Real particles in a resin
touch but do not interpenetrate, so the overlap Auto (5.12.0) allows an overlap only as far as it still stands for
touching particles: a loading that packs is drawn without overlap; a packing that stops within 2 % of the particles'
size is drawn at full size where it stands (touching neighbours then overlap by at most 2 % of their size, and the
tetrahedral FEM separates them again at a face with a resin film); a loading further off is not forced - the particles
keep the sizes entered, the structure is packed again with less content and solved at the loading it reaches, which the
results state, with the random close packing of the size distribution as the reference (Farr-Groot): spheres asked above
it are not grown at all (equal spheres at 60-62 vol% are packed to full size without overlap, at 64 vol% grown in place by 0.27 % (1.7-1.8
% before the jamming protocol of 5.14.0); at 66 vol%, above their random close packing of 64.3 %, 63 vol%
are reached;
log-normal spheres of CV 0.3 reach 65 vol% without overlap). Overlaps merged into solid necks raised the conductivity
of 60 vol% spheres by 55-75 %; separated, they read 0 to 8 % below packings made without overlap, as the arrangement
differs. Overlap in whole voxels until the content is reached - the default up to 5.11 - remains a choice for
comparison and for particles that do merge (sintered, pressed). A DOE whose factor is a particle size shows the size
each case holds beside the content.

A structure that misses its loading is solved at the loading it reached, which is stated above every result (5.16.0); on
request the run stops instead.

The generator was audited at 40-70 vol% for every shape, size distributions of CV 0.2-0.5 and blends on 256³-400³
grids (5.9.0): irregular grains at 60 vol% that had locked in the dense packing and fallen back to 40 % reach 59.5 %,
platelets that a share of overlap had sent to 43 % reach 49.3 % at their sizes, and every case reaches its loading
within 2 %, its mean sizes within 2 % of the input (3 % with only 800 particles in the box). 5.14.0 pushed every way
of building a structure to its limit (93 harsh cases of every shape, distribution, orientation, film, section,
dispersion and overlap setting) and removed every limit that came before the physics did (guide 5.5): bimodal 10:1
blends at 72 vol% and 150,000 spheres pack in minutes (they had not finished in 20), aligned platelets in seconds, a
film as thick as its spheres is made (it stopped with "do not fit").

Every structure sets the sizes it holds against the input, dimension by dimension (means, D10/D50/D90 by number and by
volume, a two-sample test, a check), while the run goes on; up to 5.6.5 the random placement of non-spherical
particles dropped the smallest of every round (a log-normal CV of 0.34 came out as 0.15-0.20, the number mean 9-50 %
high), which 5.6.6 corrects.

The particles are written as files (particles.csv with every particle's centre, dimensions and rotation, the
polyhedra's vertices, the size distributions) from which another program redraws the structure voxel for voxel.

Sphere packings can be sheared in the resin by particle dynamics before they are drawn, which yields the arrangement
of a compound after flow. Fillers and further matrix materials can be confined to sections (slabs) of the RVE, so that
two compounds, a filled layer on an unfilled one or a resin interlayer are modelled as one structure.

### Structures from images

A 3D TIFF - a CT or FIB-SEM reconstruction, a segmented label image, MPSim's own
structure.tif - is read as the RVE: 8/16-bit grey, palette or RGB stacks, a 2D image extruded along z; every grey value,
colour or grey-value range (thresholds entered or found by the multi-level Otsu method) becomes the matrix or a phase
of a library material, and every voxel analysis runs on it. Grain analysis separates the touching particles of each
phase (a periodic marker watershed of the distance to their surface) and reports them beside the connected regions.
The viscosity runs on an image too: the particle dynamics shears its separated particles from where they are, as
spheres of their volume-equivalent sizes, and the RVE flow solve takes the image itself. A structure written as
structure.tif and read back gives the same labels and the same conductivity.

### Structures from particle lists

particles.csv - written beside every run with particles, and for the particles
found in an image - is read back and drawn by the generator's own raster: the same structure voxel for voxel (every
shape, bulk and film), in seconds instead of a new generation; a plain table of spheres (x, y, z, d, phase) serves as
well. Result Viewer → Use as the structure takes a finished run's particles; the particle dynamics starts from them.

### Uneven dispersions

The same recipe can be arranged unevenly to compare with the even dispersion: particles only
in a region of the box, a loading graded along an axis, or a share of the particles gathered in clusters. The
packing follows the requested density by Monte-Carlo moves weighted against the crowding of hard spheres, and the
arrangement realised is measured and reported.

### Thin films

Periodic in x and y, with the real film thickness in z and every particle inside the film.

### RVE sizing

The RVE edge is 7 times (Standard) or 10 times (Accurate) the largest particle, a criterion determined
with the statistical method of Kanit et al. (2003). The volume-fraction error, octant homogeneity, directional scatter
and convergence are checked on every run; several realisations provide a 95 % confidence interval. An RVE too large
to solve can be replaced by small ones solved again with new arrangements until the 95 % interval of every mean is
within a target (a statistical RVE after the same paper), and the random seed is a DOE factor.

### Fines in the matrix (5.17.1)

The part of a size distribution below its lower bound stays a fine suspension in the
resin between the drawn particles instead of being drawn as larger particles: a grade with a tenth of its volume below
the bound, at 50 vol%, gives 45 vol% of drawn particles in a resin holding 9 vol% fines. The effective matrix takes
Maxwell-Garnett with the interfacial resistance on every fine particle (Nan et al., J. Appl. Phys. 81, 6692 (1997),
doi:10.1063/1.365209) for the conduction and Mori-Tanaka for the elasticity; the films between touching particles stay
pure resin, with the two particles' interfacial resistances on their faces as on the FEM. The input curve by volume is
drawn weighted by volume, so the few large particles of a wide distribution are sampled as well as its body.

### Sintering (5.19.0)

A paste of apart spheres is dried until its particles touch, and every contact then grows a neck over a temperature
profile, by surface, grain-boundary and lattice diffusion, while the particles approach each other and the body shrinks
freely, along z only (a film on a substrate) or not at all. The growth law of a neck follows a front-tracking solution of
two sintering spheres within 2 % rms. Every analysis then solves the necked structure; the finite elements cut each neck
at its own radius. The drying and the sintering are kept step by step in 3D, coloured by the size of the necks. Copper
and alumina carry published diffusion constants, a copper paste and two silver inks fitted ones; the rate of any other
powder is fitted with one factor. The mean particle size can grow meanwhile (R² = R₀² + Kt), which slows the sintering
down until it almost stops, as fine copper and alumina do. A phase that does not sinter, such as alumina among copper, is
an inert inclusion: it carries load and holds the others back. Spheres only; single small particles are not taken up by
larger ones.

### Compression while the resin flows

The periodic RVE is shortened along z with its sides free or held, step by
step: each step solves the three-dimensional creeping flow of the whole RVE on its voxels (every resin with its own
viscosity, the filler spheres rigid, the pores a compressible gas), the spheres move as rigid bodies and the resins
and pores as material markers that keep the volume of an incompressible resin. The result is the compressed box,
solved by every analysis, with the strain and von Mises stress of each region, how far the pores close and whether
particles pass into another resin; the whole box of every step is kept and played step by step in 3D. The resins can cure meanwhile: Kamal–Sourour kinetics,
the Castro–Macosko viscosity rise to the gel point and a lumped energy balance with the mould, closing at a set strain
rate or no faster than a set axial stress.

## Solvers

### Conduction

Thermal, electrical, dielectric and magnetic conduction by a periodic finite-volume solver on the
voxels (the default; NASA PuMA's finite-volume operator, with periodic instead of fixed faces) by FFT-preconditioned
conjugate gradients, on an NVIDIA GPU or on every CPU core - the same algorithm and the same values - with the fitted mesh and the finite elements of NASA PuMA as
alternatives.
The **contacts between particles** (5.13.0) are taken from the particles' exact shapes and from the contacts of a cured
composite - the closest pairs, Z = Z<sub>max</sub> φ / φ<sub>m</sub> per particle (Bueche 1972, Janzen 1975; φ<sub>m</sub>
the filler's maximum packing, Z<sub>max</sub> its contacts per particle, 6 for spheres and about 10 for elongated or flat
particles after Donev et al. 2004; the network at the 1.5 contacts per particle Gurland measured) - not from the grid:
on the voxels the same silver packing conducts 8.9·10<sup>5</sup>, 1.0·10<sup>5</sup> or 10<sup>-12</sup> S/m on three
grids. The contacts form among the conductive fillers (metals, carbon), which flocculate in the uncured resin - the
case the model was derived and measured for; the other fillers keep the arrangement as drawn, as their measured moduli
require (glass spheres in a cast epoxy, Smith 1976: measured 7.94 GPa, 8.15 as drawn, 10.9 with contacts among them),
unless every filler is chosen (a pressed or sintered powder). One network serves every property on the FEM: each
contact is a spot with Holm's constriction and the contact resistance (R<sub>c,e</sub>, R<sub>c</sub>) in series for
the conduction properties, Hertz-Mindlin springs for the elasticity, and the gap the structure has drawn closed
through the matrix film around it (Batchelor and O'Brien 1977): spheres drawn 50 nm apart and taken as touching
conduct heat within 3.5 % and carry load within 1.3 % of the same spheres drawn touching. A periodic array, a
particle list or an image keeps the contacts it has. Interfacial thermal resistance
between filler and matrix and at filler-filler contacts is applied on the voxel faces. Anisotropic fillers (for
example h-BN platelets) carry their conductivity tensor rotated with each particle.

### Mechanics

Stiffness, engineering constants and the thermal-expansion tensor with FANS (the default), the
periodic voxel finite elements of NASA PuMA solved with an FFT preconditioner whose iteration count does not grow with
the grid (seven load cases on 96³ voxels in 49 s, 11 times faster than MINRES on the same discretisation; on an NVIDIA
GPU through AMReX and cuFFT), or on the fitted mesh (the default from 5.13.0 to 5.14.0: within −7 to +5 % of Smith's
measured moduli of glass-filled epoxy, where voxel elements of the same grid are 6 to 20 % high with the resin films
of 5.17.3 and were 15 to 35 % high before), optionally above
the glass transition. A mechanical test in tension or compression, controlled by displacement, strain, force or pressure on a
specimen of given length and area, with free or confined sides, gives the force-displacement line, the apparent
modulus and Poisson's ratio, the stress and strain fields in the RVE and the load at which the matrix reaches its
strength.

### Finite elements on a mesh fitted to the particles (5.9.0)

The
conduction-type properties and the stiffness and thermal expansion are solved on a tetrahedral mesh that follows the
particles' exact surfaces instead of the voxels - no staircase, and a film of matrix between two particles thinner than
a voxel carried at its width - with linear elements that give FEniCSx's values to twelve digits on the same mesh. The mesh is the lattice of
the voxel corners or an octree graded by the particles' sizes (Auto takes the octree where it has a quarter fewer
tetrahedra); the multigrid solve runs on all cores; every FEM result is drawn in 3D on the mesh itself, the voxel
solver's beside it. Since 5.15.0 the voxel solvers are the default again - the FEM took real cases on fine grids several
times the time and memory - and the presets whose values were measured on the FEM choose it themselves.

### Touching particles separated by a resin film on the voxels (5.16.0)

The finite volume puts a resin film on every
voxel face two particles share, as thick as the gap of their surfaces there and at least the thinnest film t0, as the
body-fitted FEM separates them; the contacts of conductive fillers keep their contact resistance. Against the FEM with
films, alumina in epoxy at 0.40 / 0.267 µm voxels: spheres 40 vol% -3 / -5 %, spheres 60 vol% -13 / -12 %, cubes
45 vol% -11 / -9 %, polyhedra 50 vol% -14 / -10 %, where faces joined at the touching voxels read +37 to +196 %. The
GPU worker solves the same films.

### Voxel films by the FEM's rules, along each face's axis; gap voxels and contact links (5.17.2)

A film is max(t0,
gap) / k_matrix with the two particles' R_int and R_c in series, and an overlapping pair is moved apart by its depth
along the line of the centres, as on the FEM. Every face carries the film as its axis crosses it (divided by the film
normal's component along the axis), so a slanted film conducts as it is and not by the grid's staircase: a simple
cubic lattice of touching spheres turned by 53 deg reads within 1 % of the aligned one from 30 voxels a diameter (with
the normal gap on every face +3 to +7 %, with R_int on every face as if square +1 to +7 %). A matrix voxel in a gap
narrower than a voxel conducts as that gap along each axis between the two particles; the contacts of conductive
fillers conduct beside their films through the FEM's spot model - on the faces two particles share, or from voxel to
voxel across the resin (links in the finite-volume operator, as the FEM joins the vertices of its two patches).
Particles of a phase whose overlap is permitted are joined only where they overlap. The FEM's contact patches are found
around each particle's own surface point (up to 5.17.1 around the middle of the gap, which lost contacts across wide
gaps depending on the mesh). The EMI frequency sweep and the electric potential of Joule heating solve the same films
and contacts. Nickel rods 12 vol% (EMI preset) read 3.9-4.2e4 S/m in the plane on voxels of 0.3 to 0.1 um against the
FEM's 4.0-4.1e4; silver spheres 35 vol%, an insulator on the voxels before, read 8.1e5 S/m against the FEM's 7.7e5;
silver flakes 20 vol% 1.87e6 against 2.02e6 in the plane. The finite volume approaches the converged value from below
and the FEM from above: touching alumina spheres 60 vol% read 2.00 / 2.08 / 2.10 W/mK at 10 / 20 / 30 voxels a
diameter against the FEM's 2.25 / 2.22 / 2.20, irregular polyhedra 55 vol% 1.40 / 1.55 / 1.60 against 1.81 / 1.79 /
1.76. The Auto grid therefore puts 20 voxels across a particle (Standard; Fast 10, Accurate 30) where touching
particles conduct through films on the voxels, and for the voxel elasticity, whose resin films came with 5.17.3 (below).

### Resin films in the voxel elasticity (5.17.3)

FANS separates touching particles by the FEM's resin film, max(t0,
gap): every element of a particle that shares a node with an element of another particle becomes a laminate of its
own material and half the film, layers normal to the film (Backus averaging, the thermal stresses included). The
thermal expansion, the state above Tg, the moisture swelling, the mechanical test and the warpage of a film (each
layer at the temperature of its voxel) use the same elements. At 10 / 20 / 30 voxels a diameter, against the FEM on the
same particles: AlN spheres 40 vol% in epoxy E 10.9 / 9.7 / 9.2 GPa (FEM 8.7; up to 5.17.2 15.4 / 10.8 / 9.8) and
alpha 28.9 / 29.5 / 29.9 ppm/K (FEM 30.8); alumina spheres 60 vol% 31.2 / 30.5 / 29.8 GPa (FEM 26.7-27.0; 88 / 65 /
55); irregular polyhedra 55 vol% 21.4 / 25.0 / 24.3 (FEM 20.2-20.5; 96 / 64 / 50). A film slanted to the grid is a
staircase of trilinear elements, which does not shear along it as freely as the film (turned filler plates +21 to
+240 % in shear along the film, aligned plates exact), so the voxels stay 10-25 % stiffer where stiff particles touch
in a glassy resin and far stiffer in a soft one - AlN in silicone 1.5 times the FEM's E at 20 voxels a diameter
(3.0 times up to 5.17.2) - where the CTE's check says to take the FEM. Resin voxels taking the film as well, composite
voxels and wider bands were tried and read stiffer. On the FEM each film now expands with its resin (the opening
alpha (1 + nu) / (1 - nu) per width of a layer held in its plane), which raises alpha of dense packings by 3-5 %
(alumina spheres 60 vol% 16.5 -> 17.1 ppm/K, polyhedra 19.8 -> 20.6).

### The voxel finite volume against NASA PuMA (5.17.2)

On the same nine structures (random spheres and polyhedra,
touching and apart, 10 to 40 voxels a diameter) the finite volume gives PuMA's own finite-volume conductivity to
3e-12, 58 times faster at 160^3. Particles 3 % apart, where PuMA's plain voxels converge at 100 voxels a diameter
(polyhedra 1.130, spheres 1.119 W/mK), read 1.08 / 1.11 and 1.13 / 1.13 at 20 / 30 voxels a diameter with the films and
gap voxels, where plain voxels read 2.14 / 1.56 and 1.55 / 1.15. A property asked of the FEM on a structure the mesh
cannot be made of (a box that is not a cube, coated particles, a compressed structure, sections) falls back to the
finite volume with its films; up to 5.17.1 the fallback went without them (a turned square lattice of touching
alumina spheres: 3.95 W/mK against 1.65). A contact whose spot is wider than the voxel faces of its patch can carry is
marked in the log (-20 % for a spot 3.3 voxels across its radius against a neck resolved by PuMA).

### Bonded contacts as wide as entered, at the loading entered (5.18.2)

The necks between sintered or pressed particles on
the tetrahedral FEM ended at 0.71 of their radius at the particles' surfaces, and what lay beyond depended on the mesh: one
sintered paste read 50 to 64 µΩ·cm from mesh to mesh. They now agree within 1.5 % once 2 cells span a neck's radius (the
log states it), and with FEniCSx on a lattice of necked spheres. The necks' material comes from the particles they join instead of being added.

### Loose conductors on the FEM (5.18.1)

The conduction solve of the tetrahedral FEM could stop unconverged after 3,000
iterations where metal particles that touch nothing lie in a pore or a resin (a sintered paste, a porous metal). The
multigrid now tells strong connections from weak ones and leaves out the null mode of a periodic problem: such a
structure of 10.5 million tetrahedra converges in 167 iterations, and an ordinary compound in half to two thirds of the
iterations it took before, with the same conductivity.

## Speed, memory and the GPU

### Every core and the GPU for every analysis (5.18.0)

What still ran on the CPU beside an NVIDIA GPU runs on it now:
FANS with the resin films between touching particles, turned conductivity tensors (boron nitride platelets), films
between walls with the solves of the Joule heating, the multigrid solves of the tetrahedral FEM, of the Stokes flow and
of the diffusion, the frequency sweep and the full-wave simulation of the EMI shielding, and the grain analysis. Each
kind is checked once against MPSim's own solver before its first use. What still ran on one core of the CPU runs on
all of them: on a 14-core laptop a permeability takes 9 s instead of 32 s (96³), a FEM conduction 17 s instead of 39 s (9.9 million
tetrahedra), the full-wave check 4.4 minutes instead of 37, the porosimetry, percolation and pore network a half to a
twentieth of the time - with the numbers of PoreSpy, scikit-image and PuMA, which the self-test compares.
The permeability is also more accurate: the solve stopped too early on large grids, and the value was off by about
1 % on 96³ voxels in 5.17.4; it now equals the converged one to 1e-8.

### Large grids without paging (5.17.0)

The finite volume and FANS keep as little as they can: a face's conductance is
read from a table by the labels of its voxels, the stiffness acts in the modes of the voxel element (250 operations a
voxel instead of 1,150), and the preconditioner works in single precision, which steers the iterations and not the
result. A conduction solve takes 38 bytes per voxel (130 before, 280 and more on the adaptive grid it used on a GPU), a
FANS solve 70 (180 before): 11 and 20 GB at 656³, so a 64 GB PC holds both with room to spare. On a 256³
moulding compound of irregular polyhedra (14 cores) a conductivity takes 3.0 s instead of 7.0 s, an elastic load 17 s instead
of 101 s, with the same iterations and values. The GPU worker runs the same two algorithms in 44 and 70 bytes of the card's
memory, and a solve that does not fit goes to the CPU with the reason in the log. The local thickness, the two-point
correlation and the orientation tensor of the voxels are computed on every core in a fraction of the memory. On the same
problem the finite volume gives NASA PuMA's conductivity to twelve digits. The structure generation is that of 5.16.0.

### GPU and every core (5.15.0)

On a PC with an NVIDIA GPU of compute capability 6.0 or newer (Pascal to Blackwell;
only the driver is needed) the periodic finite-volume solves and FANS - elasticity, thermal expansion and the creeping
flow of a compression - run on the GPU through AMReX (Lawrence Berkeley National Laboratory, BSD-3-Clause), whose
worker MPSim ships; the particle dynamics runs there with Taichi. Before its first solve the GPU worker is checked
against MPSim's own solvers (the conduction to 1e-6, FANS to 1e-6) and is not used if it differs or cannot start; its
solves run side by side as far as the card's memory holds. AMReX's adaptive grid, an independent solver on request, keeps
every interface and contact at voxel resolution and coarsens only the inside of uniform regions;
a grid of 256 voxels or more is rounded to a multiple
of 8 (16 from 512, at most 2.9 % longer), which the FFT takes well. Without a GPU MPSim's own solvers run on every
core. The Monte-Carlo equilibration of a packing moves a class of 2,000 spheres or more in blocks on every core (16,264
spheres: 3.3 times faster, the same contacts within the scatter between random seeds, the same packing on any number
of threads).

### Structures on the GPU (5.16.0)

The steps that take a dense packing's time run on an NVIDIA GPU through Taichi:
the growth of spheres and clumps, the energy minimisation (FIRE) of spheres and of the exact shapes - polyhedra by
separating axes, ellipsoids by their contact function, aligned cylinders - and the Monte-Carlo moves of spheres and
polyhedra, made on the cells of a 3D chess board as HPMC makes them (J. A. Anderson, M. E. Irrgang and S. C. Glotzer,
Comput. Phys. Commun. 204, 21-30 (2016), doi:10.1016/j.cpc.2016.02.024). The kernels are the CPU code's steps; before
their first use they are checked against it (11 paths, to 1e-6 of the size; the CPU build of the kernels agrees to
1e-14 and below). A packing that stops short of its loading is packed again from fresh random starts before it counts
as short, spheres only below their random close packing, and a structure that still misses its loading is solved as
built and says so - with the densest packing found beside the loading reached. Sections draw each particle's boundary,
so touching particles of one phase read as separate grains.

### The GPU's finite volume again, with the contact links (5.17.4)

In 5.17.2 and 5.17.3 a finite-volume solve on a
computer whose GPU passed MPSim's check stopped with an error: every solve passes the contact links of the network, and
the GPU's call did not take them (there, set *Finite-volume solves* to *On the CPU*; the values are the same). The GPU
worker's conjugate gradients now take the links from voxel to voxel of the conductive network, checked before their
first use against the CPU's solver on a cell with 120 random links (on the worker's CPU build to 1e-11, with the same
iterations). A new self-test runs the GPU's calls with every argument the runs pass, on any computer. Beside a GPU,
FANS with resin films, turned conductivity tensors, films between walls, the electro-thermal steps of Joule heating
and the tetrahedral FEM still solved on the CPU in 5.17.4 (5.18.0 moved them to the GPU, above).

### Parallel execution

Every solve runs on all the cores given to it: the finite-volume conduction and EMI solves,
FANS, and PuMA's Stokes flow, diffusion and finite elements, whose single-threaded Python and NumPy parts MPSim runs
in parallel kernels with the same equations (a 96³ Stokes direction: 390 s on one core in PuMA's own path, 29 s on
14 threads). Independent solutions (each property and direction, each EMI frequency, the structure analyses, and on
a CPU the shear rates of a particle-dynamics flow curve) run side by side within the free memory, and the cores of a
finished solve go to those still running. A run that goes
alone takes every core of the PC by default; several runs share them. The structure is built on all cores too: the
placement of particles, their drawing on the grid and the repair of overlaps give exactly the structure of one core
(octahedra at 45 vol%: 23.4 s → 7.7 s; flakes with spheres on 248³: 299 s → 105–118 s).

## Analyses

### Rheology

Effective viscosity of underfills, moulding compounds and pastes from a creeping-flow solution on the RVE
and, for dense fillers of any shape, from particle dynamics in which every filler translates, rotates and collides in
the sheared resin (lubrication, friction, van der Waals attraction; cubes, platelets and rods as rigid clumps of
spheres; NVIDIA GPU or CPU). The particle dynamics also provides the particle-size effect and the shear thinning
caused by attraction. Krieger-Dougherty with the maximum packing fraction of the actual size distribution, flow
curves, capillary underfill filling time and filler settling complete the analysis.

### Moisture

Effective moisture diffusivity (solved on the water activity), saturated uptake, the uptake curve of a
part and hygroscopic swelling.

### Curing (5.19.0)

Conversion, exotherm through the part, glass transition, gel and vitrification of the resin over the oven's temperature
(Kamal–Sourour with diffusion control, DiBenedetto), its chemical and thermal strain, and the strain of the filled
compound from elastic solves of its microstructure.

### Electromagnetic shielding

Frequency-resolved complex homogenisation coupled with a transmission-line model, and a
full-wave simulation of the RVE slab (FDTD, voxel by voxel, on the GPU or every core; openEMS on request) that is run by
default to verify the homogenisation.

### Porous media

Permeability (Stokes flow), filtration efficiency by particle tracking, diffusion and tortuosity,
acoustic absorption (Johnson-Champoux-Allard), radiative extinction, porosimetry, pore networks, percolation paths
and grain statistics.

### Coupled analyses of a thin film

Thermal stress and warpage: the steady temperature field of the heat flowing
through the film, every voxel's thermal strain at its own temperature (α1 or α2 and the glassy or rubbery modulus by
its Tg), and classical laminate theory for the curvature of the film free, on a substrate or held flat. Joule heating:
the potential with every voxel's conductivity at its temperature, the heat of the current split exactly between voxels,
and the temperature, solved in turn to a steady state at each step of a current or voltage sweep, up to thermal
runaway.

### Electrical contact resistance

The particles of a conductive paste or adhesive can carry an electrical contact
resistance on their contacts, fitted to a measured resistivity in the Calibration tab (5.7.0).

## Studies

### Calibration

Unknown material values (interfacial and contact resistance, the conductivity of a filler grade, the
bound resin layer or the adhesion of a filler surface) are determined from measured effective properties, including
viscosity: the acoustic and diffuse mismatch models as a starting point, an identifiability check, a Bayesian calibration
on an RVE or particle-dynamics surrogate with credible intervals, and the next measurement that adds the most
information. Every parameter set solved is listed with the value each sample gave; a measurement that no value in the
ranges reaches is flagged with the reason. The resin films between touching particles carry the interface resistance too; a contact
resistance on top of it can be a second unknown.

### Studies

Design of experiments (full factorial, one factor at a time, Latin hypercube; the share of a filler in a
fixed filler content as a factor; one fixed grid for all cases or a grid per case), Gaussian-process surrogates,
single-objective optima and NSGA-II Pareto fronts. The result table lists, next to each input, the filler content and
filler shares realised in the generated structure.

### Sensitivity analysis

The finished cases of a study are asked which inputs move a response, alone and together,
by 25 measures of every family in common use: Pearson, Spearman, Kendall, partial and partial rank correlation;
standardised (rank) regression, the ANOVA of a response surface with its Pareto chart of effects, the LASSO path;
correlation ratio, mutual information, distance correlation and HSIC; Gaussian-process length scales, random-forest
and gradient-boosting importance, SHAP; Sobol indices on the surrogate, a polynomial chaos expansion in closed form,
eFAST, Morris, DGSM and PAWN. Six models are scored by cross-validation, and the consensus weighs every model-based
measure by its Q². Interactions are read by Sobol S₂, the PCE, SHAP interaction values, Friedman's H and the ANOVA,
with partial dependence, ICE and ALE; every response of a study can be compared at once.

### Linked inputs

A DOE factor or a calibration unknown can set further inputs: the same value (`x`), a ratio
(`0.8*x`) or a function of several factors (`sqrt(x1*x2)`). Two grades of one filler can thus share one interfacial
resistance, which reduces the number of factors and lets the measurements determine a single value.

## Views and reports

### Visualisation

An interactive 3D view (vtk.js) with particles as smooth surfaces, as crisp voxels or, for a run
solved on the body-fitted mesh, as the finite elements themselves; every phase with its own opacity and a Solo view of
one filler of a blend; fields on the RVE faces and on sections, arrows, animated field lines and pore networks; publication figures rendered on the server
(PyVista); animations saved as GIF; live fields during the solution; a single-file HTML report for every run.

## Every analysis

| Group | Analysis | Solver | Main results |
|---|---|---|---|
| Conduction | Thermal conductivity | Periodic FV (default), body-fitted tetrahedral FE (the default from 5.12.0 to 5.14.0, with interface and contact resistances and the contacts between particles of a cured composite), NASA PuMA FE | k tensor, directional k(n), diffusivity, area-specific resistance, bounds and mean-field models |
| | Electrical conductivity | Periodic FV (default), body-fitted tetrahedral FE with the contacts of a cured composite (the default from 5.13.0 to 5.14.0), NASA PuMA FE | σ tensor, resistivity, sheet resistance, percolation, contacts per particle |
| Electromagnetics | Permittivity and loss | as the electrical conductivity | Dk tensor, Df, local field enhancement per region |
| | Magnetic permeability | as the electrical conductivity | μr tensor |
| | EMI shielding | Complex homogenisation → scikit-rf; full-wave FDTD check (built-in or openEMS) | SE(f) with reflection, absorption and multiple-reflection terms, validity limits |
| Mechanics | Elasticity and thermal expansion | FANS voxel FE (default), body-fitted tetrahedral FE with the contacts between particles (the default from 5.13.0 to 5.14.0), NASA PuMA FE | C\*, S\*, E, G, ν, Hill moduli, anisotropy index, α tensor, thermal stress per region; optionally α2 and E above Tg |
| | Mechanical test (tension or compression) | Effective stiffness + one solve at the test load with the elasticity's method | Force-displacement line, apparent modulus, Poisson's ratio or lateral stress, von Mises and axial stress and strain fields, load at the matrix strength |
| Multiphysics | Thermal stress and warpage (thin film) | Film FV heat flow → FANS voxel FE with a thermal eigenstrain per voxel → laminate theory | Temperature field, curvature and warpage, in-plane stress through the film, largest principal and peeling stress per region, substrate stress |
| | Joule heating (thin film) | Film FV potential and heat solved in turn with σ(T) | Voltage, peak and face temperatures per step, runaway estimate, current-density and Joule-heat fields |
| Process | Curing | Kamal–Sourour with diffusion control and heat conduction through the part; DiBenedetto; elastic solves of the RVE | Conversion, exotherm, Tg, gel and vitrification, strain of the resin and of the compound |
| | Sintering (particle arrangement) | Particle model with a neck radius and an approach per contact | Neck radius, density, shrinkage, contacts and resistivity over time; the necked structure for every analysis |
| | Cure during the compression | Kamal–Sourour + Castro–Macosko in the 3D compression | Conversion, viscosity, stress and temperature against time, gel stop |
| Rheology | Viscosity and flowability | FANS creeping flow; particle dynamics (lubrication DEM); Krieger–Dougherty with Farr–Groot φm | Relative viscosity, flow curve, φm, underfill filling time, settling, local shear-rate field |
| Reliability | Moisture uptake and swelling | Periodic FV on the water activity; swelling eigenstrain with the elasticity's method | D_eff tensor, saturated uptake, uptake curve, swelling strain and CME |
| Porous media | Permeability | NASA PuMA Stokes FE | K tensor, Kozeny–Carman constant, hydraulic tortuosity |
| | Filtration efficiency | Particle tracking in the Stokes field | Efficiency per particle size, most penetrating size, quality factor |
| | Diffusion and tortuosity | NASA PuMA | τ, D_eff/D₀, formation factor, MacMullin number, Knudsen and Bosanquet diffusivities |
| | Acoustic absorption | JCA model from the computed fields | Absorption, surface impedance, octave bands, NRC |
| Radiation | Radiative extinction | Ray casting (the rays of NASA PuMA) | Extinction coefficient, Rosseland k_rad(T) |
| Structure | Porosity and size distributions | PoreSpy, NASA PuMA | Open/closed porosity, local thickness, chords, two-point correlation |
| | Porosimetry | PoreSpy | Intrusion/extrusion curves, bubble points |
| | Pore network | PoreSpy SNOW2 | Pores, throats, coordination numbers |
| | Percolation paths | Connected components, geodesic distance | Spanning fractions, geodesic tortuosity, largest passing sphere |
| | Grain analysis | Particle list, PoreSpy, PuMA structure tensor | Size distribution, sphericity, orientation tensor, spacing, clusters |
| Inverse problems | Calibration | RVE surrogate (Gaussian process), Bayesian posterior | Unknown material values with credible intervals, identifiability, next measurement |
| Studies | Sensitivity analysis of a DOE | Statistics of the runs; six cross-validated models (GP, random forest, gradient boosting, PCE, response surfaces); Sobol, eFAST, Morris, DGSM, PAWN on the surrogate | Consensus ranking of 25 measures with its agreement (Kendall W), interactions by five measures, partial dependence and ALE, every response at once |

Each result states the method that produced it. Conduction and thermal-expansion results are compared with rigorous
bounds (Wiener, Hashin–Shtrikman, Schapery); a value outside a rigorous bound is reported as a failed check.
