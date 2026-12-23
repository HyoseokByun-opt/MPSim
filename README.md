<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_dark.png">
    <img src="docs/images/logo_light.png" alt="MPSim - Material Property Simulation" width="54%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-5.18.1-0b62c4" alt="version 5.18.1">
  <img src="https://img.shields.io/badge/python-3.11-3776ab" alt="Python 3.11">
  <img src="https://img.shields.io/badge/platform-Windows%2010%20%7C%2011%20x64-555555" alt="Windows 10 | 11 x64">
  <img src="https://img.shields.io/badge/license-MIT-2da44e" alt="MIT licence">
  <a href="https://doi.org/10.5281/zenodo.23120194"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.23120194.svg" alt="DOI 10.5281/zenodo.23120194"></a>
  <img src="https://img.shields.io/badge/self--test-175%20checks-2da44e" alt="175 self-test checks">
  <a href="#documentation"><img src="https://img.shields.io/badge/user%20guide-EN%20%7C%20KO-8250df" alt="user guide in English and Korean"></a>
</p>

<p align="center">
  <b>MPSim (Material Property Simulation)</b> computes the effective properties of semiconductor materials
  from their microstructure, in a browser workspace.
</p>

<p align="center">
  <a href="https://hyoseokbyun-opt.github.io/MPSim/">Website</a> ·
  <a href="#software-description">Description</a> ·
  <a href="#analyses">Analyses</a> ·
  <a href="#application-example-a-mould-underfill-from-flow-to-cure">Example</a> ·
  <a href="#verification">Verification</a> ·
  <a href="#installation">Installation</a> ·
  <a href="https://github.com/HyoseokByun-opt/MPSim/releases/latest/download/MPSim-User-Guide-EN.pdf">User guide</a> ·
  <a href="#citing">Citing</a>
</p>

<p align="center">
  <img src="docs/images/banner.png" alt="Microstructures and fields computed with MPSim" width="100%">
</p>

## Software description

MPSim (Material Property Simulation) has been developed to compute effective material properties and to perform
material response simulations on digital microstructures of composite and porous materials. MPSim generates
artificial microstructures on a voxel representative volume element (RVE), with fillers of arbitrary shape, size
distribution and orientation, pores, coatings and thin films, and solves the governing equations on the RVE with
validated open-source solvers. The results comprise the effective property tensors, the local fields (temperature,
heat flux, electric field, stress, water activity, flow velocity) and a set of checks on the representativeness of the
RVE.

The software targets the materials of semiconductor packaging, devices and process equipment: moulding compounds,
underfills, thermal interface materials, conductive adhesives, low-k and high-k dielectrics, EMI absorbers, porous
ceramics and filters. The workflow is carried out in a single browser workspace: material definition, microstructure
generation, voxel grid, RVE checks, solution, and the evaluation of fields, charts and reports. MPSim runs on a single
PC or on a server that is accessed from other computers on the network; data do not leave the machine.

The main capabilities are listed below.

- **Microstructure generation.** Spheres, spheroids of two or three axes (needles, platelets, flakes that are not round),
  cylinders, capsules, cubes, cuboids, superellipsoids, polyhedra (irregular grains, each with a shape of its own if wanted)
  and connected networks with full 3D rotation; normal and log-normal size distributions with bounds, or a measured
  particle-size distribution loaded from the analyser's file (by volume or by number). Every dimension beyond the size can
  have a distribution of its own, independent of it (a fibre's length, a flake's thickness ratio, a box's edges), and the
  size can be read as the volume-equivalent diameter that laser diffraction reports. Coated and hollow particles, several
  filler phases in one RVE, pores as a material phase and gas matrices. Spheres near random close packing are packed by
  the jamming protocol (overlap energy minimised from random positions at full size, the size bisected where it does not
  vanish; C. S. O'Hern et al., Phys. Rev. E 68, 011306 (2003)) and reach it without overlap - equal spheres jam at 0.639-0.646 (asked at 64 vol%, 62.7), a
  log-normal size of CV 0.5 0.68 (5.14.0; the growth had stopped at 61.5 and 0.65); spheroids, platelets and rods with
  their exact contact function (J. W. Perram, M. S. Wertheim, J. Comput. Phys. 58, 409 (1985)), aligned ones as spheres in
  a stretched box, cylinders along one axis with their exact overlap, so that none is shrunk to clear an overlap (random
  platelets at 55 vol%: 55.0, where clumps of spheres reached 45.7 with 1,063 of 1,134 shrunk); cubes, cuboids and
  polyhedra - regular ones and irregular grains like crushed silica - with their exact overlap by separating axes, grown
  from half their size with Monte-Carlo moves between the steps (log-normal irregular grains at 62 vol%: 62.0 in 196 s,
  where clumps reached 59.9 with 721 shrunk in 792 s; random cubes, octahedra and dodecahedra jam at 0.65-0.66, near
  shaken dice); other shapes, and polyhedra with them, by rigid-clump relaxation with an exact-shape repair;
  spheres of very different sizes (a coarse and a fine filler, a wide distribution) are packed largest first, which
  takes minutes where growing all of them at once took an hour (alumina 2.4 + 0.3 µm, 50.5 vol% in a 10 µm film: 139 s
  against 3,807 s) and leaves the small spheres around the large ones within 4-9 % of the equilibrium of a hard-sphere
  mixture, where the growth at once jammed twice as many against them (k<sub>z</sub> 6 % high).
  Every structure is drawn again once built to count the voxels that lie in two particles, whatever made it. Particles
  may touch, as in a filled compound (the default), or are kept a set number of voxels apart. Real particles in a resin
  touch but do not interpenetrate, so the overlap Auto (5.12.0) allows an overlap only as far as it still stands for
  touching particles: a loading that packs is drawn without overlap; a packing that stops within 2 % of the particles'
  size is drawn at full size where it stands (touching neighbours then overlap by at most 2 % of their size, and the
  tetrahedral FEM separates them again at a face with a resin film); a loading further off is not forced - the
  particles keep the sizes entered, the structure is packed again with less content and the run stops before the solves,
  with the random close packing of the size distribution as the reference (Farr-Groot): spheres asked above it are not
  grown at all (equal spheres at 60-62 vol% are packed to full size without overlap, at 64 vol% grown in place by 0.27 %
  - 1.7-1.8 % before the jamming protocol of 5.14.0; at 66 vol%, above their random close packing of 64.3 %, the run
  stops; log-normal spheres of CV 0.3 reach 65 vol% without overlap). Overlaps merged into solid necks
  raised the conductivity of 60 vol% spheres by 55-75 %; separated, they read 0 to 8 % below packings made without
  overlap, as the arrangement differs. Overlap in whole voxels until the content is reached - the default up to 5.11 - remains a choice for
  comparison and for particles that do merge (sintered, pressed). A DOE whose factor is a particle size shows the size
  each case holds beside the content. A structure that misses its loading by more than the tolerance of its quality level is not solved
  (5.9.0): the run stops and says what was reached. The generator was audited at 40-70 vol% for every shape, size
  distributions of CV 0.2-0.5 and blends on 256³-400³ grids (5.9.0): irregular grains at 60 vol% that had locked in
  the dense packing and fallen back to 40 % reach 59.5 %, platelets that a share of overlap had sent to 43 % reach
  49.3 % at their sizes, and every case reaches its loading within 2 %, its mean sizes within 2 % of the input (3 % with
  only 800 particles in the box). 5.14.0 pushed every way of building a structure to its limit (93 harsh cases of every
  shape, distribution, orientation, film, section, dispersion and overlap setting) and removed every limit that came
  before the physics did (guide 5.5): bimodal 10:1 blends at 72 vol% and 150,000 spheres pack in minutes (they had not
  finished in 20), aligned platelets in seconds, a film as thick as its spheres is made (it stopped with "do not fit").
  Every structure sets the sizes it holds against the input, dimension by dimension (means, D10/D50/D90 by number and
  by volume, a two-sample test, a check), while the run goes on; up to 5.6.5 the random placement of non-spherical
  particles dropped the smallest of every round (a log-normal CV of 0.34 came out as 0.15-0.20, the number mean 9-50 %
  high), which 5.6.6 corrects. The particles are written as files (particles.csv with every particle's centre, dimensions
  and rotation, the polyhedra's vertices, the size distributions) from which another program redraws the structure
  voxel for voxel. Sphere packings can be sheared in the resin by
  particle dynamics before they are drawn, which yields the arrangement of a compound after flow. Fillers and further
  matrix materials can be confined to sections (slabs) of the RVE, so that two compounds, a filled layer on an unfilled
  one or a resin interlayer are modelled as one structure.
- **Structures from images.** A 3D TIFF - a CT or FIB-SEM reconstruction, a segmented label image, MPSim's own
  structure.tif - is read as the RVE: 8/16-bit grey, palette or RGB stacks, a 2D image extruded along z; every grey value,
  colour or grey-value range (thresholds entered or found by the multi-level Otsu method) becomes the matrix or a phase
  of a library material, and every voxel analysis runs on it. Grain analysis separates the touching particles of each
  phase (a periodic marker watershed of the distance to their surface) and reports them beside the connected regions.
  The viscosity runs on an image too: the particle dynamics shears its separated particles from where they are, as
  spheres of their volume-equivalent sizes, and the RVE flow solve takes the image itself. A structure written as
  structure.tif and read back gives the same labels and the same conductivity.
- **Structures from particle lists.** particles.csv - written beside every run with particles, and for the particles
  found in an image - is read back and drawn by the generator's own raster: the same structure voxel for voxel (every
  shape, bulk and film), in seconds instead of a new generation; a plain table of spheres (x, y, z, d, phase) serves as
  well. Result Viewer → Use as the structure takes a finished run's particles; the particle dynamics starts from them.
- **Compression while the resin flows.** The periodic RVE is shortened along z with its sides free or held, step by
  step: each step solves the three-dimensional creeping flow of the whole RVE on its voxels (every resin with its own
  viscosity, the filler spheres rigid, the pores a compressible gas), the spheres move as rigid bodies and the resins
  and pores as material markers that keep the volume of an incompressible resin. The result is the compressed box,
  solved by every analysis, with the strain and von Mises stress of each region, how far the pores close and whether
  particles pass into another resin; the whole box of every step is kept and played step by step in 3D. The resins can cure meanwhile: Kamal–Sourour kinetics,
  the Castro–Macosko viscosity rise to the gel point and a lumped energy balance with the mould, closing at a set strain
  rate or no faster than a set axial stress.
- **Coupled analyses of a thin film.** Thermal stress and warpage: the steady temperature field of the heat flowing
  through the film, every voxel's thermal strain at its own temperature (α1 or α2 and the glassy or rubbery modulus by
  its Tg), and classical laminate theory for the curvature of the film free, on a substrate or held flat. Joule heating:
  the potential with every voxel's conductivity at its temperature, the heat of the current split exactly between voxels,
  and the temperature, solved in turn to a steady state at each step of a current or voltage sweep, up to thermal
  runaway.
- **Electrical contact resistance.** The particles of a conductive paste or adhesive can carry an electrical contact
  resistance on their contacts, fitted to a measured resistivity in the Calibration tab (5.7.0).
- **Uneven dispersions.** The same recipe can be arranged unevenly to compare with the even dispersion: particles only
  in a region of the box, a loading graded along an axis, or a share of the particles gathered in clusters. The
  packing follows the requested density by Monte-Carlo moves weighted against the crowding of hard spheres, and the
  arrangement realised is measured and reported.
- **RVE sizing.** The RVE edge is 7 times (Standard) or 10 times (Accurate) the largest particle, a criterion determined
  with the statistical method of Kanit et al. (2003). The volume-fraction error, octant homogeneity, directional scatter
  and convergence are checked on every run; several realisations provide a 95 % confidence interval. An RVE too large
  to solve can be replaced by small ones solved again with new arrangements until the 95 % interval of every mean is
  within a target (a statistical RVE after the same paper), and the random seed is a DOE factor.
- **Thin films.** Periodic in x and y, with the real film thickness in z and every particle inside the film.
- **Structures on the GPU (5.16.0).** The steps that take a dense packing's time run on an NVIDIA GPU through Taichi:
  the growth of spheres and clumps, the energy minimisation (FIRE) of spheres and of the exact shapes - polyhedra by
  separating axes, ellipsoids by their contact function, aligned cylinders - and the Monte-Carlo moves of spheres and
  polyhedra, made on the cells of a 3D chess board as HPMC makes them (J. A. Anderson, M. E. Irrgang and S. C. Glotzer,
  Comput. Phys. Commun. 204, 21-30 (2016), doi:10.1016/j.cpc.2016.02.024). The kernels are the CPU code's steps; before
  their first use they are checked against it (11 paths, to 1e-6 of the size; the CPU build of the kernels agrees to
  1e-14 and below). A packing that stops short of its loading is packed again from fresh random starts before it counts
  as short, spheres only below their random close packing, and a structure that still misses its loading is solved as
  built and says so - with the densest packing found beside the loading reached. Sections draw each particle's boundary,
  so touching particles of one phase read as separate grains.
- **Touching particles separated by a resin film on the voxels (5.16.0).** The finite volume puts a resin film on every
  voxel face two particles share, as thick as the gap of their surfaces there and at least the thinnest film t0, as the
  body-fitted FEM separates them; the contacts of conductive fillers keep their contact resistance. Against the FEM with
  films, alumina in epoxy at 0.40 / 0.267 µm voxels: spheres 40 vol% -3 / -5 %, spheres 60 vol% -13 / -12 %, cubes
  45 vol% -11 / -9 %, polyhedra 50 vol% -14 / -10 %, where faces joined at the touching voxels read +37 to +196 %. The
  GPU worker solves the same films.
- **Fines in the matrix (5.17.1).** The part of a size distribution below its lower bound stays a fine suspension in the
  resin between the drawn particles instead of being drawn as larger particles: a grade with a tenth of its volume below
  the bound, at 50 vol%, gives 45 vol% of drawn particles in a resin holding 9 vol% fines. The effective matrix takes
  Maxwell-Garnett with the interfacial resistance on every fine particle (Nan et al., J. Appl. Phys. 81, 6692 (1997),
  doi:10.1063/1.365209) for the conduction and Mori-Tanaka for the elasticity; the films between touching particles stay
  pure resin, with the two particles' interfacial resistances on their faces as on the FEM. The input curve by volume is
  drawn weighted by volume, so the few large particles of a wide distribution are sampled as well as its body.
- **Voxel films by the FEM's rules, along each face's axis; gap voxels and contact links (5.17.2).** A film is max(t0,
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
  particles conduct through films on the voxels, and for the voxel elasticity, which joins touching particles through
  the faces they share and reads stiff from above (before, a run of the CTE alone kept the coarser grid): AlN spheres
  40 vol% in epoxy E 15.4 / 10.8 / 9.7 GPa at 10 / 20 / 33 voxels a diameter against the FEM's 8.7. In dense packings the
  voxels stay two to three times too stiff at 20-30 voxels (alumina spheres 60 vol% 65 / 55 GPa against 27); take the
  FEM for dense, high-contrast fillers (from 5.17.3 the voxel elasticity carries resin films, below).
- **The voxel finite volume against NASA PuMA (5.17.2).** On the same nine structures (random spheres and polyhedra,
  touching and apart, 10 to 40 voxels a diameter) the finite volume gives PuMA's own finite-volume conductivity to
  3e-12, 58 times faster at 160^3. Particles 3 % apart, where PuMA's plain voxels converge at 100 voxels a diameter
  (polyhedra 1.130, spheres 1.119 W/mK), read 1.08 / 1.11 and 1.13 / 1.13 at 20 / 30 voxels a diameter with the films and
  gap voxels, where plain voxels read 2.14 / 1.56 and 1.55 / 1.15. A property asked of the FEM on a structure the mesh
  cannot be made of (a box that is not a cube, coated particles, a compressed structure, sections) falls back to the
  finite volume with its films; up to 5.17.1 the fallback went without them (a turned square lattice of touching
  alumina spheres: 3.95 W/mK against 1.65). A contact whose spot is wider than the voxel faces of its patch can carry is
  marked in the log (-20 % for a spot 3.3 voxels across its radius against a neck resolved by PuMA).
- **Resin films in the voxel elasticity (5.17.3).** FANS separates touching particles by the FEM's resin film, max(t0,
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
- **The GPU's finite volume again, with the contact links (5.17.4).** In 5.17.2 and 5.17.3 a finite-volume solve on a
  computer whose GPU passed MPSim's check stopped with an error: every solve passes the contact links of the network, and
  the GPU's call did not take them (there, set *Finite-volume solves* to *On the CPU*; the values are the same). The GPU
  worker's conjugate gradients now take the links from voxel to voxel of the conductive network, checked before their
  first use against the CPU's solver on a cell with 120 random links (on the worker's CPU build to 1e-11, with the same
  iterations). A new self-test runs the GPU's calls with every argument the runs pass, on any computer. Beside a GPU,
  FANS with resin films, turned conductivity tensors, films between walls, the electro-thermal steps of Joule heating
  and the tetrahedral FEM still solved on the CPU in 5.17.4 (5.18.0 moves the voxel ones to the GPU, below).
- **Every core and the GPU for every analysis (5.18.0).** What still ran on the CPU beside an NVIDIA GPU runs on it now:
  FANS with the resin films between touching particles, turned conductivity tensors (boron nitride platelets), films
  between walls with the solves of the Joule heating, the multigrid solves of the tetrahedral FEM, of the Stokes flow and
  of the diffusion, the frequency sweep and the full-wave simulation of the EMI shielding, and the grain analysis. Each
  kind is checked once against MPSim's own solver before its first use. What still ran on one core of the CPU runs on
  all of them: on a 14-core laptop a permeability takes 9 s instead of 32 s (96³), a FEM conduction 17 s instead of 39 s (9.9 million
  tetrahedra), the full-wave check 4.4 minutes instead of 37, the porosimetry, percolation and pore network a half to a
  twentieth of the time - with the numbers of PoreSpy, scikit-image and PuMA, which the self-test compares.
  The permeability is also more accurate: the solve stopped too early on large grids, and the value was off by about
  1 % on 96³ voxels in 5.17.4; it now equals the converged one to 1e-8. The release was built on a laptop without an NVIDIA GPU:
  the GPU routes were run with CPU stand-ins, and no time on a GPU has been measured.
- **Loose conductors on the FEM (5.18.1).** The conduction solve of the tetrahedral FEM could stop unconverged after 3,000
  iterations where metal particles that touch nothing lie in a pore or a resin (a sintered paste, a porous metal). The
  multigrid now tells strong connections from weak ones and leaves out the null mode of a periodic problem: such a
  structure of 10.5 million tetrahedra converges in 167 iterations, and an ordinary compound in half to two thirds of the
  iterations it took before, with the same conductivity.
- **Large grids without paging (5.17.0).** The finite volume and FANS keep as little as they can: a face's conductance is
  read from a table by the labels of its voxels, the stiffness acts in the modes of the voxel element (250 operations a
  voxel instead of 1,150), and the preconditioner works in single precision, which steers the iterations and not the
  result. A conduction solve takes 38 bytes per voxel (130 before, 280 and more on the adaptive grid it used on a GPU), a
  FANS solve 70 (180 before): 11 and 20 GB at 656³, so a 64 GB PC holds both with room to spare. On a 256³
  moulding compound of irregular polyhedra (14 cores) a conductivity takes 3.0 s instead of 7.0 s, an elastic load 17 s instead
  of 101 s, with the same iterations and values. The GPU worker runs the same two algorithms in 44 and 70 bytes of the card's
  memory, and a solve that does not fit goes to the CPU with the reason in the log. The local thickness, the two-point
  correlation and the orientation tensor of the voxels are computed on every core in a fraction of the memory. On the same
  problem the finite volume gives NASA PuMA's conductivity to twelve digits. The structure generation is that of 5.16.0.
- **GPU and every core (5.15.0).** On a PC with an NVIDIA GPU of compute capability 6.0 or newer (Pascal to Blackwell;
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
- **Finite elements on a mesh fitted to the particles (5.9.0, 5.10.0; the default from 5.12.0 / 5.13.0 to 5.14.0, one choice away since 5.15.0).** The
  conduction-type properties and the stiffness and thermal expansion are solved on a tetrahedral mesh that follows the
  particles' exact surfaces instead of the voxels - no staircase, and a film of matrix between two particles thinner than
  a voxel carried at its width - with linear elements that give FEniCSx's values to twelve digits on the same mesh. The mesh is the lattice of
  the voxel corners or an octree graded by the particles' sizes (Auto takes the octree where it has a quarter fewer
  tetrahedra); the multigrid solve runs on all cores; every FEM result is drawn in 3D on the mesh itself, the voxel
  solver's beside it. Since 5.15.0 the voxel solvers are the default again - the FEM took real cases on fine grids several
  times the time and memory - and the presets whose values were measured on the FEM choose it themselves.
- **Conduction.** Thermal, electrical, dielectric and magnetic conduction by a periodic finite-volume solver on the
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
- **Mechanics.** Stiffness, engineering constants and the thermal-expansion tensor with FANS (the default), the
  periodic voxel finite elements of NASA PuMA solved with an FFT preconditioner whose iteration count does not grow with
  the grid (seven load cases on 96³ voxels in 49 s, 11 times faster than MINRES on the same discretisation; on an NVIDIA
  GPU through AMReX and cuFFT), or on the fitted mesh (the default from 5.13.0 to 5.14.0: within −7 to +5 % of Smith's
  measured moduli of glass-filled epoxy, where voxel elements of the same grid are 6 to 20 % high with the resin films
  of 5.17.3 and were 15 to 35 % high before), optionally above
  the glass transition. A mechanical test in tension or compression, controlled by displacement, strain, force or pressure on a
  specimen of given length and area, with free or confined sides, gives the force-displacement line, the apparent
  modulus and Poisson's ratio, the stress and strain fields in the RVE and the load at which the matrix reaches its
  strength.
- **Rheology.** Effective viscosity of underfills, moulding compounds and pastes from a creeping-flow solution on the RVE
  and, for dense fillers of any shape, from particle dynamics in which every filler translates, rotates and collides in
  the sheared resin (lubrication, friction, van der Waals attraction; cubes, platelets and rods as rigid clumps of
  spheres; NVIDIA GPU or CPU). The particle dynamics also provides the particle-size effect and the shear thinning
  caused by attraction. Krieger-Dougherty with the maximum packing fraction of the actual size distribution, flow
  curves, capillary underfill filling time and filler settling complete the analysis.
- **Moisture.** Effective moisture diffusivity (solved on the water activity), saturated uptake, the uptake curve of a
  part and hygroscopic swelling.
- **Electromagnetic shielding.** Frequency-resolved complex homogenisation coupled with a transmission-line model, and a
  full-wave simulation of the RVE slab (FDTD, voxel by voxel, on the GPU or every core; openEMS on request) that is run by
  default to verify the homogenisation.
- **Porous media.** Permeability (Stokes flow), filtration efficiency by particle tracking, diffusion and tortuosity,
  acoustic absorption (Johnson-Champoux-Allard), radiative extinction, porosimetry, pore networks, percolation paths
  and grain statistics.
- **Calibration.** Unknown material values (interfacial and contact resistance, the conductivity of a filler grade, the
  bound resin layer or the adhesion of a filler surface) are determined from measured effective properties, including
  viscosity: the acoustic and diffuse mismatch models as a starting point, an identifiability check, a Bayesian calibration
  on an RVE or particle-dynamics surrogate with credible intervals, and the next measurement that adds the most
  information. Every parameter set solved is listed with the value each sample gave; a measurement that no value in the
  ranges reaches is flagged with the reason (with touching particles the contact resistance is calibrated alongside
  the interface resistance, since the heat crosses the contact faces).
- **Studies.** Design of experiments (full factorial, one factor at a time, Latin hypercube; the share of a filler in a
  fixed filler content as a factor; one fixed grid for all cases or a grid per case), Gaussian-process surrogates,
  single-objective optima and NSGA-II Pareto fronts. The result table lists, next to each input, the filler content and
  filler shares realised in the generated structure.
- **Sensitivity analysis.** The finished cases of a study are asked which inputs move a response, alone and together,
  by 25 measures of every family in common use: Pearson, Spearman, Kendall, partial and partial rank correlation;
  standardised (rank) regression, the ANOVA of a response surface with its Pareto chart of effects, the LASSO path;
  correlation ratio, mutual information, distance correlation and HSIC; Gaussian-process length scales, random-forest
  and gradient-boosting importance, SHAP; Sobol indices on the surrogate, a polynomial chaos expansion in closed form,
  eFAST, Morris, DGSM and PAWN. Six models are scored by cross-validation, and the consensus weighs every model-based
  measure by its Q². Interactions are read by Sobol S₂, the PCE, SHAP interaction values, Friedman's H and the ANOVA,
  with partial dependence, ICE and ALE; every response of a study can be compared at once.
- **Linked inputs.** A DOE factor or a calibration unknown can set further inputs: the same value (`x`), a ratio
  (`0.8*x`) or a function of several factors (`sqrt(x1*x2)`). Two grades of one filler can thus share one interfacial
  resistance, which reduces the number of factors and lets the measurements determine a single value.
- **Parallel execution.** Every solve runs on all the cores given to it: the finite-volume conduction and EMI solves,
  FANS, and PuMA's Stokes flow, diffusion and finite elements, whose single-threaded Python and NumPy parts MPSim runs
  in parallel kernels with the same equations (a 96³ Stokes direction: 390 s on one core in PuMA's own path, 29 s on
  14 threads). Independent solutions (each property and direction, each EMI frequency, the structure analyses, and on
  a CPU the shear rates of a particle-dynamics flow curve) run side by side within the free memory, and the cores of a
  finished solve go to those still running. A run that goes
  alone takes every core of the PC by default; several runs share them. The structure is built on all cores too: the
  placement of particles, their drawing on the grid and the repair of overlaps give exactly the structure of one core
  (octahedra at 45 vol%: 23.4 s → 7.7 s; flakes with spheres on 248³: 299 s → 105–118 s).
- **Visualisation.** An interactive 3D view (vtk.js) with particles as smooth surfaces, as crisp voxels or, for a run
  solved on the body-fitted mesh, as the finite elements themselves; every phase with its own opacity and a Solo view of
  one filler of a blend; fields on the RVE faces and on sections, arrows, animated field lines and pore networks; publication figures rendered on the server
  (PyVista); animations saved as GIF; live fields during the solution; a single-file HTML report for every run.

### The workspace

<p align="center">
  <img src="docs/images/screenshot.png" alt="The workspace: ribbon, command panel, 3D view and inspector" width="100%">
</p>

The ribbon follows the order of a study (Home, Material, Structure, Domain, Structure Analysis, Simulation, Calibration,
DOE, Sensitivity Analysis, Optimization, Results).
The command panel on the left holds the inputs of the active tab, the centre shows the 3D/2D view, the Result Viewer
or the report, and the inspector on the right controls the display and lists every run of the workspace: a click shows a
run in every view, a stopped run starts again from its row, and run folders or run ZIPs from another PC open into the
list. The dock below holds the console and a terminal that shows whether a long run's processes are working. Chapter 3
of the user guide describes the workspace in detail; chapter 33 is a tutorial for every example preset.

## Analyses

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
| | Cure during the compression | Kamal–Sourour + Castro–Macosko in the 3D compression | Conversion, viscosity, stress and temperature against time, gel stop |
| Rheology | Viscosity and flowability | FANS creeping flow; particle dynamics (lubrication DEM); Krieger–Dougherty with Farr–Groot φm | Relative viscosity, flow curve, φm, underfill filling time, settling, local shear-rate field |
| Reliability | Moisture uptake and swelling | Periodic FV on the water activity; swelling eigenstrain with the elasticity's method | D_eff tensor, saturated uptake, uptake curve, swelling strain and CME |
| Porous media | Permeability | NASA PuMA Stokes FE | K tensor, Kozeny–Carman constant, hydraulic tortuosity |
| | Filtration efficiency | Particle tracking in the Stokes field | Efficiency per particle size, most penetrating size, quality factor |
| | Diffusion and tortuosity | NASA PuMA | τ, D_eff/D₀, formation factor, MacMullin number, Knudsen and Bosanquet diffusivities |
| | Acoustic absorption | JCA model from the computed fields | Absorption, surface impedance, octave bands, NRC |
| Radiation | Radiative extinction | NASA PuMA ray casting | Extinction coefficient, Rosseland k_rad(T) |
| Structure | Porosity and size distributions | PoreSpy, NASA PuMA | Open/closed porosity, local thickness, chords, two-point correlation |
| | Porosimetry | PoreSpy | Intrusion/extrusion curves, bubble points |
| | Pore network | PoreSpy SNOW2 | Pores, throats, coordination numbers |
| | Percolation paths | Connected components, geodesic distance | Spanning fractions, geodesic tortuosity, largest passing sphere |
| | Grain analysis | Particle list, PoreSpy, PuMA structure tensor | Size distribution, sphericity, orientation tensor, spacing, clusters |
| Inverse problems | Calibration | RVE surrogate (Gaussian process), Bayesian posterior | Unknown material values with credible intervals, identifiability, next measurement |
| Studies | Sensitivity analysis of a DOE | Statistics of the runs; six cross-validated models (GP, random forest, gradient boosting, PCE, response surfaces); Sobol, eFAST, Morris, DGSM, PAWN on the surrogate | Consensus ranking of 25 measures with its agreement (Kendall W), interactions by five measures, partial dependence and ALE, every response at once |

Each result states the method that produced it. Conduction and thermal-expansion results are compared with rigorous
bounds (Wiener, Hashin–Shtrikman, Schapery); a value outside a rigorous bound is reported as a failed check.

## Application example: a mould underfill from flow to cure

This example follows one compound through the analyses that are relevant for a moulded underfill (MUF): epoxy filled
with fused silica of 15 µm and 3 µm at 55 vol% (38.5 vol% and 16.5 vol%). The viscosity of the uncured compound is
computed by particle dynamics. The same particle dynamics then shears a random packing of the compound in the resin,
and the arrangement it leaves is taken as the cured microstructure. Thermal conductivity, thermal expansion, stiffness,
permittivity, dielectric loss and moisture uptake are solved on this one structure (60 µm RVE, 240³ voxels). All
results below were obtained with the presets *MUF · epoxy + silica 15 + 3 µm 55 vol%* and *MUF · from flow to the cured
part* on a 14-core laptop without a GPU, with the particles touching where they meet (*Gap between particles* 0, the
default), computed with MPSim 5.10.2. From 5.15.0 the Monte-Carlo moves of the large packing run on every core and
draw another realisation of the same packing; its values differ within the scatter of one realisation (through the
gap 0.595 W/m·K, close pairs 1.8 → 3.9 per sphere).

<p align="center">
  <img src="docs/images/muf_datasheet.png" alt="Summary of the properties of the cured compound" width="72%">
</p>

### Viscosity of the uncured compound

The particle dynamics resolves the lubrication forces between neighbouring particles, frictional contacts and van der
Waals attraction; every particle translates and rotates freely in a periodic box sheared by Lees-Edwards boundaries.
The relative viscosity is computed from the stress carried by the particles. In the animation, 2,222 particles are
coloured by their velocity relative to the imposed shear flow; red particles move fastest against their neighbours.

<p align="center">
  <img src="docs/images/viscosity_shear.gif" alt="Particles of the mould underfill sheared in the resin (particle dynamics)" width="46%">
</p>
<p align="center">
  <img src="docs/images/viscosity_showcase.png" alt="Relative viscosity over the sheared strain and the flow curve of the compound" width="100%">
</p>

The relative viscosity overshoots while the shear microstructure forms and reaches a steady value from a strain of
about 6. The value is averaged over the second half of the run (a strain of 10 by default): μr = 24 ± 3, where the
uncertainty is the expected scatter between runs from independent packings. With the shear-thinning (Carreau) resin
the compound reaches 33 Pa·s at 10 s⁻¹. Derived results:

| Quantity | Value |
|---|---|
| Maximum packing fraction φm (Farr–Groot, actual size distribution) | 0.77 |
| Capillary filling of a 50 µm × 10 mm gap (Washburn, parallel plates, contact angle 30°) | 108 min (resin alone: 6.3 min) |
| Settling of the 15 µm silica in 30 min before gelation (hindered) | 2.9 µm, 41 times slower than an isolated particle |

### Microstructure after shear flow

*Domain → Particle arrangement → After shear flow* shears the random packing with the particle dynamics above, with
the flow along x and the velocity gradient along z, to a whole-number strain (10), at which the sheared periodic images
coincide with the ordinary ones. The spheres are sheared at the size they are drawn with, so that the final positions
need corrections of a few nanometres only (6 nm on average here).

<p align="center">
  <img src="docs/images/muf_structure.png" alt="The cured microstructure and the orientation of close particle pairs" width="100%">
</p>

The number of close pairs (surfaces within 5 % of the sum of the radii) increases from 1.7 to 3.8 per sphere. The
pairs orient along the compression axis of the shear (135° from the flow direction in the x-z plane) and are depleted
along the extension axis (45°); the mean of n_x·n_z changes from +0.001 to -0.033. This anisotropic pair distribution
is characteristic of sheared non-Brownian suspensions (J. F. Morris, *Rheologica Acta* **48** (8), 909–923 (2009),
[doi:10.1007/s00397-009-0352-1](https://doi.org/10.1007/s00397-009-0352-1)). The filler contents of the drawn structure
are 38.50 and 16.50 vol%, equal to the input. The shear of 2,568 spheres to a strain of 10 took 17 minutes on 14 CPU
cores; on an NVIDIA GPU it takes minutes.

### Thermal conductivity

Steady heat conduction is solved on the cured RVE with periodic finite volumes for a temperature difference along x,
y and z. The animation shows the magnitude of the heat flux for heat driven along z, from the die side to the
substrate side of the gap; a cut plane travels through the RVE.

<p align="center">
  <img src="docs/images/heat_flux.gif" alt="Heat flux inside the cured compound, a cut plane travelling through the RVE" width="46%">
</p>
<p align="center">
  <img src="docs/images/muf_heat.png" alt="Thermal conductivity per direction, random packing and after shear flow" width="100%">
</p>

| Direction | Random packing (W/m·K) | After shear flow (W/m·K) | Change |
|---|---|---|---|
| x (flow) | 0.584 | 0.588 | +0.7 % |
| y (vorticity) | 0.579 | 0.602 | +4.0 % |
| z (velocity gradient, through the gap) | 0.576 | 0.596 | +3.5 % |

On the finite volume (the default; the tetrahedral FEM, the default from 5.12.0 to 5.14.0, would need about 60 GB
for this 240³ RVE) the conductivity through the gap is 0.596 W/m·K, 3.0 times that of the resin. It lies 9.5 % above the Maxwell-Garnett
estimate, which coincides with the lower Hashin–Shtrikman bound (0.544), and well below the Bruggeman estimate (0.685):
at a conductivity ratio of 7 between silica and epoxy, the points where particles touch carry little of the heat, and
the composite remains close to a dispersion of particles. The heat flux is highest in the silica and where particles
touch. The shear raises the conductivity by 3.5 % through the gap and 4.0 % along y, against 0.7 % along the flow: it
brings particles into contact (the touching voxel pairs increase from 108,279 to 377,147). These changes are of the order
of the statistical scatter of a single realisation (±4.3 % at 50 vol% for a 7-diameter RVE, and more for this
4-diameter RVE), so that several realisations would be needed to establish them. Refining the grid from 240³ to 360³
changes k_z by −0.04 %. A 1 mm layer has an area-specific thermal resistance of 1678 mm²K/W, and the thermal
diffusivity is 0.400 mm²/s.

### Thermal expansion and stiffness

The effective stiffness tensor and the thermal-expansion tensor are obtained from six unit strains and a uniform
temperature change - here with FANS on the 240³ voxels of this structure (the default; the FEM would need about 140 GB
there). The render shows the von Mises stress for a temperature rise of 100 K with the RVE held at
its size.

<p align="center">
  <img src="docs/images/muf_mechanics.png" alt="Thermal stress, thermal expansion and Young's modulus per direction" width="100%">
</p>

| Direction | α (ppm/K) | E (GPa) |
|---|---|---|
| x (flow) | 17.4 | 15.0 |
| y (vorticity) | 15.6 | 15.8 |
| z (velocity gradient) | 16.4 | 15.5 |

The volumetric mean CTE is 16.5 ppm/K, below the Kerner (Mori-Tanaka) estimate for separated spheres (22.6 ppm/K) and
above the Turner estimate (4.7 ppm/K); touching particles restrain the resin more than separated spheres do.
The Hill average of the Young's modulus is 15.0 GPa (Poisson's ratio 0.25), within the Hashin–Shtrikman bounds
(9.4–30.2 GPa); the shear moduli G_yz, G_xz and G_xy are 6.04, 5.71 and 5.91 GPa. The direction dependence is
consistent with the pair orientation: fewer close pairs lie along the flow direction x, where E is lowest and α
highest. Its magnitude (up to 11 % in α and 5 % in E) is comparable with the scatter of one realisation. The thermal
stress concentrates in the fine filler and where particles touch: the mean von Mises stress is 4 MPa in the resin
(99th percentile 12 MPa), 12 MPa in the 15 µm silica (50 MPa) and 23 MPa in the 3 µm silica (85 MPa). These local
stresses indicate where filler-matrix debonding is likely to start during temperature cycling.

These values are those of the voxel elasticity up to 5.17.2, which joined touching particles through the voxel faces they
share. From 5.17.3 it carries the resin films between them (user guide, section 12.2): the preset *MUF · from flow to the
cured part* (another shear-flow realisation of the same compound) reads α 18.9 / 17.2 / 18.6 ppm/K and E 13.7 / 14.1 /
13.8 GPa along x / y / z - the joined contacts held α 7-12 % low and E 8-11 % high.

Properties above the glass transition are not reported in this example: in the rubbery state the particles that touched
on the voxel grid formed a rigid skeleton that the real compound, with resin films between the particles, does not have
(α2 of 7.7–11.5 ppm/K, below α1, and a hot modulus of 3.1–3.8 GPa up to 5.17.2). The films of 5.17.3 remove the skeleton,
but the voxel laminate still reads a rubbery compound stiff (an EMC: α2 −8 %, hot modulus +45 % against the FEM); the
tetrahedral FEM gives the values above Tg (user guide, section 14.5).

### Permittivity and dielectric loss

Permittivity and dielectric loss are obtained from a quasi-static complex conduction solution along x, y and z. The
render shows the local electric field relative to the applied field for a field along z.

<p align="center">
  <img src="docs/images/muf_dielectric.png" alt="Local electric field, dielectric constant and dissipation factor" width="100%">
</p>

The dielectric constant is 3.845 in all three directions. The permittivities of silica (3.8) and epoxy (3.9) differ by
2.6 %, so that the Hashin–Shtrikman bounds coincide (3.8448) and the local field departs from the applied field by at
most 2.9 %. The dissipation factor is 0.0068, equal to the volume-weighted mean of the phases (0.45 × 0.015 + 0.55 ×
0.0001): fused silica leaves the dielectric constant unchanged and lowers the loss in proportion to the resin it
replaces.

### Moisture uptake and swelling

Moisture diffusion is solved on the water activity c/c_sat, which is continuous across the phase boundaries; the silica
does not absorb water. The uptake curve of a part follows from the effective diffusivity, and the swelling strain from
an eigenstrain solution with FANS.

<p align="center">
  <img src="docs/images/muf_moisture.png" alt="Water activity, uptake curve of a 1 mm part and diffusivity per direction" width="100%">
</p>

| Quantity | Cured compound | Epoxy |
|---|---|---|
| Saturated uptake | 0.77 wt% | 2.5 wt% |
| Diffusivity D_x / D_y / D_z (10⁻¹² m²/s) | 1.87 / 1.96 / 1.92 | 3.0 |
| 1 mm part, both faces exposed: 50 % / 95 % of saturation | 7.1 h / 41 h | 4.6 h / 26 h |
| Swelling strain at saturation (per direction) | 0.20 % | 0.75 % |

The saturated uptake equals the resin uptake scaled by the mass fraction of the resin. The effective diffusivity is
0.64 times that of the resin, 18 % below the Maxwell estimate for impermeable spheres (0.78), because at 55 vol% the
diffusion paths wind between closely spaced and touching particles. The silica restrains the hygroscopic swelling of the
resin to 0.20 %, which corresponds to a coefficient of moisture expansion of 0.26 per unit mass fraction of water.

## Application example: a filled resin against a porous one in a closed mould

Resin A (1 Pa·s) with 24 vol% air pores fills one half of a 30 µm RVE, resin B (2 Pa·s) with 40 vol% of 5 µm silica
spheres the other. *Domain → Particle arrangement → After compression* shortens the RVE by 10 % along z at 1/s with x and
y held (a closed mould), on 60³ voxels in four steps of the three-dimensional resin flow (7 minutes on 18 threads).

<p align="center">
  <img src="docs/images/compression_vm.png" alt="von Mises stress in the resins at the end of the compression: resin A with its closing pores at the back, resin B with the silica spheres (grey) in front" width="62%">
</p>

| Region | Share of the box | Strain z | Strain x | Strain y | von Mises in the resin |
|---|---|---|---|---|---|
| Resin A with its pores | 38.0 → 42.2 % | −3.7 % | −2.1 % | +5.1 % | 9.9 Pa |
| Resin B with the spheres | 30.0 → 32.8 % | −10.5 % | +8.3 % | +0.1 % | 16.5 Pa |

- The pores close from 12.0 to 2.7 vol% of the box and take the volume the mould removes; resin A keeps its volume.
- The filled resin advances into the porous one: resin B widens by 8.3 % across the interface while resin A narrows by
  2.1 %. The spheres move with their resin; none ends surrounded by resin A.
- The stress concentrates in the resin films between the spheres and around the closing pores; the axial stress rises
  from 66 to 147 Pa as the pores flatten. The compressed box conducts 0.331 W/m·K through z.

## Application example: fine particles and close contacts, on a mesh fitted to the particles

A voxel solver sees a particle as the voxels whose centres it holds: its surface is a staircase, and two particles
conduct into each other wherever two of their voxels touch. *Finite elements on a tetrahedral mesh fitted to the
particles (FEM)* - the default for the thermal conductivity from 5.12.0, and for the elasticity and the electrical
conductivity, the permittivity and the permeability from 5.13.0, to 5.14.0; one choice away since 5.15.0 (*Simulation →
Solver settings*) - solves the problem on a
tetrahedral mesh that follows the particles' exact surfaces instead: the lattice of the voxel
corners is cut into tetrahedra, every tetrahedron is cut where it crosses a particle (bisection on the exact shape), and a
film of matrix between two particles that is thinner than a voxel is carried as an interface element of its width
(conformal decomposition finite elements: D. R. Noble, E. P. Newren, J. B. Lechman, *Int. J. Numer. Meth. Fluids* **63**,
725 (2010), [doi:10.1002/fld.2095](https://doi.org/10.1002/fld.2095); thin-gap conduction: G. K. Batchelor, R. W. O'Brien,
*Proc. R. Soc. Lond. A* **355**, 313 (1977), [doi:10.1098/rspa.1977.0100](https://doi.org/10.1098/rspa.1977.0100)). Linear
elements, conjugate gradients with algebraic multigrid (PyAMG: N. Bell, L. N. Olson, J. Schroder, *J. Open Source Softw.*
**7**, 4142 (2022), [doi:10.21105/joss.04142](https://doi.org/10.21105/joss.04142)). Since 5.12.0 the film is never
thinner than a physical thinnest resin film (Auto: the larger of 1 nm, twice a bound resin layer and the roughness of
5 nm, the roughness at most 1 % of the finest particle), the interface resistance R<sub>int</sub> sits on the exact
particle-matrix surface (one sphere against Hasselman and Johnson: within 0.03 %), the contact resistance R<sub>c</sub>
acts in series with the film, and two particles that overlap are separated at a face with a resin film rather than merged
into a neck.

<p align="center">
  <img src="docs/images/fem3d_heat.png" alt="Heat flux of an alumina and BN compound in 3D: finite volume on the voxels beside finite elements on the tetrahedral mesh fitted to the particles, same camera and colour scale" width="100%">
</p>

The heat flux of the compound of the first table at 64³, with one camera and one colour scale: on the voxels the particles
are staircases that conduct wherever their voxels touch (4.13 W/m·K); on the fitted mesh they are the spheres and platelets
the generator placed, with resin between them (1.57 W/m·K). Every FEM solve adds this figure to its results (5.10.0).

Alumina spheres (4 µm, log-normal) 45 vol% with BN platelets 5 vol% in epoxy (k 30 / 60 / 0.2 W/m·K), the same particles
drawn on every grid, k<sub>z</sub> in W/m·K:

| Grid | Finite volume on voxels | FEM on the fitted mesh | Tetrahedra | FEM solve |
|---|---|---|---|---|
| 32³ (sphere 8 voxels) | 4.691 | **1.659** | 0.5 M | 2.1 s |
| 48³ (sphere 12 voxels) | 4.559 | **1.620** | 1.4 M | 4.9 s |
| 64³ (sphere 16 voxels) | 4.132 | **1.574** | 2.9 M | 10 s |
| 96³ (sphere 24 voxels) | 3.847 | **1.571** | 8.3 M | 33 s |
| 128³ (sphere 32 voxels) | 3.638 | **1.553** | 18.0 M | 71 s |

Spheres of 4 µm (35 vol%) with spheres of 0.8 µm (15 vol%), k 100 : 1:

| Grid | Finite volume on voxels | FEM on the fitted mesh | Tetrahedra | FEM solve |
|---|---|---|---|---|
| 36³ (small sphere 3 voxels) | 9.273 | **5.786** | 0.7 M | 3.7 s |
| 48³ (small sphere 4 voxels) | 8.145 | **5.633** | 1.5 M | 7.1 s |
| 72³ (small sphere 6 voxels) | 7.447 | **5.506** | 4.2 M | 18 s |
| 96³ (small sphere 8 voxels) | 6.883 | **5.440** | 8.9 M | 32 s |
| 144³ (small sphere 12 voxels) | 6.410 | **5.366** | 26.0 M | 90 s |

- **The finite volume of a dense, high-contrast packing depends on the grid** (4.69 → 3.64, still falling): every pair of
  touching voxels is a contact. The FEM gives the gaps between the exact shapes their width (median 0.12 µm at 64³) and moves
  by 6 % over the same grids, from above as conforming elements do. With the packing's overlaps (all less than a voxel deep)
  merged into necks, as up to 5.11, the same particles gave 2.49 instead of 1.57 W/m·K at 64³.
- **A filler five times finer than another** needs no finer grid with the FEM: with the small spheres 3 voxels across it
  is within 8 % of its value on the finest grid, where the finite volume is 45 % above its own.
- **Stiffness and thermal expansion on the same mesh (5.10.0).** *Solver settings → Elasticity and CTE → Finite elements
  on a tetrahedral mesh fitted to the particles*: linear displacement elements, the six strains and the thermal load
  solved together on all cores, films of matrix between particles as interface elements with the stiffness of a thin layer
  held between two stiff faces. The same particles on finer and finer grids, mean of three directions:

  | Grid | Silica 60 vol%: voxel elements | Silica 60 vol%: FEM | Alumina 45 + BN 5 vol%: voxel elements | Alumina 45 + BN 5 vol%: FEM |
  |---|---|---|---|---|
  | 32³ | 24.8 GPa, 10.3 ppm/K | **15.4 GPa, 16.0 ppm/K** | 48.3 GPa, 13.0 ppm/K | **16.3 GPa, 22.4 ppm/K** |
  | 64³ | 20.1, 12.9 | **14.8, 16.6** | 33.6, 15.6 | **15.7, 22.8** |
  | 128³ | 17.2, 14.9 | | 26.5, 17.7 | |
  | 192³ | 16.2, 15.6 | | 23.8, 18.8 | |
  | extrapolated | 14.1–14.2, 17.0–17.1 | **14.1–14.2, 17.2** | 18.5–19.0, 20.2–20.7 | **15.0–15.2, 23.1–23.3** |

  The voxel values fall with every refinement and are not converged at 192³: touching particles are bonded over a patch
  of voxel faces that shrinks with the grid. Extrapolated to an infinitely fine grid (linear in the voxel size), the two
  methods meet for the silica compound; for alumina + BN the voxel values are still too far from their limit. On the same mesh FEniCSx gives the FEM's stiffness and thermal stress to
  twelve digits (C<sub>11</sub> 5.474604387709 against 5.474604387705). Interfaces are bonded; the FEM takes about four
  times longer than the voxel elements (79 s against 19 s at 64³) and 4.9 GB there.

  **Which value is right: a measured benchmark.** J. C. Smith (*J. Res. Natl. Bur. Stand. A* **80A**, 45 (1976),
  [doi:10.6028/jres.080A.008](https://doi.org/10.6028/jres.080A.008)) measured an epoxy (3.01 GPa, ν 0.394) filled with
  silane-coated glass spheres of 1 to 30 µm (76 GPa, ν 0.23) in tension. The same compounds, 48³ grid:

  | Volume fraction | Measured E | FEM | Voxel elements (resin films, 5.17.3) | Faces joined, 48³ / 144³ (up to 5.17.2) |
  |---|---|---|---|---|
  | 0.2251 | 5.08 GPa | **5.12** (+0.7 %) | 5.66 (+11 %) | 5.82 (+15 %) / 5.22 |
  | 0.3025 | 6.01 | **6.32** (+5.1 %) | 7.14 (+19 %) | 7.62 (+27 %) / 6.52 |
  | 0.3960 | 7.94 | **8.15** (+2.6 %) | 9.52 (+20 %) | 10.68 (+35 %) / 8.61 |
  | 0.4960 | 12.09 | **11.22** (−7.2 %) | 12.85 (+6.3 %) | 16.16 (+34 %) / 12.13 |

  Spheres wetted by their resin meet at points with resin around them - the structure the FEM solves.

  **Bonded contacts (5.10.0).** Particles that were sintered or pressed together are joined over an area. *Solver settings →
  Bonded contacts: neck radius / particle radius* joins two particles where their surfaces come close: a neck of that radius
  where they touch, smaller where a gap is left, as material of the particles (conduction and elasticity, lattice and graded
  mesh). AlSiC with 63 vol% SiC and a measured 8.21 ppm/K (Guo et al., the baseplate preset): 9.28 / 9.19 / 8.89 / 8.22 ppm/K
  for a neck of 0 / 0.3 / 0.45 / 0.6, inside the Hashin–Shtrikman range of 8.05 (SiC a connected skeleton) to 9.51. The neck
  is fitted to one measurement and then predicts the material's other properties, as an interface resistance is.

  <p align="center">
    <img src="docs/images/fem3d_stress.png" alt="Thermal stress of a silica-filled epoxy in 3D: voxel finite elements beside the tetrahedral FEM fitted to the particles" width="100%">
  </p>
  <p align="center">
    <img src="docs/images/elastic_grid.png" alt="Young's modulus and thermal expansion against the grid for voxel elements and the tetrahedral FEM, two compounds" width="80%">
  </p>

- **A graded mesh for blends of very different sizes (5.10.0).** The lattice mesh carries the resolution of the finest
  particle through the whole RVE. *Tetrahedral mesh → Graded* builds an octree whose cells are as small as the particle
  they describe (2:1 balance, no hanging nodes, cut at the exact surfaces like the lattice; its finest cell may be smaller
  than the voxel). Measured against the lattice mesh of the same finest cell: grains of 3 µm with 0.6 vol% fibres 20 times
  thinner need 3.6 times fewer tetrahedra, and 14 times fewer one level finer, where the lattice mesh (133 million
  tetrahedra) is beyond a 16 GB computer; dense blends of spheres 5:1 and 10:1, whose fines fill the gaps everywhere,
  save 15 and 31 % - the count follows the surface area to be resolved, not the mesher.

  <p align="center">
    <img src="docs/images/graded_mesh.png" alt="Graded tetrahedral mesh of irregular grains with thin copper fibres, coloured by the heat flux" width="70%">
  </p>

- **Compression with contacts and friction (5.10.0).** The compression of a dense compound was the resin's flow on the
  voxels alone: a film between two spheres one voxel wide, nothing between sliding surfaces - its stress fell 2.4 times on a
  voxel half the size and had no friction. The same spheres are now also pressed by particle dynamics with lubrication films
  of their real width, contact springs and Coulomb friction (the pair laws of the viscosity analysis in a box shortened
  along z): silica of 5 µm at 50 vol% reaches 11.5 / 25 / 35 times the plain resin's stress after 30 % for a friction
  coefficient of 0 / 0.25 / 0.5, where the shear viscosity of the same suspension is 10.9 / 23.9 / 35.2 times the resin's.
  The red curve in the Compression box; spheres in one resin without pores or cure.
- **On all cores (5.10.0).** The multigrid cycle of the FEM runs on all cores on a block of right-hand sides: a conduction
  solve at 64³ takes 7.2 s (15.2 s in 5.9.0; finite volume 0.5 s).
- **The same elements as FEniCS.** FEniCSx runs on Linux; MPSim's elements run wherever MPSim does. On the mesh MPSim
  writes, DOLFINx 0.11 (I. A. Baratta et al., Zenodo (2023), [doi:10.5281/zenodo.10447666](https://doi.org/10.5281/zenodo.10447666))
  gives the same conductivity to all twelve digits printed (1.16977753126 on a sphere, a box and a cylinder of three
  materials; `app/mpsim/solvers/fenicsx_tet.py`), and one sphere per periodic cell converges with the square of the voxel
  size to Rayleigh's series (*Philos. Mag.* **34**, 481 (1892), [doi:10.1080/14786449208620364](https://doi.org/10.1080/14786449208620364)):
  1.5342 against 1.5324 with the sphere 43 voxels across, 1.5428 with 11.
- **Which value is right depends on the material.** The FEM solves the particles as placed - exact shapes with resin films
  between them; the finite volume solves them as voxels in contact. Fillers wetted by the resin are nearer the first,
  fillers pressed or sintered into each other nearer the second.
- Reductions: linear elements; perfect interfaces except for the films and the resistances entered (anisotropic
  fillers, coated particles, networks, images and compressed structures stay with the finite volume, and the run says
  so); about 15 times the time of the finite volume per solve; 1.4 GB at 96³, about 3 GB at 128³.
- **Seen on its own elements (5.11.0).** A run solved on the mesh opens in the 3D view's FEM mesh style: the particle
  surfaces and the RVE faces are the element faces, each in the colour of its own element, with the element edges on
  request; the colour range is taken over the volume, not the element count, so that the small elements at the contacts
  do not set it. Every phase has its own opacity, and Solo shows one filler of a blend through the others.

<p align="center">
  <img src="docs/images/fem_phase_solo.png" alt="Heat flux on the elements of the BN platelets, alumina as ghosts" width="62%">
</p>

The heat flux of the alumina + BN compound on the finite elements, with the BN platelets alone (Solo) and the alumina
spheres around them at 0.1 opacity: 2.89 million tetrahedra, 801,352 element faces drawn.

## Application examples: coupled analyses

Three presets show the coupled analyses of version 5.6.0; each was run as loaded on an 18-thread laptop.

### Thermal stress and warpage of a moulded underfill on a die

A 300 µm moulded underfill (8 µm silica, 50 vol%, in epoxy) on a 300 µm Si die, stress-free at the cure temperature of
175 °C, in operation with the die side at 125 °C and the top at 95 °C. The heat flowing through the film sets the
temperature of every voxel, the thermal strain of every voxel follows from it, and laminate theory releases the film
bonded to the die (70 × 70 × 375 voxels of 0.8 µm, 78 s; recomputed with 5.17.3, where the voxel elasticity
carries the resin films between touching particles).

<p align="center">
  <img src="docs/images/warpage_fields.png" alt="Temperature and largest principal stress in the film on its faces" width="72%">
</p>
<p align="center">
  <img src="docs/images/warpage_charts.png" alt="In-plane stress through the film, held and released, and the temperature through the film" width="100%">
</p>

| Quantity | Value |
|---|---|
| Warpage over 10 mm (κ) | −15.38 µm (−1.23 1/m), edges up |
| The same film at its uniform mean temperature | −14.31 µm: the gradient adds −1.07 µm |
| Heat through the film, k_z | 50.3 kW/m², 0.503 W/m·K |
| Epoxy: largest principal / peeling stress (99.9 %) | 25.7 / 23.9 MPa |
| Silica: von Mises (99.9 %) | 87 MPa |
| Die: top / bottom face | −43.9 / +31.8 MPa |

Checks: a free film with a linear temperature bends without stress (κ −149.97 against αΔT/t = −150 1/m); a film on a
substrate bends as Timoshenko's bimetal (−20.002 against −19.994 1/m); a film held flat and cooled through its Tg carries
E/(1−ν)[α1(Tg − T) + α2(E_r/E)(T_ref − Tg)] exactly.

### Joule heating of an Ag-filled adhesive joint up to thermal runaway

A 25 µm joint of 5 µm silver spheres (45 vol%) in epoxy touching both electrodes, a current density stepped from 5·10⁷
to 3·10⁸ A/m², the joint's path to ambient 10⁻⁴ K·m²/W. The temperature coefficient of silver (0.0038 1/K) is taken
from the recommended resistivities of R. A. Matula, *J. Phys. Chem. Ref. Data* **8** (4), 1147–1298 (1979),
[doi:10.1063/1.555614](https://doi.org/10.1063/1.555614). 70 × 70 × 50 voxels of 0.5 µm, 81 s.

<p align="center">
  <img src="docs/images/joule_fields.png" alt="Current density and Joule heat on the faces of the joint (log scales)" width="80%">
</p>
<p align="center">
  <img src="docs/images/joule_charts.png" alt="Voltage and temperature against the current density" width="100%">
</p>

| J (A/m²) | V (mV) | σ through the joint (MS/m) | Faces / peak (°C) | State |
|---|---|---|---|---|
| 5·10⁷ | 1.32 | 0.95 | 31.6 / 31.6 | settled |
| 1·10⁸ | 2.84 | 0.88 | 53.4 / 53.5 | settled |
| 2·10⁸ | 8.33 | 0.60 | 191.5 / 192.2 | settled |
| 2.5·10⁸ | 16.0 | 0.39 | 424.8 / 426.5 | settled |
| 3·10⁸ | — | — | — | steady state above 1000 °C (1697 °C extrapolated) |

The path to ambient sets the temperature: inside the joint the current crowds through the particle contacts, but
silver conducts the heat away and the film adds only 1.7 K at 2.5·10⁸ A/m². As one resistor the joint has the
coefficient of silver and 25 µΩ·mm² at 20 °C, so a set current runs away above 1/√(TCR·R₂₀·R_th) = 3.2·10⁸ A/m².
Checks: the parabola of a uniform conductor exactly; with a TCR, a separate one-dimensional solve to 1.5·10⁻⁴ K; the
energy balance to 10⁻⁵.

### A moulded underfill that gels before the mould closes

Silica 5 µm (40 vol%) in epoxy pressed at 1 %/s towards 55 % in a mould at 175 °C while the resin cures. The kinetics
are those of an epoxy moulding compound fitted to DSC (E. Franieck, M. Fleischmann, O. Hölck, L. Kutuzova,
A. Kandelbauer, *Polymers* **13** (11), 1734 (2021), [doi:10.3390/polym13111734](https://doi.org/10.3390/polym13111734));
the Castro–Macosko constants of the viscosity rise were measured on a neat epoxy, not on a moulding compound
(S. K. Romberg, P. Roberts, C. R. Snyder, A. P. Kotula, *ACS Appl. Polym. Mater.* **6** (8), 4874–4884 (2024),
[doi:10.1021/acsapm.4c00607](https://doi.org/10.1021/acsapm.4c00607)). 70³ voxels of 0.5 µm, 20 steps, 230 s.

<p align="center">
  <img src="docs/images/cure_charts.png" alt="Conversion, viscosity, compression and temperature against time" width="100%">
</p>

| Time (s) | Compression | Conversion α | Axial stress (Pa) |
|---|---|---|---|
| 0 | 0 % | 0 | 0.94 |
| 48 | 38.3 % | 0.47 | 12.9 |
| 58 | 44.0 % | 0.59 | 107 |
| 65 | 47.8 % | 0.67 | 2595 |
| 69.2 | 49.9 % | 0.709 (gel) | — |

The compound gels with the mould closed by 49.9 % of the 55 % asked; the temperature of the RVE stays within 0.66 K of
the mould (exchange time 0.32 s for a 1 mm part). Checks: n-th order kinetics against the closed form to 10⁻⁶; a resin
pressed at a constant stress creeps by ∫P/3η dt to the gel point (0.86747 against 0.86746).

## Application example: which inputs move the conductivity

<p align="center">
  <img src="docs/images/sensitivity.png" alt="Sensitivity analysis of a 24-case study: consensus, Sobol indices, interaction network, joint effect" width="100%">
</p>

A 24-case Latin hypercube varies four inputs of an alumina-filled epoxy together - the alumina content (20-50 vol%), the
particle diameter (6-14 µm), the filler's conductivity (5-35 W/m·K) and the matrix's (0.15-0.35 W/m·K) - and the
Sensitivity Analysis tab asks 25 measures which of them move the thermal conductivity (preset "Sensitivity · alumina
in epoxy", about 8 min for the study with the thermal conductivity on the tetrahedral FEM and 10-40 s for the analysis).

| Input | Consensus | Sobol S₁ / S_T | Pearson r | PRCC |
|---|---|---|---|---|
| Alumina content | 1.00 (first in 25 of 25) | 0.59 / 0.62 | 0.82 | 0.97 |
| Matrix conductivity | 0.73 | 0.36 / 0.39 | 0.72 | 0.95 |
| Particle diameter | 0.17 | 0.003 / 0.004 | −0.32 | −0.39 |
| Filler conductivity | 0.14 | 0.013 / 0.021 | 0.04 (p = 0.84) | 0.44 (p = 0.049) |

- **Agreement.** Kendall's W over the 25 rankings is 0.88; the global surrogate (a Gaussian process) predicts runs it did
  not see with Q² 0.98, the quadratic surface with 0.99, the random forest with 0.80.
- **The resin, not the filler.** With a filler 14-230 times as conductive as the resin, the heat crosses the resin films
  between the particles: the resin's conductivity moves k almost as much as the content, the filler's hardly (S_T 0.02).
  On the voxels, where touching particles share faces, 5.11 found the filler's conductivity weighing more (0.25 against
  0.44). The diameter's plain correlation is mostly the content's: the two are correlated over the realised structures
  (r = −0.35).
- **Interactions.** Content × matrix conductivity is found by three of five measures (PCE S₂, SHAP interaction values,
  ANOVA p = 1.3 × 10⁻⁶): the resin's conductivity matters more the more filler there is. All interactions together carry
  3 % of the variance (1 − ΣS₁).
- The measures are those of the literature, each cited in chapter 28A of the user guide; Sobol, eFAST, Morris, DGSM,
  PAWN, the polynomial chaos expansion and the Shapley values are implemented on NumPy, the models are scikit-learn's.

## Verification

`5_SELF_TEST.bat` solves **160 problems with known solutions** (98 in the quick set) and compares the results with the
reference values. A selection:

| Check | Reference | Result |
|---|---|---|
| Series and parallel laminates (bulk and thin film) | 1.81818 / 5.5 | exact |
| Interfacial thermal resistance | Hasselman–Johnson | within 0.26 % |
| Interfacial resistance on the tetrahedral FEM (one sphere, R_int on its true surface) | Hasselman–Johnson | within 0.09 % |
| Films on the FEM: two slabs with 50 nm films, thermal R_c and electrical contacts | exact series sum | within 0.6 % (thermal, R_c 0 to 10⁻⁶ m²K/W), 2.5 % (electrical contacts) |
| Electrical contacts on the FEM: touching silver spheres, 2 × 2 × 2 simple cubic cell | exact resistance between two spots on a sphere (Legendre series); the network of contact resistances | +1.6 / +0.9 % on 20 / 40 cells; −0.01 % with R_c,e |
| Contacts between particles for every property: spheres drawn 50 nm apart, all six neighbours as contacts | the same spheres drawn touching (the mesh's own films) | thermal −3.0 % (alumina), −3.5 % (iron); stiffness −1.3 % |
| Simple cubic sphere array, extrapolated from 256³ | converged reference | 64³: FV +0.7 %, FE +4.0 % |
| Built-in periodic FV against PuMA's FV, same field on a three-phase grid | PuMA's operator | equal to 2e-16 |
| Multi-core Stokes flow and tortuosity | PuMA's single-threaded path, converged | K within 1e-8, τ within 3e-6 (PuMA's stopping test) |
| Permeability at the default tolerance, spheres and irregular grains | the converged value; K<sub>ij</sub> = K<sub>ji</sub> | within 1e-8; 4e-6 of the diagonal |
| Turned anisotropic particles in the finite volume | the minimum of its energy, written out in NumPy | within 1e-8 |
| Shortest paths, porosimetry, chords, pore network | scikit-image, PoreSpy | equal |
| Threaded solves on one thread and on all | the same numbers | identical |
| Sections: a filler at 30 % of one half, a second matrix in that half | composition, no filler in the other half | exact |
| Two-phase thermal expansion | Levin's exact relation | relative error 5e-7 |
| Complex laminates (EMI homogenisation) | series/parallel closed form | error 1e-13 |
| Dilute spheres, complex admittivity | Maxwell-Garnett | within 0.06 % |
| Homogeneous slab in the full-wave solver, magnetic too | exact slab transmission | within 0.001 dB (2 µm voxels), 0.0001 dB (0.5 µm) |
| The built-in full-wave solver on a plate beside a wall and on a random structure | openEMS | 0.001 dB; 0.07 dB |
| Cylindrical pore | Poiseuille; Λ = Λ′ = r | passed |
| Sobol indices of the Ishigami function | closed form | passed |
| Sensitivity analysis of y = 2x₁ + 4(x₂ − 0.5)² + 6x₁x₃ with a dummy x₄ (40 runs, 25 measures) | x₁ first, the dummy last with S_T 0; x₁ × x₃ the interaction | order x₁, x₃, x₂, x₄; S_T 0.737 / 0.028 / 0.314 / 0.0; x₁ × x₃ by 4 of 5 measures |
| Results drawn on the finite-element mesh (365,000 tetrahedra) | the six RVE faces covered exactly; the potential 0 and 1 on the faces, also across the periodic boundary | 100.05 % covered; 0.981 and −0.011 |
| FANS elasticity against PuMA (corrected) | same discretisation | 3.5e-9 |
| Resin films in FANS: film elements of resin fraction 1, slanted, plain and B-bar elements | the same voxels drawn as resin | 5e-8 |
| Resin films in the warpage solve, through Tg, free and on a substrate | the same voxels drawn as resin | 6e-8 |
| Films' own thermal strain on the FEM: two slabs with 50 nm films | α_p + 2 w α_m (1 + ν)/(1 − ν)/L | 3e-6 |
| Dilute rigid sphere in a viscous liquid | Einstein [η] = 2.5 | within 15 % (voxelised sphere) |
| Particle dynamics, frictionless spheres at 50 vol% | Krieger–Dougherty with random close packing, 11.4 | 12.6 (200 spheres, strain 2) |
| Particle dynamics of cubes (rigid multi-sphere particles) | dissipated power = shear stress × rate | within 0.1 % |
| Anisotropic conduction: rotated tensor; tilted anisotropic laminate | exact; laminate formula | 2e-15; 2.6 % at 16 cells per layer (first order) |
| Maximum packing of bidisperse spheres | Farr–Groot simulations, 27 cases | within 0.011 |
| Impermeable sphere, moisture diffusion | Maxwell 2/(2+φ) | within 2 % |
| Calibration of R_int and filler k from two particle sizes | known values 2e-7 m²K/W, 2.0 W/m·K | 2.0e-7, 2.01 |
| Electrical contact resistance on a plane of contact faces | series resistance | exact |
| Calibration of a bound resin layer from a viscosity (particle dynamics) | known value 10 nm | 10.6 nm (95 % 8.8–12.5) |
| Blends: two sphere sizes at 55 vol%, cubes with flakes at 45 vol% | no voxel inside two particles | 0 shared voxels, none trimmed |
| Complete pipelines: filled RVE, thin film, porous RVE, viscosity with live results | all files, all analyses | passed |
| DOE: share of a filler at a fixed total content; fixed grid; content, share and particle size realised | 5–50 % of 55 vol%, 160³ on every case; a size in the factor's unit | passed |
| Linked inputs: one R_int for two grades of a filler (calibration) | known value 3e-8 m²K/W | 3.0e-8 linked (4.5e-8 when only one grade is calibrated) |
| Stop of a run during parallel solutions | all processes of the run end | within seconds |
| Arrangement after shear flow: silica 4 + 1.6 µm, 45 vol%, strain 2 | contents kept, periodic, pairs oriented by the flow | close pairs 3.7 → 5.5 per sphere, n_x·n_z +0.014 → -0.024 |
| Measured size distribution by channel; bounded normal and log-normal | channel shares; bounds | within 1 %; exact |
| Uneven dispersions: region, 3x gradient, clusters holding 45–50 % | all particles in the region; ratio; share | exact; 2.3–2.7; 42–47 % |
| Mechanical test: isotropic material, laminate under uniaxial stress | E, ν, constrained modulus; σ equal in both layers | exact; σzz −10 MPa in both layers |
| Compression of a resin alone, sides free and plane strain | Trouton: σzz = −3ηε̇ and −4ηε̇, von Mises 3 and 2√3 ηε̇ | exact to 4 digits |
| Compression with both sides held, a pore of 30.6 vol%, 20 % | pore content by the volume balance, 13.19 vol% | 13.16 vol%, resin volume within 0.04 % |
| Arrangement after compression: resin A against resin B with 40 vol% silica, 30 % | each resin keeps its share; spheres stay in their resin | shares kept; 0 of 48 spheres in the other resin |
| Acoustic mismatch across epoxy / alumina | detailed balance Γ₁₂/v₁² = Γ₂₁/v₂² | within 4e-5 |
| Calibration with touching particles, R_c = 2·R_int | known value 5e-9 m²K/W | 5.01e-9 (95 % 3.8–6.3e-9); R_int alone flagged as not reaching |
| Thermal stress of a film: linear temperature, bimetal, cooling through Tg | αΔT/t; Timoshenko; E/(1−ν)[α1(Tg−T) + α2(E_r/E)(T_ref−Tg)] | −149.97 vs −150 1/m; −20.002 vs −19.994 1/m; 34.8231 MPa exact |
| Joule heating: uniform conductor, with a TCR, two layers in series | parabola; 1D solve; L₁/σ₁ + L₂/σ₂ | exact; within 1.5e-4 K; within 1e-6 |
| Cure kinetics and creep at a constant stress up to the gel point | n-th order closed form; ∫P/3η dt | within 1e-6; 0.86747 vs 0.86746 |
| Conductor joining the two faces of a film | spans the film (not a periodic wrap) | recognised; kept conducting |
| Queue: structures side by side, solves through the memory gate | a light solve passes a heavy one only while the heavy one still fits | passed |
| A run stopped while it waits at the memory gate | the queue keeps answering (a killed waiter hangs a multiprocessing Event) | passed; the gate is a non-blocking flag |
| Stopped run started again; run folder copied elsewhere; run folder ZIP | its structure reused; listed after a server restart; imported with its 3D view | passed |
| Progressive overlap: equal spheres at 66 vol% (above random close packing) | content reached, overlap bounded by the voxels allowed | 65.96 % with ≤ 2 voxels, 2.7 % of the particle voxels shared (without: 61.3 % at the size entered) |
| Spheres that may overlap beside spheres that may not (45 + 10 and 40 + 20 vol%) | both loadings reached, the first phase overlapping in both routes | 44.82 + 9.96 %, 39.86 + 20.00 % |
| Irregular grains (3 µm, log-normal) at 60 vol% by the clump relaxation, 256³ | the loading reached, no particle shrunk (5.8.0: locked, 40.6 %) | 59.53 %, sizes within 0.3 % of the input |
| Platelets 1:1:0.25 at 50 vol% with a share of overlap below what they need | the loading at the sizes entered (5.8.0: 42.95 %, every size 5 % small) | 49.30 %, sizes exact, the share reported |
| Fibres of a fixed 1 µm diameter, length log-normal, by the clump relaxation | the diameter entered (5.8.0: 0.984 µm) | 1.00004 µm |
| Progressive overlap in the random placement: log-normal spheroids (c/a 0.5) at 50 vol% whose placement jams 2-3 % short | loading reached without a clump relaxation, with the particles drawn (sizes within three standard errors); overlap counted by drawing every particle again | 49.8-50.0 % in under 1 s with ≤ 2 voxels, 0.2 % shared; 0 shared at 30 vol% |
| Spheres of different sizes packed largest first: 3 + 0.6 µm at 27 + 18 vol% | loading reached; k of the packing grown at once with ten times the equilibration (within 5 %); no overlap after 200 more two-grid moves | 27.0 + 18.0 vol%, k 1.392 against 1.362; closest pairs at 1.0001 of contact |
| Particle files: particles.csv and polyhedra.csv redrawn by plain numpy with the README's conventions, eight shapes, bulk and film | the generated structure | identical voxel for voxel |
| Sizes realised in every dimension: triaxial spheroids with their own c/a, fibres with their own length, irregular grains by volume | the input distribution | every mean within 0.6 of three standard errors; two-sample test not rejecting |
| Structure from a TIFF: structure.tif, label, RGB, palette and ImageJ stacks; a noisy grey image | the generated labels; the shares of the phases | identical; shares within 0.03 % by automatic thresholds |
| Particles of an image separated: generated packings of touching spheres (8 voxels across, one size and CV 0.3) written as images | the generated particles | 440 of 440 and 385 of 385; mean size and spread within 0.01 |
| Particle list: particles.csv of generated structures of every shape (bulk and film, two phases) drawn again | the generated structure | identical voxel for voxel |
| One structure three ways: generated, drawn from its particles.csv, read from its structure_labels.tif | the generated voxels and conductivity; the particle dynamics from where the particles are, image against list | 185 spheres: identical voxels and conductivity; 185 found in the image; μr 8.51 (image) against 8.54 (list) |
| Statistical RVE: realisations until the 95 % interval is within the target | stops at the target or the most allowed; whole-number DOE seeds | passed |
| Every step of a compression kept in 3D, also for a reused structure | labels and stress of each step's whole box | passed |

**Benchmarks against the literature.** Every comparison with a published measurement or a published solution is a preset (Home → *Benchmarks against the literature*) with a tutorial in the user guide (chapter 33; the full list with every source is its appendix B.7). Each number is that of the preset run as loaded with this version.

*Predictions against published measurements*

| Preset | Quantity | Ref. | Measured | MPSim |
|---|---|---|---|---|
| Benchmark · DOE · glass spheres in epoxy at Smith's four loadings; Measured benchmark · glass spheres 40 vol% in epoxy | Young's modulus of epoxy with glass spheres, 22.5 / 30.3 / 39.6 / 49.6 vol% | [1] | 5.08 / 6.01 / 7.94 / 12.09 GPa | FEM 5.12 / 6.32 / 8.15 / 11.22 (+0.7 %, +5.1 %, +2.6 %, -7.2 %); voxel elements 5.66 / 7.14 / 9.52 / 12.85 (+11.4 %, +18.7 %, +19.9 %, +6.3 %); 48³ |
| Benchmark · particle dynamics against Boyer et al.'s measured law (friction 0.25, 50 vol%) | Shear viscosity of non-Brownian spheres / the liquid's, 40 / 50 / 55 vol% | [2] | 7.4 / 31.9 / 145.0 | friction 0.25 (default): 6.1 / 22.9 / 104.2; friction 0.5: 6.4 / 30.3 / 408.9 |
| Power-module baseplate · Al-Si7Mg + SiC 63 vol% (AlSiC) | Conductivity and expansion of SiC 63 vol% in Al-Si7Mg | [3] | 178 W/m·K, 8.21 ppm/K | 195 W/m·K (+10 %; the tetrahedral FEM, interface 1e-8 m²K/W; voxels 194), FEM 9.28 ppm/K (+13 %); up to 5.17.2 the voxel elements, faces joined, 8.85 ppm/K |
| mmWave substrate · PTFE + fused silica 60 wt% | Permittivity of PTFE with 60 wt% silica | [5] | Dk 2.9 | Dk 3.02 (+4.3 %) |
| Package-level power inductor · epoxy + carbonyl iron 54 vol% | Permeability of a printed carbonyl-iron core | [6] | μr 7.5 | μr 8.65 (+15 %; the iron particles in contact as in a cured composite, 4.8 per particle, on the FEM - 5.21, −31 %, as drawn, kept apart by resin films; 5.97 on the voxels of 5.12; see the preset) |

Earlier versions gave the law of Boyer et al. as 5.7 / 20.7 / 103 and chose the default friction 0.25 with it; that evaluation kept only μ1 of the contact term of their eq. (8). Against the law as printed no single friction coefficient follows it over the three loadings (guide 13.3); the default is still 0.25 - fit it to a measured viscosity where there is one.

*A parameter fitted to a published measurement* (the measurement fixes an unknown, which then predicts the other properties)

| Preset | Quantity | Ref. | Measured | MPSim |
|---|---|---|---|---|
| Heat spreader · Cu + diamond 50 vol% (400 µm, interface from a measurement) | Conductivity of Cu + diamond 50 vol% | [4] | 640 W/m·K | the paper's interface conductance 36–56 MW/m²K gives 767–794 W/m·K (+20 to +24 %); 10.6 MW/m²K reproduces the measurement (640) |
| FEM · AlSiC, SiC 63 vol%: bonded contacts fitted to the measured expansion | Expansion of AlSiC with bonded contacts between the SiC | [3] | 8.21 ppm/K | 9.28 / 9.19 / 8.89 / 8.22 ppm/K for a neck of 0 / 0.3 / 0.45 / 0.6: a neck of 0.6 reproduces the measurement |

*Published and exact solutions* (the presets with one particle per box are one cell of a periodic array: Domain → Periodic array)

| Preset | Quantity | Ref. | Solution | MPSim |
|---|---|---|---|---|
| Benchmark · Rayleigh's simple cubic array of spheres (conduction) | Conductivity of a simple cubic array of spheres (15.5 vol%, 100 : 1) | [7] | 1.5324 (Rayleigh's printed coefficient 1.65: 1.5337) | FEM 1.5347 (+0.15 %); FV 1.5394 (+0.46 %) |
| Benchmark · Hasselman–Johnson: dilute spheres with an interfacial resistance (DOE) | Conductivity of dilute spheres with an interfacial resistance (5 vol%, 20 : 1) | [8] | 1.1355 / 1.0325 / 0.9976 (α 0 / 0.5 / 1) | 1.1357 / 1.0326 / 0.9977 (max 0.02 %) |
| Benchmark · Maxwell Garnett: permittivity of dilute spheres | Permittivity of dilute spheres (5 vol%, ε 100 in 3) | [9] | 3.4320 | 3.4326 (+0.02 %) |
| Benchmark · Einstein: viscosity of a dilute rigid sphere | Viscosity of a dilute rigid sphere (1.9 vol%) | [10] | 1.0485 ([η] 2.5) | 1.0501 ([η] 2.59, +3.44 %) |
| Benchmark · particle dynamics against Krieger–Dougherty (frictionless spheres, 50 vol%) | Viscosity of frictionless spheres, 40 / 50 / 55 vol% | [11] | 4.80 / 11.38 / 23.07 (φ_m 0.64) | 5.70 / 11.77 / 18.55 |
| Benchmark · Trouton: compression of a resin alone | Compression of a resin alone, sides free (axial stress) | [12] | 3ηε̇ = 3 Pa | 3 Pa (exact) |
| Benchmark · two layers: series and parallel (exact) | Two equal layers, across and along (k, ε_r) | exact | k 0.39735 / 15.1; ε 5.57956 / 6.85 | k 0.39735 / 15.1; ε 5.57956 / 6.85 (exact) |
| Benchmark · Poiseuille: a straight cylindrical pore (flow, tortuosity, acoustic lengths) | Straight cylindrical pore, r 16 µm: permeability, tortuosity, Λ, Λ′ | [13] | K φr²/8 = 4.060e-12 m²; τ 1; Λ = Λ′ = 16 µm | K 3.914e-12 (-3.60 %); τ 1.0000; Λ 15.85, Λ′ 15.85 µm |
| Benchmark · Maxwell: moisture diffusion around impermeable spheres | Moisture diffusivity around impermeable spheres (5 vol%) | [14] | D*/D_m = 2/(2+φ) = 0.9756 | 0.9726 (-0.31 %) |
| PCB thermal vias · FR-4 with Cu-plated vias | Conductivity through and along a laminate with straight Cu vias | exact | parallel paths 9.0555 W/m·K; in the plane 0.8461 (Maxwell, parallel cylinders) | 9.0555 (0.000 %); 0.8461 (+0.007 %) |
| Die-attach solder · SAC305 with 15 % voids | Conductivity of solder with 15 % insulating voids | [14] | 2(1 − φ)/(2 + φ) = 79.1 % of the dense value (Maxwell's bound for insulating spheres) | 79.1 % (FEM; +0.03 %) |

*In the self-test only* (a test function, a two-layer strip, a single plate, a second code): Maximum packing of bidisperse spheres (the φ_m of the viscosity models) [15] - within 0.011; Sobol indices of the Ishigami function (DOE sensitivity) [16] - passed; Curvature of a bimetal strip (thermal stress and warpage) [17] - −20.002 1/m; Exact two-phase relation between stiffness and expansion (Levin, 1967; no DOI) - 5×10⁻⁷; Moisture uptake of a plate (Crank's series) - within 2×10⁻³; A homogeneous slab in openEMS against the exact slab transmission - within 0.001 dB; The tetrahedral FEM against FEniCSx (DOLFINx 0.11) on the same mesh: a second code, not a literature value - the same to 12 digits.

1. J. C. Smith, “Experimental values for the elastic constants of a particulate-filled glassy polymer”, *J. Res. Natl. Bur. Stand. A* **80A** (1), 45 (1976). [doi:10.6028/jres.080A.008](https://doi.org/10.6028/jres.080A.008) — table 2.
2. F. Boyer, É. Guazzelli, O. Pouliquen, “Unifying suspension and granular rheology”, *Phys. Rev. Lett.* **107** (18), 188301 (2011). [doi:10.1103/PhysRevLett.107.188301](https://doi.org/10.1103/PhysRevLett.107.188301) — eq. (8), μ_1 0.32, μ_2 0.7, I_0 0.005, φ_m 0.585.
3. M. Guo, J. Liu, C. Jia, S. Guo, Y. Li, H. Zhou, “Microstructure and properties of SiCp/Al electronic packaging materials fabricated by pseudo-semi-solid thixoforming”, *Journal of University of Science and Technology Beijing* **36** (4), 489–495 (2014). [doi:10.13374/j.issn1001-053x.2014.04.011](https://doi.org/10.13374/j.issn1001-053x.2014.04.011) — as tabulated in L. Lai et al., *Micromachines* **14** (8), 1491 (2023), Table 2, [doi:10.3390/mi14081491](https://doi.org/10.3390/mi14081491).
4. Q. Wang, Z. Ye, L. Liu, J. Bai, Y. Zhao, Q. Hu, H. Liu, L. Hu, X. Guo, Y. Xiao, W. Cao, Z. Yang, “High thermal conductivity diamond–copper composites prepared via hot pressing with tungsten-coated interfacial layer optimization”, *Materials* **18** (16), 3882 (2025). [doi:10.3390/ma18163882](https://doi.org/10.3390/ma18163882).
5. K. P. Murali, S. Rajesh, O. Prakash, A. R. Kulkarni, R. Ratheesh, “Preparation and properties of silica filled PTFE flexible laminates for microwave circuit applications”, *Composites Part A* **40** (8), 1179–1185 (2009). [doi:10.1016/j.compositesa.2009.05.007](https://doi.org/10.1016/j.compositesa.2009.05.007).
6. Y. Sugawa, K. Ishidate, M. Sonehara, T. Sato, “Carbonyl-iron/epoxy composite magnetic core for planar power inductor used in package-level power grid”, *IEEE Trans. Magn.* **49** (7), 4172–4175 (2013). [doi:10.1109/TMAG.2013.2250925](https://doi.org/10.1109/TMAG.2013.2250925).
7. Lord Rayleigh, “On the influence of obstacles arranged in rectangular order upon the properties of a medium”, *Philos. Mag.* **34** (211), 481–502 (1892). [doi:10.1080/14786449208620364](https://doi.org/10.1080/14786449208620364).
8. D. P. H. Hasselman, L. F. Johnson, “Effective thermal conductivity of composites with interfacial thermal barrier resistance”, *J. Compos. Mater.* **21** (6), 508–515 (1987). [doi:10.1177/002199838702100602](https://doi.org/10.1177/002199838702100602).
9. J. C. Maxwell Garnett, “Colours in metal glasses and in metallic films”, *Philos. Trans. R. Soc. Lond. A* **203**, 385–420 (1904). [doi:10.1098/rsta.1904.0024](https://doi.org/10.1098/rsta.1904.0024).
10. A. Einstein, “Eine neue Bestimmung der Moleküldimensionen”, *Ann. Phys.* **324** (2), 289–306 (1906), [doi:10.1002/andp.19063240204](https://doi.org/10.1002/andp.19063240204); correction: *Ann. Phys.* **339** (3), 591–592 (1911), [doi:10.1002/andp.19113390313](https://doi.org/10.1002/andp.19113390313).
11. I. M. Krieger, T. J. Dougherty, “A mechanism for non-Newtonian flow in suspensions of rigid spheres”, *Trans. Soc. Rheol.* **3** (1), 137–152 (1959). [doi:10.1122/1.548848](https://doi.org/10.1122/1.548848).
12. F. T. Trouton, “On the coefficient of viscous traction and its relation to that of viscosity”, *Proc. R. Soc. Lond. A* **77** (519), 426–440 (1906). [doi:10.1098/rspa.1906.0038](https://doi.org/10.1098/rspa.1906.0038).
13. D. L. Johnson, J. Koplik, R. Dashen, “Theory of dynamic permeability and tortuosity in fluid-saturated porous media”, *J. Fluid Mech.* **176**, 379–402 (1987). [doi:10.1017/S0022112087000727](https://doi.org/10.1017/S0022112087000727).
14. J. C. Maxwell, *A Treatise on Electricity and Magnetism*, Vol. 1, Clarendon Press, Oxford (1873), art. 314 (a book; no DOI).
15. R. S. Farr, R. D. Groot, “Close packing density of polydisperse hard spheres”, *J. Chem. Phys.* **131** (24), 244104 (2009). [doi:10.1063/1.3276799](https://doi.org/10.1063/1.3276799).
16. T. Ishigami, T. Homma, “An importance quantification technique in uncertainty analysis for computer models”, *Proc. First Int. Symp. on Uncertainty Modeling and Analysis*, 398–403 (1990). [doi:10.1109/ISUMA.1990.151285](https://doi.org/10.1109/ISUMA.1990.151285).
17. S. Timoshenko, “Analysis of bi-metal thermostats”, *J. Opt. Soc. Am.* **11** (3), 233 (1925). [doi:10.1364/JOSA.11.000233](https://doi.org/10.1364/JOSA.11.000233).

**RVE size.** The 7× and 10× criteria were determined from repeated runs on independent random structures, evaluated
with the statistical method of Kanit et al. (2003). The random scatter of one realisation (95 % interval) was ±0.12 % /
±0.14 % for the conductivity of 30 vol% fillers, ±4.3 % / ±1.9 % at 50 vol%, and ±0.92 % / ±0.38 % for the Young's
modulus at 30 vol% (7× / 10×). The size bias was within the scatter from 5× onwards.

<p align="center">
  <img src="docs/images/rve_size_study.png" alt="RVE size study" width="85%">
</p>

Every run also reports its own checks (RVE size, resolution, particle count, convergence, bounds) as passed, warning or
failed, together with the reason. Chapter 31 of the user guide explains these checks.

## Documentation

| User guide | PDF |
|---|---|
| English, 333 pages | [MPSim-User-Guide-EN.pdf](https://github.com/HyoseokByun-opt/MPSim/releases/latest/download/MPSim-User-Guide-EN.pdf) |
| Korean, 316 pages | [MPSim-User-Guide-KO.pdf](https://github.com/HyoseokByun-opt/MPSim/releases/latest/download/MPSim-User-Guide-KO.pdf) |

Each simulation chapter describes how the property is measured in the laboratory, how MPSim computes it, how the
numbers and renderings are read, and the underlying assumptions; chapter 32 treats two semiconductor-material problems
from start to finish. The guides are attached to every [release](https://github.com/HyoseokByun-opt/MPSim/releases)
(the links above always open the latest version) and are included, together with an HTML version, in the offline
package.

## System requirements

| | Minimum | Recommended |
|---|---|---|
| Operating system | Windows 10 or 11, 64-bit | Windows 11 |
| CPU | 4 cores | 16 or more cores (solvers and independent solutions run in parallel) |
| Memory | 16 GB (grids up to about 400³ for conduction and elasticity on the voxels) | 64 GB or more (656³ and beyond) |
| Disk | 2 GB for the installation, plus the runs | SSD |
| GPU | not required | NVIDIA GPU of compute capability 6.0 or newer (driver 527.41 or later) for the finite volume, FANS and the particle dynamics |
| Browser | Chrome or Edge (WebGL 2) | same |

The RVE grid limit is 500³ by default and can be changed per server. The planner estimates the peak memory of each
solver before the run and warns with the estimate instead of refusing. Estimates per voxel of a solve: conduction on the
voxels (the default) about 40 bytes (656³ ≈ 11 GB), on the FEM about 4.3 kB (128³ ≈ 9 GB); elasticity with FANS (the
default) about 75 bytes (656³ ≈ 21 GB), on the FEM about 10 kB (64³ 2.7 GB, 80³ 5.0 GB measured),
2.5 kB with PuMA FE; Stokes flow about 2.3 kB.

## Installation

The program is distributed in two forms:

- **The source (this repository)**, installed with conda on a PC with internet access.
- **The offline package**, the same program with the official Python runtime, all 78 wheels and openEMS (about
  500 MB), for PCs without internet access. Binaries are not kept in the repository; the package is available on the
  [**Releases**](https://github.com/HyoseokByun-opt/MPSim/releases) page or can be built with `tools\build_offline.py`
  (see below).

### With conda (from the source)

On a PC with internet access and Miniconda or Anaconda:

```bat
git clone https://github.com/HyoseokByun-opt/MPSim.git C:\MPSim
cd C:\MPSim
1_INSTALL.bat
```

`1_INSTALL.bat` creates a private environment in `env\` from `environment.yml` (conda-forge), downloads openEMS into
`tools\openEMS` for the EMI full-wave simulation and runs the quick self-test; the equivalent manual command is
`conda env create -p .\env -f environment.yml`. The program is started with `2_RUN_LOCAL.bat`. A short installation
path such as `C:\MPSim` is recommended (see [Common errors](#common-errors)).

NASA PuMA is distributed on conda-forge as the package `puma`. The PyPI project `pumapy` is an unrelated package and
must not be installed.

The repository holds the AMReX worker's source (`amr/`), not its executables: installed this way, MPSim solves
everything on the CPU with its own solvers and the same values. For an NVIDIA GPU, copy `app\bin` from the offline
package of the same release, or build the worker with `amr/scripts/build_windows.ps1` (its README).

### On an offline PC

The offline package contains the official Python 3.11.9 runtime from python.org, 78 wheels (320 MB) including NASA
PuMA, openEMS, and the AMReX workers for an NVIDIA GPU and the CPU in `app\bin`. Neither internet access nor conda is
required; a GPU needs only its driver. (A release whose package would pass GitHub's 2 GiB a file carries the GPU worker
as `…-gpu-win64.zip`, unzipped into the same folder.)

1. Copy the folder to the offline PC, preferably to a short path such as `C:\MPSim`.
2. Run **`1_INSTALL_OFFLINE.bat`**. It unpacks the runtime into `python\`, installs the wheels with pinned versions,
   unpacks openEMS into `tools\openEMS`, checks every import and runs the quick self-test. Nothing outside the folder
   is changed (no registry entries, no PATH changes).
3. Start the program with `2_RUN_LOCAL.bat`.

The program is removed by deleting the folder.

### Building the offline package

On a PC with internet access and the tested conda environment (`environment.yml`):

```bat
conda run -p .\env python tools\build_offline.py            :: runtime, openEMS, PuMA wheel, 78 wheels
conda run -p .\env python tools\build_offline.py --no-openems
```

PuMA is packed from the conda-forge build into a standard wheel. Its compiled modules import only `python311.dll`,
`VCRUNTIME140.dll` and the Windows C runtime, so that the same files work in any CPython 3.11 on 64-bit Windows. The
versions are pinned in `requirements-offline.txt` and `constraints-offline.txt`: PuMA 3.2.2 requires numpy < 2 and
scipy 1.11, and vtk 9.5.2 is pinned together with pyvista 0.47.1.

## Running

| File | Purpose |
|---|---|
| `2_RUN_LOCAL.bat` | This PC only; opens `http://127.0.0.1:8000` in the browser |
| `3_RUN_SERVER.bat` | Serves the local network at `http://SERVER-IP:8000`; `--token auto` adds a shared access token |
| `4_NETWORK_CHECK.bat` | Reports why other PCs cannot connect (changes nothing) |
| `5_SELF_TEST.bat` | Verifies the engine against known solutions (`--quick` for the short set) |
| `6_RUN_COMMANDLINE.bat` | Runs a preset without the browser, e.g. `--preset tim_aln --quality fast` |

Workflow in the browser: **Home** (preset) → **Material** → **Structure** (*Generate structure*) → **Domain**
(*Generate voxel grid*) → **Structure Analysis** and **Simulation** (select analyses) → **Run** →
**3D / 2D View**, **Result Viewer**, **Report**. **DOE**, **Optimization** and **Calibration** extend a single case to a
study.

Server options (`app\run_web.py`):

```text
--host 0.0.0.0            address to listen on (127.0.0.1 = this PC only)
--port 8000
--token auto              shared access token ("auto" generates one)
--workspace PATH          where runs are kept (default: workspace\)
--concurrency 1           jobs solved at the same time
--max-voxels 500          grid limit per edge for conduction; 0 = off
--max-voxels-elastic 500  for elasticity and thermal expansion
--max-voxels-flow 500     for Stokes flow
--check                   report why other machines may not connect, then exit
```

After an update, the browser page should be reloaded with **Ctrl+F5** so that the new scripts are loaded.

## Project layout

```text
1_INSTALL.bat, 1_INSTALL_OFFLINE.bat … 6_RUN_COMMANDLINE.bat, _common.bat
environment.yml, requirements-offline.txt, constraints-offline.txt
app/
  mpsim/                 engine, independent of the browser
    spec.py              input validation and label table
    rve.py               RVE criteria, automatic sizing, memory estimate
    shapes.py, geometry.py, generate.py      shapes, size distributions, RVE generation (numba)
    solvers/             conduction.py, fv.py and fvcg.py (periodic FV), fans.py, fanscg.py and elastic.py (FANS mechanics),
                         viscosity.py (creeping flow), suspension.py (particle dynamics),
                         compress.py (compression of the RVE while its resin flows),
                         puma_backend.py (NASA PuMA), complex_cond.py and emi.py (EMI), fdtd.py and fullwave.py (full wave),
                         amr_fv.py (the AMReX worker: finite volume and FANS on the GPU, its checks and GPU sharing)
    morphology.py, poro.py, percolation.py, grains.py, filtration.py, acoustics.py, streamlines.py
    analytical.py        rigorous bounds and mean-field models
    doe.py, optimise.py, calibrate.py, links.py        studies, surrogate models, calibration, linked inputs
    sensitivity.py       sensitivity analysis of a study: 25 measures, interactions, consensus
    visual.py, tetview.py, report.py   viewer data (voxels, surfaces, finite elements), figures, HTML report
    pipeline.py          one run end to end
    data/                materials.json (68 materials), presets.json (63 presets)
  bin/                   the AMReX workers (GPU and CPU) and the runtime libraries they load (offline package only)
  web/                   Flask server, job queue, workspace UI (vtk.js)
  run_web.py, run_cli.py, selftest.py
amr/                     the AMReX worker's source (C++: adaptive finite volume, FANS), its build and install scripts
docs/images/             the README images (the user guides are attached to the releases)
tools/                   build_offline.py, check_imports.py, make_download.py
runtime/, wheels/        Python runtime, openEMS and wheels (offline package only, not in the repository)
workspace/               results, kept across restarts (created at the first start)
```

## Common errors

**`WinError 206` or "filename too long" during installation.** A few packages contain deep paths that exceed the
260-character limit of Windows. The folder should be moved to a short path such as `C:\MPSim`, or long paths enabled
(`LongPathsEnabled` = 1 under `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem`; administrator rights are required).

**Other PCs cannot open the server.** In most cases the Windows firewall blocks the port or the network profile is
*Public*. `4_NETWORK_CHECK.bat` on the server lists the addresses and what blocks them. The connection is best tested
from another PC with `curl -m 5 http://SERVER-IP:8000/healthz` rather than with ping.

**`cannot import name 'vtkCapsuleSource'`** or a PuMA import error in a self-made environment. vtk ≥ 9.7 or numpy ≥ 2
was installed next to PuMA 3.2.2. Installing with `constraints-offline.txt` or `environment.yml` pins compatible
versions.

**A run stops with a memory warning.** The planner's estimate exceeds the free memory. The grid can be reduced (larger
voxel or smaller RVE), fewer analyses solved at once, or `--concurrency` lowered.

**The page looks outdated after an update.** The browser keeps the old scripts; reload with Ctrl+F5.

**The full-wave EMI check reports "openEMS not found".** This concerns the solver *openEMS* only; the built-in one needs no
other program. openEMS is searched in `tools\openEMS`, the `MPSIM_OPENEMS`
environment variable, `C:\openEMS` and the PATH. The offline installer unpacks it into `tools\openEMS`.

Further cases are listed in appendix D of the user guide.

## Citing

Published work that uses MPSim should cite the software (GitHub shows the citation under **Cite this repository**,
from [CITATION.cff](CITATION.cff)):

> H. Byun, *MPSim: Material Property Simulation*, version 5.10.2, Zenodo (2026). https://doi.org/10.5281/zenodo.23120194

The DOI 10.5281/zenodo.23120194 always resolves to the latest version; each release also has its own DOI on Zenodo.

The solvers that produced the results should be cited as well:

- J. C. Ferguson, F. Panerai, A. Borner, N. N. Mansour, "PuMA: the Porous Microstructure Analysis software",
  *SoftwareX* 7, 81–87 (2018).
- J. C. Ferguson, F. Semeraro, J. M. Thornton, F. Panerai, A. Borner, N. N. Mansour, "Update 3.0 to PuMA: the Porous
  Microstructure Analysis software", *SoftwareX* 15, 100775 (2021).
- J. T. Gostick et al., "PoreSpy: A Python toolkit for quantitative analysis of porous media images", *Journal of
  Open Source Software* 4(37), 1296 (2019).
- T. Liebig, A. Rennings, S. Held, D. Erni, "openEMS – a free and open source equivalent-circuit (EC) FDTD
  simulation platform supporting cylindrical coordinates suitable for the analysis of traveling wave MRI
  applications", *International Journal of Numerical Modelling* 26(6), 680–696 (2013).
- A. Arsenovic et al., "scikit-rf: An open source Python package for microwave network creation, analysis, and
  calibration", *IEEE Microwave Magazine* 23(1), 98–105 (2022).
- R. Mari, R. Seto, J. F. Morris, M. M. Denn, "Shear thickening, frictionless and frictional rheologies in
  non-Brownian suspensions", *Journal of Rheology* 58(6), 1693–1724 (2014).
- F. Boyer, É. Guazzelli, O. Pouliquen, "Unifying suspension and granular rheology", *Physical Review Letters* 107,
  188301 (2011).
- Y. Hu, T.-M. Li, L. Anderson, J. Ragan-Kelley, F. Durand, "Taichi: a language for high-performance computation on
  spatially sparse data structures", *ACM Transactions on Graphics* 38(6), 201 (2019).
- T. Kanit, S. Forest, I. Galliet, V. Mounoury, D. Jeulin, "Determination of the size of the representative volume
  element for random composites: statistical and numerical approach", *International Journal of Solids and
  Structures* 40(13–14), 3647–3679 (2003) (the RVE size criteria).

## Contributing and bug reports

Bug reports and suggestions are welcome as GitHub issues. A report should include the run folder, or at least its
`spec.normalized.json`, `result.json` and the console log (**Results → Complete ZIP** collects all of them), the version
shown in the title bar and the output of `5_SELF_TEST.bat --quick`. Pull requests should keep the self-test passing and
add a check for any new solver or analysis.

## Related projects

- [AIMPSim](https://github.com/HyoseokByun-opt/AIMPSim) ([project page](https://hyoseokbyun-opt.github.io/AIMPSim/)) -
  MPSim with requests in words: a local language model reads the request, rules check it against the sentence, MPSim
  runs it.
- [AICAD](https://github.com/HyoseokByun-opt/AICAD) ([project page](https://hyoseokbyun-opt.github.io/AICAD/)) -
  AI-assisted CAD modelling: engineering drawings or descriptions to parametric 3D solids (STEP) and beam and shell
  analysis models, with a local vision-language model and the OpenCASCADE kernel.

## Authors

**Hyoseok Byun** ([GitHub](https://github.com/HyoseokByun-opt) · [LinkedIn](https://www.linkedin.com/in/hyoseok-byun-72992120a)): concept, design, direction and
validation.

**Declaration of AI assistance.** The code, the verification tests and the user guides were written with the assistance
of Claude (Anthropic; Claude Code with Claude Opus 5.5), an AI assistant, working under the author's direction. The
author reviewed and edited the output and takes full responsibility for the content. Following the practice of
scientific publishing, the AI assistant is acknowledged here rather than listed as an author; commits written with its
help carry a `Co-Authored-By: Claude` trailer.

MPSim builds on the open-source projects listed under [License](#license); their authors deserve the credit for the
solvers.

## License

The code and documentation of MPSim are released under the MIT License (see [LICENSE](LICENSE)). Redistributions must
keep the copyright notice and the licence text.

The program builds on the open-source projects below. They are installed from conda-forge or PyPI; only vtk.js and
gifenc are included in the repository (`app/web/static/vendor`, with their licences). The offline package
redistributes them unchanged, each under its own licence:

| Component | Licence | Use |
|---|---|---|
| NASA PuMA 3.2.2 | NASA Open Source Agreement 1.3 (licence included in the wheel) | FE conduction, elasticity, Stokes flow, tortuosity, ray casting |
| openEMS v0.37.0-rc3 | GPL-3.0 (CSXCAD LGPL-3.0), run as a separate program; source at [thliebig/openEMS-Project](https://github.com/thliebig/openEMS-Project) | EMI full-wave check on request |
| PoreSpy, OpenPNM | MIT | Morphology, porosimetry, pore network |
| Taichi | Apache-2.0 | Particle dynamics of the viscosity (CPU or CUDA GPU) |
| scikit-rf | BSD-3-Clause | EMI transmission line |
| VTK / PyVista | BSD-3-Clause / MIT | Surfaces, figures |
| vtk.js | BSD-3-Clause | 3D view in the browser |
| gifenc | MIT | Animated GIFs of the views, in the browser |
| NumPy, SciPy, numba, scikit-image, scikit-learn, pandas, Flask, psutil, tifffile, pyamg | BSD or MIT | Numerics, server |
| Matplotlib | Matplotlib licence (PSF-based) | Figures |
| Python 3.11.9 | PSF License | Runtime |
