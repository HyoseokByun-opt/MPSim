# MPSim: worked examples

Every example is a preset or a short study that the program repeats. The [README](../README.md) gives the overview.

**Contents:** [Mould underfill](#a-mould-underfill-from-flow-to-cure) · [Closed mould](#a-filled-resin-against-a-porous-one-in-a-closed-mould) · [Sintered silver](#a-silver-ink-from-the-liquid-to-the-sintered-film) · [Cure of a filled epoxy](#a-filled-epoxy-in-the-oven) · [Close contacts](#fine-particles-and-close-contacts) · [Warpage](#thermal-stress-and-warpage-of-a-moulded-underfill-on-a-die) · [Joule heating](#joule-heating-of-an-ag-filled-adhesive-joint-up-to-thermal-runaway) · [Curing in the mould](#a-moulded-underfill-that-gels-before-the-mould-closes) · [Sensitivity](#which-inputs-move-the-conductivity)

## A mould underfill from flow to cure

One compound is followed through every analysis that matters for a moulded underfill (MUF): epoxy with fused silica of
15 µm (38.5 vol%) and 3 µm (16.5 vol%). Particle dynamics gives the viscosity of the uncured compound. The same dynamics
then shears a random packing in the resin, and the arrangement it leaves is the cured microstructure, on which heat
conduction, expansion, stiffness, permittivity, loss and moisture are solved (box of 60 µm, 240³ voxels).

The preset *MUF · from flow to the cured part* repeats it. The values below are those of MPSim 5.18.2 on a 14-core laptop
without a GPU, where the whole run took 54 minutes: 17 for the shear flow, 22 for the viscosity at five shear rates, and
15 for the packing, every solve on 13.8 million voxels and the figures.

<p align="center">
  <img src="images/muf_datasheet.png" alt="Summary of the properties of the compound" width="100%">
</p>

### Viscosity of the uncured compound

The particle dynamics resolves the lubrication between neighbouring particles, frictional contacts and van der Waals
attraction. Every particle moves and turns freely in a periodic box sheared by Lees–Edwards boundaries, and the viscosity
follows from the stress the particles carry. In the animation the particles are coloured by their speed relative to the
shear flow: the red ones push past their neighbours.

<p align="center">
  <img src="images/viscosity_shear.gif" alt="Particles of the mould underfill sheared in the resin (particle dynamics)" width="46%">
</p>
<p align="center">
  <img src="images/viscosity_showcase.png" alt="Relative viscosity over the shear strain and the flow curve of the compound" width="100%">
</p>

The viscosity overshoots while the particles arrange themselves, and is averaged over the second half of the run:
27 ± 3 times the resin's, where the uncertainty is the expected scatter between independent packings. With the shear-thinning
(Carreau) resin the compound reaches 33 Pa·s at 10 s⁻¹.

| Quantity | Value |
|---|---|
| Maximum packing φ<sub>m</sub> (Farr–Groot, this size distribution) | 0.77 |
| Capillary filling of a gap of 50 µm × 10 mm (Washburn, contact angle 30°) | 109 min (resin alone: 6.3 min) |
| Settling of the 15 µm silica in 30 min before gelation (hindered) | 2.9 µm, 41 times slower than one particle |

### Microstructure after shear flow

*Domain → Particle arrangement → After shear flow* shears the packing with the flow along x and the velocity gradient along
z to a whole-number strain (10), at which the sheared periodic images fall on the ordinary ones.

<p align="center">
  <img src="images/muf_structure.png" alt="The cured microstructure and the direction of close particle pairs" width="100%">
</p>

The close pairs (surfaces within 5 % of the sum of the radii) grow from 1.8 to 3.9 per sphere. They line up with the
compression axis of the shear, 135° from the flow, and avoid the extension axis at 45°; the mean of n_x·n_z goes from +0.007
to −0.027. This is what sheared suspensions of non-Brownian particles do (J. F. Morris, *Rheologica Acta* **48** (8),
909–923 (2009), [doi:10.1007/s00397-009-0352-1](https://doi.org/10.1007/s00397-009-0352-1)).

### Thermal conductivity

Heat is driven along x, y and z in turn. The animation shows the heat flux for heat through z, from the die to the substrate,
while a cut plane travels through the box.

<p align="center">
  <img src="images/heat_flux.gif" alt="Heat flux inside the cured compound, a cut plane travelling through the box" width="46%">
</p>
<p align="center">
  <img src="images/muf_heat.png" alt="Thermal conductivity per direction, random packing and after shear flow" width="100%">
</p>

| Direction | Random packing (W/m·K) | After shear flow (W/m·K) | Change |
|---|---|---|---|
| x (flow) | 0.580 | 0.579 | −0.2 % |
| y (vorticity) | 0.579 | 0.599 | +3.5 % |
| z (gradient, through the gap) | 0.575 | 0.594 | +3.2 % |

Through the gap the compound conducts 0.594 W/m·K, 3.0 times the resin. That is 9 % above the Maxwell–Garnett estimate,
which is also the lower Hashin–Shtrikman bound (0.544), and well below Bruggeman's (0.685): silica conducts only 7 times better
than epoxy, so the points where particles touch carry little of the heat. The changes by the flow are of the order of the
scatter between two random packings (±4 % at 50 vol% for a box of 7 diameters, more for this one of 4), so that several
packings are needed to establish them. A layer of 1 mm has a resistance of 1685 mm²K/W.

### Thermal expansion and stiffness

FANS solves six unit strains and a uniform temperature change on the voxels, with the resin film between touching particles
carried below the voxel. The picture shows the von Mises stress for a rise of 100 K with the box held at its size.

<p align="center">
  <img src="images/muf_mechanics.png" alt="Thermal stress, thermal expansion and Young's modulus per direction" width="100%">
</p>

| Direction | α (ppm/K) | E (GPa) |
|---|---|---|
| x (flow) | 19.6 | 13.4 |
| y (vorticity) | 17.1 | 14.2 |
| z (gradient) | 17.8 | 14.1 |

The mean expansion, 18.2 ppm/K, lies below Kerner's estimate for separated spheres (22.6), because close particles restrain
the resin, and above Turner's (4.7). The Hill average of Young's modulus is 13.5 GPa (Poisson's ratio 0.26), within the
Hashin–Shtrikman bounds of 9.4 and 30.2 GPa. Fewer close pairs lie along the flow, and there E is lowest and α highest. The
stress gathers in the fine silica and where particles nearly touch: on average 4 MPa in the resin (99th percentile 13),
10 MPa (35) in the 15 µm silica and 16 MPa (56) in the 3 µm silica.

Above T<sub>g</sub> the voxel elements read a rubbery compound too stiff (an EMC: hot modulus +45 % against the FEM); the fitted
mesh gives these values (user guide, section 14.5).

### Permittivity and dielectric loss

<p align="center">
  <img src="images/muf_dielectric.png" alt="Local electric field, permittivity and loss tangent" width="100%">
</p>

The permittivity is 3.84 in every direction. Silica (3.8) and epoxy (3.9) differ by 2.6 %, so the bounds coincide and the local
field stays within a few per cent of the applied one. The loss tangent is 0.0068, the mean of the two materials by volume:
fused silica leaves the permittivity as it is and lowers the loss by the resin it replaces.

### Moisture uptake and swelling

Moisture diffusion is solved on the water activity c/c_sat, which is continuous across the phases; the silica takes up no
water.

<p align="center">
  <img src="images/muf_moisture.png" alt="Water activity, uptake curve of a 1 mm part and diffusivity per direction" width="100%">
</p>

| Quantity | Cured compound | Epoxy |
|---|---|---|
| Uptake at saturation | 0.77 wt% | 2.5 wt% |
| Diffusivity x / y / z (10⁻¹² m²/s) | 1.82 / 1.97 / 1.92 | 3.0 |
| Part of 1 mm, both faces exposed: 50 % / 95 % of saturation | 7.1 h / 41 h | 4.6 h / 26 h |
| Swelling at saturation, per direction | 0.22 % | 0.75 % |

The diffusivity is 0.64 times the resin's, 19 % below Maxwell's estimate for impermeable spheres: at 55 vol% the paths wind
between spheres that nearly touch. The silica holds the swelling of the resin back to a coefficient of 0.29 per unit mass
fraction of water.

## A filled resin against a porous one in a closed mould

Resin A (1 Pa·s) with 24 vol% air pores fills one half of a 30 µm RVE, resin B (2 Pa·s) with 40 vol% of 5 µm silica
spheres the other. *Domain → Particle arrangement → After compression* shortens the RVE by 10 % along z at 1/s with x and
y held (a closed mould), on 60³ voxels in four steps of the three-dimensional resin flow (7 minutes on 18 threads).

<p align="center">
  <img src="images/compression_vm.png" alt="von Mises stress in the resins at the end of the compression: resin A with its closing pores at the back, resin B with the silica spheres (grey) in front" width="62%">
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

## A silver ink from the liquid to the sintered film

A dispersed silver ink insulates; heated, it carries current almost as well as solid silver. *Domain → Particle
arrangement → After sintering* computes what happens between: the liquid leaves until the particles touch, every contact
grows a neck by diffusion along the surfaces and the grain boundaries, and the particles move together. The preset
*Sintering · silver ink film* follows 638 particles of 50 nm (CV 0.2) from 35 vol% to a film heated at 10 °C/min to 300 °C
and held for 30 min, which can shrink in thickness only. It takes about 4 minutes on a 14-core laptop.

<p align="center">
  <img src="images/sinter_steps.webp" alt="Drying and sintering of a silver ink step by step, the necks coloured by their radius" width="62%">
</p>

| | Dried | At 273 °C, heating | 300 °C, 30 min |
|---|---|---|---|
| Relative density | 55 % | 58 % | 86 % |
| Neck radius / particle radius | point contacts | 0.44 | 0.85 |
| Thickness lost since drying | – | 5 % | 36 % |

The resistivity in the plane of the film ends at 2.47 µΩ·cm, against 1.6 for dense silver.

**The constants.** H. Park et al. measured the resistivity of a 50 nm silver ink after 30 min at five temperatures
(*Materials* **17**, 978 (2024), [doi:10.3390/ma17050978](https://doi.org/10.3390/ma17050978)). Two diffusion constants
were fitted to the values at 150 and 250 °C; the other three test the fit. The preset *Benchmark · DOE · silver ink sintered
at five temperatures* repeats it.

| 30 min at | 150 °C | 200 °C | 250 °C | 300 °C | 350 °C |
|---|---|---|---|---|---|
| Measured, µΩ·cm | 30.4 | 15.7 | 7.1 | 2.6 | 2.6 |
| MPSim, µΩ·cm | 30.6 (fitted) | 13.3 (−16 %) | 6.8 (fitted) | 2.6 (−1 %) | 2.3 (−13 %) |

**What was assumed.** The paper gives no packing, shrinkage or diffusion constants. The fit takes 55 vol% of silver after
drying, five contacts per particle, and surface and grain-boundary diffusion equally fast. With 62 vol% the three predicted
values are off by up to 38 %. A pair of constants belongs to the assumptions it was fitted with.

**For a paste of your own,** measure one resistivity, density or neck size and set the *rate factor* until the run gives it.
The speed does not transfer between powders: a loose copper powder densified about 200 times faster than its published
diffusion constants say (S. A. McDonald et al., *Sci. Rep.* **7**, 5251 (2017),
[doi:10.1038/s41598-017-04742-1](https://doi.org/10.1038/s41598-017-04742-1)). The model holds spheres of any sizes. Their growth, which slows the sintering of fine
copper and alumina down, is included where a material has constants for it; the silver ink has none.

## A filled epoxy in the oven

The *Curing* analysis takes the oven's temperature and returns what the resin does: its conversion, the heat it releases,
its glass transition, and the strain it leaves. The preset *Curing · epoxy + silica 50 vol%* cures a part of 4 mm at 80 °C for 4 hours.

| | |
|---|---|
| Conversion at the end | 0.96 |
| Hottest point | 109 °C, 29 K above the oven |
| Glass transition | 79 °C; it reaches the oven's temperature and stops the reaction |
| Strain of the resin alone | −1.02 % |
| Strain of the compound with 50 vol% silica | −0.37 % |

The kinetics, the glass transition, the shrinkage and the expansion of the resin are those J. K. Jørgensen et al. published
(*Polymers* **16**, 2435 (2024), [doi:10.3390/polym16172435](https://doi.org/10.3390/polym16172435)). For the resin alone they
measured the strain with a fibre-optic sensor in eight cures; from the oven's temperature MPSim gives the final strain within 7 % on average and
15 % at most. The filled compound was not measured. Stress relaxation near the glass transition is left out.

<p align="center">
  <img src="images/sintering.png" alt="The silver ink in three stages, its resistivity over the sintering temperature, and the strain of the epoxy during a cure, computed and measured" width="100%">
</p>

## Fine particles and close contacts

A voxel grid draws a particle as a staircase, and two touching particles as voxels that share a face. In the real compound a
thin film of resin lies between them. MPSim has two answers. The fast one is the default, and the
exact one checks it; both start from the exact shapes of the particles:

- **On the voxels** (the default) every face that two particles share carries that film with its real thickness, and every
  gap narrower than a voxel conducts as that gap. Conductive fillers get metallic contact spots beside the films.
- **On a mesh fitted to the particles** (*Simulation → Solver settings → FEM*) tetrahedra follow every surface, and a film
  thinner than the mesh is an interface element of its own width (conformal decomposition finite elements: D. R. Noble,
  E. P. Newren, J. B. Lechman, *Int. J. Numer. Meth. Fluids* **63**, 725 (2010), [doi:10.1002/fld.2095](https://doi.org/10.1002/fld.2095);
  conduction through thin gaps: G. K. Batchelor, R. W. O'Brien, *Proc. R. Soc. Lond. A* **355**, 313 (1977),
  [doi:10.1098/rspa.1977.0100](https://doi.org/10.1098/rspa.1977.0100)).

<p align="center">
  <img src="images/two_solvers.png" alt="Heat flux of one compound on the voxels and on the fitted mesh, and both conductivities against the grid" width="100%">
</p>

Alumina spheres of 4 µm (45 vol%) with boron nitride platelets (5 vol%) in epoxy, the same particles on every grid. The packing
is one of MPSim 5.18.2, whose particles lie closer together than in a mixed resin; that makes it the harder case for both
(mixed as since 5.20.0, the recipe conducts 1.03 W/m·K on the voxels and 1.07 on the mesh at 64³):

| Grid | Conductivity, voxels (W/m·K) | Conductivity, fitted mesh | Stiffness and expansion, voxels | Stiffness and expansion, fitted mesh |
|---|---|---|---|---|
| 32³ (sphere 8 voxels) | 1.43 | 1.72 | 18.8 GPa, 22.9 ppm/K | 17.1 GPa, 22.3 ppm/K |
| 48³ (sphere 12 voxels) | 1.48 | 1.69 | 19.4 GPa, 22.2 ppm/K | 16.8 GPa, 22.3 ppm/K |
| 64³ (sphere 16 voxels) | 1.52 | 1.68 | 19.2 GPa, 22.0 ppm/K | 16.6 GPa, 22.3 ppm/K |
| 96³ (sphere 24 voxels) | 1.54 | 1.66 | 18.8 GPa, 22.0 ppm/K | |
| 128³ (sphere 32 voxels) | 1.55 | 1.65 | 18.5 GPa, 21.9 ppm/K | |

The voxels approach the conductivity from below and the mesh from above; at 128³ they are 6 % apart.
Extrapolated to an infinitely fine grid they read 1.58 and 1.63 W/m·K, 3 % apart. Without the films a packing of the
same recipe read 4.7 W/m·K at 32³ and still 3.6 at 128³ (up to version 5.15). The stiffness on the voxels stays 16 % above the mesh's at 64³. The
fitted mesh costs more: at 64³ 163 s for the elasticity against 14 s, and 25 to 100 times the memory.

**Which one to take.** The voxels for most compounds. The fitted mesh for stiff particles that touch in a soft resin, above
T<sub>g</sub>, for sintered contacts and for thin fibres among coarse grains.

### Against a measurement

J. C. Smith (*J. Res. Natl. Bur. Stand. A* **80A**, 45 (1976),
[doi:10.6028/jres.080A.008](https://doi.org/10.6028/jres.080A.008)) measured an epoxy (3.01 GPa, ν 0.394) filled with
silane-coated glass spheres of 1 to 30 µm (76 GPa, ν 0.23) in tension. The same compounds, 48³ grid:

| Volume fraction | Measured E | FEM | Voxel elements |
|---|---|---|---|
| 0.2251 | 5.08 GPa | **5.12** (+0.7 %) | 5.66 (+11 %) |
| 0.3025 | 6.01 | **6.32** (+5.1 %) | 7.14 (+19 %) |
| 0.3960 | 7.94 | **8.15** (+2.6 %) | 9.52 (+20 %) |
| 0.4960 | 12.09 | **11.22** (−7.2 %) | 12.85 (+6.3 %) |

### Sintered and pressed contacts

Particles that were sintered or pressed together are joined over an area. The necks of a sintering process come from its
temperature profile ([above](#a-silver-ink-from-the-liquid-to-the-sintered-film)); here one size is given to all of them. *Solver settings →
Bonded contacts: neck radius / particle radius* joins two particles where their surfaces come close: a neck of that radius
where they touch, smaller where a gap is left, as material of the particles (conduction and elasticity, lattice and graded
mesh). AlSiC with 63 vol% SiC and a measured 8.21 ppm/K (Guo et al., the baseplate preset): 9.29 / 9.20 / 8.97 / 8.83 ppm/K
for a neck of 0 / 0.3 / 0.45 / 0.6; the Hashin–Shtrikman range is 8.05 (SiC a connected skeleton) to 9.51, and spheres bonded
at 63 vol% do not reach the measured value. The necks' material comes from the particles they join, so the loading stays as
entered (5.18.2); spheres on a cubic lattice joined by necks conduct within 0.3 % of FEniCSx at a neck of 0.4 and 0.6.

### A mesh that is fine only where the particles are

The lattice mesh carries the resolution of the finest
particle through the whole RVE. *Tetrahedral mesh → Graded* builds an octree whose cells are as small as the particle
they describe (2:1 balance, no hanging nodes, cut at the exact surfaces like the lattice; its finest cell may be smaller
than the voxel). Measured against the lattice mesh of the same finest cell: grains of 3 µm with 0.6 vol% fibres 20 times
thinner need 3.6 times fewer tetrahedra, and 14 times fewer one level finer, where the lattice mesh (133 million
tetrahedra) is beyond a 16 GB computer; dense blends of spheres 5:1 and 10:1, whose fines fill the gaps everywhere,
save 15 and 31 % - the count follows the surface area to be resolved, not the mesher.

<p align="center">
  <img src="images/graded_mesh.png" alt="Graded tetrahedral mesh of irregular grains with thin copper fibres, coloured by the heat flux" width="70%">
</p>

### Compression with contacts and friction

The compression of a dense compound was the resin's flow on the
voxels alone: a film between two spheres one voxel wide, nothing between sliding surfaces - its stress fell 2.4 times on a
voxel half the size and had no friction. The same spheres are now also pressed by particle dynamics with lubrication films
of their real width, contact springs and Coulomb friction (the pair laws of the viscosity analysis in a box shortened
along z): silica of 5 µm at 50 vol% reaches 11.5 / 25 / 35 times the plain resin's stress after 30 % for a friction
coefficient of 0 / 0.25 / 0.5, where the shear viscosity of the same suspension is 10.9 / 23.9 / 35.2 times the resin's.
The red curve in the Compression box; spheres in one resin without pores or cure.

### The same elements as FEniCS

FEniCSx runs on Linux; MPSim's elements run wherever MPSim does. On the mesh MPSim
writes, DOLFINx 0.11 (I. A. Baratta et al., Zenodo (2023), [doi:10.5281/zenodo.10447666](https://doi.org/10.5281/zenodo.10447666))
gives the same conductivity to all twelve digits printed (1.16977753126 on a sphere, a box and a cylinder of three
materials; `app/mpsim/solvers/fenicsx_tet.py`), and one sphere per periodic cell converges with the square of the voxel
size to Rayleigh's series (*Philos. Mag.* **34**, 481 (1892), [doi:10.1080/14786449208620364](https://doi.org/10.1080/14786449208620364)):
1.5342 against 1.5324 with the sphere 43 voxels across, 1.5428 with 11.

### One filler at a time

<p align="center">
  <img src="images/fem_phase_solo.png" alt="Heat flux on the elements of the BN platelets, alumina as ghosts" width="62%">
</p>

The heat flux of the alumina + BN compound on the finite elements, with the BN platelets alone (Solo) and the alumina
spheres around them at 0.1 opacity: 2.89 million tetrahedra, 801,352 element faces drawn.

## Coupled analyses

Three presets show the coupled analyses of version 5.6.0; each was run as loaded on an 18-thread laptop.

### Thermal stress and warpage of a moulded underfill on a die

A 300 µm moulded underfill (8 µm silica, 50 vol%, in epoxy) on a 300 µm Si die, stress-free at the cure temperature of
175 °C, in operation with the die side at 125 °C and the top at 95 °C. The heat flowing through the film sets the
temperature of every voxel, the thermal strain of every voxel follows from it, and laminate theory releases the film
bonded to the die (70 × 70 × 375 voxels of 0.8 µm, 78 s; recomputed with 5.17.3, where the voxel elasticity
carries the resin films between touching particles).

<p align="center">
  <img src="images/warpage_fields.png" alt="Temperature and largest principal stress in the film on its faces" width="72%">
</p>
<p align="center">
  <img src="images/warpage_charts.png" alt="In-plane stress through the film, held and released, and the temperature through the film" width="100%">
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
to 3.5·10⁸ A/m², the joint's path to ambient 10⁻⁴ K·m²/W. The temperature coefficient of silver (0.0038 1/K) is taken
from the recommended resistivities of R. A. Matula, *J. Phys. Chem. Ref. Data* **8** (4), 1147–1298 (1979),
[doi:10.1063/1.555614](https://doi.org/10.1063/1.555614). 70 × 70 × 50 voxels of 0.5 µm, 66 s.

<p align="center">
  <img src="images/joule_fields.png" alt="Current density and Joule heat on the faces of the joint (log scales)" width="80%">
</p>
<p align="center">
  <img src="images/joule_charts.png" alt="Voltage and temperature against the current density" width="100%">
</p>

| J (A/m²) | V (mV) | σ through the joint (MS/m) | Faces / peak (°C) | State |
|---|---|---|---|---|
| 5·10⁷ | 0.94 | 1.33 | 29.7 / 29.7 | settled |
| 1·10⁸ | 1.99 | 1.26 | 44.9 / 44.9 | settled |
| 2·10⁸ | 5.12 | 0.98 | 127.3 / 127.7 | settled |
| 3·10⁸ | 14.7 | 0.51 | 466.1 / 467.5 | settled |
| 3.5·10⁸ | — | — | — | steady state above 1000 °C (1512 °C extrapolated) |

The path to ambient sets the temperature: inside the joint the current crowds through the particle contacts, but
silver conducts the heat away and the film adds only 1.4 K at 3·10⁸ A/m². As one resistor the joint has the
coefficient of silver and 18 µΩ·mm² at 20 °C, so a set current runs away above 1/√(TCR·R₂₀·R_th) = 3.8·10⁸ A/m².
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
  <img src="images/cure_charts.png" alt="Conversion, viscosity, compression and temperature against time" width="100%">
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

## Which inputs move the conductivity

<p align="center">
  <img src="images/sensitivity.png" alt="Sensitivity analysis of a 24-case study: consensus, Sobol indices, interaction network, joint effect" width="100%">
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
