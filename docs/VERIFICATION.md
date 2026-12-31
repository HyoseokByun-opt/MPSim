# MPSim: verification

The [README](../README.md) shows the benchmarks in one chart; this page lists the checks, the numbers and the sources.

`5_SELF_TEST.bat` solves **190 problems with known solutions** (124 in the quick set) and compares the results with the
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
| Permeability of touching spheres, simple / body-centred / face-centred cubic, 96³ | Zick & Homsy 1982 ([doi:10.1017/S0022112082000627](https://doi.org/10.1017/S0022112082000627)) | −6 / −10 / −19 %, falling with the voxel size |
| Streamlines through random pores: mean length over the thickness | ⟨\|u\|⟩/⟨u<sub>z</sub>⟩ (Duda et al. 2011, [doi:10.1103/PhysRevE.84.036319](https://doi.org/10.1103/PhysRevE.84.036319)) | 1.179 against 1.184; 1986 of 2000 lines cross |
| Filtration in a straight tube: interception of particles 1/4 and 1/2 as wide | 19.1 and 56.2 % | 19.7 and 58.0 % |
| Filtration in a straight tube: capture by diffusion at πDL/Q = 0.01 / 0.05 / 0.2 | 10.7 / 28.4 / 60.5 % (Gormley & Kennedy 1949) | 10.7 / 27.6 / 59.1 % |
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
| Radiation between fully penetrable opaque spheres | β = 3 (−ln φ)/(4 a) | 1.20 / 1.12 / 1.07 of it at 8 / 16 / 32 voxels a diameter, 1.02 extrapolated |
| Radiation between parallel fibres | β across = 16 a ν/(3π), twice β along | 1.09 across, 1.15 along (8 voxels a diameter) |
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
| Mixing, the overlap test: 9,500 pairs of ellipsoids, capsules, polyhedra and boxes | Perram-Wertheim; distance of two segments; separating axes | the same answer for every pair |
| Mixing, one powder four ways: spheres, spheroids of c/a 0.985, capsules and superellipsoids that are nearly spheres, 50 vol% | the same number of close neighbours | 1.29 / 1.25 / 1.14 / 1.06 a particle; the walls of a film and the directions given are kept |
| Mixing, back to the full size: 106 bodies at 50 vol% made 4 % larger where they stand | every one at its size, none overlapping (56 vol%) | all 106, drawn smaller or overlapping at the start; deepest overlap 0.00 % of the diameter |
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
| Sintering, one neck: copper spheres at 800 °C with published constants | Kuczynski's seven necks (1949) | −17 to +16 %, −4 % on average |
| Sintering, a packing: dried from 35 to 60 vol%, then free or as a film | the solid's volume; a film shrinks along z only; a rate factor acts as a longer time | kept to 0.1 %; exact; within 1 % |
| Sintering with growing particles: 150 nm alumina, 1150 °C, 10 000 s | R² = R₀² + Kt; the density of the clock t / (1 + t/t<sub>g</sub>); 84.3 % measured (Wonisch et al. 2007) | grains × 2.50; 84.2 % and 84.2 % |
| Sintering with inert inclusions: 20 % alumina among copper, 1000 °C | the same density with alumina's own constants as with none; pairs of alumina do not approach | identical; 2 % of the approach of copper pairs |
| Sintering of a powder that does not hang together, free box | the density never falls | holds |
| Sintering in one run: periodic array of copper spheres, neck 0.138 of the radius | the converged conductivity of the necked lattice, 0.1212 of copper's | 0.1216 |
| Necks too small for the mesh, as contact elements of their radius (0.15 and 0.25 R) | gmsh + FEniCSx P2: 0.1249, 0.1967 | 0.1286, 0.1952 |
| Curing: rate, adiabatic rise, a published cure, the compound's strain | an ODE solver; ΔH/c_p; −0.603 % measured (Jørgensen et al. 2024); the homogenised CTE | 0.6494 vs 0.6496; 247.4 K both; −0.603 %; within 0.1 % |
| Every step of a compression kept in 3D, also for a reused structure | labels and stress of each step's whole box | passed |

**Benchmarks against the literature.** Every comparison with a published measurement or a published solution is a preset (Home → *Benchmarks against the literature*) with a tutorial in the user guide (chapter 33; the full list with every source is its appendix B.7). Each number is that of the preset run as loaded with this version.

*Predictions against published measurements*

| Preset | Quantity | Ref. | Measured | MPSim |
|---|---|---|---|---|
| Benchmark · DOE · glass spheres in epoxy at Smith's four loadings; Measured benchmark · glass spheres 40 vol% in epoxy | Young's modulus of epoxy with glass spheres, 22.5 / 30.3 / 39.6 / 49.6 vol% | [1] | 5.08 / 6.01 / 7.94 / 12.09 GPa | FEM 5.12 / 6.32 / 8.15 / 11.22 (+0.7 %, +5.1 %, +2.6 %, -7.2 %); voxel elements 5.66 / 7.14 / 9.52 / 12.85 (+11.4 %, +18.7 %, +19.9 %, +6.3 %); 48³ |
| Benchmark · particle dynamics against Boyer et al.'s measured law (friction 0.25, 50 vol%) | Shear viscosity of non-Brownian spheres / the liquid's, 40 / 50 / 55 vol% | [2] | 7.4 / 31.9 / 145.0 | friction 0.25 (default): 6.1 / 22.9 / 104.2; friction 0.5: 6.4 / 30.3 / 408.9 |
| Power-module baseplate · Al-Si7Mg + SiC 63 vol% (AlSiC) | Conductivity and expansion of SiC 63 vol% in Al-Si7Mg | [3] | 178 W/m·K, 8.21 ppm/K | 194 W/m·K (+9 %; the tetrahedral FEM, interface 1e-8 m²K/W; voxels 187), FEM 9.28 ppm/K (+13 %) |
| mmWave substrate · PTFE + fused silica 60 wt% | Permittivity of PTFE with 60 wt% silica | [5] | Dk 2.9 | Dk 3.02 (+4.3 %) |
| Package-level power inductor · epoxy + carbonyl iron 54 vol% | Permeability of a printed carbonyl-iron core | [6] | μr 7.5 | μr 8.74 (+17 %; the iron particles in contact as in a cured composite, 4.8 per particle, on the FEM - 5.30, −29 %, as drawn, kept apart by resin films; see the preset) |

Earlier versions gave the law of Boyer et al. as 5.7 / 20.7 / 103 and chose the default friction 0.25 with it; that evaluation kept only μ1 of the contact term of their eq. (8). Against the law as printed no single friction coefficient follows it over the three loadings (guide 13.3); the default is still 0.25 - fit it to a measured viscosity where there is one.

<!-- sintering and curing -->
| Preset (sintering and curing) | Quantity | Ref. | Measured | MPSim |
|---|---|---|---|---|
| Benchmark · Kuczynski: the neck of copper spheres after 16.5 h at 800 °C | Neck radius of a 45 µm copper sphere, 16.5 h at 800 °C | [S1] | 13.6 µm | 12.4 µm (−9 %); seven necks −17 to +16 % |
| Benchmark · Wilson & Shewmon: shrinkage of 145 µm copper spheres at 905 °C | Linear shrinkage of 145 µm copper spheres at 905 °C, 1 / 10 / 108 h | [S2] | 0.24 / 0.50 / 1.09 % | 0.19 / 0.54 / 1.58 % (−23 %, +8 %, +44 %) |
| Benchmark · DOE · Koh & Fortini: conductivity of sintered copper at three porosities | Conductivity of sintered copper, porosity 0.385 / 0.203 / 0.093 | [S3] | 0.234 / 0.548 / 0.828 of the solid | 0.250 / 0.590 / 0.768 (+7 %, +8 %, −7 %) |
| Benchmark · Vagnon et al.: necks and neighbours in a copper powder seen by synchrotron tomography | Neck / particle radius of a copper powder at three times, 1040–1070 °C (rate fitted to the density) | [S6] | 0.395 / 0.435 / 0.475 | 0.391 / 0.440 / 0.471 (−1 %, +1 %, −0.8 %) |
| Benchmark · DOE · Olmos et al.: copper powder with 0-30 % of alumina that does not sinter | Density after 2 h at 1000 °C over that at the start, copper with 0 / 10 / 20 / 30 % alumina (rate fitted to the first) | [S7] | 1.105 / 1.088 / 1.055 / 1.035 | 1.104 / 1.092 / 1.077 / 1.059 (−0.1 %, +0.3 %, +2 %, +2 %) |
| Benchmark · epoxy cured in an oven: temperature and strain against Jørgensen et al. 2024 | Strain of an epoxy after its cure | [S4] | −0.603 % | −0.603 % (eight cures: 7 % off on average) |

*A parameter fitted to a published measurement* (the measurement fixes an unknown, which then predicts the other properties)

| Preset | Quantity | Ref. | Measured | MPSim |
|---|---|---|---|---|
| Heat spreader · Cu + diamond 50 vol% (400 µm, interface from a measurement) | Conductivity of Cu + diamond 50 vol% | [4] | 640 W/m·K | the paper's interface conductance 36–56 MW/m²K gives 758–784 W/m·K (+18 to +22 %); 10.6 MW/m²K gives 632 (−1 %) |
| FEM · AlSiC, SiC 63 vol%: bonded contacts between the SiC | Expansion of AlSiC with bonded contacts between the SiC | [3] | 8.21 ppm/K | 9.29 / 9.20 / 8.97 / 8.83 ppm/K for a neck of 0 / 0.3 / 0.45 / 0.6: necks between spheres go part of the way (+7.6 % at 0.6) |
| Benchmark · DOE · silver ink sintered at five temperatures against Park et al. 2024 | Resistivity of a 50 nm silver ink, 30 min at 150 / 200 / 250 / 300 / 350 °C; two constants fitted at 150 and 250 °C | [S5] | 30.4 / 15.7 / 7.1 / 2.6 / 2.6 µΩ·cm | 30.6 / 13.3 / 6.8 / 2.6 / 2.3 (+1 %, −16 %, −4 %, −1 %, −13 %) |
| Benchmark · Wonisch et al.: 150 nm alumina at 1150 °C, its grains growing | Relative density of 150 nm alumina after 500 / 2500 / 10 000 s at 1150 °C | [S8] | 0.724 / 0.791 / 0.843 | 0.727 / 0.798 / 0.834 |
| Benchmark · DOE · copper paste of 100-500 nm sintered in hydrogen at 225-300 °C against Ishikawa et al. 2018 | Density of a copper paste after 60 min at 225 / 250 / 300 °C, resistivity at 300 °C | [S9] | 0.72 / 0.75 / 0.78, 4.3 µΩ·cm | 0.72 / 0.75 / 0.78, 3.8 µΩ·cm |
| Benchmark · DOE · cure of an epoxy moulding compound at 145-190 °C against Hwang & Chang 2005 | Conversion of an epoxy moulding compound after 50 s at 145 / 160 / 175 / 190 °C | [S10] | 0.31 / 0.66 / 0.88 / 0.97 | 0.30 / 0.61 / 0.86 / 0.97 |

[S1] G. C. Kuczynski, JOM 1 (1949) 169, [doi:10.1007/BF03398090](https://doi.org/10.1007/BF03398090); [S2] T. L. Wilson, P. G. Shewmon, Trans. AIME 236 (1966) 48, from [doi:10.2109/jcersj1950.86.991_130](https://doi.org/10.2109/jcersj1950.86.991_130); [S3] J. C. Y. Koh, A. Fortini, Int. J. Heat Mass Transfer 16 (1973) 2013, [doi:10.1016/0017-9310(73)90104-X](https://doi.org/10.1016/0017-9310(73)90104-X); [S4] J. K. Jørgensen et al., Polymers 16 (2024) 2435, [doi:10.3390/polym16172435](https://doi.org/10.3390/polym16172435); [S5] H. Park et al., Materials 17 (2024) 978, [doi:10.3390/ma17050978](https://doi.org/10.3390/ma17050978); [S6] A. Vagnon et al., Acta Mater. 56 (2008) 1084, [doi:10.1016/j.actamat.2007.11.008](https://doi.org/10.1016/j.actamat.2007.11.008); [S7] L. Olmos et al., Powder Technol. 190 (2009) 134, [doi:10.1016/j.powtec.2008.04.057](https://doi.org/10.1016/j.powtec.2008.04.057); [S8] A. Wonisch et al., Acta Mater. 55 (2007) 5187, [doi:10.1016/j.actamat.2007.05.038](https://doi.org/10.1016/j.actamat.2007.05.038); [S9] D. Ishikawa et al., ESTC (2018), [doi:10.1109/ESTC.2018.8546455](https://doi.org/10.1109/ESTC.2018.8546455); [S10] S.-J. Hwang, Y.-S. Chang, J. Polym. Sci. Part B 43 (2005) 2392, [doi:10.1002/polb.20540](https://doi.org/10.1002/polb.20540).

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
with the statistical method of Kanit et al. (2003). The random scatter of one realisation (95 % interval) was ±0.84 % /
±0.38 % for the conductivity of 30 vol% fillers, ±0.98 % / ±0.46 % at 50 vol%, and ±1.42 % / ±0.54 % for the Young's
modulus at 30 vol% (7× / 10×). The mean was within 1 % of that of the largest RVE from 4× onwards.

<p align="center">
  <img src="images/rve_size_study.png" alt="RVE size study" width="85%">
</p>

Every run also reports its own checks (RVE size, resolution, particle count, convergence, bounds) as passed, warning or
failed, together with the reason. Chapter 31 of the user guide explains these checks.
