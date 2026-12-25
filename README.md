<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_dark.png">
    <img src="docs/images/logo_light.png" alt="MPSim - Material Property Simulation" width="54%">
  </picture>
</p>

<h3 align="center">From a recipe to a data sheet: the effective properties of filled, sintered<br>and porous materials, computed from their microstructure</h3>

<p align="center">
  <img src="https://img.shields.io/badge/version-5.19.0-0b62c4" alt="version 5.19.0">
  <img src="https://img.shields.io/badge/python-3.11-3776ab" alt="Python 3.11">
  <img src="https://img.shields.io/badge/platform-Windows%2010%20%7C%2011%20x64-555555" alt="Windows 10 | 11 x64">
  <img src="https://img.shields.io/badge/license-MIT-2da44e" alt="MIT licence">
  <a href="https://doi.org/10.5281/zenodo.23120194"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.23120194.svg" alt="DOI 10.5281/zenodo.23120194"></a>
  <img src="https://img.shields.io/badge/self--test-187%20checks-2da44e" alt="187 self-test checks">
  <a href="#documentation"><img src="https://img.shields.io/badge/user%20guide-EN%20%7C%20KO-8250df" alt="user guide in English and Korean"></a>
</p>

<p align="center">
  <img src="docs/images/hero.webp" alt="One mould underfill computed with MPSim: its microstructure, the heat flux, the thermal stress, the electric field and the moisture inside it, with the property each of them gives" width="100%">
</p>
<p align="center"><sub>One microstructure, every property. The preset <i>MUF · from flow to the cured part</i>, computed with version 5.18.2 on a laptop:
epoxy with fused silica of 15 and 3 µm, 55 vol%, 240³ voxels.</sub></p>

<p align="center">
  <a href="https://hyoseokbyun-opt.github.io/MPSim/"><b>Website</b></a> ·
  <a href="#what-it-computes">Analyses</a> ·
  <a href="#the-solvers">Solvers</a> ·
  <a href="#how-accurate-it-is">Accuracy</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#installation">Installation</a> ·
  <a href="https://github.com/HyoseokByun-opt/MPSim/releases/latest/download/MPSim-User-Guide-EN.pdf">User guide</a> ·
  <a href="#citing">Citing</a>
</p>

---

**MPSim (Material Property Simulation)** builds the microstructure of a material in a box - fillers of any shape and size
distribution, coatings, pores, thin films - solves the governing equations inside it, and returns the properties a data
sheet lists: conductivity, stiffness, thermal expansion, permittivity, viscosity, moisture uptake and more. It targets the
materials of semiconductor packaging, devices and process equipment: moulding compounds, underfills, thermal interface
materials, conductive adhesives, sintered metals, low-k and high-k dielectrics, EMI absorbers, porous ceramics and filters.

- **One workspace in the browser,** from the recipe to the report. It runs on one PC or on a server for the local network,
  without internet access. No data leave the machine.
- **Every result can be checked.** Each run tests its own box size, resolution and convergence, and compares the value with
  the rigorous bounds. 187 problems with known solutions come with the program.
- **Fast on the computer you have.** It uses every core of the CPU, and an NVIDIA GPU where there is one, with the same
  values.

## What it computes

<p align="center">
  <img src="docs/images/banner.png" alt="Microstructure, heat flux, current density, thermal stress, viscosity, Stokes flow, pore network and moisture diffusion computed with MPSim" width="100%">
</p>

| | Analyses |
|---|---|
| **Heat and current** | Thermal and electrical conductivity with interface and contact resistances, percolation, Joule heating up to thermal runaway |
| **Electromagnetics** | Permittivity and loss, magnetic permeability, EMI shielding over frequency with a full-wave check |
| **Mechanics** | Stiffness, thermal expansion below and above T<sub>g</sub>, thermal stress and warpage of a film, tension and compression tests |
| **Process** | Sintering of a paste or a powder over a temperature profile, curing of a resin in the oven: exotherm, T<sub>g</sub>, shrinkage |
| **Rheology** | Viscosity and flow curve from particle dynamics, underfill filling time, settling, compression while the resin flows and cures |
| **Reliability** | Moisture diffusion, uptake and swelling |
| **Porous media** | Permeability, diffusion and tortuosity, filtration, acoustic absorption, radiation, porosimetry, pore network |
| **Structure** | Size distributions, grains and orientation, percolation paths, connected porosity |
| **Studies** | Design of experiments, sensitivity analysis with 25 measures, multi-objective optimisation, Bayesian calibration from measurements |

The structure is generated, read from a CT or FIB-SEM stack (TIFF), or drawn from a list of particles. The generator packs
spheres up to random close packing, and platelets, fibres, cubes and irregular grains with their exact shapes, without
overlap. [All features in detail →](docs/FEATURES.md)

### Sintering and curing

A sintered metal conducts through the necks between its particles, and their size follows from the heat it has seen. MPSim
dries a paste until its particles touch, grows the necks over the temperature profile and solves every property on the
structure that results. For a resin it follows the conversion, the heat of reaction and the glass transition through the
oven, and returns the strain of the filled compound.

<p align="center">
  <img src="docs/images/sintering.png" alt="A silver ink before, during and after sintering with the necks coloured by their size; its resistivity over the sintering temperature and the strain of an epoxy during a cure, computed and measured" width="100%">
</p>
<p align="center"><sub>Top: the preset <i>Sintering · silver ink film</i>. Bottom: two of the benchmark presets. Measured: <a href="https://doi.org/10.3390/ma17050978">Park et al. 2024</a>,
<a href="https://doi.org/10.3390/polym16172435">Jørgensen et al. 2024</a>.</sub></p>

How a neck of a given size conducts needs no fitting. How fast necks grow differs from powder to powder by a factor of 100
and more, so a paste of your own needs one measurement to set the rate. With that one number fitted to the density of a
copper powder, the necks and the neighbours that a synchrotron saw inside it follow within 1 % and 15 %
(<a href="https://doi.org/10.1016/j.actamat.2007.11.008">Vagnon et al. 2008</a>). Particles can grow meanwhile, and a phase that does not sinter holds the others back. [Both examples →](docs/EXAMPLES.md#a-silver-ink-from-the-liquid-to-the-sintered-film)

## The solvers

MPSim solves with its own implementations of open and published methods. Each is compared in the self-test with a second
code or an exact solution, and the solvers of the open-source projects stay available beside it.

| Problem | Default solver | Alternative | Compared with | NVIDIA GPU |
|---|---|---|---|:---:|
| **Conduction** (heat, current, permittivity, permeability µ<sub>r</sub>, moisture) | Periodic finite volume on the voxels, conjugate gradients with an FFT preconditioner | Finite elements on a mesh fitted to the particles; NASA PuMA | PuMA's finite volume: to 3·10⁻¹² | ● |
| **Elasticity, expansion, swelling** | Voxel finite elements with an FFT preconditioner (FANS) | Finite elements on the fitted mesh; NASA PuMA | PuMA: to 4·10⁻⁹; FEniCSx on the fitted mesh: 12 digits | ● |
| **Viscosity** | Particle dynamics: lubrication, friction, van der Waals attraction | Creeping flow on the voxels | Krieger–Dougherty; Boyer et al. 2011 | ● |
| **Permeability, diffusion in pores** | PuMA's finite elements with MPSim's multigrid | – | PuMA, converged: to 10⁻⁸ and 3·10⁻⁶ | ● |
| **EMI shielding** | Complex finite volume and transmission line, checked by a full-wave solver (FDTD) | openEMS | exact slab: to 10⁻⁴ dB; openEMS: to 0.001–0.07 dB | ● |
| **Warpage, Joule heating** | The film's heat, current and stress solved in turn | – | Timoshenko's bimetal; exact 1D solutions | ● |
| **Packing** | Energy minimisation at full size and Monte Carlo moves with exact overlaps | – | jamming densities, Farr–Groot | ● |
| **Pores and grains** | PoreSpy's and scikit-image's algorithms, compiled | – | both: equal | grains |

**Can the fast default be trusted?** Voxels draw a particle as a staircase, and between two touching particles they are too
coarse for the thin film of resin that decides how much heat passes. The finite volume and FANS therefore carry that film
below the voxel, and conductive fillers get metallic contact spots of their real size. A second, independent method checks
the result: finite elements that follow every surface exactly. On the same particles the two close in on one value from
both sides, 6 % apart here. Without the films, up to version 5.15, the voxels read two to three times too much.

Which one to take: the default for most compounds. The finite elements for stiff particles that touch in a soft resin, above
T<sub>g</sub>, and for sintered contacts. A run with sintered particles uses them by default.

<p align="center">
  <img src="docs/images/two_solvers.png" alt="Heat flux of one alumina and boron nitride compound: finite volume on the voxels and finite elements on the fitted mesh, and both conductivities against the grid" width="100%">
</p>

<p align="center">
  <img src="docs/images/speed.png" alt="Times of one solve in versions 5.16 or 5.17 and in 5.18: conductivity 7 to 3 s, stiffness 101 to 17 s, permeability 32 to 9 s, FEM conduction 39 to 17 s, full-wave EMI 37 to 4.4 minutes" width="92%">
</p>

A conduction solve needs 38 bytes per voxel and an elastic one 70: a box of 656³ voxels fits a PC with 64 GB.

<details>
<summary><b>Which solver was the default in which version</b></summary>

| Version | Conduction | Elasticity |
|---|---|---|
| up to 5.11 | finite volume, touching voxels joined | FANS, touching voxels joined |
| 5.12 – 5.14 | finite elements on the fitted mesh | finite elements on the fitted mesh (from 5.13) |
| 5.15 | finite volume; on an NVIDIA GPU through AMReX | FANS; on an NVIDIA GPU through AMReX |
| 5.16 – 5.17 | finite volume with resin films and contact spots between particles | FANS with resin films (from 5.17.3) |
| 5.18 – 5.19 | the same, every remaining analysis on all cores and on the GPU | the same |

Values of touching particles computed on the voxels up to 5.15 are too high; the later versions replace them.
</details>

## How accurate it is

Every comparison with a published measurement or solution is a preset that runs with two clicks (Home → *Benchmarks against
the literature*).

<p align="center">
  <img src="docs/images/accuracy.png" alt="Deviation of MPSim from published solutions and measurements for 27 benchmarks" width="96%">
</p>

Published solutions are met within 0.5 %, except where voxels draw a curved wall (3 to 4 %) or random particles carry the
result (viscosity, up to 20 %). Measured values lie within 30 %, most of them within 20 %: that includes what the
publications leave open, such as the interfaces, the particle shapes and the real size distribution. The shrinkage of
sintering copper spheres is met within 25 % up to 10 hours and overestimated by 44 % after 108. [All 187 checks, every benchmark and its source →](docs/VERIFICATION.md)

## Examples

<table>
<tr>
<td width="33%" valign="top"><a href="docs/EXAMPLES.md#a-mould-underfill-from-flow-to-cure"><img src="docs/images/ex_muf.png" alt="Particles of a mould underfill sheared in the resin"></a><br><b><a href="docs/EXAMPLES.md#a-mould-underfill-from-flow-to-cure">A mould underfill from flow to cure</a></b><br><sub>Viscosity, then every property of the cured part from the structure the flow left behind.</sub></td>
<td width="33%" valign="top"><a href="docs/EXAMPLES.md#joule-heating-of-an-ag-filled-adhesive-joint-up-to-thermal-runaway"><img src="docs/images/ex_joule.png" alt="Current density and Joule heat in a silver-filled joint"></a><br><b><a href="docs/EXAMPLES.md#joule-heating-of-an-ag-filled-adhesive-joint-up-to-thermal-runaway">Joule heating up to thermal runaway</a></b><br><sub>Current and temperature of a silver-filled joint, solved together.</sub></td>
<td width="33%" valign="top"><a href="docs/EXAMPLES.md#thermal-stress-and-warpage-of-a-moulded-underfill-on-a-die"><img src="docs/images/ex_warpage.png" alt="Temperature and stress through a moulded film on a die"></a><br><b><a href="docs/EXAMPLES.md#thermal-stress-and-warpage-of-a-moulded-underfill-on-a-die">Warpage of a moulded film on a die</a></b><br><sub>Heat flow, thermal stress through T<sub>g</sub>, curvature.</sub></td>
</tr>
<tr>
<td valign="top"><a href="docs/EXAMPLES.md#a-filled-resin-against-a-porous-one-in-a-closed-mould"><img src="docs/images/ex_press.png" alt="Stress in two resins at the end of a compression"></a><br><b><a href="docs/EXAMPLES.md#a-filled-resin-against-a-porous-one-in-a-closed-mould">Pressing a filled resin against a porous one</a></b><br><sub>The box is compressed while the resins flow and the pores close.</sub></td>
<td valign="top"><a href="docs/EXAMPLES.md#fine-particles-and-close-contacts"><img src="docs/images/ex_mesh.png" alt="A graded tetrahedral mesh of irregular grains and thin fibres"></a><br><b><a href="docs/EXAMPLES.md#fine-particles-and-close-contacts">Fine particles and close contacts</a></b><br><sub>A mesh that follows every surface, fine only where the particles are.</sub></td>
<td valign="top"><a href="docs/EXAMPLES.md#which-inputs-move-the-conductivity"><img src="docs/images/ex_sensitivity.png" alt="Sensitivity analysis: ranking, interactions and response map"></a><br><b><a href="docs/EXAMPLES.md#which-inputs-move-the-conductivity">Which inputs move the conductivity?</a></b><br><sub>A design of experiments, a surrogate and 25 sensitivity measures.</sub></td>
</tr>
</table>

75 presets are ready to run, from an underfill to a sintered silver die attach, a noise-suppression sheet or a filter
membrane. The user guide has a tutorial for 71 of them.

## The workspace

<p align="center">
  <img src="docs/images/screenshot.png" alt="The workspace: ribbon, command panel, 3D view and inspector" width="100%">
</p>

The ribbon follows the order of a study: material, structure, domain, simulation, calibration, DOE, sensitivity,
optimisation, results. The 3D view shows the fields on the particles, on sections or on the finite elements, live while the
solver runs. Every run writes figures for a publication, animated GIFs, the raw fields and a report in one HTML file.

## Installation

| | |
|---|---|
| **Without internet or conda** | Download `MPSim-…-offline-win64.zip` from the [latest release](https://github.com/HyoseokByun-opt/MPSim/releases/latest) (1.2 GB), unzip it to a short path such as `C:\MPSim`, run `1_INSTALL_OFFLINE.bat`, then `2_RUN_LOCAL.bat`. It holds Python, every package and the GPU solvers. Nothing outside the folder is changed; deleting the folder removes the program. |
| **From the source** | `git clone https://github.com/HyoseokByun-opt/MPSim.git C:\MPSim`, then `1_INSTALL.bat` with Miniconda or Anaconda. The repository holds no executables: for an NVIDIA GPU copy `app\bin` from the offline package. |

The browser opens the workspace. A first result takes a minute: **Home** → a preset → **Run analyses**.

| | Minimum | Recommended |
|---|---|---|
| System | Windows 10 or 11, 64-bit, 4 cores, Chrome or Edge | 16 cores or more |
| Memory | 16 GB: about 400³ voxels for conduction and elasticity | 64 GB: 656³ and beyond |
| GPU | not needed | NVIDIA, compute capability 6.0 or newer; only its driver is needed |

<details>
<summary><b>Server for the local network, command line, options</b></summary>

| File | Purpose |
|---|---|
| `2_RUN_LOCAL.bat` | This PC only; opens `http://127.0.0.1:8000` in the browser |
| `3_RUN_SERVER.bat` | Serves the local network at `http://SERVER-IP:8000`; `--token auto` adds a shared access token |
| `4_NETWORK_CHECK.bat` | Reports why other PCs cannot connect (changes nothing) |
| `5_SELF_TEST.bat` | Checks the program against known solutions (`--quick` for the short set) |
| `6_RUN_COMMANDLINE.bat` | Runs a preset without the browser, e.g. `--preset tim_aln --quality fast` |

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

After an update, reload the page with **Ctrl+F5**.
</details>

<details>
<summary><b>Memory of each solver</b></summary>

The planner estimates the memory of a run before it starts and warns instead of refusing.

| Solver | Per voxel | Example |
|---|---|---|
| Conduction, finite volume | 40 bytes | 656³: 11 GB |
| Elasticity, FANS | 75 bytes | 656³: 21 GB |
| Conduction, fitted mesh | 4.3 kB | 128³: 9 GB |
| Elasticity, fitted mesh | 10 kB | 64³: 2.7 GB, 80³: 5.0 GB |
| Stokes flow | 2.3 kB | 128³: 5 GB |
</details>

<details>
<summary><b>Common errors</b></summary>

**`WinError 206` or "filename too long" during the installation.** A few packages contain deep paths beyond Windows' limit of
260 characters. Move the folder to a short path such as `C:\MPSim`, or allow long paths (`LongPathsEnabled` = 1 under
`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem`; needs administrator rights).

**Other PCs cannot open the server.** Usually the Windows firewall blocks the port, or the network profile is *Public*.
`4_NETWORK_CHECK.bat` lists the addresses and what blocks them. Test from another PC with
`curl -m 5 http://SERVER-IP:8000/healthz`, not with ping.

**`cannot import name 'vtkCapsuleSource'`** or a PuMA import error in an environment of your own. vtk 9.7 or numpy 2 was
installed beside PuMA 3.2.2. `constraints-offline.txt` and `environment.yml` pin versions that work together. PuMA is the
conda-forge package `puma`; the PyPI project `pumapy` is another one.

**A memory warning before a run.** The estimate exceeds what the PC has: take a larger voxel or a smaller box, fewer
analyses at once, or a lower `--concurrency`.

**The page looks outdated after an update.** Reload it with Ctrl+F5.

Further cases are in appendix D of the user guide.
</details>

<details>
<summary><b>Building the offline package, project layout</b></summary>

On a PC with internet access and the tested conda environment (`environment.yml`):

```bat
conda run -p .\env python tools\build_offline.py            :: runtime, openEMS, PuMA wheel, 78 wheels
conda run -p .\env python tools\build_offline.py --no-openems
```

PuMA is packed from the conda-forge build into a standard wheel. Its compiled modules import only `python311.dll`,
`VCRUNTIME140.dll` and the Windows C runtime, so that the same files work in any CPython 3.11 on 64-bit Windows. The
versions are pinned in `requirements-offline.txt` and `constraints-offline.txt`: PuMA 3.2.2 requires numpy < 2 and
scipy 1.11, and vtk 9.5.2 is pinned together with pyvista 0.47.1.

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
                         sinter.py (drying and sintering of the particles), curing.py (cure of a resin through a part),
                         puma_backend.py (NASA PuMA), faceflow.py (the flow through the voxel faces), complex_cond.py and emi.py (EMI), fdtd.py and fullwave.py (full wave),
                         amr_fv.py (the AMReX worker: finite volume and FANS on the GPU, its checks and GPU sharing)
    morphology.py, poro.py, percolation.py, grains.py, filtration.py, acoustics.py, streamlines.py
    analytical.py        rigorous bounds and mean-field models
    doe.py, optimise.py, calibrate.py, links.py        studies, surrogate models, calibration, linked inputs
    sensitivity.py       sensitivity analysis of a study: 25 measures, interactions, consensus
    visual.py, tetview.py, report.py   viewer data (voxels, surfaces, finite elements), figures, HTML report
    pipeline.py          one run end to end
    data/                materials.json (73 materials), presets.json (75 presets)
  bin/                   the AMReX workers (GPU and CPU) and the runtime libraries they load (offline package only)
  web/                   Flask server, job queue, workspace UI (vtk.js)
  run_web.py, run_cli.py, selftest.py
amr/                     the AMReX worker's source (C++: adaptive finite volume, FANS), its build and install scripts
docs/                    features, examples, verification and their images (the user guides are attached to the releases)
tools/                   build_offline.py, check_imports.py, make_download.py
runtime/, wheels/        Python runtime, openEMS and wheels (offline package only, not in the repository)
workspace/               results, kept across restarts (created at the first start)
```
</details>

## Documentation

The user guide explains, for every analysis, how the property is measured in the laboratory, how MPSim computes it, how to
read the numbers and the pictures, and what is assumed.

| | |
|---|---|
| English, 384 pages | [MPSim-User-Guide-EN.pdf](https://github.com/HyoseokByun-opt/MPSim/releases/latest/download/MPSim-User-Guide-EN.pdf) |
| Korean, 360 pages | [MPSim-User-Guide-KO.pdf](https://github.com/HyoseokByun-opt/MPSim/releases/latest/download/MPSim-User-Guide-KO.pdf) |
| Details on GitHub | [Features](docs/FEATURES.md) · [Examples](docs/EXAMPLES.md) · [Verification](docs/VERIFICATION.md) · [Release notes](https://github.com/HyoseokByun-opt/MPSim/releases) |

## Citing

Published work that uses MPSim should cite the software (GitHub shows the citation under **Cite this repository**,
from [CITATION.cff](CITATION.cff)):

> H. Byun, *MPSim: Material Property Simulation*, version 5.19.0, Zenodo (2026). https://doi.org/10.5281/zenodo.23120194

The DOI 10.5281/zenodo.23120194 always resolves to the latest version; each release also has its own DOI on Zenodo.

<details>
<summary><b>The methods and solvers behind the results should be cited as well</b></summary>

- J. C. Ferguson, F. Panerai, A. Borner, N. N. Mansour, "PuMA: the Porous Microstructure Analysis software",
  *SoftwareX* 7, 81–87 (2018).
- J. C. Ferguson, F. Semeraro, J. M. Thornton, F. Panerai, A. Borner, N. N. Mansour, "Update 3.0 to PuMA: the Porous
  Microstructure Analysis software", *SoftwareX* 15, 100775 (2021).
- M. Leuschner, F. Fritzen, "Fourier-Accelerated Nodal Solvers (FANS) for homogenization problems", *Computational
  Mechanics* 62(3), 359–392 (2018), [doi:10.1007/s00466-017-1501-5](https://doi.org/10.1007/s00466-017-1501-5).
- W. Zhang et al., "AMReX: a framework for block-structured adaptive mesh refinement", *Journal of Open Source Software*
  4(37), 1370 (2019), [doi:10.21105/joss.01370](https://doi.org/10.21105/joss.01370) (solves on an NVIDIA GPU).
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

</details>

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
| NASA PuMA 3.2.2 | NASA Open Source Agreement 1.3 (licence included in the wheel) | Stokes flow, tortuosity and ray casting; finite elements as an alternative |
| AMReX | BSD-3-Clause | The GPU worker: finite volume and FANS (offline package) |
| openEMS v0.37.0-rc3 | GPL-3.0 (CSXCAD LGPL-3.0), run as a separate program; source at [thliebig/openEMS-Project](https://github.com/thliebig/openEMS-Project) | EMI full-wave check on request |
| PoreSpy, OpenPNM | MIT | Morphology, porosimetry, pore network |
| Taichi | Apache-2.0 | Particle dynamics, packing, multigrid and full-wave solves on a GPU |
| scikit-rf | BSD-3-Clause | EMI transmission line |
| VTK / PyVista | BSD-3-Clause / MIT | Surfaces, figures |
| vtk.js | BSD-3-Clause | 3D view in the browser |
| gifenc | MIT | Animated GIFs of the views, in the browser |
| NumPy, SciPy, numba, scikit-image, scikit-learn, pandas, Flask, psutil, tifffile, pyamg | BSD or MIT | Numerics, server |
| Matplotlib | Matplotlib licence (PSF-based) | Figures |
| Python 3.11.9 | PSF License | Runtime |

