/* MPSim (Material Property Simulation) - browser front-end.

   The browser holds only the form. Everything that decides a number - the
   validation, the RVE plan, the solves - happens on the server, so this file
   never re-implements engine logic; it requests /api/plan whenever the form
   changes and displays the response.

   Layout: ribbon tabs select a command panel on the left; the centre holds
   the 3D/2D viewport, the Result Viewer and the report; the right inspector
   holds display settings and the run list; the dock shows the console,
   solver convergence and the RVE checks. */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const CH = window.MPSCharts;
  const fmt = (v) => CH.fmt(v);
  const clone = (o) => JSON.parse(JSON.stringify(o));
  const V = window.MPSViewer;
  const I = window.ICON;

  /* ================================================================ catalogues */
  const PROPS = [
    ["k", "Thermal conductivity", "W/m·K"], ["sigma", "Electrical conductivity", "S/m"], ["eps_r", "Relative permittivity", "-"], ["tan_d", "Loss tangent", "-"],
    ["mu_r", "Relative permeability", "-"], ["E", "Young's modulus", "GPa"], ["nu", "Poisson's ratio", "-"], ["alpha", "CTE", "ppm/K"],
    ["rho", "Density", "g/cm³"], ["cp", "Specific heat", "J/kg·K"],
  ];
  // optional: used by the moisture analysis and the above-Tg elasticity; empty = not set
  const OPT_PROPS = [
    ["D_w", "Moisture diffusivity", "m²/s"], ["c_sat", "Saturated moisture uptake", "wt%"], ["cme", "Moisture expansion CME", "1/mass fr."],
    ["tg", "Glass transition Tg", "°C"], ["E_r", "Young's modulus above Tg", "GPa"], ["alpha2", "CTE above Tg", "ppm/K"],
  ];
  // electro-thermal coupling: sigma(T) = sigma / (1 + TCR (T - 20 C))
  const TCR_PROPS = [["tcr", "Temperature coefficient of resistivity", "1/K"]];
  // cure of a resin (the compression with cure): Kamal-Sourour kinetics and
  // the Castro-Macosko viscosity rise to the gel point
  const CURE_PROPS = [
    ["cure_E1", "Activation energy E₁", "kJ/mol"], ["cure_logA1", "log₁₀ A₁ (A₁ in 1/s)", "-"], ["cure_E2", "Activation energy E₂ (autocatalytic)", "kJ/mol"],
    ["cure_logA2", "log₁₀ A₂ (A₂ in 1/s)", "-"], ["cure_m", "Autocatalytic order m", "-"], ["cure_n", "Reaction order n", "-"],
    ["cure_dH", "Heat of reaction (per gram of resin)", "J/g"], ["gel_alpha", "Conversion at the gel point α_g", "-"],
    ["cm_A", "Castro–Macosko exponent A", "-"], ["cm_B", "Castro–Macosko exponent B", "-"], ["visc_Ea", "Activation energy of the uncured viscosity", "kJ/mol"],
  ];
  // the cure analysis: diffusion control, Tg over the conversion, shrinkage
  const CURE2_PROPS = [
    ["cure_C", "Diffusion control C (0: none)", "-"], ["cure_XcT", "Critical conversion per kelvin", "1/K"], ["cure_Xc0", "Critical conversion at 0 K", "-"],
    ["cure_tg0", "Tg of the uncured resin", "°C"], ["cure_lambda", "DiBenedetto's parameter λ", "-"], ["cure_shrink", "Volume shrinkage, liquid to cured", "%"],
    ["cure_X_load", "Conversion at which the resin carries load", "-"], ["cure_shrink_set", "Volume shrinkage after that", "%"], ["alpha2_gel", "CTE above Tg when it first carries load", "ppm/K"],
  ];
  // sintering of the particles (the arrangement after sintering): D = D0 exp(-Q / RT), delta the thickness of the layer
  const SINT_PROPS = [
    ["sint_dDs", "Surface diffusion δD₀", "m³/s"], ["sint_Qs", "Surface diffusion Q", "kJ/mol"], ["sint_dDb", "Grain-boundary diffusion δD₀", "m³/s"], ["sint_Qb", "Grain-boundary diffusion Q", "kJ/mol"],
    ["sint_Dv", "Lattice diffusion D₀", "m²/s"], ["sint_Qv", "Lattice diffusion Q", "kJ/mol"], ["sint_gamma", "Surface energy", "J/m²"], ["sint_omega", "Volume of an atom", "10⁻²⁹ m³"], ["sint_psi", "Dihedral angle", "°"],
    ["sint_Kg", "Particle growth K₀ (R² = R₀² + K t)", "m²/s"], ["sint_Qg", "Particle growth Q", "kJ/mol"],
  ];
  const CURE_NEEDED = ["cure_E1", "cure_logA1", "cure_E2", "cure_logA2", "cure_m", "cure_n", "gel_alpha", "cm_A", "cm_B"];
  const hasCure = (p) => !!p && CURE_NEEDED.every((k) => p[k] !== undefined && p[k] !== null && p[k] !== "");
  const OPT_ALL = OPT_PROPS.concat(TCR_PROPS, CURE_PROPS, CURE2_PROPS, SINT_PROPS);
  // anisotropic thermal conductivity: along the particle's own axes (the box axes for the matrix)
  const ANISO_PROPS = [["k_x", "k along x", "W/m·K"], ["k_y", "k along y", "W/m·K"], ["k_z", "k along z", "W/m·K"]];
  const isAniso = (p) => !!p && ANISO_PROPS.some(([k]) => p[k] !== undefined && p[k] !== null && p[k] !== "");
  const kText = (p) => isAniso(p) ? ANISO_PROPS.map(([k]) => fmt(p[k] ?? p.k)).join("/") : fmt(p.k);
  const SHAPES = {
    sphere: { label: "Sphere", icon: "sphere", hint: "Spherical particle." },
    spheroid: { label: "Spheroid", icon: "spheroid", hint: "Ellipsoid with the axes 2a = d (x), 2b (y) and 2c (z, the axis the orientation aligns): c/a above 1 needle-like, below 1 platelet-like; b/a = 1 is a spheroid of revolution, any other value a triaxial ellipsoid." },
    cylinder: { label: "Cylinder", icon: "cylinder", hint: "Rod or fibre; a length below the diameter gives a disc." },
    spherocylinder: { label: "Capsule", icon: "spherocylinder", hint: "Rod or fibre with hemispherical ends; the total length is not smaller than the diameter." },
    cube: { label: "Cube", icon: "shape_cube", hint: "Cube with edge length d (cubic fillers, crystals). Orientation applies to its edges." },
    cuboid: { label: "Cuboid", icon: "cuboid", hint: "Box with three edge lengths (bricks, flakes with square edges, rectangular platelets)." },
    superellipsoid: { label: "Rounded box", icon: "superellipsoid", hint: "Superellipsoid |x/a|ⁿ+|y/b|ⁿ+|z/c|ⁿ ≤ 1: n = 2 is an ellipsoid, larger n a box with rounded edges (the 'meta-particle' of discrete-element codes)." },
    polyhedron: { label: "Polyhedron", icon: "polyhedron", hint: "Convex polyhedron: a regular solid, or irregular grains (crushed particles) drawn from a set of random convex shapes. d is the circumscribed diameter." },
    network: { label: "Network", icon: "network", hint: "Bicontinuous random structure of any material: open porosity when the material is a gas, a sintered skeleton or foam solid when it is solid. The size is the characteristic ligament width." },
  };
  const PARTICLE_SHAPES = ["sphere", "spheroid", "cylinder", "spherocylinder", "cube", "cuboid", "superellipsoid", "polyhedron"];
  const POLY_KINDS = { tetrahedron: "Tetrahedron", octahedron: "Octahedron", dodecahedron: "Dodecahedron", icosahedron: "Icosahedron", irregular: "Irregular grains" };
  const AN = {
    thermal: { title: "Thermal conductivity", icon: "thermal", color: "var(--c-thermal)", solver: "Finite elements on a tetrahedral mesh fitted to the particles, with the contacts between particles (default) · periodic finite volume or NASA PuMA FE on request", out: "k tensor · diffusivity · area-specific resistance · temperature and heat-flux fields" },
    electrical: { title: "Electrical conductivity", icon: "electrical", color: "var(--c-electrical)", solver: "Finite elements on a tetrahedral mesh fitted to the particles, with the contacts of a cured composite (default) · periodic finite volume or NASA PuMA FE on request", out: "σ tensor · percolation · sheet resistance · current-density field" },
    dielectric: { title: "Permittivity and loss", icon: "dielectric", color: "var(--c-diel)", solver: "Finite elements on a tetrahedral mesh fitted to the particles (default) · periodic finite volume or NASA PuMA FE on request", out: "Dk tensor · Df · capacitance · local field enhancement" },
    magnetic: { title: "Magnetic permeability", icon: "magnetic", color: "var(--c-mag)", solver: "Finite elements on a tetrahedral mesh fitted to the particles, with the contacts between particles (default) · periodic finite volume or NASA PuMA FE on request", out: "μr tensor · field enhancement" },
    emi: { title: "EMI shielding", icon: "emi", color: "var(--c-mag)", solver: "PuMA σ, ε, μ → scikit-rf", out: "SE(f) with reflection, absorption and multiple-reflection terms" },
    cte: { title: "Elasticity and CTE", icon: "cte", color: "var(--c-mech)", solver: "Body-fitted tetrahedral FEM with the contacts between particles (default) · voxel FE with an FFT preconditioner (FANS) on request · 6 strains + ΔT", out: "C and S matrices · E, G, ν · α tensor · thermal stress fields" },
    mechtest: { title: "Mechanical test", icon: "cte", color: "var(--c-mech)", solver: "Testing-machine load on the effective stiffness · one solve for the stress fields with the elasticity's method (FANS by default)", out: "Force–displacement line · apparent modulus and Poisson's ratio · von Mises, axial stress and strain fields · load at the matrix strength" },
    thermomech: { title: "Thermal stress and warpage", short: "Thermal stress, warpage", icon: "cte", color: "var(--c-thermal)", solver: "Film heat flow (FV with interface resistances) → per-voxel thermal strain, α1/α2 and E by the local temperature (FANS eigenstrain) → laminate release", out: "Temperature field · curvature and warpage · stress profile through the film · von Mises, principal and peeling stress fields · substrate stress", film: true },
    joule: { title: "Joule heating", icon: "electrical", color: "var(--c-electrical)", solver: "Film potential (FV, σ at each voxel's temperature) ⇄ Joule heat ⇄ temperature (FV), repeated to 1 mK at every step", out: "I–V line · peak and sink temperature per step · thermal runaway · temperature, heat, current-density and potential fields", film: true },
    via: { title: "Through via", short: "Through via", icon: "electrical", color: "var(--c-electrical)", solver: "The fill's σ from the electrical solve (z) · Bessel solution of the plated wall around the fill · multipole cross-section · transmission line in slices · optional thermal stress: axisymmetric FEM (9-node quadrilaterals)", out: "DC resistance per via · share through the fill · R(f), L(f) · Z0 · S21, S11 up to 40 GHz · wall-thickness sweep · substrate and wall stress (optional)" },
    permeability: { title: "Permeability", icon: "permeability", color: "var(--c-flow)", solver: "NASA PuMA · Stokes finite elements", out: "K tensor · flow resistivity · Kozeny constant · velocity field", pores: true },
    moisture: { title: "Moisture uptake and swelling", short: "Moisture and swelling", icon: "tortuosity", color: "var(--c-flow)", solver: "Periodic FV on the activity c/c_sat (permeability D·c_sat) · swelling eigenstrain with the elasticity's method (FANS by default)", out: "Effective moisture diffusivity · saturated uptake · uptake curve of the part · hygroscopic swelling and CME" },
    cure: { title: "Curing", icon: "thermal", color: "var(--c-thermal)", solver: "Kamal–Sourour kinetics with diffusion control ⇄ heat through the part · DiBenedetto's Tg · chemical and thermal strain · elastic solves of the RVE for the compound", out: "Conversion, temperature and Tg over time · exotherm · gel and vitrification · strain of the resin and of the filled compound" },
    viscosity: { title: "Viscosity and flowability", icon: "permeability", color: "var(--c-flow)", solver: "Voxel FE creeping flow (B-bar, FFT-preconditioned CG) · particle dynamics of the fillers (lubrication, contacts, friction, van der Waals; CPU or CUDA GPU) · Krieger–Dougherty with the jammed packing fraction", out: "Relative viscosity · flow curve of the compound · maximum packing fraction · underfill filling time · settling" },
    filtration: { title: "Filtration efficiency", icon: "pores", color: "var(--c-flow)", solver: "Particle tracking in the PuMA Stokes field", out: "Efficiency per particle size · most penetrating size · pressure drop · quality factor", pores: true },
    tortuosity: { title: "Diffusion", icon: "tortuosity", color: "var(--c-diff)", solver: "NASA PuMA · continuum tortuosity", out: "τ · D_eff/D₀ · formation factor · Knudsen diffusion", pores: true },
    acoustics: { title: "Acoustic absorption", icon: "acoustics", color: "var(--c-ac)", solver: "JCA model from PuMA flow and diffusion fields", out: "φ, σ, α∞, Λ, Λ' · absorption coefficient · NRC", pores: true },
    radiation: { title: "Radiation", icon: "radiation", color: "var(--c-rad)", solver: "NASA PuMA · ray casting", out: "Extinction coefficient · Rosseland radiative conductivity", pores: true },
    morphology: { title: "Porosity and sizes", icon: "morphology", color: "var(--c-struct)", solver: "PoreSpy · NASA PuMA", out: "Size distributions · specific surface · chords · mean intercept length · connectivity" },
    percolation: { title: "Percolation path", icon: "tortuosity", color: "var(--c-struct)", solver: "connected clusters · geodesic shortest paths", out: "Spanning, dead-end and isolated fractions · geodesic tortuosity · path fields in 3D" },
    porosimetry: { title: "Porosimetry", icon: "porosimetry", color: "var(--c-struct)", solver: "PoreSpy morphological drainage", out: "Intrusion curve · pore-entry sizes · largest through-pore · bubble point", pores: true },
    pore_network: { title: "Pore network", icon: "pore_network", color: "var(--c-struct)", solver: "PoreSpy SNOW2", out: "Pores and throats · coordination number · size distributions", pores: true },
    grains: { title: "Grain analysis", icon: "grains", color: "var(--c-struct)", solver: "Particle list · PoreSpy · PuMA", out: "Size, sphericity, orientation tensor, spacing, clusters, matrix ligament", particles: true },
  };
  // short names for the run list
  const SHORT_AN = { thermal: "Thermal", electrical: "Electrical", dielectric: "Dielectric", magnetic: "Magnetic", emi: "EMI",
    cte: "Elastic/CTE", mechtest: "Mech. test", permeability: "Permeability", filtration: "Filtration", tortuosity: "Diffusion", acoustics: "Acoustics",
    radiation: "Radiation", morphology: "Pore sizes", percolation: "Percolation", porosimetry: "Porosimetry",
    pore_network: "Pore network", grains: "Grains", viscosity: "Viscosity", moisture: "Moisture", thermomech: "Warpage", joule: "Joule", via: "Via", cure: "Cure" };
  const ST = { pass: "Passed", warn: "Warning", fail: "Failed", info: "Not applicable" };
  const STATE = { queued: "Queued", running: "Running", done: "Completed", failed: "Failed", stopped: "Stopped" };
  const QUALITY_HINT = {
    fast: "6 voxels across the smallest feature (10 across a particle where particles touch), RVE ≥ 4 × the largest particle, ≥ 20 particles. Suitable for trend screening.",
    standard: "10 voxels across the smallest feature (20 across a particle where particles touch), RVE ≥ 7 × the largest particle, ≥ 50 particles. Suitable for routine analysis.",
    accurate: "14 voxels across the smallest feature (30 across a particle where particles touch), RVE ≥ 10 × the largest particle, ≥ 100 particles. Suitable for reporting; add realisations (2–3) for a confidence interval.",
  };
  const BACKEND = { puma: "NASA PuMA FE + periodic FV", puma_fv: "NASA PuMA FV", builtin: "built-in verification solver" };
  // the methods a run actually used, from its own analyses and options (the
  // conduction default is the built-in periodic FV, thermal conductivity and elasticity the FEM; PuMA
  // solves flow and diffusion, and conduction or elasticity when chosen)
  function runMethods(r) {
    const sp = r.spec || {}, o = sp.options || {}, an = new Set(sp.analyses || []), out = [];
    let puma = false;
    if (an.has("thermal")) {
      // the thermal conductivity has its own method (body-fitted tetrahedral FEM by default from 5.12.0)
      // (a run made before 5.12.0 has no thermal_method: it followed cond_method, the periodic FV by default)
      const tm = o.thermal_method || (o.cond_method === "tet" ? "tet" : o.cond_method === "fe" ? "fe" : "fv");
      out.push("thermal conductivity " + ({ tet: "body-fitted tetrahedral FE", fv: o.fv_solver === "amrex" ? "periodic FV on AMReX's grid" : "periodic FV", fe: "NASA PuMA FE" }[tm] || tm));
    }
    if (["electrical", "dielectric", "magnetic", "emi", "moisture"].some((k) => an.has(k))) {
      if (r.backend === "puma_fv") { out.push("conduction NASA PuMA FV"); puma = true; }
      else if (o.cond_method === "fe" && r.backend !== "builtin") { out.push("conduction NASA PuMA FE"); puma = true; }
      else if ((o.cond_method || "fv") === "tet") out.push("conduction body-fitted tetrahedral FE, contacts between particles " + (o.particle_contacts === "touching" ? "as drawn" : o.particle_contacts === "auto" ? "Auto (Z = Zmax φ/φm)" : o.particle_contacts ? `${o.particle_contacts} per particle` : "by the structure"));
      else out.push("conduction built-in periodic FV");
    }
    if (["cte", "mechtest"].some((k) => an.has(k))) {
      const em = o.elastic_method || "fans";
      out.push("elasticity " + ({ fans: "FANS", puma: "NASA PuMA FE", fft: "FFT (Moulinec–Suquet)", tet: "body-fitted tetrahedral FE" }[em] || em));
      if (em === "puma") puma = true;
    }
    if (["permeability", "filtration", "acoustics"].some((k) => an.has(k))) { out.push("flow NASA PuMA Stokes FE"); puma = true; }
    if (an.has("tortuosity")) { out.push("diffusion NASA PuMA FV"); puma = true; }
    if (an.has("radiation")) { out.push("rays NASA PuMA"); puma = true; }
    if (an.has("viscosity")) out.push("viscosity particle dynamics" + (r.dem_direct ? "" : " and FANS"));
    if (an.has("thermomech")) out.push("thermal stress: film FV heat → FANS eigenstrain → laminate");
    if (an.has("joule")) out.push("Joule heating: film FV potential ⇄ FV heat");
    if (an.has("via")) out.push("through via: Bessel wall + multipole line" + (((state.form.options.via || {}).stress || {}).on ? " + axisymmetric FEM of the thermal stress" : ""));
    return { text: out.join(" · ") || (BACKEND[r.backend] || ""), puma };
  }
  const backendTxt = (r) => runMethods(r).text + (r.plan && r.plan.film ? " · thin film" : "");
  // Default region colours, as mpsim/visual.py region_colors: the matrix light
  // grey; a filler its material's colour where it has one (metals, carbons,
  // SiC, ferrites), otherwise the next vivid colour of the jet scale; a colour
  // too close to one already given yields to the next vivid one.
  const MATRIX_COLOR = "#d9dde3", VOID_COLOR = "#7fd3f7";
  // further matrices (matrix regions), as visual.MATRIX_REGION_COLORS
  const MATRIX_REGION_COLORS = ["#a9b8cc", "#e2cfa8", "#bcd5b8", "#d6bcd2"];
  const matrixRegionColor = (k, voidm) => (voidm ? VOID_COLOR : MATRIX_REGION_COLORS[k % MATRIX_REGION_COLORS.length]);
  const VIVID = ["#1e50ff", "#ff3a1c", "#14c2e6", "#ffa600", "#20c75a", "#a23cff", "#ff3a9c", "#00a99d", "#ffd400", "#6f5cff"];
  const PHASE_COLORS = [MATRIX_COLOR, ...VIVID];
  function colorsAlike(a, b, tol = 90) {
    const h = (c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16));
    const [ra, ga, ba] = h(a), [rb, gb, bb] = h(b), rm = 0.5 * (ra + rb);
    return Math.sqrt((2 + rm / 256) * (ra - rb) ** 2 + 4 * (ga - gb) ** 2 + (2 + (255 - rm) / 256) * (ba - bb) ** 2) < tol;
  }
  // regions: [{kind: "matrix" | "core" | "shell" | "interphase", material_id, void}]
  function regionColors(regions) {
    // two passes: material colours first, so copper stays copper whatever its place;
    // a vivid colour then keeps a wider distance from those (copper and the vivid
    // red-orange pass the plain test but read alike) - the same as visual.region_colors
    const out = regions.map((r) => r.kind === "matrix" ? (r.region !== undefined && r.region !== null ? matrixRegionColor(r.region, r.void) : r.void ? VOID_COLOR : MATRIX_COLOR)
      : r.kind === "interphase" ? "#9a9a9a" : r.void ? VOID_COLOR : null);
    const own = [];
    regions.forEach((r, i) => {
      const c = (mat(r.material_id) || {}).color;
      if (out[i] === null && c && !out.some((u) => u && colorsAlike(c, u, 120))) { out[i] = c; own.push(c); }
    });
    const taken = (c) => out.some((u) => u && colorsAlike(c, u)) || own.some((u) => colorsAlike(c, u, 180));
    let vi = 0;
    regions.forEach((r, i) => {
      if (out[i] !== null) return;
      let c;
      for (let k = 0; k < VIVID.length; k++) { c = VIVID[vi++ % VIVID.length]; if (!taken(c)) break; }
      out[i] = c;
    });
    return out;
  }
  const TABS = {
    home: ["home", "Home", "Presets and the analysis workflow"],
    ai: ["ai", "AI", "A request in words: what to analyse, with which materials (AIMPSim)"],
    material: ["matrix", "Material", "Matrix material and properties"],
    structure: ["cube", "Structure", "Fillers, fibres, pores and their geometry"],
    domain: ["auto", "Domain", "Voxel size, RVE size and the criteria behind them"],
    analysis: ["morphology", "Structure analysis", "Image-based analyses of the generated structure"],
    simulation: ["solver", "Simulation", "Effective properties from full-field solves"],
    calibration: ["calibrate", "Calibration", "Unknown material values from measurements"],
    doe: ["preset", "DOE", "Parameter studies: ranges, queued runs, collected results"],
    sensitivity: ["sensitivity", "Sensitivity Analysis", "Which inputs move a response, alone and together: statistics and machine learning on a DOE study"],
    optimization: ["optimize", "Optimization", "A surrogate model and the optimum"],
    results: ["table", "Results", "Runs, downloads and figures"],
  };

  const state = {
    lib: null, byId: {}, custom: {}, presets: [], form: null, plan: null, planErrors: [], wf: null, case: null,
    jobs: [], active: null, seq: 0, history: {}, partial: {}, activeState: null, activePreview: false,
    result: null, resultJob: null, health: null, viewerJob: null, viewerSig: "", szView: {},
    tab: "home", center: "vis", rtab: "display", dtab: "console", sel: 0,
    doeCat: [], doeList: [], doeId: null, doeData: null,
    doe: { name: "", design: "full", samples: 12, seed: 1, parameters: [], edge: "fixed" },
    // any input or response on either axis, a third on the colour, a fourth on
    // the size - the way a design study is actually interrogated
    scatter: { x: "", y: "", c: "", s: "" },
    opt: {
      studyId: null, response: "", goal: "max", target: null, data: null, busy: false,
      // building a trustworthy model and using it are two different jobs, so
      // they are two steps rather than one button
      stage: "model",
      options: { kernel: "matern52", noise: "", restarts: 4 },
      multi: { responses: [], goals: {}, pop: 64, generations: 60, data: null, busy: false },
    },
    // the Sensitivity Analysis tab (5.11.0): one response of a DOE study through every method
    sa: { response: "", inputs: null, realised: true, view: "summary", data: null, busy: false, overview: null, ovBusy: false,
          cmap: "jet", options: { bootstrap: 600, sobol_n: 2048, permutations: 299, seed: 0, surrogate: "auto", explainer: "auto" } },
    settings: null,
    openDoe: {},
  };

  /* ================================================================ utils */
  async function api(method, url, body) {
    const r = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
    const ct = r.headers.get("content-type") || "";
    const data = ct.includes("json") ? await r.json() : await r.text();
    if (!r.ok) {
      const msg = (data && data.errors && data.errors.join("\n")) || (data && data.error) || r.statusText;
      throw Object.assign(new Error(msg), { data, status: r.status });
    }
    return data;
  }
  let toastTimer = null;
  function toast(msg, ms = 3800) {
    const t = $("#toast");
    t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), ms);
  }
  function getPath(o, p) { return p.split(".").reduce((a, k) => (a == null ? undefined : a[k]), o); }
  function setPath(o, p, v) {
    const ks = p.split(".");
    let a = o;
    for (let i = 0; i < ks.length - 1; i++) { if (a[ks[i]] == null) a[ks[i]] = /^\d+$/.test(ks[i + 1]) ? [] : {}; a = a[ks[i]]; }
    a[ks[ks.length - 1]] = v;
  }
  function deepMerge(base, over) {
    if (over === undefined) return base;
    if (Array.isArray(over) || typeof over !== "object" || over === null) return over;
    const out = Array.isArray(base) ? [] : { ...(base || {}) };
    for (const [k, v] of Object.entries(over)) out[k] = typeof v === "object" && v !== null && !Array.isArray(v) ? deepMerge(base ? base[k] : undefined, v) : v;
    return out;
  }
  function download(name, blob) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }
  const pill = (st) => `<span class="pill ${st}">${ST[st] || st}</span>`;
  function secs(s) { if (!s) return "0 s"; if (s < 90) return `${s.toFixed(0)} s`; if (s < 5400) return `${(s / 60).toFixed(1)} min`; return `${(s / 3600).toFixed(1)} h`; }
  const u = (unit) => ({ nm: "nm", um: "µm", mm: "mm" }[unit] || "µm");
  function tbl(head, rows, cls = "") {
    // a value cell is a figure (monospace, on one line) unless it carries a
    // sentence: then it wraps in the text font, so that a narrow column
    // neither clips it nor squeezes the quantity beside it
    const cell = (c, i) => {
      if (!i) return `<td>${c ?? "—"}</td>`;
      const text = typeof c === "string" && c.replace(/<[^>]+>/g, "").length > 26;
      return `<td class="${text ? "nt" : "n"}">${c ?? "—"}</td>`;
    };
    return `<div class="tablewrap"><table class="grid ${cls}"><tr>${head.map((h, i) => `<th class="${i ? "n" : ""}">${h}</th>`).join("")}</tr>` +
      rows.map((r) => `<tr class="${r._cls || ""}">${r.map(cell).join("")}</tr>`).join("") + "</table></div>";
  }
  const kv = (rows) => tbl(["Quantity", "Value"], rows.filter((r) => r), "kv");
  const unitTxt = (u) => (u && u !== "-" ? u : "");
  const withUnit = (v, unit) => (v === null || v === undefined || (typeof v === "number" && !isFinite(v)) ? "—" : `${fmt(v)}${unit ? " " + unit : ""}`);

  /* ================================================================ materials and form */
  function mat(id) { return state.custom[id] || state.byId[id] || null; }
  function loadCustom() { try { state.custom = JSON.parse(localStorage.getItem("mpsim.custom") || "{}"); } catch (e) { state.custom = {}; } }
  function saveCustom() { try { localStorage.setItem("mpsim.custom", JSON.stringify(state.custom)); } catch (e) { } }
  /* The material library: the built-in entries, edits of them (kept under the
     same id in this browser) and materials the user adds. The Material tab
     edits it; the Structure tab assigns a library material to the matrix and
     to every phase, and a library edit reaches every use in the open case. */
  const isOverride = (id) => !!(state.byId[id] && state.custom[id]);
  const isUserMat = (id) => !state.byId[id] && !!state.custom[id];
  function allMaterials() {
    return state.lib.materials.map((m) => mat(m.id)).concat(Object.values(state.custom).filter((m) => !state.byId[m.id]));
  }
  function groupOf(m) { return state.byId[m.id] ? state.byId[m.id].group : (m.group || "custom"); }
  function groupLabel(g) { const x = state.lib.groups.find((q) => q.id === g); return x ? x.label : "User materials"; }
  function materialOptions(sel) {
    let h = "";
    const all = allMaterials();
    for (const g of state.lib.groups.map((x) => x.id).concat(["custom"])) {
      const ms = all.filter((m) => groupOf(m) === g);
      if (!ms.length) continue;
      h += `<optgroup label="${esc(groupLabel(g))}">` + ms.map((m) => `<option value="${m.id}" ${m.id === sel ? "selected" : ""}>${esc(m.name)}${isOverride(m.id) ? " (edited)" : ""}</option>`).join("") + "</optgroup>";
    }
    return h;
  }
  function usesOf(id) {
    const f = state.form, out = [];
    if (f.matrix.material_id === id) out.push({ path: "matrix", label: "Matrix" });
    f.phases.forEach((p, i) => {
      if (p.material_id === id) out.push({ path: `phases.${i}`, label: p.name });
      if (p.shell && p.shell.enabled && p.shell.material_id === id) out.push({ path: `phases.${i}.shell`, label: `${p.name} (shell)` });
    });
    return out;
  }
  const differs = (entry) => { const m = mat(entry.material_id); return !!m && PROPS.some(([k]) => Number(entry.props[k]) !== Number(m.props[k])); };
  function libChanged(id) {
    const m = mat(id);
    if (!m) return 0;
    const uses = usesOf(id);
    uses.forEach((x) => { getPath(state.form, x.path).props = clone(m.props); });
    saveCustom();
    if (uses.length) { saveForm(); schedulePlan(); }
    return uses.length;
  }
  function matEntry(id) { const m = mat(id); return { material_id: id, name: m.name, props: clone(m.props) }; }
  function phaseEntry(id, shape) {
    const m = mat(id);
    return {
      material_id: id, name: m.name, props: clone(m.props), shape,
      size: { d: shape === "network" ? 2 : 10, aspect: 0.2, aspect_y: 1, length: 60, ly: 6, lz: 3, n: 4,
              poly: "icosahedron", n_vertices: 14, variants: 8, unit: "um" },
      dist: { type: "mono", cv: 0.25 }, dists: {}, size_basis: "shape", fraction: { value: 20, basis: "vol" },
      orientation: { mode: "iso", spread_deg: 0 }, overlap: false, gap_frac: 0,
      shell: { enabled: false, thickness: 0.5, material_id: "sio2", name: "shell", props: clone(mat("sio2").props) },
      r_int: 0, r_contact: 0, section: { mode: "whole", axis: "z", from: 0, to: 50 },
    };
  }
  // the defaults a form was made with: 55 = z only, the resolution check and
  // the RVE enlargement only when ticked, particles touching (version 5.5)
  const FORM_DEFAULTS = 55;
  function defaultForm() {
    return {
      name: "New case", defaults: FORM_DEFAULTS, matrix: matEntry("epoxy"), phases: [phaseEntry("al2o3", "sphere")],
      // 5.6.6: "image" takes the structure from a TIFF (form.image) instead of generating particles
      source: "particles", image: null, particles_in: null,
      rve: { auto: true, quality: "standard", L_um: null, voxel_um: null, auto_enlarge: false, n_seeds: 0, seed: 1, press_contact: true, realisations: { mode: "fixed", target_pct: 2, n_min: 3, n_max: 20 }, film: false, T_um: null, L_unit: "um", h_unit: "um", T_unit: "um", arrangement: "random", shear_strain: 10, press_compression: 30, press_rate: 1, press_lateral: "xy", press_steps: null, press_cure: false, press_mold_C: 175, press_control: "rate", press_stress_Pa: 100, press_part_mm: 1, press_time_s: 600, sint_mode: "steps", sint_start_C: 25, sint_ramp: 10, sint_hold_C: 250, sint_hold_min: 30, sint_table: "", sint_constraint: "free", sint_green: null, sint_contacts: 5, sint_rate: 1, sint_stop: null, sint_pressure_MPa: 0, sint_solver: "fem", dispersion: { mode: "uniform" } },
      analyses: { thermal: true },
      options: {
        directions: "z", tol: 1e-6, delta_T: 100, thermal_bc: "constrained", particle_gap_vox: 0, parallel_solves: "auto", thermal_method: "fv", cond_method: "fv", particle_contacts: "", contact_set: "conductive", elastic_method: "fans", tet_mesh: "auto", tet_overlap: "separate", tet_film_nm: "auto", tet_res: "auto", tet_refine: "auto", tet_contact: 0, tet_neck: 0, tet_neck_volume: "keep", crosscheck: false, resolution_check: false, reuse_runs: true, loading_short: "continue", gen_gpu: "auto", fv_solver: "auto", backend: "puma", contrast_cap: 1e6, thickness_mm: 1, temperature_K: 298.15, knudsen: false,
        emi: { thickness_mm: 1, f_min_hz: 1e6, f_max_hz: 1e10, method: "complex", n_freq: 10, fullwave: true, fullwave_engine: "builtin" },
        acoustics: { thickness_mm: 20, f_min_hz: 100, f_max_hz: 10000 },
        radiation: { temperature_K: 1000, refractive_index: 1, sources: 200, rays: 500 },
        porosimetry: { fluid: "mercury", surface_tension_N_m: 0.485, contact_angle_deg: 140, steps: 40 },
        filtration: { face_velocity_m_s: 0.05, n_particles: 2000, particle_density_kg_m3: 1000, d_min_um: 0.01, d_max_um: 5, n_sizes: 8 },
        viscosity: { model: { type: "newtonian", mu: 1, K: 1, n: 0.7, mu0: 1, mu_inf: 0, lam: 1 }, yield_Pa: 0, gd_min: 0.01, gd_max: 1000, gd_ref: 10,
          phi_m_mode: "auto", friction: "none", phi_m: 0.64, dilute_rve: true, density_resin: 1150, settle_min: 60, rve_with_dem: false,
          underfill: { gap_um: 50, length_mm: 10, gamma_mN_m: 35, theta_deg: 30 },
          dem: { on: true, n: 500, strain: 10, roughness_nm: 5, hmin_nm: 1, mu_f: 0.25, hamaker_J: null, bound_nm: 0, adhesion_mJ_m2: 0, rates: 4, backend: "auto", from_structure: true } },
        moisture: { thickness_mm: 1, hours: 168, sides: "both" }, above_tg: false,
        overlap_steps: { on: true, tries: 2, max_vox: 3, share: "auto", max_pct: 0.5 },
        mechtest: { mode: "compression", axis: "z", lateral: "free", control: "force", value: 100, length_mm: null, area_mm2: 10, strength_MPa: null },
        thermomech: { T_ref: 175, T_bottom: 25, T_top: 25, support: "free", substrate: { material_id: "si", E: null, nu: null, alpha: null, thickness_um: 775 }, span_mm: 10, compare_uniform: true },
        joule: { control: "current", values: "1e6, 1e7, 3e7, 1e8", T_amb: 25, R_th: 0.001 },
        cure: { mode: "steps", start_C: 25, ramp: 5, hold_C: 150, hold_min: 60, cool: 5, table: "", thickness_mm: 1, h_conv: 0, composite: true },
        via: { hole_d_um: 100, length_mm: 1.8, plating_um: 20, throw: 1, sweep_um: "5, 10, 15, 20, 25", fill: "rve", fill_sigma: null, wall_sigma: null, pitch_um: 300, returns: "coax4", eps_r: 3.37, tan_d: 0.002, z_ref: 50, f_min: 1e3, f_max: 4e10, n_f: 121, f_ref: 1e10, stress: { on: false, T_free: 150, T_use: 25, sub_E: 73, sub_nu: 0.22, sub_alpha: 3.8, core: "rve", R_factor: 10, compare: true, mesh: "standard" } },
        gas: { molar_mass_g_mol: 28.97, viscosity_Pa_s: 1.81e-5, diffusivity_m2_s: 2.0e-5, pressure_Pa: 101325, molecule_diameter_nm: 0.37, density_kg_m3: 1.204, sound_speed_m_s: 343.2, gamma: 1.4, prandtl: 0.71 },
      },
    };
  }
  // switching to manual sizing starts from the grid the planner had chosen
  function manualFromPlan() {
    const pl = state.plan && state.plan.plan, rv = state.form.rve;
    if (!pl) return;
    if (!rv.L_um) rv.L_um = +pl.L_um.toPrecision(6);
    if (!rv.voxel_um) rv.voxel_um = +pl.h_um.toPrecision(6);
    rv.N = null;
  }
  // kind: "record" - an input file or the input of a run, which keeps what it
  // says; "draft" - the form left in the browser; "preset"
  function completeForm(f, kind = "preset") {
    const base = defaultForm();
    const out = deepMerge(base, clone(f));
    out.analyses = clone(f.analyses || base.analyses);
    // the contact handling of 5.3.1 and earlier ("apart", the default then, kept
    // particles 2 voxels apart). A record of what was run keeps that gap; a form
    // left in the browser carried the old default in every case, so it takes
    // the new one: particles touch
    if (out.options) {
      const c = (f.options || {}).contacts, g = (f.options || {}).particle_gap_vox;
      if (kind === "record" && c && (g === undefined || g === null || g === "")) out.options.particle_gap_vox = c === "apart" ? 2 : 0;
      delete out.options.contacts;
      // the resolution check is ticked or not ("auto" of 5.4 and earlier ran it
      // whenever particles touched; now it runs only when asked for)
      const rc = (f.options || {}).resolution_check;
      out.options.resolution_check = rc === true || rc === "on";
    }
    // a draft made with older defaults takes the present ones where it only
    // carried a default: the load directions and the RVE enlargement
    if (kind === "draft" && !((+f.defaults || 0) >= FORM_DEFAULTS)) {
      out.options.directions = base.options.directions;
      out.rve.auto_enlarge = base.rve.auto_enlarge;
    }
    out.defaults = FORM_DEFAULTS;
    (out.matrix_regions || []).forEach((mr) => {
      if (!mr.props && mat(mr.material_id)) mr.props = clone(mat(mr.material_id).props);
      if (!mr.name) mr.name = (mat(mr.material_id) || {}).name || "Matrix";
      mr.section = mr.section || { axis: "z", from: 50, to: 100 };
    });
    if (out.matrix && out.matrix.material_id && !(f.matrix && f.matrix.props) && mat(out.matrix.material_id)) {
      out.matrix.props = clone(mat(out.matrix.material_id).props);
      if (!(f.matrix && f.matrix.name)) out.matrix.name = mat(out.matrix.material_id).name;
    }
    let helixed = 0;
    out.phases = (f.phases || []).map((p0) => {
      let p = p0;
      if (p.shape === "helix") {
        // the helix was removed in 5.6.6: a straight fibre of the wire's diameter and length takes its place
        const s = Object.assign({}, p.size || {}), t = +s.turns || 1, len = Math.hypot(Math.PI * (+s.coil_d || 0) * t, (+s.pitch || 0) * t);
        s.length = +((len || 10 * (+s.d || 1)).toPrecision(4));
        ["coil_d", "pitch", "turns"].forEach((k) => delete s[k]);
        p = Object.assign({}, p, { shape: "cylinder", size: s });
        helixed++;
      }
      const d = phaseEntry(p.material_id && mat(p.material_id) ? p.material_id : "al2o3", p.shape || "sphere");
      const q = deepMerge(d, clone(p));
      if (!p.props && mat(q.material_id)) q.props = clone(mat(q.material_id).props);
      if (p.shell && p.shell.material_id && !p.shell.props && mat(p.shell.material_id)) q.shell.props = clone(mat(p.shell.material_id).props);
      if (!p.name) q.name = mat(q.material_id).name;
      return q;
    });
    if (helixed) setTimeout(() => toast(`The helix shape was removed in 5.6.6: ${helixed} helix phase(s) became straight fibres (cylinders) of the wire's diameter and length.`, 8000), 0);
    return out;
  }
  let saveTimer = null;
  function saveForm() { clearTimeout(saveTimer); saveTimer = setTimeout(() => { try { localStorage.setItem("mpsim.form", JSON.stringify(state.form)); } catch (e) { } }, 300); }
  const isVoid = (p) => (+((p.props || {}).E) || 0) <= 0;
  function hasPores() { return isVoid(state.form.matrix) || state.form.phases.some(isVoid); }
  function hasParticles() { return state.form.phases.some((p) => p.shape !== "network"); }
  function disabledReason(key) {
    const a = AN[key];
    if (a.pores && !hasPores()) return "Requires a pore phase or a gas matrix.";
    if (a.particles && !hasParticles()) return "Requires a particle phase.";
    if (a.film && !state.form.rve.film) return "Requires a thin film (Domain tab).";
    return "";
  }
  // the colour of each phase of the form, as its run will draw it (shells
  // take their own colour in between, as in the label table)
  function phaseColors() {
    const f = state.form, regions = [{ kind: "matrix", void: isVoid(f.matrix) }], at = [];
    f.phases.forEach((p) => {
      at.push(regions.length);
      regions.push({ kind: "core", material_id: p.material_id, void: isVoid(p) });
      if (p.shell && p.shell.enabled) regions.push({ kind: "shell", material_id: p.shell.material_id, void: false });
    });
    const cols = regionColors(regions);
    return at.map((k) => cols[k]);
  }

  /* ================================================================ ribbon */
  const RB = (id, icon, label, extra = {}) => ({ id, icon, label, ...extra });
  function ribbonGroups() {
    const f = state.form, an = f.analyses || {};
    const toggle = (k) => RB("an:" + k, AN[k].icon, AN[k].short || AN[k].title, { on: !!an[k], dis: !!disabledReason(k) && !an[k], color: AN[k].color, tip: `${AN[k].title} — ${AN[k].out}` });
    const running = ["running", "queued"].includes(state.activeState) || anyLive();
    // Execute (Home): build the structure alone, run, stop; Structure and
    // Domain follow every change and offer Refresh instead
    // full means every parallel slot is taken; the button says so instead of
    // silently adding another run to the pile
    // one source of truth with the guard in submit(), and it counts everyone's
    // runs rather than only this browser's
    const busy = anyLive();
    const execute = { group: "Execute", items: [
      RB("generate", "cube", "Generate structure", { tip: "Builds the structure alone (no analyses) and shows it in the 3D view" + (busy ? "; queued after the runs under way" : "") }),
      RB("run", busy ? "plus" : "play", busy ? "Add analysis" : "Run analyses", { primary: true, tip: busy ? "Adds this case to the queue: it starts when a place and the memory for it are free, and its inputs can be read in the Runs list meanwhile" : "Run analyses" }),
      RB("stop", "stop", "Stop", { dis: !running })] };
    const G = {
      home: [
        { group: "Case", items: [RB("new", "new", "New case"), RB("import", "open", "Open input", { file: true }), RB("export", "save", "Save input")] },
        { group: "Library", items: [RB("presets", "preset", "Presets"), RB("database", "database", "Material database")] },
        execute,
      ],
      material: [
        { group: "Library", items: [RB("libNew", "new", "New material"), RB("libDup", "duplicate", "Duplicate"), RB("libDel", "delete", "Delete", { dis: !isUserMat(state.libSel), tip: "Deletes a material you added; a built-in entry is restored instead" }), RB("libReset", "reset", "Restore library values", { dis: !isOverride(state.libSel) })] },
        { group: "Exchange", items: [RB("libExport", "save", "Export library"), RB("database", "database", "Material table")] },
      ],
      structure: [
        { group: "Add a phase (any material; Air makes it pore space)", items: PARTICLE_SHAPES.map((s) => RB("add:" + s, SHAPES[s].icon, SHAPES[s].label, { color: "var(--c-gen)", dis: f.source === "image" || f.source === "particle_list" })) },
        { group: "Bicontinuous", items: [RB("add:network", "network", "Network", { color: "var(--c-flow)", dis: f.source === "image" || f.source === "particle_list" })] },
        { group: "Selected phase", items: [RB("dup", "duplicate", "Duplicate", { dis: !f.phases.length }), RB("del", "delete", "Delete", { dis: !f.phases.length })] },
        { group: "Update", items: [RB("refresh", "reset", "Refresh", { primary: true, tip: "Plans the case again and redraws this panel: size distribution, particle counts, recommended RVE and criteria (they also follow every change by themselves)" })] },
      ],
      domain: [
        { group: "Accuracy level", items: ["fast", "standard", "accurate"].map((q) => RB("q:" + q, q, q[0].toUpperCase() + q.slice(1), { on: f.rve.quality === q })) },
        { group: "Grid", items: [RB("autoGrid", "auto", "Automatic grid", { on: !!f.rve.auto }), RB("checks", "checks", "RVE checks")] },
        { group: "Update", items: [RB("refresh", "reset", "Refresh", { primary: true, tip: "Plans the case again and redraws this panel: recommended RVE, grid, memory and criteria (they also follow every change by themselves)" })] },
      ],
      analysis: [
        { group: "Pore space", items: ["morphology", "porosimetry", "pore_network", "percolation"].map(toggle) },
        { group: "Particles", items: [toggle("grains")] },
        execute,
      ],
      ai: [
        { group: "Request", items: [RB("ai:new", "new", "New request", { dis: !window.AIMPSim }), RB("ai:examples", "preset", "Examples", { dis: !window.AIMPSim })] },
        execute,
      ],
      doe: [
        { group: "Design", items: [RB("doeAdd", "plus", "Add parameter"), RB("doeClear", "delete", "Clear parameters")] },
        { group: "Study", items: [RB("doeCreate", busy ? "plus" : "play", busy ? "Add DOE study" : "Create and queue", { primary: true, tip: busy ? "Adds the study's cases to the queue behind the runs under way: they start when a place and their memory are free" : "Creates the study and queues its cases" }), RB("c:doe", "preset", "DOE results")] },
      ],
      sensitivity: [
        { group: "Study", items: [RB("c:sa", "sensitivity", "Sensitivity", { on: state.center === "sa" }), RB("c:doe", "preset", "DOE results")] },
        { group: "Analysis", items: [RB("saRun", "play", "Analyse response", { primary: true, tip: "Every method on the chosen response: statistics of the runs, machine-learning models, variance-based and screening indices, interactions" }),
                                     RB("saAll", "table", "All responses", { tip: "Which input drives which response: Spearman ρ and the total Sobol index of every response of the study" })] },
        { group: "Export", items: [RB("saJson", "json", "Result JSON", { dis: !state.sa.data || !!state.sa.data.error }), RB("saCsv", "table", "Measures CSV", { dis: !state.sa.data || !!state.sa.data.error, tip: "Every measure of every input in one table" })] },
      ],
      optimization: [
        { group: "Study", items: [RB("c:opt", "optimize", "Optimization", { on: state.center === "opt" }), RB("c:doe", "preset", "DOE results")] },
        { group: "Model", items: [RB("optRun", "surrogate", "Fit and optimise", { primary: true }),
                                  RB("optQueue", "play", "Queue the optimum", { dis: !(state.opt.data && state.opt.data.optimum) })] },
      ],
      calibration: [
        { group: "Problem", items: [RB("calAddM", "plus", "Add measurement"), RB("calAddU", "plus", "Add unknown"), RB("calClear", "delete", "Clear")] },
        { group: "Check", items: [RB("calPreview", "checks", "Check identifiability", { tip: "Instant: an effective-medium model says whether these measurements can determine these unknowns" })] },
        { group: "Calibrate", items: [RB("calRun", "play", "Calibrate on the RVE", { primary: true }), RB("c:cal", "calibrate", "Calibration results", { on: state.center === "cal" })] },
        { group: "Result", items: [RB("calApply", "save", "Apply to the case", { dis: !(state.cal && state.cal.result), tip: "Set the calibrated values in the case (only those the measurements determine)" })] },
      ],
      simulation: [
        { group: "Conduction", items: ["thermal", "electrical", "via"].map(toggle) },
        { group: "Electromagnetics", items: ["dielectric", "magnetic", "emi"].map(toggle) },
        { group: "Mechanics", items: [toggle("cte"), toggle("mechtest")] },
        { group: "Porous media", items: ["permeability", "filtration", "tortuosity", "acoustics"].map(toggle) },
        { group: "Rheology", items: [toggle("viscosity")] },
        { group: "Reliability", items: [toggle("moisture")] },
        { group: "Process", items: [toggle("cure")] },
        { group: "Multiphysics", items: [toggle("thermomech"), toggle("joule")] },
        { group: "Radiation", items: [toggle("radiation")] },
        execute,
      ],
      results: [
        { group: "Views", items: [RB("c:vis", "view3d", "3D / 2D view", { on: state.center === "vis" }), RB("c:res", "table", "Result Viewer", { on: state.center === "res" }), RB("c:rep", "report", "Report", { on: state.center === "rep" })] },
        { group: "Export", items: [RB("dl:result", "json", "Result JSON", { dis: !state.resultJob }), RB("dl:layer_card", "layers", "Layer card", { dis: !state.resultJob }), RB("dl:structure_set", "image", "Structure TIFF set", { dis: !state.resultJob || !!(state.result && state.result.dem_direct), tip: "structure.tif (one grey value per material), structure_labels.tif (material IDs) and structure_legend.csv (IDs, grey values, materials and properties) - for ImageJ, PuMA or any other voxel code" }), RB("dl:particles_set", "table", "Particles CSV", { dis: !state.resultJob || !(realSizes(state.result) || (state.result || {}).particles_csv), tip: "particles.csv (every particle: centre, size, dimensions, volume, orientation), polyhedra.csv and the conventions - to draw the same particles in another program" }), RB("dl:psa_set", "grains", "PSA CSV", { dis: !state.resultJob || !(realSizes(state.result) || (((state.result || {}).properties || {}).grains || {}).sizes), tip: "psa.csv and psa_summary.csv: the size distribution of every dimension realised in the structure against the input (number and volume, per bin and cumulative; means, D10/D50/D90)" }), RB("dl:bundle", "zip", "Complete ZIP", { dis: !state.resultJob }), RB("dl:run", "zip", "Run folder ZIP", { dis: !state.resultJob, tip: "The whole run folder - results, 3D view, structure, report - to open in MPSim on another PC (Runs - Import ZIP)" })] },
        { group: "Figures", items: [RB("shot", "camera", "Screen capture"), RB("render", "image", "Hi-res figure", { tip: "High-resolution figure rendered on the server (PyVista)" })] },
      ],
    };
    return G[state.tab];
  }
  function renderRibbon() {
    $("#rbar").innerHTML = ribbonGroups().map((g) => `<div class="rgroup"><div class="ritems">${g.items.map((it) =>
      `<button class="rbtn ${it.on ? "on" : ""} ${it.dis ? "dis" : ""} ${it.primary ? "primary" : ""} ${it.file ? "file" : ""}" data-rb="${it.id}" title="${esc(it.tip || it.label)}" style="--ic:${it.color || "var(--c-gen)"}">${I(it.icon)}<span>${it.label}</span>${it.file ? '<input type="file" accept=".json" data-rbfile>' : ""}</button>`).join("")}</div><div class="rcap">${g.group}</div></div>`).join("");
    $$("#rtabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === state.tab));
  }
  async function ribbonAction(id, el) {
    const f = state.form;
    if (el && el.classList.contains("dis")) return;
    const [kind, arg] = id.split(":");
    if (kind === "ai") { if (window.AIMPSim) window.AIMPSim.action(arg); return; }
    if (id === "run" && state.tab === "ai" && window.AIMPSim && window.AIMPSim.ready()) { window.AIMPSim.runReady(); return; }
    if (kind === "an") {
      if (disabledReason(arg) && !f.analyses[arg]) { toast(disabledReason(arg)); return; }
      f.analyses[arg] = !f.analyses[arg];
      saveForm(); schedulePlan(); renderRibbon(); renderLeft();
      const card = $(`[data-card="${arg}"]`); if (card) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
      return;
    }
    if (kind === "add") {
      let p;
      if (arg === "pores") { p = phaseEntry("air", "sphere"); p.name = "Pores"; p.fraction.value = 10; }
      else if (arg === "network") { p = phaseEntry("air", "network"); p.name = "Network"; p.fraction.value = 20; }
      else {
        p = phaseEntry("al2o3", arg);
        if (arg === "spheroid") p.size.aspect = 0.2;
      }
      f.phases.push(p); state.sel = f.phases.length - 1;
      if (state.tab !== "structure") setTab("structure");
      renderLeft(); renderRibbon(); schedulePlan(0); saveForm();
      return;
    }
    if (kind === "q") { f.rve.quality = arg; renderRibbon(); renderLeft(); schedulePlan(0); saveForm(); return; }
    if (kind === "c") { setCenter(arg); renderRibbon(); return; }
    if (kind === "dl") { if (state.resultJob) window.location.href = `/api/jobs/${state.resultJob}/download/${arg}`; return; }
    switch (id) {
      case "new": state.form = defaultForm(); state.sel = 0; renderAll(); schedulePlan(0); saveForm(); toast("A new case has been created."); break;
      case "export": download(`${f.name || "input"}.json`, new Blob([JSON.stringify(f, null, 1)], { type: "application/json" })); break;
      case "presets": setTab("home"); setTimeout(() => { const s = $("#presetSec"); if (s) s.scrollIntoView({ behavior: "smooth" }); }, 50); break;
      case "database": openDatabase(); break;
      case "libNew": case "libDup": {
        const src = mat(state.libSel) || mat(f.matrix.material_id);
        const nid = "user_" + Date.now().toString(36);
        state.custom[nid] = { id: nid, name: id === "libNew" ? "New material" : `${src.name} (copy)`, group: "custom",
                              props: clone(src.props), note: id === "libNew" ? `Start values from ${src.name}` : src.note || "" };
        state.libSel = nid; saveCustom(); renderLeft(); renderRibbon();
        toast(id === "libNew" ? `A new material starts from the values of ${src.name}.` : "The material has been duplicated.");
        setTimeout(() => { const el = $('#lbody input[data-lk="name"]'); if (el) { el.focus(); el.select(); } }, 30);
        break;
      }
      case "libDel": {
        const sid = state.libSel;
        if (!isUserMat(sid)) break;
        const n = usesOf(sid).length;
        if (n && !confirm(`${mat(sid).name} is used by ${n} region(s) of this case. They keep its values. Delete it from the library?`)) break;
        delete state.custom[sid]; state.libSel = f.matrix.material_id; saveCustom(); renderLeft(); renderRibbon(); toast("The material has been deleted from the library.");
        break;
      }
      case "libReset": {
        const sid = state.libSel;
        if (!isOverride(sid)) break;
        delete state.custom[sid];
        const n = libChanged(sid);
        renderLeft(); renderRibbon(); toast(`The library values have been restored${n ? ` (applied to ${n} region(s) of this case)` : ""}.`);
        break;
      }
      case "libExport": {
        const out = { schema: "mpsim.materials/1", exported: new Date().toISOString(), materials: Object.values(state.custom) };
        download("materials_library.json", new Blob([JSON.stringify(out, null, 1)], { type: "application/json" }));
        break;
      }
      case "makePore": {
        const p = f.phases[state.sel];
        if (p && mat("air")) { p.material_id = "air"; p.props = clone(mat("air").props); if (!/pore/i.test(p.name)) p.name = "Pores (" + SHAPES[p.shape].label.toLowerCase() + ")"; p.r_int = 0; p.r_contact = 0; renderLeft(); renderRibbon(); schedulePlan(0); saveForm(); toast("This phase is now pore space; its geometry is the pore shape."); }
        break;
      }
      case "addMR": {
        f.matrix_regions = f.matrix_regions || [];
        const m0 = mat(f.matrix.material_id);
        f.matrix_regions.push({ name: m0 ? `${m0.name} · section` : `Matrix ${f.matrix_regions.length + 2}`, material_id: f.matrix.material_id, props: clone(m0 ? m0.props : f.matrix.props),
          section: { axis: (f.matrix_regions[0] || {}).section ? f.matrix_regions[0].section.axis : "z", from: 50, to: 100 } });
        state.sel = -1 - f.matrix_regions.length; renderLeft(); renderRibbon(); schedulePlan(0); saveForm(); break;
      }
      case "delMR": if (state.sel <= -2 && (f.matrix_regions || [])[-2 - state.sel]) {
        f.matrix_regions.splice(-2 - state.sel, 1); state.sel = -1; renderLeft(); renderRibbon(); schedulePlan(0); saveForm();
      } break;
      case "dup": if (f.phases.length && state.sel >= 0) { f.phases.splice(state.sel + 1, 0, clone(f.phases[state.sel])); state.sel++; renderLeft(); renderRibbon(); schedulePlan(0); saveForm(); } break;
      case "del": if (f.phases.length && state.sel >= 0) {
        const gone = state.sel, rc = {};
        Object.entries(f.contact_rc || {}).forEach(([k, v]) => {
          let [a, b] = k.split("-").map(Number);
          if (a === gone || b === gone) return;
          if (a > gone) a--; if (b > gone) b--;
          rc[`${Math.min(a, b)}-${Math.max(a, b)}`] = v;
        });
        f.contact_rc = rc;
        f.phases.splice(state.sel, 1); state.sel = Math.max(0, state.sel - 1); renderLeft(); renderRibbon(); schedulePlan(0); saveForm(); } break;
      case "autoGrid": f.rve.auto = !f.rve.auto; if (!f.rve.auto) manualFromPlan(); renderRibbon(); renderLeft(); schedulePlan(0); saveForm(); break;
      case "checks": setDock("checks", true); break;
      case "doeAdd": doeAddParam(); break;
      case "doeClear": state.doe.parameters = []; renderLeft(); break;
      case "calAddM": calAddMeasurement(); break;
      case "calAddU": calAddUnknown(); break;
      case "calClear": { const c = CAL(); c.measurements = []; c.unknowns = []; c.preview = null; calSave(); renderLeft(); renderCal(); break; }
      case "calSeries": state.calSeries = state.calSeries ? null : { path: ((state.doeCat || []).find((x) => /fraction\.value$/.test(x.path)) || {}).path || "", property: "k", direction: "iso", unc: 10, text: "" }; renderLeft(); break;
      case "calSeriesMake": calSeriesMake(); break;
      case "calPreview": calPreview(); break;
      case "calRun": calRun(); break;
      case "calApply": calApply(); break;
      case "doeCreate": doeCreate(); break;
      case "optRun": setCenter("opt"); runOptimize(); break;
      case "saRun": setCenter("sa"); runSA(); break;
      case "saAll": setCenter("sa"); state.sa.view = "all"; runSAOverview(); break;
      case "saJson": if (state.sa.data) download(`sensitivity_${(state.sa.data.response || {}).key || "response"}.json`, new Blob([JSON.stringify(state.sa.data, null, 1)], { type: "application/json" })); break;
      case "saCsv": saCsv(); break;
      case "optQueue": queueOptPoint("optimum"); break;
      case "generate": submit(true); break;
      case "refresh": state.forceRedraw = true; schedulePlan(0); toast("Planned again with the values of this panel."); break;
      case "run": submit(false); break;
      case "stop": stopActive(); break;
      case "shot": setCenter("vis"); screenshot(); break;
      case "render": setCenter("vis"); hiresRender(); break;
    }
  }

  /* ================================================================ navigation */
  // the header's Run button: Run, or Add while runs are under way - on the
  // DOE tab for the study (its cases queued), elsewhere for the case
  function headerRun() {
    const hb = $("#btnRun");
    if (!hb) return;
    const inflight = state._inflight || 0, doe = state.tab === "doe";
    hb.innerHTML = `${I(inflight ? "plus" : "play")}${inflight ? "Add" : "Run"}${doe ? " DOE" : ""}`;
    hb.title = doe
      ? (inflight ? "Add the DOE study to the queue: its cases start when a place and their memory are free" : "Create the DOE study and queue its cases")
      : (inflight ? "Add this case to the queue (it starts when a place and its memory are free)" : "Generate the structure and run the selected analyses");
  }
  function setTab(tab) {
    state.tab = tab;
    headerRun();
    if (tab === "ai") setCenter("ai");
    if (tab === "doe") loadDoeCatalogue().then(() => { if (state.tab === "doe") renderLeft(); });
    if (tab === "calibration") { CAL(); loadDoeCatalogue().then(() => { if (state.tab === "calibration") renderLeft(); }); calLoadTheory(); }
    if (tab === "sensitivity") {
      setCenter("sa");
      loadDoeList().then(() => { if (state.doeId && !state.doeData) openDoe(state.doeId); });
    }
    renderRibbon();
    renderLeft();
  }
  // where the reader was on the DOE page and in the Result Viewer when they left it: a page hidden and shown again
  // came back at its top (and the Cases table at its first row), so it is put back - for the same study or result
  const PAGE_SCROLL = { doe: ["#doeBody", "#doeBody .tablewrap"], res: ["#rvBody"] };
  const pageKey = (c) => (c === "doe" ? state.doeId : c === "res" ? ($("#rvBody") || {})._rid : null);
  function leavePage(c) {
    const sel = PAGE_SCROLL[c];
    if (!sel) return;
    state.pageScroll = state.pageScroll || {};
    state.pageScroll[c] = { key: pageKey(c), pos: sel.map((s) => { const e = $(s); return e ? [e.scrollTop, e.scrollLeft] : null; }) };
  }
  function backToPage(c) {
    const sv = (state.pageScroll || {})[c];
    if (!sv || sv.key !== pageKey(c)) return;
    PAGE_SCROLL[c].forEach((s, i) => {
      const e = $(s), p = sv.pos[i];
      if (e && p) { const b = e.style.scrollBehavior; e.style.scrollBehavior = "auto"; e.scrollTop = p[0]; e.scrollLeft = p[1]; e.style.scrollBehavior = b; }
    });
  }
  function setCenter(c) {
    if (state.center && state.center !== c) leavePage(state.center);
    const back = state.center !== c;
    state.center = c;
    $$("#ctabs button").forEach((b) => b.classList.toggle("on", b.dataset.c === c));
    $$(".cpage").forEach((p) => p.classList.toggle("on", p.id === "c-" + c));
    if (back) requestAnimationFrame(() => backToPage(c));
    if (c === "vis") openViewer();
    if (c === "res") renderResults();
    if (c === "doe") { renderDoe(); if (state.doeId && !state.doeData) openDoe(state.doeId); }
    if (c === "opt") renderOpt();
    if (c === "sa") { renderSA(); if (state.doeId && !state.doeData) openDoe(state.doeId); }
    if (c === "cal") renderCal();
    if (c === "rep") renderReport();
    if (c === "ai") {
      if (window.AIMPSim) window.AIMPSim.renderCenter($("#c-ai"));
      else $("#c-ai").innerHTML = `<div class="hint" style="padding:24px">AIMPSim is not installed beside this MPSim.</div>`;
    }
    if (state.tab === "results") renderRibbon();
  }
  function setRight(r) {
    state.rtab = r;
    $$("#rptabs button").forEach((b) => b.classList.toggle("on", b.dataset.r === r));
    $$(".rpage").forEach((p) => p.classList.toggle("on", p.id === "r-" + r));
  }
  function setDock(d, open) {
    state.dtab = d;
    $$("#dtabs button[data-d]").forEach((b) => b.classList.toggle("on", b.dataset.d === d));
    $$(".dpage").forEach((p) => p.classList.toggle("on", p.id === "d-" + d));
    if (open) toggleDock(false);
    if (d === "conv") setTimeout(() => drawConv(), 30);
  }
  function toggleDock(collapse) {
    const dock = $("#dock");
    const c = collapse === undefined ? !dock.classList.contains("collapsed") : collapse;
    dock.classList.toggle("collapsed", c);
    $("#dockToggle").innerHTML = I("collapse") ;
    $("#dockToggle").style.transform = c ? "rotate(180deg)" : "";
    try { localStorage.setItem("mpsim.dock", c ? "1" : "0"); } catch (e) { }
    setTimeout(() => { if (state.center === "vis") V.refresh(false); drawConv(); }, 60);
  }

  /* ================================================================ left panel */
  function renderLeft() {
    const [icon, title, sub] = TABS[state.tab];
    $("#lhead").innerHTML = `${I(icon)}<div><b>${title}</b><small title="${String(sub).replace(/"/g, "&quot;")}">${sub}</small></div>`;
    const body = $("#lbody");
    const top = body.scrollTop;
    body.innerHTML = { home: leftHome, ai: leftAI, material: leftMaterial, structure: leftStructure, domain: leftDomain, analysis: leftAnalysis, simulation: leftSimulation, doe: leftDoe, sensitivity: leftSensitivity, optimization: leftOptimization, calibration: leftCalibration, results: leftResults }[state.tab]();
    fillInputs(body);
    body.scrollTop = top;
    if (state.tab === "structure") { renderComposition(); requestAnimationFrame(drawPsd); requestAnimationFrame(drawImageHist); }
    if (state.tab === "ai" && window.AIMPSim) window.AIMPSim.mountLeft(body);
  }
  // the AI tab: AIMPSim (a separate project, used with the latest MPSim) when
  // it is installed beside MPSim, else how to add it
  function leftAI() {
    if (window.AIMPSim) return window.AIMPSim.left();
    return `<div class="sec"><div class="sh">${I("ai")}AIMPSim</div><div class="sb">
      <div class="hint">The AI tab reads a request in words - for example "epoxy with 55 vol% spherical alumina, thermal conductivity" - and sets up the run, DOE study, calibration or optimisation it describes. It is the separate project AIMPSim, used with the latest MPSim.</div>
      <div class="hint">To add it, place the AIMPSim folder inside or beside this MPSim folder (or set MPSIM_AI_PATH) and start MPSim again.</div></div></div>`;
  }

  async function onSetting(e) {
    const el = e.target, body = {};
    // the memory budget: empty returns to 70 % of the RAM, 0 switches it off
    body[el.dataset.set] = el.value === "" ? (el.dataset.set === "mem_budget_gb" ? -1 : null) : Number(el.value);
    try {
      state.settings = await api("POST", "/api/settings", body);
      const sb = state.settings;
      toast(el.dataset.set === "max_voxels"
        ? (sb.max_voxels > 0 ? `Largest grid: ${sb.max_voxels}³ voxels for every solver.` : "No grid limit.")
        : `${sb.concurrency} analysis(es) at a time · ${sb.threads} core${sb.threads === 1 ? "" : "s"} each · `
          + (sb.mem_budget_gb ? `${fmt(sb.mem_budget_gb)} GB memory for runs side by side` : "no memory limit"));
      if (el.dataset.set === "max_voxels") schedulePlan(0);
    } catch (err) { toast("The setting could not be applied: " + err.message); }
    renderLeft(); renderRibbon(); pollRuns();
  }

  function leftHome() {
    const steps = [["material", "Material", "Matrix material and properties"], ["structure", "Structure", "Fillers, fibres and pores"], ["domain", "Domain", "Voxel size, RVE size and criteria"],
      ["analysis", "Structure analysis", "Porosity, porosimetry, pore network, grains"], ["simulation", "Simulation", "Conduction, mechanics, flow, acoustics, radiation"], ["run", "Run", "Results appear in the viewer and the Result Viewer"]];
    // the presets that reproduce a published measurement or a published solution sit in a section of their own
    const BK = { measured: "Benchmark · published measurement", analytical: "Benchmark · published solution", calibrated: "Benchmark · fitted to a measurement" };
    const card = (p) => {
      const chips = Object.entries(p.form.analyses || {}).filter(([, v]) => v).map(([k]) => AN[k] ? `<span class="chip" style="--ic:${AN[k].color}">${I(AN[k].icon)}${AN[k].title}</span>` : "").join("");
      const bk = p.benchmark ? `<span class="chip" style="--ic:#1a7f37">${I("checks")}${esc(BK[p.benchmark.kind] || "Benchmark")}${p.benchmark.ref ? ` · ${esc(p.benchmark.ref)}` : ""}</span>` : "";
      return `<div class="preset" data-preset="${p.id}"><div class="pn">${esc(p.name)}</div><div class="pd">${esc(p.description)}</div><div class="chips">${bk}${p.doe ? `<span class="chip" style="--ic:#8250df">${I("preset")}DOE study</span>` : ""}${p.cal ? `<span class="chip" style="--ic:#8250df">${I("calibrate")}Calibration</span>` : ""}${chips}</div></div>`;
    };
    const presets = state.presets.filter((p) => !p.benchmark).map(card).join("");
    const order = { measured: 0, calibrated: 1, analytical: 2 };
    const bench = state.presets.filter((p) => p.benchmark).sort((x, y) => (order[x.benchmark.kind] ?? 3) - (order[y.benchmark.kind] ?? 3)).map(card).join("");
    return `<div class="sec"><div class="sh">${I("home")}Workflow</div><div class="sb"><ol class="flow">${steps.map(([k, t, s], i) => `<li data-go="${k}"><b>${i + 1}</b><span>${t}<small>${s}</small></span></li>`).join("")}</ol>
        <div class="hint">The thermal and electrical conductivity, permittivity and permeability are solved by the periodic finite volume (PuMA's finite-volume operator with periodic faces) by conjugate gradients with an FFT preconditioner, and the elasticity by FANS (PuMA's voxel elements, the same kind of solver), both on an NVIDIA GPU where one answers and the grid fits in its memory (about 45 and 70 bytes per voxel), else on every CPU core; finite elements on a tetrahedral mesh fitted to the particles (FEM, with the contacts between particles of a cured composite, guide 8.10) and NASA PuMA's finite elements on request (Simulation → Solver settings); flow and diffusion with NASA PuMA; structure analyses use PoreSpy and OpenPNM, EMI scikit-rf and openEMS, figures PyVista. The report lists the method and version behind each number.</div></div></div>
      ${workAreaHTML()}
      ${machineHTML()}
      <div class="sec" id="presetSec"><div class="sh">${I("preset")}Presets<small>typical semiconductor material problems</small></div><div class="sb">${presets}</div></div>
      ${bench ? `<div class="sec" id="benchSec"><div class="sh">${I("checks")}Benchmarks against the literature<small>published measurements and published solutions, each reproduced by a preset (guide, appendix B.7)</small></div><div class="sb">${bench}</div></div>` : ""}`;
  }

  /* Where the work goes. A run is written into the open work folder, so a study
     is a directory you can sort, zip or move as one thing, rather than a pile of
     cases mixed in with everyone else's. It sits above the machine settings
     because it is chosen first - before anything is run, not after. */
  function workspaceHTML() {
    const ws = state.ws;
    if (!ws) return "";
    const opts = (ws.recent || []).map((p) => `<option value="${esc(p)}" ${p === ws.workspace ? "selected" : ""}>${esc(p)}${p === ws.default ? " (program folder)" : ""}</option>`).join("");
    return `<div class="sec"><div class="sh">${I("open")}Workspace<small>root of every work folder</small></div><div class="sb">
        <select data-wspick>${opts}</select>
        <div class="g2" style="margin-top:6px">
          <div><label class="f">Another workspace</label>
            <input type="text" data-wsnew placeholder="full path, e.g. D:\\SimData\\MPSim" title="Full path of the workspace, on any disk"></div>
          <div style="align-self:end"><button class="btn sm" data-wsmake>${I("open")}Use this workspace</button></div>
        </div>
        <div class="hint">The root of all work, like the work directory of a simulation project: work folders given by name, their cases and runs, and the DOE studies are all created under it. The choice is kept for the next start; runs in progress finish where they started.</div>
      </div></div>`;
  }

  async function useWorkspace(path) {
    if (!path) return;
    try {
      const r = await api("POST", "/api/workspace", { path });
      state.ws = r;
      state.wf = r.workfolder;
      try { state.case = await api("GET", "/api/case"); } catch (e) { state.case = null; }
      toast(`Workspace: ${r.workspace}`);
    } catch (err) { toast("The workspace could not be used: " + err.message, 9000); return; }
    renderLeft(); renderRibbon(); pollRuns();
  }

  function workFolderHTML() {
    const w = state.wf;
    if (!w) return "";
    const opts = (w.folders || []).map((f) =>
      `<option value="${esc(f.path)}" ${f.current ? "selected" : ""}>${esc(f.name)} · ${f.runs} run${f.runs === 1 ? "" : "s"}</option>`).join("");
    return `<div class="sec"><div class="sh">${I("open")}Work folder<small>${w.runs} run${w.runs === 1 ? "" : "s"} here</small></div><div class="sb">
        <select data-wfpick>${opts}</select>
        <div class="g2" style="margin-top:6px">
          <div><label class="f">New folder <span class="u">name, or a full path</span></label>
            <input type="text" data-wfnew placeholder="${esc(todayName())}"></div>
          <div style="align-self:end"><button class="btn sm" data-wfmake>${I("open")}Create and open</button></div>
        </div>
        <div class="hint" style="margin-top:6px;word-break:break-all">Open: <b class="code">${esc(w.current)}</b></div>
        <div class="hint">Only this folder's runs are listed. Anything already running finishes into the folder it started in, so switching is safe at any time. A name with no path goes under the workspace; a full path may be on another disk.</div>
      </div></div>
      ${caseHTML()}`;
  }
  function workAreaHTML() {
    return workspaceHTML() + workFolderHTML();
  }

  /* A case is a named study inside the work folder, and every run of it lands
     in that case's directory. The tree on disk then is the tree in the head:
     one folder per session, one directory per case, runs stacked inside in the
     order they were made. */
  function caseHTML() {
    const c = state.case;
    if (!c) return "";
    const opts = (c.cases || []).map((x) =>
      `<option value="${esc(x.name)}" ${x.current ? "selected" : ""}>${esc(x.name)} · ${x.runs} run${x.runs === 1 ? "" : "s"}</option>`).join("");
    const here = (c.cases || []).find((x) => x.current);
    return `<div class="sec"><div class="sh">${I("runs")}Case<small>${here ? here.runs : 0} run${here && here.runs === 1 ? "" : "s"} in this case</small></div><div class="sb">
        <select data-casepick>${opts}</select>
        <div class="g2" style="margin-top:6px">
          <div><label class="f">New case <span class="u">a folder under the work folder</span></label>
            <input type="text" data-casenew placeholder="case-02"></div>
          <div style="align-self:end"><button class="btn sm" data-casemake>${I("runs")}Create and open</button></div>
        </div>
        <div class="hint" style="margin-top:6px">Every analysis you run is written under <b class="code">${esc(c.current)}</b>, so repeat runs and variations of one study stay together.</div>
      </div></div>`;
  }

  async function useCase(name) {
    if (!name) return;
    try {
      const r = await api("POST", "/api/case", { name });
      state.case = r;
      toast(`Case: ${r.current}`);
    } catch (err) { toast("The case could not be opened: " + err.message, 8000); return; }
    renderLeft(); pollRuns();
  }

  function todayName() {
    const d = new Date(), p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
  }

  async function useWorkFolder(path) {
    if (!path) return;
    try {
      const r = await api("POST", "/api/workfolder", { path });
      state.wf = r;
      try { state.case = await api("GET", "/api/case"); } catch (e) { state.case = null; }
      toast(`Work folder: ${r.name} · ${r.runs} run${r.runs === 1 ? "" : "s"}`);
    } catch (err) { toast("The work folder could not be opened: " + err.message, 8000); return; }
    renderLeft(); renderRibbon(); pollRuns();
  }

  /* How the machine is shared out. Many small cases finish sooner side by side;
     one large case wants every core. Only the person at the keyboard knows
     which of the two they are doing, so it is set here rather than at start-up. */
  function machineHTML() {
    const s = state.settings || {};
    const cores = s.cores || (state.health && state.health.cores) || 1;
    const conc = s.concurrency || 1, th = s.threads || 1;
    const used = conc * th;
    return `<div class="sec"><div class="sh">${I("runs")}Machine<small>${cores} cores available</small></div><div class="sb">
        <div class="g2">
          <div><label class="f">Analyses at once <span class="u">parallel</span></label>
            <input type="number" min="1" max="${Math.max(cores, 1)}" step="1" data-set="concurrency" value="${conc}"></div>
          <div><label class="f">Cores each <span class="u">0 = auto</span></label>
            <input type="number" min="0" max="${4 * cores}" step="1" data-set="threads" value="${s.auto_threads ? 0 : th}"></div>
        </div>

        <div class="hint" style="margin-top:6px">Now: <b>${conc}</b> at a time × <b>${th}</b> core${th === 1 ? "" : "s"} = ${used} of ${cores}${used > cores ? " — oversubscribed, which slows every run down" : ""}.
          ${s.auto_threads ? "Automatic: all cores, shared equally by the analyses set to run at once; a run that goes alone takes them all." : "A fixed number of cores per analysis."} Inside a run the cores go to its independent solves, and the cores of a finished solve to those still running, so that none stays idle.</div>
        <div class="g2" style="margin-top:6px">
          <div><label class="f">Memory for parallel runs <span class="u">GB</span></label>
            <input type="number" min="0" step="any" data-set="mem_budget_gb" value="${s.mem_budget_auto ? "" : (s.mem_budget_gb ?? "")}" placeholder="${s.mem_budget_gb ? fmt(s.mem_budget_gb) + " (70 %)" : "70 % of RAM"}"></div>
          <div><label class="f">Installed RAM</label><div class="mono" style="padding:6px 0">${s.ram_gb ? fmt(s.ram_gb) + " GB" : "—"}</div></div>
        </div>
        ${(() => {
          const nmax = s.max_voxels ?? 0, n3 = nmax > 0 ? nmax ** 3 : 0;
          const gb = (b) => fmt(Math.round(n3 * b / 1e8) / 10);
          return `<div class="g2" style="margin-top:6px">
          <div><label class="f">Largest grid <span class="u">voxels per edge</span></label>
            <input type="number" min="0" step="10" data-set="max_voxels" value="${nmax}" placeholder="0"></div>
          <div><label class="f">Memory at that grid</label><div class="hint" style="padding:4px 0 2px;line-height:1.5">${n3 ? `Conduction <b>${gb(230)} GB</b><br>Elasticity <b>${gb(300)} GB</b>` : "no limit"}</div></div>
        </div>
        <div class="hint">The largest RVE edge in voxels for every solver (default 0: no limit, the memory check warns instead). A number caps the edge: a plan that needs more is held at it and says so; the memory shown is one solve on a grid of that size (Stokes flow takes about eight times the elasticity).</div>`;
        })()}
        <div class="hint">The runs in progress share this memory budget (empty: 70 % of the RAM; 0: no limit), so that parallel runs never page to disk. A run takes a place and builds its structure beside the others with only the structure's memory, then waits before its first solve until the memory of its solves fits: structures are built side by side, and the solves go together while they fit - a heavy one beside light ones, or one after another (an Accurate RVE of 470³ voxels reserves about 35 GB). A light solve may go ahead of a heavy one that does not fit yet, but never so far that the heavy one would not fit once the solves before it are done. A run that starts solving takes the cores the other solving runs leave free. The run list says which phase each run is in and what it waits for.</div>
        <div class="hint">A change applies to the next analysis to start; nothing running is disturbed. An analysis splits its cores between its independent solves (properties, directions, elastic load cases) and the threads inside each solve, and takes the split that finishes first: a PuMA FE solve runs about 4× faster on 14 threads, several solves side by side do more work per core.</div>
      </div></div>`;
  }

  function leftMaterial() {
    const f = state.form;
    if (!state.libSel || !mat(state.libSel)) state.libSel = f.matrix.material_id;
    const id = state.libSel, m = mat(id), base = state.byId[id], uses = usesOf(id);
    const q = (state.libFilter || "").trim().toLowerCase();
    const inCase = new Set([f.matrix.material_id, ...f.phases.flatMap((p) => [p.material_id, p.shell && p.shell.enabled ? p.shell.material_id : null])].filter(Boolean));
    const all = allMaterials().filter((x) => !q || `${x.name} ${groupLabel(groupOf(x))} ${x.note || ""}`.toLowerCase().includes(q));
    let list = "";
    for (const g of state.lib.groups.map((x) => x.id).concat(["custom"])) {
      const ms = all.filter((x) => groupOf(x) === g);
      if (!ms.length) continue;
      list += `<div class="mgrp">${esc(groupLabel(g))}</div>` + ms.map((x) => `<div class="prow m ${x.id === id ? "on" : ""}" data-libsel="${x.id}"><div class="nm">${esc(x.name)}${isOverride(x.id) ? ' <span class="chip">edited</span>' : ""}${isUserMat(x.id) ? ' <span class="chip">user</span>' : ""}<small>k ${kText(x.props)} · E ${fmt(x.props.E)} GPa · α ${fmt(x.props.alpha)} ppm/K · εr ${fmt(x.props.eps_r)}</small></div><span class="vf">${inCase.has(x.id) ? "in case" : ""}</span></div>`).join("");
    }
    const unset = (v) => v === undefined || v === null || v === "";
    const lrow = ([k, lab, unit]) => {
      const mod = base && !(unset(m.props[k]) && unset(base.props[k])) && Number(m.props[k]) !== Number(base.props[k]);
      return `<label class="prop"><span>${lab}<em>${unitTxt(unit)}</em></span><input type="number" step="any" class="${mod ? "mod" : ""}" data-lk="props.${k}" value="${m.props[k] ?? ""}" title="${base ? `library value ${base.props[k] ?? "not set"}` : ""}"></label>`;
    };
    const an = isAniso(m.props);
    const props = `<div class="props">` + PROPS.map(lrow).join("") + "</div>" +
      `<details class="optprops" ${an ? "open" : ""}><summary>Anisotropic thermal conductivity <span class="hint">(${an ? "on" : "off: k in every direction"})</span></summary>
        <label class="chk"><input type="checkbox" data-laniso ${an ? "checked" : ""}> Anisotropic k</label>
        ${an ? `<div class="props">${ANISO_PROPS.map(lrow).join("")}</div>` : ""}
        <div class="hint">k along the particle's own axes, turned with every particle in the thermal solve: a cuboid's edges (x = d, y = ly, z = lz) or the symmetry axis z of a spheroid, cylinder or platelet — an h-BN platelet conducts well in its plane (x, y) and poorly through its thickness (z). As the matrix, along the box axes. k above follows their mean, which the closed-form estimates use.</div></details>` +
      `<details class="optprops" open><summary>Moisture and glass transition <span class="hint">(optional; empty = not absorbing, no Tg)</span></summary><div class="props">${OPT_PROPS.map(lrow).join("")}</div></details>` +
      `<details class="optprops" ${TCR_PROPS.some(([k]) => !unset(m.props[k])) ? "open" : ""}><summary>Resistance with temperature <span class="hint">(optional; empty = constant conductivity)</span></summary><div class="props">${TCR_PROPS.map(lrow).join("")}</div>
        <div class="hint">σ(T) = σ / (1 + TCR (T − 20 °C)), σ the electrical conductivity above (at 20 °C): the Joule heating analysis. Metals about 0.004 1/K.</div></details>` +
      `<details class="optprops" ${CURE_PROPS.some(([k]) => !unset(m.props[k])) ? "open" : ""}><summary>Cure kinetics and viscosity rise <span class="hint">(optional; empty = the resin does not cure)</span></summary><div class="props">${CURE_PROPS.map(lrow).join("")}</div>
        <div class="hint">For the compression with cure. Kamal–Sourour kinetics dα/dt = (k₁ + k₂ α^m)(1 − α)^n with k_i = A_i exp(−E_i / RT), from isothermal or dynamic DSC; Castro–Macosko viscosity η = η₀(T) (α_g / (α_g − α))^(A + B α), which diverges at the gel point α_g (rheometry). η₀ is the resin's viscosity at the mould temperature (the viscosity analysis' flow model); its activation energy makes it change with the temperature of the cure.</div>
        <div class="props">${CURE2_PROPS.map(lrow).join("")}</div>
        <div class="hint">For the Curing analysis. Diffusion control divides the rate by 1 + exp(C (α − α<sub>c0</sub> − α<sub>cT</sub> T)), T in kelvin: a resin that turns to glass stops short of full conversion. Tg = Tg₀ + λ α (Tg₁ − Tg₀) / (1 − (1 − λ) α), Tg₁ the Tg above. The shrinkage before the resin carries load is taken up by flow; the part after it strains the part.</div></details>` +
      `<details class="optprops" ${SINT_PROPS.some(([k]) => !unset(m.props[k])) ? "open" : ""}><summary>Sintering <span class="hint">(optional; empty = the particles do not sinter)</span></summary><div class="props">${SINT_PROPS.map(lrow).join("")}</div>
        <div class="hint">For Domain → Particle arrangement → After sintering. D = D₀ exp(−Q / RT); δ is the thickness of the layer in which the atoms move along a surface or a grain boundary, so δD₀ carries m³/s. A material without lattice diffusion leaves it empty. The dihedral angle is the one between the two surfaces where a grain boundary meets them (150 if unknown). Published diffusion constants are those of clean dense metal; for a paste fit the rate factor in the Domain tab, or δD₀ and Q, to a measurement.</div></details>`;
    // keep the selected material in view inside the list
    setTimeout(() => {
      const box = $("#lbody .mlist"), on = box && $(".prow.on", box);
      if (on && (on.offsetTop < box.scrollTop || on.offsetTop + on.offsetHeight > box.scrollTop + box.clientHeight)) box.scrollTop = on.offsetTop - 60;
    }, 0);
    const caseRows = [{ label: "Matrix", e: f.matrix }].concat(f.phases.flatMap((p) => [{ label: p.name, e: p }].concat(p.shell && p.shell.enabled ? [{ label: `${p.name} (shell)`, e: p.shell }] : [])));
    return `<div class="sec"><div class="sh">${I("database")}Material library<div class="grow"></div><span class="hint">${allMaterials().length} materials</span></div><div class="sb">
        <input type="search" placeholder="Search by name, group or note" data-libfilter value="${esc(state.libFilter || "")}">
        <div class="plist mlist">${list || '<div class="hint" style="padding:8px">No material matches.</div>'}</div>
        <div class="row wrap" style="gap:6px"><button class="btn sm" data-act="libNew">${I("new")}New material</button><button class="btn sm" data-act="libDup">${I("duplicate")}Duplicate</button>
          <button class="btn sm" data-act="libExport">${I("save")}Export</button><label class="btn sm file">${I("open")}Import<input type="file" accept=".json" data-libimport></label></div>
        <div class="hint" style="margin-top:6px">Every material can be edited here, built-in or added. Edits are kept in this browser; Export writes them to a file that Import reads on another PC.</div></div></div>
      <div class="sec"><div class="sh">${I("matrix")}<span>${esc(m.name)}</span><div class="grow"></div>${isOverride(id) ? '<span class="chip">edited library entry</span>' : isUserMat(id) ? '<span class="chip">user material</span>' : '<span class="chip">library</span>'}</div><div class="sb">
        <label class="f">Name</label><input data-lk="name" value="${esc(m.name)}">
        ${isUserMat(id) ? `<label class="f">Group</label><select data-lk="group">${state.lib.groups.map((g) => `<option value="${g.id}" ${g.id === m.group ? "selected" : ""}>${esc(g.label)}</option>`).join("")}<option value="custom" ${!state.lib.groups.some((g) => g.id === m.group) ? "selected" : ""}>User materials</option></select>` : ""}
        <label class="f">Note or source</label><textarea data-lk="note" rows="${(m.note || "").length > 120 ? 4 : 2}">${esc(m.note || "")}</textarea>
        ${props}
        <div class="row wrap" style="gap:6px;margin-top:9px">${isOverride(id) ? `<button class="btn sm" data-act="libReset">${I("reset")}Restore library values</button>` : ""}${isUserMat(id) ? `<button class="btn sm danger" data-act="libDel">${I("delete")}Delete</button>` : ""}</div>
        <div class="hint" style="margin-top:6px">${base ? "Values that differ from the built-in library are highlighted. " : ""}${uses.length ? `Used in this case by <b>${uses.map((x) => esc(x.label)).join(", ")}</b>: a change applies there at once.` : "Not used in this case. The Structure tab assigns a material to the matrix and to every phase."}</div></div></div>
      <div class="sec"><div class="sh">${I("grains")}Materials in this case</div><div class="sb">
        <table class="grid"><tr><th>Region</th><th>Material</th><th class="n">k</th><th class="n">E</th><th class="n">α</th></tr>${caseRows.map((r) => `<tr class="click" data-libsel="${r.e.material_id}"><td>${esc(r.label)}</td><td>${esc((mat(r.e.material_id) || {}).name || r.e.material_id)}${differs(r.e) ? ' <span class="chip" title="This case carries its own values (from a preset or an older input)">own values</span>' : ""}</td><td class="n">${kText(r.e.props)}</td><td class="n">${fmt(r.e.props.E)}</td><td class="n">${fmt(r.e.props.alpha)}</td></tr>`).join("")}</table>
        <div class="hint" style="margin-top:6px">Which material each region uses is set on the Structure tab. A click on a row opens its material above.</div></div></div>
      <div class="note">${esc(state.lib.note)}</div>`;
  }

  function sizeLabel(shape) {
    return { network: "Ligament width", cube: "Edge length d", cuboid: "Edge a (d)", superellipsoid: "Length a (d)",
             polyhedron: "Circumscribed diameter d", spheroid: "Diameter d = 2a (x)" }[shape] || "Diameter d";
  }
  function shapePreview(ph) {
    const s = ph.size, W = 300, H = 84;
    let len = +s.d, dia = +s.d;
    if (ph.shape === "spheroid") len = +s.d * +s.aspect;
    if (ph.shape === "cylinder" || ph.shape === "spherocylinder") len = +s.length;
    if (ph.shape === "cuboid" || ph.shape === "superellipsoid") { len = +s.d; dia = +s.ly; }
    if (!(len > 0 && dia > 0)) return "";
    const k = Math.min((W - 40) / Math.max(len, 1e-9), (H - 16) / Math.max(dia, 1e-9));
    const w = len * k, h = dia * k, x = (W - w) / 2, y = (H - h) / 2;
    const st = 'fill="#cfe0f7" stroke="#0b62c4" stroke-width="1.5"';
    let body = "";
    if (ph.shape === "sphere") body = `<circle cx="${W / 2}" cy="${H / 2}" r="${h / 2}" ${st}/>`;
    else if (ph.shape === "spheroid") body = `<ellipse cx="${W / 2}" cy="${H / 2}" rx="${w / 2}" ry="${h / 2}" ${st}/>`;
    else if (ph.shape === "cylinder") body = `<rect x="${x}" y="${y}" width="${w}" height="${h}" ${st}/>`;
    else if (ph.shape === "spherocylinder") body = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${h / 2}" ${st}/>`;
    else if (ph.shape === "cube" || ph.shape === "cuboid") body = `<rect x="${x}" y="${y}" width="${w}" height="${h}" ${st}/>`;
    else if (ph.shape === "superellipsoid") body = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${Math.min(w, h) / 2 * Math.max(0.05, 2 / Math.max(+s.n || 2, 2))}" ${st}/>`;
    else if (ph.shape === "polyhedron") { const r = h / 2, cx = W / 2, cy = H / 2; const n = { tetrahedron: 3, octahedron: 4, dodecahedron: 5, icosahedron: 6, irregular: 7 }[s.poly] || 6;
      const pts = Array.from({ length: n }, (_, k) => { const a = 2 * Math.PI * k / n - Math.PI / 2; const rr = s.poly === "irregular" ? r * (0.75 + 0.25 * ((k * 37) % 7) / 6) : r; return `${cx + rr * Math.cos(a)},${cy + rr * Math.sin(a)}`; }).join(" ");
      body = `<polygon points="${pts}" ${st}/>`; }
    else body = `<path d="M30 56 C70 10 110 76 150 38 S230 10 270 48 C230 78 190 38 150 70 S60 82 30 56Z" ${st}/>`;
    let shell = "";
    // The engine takes d as the particle inside the shell and adds the shell
    // outside it (outer diameter d + 2t). The sketch shows the complete particle
    // with the core at its true share, rather than cutting the shell out of d.
    if (ph.shell && ph.shell.enabled && ph.shape === "sphere") {
      const t = Math.max(+ph.shell.thickness || 0, 0), d = Math.max(+s.d || 0, 1e-9);
      shell = `<circle cx="${W / 2}" cy="${H / 2}" r="${h / 2 * d / (d + 2 * t)}" fill="#fff" stroke="#6e7781" stroke-dasharray="3 2"/>`;
    }
    const shT = ph.shell && ph.shell.enabled ? +ph.shell.thickness || 0 : 0;
    const txt = ph.shape === "network" ? `ligament width ${s.d} ${u(s.unit)}` : `d ${s.d} ${u(s.unit)}` + (ph.size_basis === "volume" && ph.shape !== "sphere" ? " (volume-equivalent)" : "")
      + (ph.shape === "spheroid" ? ` · c/a ${s.aspect}` + (+s.aspect_y && +s.aspect_y !== 1 ? ` · b/a ${s.aspect_y}` : "") : "") + (["cylinder", "spherocylinder"].includes(ph.shape) ? ` · L ${s.length} ${u(s.unit)}` : "")
      + (["cuboid", "superellipsoid"].includes(ph.shape) ? ` × ${s.ly} × ${s.lz} ${u(s.unit)}` : "") + (ph.shape === "superellipsoid" ? ` · n ${s.n}` : "")
      + (ph.shape === "polyhedron" ? ` · ${(POLY_KINDS[s.poly] || "").toLowerCase()}` : "")
      + (shT > 0 && ph.shape !== "network" ? ` · outer ${fmt(+s.d + 2 * shT)} ${u(s.unit)}` : "");
    return `<svg viewBox="0 0 ${W} ${H + 16}" width="100%">${body}${shell}<text x="${W / 2}" y="${H + 12}" font-size="11" text-anchor="middle" fill="#424a53">${esc(txt)}</text></svg>`;
  }
  function phaseEditor(i) {
    const ph = state.form.phases[i];
    if (!ph) return "";
    const isNet = ph.shape === "network", m = mat(ph.material_id), vd = isVoid(ph), un = u(ph.size.unit);
    const orientable = !isNet && ph.shape !== "sphere", sh = ph.shell || {};
    const col = phaseColors()[i];
    return `<div class="sec"><div class="sh" style="--ic:${col}">${I(SHAPES[ph.shape].icon)}<span>${esc(ph.name)}</span><div class="grow"></div>
        <button class="btn sm" data-act="dup" title="Duplicate">${I("duplicate")}</button><button class="btn sm danger" data-act="del" title="Delete">${I("delete")}</button></div><div class="sb">
      <label class="f">Name</label><input data-k="phases.${i}.name">
      <label class="f">Material ${vd ? '<span class="u">pore space (gas)</span>' : ""}</label><select data-mat="phases.${i}">${materialOptions(ph.material_id)}</select>
      <div class="row wrap" style="gap:6px;margin-top:4px">${vd ? `<span class="chip" style="--ic:var(--c-flow)">${I("pores")}Pore phase — its geometry is the pore shape</span>` : `<button class="btn sm" data-act="makePore" title="Set the material of this phase to Air: its geometry becomes pore space">${I("pores")}Make it pore space (Air)</button>`}</div>
      <label class="f">Shape</label><div class="shapes">${Object.entries(SHAPES).map(([k, s]) => `<button class="shape ${ph.shape === k ? "on" : ""}" data-shape="${k}" title="${s.hint}">${I(s.icon)}<span>${s.label}</span></button>`).join("")}</div>
      <div class="hint" style="margin-top:3px">${SHAPES[ph.shape].hint}</div>
      ${!isNet ? `<div class="subh">Placement</div><select data-k="phases.${i}.section.mode"><option value="whole">Whole RVE (default)</option><option value="section">A section of the RVE</option></select>
        ${(ph.section || {}).mode === "section" ? secFields(`phases.${i}.section`) + `<div class="hint">The filler lies only in ${secTxt(ph.section)} of the RVE's edge (every particle wholly inside), and its content is the <b>vol % of that section</b>. Fillers in sections and fillers over the whole RVE are not mixed: place every filler in a section, or none; fillers that share a slab share the section.</div>` : ""}` : ""}
      <div class="g2">
        <div><label class="f">Content${(ph.section || {}).mode === "section" ? ' <span class="u">of its section</span>' : ""}</label><div class="row uin"><input type="number" step="any" data-k="phases.${i}.fraction.value" data-num><select data-k="phases.${i}.fraction.basis"><option value="vol">vol %</option><option value="wt">wt %</option></select></div></div>
        <div><label class="f">Length unit</label><select data-k="phases.${i}.size.unit"><option value="nm">nm</option><option value="um">µm</option><option value="mm">mm</option></select></div>
        <div><label class="f">${sizeLabel(ph.shape)} <span class="u">${un}</span></label><input type="number" step="any" data-k="phases.${i}.size.d" data-num></div>
        ${ph.shape === "spheroid" ? `<div><label class="f">Aspect ratio c/a <span class="u">z</span></label><input type="number" step="any" data-k="phases.${i}.size.aspect" data-num></div>
          <div><label class="f">Aspect ratio b/a <span class="u">y · 1 = of revolution</span></label><input type="number" step="any" data-k="phases.${i}.size.aspect_y" data-num placeholder="1"></div>` : ""}
        ${["cylinder", "spherocylinder"].includes(ph.shape) ? `<div><label class="f">Total length <span class="u">${un}</span></label><input type="number" step="any" data-k="phases.${i}.size.length" data-num></div>` : ""}
        ${["cuboid", "superellipsoid"].includes(ph.shape) ? `<div><label class="f">Edge b <span class="u">${un}</span></label><input type="number" step="any" data-k="phases.${i}.size.ly" data-num></div>
          <div><label class="f">Edge c <span class="u">${un}</span></label><input type="number" step="any" data-k="phases.${i}.size.lz" data-num></div>` : ""}
        ${ph.shape === "superellipsoid" ? `<div><label class="f">Blockiness n <span class="u">2 … 40</span></label><input type="number" step="any" data-k="phases.${i}.size.n" data-num></div>` : ""}
        ${ph.shape === "polyhedron" ? `<div><label class="f">Polyhedron</label><select data-k="phases.${i}.size.poly">${Object.entries(POLY_KINDS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></div>` : ""}
        ${ph.shape === "polyhedron" && ph.size.poly === "irregular" ? `<div><label class="f">Vertices per grain</label><input type="number" step="1" data-k="phases.${i}.size.n_vertices" data-num></div>
          <div><label class="f">Shape variants <span class="u">0 = one per grain</span></label><input type="number" step="1" min="0" max="20000" data-k="phases.${i}.size.variants" data-num></div>` : ""}
        ${!isNet && ph.shape !== "sphere" ? `<div><label class="f">The size d is</label><select data-k="phases.${i}.size_basis"><option value="shape">${esc(sizeLabel(ph.shape).replace(/ d( = 2a \(x\))?$/, ""))} of the shape</option><option value="volume">Volume-equivalent diameter</option></select></div>` : ""}
        ${!isNet ? `<div><label class="f">Size distribution${(SECONDARY[ph.shape] || []).length ? " of d" : ""}</label><select data-k="phases.${i}.dist.type"><option value="mono">Monodisperse</option><option value="normal">Normal</option><option value="lognormal">Log-normal</option><option value="table">Measured (PSA file)</option></select></div>` : ""}
        ${orientable ? `<div><label class="f">Orientation</label><select data-k="phases.${i}.orientation.mode"><option value="iso">Random 3D</option><option value="x">Aligned with x</option><option value="y">Aligned with y</option><option value="z">Aligned with z</option><option value="xy">Random in the xy plane</option></select></div>
          <div><label class="f">Orientation spread <span class="u">°</span></label><input type="number" step="any" data-k="phases.${i}.orientation.spread_deg" data-num></div>` : ""}
        ${!isNet && !ph.overlap ? `<div><label class="f">Minimum gap <span class="u">× d</span></label><input type="number" step="0.01" data-k="phases.${i}.gap_frac" data-num></div>` : ""}
        ${["spheroid", "cylinder", "cuboid", "superellipsoid"].includes(ph.shape) && !vd ? `<div><label class="f">Stacked platelets <span class="u">layers</span></label><input type="number" min="1" max="100" step="1" data-k="phases.${i}.stack_layers" data-num placeholder="1"></div>` : ""}
      </div>
      ${ph.shape === "polyhedron" && ph.size_basis !== "volume" ? `<div class="hint">d is the circumscribed diameter: ${(ph.size || {}).poly === "irregular" ? "irregular grains fill 12–25 % of their circumscribed sphere, so their volume-equivalent diameter is about 0.5–0.6 d (d 3 µm: about 1.65 µm)" : "a polyhedron's volume-equivalent diameter is below d (an octahedron 0.68 d, an icosahedron 0.85 d)"}. A powder size from laser diffraction or image analysis is a volume-equivalent diameter: choose "Volume-equivalent diameter" above for it. Grain analysis and the realised sizes report both.</div>` : ""}
      ${!isNet && ph.shape !== "sphere" && ph.size_basis === "volume" ? `<div class="hint">d is the diameter of the sphere of the same volume (as laser diffraction and image analysis report a size): every particle drawn is scaled to the volume of its drawn size, the dimensions without a distribution of their own following d. Grain analysis reports both this size and the shape's own d.</div>` : ""}
      ${!isNet ? distBlock(ph, i, un) + dimDistBlock(ph, i, un) + (ph.shape !== "sphere" || ((ph.dist || {}).type || "mono") !== "mono" ? `<div data-live="dimexp" data-i="${i}">${dimExpHtml(i)}</div>` : "") : ""}
      ${["spheroid", "cylinder", "cuboid", "superellipsoid"].includes(ph.shape) && !vd && (+ph.stack_layers || 1) > 1 ? `<div class="hint">Each particle is a stack of ${+ph.stack_layers} platelets bonded face to face along its own z axis (its thickness: edge c of a box, the axis of a spheroid or disc). Through the thickness the thermal solve puts the ${+ph.stack_layers} layers and ${+ph.stack_layers - 1} plate–plate contacts R<sub>c</sub> in series; in the plane the platelets conduct side by side.</div>` : ""}
      ${!vd ? `<div class="subh">Interfacial thermal resistance</div><div class="g2">
          <div><label class="f">R<sub>int</sub> filler–matrix <span class="u">m²K/W</span></label><input type="number" step="any" data-k="phases.${i}.r_int" data-num></div>
          ${!isNet ? `<div><label class="f">R<sub>c</sub> filler–filler <span class="u">m²K/W</span></label><input type="number" step="any" data-k="phases.${i}.r_contact" data-num></div>` : ""}
          ${!isNet ? `<div><label class="f">Electrical contact R<sub>c,e</sub> <span class="u">Ω·m²</span></label><input type="number" step="any" data-k="phases.${i}.rc_elec" data-num title="Resistance per area of the faces where two particles touch, in the electrical solve: the constriction and the film (oxide, binder) between them. Empty or 0: touching particles conduct fully."></div>` : ""}</div>
        <div class="hint">Kapitza resistance of the particles' surface (thermal conductivity only); it also acts on both sides of the resin film between two touching particles. Typical values 1e-9 … 1e-7 m²K/W (boundary conductance 1e9 … 1e7 W/m²K). A filler smaller than the critical radius R<sub>int</sub>·k<sub>matrix</sub>${ph.r_int > 0 ? ` = <b>${fmt(ph.r_int * (+state.form.matrix.props.k || 0) * 1e6)} µm</b>` : ""} no longer raises k. R<sub>c</sub> is what else lies in the contact of two particles, an oxide or a gap.</div>` : ""}
      ${orientable ? '<div class="hint">A platelet (c/a &lt; 1) aligned with z lies in the xy plane; a fibre randomly oriented in the xy plane lies in plane.</div>' : ""}
      ${!isNet ? `<label class="chk"><input type="checkbox" data-k="phases.${i}.overlap"> Overlap permitted (agglomerates, fibre networks)</label>` : ""}
      ${!isNet ? `<label class="chk"><input type="checkbox" data-k="phases.${i}.shell.enabled"> Coating or hollow shell</label>` : ""}
      ${!isNet && sh.enabled ? `<div class="g2"><div><label class="f">Shell thickness <span class="u">${un}</span></label><input type="number" step="any" data-k="phases.${i}.shell.thickness" data-num></div>
          <div><label class="f">Shell material</label><select data-mat="phases.${i}.shell">${materialOptions(sh.material_id)}</select></div></div>
          ${(ph.dist || {}).type && (ph.dist || {}).type !== "mono" ? `<label class="chk"><input type="checkbox" data-k="phases.${i}.shell.scale_with_size"> Wall scales with particle size (constant t/R)</label>
          <div class="hint">${sh.scale_with_size ? `The thickness above belongs to a particle of the nominal diameter; every other particle keeps the same wall-to-radius ratio, so all share one hollow fraction — as in one density grade of glass bubbles.` : `Every particle gets the same wall, so small particles are relatively thick-walled and large ones mostly air.`}</div>` : ""}
          <div class="hint">The sizes above are the particle <b>inside</b> the shell; the shell is added outside it${ph.shape === "polyhedron" ? " (every face moves out by the thickness)" : `, so the outer size is d + 2 × thickness = <b>${fmt(+(ph.size || {}).d + 2 * (+sh.thickness || 0))} ${un}</b>`}. A hollow particle quoted by its outer size needs d = outer − 2 × wall. Hollow particles: phase material Air, shell material SiO₂. The content refers to the complete particle, shell included.</div>
          <details class="more"><summary>Shell properties · ${esc((mat(sh.material_id) || {}).name || "")}</summary>${matSummary(`phases.${i}.shell`, sh)}</details>` : ""}
      <details class="more"><summary>Properties · ${esc(m ? m.name : "")}</summary>${m && m.note ? `<div class="hint">${esc(m.note)}</div>` : ""}${matSummary(`phases.${i}`, ph)}</details>
      <div class="preview">${shapePreview(ph)}</div>
    </div></div>`;
  }
  /* The size distribution of a phase. The generator draws factors of the
     nominal size with a number mean of 1, so the nominal size is the number
     mean; a log-normal may be entered by its number median or by the volume
     D50 of laser diffraction instead, and cut at bounds; a measured PSD (a
     CSV or text file of diameter and value per channel or cumulative, by
     volume or by number) replaces the nominal size by its number mean. The
     chart shows what will be drawn (from the server's plan). */
  function distBlock(ph, i, un) {
    const d = ph.dist || {}, t = d.type || "mono";
    if (t === "mono") return "";
    if ((t === "normal" || t === "lognormal") && (d.std === undefined || d.std === null || d.std === "")) {
      // a form of v5.3.0 or earlier gave the coefficient of variation: the
      // same distribution as a standard deviation in the phase's unit
      const dd = +((ph.size || {}).d) || 0;
      d.std = +(dd * (d.cv === undefined || d.cv === null || d.cv === "" ? 0.25 : +d.cv)).toPrecision(4);
      delete d.cv;
    }
    const stats = `<div data-live="psdstats" data-i="${i}">${psdStatsHtml(i)}</div>`;
    const chart = `<canvas class="chart" data-psd="${i}" style="height:170px"></canvas>`;
    const bounds = `<div class="g2"><div><label class="f">Lower bound <span class="u">${t === "table" ? esc(d.unit || "um").replace("um", "µm") : un}</span></label><input type="number" step="any" min="0" data-k="phases.${i}.dist.d_min" data-num placeholder="${t === "table" ? "none" : "−2σ"}"></div>
        <div><label class="f">Upper bound <span class="u">${t === "table" ? esc(d.unit || "um").replace("um", "µm") : un}</span></label><input type="number" step="any" min="0" data-k="phases.${i}.dist.d_max" data-num placeholder="${t === "table" ? "none" : "+2σ"}"></div></div>`;
    const finesSel = `<label class="f">Sizes below the lower bound</label><select data-k="phases.${i}.dist.fines"><option value="matrix">In the matrix, as fines (two-scale)</option><option value="spread">Drawn as the sizes above it</option></select>
        <div class="hint">Fines: the particles smaller than the lower bound stay a fine suspension in the resin between the drawn particles - an effective matrix with their own interfacial resistance - and the drawn particles keep their own share of the content. Without a lower bound nothing is cut.</div>`;
    if (t === "lognormal") {
      return `<div class="subh">Log-normal size distribution</div>
        <div class="g2"><div><label class="f">Standard deviation <span class="u">${un}</span></label><input type="number" step="any" min="0" data-k="phases.${i}.dist.std" data-num></div>
          <div><label class="f">Parameters of ln d</label><div class="hint" style="padding:4px 0 2px;line-height:1.5" data-live="lnpar" data-i="${i}">${lnParHtml(i)}</div></div></div>
        ${bounds}${finesSel}
        <div class="hint">The diameter entered above is the <b>mean</b> (by number) and this its <b>standard deviation</b>; ln d is normally distributed with σ = √ln(1 + (std/mean)²) and μ = ln(mean) − σ²/2 (the median is e^μ). Without bounds the distribution is cut at μ ± 2σ, which narrows the standard deviation drawn by about 12 %; bounds cut it where they are instead.</div>
        ${chart}${stats}`;
    }
    if (t === "normal") {
      const dd = +((ph.size || {}).d) || 0, sd = +d.std || 0;
      return `<div class="subh">Normal size distribution</div>
        <div class="g2"><div><label class="f">Standard deviation <span class="u">${un}</span></label><input type="number" step="any" min="0" data-k="phases.${i}.dist.std" data-num></div>
          <div><label class="f">Parameters of d</label><div class="hint" style="padding:4px 0 2px;line-height:1.5" data-live="npar" data-i="${i}">${nParHtml(i)}</div></div></div>
        ${bounds}${finesSel}
        <div class="hint">The diameter itself follows a normal distribution: the diameter entered above is its <b>mean</b> (by number) and this its <b>standard deviation</b>. Without bounds it is cut at the mean ± 2σ (${dd > 0 && sd > 0 ? `${fmt(Math.max(dd - 2 * sd, 0.05 * dd))} to ${fmt(dd + 2 * sd)} ${un}` : "—"}), which narrows the standard deviation drawn by about 12 %; bounds cut it where they are instead. It never draws below 5 % of the mean: with a standard deviation above half the mean the lower cut is there, and the mean drawn lies a little above the one entered.</div>
        ${chart}${stats}`;
    }
    const rows = (d.d || []).length;
    return `<div class="subh">Measured size distribution</div>
      <div class="row wrap" style="gap:8px;align-items:center"><label class="btn sm">${I("open")}Load CSV or TXT<input type="file" accept=".csv,.txt,.tsv,.dat" data-psdfile="${i}" hidden></label>
        <span class="hint">${rows ? `${esc(d.file || "table")} · ${rows} rows` : "No file loaded"}</span></div>
      <div class="g2"><div><label class="f">Values by</label><select data-k="phases.${i}.dist.basis"><option value="volume" ${d.basis !== "number" ? "selected" : ""}>Volume (laser)</option><option value="number" ${d.basis === "number" ? "selected" : ""}>Number (count)</option></select></div>
        <div><label class="f">Values are</label><select data-k="phases.${i}.dist.form"><option value="auto" ${!d.form || d.form === "auto" ? "selected" : ""}>Detect</option><option value="differential" ${d.form === "differential" ? "selected" : ""}>% per channel</option><option value="cumulative" ${d.form === "cumulative" ? "selected" : ""}>Cumulative % passing</option></select></div></div>
      <div class="g2"><div><label class="f">Diameters in</label><select data-k="phases.${i}.dist.unit"><option value="nm" ${d.unit === "nm" ? "selected" : ""}>nm</option><option value="um" ${!d.unit || d.unit === "um" ? "selected" : ""}>µm</option><option value="mm" ${d.unit === "mm" ? "selected" : ""}>mm</option></select></div>
        <div><label class="f">Columns</label><select data-k="phases.${i}.dist.cols"><option value="auto" ${!d.cols || d.cols === "auto" ? "selected" : ""}>Detect${d.cols_used && (!d.cols || d.cols === "auto") ? (d.cols_used === "vd" ? " (percentage, diameter)" : " (diameter, percentage)") : ""}</option><option value="dv" ${d.cols === "dv" ? "selected" : ""}>Diameter, percentage</option><option value="vd" ${d.cols === "vd" ? "selected" : ""}>Percentage, diameter</option></select></div></div>
      ${bounds}${finesSel}
      <div class="hint">Two columns: <b>diameter, then percentage</b> (a third column and header lines are ignored); separators comma, semicolon, tab or space. A file with the percentage first is recognised by its header or by its values; set Columns where it is not. The particles are drawn from this distribution - a volume distribution is turned into numbers by d³ - and the size entered above is replaced by its number mean, the other lengths of the shape scaling with it.</div>
      ${rows ? chart + stats : ""}`;
  }
  // The dimensions that may have a size distribution of their own (5.6.6, shapes.SECONDARY), each independent
  // of d: without one a length scales with d (the shape stays similar) and an aspect ratio stays as entered.
  const SECONDARY = { spheroid: ["aspect", "aspect_y"], cylinder: ["length"], spherocylinder: ["length"], cuboid: ["ly", "lz"], superellipsoid: ["ly", "lz"] };
  function dimLabel(shape, key) {
    if (shape === "superellipsoid" && (key === "ly" || key === "lz")) return key === "ly" ? "Axis b" : "Axis c";
    if (shape === "spherocylinder" && key === "length") return "Total length";
    return { aspect: "Aspect ratio c/a", aspect_y: "Aspect ratio b/a", length: "Length", ly: "Edge b", lz: "Edge c" }[key] || key;
  }
  function dimDistBlock(ph, i, un) {
    const keys = SECONDARY[ph.shape] || [];
    if (!keys.length) return "";
    ph.dists = ph.dists || {};
    const rows = keys.map((key) => {
      if (!ph.dists[key]) ph.dists[key] = { type: "same" };
      const dd = ph.dists[key], t = dd.type || "same", ratio = key.startsWith("aspect");
      const nom = +((ph.size || {})[key] || (key === "aspect_y" ? 1 : 0)), uu = ratio ? "–" : un, lab = dimLabel(ph.shape, key);
      if ((t === "normal" || t === "lognormal") && (dd.std === undefined || dd.std === null || dd.std === "")) dd.std = +((ratio ? 0.1 : 0.25) * nom).toPrecision(3);
      let body = "";
      if (t === "normal" || t === "lognormal") {
        body = `<div><label class="f">Standard deviation <span class="u">${uu}</span></label><input type="number" step="any" min="0" data-k="phases.${i}.dists.${key}.std" data-num></div>
          <div><label class="f">Lower bound <span class="u">${uu}</span></label><input type="number" step="any" min="0" data-k="phases.${i}.dists.${key}.d_min" data-num placeholder="${t === "lognormal" ? "μ − 2σ" : "mean − 2σ"}"></div>
          <div><label class="f">Upper bound <span class="u">${uu}</span></label><input type="number" step="any" min="0" data-k="phases.${i}.dists.${key}.d_max" data-num placeholder="${t === "lognormal" ? "μ + 2σ" : "mean + 2σ"}"></div>`;
      } else if (t === "table") {
        const n = (dd.d || []).length;
        body = `<div><label class="f">File</label><div class="row wrap" style="gap:6px;align-items:center"><label class="btn sm">${I("open")}Load CSV or TXT<input type="file" accept=".csv,.txt,.tsv,.dat" data-psdfile="${i}:${key}" hidden></label><span class="hint">${n ? `${esc(dd.file || "table")} · ${n} rows` : "No file loaded"}</span></div></div>
          <div><label class="f">Values by</label><select data-k="phases.${i}.dists.${key}.basis"><option value="number">Number (count)</option><option value="volume">Volume</option></select></div>
          <div><label class="f">Values are</label><select data-k="phases.${i}.dists.${key}.form"><option value="auto">Detect</option><option value="differential">% per channel</option><option value="cumulative">Cumulative % passing</option></select></div>
          ${ratio ? "" : `<div><label class="f">Lengths in</label><select data-k="phases.${i}.dists.${key}.unit"><option value="nm">nm</option><option value="um">µm</option><option value="mm">mm</option></select></div>`}
          <div><label class="f">Columns</label><select data-k="phases.${i}.dists.${key}.cols"><option value="auto">Detect</option><option value="dv">Value, percentage</option><option value="vd">Percentage, value</option></select></div>`;
        if (!dd.basis) dd.basis = "number";
        if (!dd.form) dd.form = "auto";
        if (!dd.cols) dd.cols = "auto";
        if (!ratio && !dd.unit) dd.unit = "um";
      }
      const shown = t === "normal" || t === "lognormal" || (t === "table" && (dd.d || []).length);
      return `<div class="g2"><div><label class="f">${lab}${ratio ? "" : ` <span class="u">${fmt(nom)} ${un}</span>`}</label><select data-k="phases.${i}.dists.${key}.type"><option value="same">${ratio ? "As entered, the same for every particle" : "Scales with d (the shape stays similar)"}</option><option value="normal">Normal, independent of d</option><option value="lognormal">Log-normal, independent of d</option><option value="table">Measured, independent of d (file)</option></select></div>${body}</div>
        ${shown ? `<canvas class="chart" data-psd="${i}:${key}" style="height:150px"></canvas><div data-live="dimstats" data-i="${i}:${key}">${dimStatsHtml(i, key)}</div>` : ""}`;
    }).join("");
    return `<div class="subh">Distributions of the other dimensions</div>${rows}
      <div class="hint">A dimension with a distribution of its own is drawn independently of d (a fibre's length and its diameter, a platelet's thickness and its width); the value entered above is its mean by number${ph.shape === "spheroid" ? ", and an aspect ratio multiplies each particle's own a" : ""}. Without one, ${ph.shape === "spheroid" ? "the aspect ratios are the same for every particle" : "it scales with d, so that every particle has the same proportions"}, as before 5.6.6.</div>`;
  }
  function dimStatsHtml(i, key) {
    if (state.planErrors && state.planErrors.length) return "";
    const pp = state.plan && state.plan.phases && state.plan.phases[+i], sm = pp && (pp.dists || {})[key];
    if (!sm) return `<div class="hint">Computing the distribution…</div>`;
    const un = key.startsWith("aspect") ? "" : " µm";
    return `<div class="hint">Drawn (by number): mean <b>${fmt(sm.number_mean)}${un}</b>, standard deviation <b>${fmt(sm.std)}${un}</b> (CV ${fmt(sm.cv)}), median ${fmt(sm.number_median)}${un}, from ${fmt(sm.d_min)} to ${fmt(sm.d_max)}${un}.</div>`;
  }
  // every dimension of the particles the generator draws for a phase, from the plan
  function dimExpHtml(i) {
    if (state.planErrors && state.planErrors.length) return "";
    const dims = state.plan && state.plan.phases && state.plan.phases[i] && state.plan.phases[i].dims;
    if (!dims) return "";
    const ph = state.form.phases[i] || {}, un = (d) => (d.unit === "um" ? " µm" : "");
    // narrow panel: mean, CV and the medians by number and by volume (the Result Viewer shows the rest)
    const rows = dims.map((d) => [esc(d.label) + `<span class="hint">${un(d)}</span>`, fmt(d.number_mean), fmt(d.cv), fmt(d.d50), fmt(d.d50v)]);
    return `<div class="subh">What the generator draws</div>${tbl(["Dimension", "Mean", "CV", "D50", "D50 vol."], rows)}
      <div class="hint">${fmt(dims[0].count)} particles drawn as the generator draws them${ph.shell && ph.shell.enabled ? " (without the shell)" : ""}; by number unless stated, the volume-weighted mean being D[4,3] for a diameter. Once the structure is generated, the Result Viewer sets the particles it holds against these (Particle sizes, or Grain analysis), and particles.csv and psa.csv hold both.</div>`;
  }
  // A measured PSD file: the diameter in the first numeric column and its
  // percentage in the second. A file the other way round (percentage first)
  // is recognised by its header ("%", "vol", "cum", "pass" against "diameter",
  // "size", "µm") or, without one, by its values: diameters rise or fall
  // steadily, in nearly constant ratios, where percentages do not, and they
  // stay within 0-100. The Columns setting overrides the detection.
  function psdOrder(a, b, header) {
    const h = (header || []).map((x) => String(x).toLowerCase());
    const isD = (x) => /diam|size|\bd\b|µm|\bum\b|\bnm\b|micron/.test(x), isP = (x) => /%|perc|vol|cum|pass|freq|q3|q0|value|chan/.test(x);
    if (h.length >= 2) {
      if (isD(h[0]) && !isD(h[1])) return "dv";
      if (isD(h[1]) && !isD(h[0])) return "vd";
      if (isP(h[0]) && !isP(h[1])) return "vd";
      if (isP(h[1]) && !isP(h[0])) return "dv";
    }
    const score = (c) => {
      let sc = 0;
      const inc = c.every((x, k) => !k || x > c[k - 1]), dec = c.every((x, k) => !k || x < c[k - 1]);
      if (inc || dec) sc += 2;
      if (c.every((x) => x > 0)) {
        const lr = c.slice(1).map((x, k) => Math.log(x / c[k]));
        const m = lr.reduce((t, x) => t + x, 0) / lr.length, sd = Math.sqrt(lr.reduce((t, x) => t + (x - m) ** 2, 0) / lr.length);
        if (Math.abs(m) > 1e-9 && sd < 0.2 * Math.abs(m)) sc += 2;
      } else sc -= 3;                                   // a diameter is never zero
      const sum = c.reduce((t, x) => t + x, 0), mx = Math.max(...c);
      if (c.every((x) => x >= 0 && x <= 100.5) && ((sum > 90 && sum < 110) || (mx > 95 && mx <= 100.5))) sc -= 2;
      return sc;
    };
    return score(b) > score(a) ? "vd" : "dv";
  }
  function psdColumns(a, b, order) {
    const [dd, vv] = order === "vd" ? [b, a] : [a, b];
    const d = [], v = [];
    dd.forEach((x, k) => { if (x > 0) { d.push(x); v.push(vv[k]); } });
    return { d, v };
  }
  function readPsdFile(input) {
    // "i" the size d of phase i, "i:key" one of its other dimensions (SECONDARY)
    const [is_, key] = String(input.dataset.psdfile).split(":"), i = +is_, f = input.files && input.files[0];
    if (!f) return;
    const rd = new FileReader();
    rd.onload = () => {
      const a = [], b = [];
      let header = null;
      String(rd.result).split(/\r?\n/).forEach((line) => {
        const cells = line.trim().split(/[,;\t ]+/).map((c) => c.replace(",", ".")).filter((c) => c !== "");
        if (cells.length < 2) return;
        const x = Number(cells[0]), y = Number(cells[1]);
        if (isFinite(x) && isFinite(y)) { a.push(x); b.push(y); }
        else if (!a.length) header = line.trim().split(/[,;\t]+|\s{2,}/).filter((c) => c !== "");
      });
      const ph = state.form.phases[i];
      const cur = key ? ((ph.dists || {})[key] || {}) : (ph.dist || {});
      const want = cur.cols || "auto";
      const order = want === "auto" ? psdOrder(a, b, header) : want;
      const { d, v } = psdColumns(a, b, order);
      if (d.length < 2) { toast("No two numeric columns (value, percentage) were found in this file."); return; }
      const nd = Object.assign({ type: "table", basis: key ? "number" : "volume", form: "auto", unit: "um" }, cur,
        { type: "table", d, v, file: f.name, cols_used: order, raw: { a, b, header } });
      if (key) { ph.dists = ph.dists || {}; ph.dists[key] = nd; } else ph.dist = nd;
      saveForm(); renderLeft(); schedulePlan(0);
      const what = key ? "value" : "diameter";
      toast(`${d.length} rows read from ${f.name}: ${order === "vd" ? `percentage in the first column, ${what} in the second` : `${what} in the first column, percentage in the second`}.`);
    };
    rd.readAsText(f);
  }
  // the Columns setting changed after a file was read: its columns again
  function psdReorder(i, key) {
    const ph = state.form.phases[i], d0 = ph && (key ? (ph.dists || {})[key] : ph.dist);
    if (!d0 || !d0.raw) return;
    const want = d0.cols || "auto";
    const order = want === "auto" ? psdOrder(d0.raw.a, d0.raw.b, d0.raw.header) : want;
    const { d, v } = psdColumns(d0.raw.a, d0.raw.b, order);
    if (d.length >= 2) Object.assign(d0, { d, v, cols_used: order });
  }
  // the preview of each size distribution: number and volume density over log d
  // Parts of the Structure and Domain panels that follow the plan or other
  // inputs. They hold no inputs and are refreshed in place whenever a plan
  // arrives or a value changes, so that they follow the typing at once while
  // the field being typed in keeps its focus (a whole redraw waited for the
  // focus to leave the panel: the size statistics and the recommended RVE
  // stayed as they were until another field was clicked)
  const LIVEF = {
    psdstats: (i) => psdStatsHtml(i), lnpar: (i) => lnParHtml(i), npar: (i) => nParHtml(i),
    dimstats: (k) => dimStatsHtml(...String(k).split(":")), dimexp: (i) => dimExpHtml(i),
    domrec: () => domRecHtml(), domchecks: () => domChecksHtml(), filmgrid: () => filmGridHtml(), gridtxt: () => gridTxtHtml(),
    doedom: () => doeDomHtml(), ovshare: () => ovShareAutoHtml(),
  };
  function doeDomHtml() {
    const pl = state.plan && state.plan.plan, rv = state.form.rve;
    return pl ? `${pl.film ? `thin film ${fmt(pl.T_um)} µm thick, lateral edge` : "periodic bulk, edge"} ${fmt(pl.L_um)} µm, voxel ${fmt(pl.h_um)} µm (${rv.auto ? `automatic, ${rv.quality}` : "manual grid"})` : "planning…";
  }
  function refreshLive() {
    $$("#lbody [data-live]").forEach((el) => {
      const fn = LIVEF[el.dataset.live];
      if (!fn) return;
      const a = el.dataset.i;
      const h = fn(a === undefined ? undefined : /^\d+$/.test(a) ? +a : a);
      if (el.innerHTML !== h) el.innerHTML = h;
    });
    drawPsd();
  }
  function psdStatsHtml(i) {
    if (state.planErrors && state.planErrors.length) return `<div class="note warn">The chart and the statistics wait for a valid input: ${esc(state.planErrors[0])}</div>`;
    const sum = state.plan && state.plan.phases && state.plan.phases[i] && state.plan.phases[i].dist;
    if (!sum) return `<div class="hint">Computing the distribution…</div>`;
    const cut = [];
    if (sum.vol_below > 0) cut.push(sum.fines_mode === "matrix" && sum.fines_vf > 0
      ? `<b>${fmt(100 * sum.vol_below)} %</b> of its volume lies below the lower bound and stays in the matrix as fines (${fmt(100 * sum.fines_vf)} vol% of the composite); the particles drawn hold <b>${fmt(100 * sum.vf_drawn)} vol%</b> of the ${fmt(100 * sum.vf_total)} vol%`
      : `<b>${fmt(100 * sum.vol_below)} %</b> of its volume lies below the lower bound and is drawn as the sizes above it`);
    if (sum.vol_above > 0) cut.push(`<b>${fmt(100 * sum.vol_above)} %</b> lies above the upper bound and is drawn as the sizes below it`);
    return `<div class="hint">Drawn by the generator (by number): mean <b>${fmt(sum.number_mean)} µm</b>, standard deviation <b>${fmt(sum.std)} µm</b> (CV ${fmt(sum.cv)}), median ${fmt(sum.number_median)} µm, from ${fmt(sum.d_min)} to ${fmt(sum.d_max)} µm; the chart shows the same particles by number and by volume.${cut.length ? " " + cut.join("; ") + "." : ""}</div>`;
  }
  function lnParHtml(i) {
    const ph = state.form.phases[i];
    if (!ph) return "";
    const d = ph.dist || {}, un = u((ph.size || {}).unit), dd = +((ph.size || {}).d) || 0, cv = dd > 0 ? (+d.std || 0) / dd : 0, s2 = Math.log(1 + cv * cv);
    return dd > 0 && cv > 0 ? `μ = ln(<b>${fmt(dd * Math.exp(-0.5 * s2))} ${un}</b>)<br>σ = <b>${fmt(Math.sqrt(s2))}</b> · CV ${fmt(cv)}` : "—";
  }
  function nParHtml(i) {
    const ph = state.form.phases[i];
    if (!ph) return "";
    const d = ph.dist || {}, un = u((ph.size || {}).unit), dd = +((ph.size || {}).d) || 0, sd = +d.std || 0;
    return dd > 0 && sd > 0 ? `mean <b>${fmt(dd)} ${un}</b>, σ <b>${fmt(sd)} ${un}</b><br>CV ${fmt(sd / dd)}` : "—";
  }
  function domRecHtml() {
    const pl = state.plan && state.plan.plan;
    if (!pl) return state.planErrors.length ? `<div class="errs">${esc(state.planErrors.join("\n"))}</div>` : `<div class="hint">Computing…</div>`;
    const vol = pl.L_um * pl.L_um * (pl.film ? pl.T_um : pl.L_um);
    const nPart = pl.features.filter((x) => x.mean_volume).reduce((s, x) => s + x.vf * vol / x.mean_volume, 0);
    const tile = (v, l, d) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div><div class="d" title="${esc(d)}">${esc(d || "")}</div></div>`;
    const tiles = `<div class="tiles">${tile(gridTxt(pl), "Grid", `${fmt(nVox(pl) / 1e6)} M voxels · ${pl.budget ? `limit ${pl.budget}³` : "no grid limit"}`)}${tile(`${fmt(pl.h_um)} µm`, "Voxel size", `recommended ${fmt(pl.recommended.h_um)} µm`)}${tile(`${fmt(pl.L_um)} µm`, pl.film ? `Lateral edge (film ${fmt(pl.T_um)} µm)` : "RVE edge length", pl.recommended.reason)}${tile(pl.features.some((x) => x.mean_volume) ? fmt(Math.round(nPart)) : "—", "Expected particles", `${pl.seeds} realisation(s)`)}</div>`;
    const notes = pl.notes.map((n) => `<div class="note warn">${esc(n)}</div>`).join("");
    const mem = `<div class="hint">Estimated peak memory: ${Object.entries(pl.memory_gb).map(([k, v]) => `${k} ${fmt(v)} GB`).join(" · ")}</div>`;
    return tiles + notes + mem;
  }
  function domChecksHtml() {
    const pl = state.plan && state.plan.plan;
    if (!pl) return '<div class="hint">Computing…</div>';
    const cc = { pass: 0, warn: 0, fail: 0, info: 0 }; pl.checks.forEach((c) => cc[c.status]++);
    return `<div class="row wrap">${pill("pass")} ${cc.pass} ${pill("warn")} ${cc.warn} ${pill("fail")} ${cc.fail}<div class="grow"></div><button class="btn sm" data-act="checks">${I("checks")}Show all checks</button></div>
        ${pl.checks.filter((c) => c.status !== "pass" && c.status !== "info").map((c) => `<div class="hint" style="margin-top:4px">${pill(c.status)} ${esc(c.label)}: ${fmt(c.value)} (criterion ${Array.isArray(c.target) ? c.target.map(fmt).join("–") : fmt(c.target)})</div>`).join("")}`;
  }
  function filmGridHtml() {
    const f = state.form, pl = state.plan && state.plan.plan;
    return `<b>${pl && pl.film ? `${pl.Nz} voxels` : "—"}</b>${pl && pl.film ? ` (${fmt(pl.T_um / LEN_UNITS[f.rve.T_unit || "um"])} ${LEN_LABEL[f.rve.T_unit || "um"]})` : ""}`;
  }
  function gridTxtHtml() {
    const f = state.form, pl = state.plan && state.plan.plan;
    return `Grid size (computed): <b>${pl ? gridTxt(pl) : "—"}</b>${pl ? ` · ${fmt(nVox(pl) / 1e6)} M voxels · ${fmt(pl.h_um / LEN_UNITS[f.rve.h_unit || "um"])} ${LEN_LABEL[f.rve.h_unit || "um"]}/voxel` : ""}`;
  }
  function drawPsd() {
    $$("canvas[data-psd]").forEach((cv) => {
      const [is_, key] = String(cv.dataset.psd).split(":"), i = +is_;
      const pp = state.plan && state.plan.phases && state.plan.phases[i];
      const sum = pp && (key ? (pp.dists || {})[key] : pp.dist);
      if (!sum || !sum.curve) return;
      const c = sum.curve, ph = state.form.phases[i] || {};
      const xl = key ? dimLabel(ph.shape, key) + (key.startsWith("aspect") ? "" : " (µm)") : "Diameter (µm)";
      CH.line(cv, { xlog: true, xlabel: xl, ylabel: key ? "Density per log value" : "Density per log d", ymin: 0, series: [
        { x: c.d, y: c.volume, color: "#d1242f", label: "by volume", width: 2 },
        { x: c.d, y: c.number, color: "#0b62c4", label: "by number", width: 2 }] });
    });
  }
  // the properties a region takes from its material, read-only here: they are
  // edited once, in the library on the Material tab
  function matSummary(path, entry) {
    const own = differs(entry);
    return `<div class="props">${PROPS.map(([k, lab, unit]) => `<div class="prop"><span>${lab}<em>${unitTxt(unit)}</em></span><b class="mono pv">${fmt(entry.props[k])}</b></div>`).join("")}</div>
      <div class="row wrap" style="gap:6px;margin-top:7px"><button class="btn sm" data-editmat="${entry.material_id}">${I("matrix")}Edit this material</button>${own ? `<button class="btn sm" data-uselib="${path}">${I("reset")}Use library values</button>` : ""}</div>
      <div class="hint">${own ? "This case carries its own values for this material (from a preset or an older input); they differ from the library. " : ""}Properties are edited on the Material tab and apply to every region that uses the material.</div>`;
  }
  function matrixEditor() {
    const mx = state.form.matrix, m = mat(mx.material_id), vd = isVoid(mx);
    return `<div class="sec"><div class="sh" style="--ic:${vd ? "#7fd3f7" : PHASE_COLORS[0]}">${I("matrix")}<span>${esc(mx.name)}</span><div class="grow"></div><span class="chip">matrix</span></div><div class="sb">
      <label class="f">Name</label><input data-k="matrix.name">
      <label class="f">Material ${vd ? '<span class="u">gas: the phases form a packed bed or a porous solid</span>' : ""}</label><select data-mat="matrix">${materialOptions(mx.material_id)}</select>
      ${m && m.note ? `<div class="hint" style="margin-top:4px">${esc(m.note)}</div>` : ""}
      <div class="hint" style="margin-top:4px">The matrix fills everything the phases ${(state.form.matrix_regions || []).length ? "and the further matrices " : ""}leave free.</div>
      <details class="more" open><summary>Properties · ${esc(m ? m.name : "")}</summary>${matSummary("matrix", mx)}</details>
      <div class="subh">Further matrices in sections</div>
      <button class="btn sm" data-act="addMR">${I("plus")}Add a matrix in a section</button>
      <div class="hint">A second resin, an adhesive layer, a substrate: another matrix material fills a slab of the RVE (a section along x, y or z), e.g. epoxy A in the lower half and epoxy B with a filler in the upper half. Fillers are placed in the same sections on their own cards.</div>
    </div></div>`;
  }
  // a section as text: "z 50–100 %"
  function secTxt(sec) {
    if (!sec || sec.mode === "whole") return "whole RVE";
    return `${sec.axis || "z"} ${fmt(+sec.from || 0)}–${fmt(+(sec.to ?? 100))} %`;
  }
  // the fields of a section: axis, from, to (% of the edge)
  function secFields(path) {
    return `<div class="g3"><div><label class="f">Axis</label><select data-k="${path}.axis"><option value="z">z</option><option value="x">x</option><option value="y">y</option></select></div>
        <div><label class="f">From <span class="u">% of edge</span></label><input type="number" min="0" max="100" step="any" data-k="${path}.from" data-num></div>
        <div><label class="f">To <span class="u">% of edge</span></label><input type="number" min="0" max="100" step="any" data-k="${path}.to" data-num></div></div>`;
  }
  function matrixRegionEditor(k) {
    const mr = state.form.matrix_regions[k], m = mat(mr.material_id);
    mr.section = mr.section || { axis: "z", from: 50, to: 100 };
    return `<div class="sec"><div class="sh" style="--ic:${matrixRegionColor(k, isVoid(mr))}">${I("matrix")}<span>${esc(mr.name)}</span><div class="grow"></div><span class="chip">matrix region</span>
        <button class="btn sm danger" data-act="delMR" title="Delete">${I("delete")}</button></div><div class="sb">
      <label class="f">Name</label><input data-k="matrix_regions.${k}.name">
      <label class="f">Material</label><select data-mat="matrix_regions.${k}">${materialOptions(mr.material_id)}</select>
      <div class="subh">Section</div>
      ${secFields(`matrix_regions.${k}.section`)}
      <div class="hint">This material takes the place of the main matrix from ${secTxt(mr.section)} of the RVE's edge; fillers inside the slab stay where they are (place a filler in the same section on its card to load only this part). All sections of a structure lie along one axis; matrix regions do not overlap.</div>
      ${state.form.rve.arrangement === "pressed" ? `<label class="f">Viscosity before cure (Pa·s; empty: the main resin's)</label><input type="number" min="0" step="any" data-k="matrix_regions.${k}.mu_pas" data-num placeholder="as the main resin">
      <div class="hint">How easily this resin flows in the compression (Newtonian). The main resin flows by the model of the Viscosity options.</div>` : ""}
      <details class="more"><summary>Properties · ${esc(m ? m.name : "")}</summary>${matSummary(`matrix_regions.${k}`, mr)}</details>
    </div></div>`;
  }
  // where the structure comes from: generated particles, or an image (5.6.6)
  function sourceSeg() {
    // "particles": generated (the default since 5.6.6); "image": a TIFF; "particle_list": a particle CSV (5.10.2)
    const src = state.form.source === "image" ? "image" : state.form.source === "particle_list" ? "particle_list" : "particles";
    return `<div class="seg" style="margin-bottom:8px"><button data-src="particles" class="${src === "particles" ? "on" : ""}" title="Particles generated from the composition">Generated</button><button data-src="image" class="${src === "image" ? "on" : ""}" title="A 3D TIFF read as the structure">Image (TIFF)</button><button data-src="particle_list" class="${src === "particle_list" ? "on" : ""}" title="A particle list drawn as the structure: particles.csv of a run, or a table of spheres">List (CSV)</button></div>`;
  }
  /* A structure from a TIFF image: a 3D stack (or one 2D image extruded along z) of grey values, colours or
     palette indices; every value, colour or grey-value range is a class, and each class the matrix or a phase
     with a material. */
  function imagePanel() {
    const im = state.form.image;
    const load = `<label class="btn sm primary">${I("open")}${im && im.id ? "Load another TIFF" : "Load TIFF"}<input type="file" accept=".tif,.tiff" data-imgfile hidden></label>`;
    const intro = `<div class="hint" style="margin-top:6px">A 3D image - a multi-page TIFF stack (ImageJ, a CT or FIB-SEM reconstruction, a segmented label image, MPSim's own structure.tif) or one 2D image extruded along z - read as the RVE: every grey value, colour or grey-value range is a class, and each class becomes the matrix or a phase of a material from the library. The pages of the stack are z, its rows y and its columns x.</div>`;
    if (!im || !im.id) return `<div class="sec"><div class="sh">${I("image")}Structure from an image</div><div class="sb">${load}${intro}</div></div>`;
    const [nx, ny, nz0] = im.shape, nz = im.is_2d ? (+im.extrude || 1) : nz0, un = im.unit || "um";
    const h = +im.voxel || 0, hum = h * (LEN_UNITS[un] || 1);
    const many = im.mode === "gray" && !(im.values_classes || []).length;
    const split = im.mode === "gray" && (im.split === "ranges" || many);
    const fileVox = im.voxel_from_file ? `the file gives ${fmt(im.voxel_from_file)} ${esc((im.unit_from_file || "").replace(/^um$/, "µm"))} per pixel` : "the file gives no voxel size";
    const rows = (im.classes || []).map((c) => [
      `<span style="display:inline-block;width:14px;height:14px;border-radius:3px;border:1px solid #8c959f;vertical-align:middle;background:${esc(c.color)}"></span> ${esc(c.label)}`,
      `${fmt(100 * c.fraction)} %`,
      `<input type="radio" name="imgmatrix" data-imgmatrix="${esc(String(c.key))}" ${c.role === "matrix" ? "checked" : ""} title="This class is the matrix">`,
      `<select data-imgmat="${esc(String(c.key))}" style="min-width:120px">${materialOptions(c.material_id)}</select>`,
      `<input data-imgname="${esc(String(c.key))}" value="${esc(c.name || "")}" style="min-width:90px">`]);
    const ax = state.imgAxis || "z", nAx = { x: nx, y: ny, z: nz0 }[ax], kk = Math.min(state.imgK ?? Math.floor(nAx / 2), nAx - 1);
    const t = split && (im.thresholds || []).length ? `&t=${im.thresholds.join(",")}` : "";
    return `<div class="sec"><div class="sh">${I("image")}Structure from an image</div><div class="sb">
        <div class="row wrap" style="gap:8px;align-items:center">${load}<span class="hint"><b>${esc(im.name)}</b> · ${nx} × ${ny} × ${nz0} ${im.mode === "rgb" ? "colour" : im.mode === "palette" ? "palette" : "grey"} voxels${im.mode === "gray" ? ` · ${(im.n_values || 0).toLocaleString()} grey values` : ""}</span></div>
        <div class="g2" style="margin-top:6px"><div><label class="f">Voxel size</label><div class="row uin"><input type="number" step="any" min="0" data-k="image.voxel" data-num><select data-k="image.unit"><option value="nm">nm</option><option value="um">µm</option><option value="mm">mm</option></select></div></div>
          ${im.is_2d ? `<div><label class="f">Voxels along z <span class="u">2D image, extruded</span></label><input type="number" step="1" min="1" data-k="image.extrude" data-num></div>` : `<div><label class="f">RVE</label><div class="hint" style="padding-top:6px">${h > 0 ? `${fmt(nx * hum)} × ${fmt(ny * hum)} × ${fmt(nz * hum)} µm` : "—"}</div></div>`}</div>
        <div class="hint">${fileVox}; the voxel size entered here is the one used.${im.is_2d ? " A 2D image is extruded along z: the structure is then uniform through z (a section of fibres aligned with z, for example) - a 2D picture of a 3D structure is not the same thing." : ""}</div>
        ${im.mode === "gray" ? `<div class="subh">Classes</div>
          <div class="g2"><div><label class="f">Classes from</label><select data-k="image.split">${many ? "" : `<option value="values">Each grey value</option>`}<option value="ranges">Grey-value ranges (thresholds)</option></select></div>
          ${split ? `<div><label class="f">Thresholds <span class="u">a value ≥ t lies above t</span></label><input data-imgthr value="${esc((im.thresholds || []).join(", "))}" placeholder="e.g. 80, 170"></div>
            <div><label class="f">Automatic (Otsu)</label><div class="row" style="gap:6px"><select data-imgauton style="width:auto">${[2, 3, 4, 5].map((n) => `<option value="${n}" ${n === (im.auto_n || 2) ? "selected" : ""}>${n} classes</option>`).join("")}</select><button class="btn sm" data-imgauto>${I("auto")}Find</button></div></div>` : ""}</div>
          ${split ? `<canvas class="chart" id="imgHist" style="height:140px"></canvas>` : ""}` : ""}
        ${tbl(["Class", "Share", "Matrix", "Material", "Name"], rows)}
        <div class="hint">One class is the matrix (it fills what the phases leave free); every other class is a phase of its material, taking the share of the voxels it has. A gas (Air) makes a class pore space.</div>
        <div class="subh">Slices</div>
        <div class="row wrap" style="gap:6px;align-items:center"><select data-imgaxis style="width:auto">${["x", "y", "z"].map((a) => `<option value="${a}" ${a === ax ? "selected" : ""}>Normal to ${a}</option>`).join("")}</select>
          <input type="range" min="0" max="${nAx - 1}" value="${kk}" data-imgk style="flex:1"><span class="hint">${kk + 1} / ${nAx}</span></div>
        <img id="imgSlice" src="/api/images/${encodeURIComponent(im.id)}/slice?axis=${ax}&k=${kk}${t}" style="width:100%;image-rendering:pixelated;border:1px solid var(--line, #d0d7de);border-radius:6px;margin-top:6px" alt="Slice of the image">
        <div class="hint">The image is one periodic cell: the solvers wrap it around its faces as they wrap a generated RVE, so an image cut out of a larger sample meets a mismatched neighbour at its faces. Grain analysis finds the particles of every phase, touching ones separated; they are written as particles.csv, which List (CSV) draws again.</div>
      </div></div>
      <div class="sec"><div class="sh">${I("morphology")}Composition</div><div class="sb" id="compBody"></div></div>`;
  }
  /* A structure from a particle list (5.10.2): particles.csv as MPSim writes it beside every run (every shape, with
     polyhedra.csv and particles_README.txt), or a plain table of spheres (x, y, z, d per row, optionally a phase).
     The particles are drawn on a voxel grid by the generator's own raster - the structure, without packing it again. */
  function particlesPanel() {
    const pl = state.form.particles_in, f = state.form;
    const load = `<label class="btn sm primary">${I("open")}${pl && pl.id ? "Load another list" : "Load CSV"}<input type="file" accept=".csv,.txt" multiple data-plfile hidden></label>`;
    const intro = `<div class="hint" style="margin-top:6px">A list of particles drawn as the structure, without generating it: MPSim's own <b>particles.csv</b> of an earlier run (select it together with polyhedra.csv and particles_README.txt where they are - the README gives the box and the voxel size), or a plain table of spheres with a centre and a diameter per row (columns x, y, z and d, or r for the radius; a column phase - a number or a name - for several fillers). MPSim writes particles.csv for every structure with particles and for the particles it finds in an image.</div>`;
    if (!pl || !pl.id) return `<div class="sec"><div class="sh">${I("table")}Structure from a particle list</div><div class="sb">${load}${intro}</div></div>`;
    const un = pl.unit || "um", box = pl.box || [], h = +pl.voxel || 0;
    const n3 = box.length === 3 && h > 0 ? box.map((b) => Math.round(+b / h)) : null;
    const rows = (pl.classes || []).map((c) => [`${esc(c.label || c.key)}<br><small class="hint">${esc(c.shape || "")} × ${(+c.count || 0).toLocaleString()}</small>`,
      `<select data-plmat="${esc(String(c.key))}" style="width:100%;min-width:0">${materialOptions(c.material_id)}</select><input data-plname="${esc(String(c.key))}" value="${esc(c.name || "")}" title="Name" style="width:100%;min-width:0;margin-top:4px">`]);
    const mem = n3 ? n3[0] * n3[1] * n3[2] : 0;
    return `<div class="sec"><div class="sh">${I("table")}Structure from a particle list</div><div class="sb">
        <div class="row wrap" style="gap:8px;align-items:center">${load}<span class="hint"><b>${esc(pl.name || "")}</b> · ${(+pl.n || 0).toLocaleString()} particles · ${pl.format === "mpsim" ? "MPSim's particle file" : "a table of spheres"}${pl.film ? " · a film" : ""}</span></div>
        <div class="g2" style="margin-top:6px"><div><label class="f">Voxel size</label><input type="number" step="any" min="0" data-k="particles_in.voxel" data-num></div>
          <div><label class="f">Lengths in the file</label><select data-k="particles_in.unit"><option value="nm">nm</option><option value="um">µm</option><option value="mm">mm</option></select></div></div>
        <div class="g3"><div><label class="f">Box x</label><input type="number" step="any" min="0" data-k="particles_in.box.0" data-num></div><div><label class="f">Box y</label><input type="number" step="any" min="0" data-k="particles_in.box.1" data-num></div><div><label class="f">Box z</label><input type="number" step="any" min="0" data-k="particles_in.box.2" data-num></div></div>
        <div class="hint">${pl.readme ? "The box and the voxel size are those particles_README.txt gives (the run the list came from); a finer voxel draws the same particles on a finer grid." : `The file gives no box: enter it (the particles' extent is ${(pl.box_suggested || []).map(fmt).join(" × ")} ${esc(LEN_LABEL[un] || un)}). The box is one periodic cell - a particle crossing a face continues on the opposite one.`} Grid: ${n3 ? `${n3.join(" × ")} voxels (${(mem / 1e6).toFixed(mem < 1e7 ? 2 : 0)} M)` : "—"}.</div>
        <div class="subh">Matrix</div>
        <select data-plmatrix style="min-width:160px">${materialOptions(f.matrix.material_id)}</select>
        <div class="subh">Phases of the list</div>
        ${tbl(["Phase of the list", "Material · name"], rows)}
        <div class="hint">Every phase of the list (its phase column; one shape per phase) takes a material. Its shape, the mean proportions of its particles and the measured distribution of their sizes enter the models (closed forms, the maximum packing fraction); the voxels are the particles as listed. A coating in the list is drawn with its particle (one material). The particle dynamics of the viscosity starts from these particles where they are.</div>
      </div></div>
      <div class="sec"><div class="sh">${I("morphology")}Composition</div><div class="sb" id="compBody"></div></div>`;
  }
  // a particle list stored on the server (an upload, an example, a run's own particles): the form's description
  function particlesFromMeta(m, prev, phaseForm) {
    prev = prev || {};
    const pl = {
      id: m.id, dir: m.dir, name: m.name, n: m.n, format: m.format, film: !!m.film, readme: !!m.readme,
      box: prev.box && prev.id === m.id ? prev.box : (m.box || m.box_suggested || []), box_suggested: m.box_suggested,
      voxel: prev.voxel && prev.id === m.id ? prev.voxel : (m.voxel || +(Math.max(0.05, (m.phases[0] || {}).d_mean / 10 || 1)).toPrecision(2)),
      unit: prev.unit || "um", example: prev.example,
    };
    const given = {};
    (prev.classes || []).forEach((c) => (given[c.key] = c));
    pl.classes = m.phases.map((p, k) => {
      const g = given[p.key], from = phaseForm && phaseForm[k];
      const id = (g && g.material_id) || (from && from.material_id) || "sio2", mm = mat(id) || mat("sio2");
      return { key: p.key, label: p.name, shape: p.shape, count: p.count, material_id: mm.id,
        name: (g && g.name) || (from && from.name) || (p.name && !/^Phase \d|^Particles$/.test(p.name) ? p.name : mm.name),
        props: (g && g.props) || (from && from.props) || clone(mm.props) };
    });
    return pl;
  }
  async function uploadParticles(input) {
    const fs = Array.from(input.files || []);
    if (!fs.length) return;
    const fd = new FormData();
    fs.forEach((f) => fd.append("file", f));
    toast(`Reading ${fs.map((f) => f.name).join(", ")} …`, 60000);
    try {
      const r = await (await fetch("/api/particles", { method: "POST", body: fd })).json();
      if (!r.ok) throw new Error(r.error || "the list could not be read");
      state.form.particles_in = particlesFromMeta(r.particles, null);
      state.form.source = "particle_list";
      toast(`${r.particles.name}: ${r.particles.n.toLocaleString()} particles in ${r.particles.phases.length} phase(s)${r.particles.box ? "" : " - enter the box"}.`, 7000);
    } catch (err) { toast("The particle list could not be read: " + err.message, 9000); }
    saveForm(); renderLeft(); renderRibbon(); schedulePlan(0);
  }
  // a preset's particle list shipped with MPSim (data/particles), stored as an upload is
  async function exampleParticles() {
    const pl = state.form.particles_in;
    if (!pl || !pl.example || pl.id) return;
    try {
      const r = await api("POST", "/api/particles/example", { name: pl.example });
      state.form.particles_in = particlesFromMeta(r.particles, pl);
    } catch (err) { toast("The example particle list could not be loaded: " + err.message, 8000); }
    saveForm(); renderLeft(); renderRibbon(); schedulePlan(0);
  }
  // the particles of the run on show as the structure of the case: drawn again, not generated
  async function particlesFromRun() {
    if (!state.resultJob) return;
    try {
      const r = await api("POST", `/api/jobs/${state.resultJob}/particles_as_structure`, {});
      const sp = ((state.result || {}).spec || {});
      const ph = (sp.phases || []).map((p) => ({ material_id: p.material_id, name: p.name, props: p.props }));
      if (sp.matrix && sp.matrix.material_id) state.form.matrix = { name: sp.matrix.name, material_id: sp.matrix.material_id, props: clone(sp.matrix.props) };
      state.form.particles_in = particlesFromMeta(r.particles, null, ph);
      state.form.source = "particle_list";
      saveForm(); renderLeft(); renderRibbon(); schedulePlan(0);
      setTab("structure");
      toast(`The structure of the case is now the ${r.particles.n.toLocaleString()} particles of this run (Structure - Particle list): drawn again, not generated.`, 8000);
    } catch (err) { toast("The run's particles could not be taken: " + err.message, 9000); }
  }
  // the classes an image's grey values make: each value, or the ranges between thresholds
  async function imageClasses(params) {
    const im = state.form.image;
    if (!im || !im.id) return;
    try {
      const r = await api("GET", `/api/images/${encodeURIComponent(im.id)}/classes?${params || ""}`);
      if (params && params.startsWith("auto")) im.thresholds = r.thresholds.map((x) => +(+x).toPrecision(6));
      const old = {};
      (im.classes || []).forEach((c, k) => (old[k] = c));
      im.classes = imageDefaults(r.classes, old);
    } catch (err) { toast("The classes could not be made: " + err.message); }
    saveForm(); renderLeft(); renderRibbon(); schedulePlan(0);
  }
  // roles and materials: kept by position where a class was there before; else the largest class is the matrix
  function imageDefaults(classes, old) {
    const big = classes.reduce((b, c, k) => (c.fraction > classes[b].fraction ? k : b), 0);
    const out = classes.map((c, k) => {
      const o = old && old[k];
      if (o) return Object.assign({}, c, { role: o.role, material_id: o.material_id, name: o.name, props: o.props });
      const id = k === big ? "epoxy" : "al2o3";
      return Object.assign({}, c, { role: k === big ? "matrix" : "phase", material_id: id, name: mat(id).name, props: clone(mat(id).props) });
    });
    if (!out.some((c) => c.role === "matrix") && out.length) out[big].role = "matrix";
    return out;
  }
  // a preset's image shipped with MPSim: stored as an upload is, the preset's classes kept by position
  async function exampleImage() {
    const im = state.form.image;
    if (!im || !im.example || im.id) return;
    try {
      const r = await api("POST", "/api/images/example", { name: im.example });
      const m = r.image;
      Object.assign(im, { id: m.id, dir: m.dir, name: m.name, shape: m.shape, mode: m.mode, is_2d: !!m.is_2d, n_values: m.n_values,
        hist: m.hist, voxel_from_file: m.voxel_from_file || null, unit_from_file: m.unit_from_file || null, values_classes: m.classes || [] });
      im.classes = (im.classes || []).map((c) => Object.assign({}, c, { props: c.props || clone(mat(c.material_id).props), name: c.name || mat(c.material_id).name }));
      await imageClasses(im.split === "ranges" ? `t=${(im.thresholds || []).join(",")}` : "");
    } catch (err) { toast("The example image could not be loaded: " + err.message, 8000); }
  }
  async function uploadImage(input) {
    const f = input.files && input.files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    toast(`Reading ${f.name} …`, 60000);
    try {
      const r = await (await fetch("/api/images", { method: "POST", body: fd })).json();
      if (!r.ok) throw new Error(r.error || "the image could not be read");
      const m = r.image, prev = state.form.image || {};
      const im = {
        id: m.id, dir: m.dir, name: m.name, shape: m.shape, mode: m.mode, is_2d: !!m.is_2d, n_values: m.n_values,
        voxel_from_file: m.voxel_from_file || null, unit_from_file: m.unit_from_file || null, hist: m.hist,
        voxel: prev.voxel || (m.voxel_from_file && /^(um|nm|mm)$/.test(m.unit_from_file || "") ? m.voxel_from_file : 1), unit: prev.unit || (/^(um|nm|mm)$/.test(m.unit_from_file || "") ? m.unit_from_file : "um"),
        extrude: m.is_2d ? Math.min(m.shape[0], m.shape[1], 32) : 0, values_classes: m.classes || [],
        split: m.classes ? "values" : "ranges", thresholds: m.auto_thresholds || [], auto_n: 2,
      };
      im.classes = imageDefaults(m.classes || [], null);
      state.form.image = im; state.form.source = "image"; state.imgK = null;
      if (!m.classes) { state.form.image = im; await imageClasses(`t=${im.thresholds.join(",")}`); }
      toast(`${m.name}: ${m.shape.join(" × ")} voxels${m.classes ? `, ${m.classes.length} classes` : `, ${m.n_values.toLocaleString()} grey values - split into ranges by thresholds`}.`, 7000);
    } catch (err) { toast("The image could not be read: " + err.message, 9000); }
    saveForm(); renderLeft(); renderRibbon(); schedulePlan(0);
  }
  function drawImageHist() {
    const im = state.form.image, cv = $("#imgHist");
    if (!im || !cv || !im.hist) return;
    const tot = im.hist.n.reduce((a, b) => a + b, 0) || 1;
    CH.line(cv, { xlabel: "Grey value", ylabel: "Voxels %", ymin: 0, series: [{ x: im.hist.x, y: im.hist.n.map((v) => 100 * v / tot), color: "#57606a", width: 1.5, label: "Histogram" }]
      .concat((im.thresholds || []).map((t, k) => ({ x: [t, t], y: [0, Math.max(...im.hist.n) * 100 / tot], color: "#d1242f", width: 1.5, dash: [4, 3], label: k ? "" : "Thresholds" }))) });
  }
  function leftStructure() {
    const f = state.form, cols = phaseColors();
    if (f.source === "image") return sourceSeg() + imagePanel();
    if (f.source === "particle_list") return sourceSeg() + particlesPanel();
    if (state.sel >= f.phases.length) state.sel = Math.max(0, f.phases.length - 1);
    const rows = [`<div class="prow ${state.sel < 0 ? "on" : ""}" data-sel="-1"><i class="sw2" style="background:${isVoid(f.matrix) ? "#7fd3f7" : PHASE_COLORS[0]}"></i>${I("matrix")}<div class="nm">${esc(f.matrix.name)}<small>matrix${(mat(f.matrix.material_id) || {}).name && mat(f.matrix.material_id).name !== f.matrix.name ? " · " + esc(mat(f.matrix.material_id).name) : ""}${isVoid(f.matrix) ? " · gas" : ""}</small></div><span class="vf" id="vfMatrix"></span></div>`]
      .concat((f.matrix_regions || []).map((mr, k) => `<div class="prow ${state.sel === -2 - k ? "on" : ""}" data-sel="${-2 - k}"><i class="sw2" style="background:${matrixRegionColor(k, isVoid(mr))}"></i>${I("matrix")}<div class="nm">${esc(mr.name)}<small>matrix · ${secTxt(mr.section)}</small></div><span class="vf" id="vfMr${k}"></span></div>`))
      .concat(f.phases.map((p, i) => `<div class="prow ${i === state.sel ? "on" : ""}" data-sel="${i}"><i class="sw2" style="background:${cols[i]}"></i>${I(SHAPES[p.shape].icon)}<div class="nm">${esc(p.name)}<small>${SHAPES[p.shape].label.toLowerCase()} · ${p.shape === "network" ? "width" : "d"} ${p.size.d} ${u(p.size.unit)}${isVoid(p) ? " · void" : ""}</small></div><span class="vf">${fmt(p.fraction.value)} ${p.fraction.basis === "wt" ? "wt%" : "vol%"}${(p.section || {}).mode === "section" ? ` <small>of ${secTxt(p.section)}</small>` : ""}</span></div>`));
    const add = PARTICLE_SHAPES.map((s) => `<button class="btn sm" data-add="${s}" title="Add ${SHAPES[s].label.toLowerCase()} phase">${I(SHAPES[s].icon)}</button>`).join("") +
      `<button class="btn sm" data-add="network" title="Add a bicontinuous network (any material)">${I("network")}</button>`;
    return sourceSeg() + `<div class="row wrap" style="margin-bottom:8px"><span class="hint">Add</span>${add}</div>
      <div class="hint" style="margin:-4px 0 8px">A phase is pore space when its material is a gas (Air) — any shape can be a pore. The matrix can be Air too: the phases then form a packed bed or a porous solid.</div>
      <div class="plist">${rows.join("")}</div>
      ${state.sel <= -2 && (f.matrix_regions || [])[-2 - state.sel] ? matrixRegionEditor(-2 - state.sel) : state.sel < 0 ? matrixEditor() : f.phases.length ? phaseEditor(state.sel) : '<div class="note">No phases are defined; only the matrix is analysed. Phases are added with the buttons above or in the ribbon.</div>'}
      ${contactTableHTML()}
      <div class="sec"><div class="sh">${I("grains")}Gap between particles</div><div class="sb">
        <label class="f">Gap between particles <span class="u">voxels · 0 = they may touch</span></label>
        <input type="number" min="0" max="50" step="0.5" data-k="options.particle_gap_vox" data-num placeholder="0">
        <div class="hint" style="margin-top:4px">${+((f.options || {}).particle_gap_vox) > 0
          ? `Particles are moved (never trimmed) so that their surfaces stay ${fmt(+f.options.particle_gap_vox)} voxel${+f.options.particle_gap_vox === 1 ? "" : "s"} apart (from 2 voxels on, no voxel of one is even a corner neighbour of a voxel of another) wherever the loading allows - as with a dispersant or a coating. A loading too dense for the gap lets particles touch only where needed. The gap is measured in voxels, so it shrinks with the voxel size.`
          : "Particles never overlap but may touch, as they do in a filled compound. Where two touch, the solvers put the thin resin film of a real compound between them, with the interface resistance R<sub>int</sub> and the contact resistance R<sub>c</sub> in series; metals and carbons also form contacts that carry heat and current (Simulation → Solver settings). A value above 0 keeps the particles that many voxels apart instead."}</div>
        <label class="chk" style="margin-top:8px"><span class="switch"><input type="checkbox" data-k="options.overlap_steps.on"><span></span></span> Allow overlap when the loading does not pack</label>
        ${(f.options.overlap_steps || {}).on !== false ? overlapShareHTML(f) : ""}
        <div class="hint" style="margin-top:6px">${(f.options.overlap_steps || {}).on === false
          ? "Off: no overlap is made. A loading that cannot be packed without it is packed again with less content, the particles at the sizes entered, and solved at the loading it reaches (the results state it)."
          : ["value", "none"].includes((f.options.overlap_steps || {}).share)
          ? `When the particles cannot be packed to the loading without overlapping, the packing is made again with an overlap of 1 voxel allowed, then 2, and so on up to the largest overlap; at each step it is tried the given number of times (the first from where the last one stopped, the others from new random positions) before the next voxel is allowed. The first packing that reaches the loading is kept; a voxel two particles share belongs to one of them, and the RVE checks report the overlap that was needed. A loading that packs without overlap is not affected. Share: at most this percentage of the particle voxels may lie in two particles - a structure above it is built again with one voxel less of overlap, down to none. No limit: as in 5.6.1. An overlap of whole voxels is deeper than real particles overlap (they touch, with roughness and a resin film between them): it is kept for comparison with earlier versions and for structures whose particles do merge (sintered, pressed). Auto (default) does not step by voxels.`
          : `On, Auto (default since 5.12.0). The rules: (1) a loading that packs without overlap is drawn without any; (2) a packing that stops within 2 % of the particles' size of the loading (they fit at 98 % of their size or more) is finished by drawing every particle at its full size where it stands - touching neighbours then overlap by at most 2 % of their size, the depth of the roughness and of the resin squeezed out between real particles, and the solvers separate them again by a resin film, on the voxels as on the tetrahedral FEM (Touching and overlapping particles, Simulation → Solver settings); (3) a packing that stops further off is not forced: an overlap that deep joins particles by necks that particles in a resin do not have (merged overlaps raised the conductivity of 60 vol% spheres by 55 to 75 %, guide 5.5), so the structure is packed again with less content and solved at the loading it reaches, which the results state (Simulation → Solver settings → A structure that misses its loading can stop the run instead), with the random close packing of the size distribution entered as the reference: a broader distribution packs denser; (4) a structure for flow or diffusion through its pores takes no overlap, which would close pores; (5) spheres asked above the random close packing of their size distribution (Farr-Groot; equal spheres 64.3 vol%) are not grown either - no arrangement of real particles holds that loading. The line under Overlap says how the rules apply to this structure.`}</div></div></div>
      <div class="sec"><div class="sh">${I("morphology")}Composition</div><div class="sb" id="compBody"></div></div>`;
  }
  /* R_c for every pair of fillers. The diagonal is each filler's own R_c
     (the same field as on its card); between two different fillers the value
     is set here, or left empty to take the mean of the two. */
  function contactTableHTML() {
    const f = state.form;
    const idx = f.phases.map((p, i) => i).filter((i) => f.phases[i].shape !== "network" && !isVoid(f.phases[i]));
    if (idx.length < 2) return "";
    f.contact_rc = f.contact_rc || {};
    const cell = (i, j) => {
      if (i === j) return `<td><input type="number" step="any" data-k="phases.${i}.r_contact" data-num title="R_c between two particles of ${esc(f.phases[i].name)}"></td>`;
      const a = Math.min(i, j), b = Math.max(i, j);
      const mean = 0.5 * ((+f.phases[a].r_contact || 0) + (+f.phases[b].r_contact || 0));
      if (i > j) { const v = f.contact_rc[`${a}-${b}`]; return `<td><input type="text" class="mirror" readonly tabindex="-1" value="${v !== undefined && v !== "" && v !== null ? fmt(+v) : fmt(mean)}" title="The same pair as above the diagonal"></td>`; }
      return `<td><input type="number" step="any" data-k="contact_rc.${a}-${b}" data-num placeholder="${fmt(mean)}" title="R_c between ${esc(f.phases[a].name)} and ${esc(f.phases[b].name)} (empty: the mean of their own values, ${fmt(mean)})"></td>`;
    };
    return `<div class="sec"><div class="sh">${I("grains")}Contact resistance between fillers<small class="u">R<sub>c</sub>, m²K/W</small></div><div class="sb">
      <table class="grid rcgrid"><tr><th></th>${idx.map((j) => `<th>${esc(f.phases[j].name)}</th>`).join("")}</tr>
        ${idx.map((i) => `<tr><th>${esc(f.phases[i].name)}</th>${idx.map((j) => cell(i, j)).join("")}</tr>`).join("")}</table>
      <div class="hint">Acts where two particles touch, in series with the resin film between them (thermal conductivity). The diagonal is a filler against itself; an empty cell between two fillers takes the mean of their own values. The result lists how many contact faces each pair has.</div></div></div>`;
  }

  function renderComposition() {
    const el = $("#compBody");
    if (!el) return;
    if (state.planErrors.length) { el.innerHTML = `<div class="errs">${esc(state.planErrors.join("\n"))}</div>`; return; }
    if (!state.plan) { el.innerHTML = '<div class="hint">Computing…</div>'; return; }
    const c = state.plan.composition;
    const vm = $("#vfMatrix"); if (vm) vm.textContent = `${fmt(100 * c.vf_matrix)} vol%`;
    let h = `<table class="grid"><tr><th>Region</th><th class="n">vol %</th><th class="n">wt %</th></tr>
      <tr><td>${esc(((state.plan.labels || [])[0] || {}).name || state.form.matrix.name)}</td><td class="n">${fmt(100 * c.vf_matrix)}</td><td class="n">${fmt(100 * c.wt_matrix)}</td></tr>`;
    (c.matrix_regions || []).forEach((r, k) => {
      h += `<tr><td>${esc(r.name)}</td><td class="n">${fmt(100 * r.vf)}</td><td class="n">${fmt(100 * r.wt)}</td></tr>`;
      const el2 = $("#vfMr" + k); if (el2) el2.textContent = `${fmt(100 * r.vf)} vol%`;
    });
    // the names the plan gives (an image's classes are not the form's phases)
    (state.plan.phases || state.form.phases).forEach((p, i) => { h += `<tr><td>${esc(p.name)}</td><td class="n">${fmt(100 * c.vf[i])}</td><td class="n">${fmt(100 * c.wt[i])}</td></tr>`; });
    h += `</table><div class="hint" style="margin-top:5px">Density ${fmt(c.density)} g/cm³ · specific heat ${fmt(c.cp)} J/kg·K</div>`;
    el.innerHTML = h;
  }

  function leftDomain() {
    const f = state.form, pl = state.plan && state.plan.plan;
    if (f.source === "particle_list") {
      const pl = f.particles_in || {};
      return `<div class="sec"><div class="sh">${I(f.rve.quality)}Accuracy level</div><div class="sb">
          <div class="seg" id="qualitySeg">${["fast", "standard", "accurate"].map((q) => `<button data-q="${q}" class="${f.rve.quality === q ? "on" : ""}">${q[0].toUpperCase() + q.slice(1)}</button>`).join("")}</div>
          <div class="hint" style="margin-top:6px">${QUALITY_HINT[f.rve.quality]}</div></div></div>
        <div class="sec"><div class="sh">${I("cube")}Domain</div><div class="sb">
          <div class="note">The structure is drawn from the particle list ${esc(pl.name || "")}: its box and the voxel size entered on the Structure tab are the RVE${pl.film ? " (a film)" : ""}. There is one realisation.</div>
          <div data-live="domrec">${domRecHtml()}</div><div data-live="domchecks">${domChecksHtml()}</div></div></div>`;
    }
    if (f.source === "image") {
      const im = f.image || {};
      return `<div class="sec"><div class="sh">${I(f.rve.quality)}Accuracy level</div><div class="sb">
          <div class="seg" id="qualitySeg">${["fast", "standard", "accurate"].map((q) => `<button data-q="${q}" class="${f.rve.quality === q ? "on" : ""}">${q[0].toUpperCase() + q.slice(1)}</button>`).join("")}</div>
          <div class="hint" style="margin-top:6px">${QUALITY_HINT[f.rve.quality]}</div></div></div>
        <div class="sec"><div class="sh">${I("cube")}Domain</div><div class="sb">
          <div class="note">The structure is the image ${esc(im.name || "")}: its grid and voxel size are the RVE (Structure tab). There is one realisation; the image is taken as one periodic cell.</div>
          <div data-live="domrec">${domRecHtml()}</div><div data-live="domchecks">${domChecksHtml()}</div></div></div>`;
    }
    return `<div class="sec"><div class="sh">${I(f.rve.quality)}Accuracy level</div><div class="sb">
        <div class="seg" id="qualitySeg">${["fast", "standard", "accurate"].map((q) => `<button data-q="${q}" class="${f.rve.quality === q ? "on" : ""}">${q[0].toUpperCase() + q.slice(1)}</button>`).join("")}</div>
        <div class="hint" style="margin-top:6px">${QUALITY_HINT[f.rve.quality]}</div></div></div>
      <div class="sec"><div class="sh">${I("cube")}Domain</div><div class="sb">
        <div class="seg" id="domainSeg"><button data-film="0" class="${f.rve.film ? "" : "on"}">Periodic bulk</button><button data-film="1" class="${f.rve.film ? "on" : ""}">Thin film</button></div>
        ${f.rve.film ? `<div class="g2" style="margin-top:6px"><div><label class="f">Film thickness (z)</label><div class="row uin"><input type="number" step="any" data-k="rve.T_um" data-uk="rve.T_unit" data-num style="flex:1"><select data-k="rve.T_unit">${unitOpts()}</select></div></div>
            <div><label class="f">Grid through the thickness</label><div class="hint" style="padding-top:6px" data-live="filmgrid">${filmGridHtml()}</div></div></div>
          <div class="g2" style="margin-top:4px"><div><label class="f">Matrix skin at each face <span class="u">empty = 1 voxel (none where the largest spheres need the room)</span></label><div class="row"><input type="number" step="any" min="0" data-k="rve.skin_um" data-uk="rve.T_unit" data-num placeholder="1 voxel" style="flex:1"><span class="hint" style="padding-top:6px">${LEN_LABEL[f.rve.T_unit || "um"]}</span></div></div><div></div></div>
          <div class="hint">x and y repeat periodically; z is the real film thickness. Every particle lies wholly inside the film: none is cut by the faces or continues through them, and a thin matrix skin stays at each face (0 lets particles touch the faces - the electrode plates of the through-thickness solve, through contacts whose area depends on the voxel size). Conduction and permittivity: along the film (x, y) the two faces are insulated; through it (z) two plates on the faces drive the flux, as in a measurement across the film. z is solved and displayed first.</div>`
          : `<div class="hint" style="margin-top:6px">The RVE repeats in x, y and z: a bulk material, or a layer much thicker than its particles.</div>`}</div></div>
      ${arrangementSec(f)}
      ${dispersionSec(f, pl)}
      <div class="sec"><div class="sh">${I("auto")}Grid</div><div class="sb">
        <label class="chk"><span class="switch"><input type="checkbox" data-k="rve.auto"><span></span></span> Automatic voxel size and RVE size</label>
        ${!f.rve.auto ? `<div class="g2"><div><label class="f">${f.rve.film ? "Lateral edge length (x, y)" : "RVE edge length"}</label><div class="row uin"><input type="number" step="any" data-k="rve.L_um" data-uk="rve.L_unit" data-num style="flex:1"><select data-k="rve.L_unit">${unitOpts()}</select></div></div>
            <div><label class="f">Voxel size</label><div class="row uin"><input type="number" step="any" data-k="rve.voxel_um" data-uk="rve.h_unit" data-num style="flex:1"><select data-k="rve.h_unit">${unitOpts()}</select></div></div></div>
            <div class="hint" style="margin-top:4px" data-live="gridtxt">${gridTxtHtml()}</div>
          <div class="hint">The grid size follows from the two: edge length ÷ voxel size, rounded to an even number of voxels. A grid-size variable remains in the DOE tab for convergence studies.</div>` : ""}
        <label class="chk"><input type="checkbox" data-k="rve.auto_enlarge"> Enlarge the RVE when the criteria are not met</label>
        <label class="chk"><input type="checkbox" data-k="rve.periodic_array"> Periodic array: the box is one cell of an ordered array (a benchmark)</label>
        ${f.rve.periodic_array ? `<div class="hint">The RVE is solved as one cell of a periodic array - one sphere per cell is Rayleigh's simple cubic array - so the size, particle-count and octant criteria of a random RVE are shown as not applicable. For a random material leave it off.</div>` : ""}
        <div class="hint">Off by default: the RVE is used as entered, and the criteria below report whether it meets them.</div>
        <label class="f">Realisations</label>
        <select data-k="rve.realisations.mode"><option value="fixed">A fixed number</option><option value="settle">Until the mean settles (statistical RVE)</option></select>
        ${(f.rve.realisations || {}).mode === "settle"
          ? `<div class="g3"><div><label class="f">Interval target <span class="u">%</span></label><input type="number" min="0.05" max="50" step="0.1" data-k="rve.realisations.target_pct" data-num></div><div><label class="f">At least</label><input type="number" min="2" max="200" step="1" data-k="rve.realisations.n_min" data-num></div><div><label class="f">At most</label><input type="number" min="2" max="200" step="1" data-k="rve.realisations.n_max" data-num></div></div>
          <div><label class="f">Random seed <span class="u">of the first; each next one adds 1000</span></label><input type="number" min="0" data-k="rve.seed" data-num></div>
          <div class="hint">For an RVE too large to solve: a smaller box, solved again with a new random arrangement until the 95 % confidence interval of every mean is within the target. The interval of n realisations is t·s/√n (s the scatter between them, t Student's), so the count follows from the scatter the first ones show: four times more realisations halve the interval. A box of at least six particle diameters is advisable (four biased the mean by 2.5 % in guide 6.7). The approach and its limit follow Kanit et al. (2003): small volumes give the effective property as the mean of enough realisations, but a volume that is too small biases the mean itself - with every boundary condition, least with periodic ones - so a larger RVE should be run once to confirm it. The RVE checks report the realisations used and how many a ±1 % and a ±2 % interval would need.</div>`
          : `<div class="g2"><div><label class="f">Number <span class="u">0 = level default</span></label><input type="number" min="0" max="10" data-k="rve.n_seeds" data-num></div><div><label class="f">Random seed</label><input type="number" min="0" data-k="rve.seed" data-num></div></div>
          <div class="hint">With two or more realisations, results carry a 95 % confidence interval. The random seed is also a DOE variable (Domain), for a study over realisations.</div>`}</div></div>
      <div class="sec"><div class="sh">${I("cube")}Recommended RVE</div><div class="sb" data-live="domrec">${domRecHtml()}</div></div>
      <div class="sec"><div class="sh">${I("checks")}Criteria before solving</div><div class="sb" data-live="domchecks">${domChecksHtml()}</div></div>`;
  }

  // How the particles are arranged: a random packing, or that packing sheared
  // in the resin by the particle dynamics (spheres in a periodic cube)
  function arrangementSec(f) {
    const sh = f.rve.arrangement === "sheared", pr = f.rve.arrangement === "pressed", sn = f.rve.arrangement === "sintered";
    const why = f.rve.film ? "a thin film" : (f.phases || []).some((p) => p.shape !== "sphere" && p.shape !== "network") ? "particles other than spheres" : "";
    // compression: solid fillers must be spheres (pores of any shape flow)
    const whyP = f.rve.film ? "a thin film" : (f.phases || []).some((p) => !isVoid(p) && p.shape !== "sphere" && p.shape !== "network") ? "solid fillers other than spheres" : "";
    const poreVf = (f.phases || []).filter(isVoid).reduce((a, p) => a + (p.fraction && p.fraction.basis === "vol" ? +p.fraction.value || 0 : 0), 0);
    const lat = f.rve.press_lateral || "xy";
    return `<div class="sec"><div class="sh">${I("permeability")}Particle arrangement</div><div class="sb">
        <div class="seg seg-wrap" id="arrSeg"><button data-arr="random" class="${sh || pr || sn ? "" : "on"}">Random packing</button><button data-arr="sheared" class="${sh ? "on" : ""}">After shear flow</button><button data-arr="pressed" class="${pr ? "on" : ""}">After compression</button><button data-arr="sintered" class="${sn ? "on" : ""}">After sintering</button></div>
        ${sn ? sinterInputs(f) : pr ? `<div class="g2" style="margin-top:6px"><div><label class="f">Compression along z (% of the height)</label><input type="number" min="1" max="80" step="1" data-k="rve.press_compression" data-num></div><div><label class="f">Strain rate (1/s)</label><input type="number" min="0.000001" step="any" data-k="rve.press_rate" data-num></div></div>
          <div class="g2"><div><label class="f">Sides (x, y)</label><select data-k="rve.press_lateral"><option value="xy" ${lat === "xy" ? "selected" : ""}>x and y free</option><option value="x" ${lat === "x" ? "selected" : ""}>x free, y held</option><option value="none" ${lat === "none" ? "selected" : ""}>x and y held</option></select></div>
            <div>${f.rve.press_cure ? `<label class="f">Longest time (s)</label><input type="number" min="0.001" step="any" data-k="rve.press_time_s" data-num>` : `<label class="f">Steps</label><input type="number" min="2" max="200" step="1" data-k="rve.press_steps" data-num placeholder="auto: one per 5 %">`}</div></div>
          <label class="chk" style="margin-top:6px"><input type="checkbox" data-k="rve.press_cure"> Cure during the compression</label>
          <label class="chk" style="margin-top:6px"><input type="checkbox" data-k="rve.press_contact"> Contacts and friction: also press the spheres by particle dynamics</label>
          <div class="hint">The flow solve on the voxels carries the resin, not the contacts: a film between two spheres is one voxel wide, and nothing acts where surfaces slide. With this on (default) the same spheres are also pressed as rigid bodies with lubrication films of their real width, contact springs and Coulomb friction - the pair laws and inputs of Viscosity → particle dynamics (friction coefficient, roughness, closest approach, Hamaker constant, adhesion) - and the axial stress of that is drawn beside the flow's. Spheres of 5 µm at 50 vol% reach 11.5, 25 and 35 times the plain resin's stress after 30 % for friction 0, 0.25 and 0.5 (the shear viscosity of the same suspension: 10.9, 23.9, 35.2 times the resin's). It applies to spheres in one resin without pores or cure, with a side free; other cases keep the flow's stress alone.</div>
          ${f.rve.press_cure ? cureInputs(f) : ""}
          ${whyP ? `<div class="note warn">The compression moves solid fillers as rigid spheres, starting from a periodic cube; this structure has ${whyP}.</div>` : ""}
          ${lat === "none" && poreVf <= +f.rve.press_compression ? `<div class="note warn">With both sides held the volume lost (${fmt(+f.rve.press_compression)} % of the RVE) must come from pores; the structure has ${fmt(poreVf)} vol%. Add pores in the Structure tab or let a side expand.</div>` : ""}
          <div class="hint">The periodic RVE is a point inside a part pressed slowly while its resin still flows: it is shortened along z at this strain rate, and its sides expand freely (no stress across them), or one or both are held - then the volume lost must come from pores (Structure tab), which close. Each step solves the three-dimensional creeping flow of the whole RVE on its voxels - every resin with its viscosity (the main one by its flow model, a matrix region by its viscosity before cure), the filler spheres rigid, the pores a compressible gas - and moves the structure with it: the spheres as rigid bodies, the resins and the pores as material markers. An incompressible resin keeps its volume; with both sides held, the pores close. The result is the compressed box (its own shape, periodic) that the analyses then solve, the strain and the von Mises stress of every region, and the compression step by step in 3D.</div>`
        : sh ? `<div class="g2" style="margin-top:6px"><div><label class="f">Sheared strain</label><input type="number" min="1" max="100" step="1" data-k="rve.shear_strain" data-num></div><div></div></div>
          ${why ? `<div class="note warn">The arrangement after shear flow is made for spheres in a periodic cube; this structure has ${why}.</div>` : ""}
          <div class="hint">The random packing is sheared in the resin by the particle dynamics of the viscosity analysis - lubrication, contacts with friction, van der Waals and adhesion as set there - and the particles are drawn where the flow leaves them: the arrangement a dispensed or moulded compound keeps when it cures. Flow along x, its velocity gradient through z (across the gap the compound flows in), vorticity along y. The strain is a whole number, so that the sheared box is periodic again; 10 lets the structure forget its random start. It takes as long as the viscosity at one shear rate (minutes on a GPU).</div>`
          : `<div class="hint" style="margin-top:6px">Particles packed at random. <b>After shear flow</b> shears this packing in the resin first (spheres): the structure of a cured underfill or mould compound. <b>After compression</b> compresses the periodic RVE while its resins flow: a compound or two resins pressed in a mould or a laminate, with pores that close. <b>After sintering</b> dries a paste of apart spheres and grows the necks between them over a temperature profile (copper and silver pastes, metal powders).</div>`}</div></div>`;
  }
  // the arrangement after sintering (rve.sint_*, solvers/sinter.py): the process, and what the materials need for it
  const SINT_NEEDED = ["sint_dDs", "sint_Qs", "sint_dDb", "sint_Qb", "sint_gamma", "sint_omega"];
  const hasSint = (p) => !!p && SINT_NEEDED.every((k) => p[k] !== undefined && p[k] !== null && p[k] !== "");
  const SINT_DEF = { sint_mode: "steps", sint_start_C: 25, sint_ramp: 10, sint_hold_C: 250, sint_hold_min: 30, sint_constraint: "free", sint_rate: 1, sint_contacts: 5, sint_pressure_MPa: 0, sint_solver: "fem" };
  function sinterInputs(f) {
    const rv = f.rve, tab = rv.sint_mode === "table", parts = (f.phases || []).filter((p) => +(p.fraction || {}).value > 0);
    const why = rv.film ? "a thin film (choose <b>shrinks along z only</b> below instead)" : parts.some((p) => p.shape !== "sphere") ? "particles other than spheres" : parts.some((p) => isVoid(p)) ? "pores as a phase (the pores here are what the liquid leaves)" : "";
    const miss = parts.filter((p) => !isVoid(p) && !hasSint(p.props)).map((p) => esc(p.name));
    const c = rv.sint_constraint || "free";
    return `${why ? `<div class="note warn">The arrangement after sintering starts from spheres in a periodic cube; this structure has ${why}.</div>` : ""}
      ${!miss.length ? "" : parts.some((p) => !isVoid(p) && hasSint(p.props)) ? `<div class="note">${miss.join(", ")}: no sintering constants, so an <b>inert inclusion</b>: it does not sinter and holds the particles around it back. Constants can be entered in the Material tab → Sintering.</div>`
        : `<div class="note warn">${miss.join(", ")}: no sintering constants (Material tab → Sintering). Copper and alumina carry published ones, the copper paste and the two silver inks fitted ones.</div>`}
      ${isVoid(f.matrix) ? "" : `<div class="note">The matrix is the liquid that leaves: for a sintered metal choose <b>Air / pore</b> as the matrix (Structure tab). A resin that stays in the pores is kept as it is here.</div>`}
      <div class="g2" style="margin-top:6px"><div><label class="f">Temperature</label><select data-k="rve.sint_mode"><option value="steps" ${tab ? "" : "selected"}>heat up and hold</option><option value="table" ${tab ? "selected" : ""}>table of time and temperature</option></select></div>
        <div><label class="f">Box</label><select data-k="rve.sint_constraint"><option value="free" ${c === "free" ? "selected" : ""}>free to shrink</option><option value="film" ${c === "film" ? "selected" : ""}>shrinks along z only (a film on a substrate)</option><option value="fixed" ${c === "fixed" ? "selected" : ""}>held at its size</option></select></div></div>
      ${tab ? `<label class="f">Time (min) and temperature (°C), one pair a line</label><textarea rows="5" data-k="rve.sint_table" placeholder="0 25&#10;22.5 250&#10;52.5 250" spellcheck="false"></textarea>`
        : `<div class="g2"><div><label class="f">Start (°C)</label><input type="number" step="any" data-k="rve.sint_start_C" data-num></div><div><label class="f">Heating rate (°C/min; 0: at once)</label><input type="number" min="0" step="any" data-k="rve.sint_ramp" data-num></div></div>
        <div class="g2"><div><label class="f">Hold temperature (°C)</label><input type="number" step="any" data-k="rve.sint_hold_C" data-num></div><div><label class="f">Hold time (min)</label><input type="number" min="0" step="any" data-k="rve.sint_hold_min" data-num></div></div>`}
      <div class="g2"><div><label class="f">Solids once the liquid has left (vol%)</label><input type="number" min="1" max="95" step="any" data-k="rve.sint_green" data-num placeholder="auto: 97 % of random close packing"></div><div><label class="f">Contacts per particle then</label><input type="number" min="0" max="6" step="any" data-k="rve.sint_contacts" data-num></div></div>
      <div class="g2"><div><label class="f">Rate factor</label><input type="number" min="0" step="any" data-k="rve.sint_rate" data-num></div><div><label class="f">Stop at a relative density (%)</label><input type="number" min="1" max="95" step="any" data-k="rve.sint_stop" data-num placeholder="empty: the whole profile"></div></div>
      <div class="g2"><div><label class="f">Pressure on the body (MPa)</label><input type="number" min="0" step="any" data-k="rve.sint_pressure_MPa" data-num></div><div><label class="f">Properties of the sintered body</label><select data-k="rve.sint_solver"><option value="fem" ${rv.sint_solver !== "voxel" ? "selected" : ""}>FEM, every neck at its own size</option><option value="voxel" ${rv.sint_solver === "voxel" ? "selected" : ""}>the methods of the Simulation tab</option></select></div></div>
      <div class="hint">The spheres start apart in the liquid, as the recipe of the Structure tab gives them. The liquid leaves: the box shrinks until the solids reach the content above, and the nearest particles meet. Then every contact grows a neck over the temperature profile - surface, grain-boundary and lattice diffusion with the constants of the particles' material - while the particles approach each other and the body shrinks as far as the box allows. The analyses solve the necked structure.</div>
      <div class="hint"><b>What is measured and what is not.</b> The shape of the necks and the properties for a given neck agree with exact solutions and published measurements without fitting. The speed does not transfer between powders: oxide, organics and grain size move it by factors of 100 and more. Fit the <b>rate factor</b> to one measured density, neck or resistivity of the real paste (two temperatures give the activation energy too).</div>
      <div class="hint"><b>Not included.</b> Particles other than spheres, the merging of single small particles into large ones, reactions of oxide or organics, rotation of the particles. The mean size grows where the material has growth constants (Material tab), which slows the sintering down; a phase that cannot sinter at the temperature is an inert inclusion. The FEM is the default because voxels conduct 2.4 times too well at a neck of 1.9 voxels and need five or more.</div>`;
  }

  // the cure of the resins while the RVE is compressed (rve.press_*)
  function cureInputs(f) {
    const ctl = f.rve.press_control || "rate";
    const resins = [f.matrix].concat(f.matrix_regions || []).filter(Boolean);
    const withC = resins.filter((m) => hasCure(m.props)), without = resins.filter((m) => !hasCure(m.props));
    return `<div class="g2" style="margin-top:4px"><div><label class="f">Mould temperature (°C)</label><input type="number" min="-50" max="400" step="any" data-k="rve.press_mold_C" data-num></div>
        <div><label class="f">Part thickness (mm) <span class="u">heat from the mould</span></label><input type="number" min="0" step="any" data-k="rve.press_part_mm" data-num></div></div>
      <div class="g2"><div><label class="f">Closing</label><select data-k="rve.press_control"><option value="rate" ${ctl === "rate" ? "selected" : ""}>at the strain rate</option><option value="stress" ${ctl === "stress" ? "selected" : ""}>at most an axial stress</option></select></div>
        <div>${ctl === "stress" ? `<label class="f">Axial stress (Pa)</label><input type="number" min="0" step="any" data-k="rve.press_stress_Pa" data-num>` : ""}</div></div>
      ${withC.length ? `<div class="hint">Curing: ${withC.map((m) => `<b>${esc(m.name)}</b> (gel at α = ${fmt(+m.props.gel_alpha)})`).join(", ")}${without.length ? `; ${without.map((m) => esc(m.name)).join(", ")} without cure constants, at a constant viscosity` : ""}.</div>`
        : `<div class="note warn">No resin has cure constants: set them in the Material tab (Cure kinetics and viscosity rise), or pick a resin that carries them (Epoxy).</div>`}
      <div class="hint">Each resin cures at the temperature of the RVE (Kamal–Sourour) and thickens towards its gel point (Castro–Macosko). The temperature starts at the mould's and rises with the heat of reaction, which the mould takes back over the part thickness (ρc L² / π² k). ${ctl === "stress" ? "The press closes at the strain rate above at most, and slower when the axial stress would exceed the limit: as the resins thicken the closing slows, and it stops at the gel point." : "The press closes at the strain rate; the stress rises as the resins thicken."} The compression ends when it is reached, when every resin has gelled, or at the longest time.</div>`;
  }

  // How evenly the particles fill the box: even, only in a region, graded
  // along an axis, or gathered in clusters (rve.dispersion; % in the form)
  const DISP_MODES = [["uniform", "Even"], ["region", "Region"], ["gradient", "Gradient"], ["clusters", "Clusters"]];
  function dispersionSec(f, pl) {
    const d = f.rve.dispersion || (f.rve.dispersion = { mode: "uniform" }), m = d.mode || "uniform";
    pl = pl || state.lastPlan;               // the last plan that worked, while a new one is computed or fails
    const vf = pl ? pl.features.filter((x) => !x.network).reduce((s, x) => s + (x.vf || 0), 0) : null;
    const pct = (v) => (vf === null || !isFinite(v) ? "—" : `${fmt(100 * v)} vol%`);
    const axisSel = `<div><label class="f">Axis</label><select data-k="rve.dispersion.axis">${["x", "y", "z"].map((a) => `<option value="${a}" ${(d.axis || "z") === a ? "selected" : ""}>${a}</option>`).join("")}</select></div>`;
    let body = "";
    if (m === "region") {
      const a = (+d.from || 0) / 100, b = (d.to === undefined ? 50 : +d.to) / 100;
      body = `<div class="g3" style="margin-top:6px">${axisSel}<div><label class="f">From <span class="u">% of the edge</span></label><input type="number" min="0" max="100" step="any" data-k="rve.dispersion.from" data-num></div><div><label class="f">To <span class="u">% of the edge</span></label><input type="number" min="0" max="100" step="any" data-k="rve.dispersion.to" data-num></div></div>
        <div class="hint">Particles only between these planes across the ${d.axis || "z"} axis, matrix elsewhere: a filler-rich layer, or a particle-free band. Every particle lies wholly inside the region (none is cut by its planes), and the loading there is raised to keep the volume fractions of the whole box: <b>${b > a ? pct(vf / (b - a)) : "—"}</b> inside, none outside.</div>`;
    } else if (m === "gradient") {
      const r = d.ratio === undefined ? 3 : +d.ratio;
      body = `<div class="g2" style="margin-top:6px">${axisSel}<div><label class="f">Loading at the end / at the start of the axis</label><input type="number" min="0.02" max="50" step="any" data-k="rve.dispersion.ratio" data-num></div></div>
        <div class="hint">The loading changes linearly along ${d.axis || "z"}, from <b>${pct(vf * 2 / (1 + r))}</b> at the start to <b>${pct(vf * 2 * r / (1 + r))}</b> at the end (a settled or segregated filler). The box repeats periodically, so the profile starts again at the far face; across the gradient, the properties are those of the layers in series, along it in parallel, whatever their order.</div>`;
    } else if (m === "clusters") {
      const fv = (d.cluster_vol === undefined ? 30 : +d.cluster_vol) / 100, sh = (d.share === undefined ? 45 : +d.share) / 100, n = d.n_clusters === undefined ? 4 : +d.n_clusters;
      const dc = pl && n > 0 ? Math.cbrt((6 * fv * pl.L_um * pl.L_um * (pl.film ? pl.T_um : pl.L_um)) / (Math.PI * n)) : null;
      body = `<div class="g3" style="margin-top:6px"><div><label class="f">Clusters</label><input type="number" min="1" max="64" step="1" data-k="rve.dispersion.n_clusters" data-num></div><div><label class="f">Box volume they take <span class="u">%</span></label><input type="number" min="2" max="80" step="any" data-k="rve.dispersion.cluster_vol" data-num></div><div><label class="f">Particles in them <span class="u">% of the volume</span></label><input type="number" min="0" max="100" step="any" data-k="rve.dispersion.share" data-num></div></div>
        <div class="hint">${n} spherical clusters${dc ? ` of about ${fmt(dc)} µm` : ""}, kept apart where the box allows, hold this share of the particles; the rest spread evenly: <b>${pct(vf * sh / fv)}</b> inside the clusters, <b>${pct(vf * (1 - sh) / (1 - fv))}</b> between them. A share below the volume they take makes particle-poor pockets (0: resin-rich pockets with no particle centred in them). The clusters are a statistical arrangement of the same particles, not fused agglomerates.</div>`;
    } else body = `<div class="hint" style="margin-top:6px">Particles spread evenly over the box at random, as a well-dispersed compound. <b>Region</b> places them only in a band, <b>Gradient</b> grades the loading along an axis, <b>Clusters</b> gathers part of them in clusters: the same recipe arranged unevenly, to compare with the even dispersion.</div>`;
    let peak = null;
    if (vf !== null && m === "region") { const a = (+d.from || 0) / 100, b = (d.to === undefined ? 50 : +d.to) / 100; peak = b > a ? vf / (b - a) : null; }
    if (vf !== null && m === "gradient") { const r = d.ratio === undefined ? 3 : +d.ratio; peak = vf * 2 * Math.max(r, 1) / (1 + r); }
    if (vf !== null && m === "clusters") { const fv = (d.cluster_vol === undefined ? 30 : +d.cluster_vol) / 100, sh = (d.share === undefined ? 45 : +d.share) / 100; peak = vf * Math.max(sh / fv, (1 - sh) / (1 - fv)); }
    const dense = peak !== null && peak > 0.64 ? `<div class="note warn">Where the particles are densest they would fill ${fmt(100 * peak)} vol%; equal spheres and most other particles pack at random to about 64 vol% at most. Spheres with a size distribution pack denser (their random close packing, Farr–Groot, which the run checks); otherwise lower the contrast or widen the region.</div>` : "";
    const warn = m === "uniform" ? "" : dense + (f.rve.arrangement === "sheared" ? `<div class="note warn">The arrangement after shear flow starts from an even dispersion; set the arrangement to random packing.</div>`
      : m === "region" && f.rve.film ? `<div class="note warn">A particle region is set in a periodic cube; in a thin film use a gradient or clusters.</div>` : "");
    return `<div class="sec"><div class="sh">${I("layers")}Particle dispersion</div><div class="sb">
        <div class="seg" id="dispSeg">${DISP_MODES.map(([k, l]) => `<button data-disp="${k}" class="${m === k ? "on" : ""}">${l}</button>`).join("")}</div>
        ${body}${warn}${m !== "uniform" ? `<div class="hint">The realised arrangement is measured on the voxels and shown with the results. The DOE tab can vary these values, e.g. to compare an even and a clustered dispersion of one recipe.</div>` : ""}</div></div>`;
  }

  function anCard(key, options = "") {
    const a = AN[key], on = !!state.form.analyses[key], dis = disabledReason(key);
    return `<div class="sec acard ${on ? "on" : ""} ${dis ? "dis" : ""}" data-card="${key}"><div class="sh" style="--ic:${a.color}">${I(a.icon)}<span>${a.title}</span><div class="grow"></div>
        <label class="switch" title="${esc(dis || "Include in the run")}"><input type="checkbox" data-an="${key}" ${on ? "checked" : ""} ${dis && !on ? "disabled" : ""}><span></span></label></div>
      <div class="sb"><div class="solver">${a.solver}</div><div class="outs">${a.out}</div>${dis ? `<div class="note warn">${dis}</div>` : ""}
        ${on && options ? `<div class="opts"><div class="cap">Options</div>${options}</div>` : ""}</div></div>`;
  }
  const num = (k, label, unit, step = "any") => `<div><label class="f">${label}${unit ? ` <span class="u">${unit}</span>` : ""}</label><input type="number" step="${step}" data-k="${k}" data-num></div>`;
  // the mechanical test: what a testing machine does to a specimen of the composite
  function mechOptions() {
    const o = state.form.options.mechtest || (state.form.options.mechtest = { mode: "compression", axis: "z", lateral: "free", control: "force", value: 100, area_mm2: 10 });
    const film = !!state.form.rve.film, ctl = o.control || "force";
    const unit = { displacement: "µm", strain: "%", force: "N", pressure: "MPa" }[ctl];
    const sel = (k, opts) => `<select data-k="options.mechtest.${k}">${opts.map(([v, l]) => `<option value="${v}" ${(o[k] || opts[0][0]) === v ? "selected" : ""}>${l}</option>`).join("")}</select>`;
    return `<div class="g2"><div><label class="f">Test</label>${sel("mode", [["compression", "Compression"], ["tension", "Tension"]])}</div>
        <div><label class="f">Load along</label>${sel("axis", [["z", "z"], ["x", "x"], ["y", "y"]])}</div></div>
      <div class="g2"><div><label class="f">Sides of the specimen</label>${sel("lateral", [["free", "Free (uniaxial stress)"], ["confined", "Confined (uniaxial strain)"]])}</div>
        ${num("options.mechtest.strength_MPa", "Matrix strength", "MPa, optional")}</div>
      <div class="g2"><div><label class="f">Controlled by</label>${sel("control", [["force", "Force"], ["pressure", "Pressure"], ["displacement", "Displacement"], ["strain", "Strain"]])}</div>
        ${num("options.mechtest.value", "Load", unit)}</div>
      <div class="g2">${num("options.mechtest.length_mm", "Specimen length along the load", film && (o.axis || "z") === "z" ? "mm, empty = film thickness" : "mm, empty = 10")}${num("options.mechtest.area_mm2", "Loaded area", "mm²")}</div>
      <div class="hint">A universal testing machine on a specimen of this composite: the specimen is a uniform bar - or a film between platens - and the RVE a material point inside it. <b>Free</b> sides contract or bulge freely (a tensile bar, or a film between lubricated platens); <b>confined</b> sides cannot move (a film bonded to platens much wider than it is thick, or a die). The force acts on the loaded area, the displacement on the specimen length. Includes elasticity automatically and adds one solve for the stress fields; the material is linear elastic, so the line is straight and tension and compression differ only in sign. With a matrix strength, the load at which its most stressed 0.1 % reaches it is the estimated onset of yielding or cracking.</div>`;
  }
  // thermal stress and warpage of a film: cured at T_ref, in service with a
  // temperature on each face; free, on a substrate, or held flat
  function tmOptions() {
    const o = state.form.options.thermomech || (state.form.options.thermomech = { T_ref: 175, T_bottom: 25, T_top: 25, support: "free", substrate: { material_id: "si", thickness_um: 775 }, span_mm: 10, compare_uniform: true });
    const sup = o.support || "free", sub = o.substrate || (o.substrate = { material_id: "si", thickness_um: 775 });
    const sm = mat(sub.material_id || "si"), sp = sm ? sm.props : {};
    const film = !!state.form.rve.film;
    const mats = allMaterials().map((m) => `<option value="${m.id}" ${m.id === (sub.material_id || "si") ? "selected" : ""}>${esc(m.name)}</option>`).join("");
    return `${film ? "" : `<div class="note warn">Solved on a thin film between its two faces: tick 'Thin film' on the Domain tab and give its real thickness.</div>`}
      <div class="g3">${num("options.thermomech.T_ref", "Stress-free temperature", "°C (cure)")}${num("options.thermomech.T_bottom", "Bottom face (z = 0)", "°C")}${num("options.thermomech.T_top", "Top face", "°C")}</div>
      <div class="g2"><div><label class="f">Support</label><select data-k="options.thermomech.support"><option value="free" ${sup === "free" ? "selected" : ""}>Free film (bends and stretches)</option><option value="substrate" ${sup === "substrate" ? "selected" : ""}>On a substrate under the bottom face</option><option value="held" ${sup === "held" ? "selected" : ""}>Held flat (no bending, no stretching)</option></select></div>
        ${num("options.thermomech.span_mm", "Span of the warpage", "mm")}</div>
      ${sup === "substrate" ? `<div class="g2"><div><label class="f">Substrate material</label><select data-k="options.thermomech.substrate.material_id">${mats}</select></div>${num("options.thermomech.substrate.thickness_um", "Substrate thickness", "µm")}</div>
        <div class="g3"><div><label class="f">E <span class="u">GPa, empty = ${fmt(sp.E)}</span></label><input type="number" step="any" data-k="options.thermomech.substrate.E" data-num></div><div><label class="f">ν <span class="u">empty = ${fmt(sp.nu)}</span></label><input type="number" step="any" data-k="options.thermomech.substrate.nu" data-num></div><div><label class="f">CTE <span class="u">ppm/K, empty = ${fmt(sp.alpha)}</span></label><input type="number" step="any" data-k="options.thermomech.substrate.alpha" data-num></div></div>` : ""}
      <label class="chk"><span class="switch"><input type="checkbox" data-k="options.thermomech.compare_uniform"><span></span></span> Also at the uniform mean temperature (what the gradient adds)</label>
      <div class="hint">Three coupled steps. <b>Heat</b>: the steady temperature field of the film between its two face temperatures, with the thermal conductivities and the interface and contact resistances of the thermal analysis. <b>Stress</b>: every voxel expands from the stress-free temperature (where the film cured) by its own α - α1 below its Tg, α2 above, with the rubbery modulus there (Material tab, optional properties) - solved as an eigenstrain of the voxel finite elements with the film held in its plane. <b>Warpage</b>: classical laminate theory on that solution releases the film${sup === "substrate" ? " bonded to the substrate (a homogeneous layer at the bottom face's temperature)" : ""} until no force and no moment remain: in-plane strain, curvature κ and the warpage κL²/8 of a span L. Negative warpage: the edges rise (the face on top shrinks more). Elastic; viscoelastic relaxation and cure shrinkage are not included. ${sup === "held" ? "Held flat: the stress of a film clamped to a rigid carrier." : ""}</div>`;
  }
  // Joule heating of a film: a current density or a voltage between its faces
  function jhOptions() {
    const o = state.form.options.joule || (state.form.options.joule = { control: "current", values: "1e6, 1e7, 3e7, 1e8", T_amb: 25, R_th: 0.001 });
    const film = !!state.form.rve.film, cur = (o.control || "current") === "current";
    const tcr = [state.form.matrix].concat(state.form.phases || []).filter((m) => m && m.props && +m.props.tcr);
    return `${film ? "" : `<div class="note warn">Solved on a thin film between its two faces (the electrodes): tick 'Thin film' on the Domain tab and give its real thickness.</div>`}
      <div class="g2"><div><label class="f">Driven by</label><select data-k="options.joule.control"><option value="current" ${cur ? "selected" : ""}>Current density (A/m²)</option><option value="voltage" ${!cur ? "selected" : ""}>Voltage (V)</option></select></div>
        <div><label class="f">Steps <span class="u">${cur ? "A/m²" : "V"}, comma-separated, rising</span></label><input type="text" data-k="options.joule.values"></div></div>
      <div class="g2">${num("options.joule.T_amb", "Ambient temperature", "°C")}${num("options.joule.R_th", "Thermal resistance to ambient", "K·m²/W, per area")}</div>
      <div class="hint">At every step the potential is solved with each voxel's conductivity at its temperature, σ(T) = σ / (1 + TCR (T − 20 °C)), the heat of the current in every voxel follows, then the temperature it raises, and the two are solved in turn until the temperature changes by less than 1 mK. The faces sit at T<sub>amb</sub> + R<sub>th</sub>·P (P the heat per area of the film: R<sub>th</sub> carries the joint's path to ambient; 1e-3 K·m²/W is 10 K/W for 1 cm²). A set current through a conductor whose resistance rises with temperature can run away: the sweep stops at the step where the temperature no longer settles or exceeds 1000 °C. ${tcr.length ? `TCR set for ${tcr.map((m) => esc(m.name)).join(", ")}.` : "No material has a TCR (Material tab, optional): the conductivities stay constant."} The conductor must join the two faces (set the matrix skin to 0 on the Domain tab where particles touch the electrodes).</div>`;
  }
  // the via's thermal stress in its substrate (5.8.0): axisymmetric FEM
  function viaStressOptions(o) {
    const s = o.stress || (o.stress = { on: false, T_free: 150, T_use: 25, sub_E: 73, sub_nu: 0.22, sub_alpha: 3.8, core: "rve", R_factor: 10, compare: true, mesh: "standard" });
    const cu = mat(o.wall_material || "cu"), cp = cu ? cu.props : {};
    const CORE = { rve: "This composite (E, ν, α of the RVE)", value: "Values entered", cu: "Copper (a fully plated via)", none: "Empty (a conformal via)" };
    const head = `<label class="chk"><span class="switch"><input type="checkbox" data-k="options.via.stress.on"><span></span></span> Thermal stress in the substrate (axisymmetric FEM)</label>`;
    if (!s.on) return head;
    return `${head}
      <div class="g2">${num("options.via.stress.T_free", "Stress-free temperature", "°C (cure of the fill)")}${num("options.via.stress.T_use", "Temperature of use", "°C")}</div>
      <div class="g3">${num("options.via.stress.sub_E", "Substrate E", "GPa")}${num("options.via.stress.sub_nu", "Substrate ν", "")}${num("options.via.stress.sub_alpha", "Substrate CTE", "ppm/K")}</div>
      <div><label class="f">Core of the via</label><select data-k="options.via.stress.core">${Object.entries(CORE).map(([k, v]) => `<option value="${k}" ${(s.core || "rve") === k ? "selected" : ""}>${v}</option>`).join("")}</select></div>
      ${s.core === "value" ? `<div class="g3">${num("options.via.stress.core_E", "Core E", "GPa")}${num("options.via.stress.core_nu", "Core ν", "")}${num("options.via.stress.core_alpha", "Core CTE", "ppm/K")}</div>` : ""}
      <div class="g3"><div><label class="f">Wall E <span class="u">GPa, empty = ${fmt(cp.E)}</span></label><input type="number" step="any" data-k="options.via.stress.wall_E" data-num></div><div><label class="f">Wall ν <span class="u">empty = ${fmt(cp.nu)}</span></label><input type="number" step="any" data-k="options.via.stress.wall_nu" data-num></div><div><label class="f">Wall CTE <span class="u">ppm/K, empty = ${fmt(cp.alpha)}</span></label><input type="number" step="any" data-k="options.via.stress.wall_alpha" data-num></div></div>
      <div class="g2">${num("options.via.stress.R_factor", "Substrate disc around the via", "hole radii")}<div><label class="f">Mesh</label><select data-k="options.via.stress.mesh"><option value="standard" ${s.mesh !== "fine" ? "selected" : ""}>Standard (0.15 µm at the corners)</option><option value="fine" ${s.mesh === "fine" ? "selected" : ""}>Fine (0.075 µm)</option></select></div></div>
      <label class="chk"><span class="switch"><input type="checkbox" data-k="options.via.stress.compare"><span></span></span> Compare a conformal (empty) and a fully plated via at the same wall thicknesses</label>
      <div class="hint">The via cools (or heats) uniformly from the stress-free temperature to the temperature of use; the wall, the core and the substrate expand by their own α and stay bonded. Axisymmetric, linear elastic finite elements (9-node quadrilaterals) on half the via (mid-plane symmetry), graded to 0.15 µm at the wall's surfaces and the top; the substrate a disc of ${fmt(s.R_factor || 10)} hole radii. Reported: the substrate's tension at the interface half way along the via, on its top surface 1-20 µm from the hole's edge (the corner itself is a singular point of elasticity), along the interface, the wall's von Mises stress and how far the via's top sinks or rises. Checked against the concentric-cylinder solution at mid-height and against FEniCSx (DOLFINx) in the self-test. ${s.core === "rve" ? "Adds the elasticity and CTE analysis (the core's E, ν and α)." : ""} Not included: plasticity and creep of the copper, debonding, the pads and build-up layers.</div>`;
  }
  // a plated-through via filled with this composite (5.7.0)
  function viaOptions() {
    const o = state.form.options.via || (state.form.options.via = { hole_d_um: 100, length_mm: 1.8, plating_um: 20, throw: 1, sweep_um: "5, 10, 15, 20, 25", fill: "rve", pitch_um: 300, returns: "coax4", eps_r: 3.37, tan_d: 0.002, z_ref: 50, f_min: 1e3, f_max: 4e10, n_f: 121, f_ref: 1e10 });
    const ar = (+o.length_mm || 0) * 1000 / Math.max(+o.hole_d_um || 1, 1e-9);
    const RET = { coax4: "4 return vias around (square, at the pitch)", coax8: "8 return vias around (every neighbour)", gsg: "Ground-signal-ground in a row", sg: "One return via beside" };
    return `<div class="g3">${num("options.via.hole_d_um", "Hole diameter", "µm")}${num("options.via.length_mm", "Length (board thickness)", "mm")}${num("options.via.pitch_um", "Pitch", "µm")}</div>
      <div class="hint">Aspect ratio ${fmt(ar)}:1.</div>
      <div class="g2">${num("options.via.plating_um", "Wall plating at the hole's ends", "µm")}${num("options.via.throw", "Throwing power (middle / ends)", "")}</div>
      <div><label class="f">Wall thicknesses compared <span class="u">µm, comma-separated</span></label><input type="text" data-k="options.via.sweep_um"></div>
      <div><label class="f">Fill</label><select data-k="options.via.fill"><option value="rve" ${o.fill !== "value" ? "selected" : ""}>This composite (σ of the RVE along z)</option><option value="value" ${o.fill === "value" ? "selected" : ""}>A conductivity entered</option></select></div>
      <div class="g2">${o.fill === "value" ? num("options.via.fill_sigma", "Fill conductivity", "S/m") : ""}${num("options.via.wall_sigma", "Wall conductivity (empty: library copper)", "S/m")}</div>
      <div><label class="f">Return vias</label><select data-k="options.via.returns">${Object.entries(RET).map(([k, v]) => `<option value="${k}" ${o.returns === k ? "selected" : ""}>${v}</option>`).join("")}</select></div>
      <div class="g2">${num("options.via.eps_r", "Laminate εr", "")}${num("options.via.tan_d", "Laminate tan δ", "")}</div>
      <div class="g2">${num("options.via.f_min", "Lowest frequency", "Hz")}${num("options.via.f_max", "Highest frequency", "Hz")}</div>
      <div class="g2">${num("options.via.f_ref", "Reference frequency", "Hz")}${num("options.via.z_ref", "Port impedance", "Ω")}</div>
      ${viaStressOptions(o)}
      <div class="hint">The via as a transmission line along its axis: the plated wall around the fill (Bessel solution: from the DC resistance of the two in parallel to the wall's skin effect, and the share of the current the fill carries), the capacitance between the signal via and its return vias (multipole method), the laminate's losses, slices along the via for a wall thinner in the middle (throwing power). Includes the electrical analysis (the fill's conductivity along z). Pads, antipads, planes and the transitions to traces are not included: they need a 3D full-wave model of the stack-up.</div>`;
  }
  function gasDetails() {
    return `<details class="more"><summary>Gas properties (pores)</summary><div class="g2">${num("options.gas.viscosity_Pa_s", "Viscosity", "Pa·s")}${num("options.gas.density_kg_m3", "Density", "kg/m³")}
      ${num("options.gas.pressure_Pa", "Pressure", "Pa")}${num("options.gas.sound_speed_m_s", "Speed of sound", "m/s")}${num("options.gas.molar_mass_g_mol", "Molar mass", "g/mol")}${num("options.gas.diffusivity_m2_s", "Molecular diffusivity", "m²/s")}
      ${num("options.gas.molecule_diameter_nm", "Molecule diameter", "nm")}${num("options.gas.gamma", "Heat capacity ratio γ", "")}${num("options.gas.prandtl", "Prandtl number", "")}${num("options.temperature_K", "Temperature", "K")}</div></details>`;
  }
  function selectBar(keys) {
    const n = keys.filter((k) => state.form.analyses[k]).length;
    return `<div class="selbar"><span class="hint">${n} of ${keys.length} selected — several analyses run in one job</span>
      <button class="btn sm" data-anall="${keys.join(",")}">Select all</button><button class="btn sm" data-annone="${keys.join(",")}">Clear</button></div>`;
  }
  function leftAnalysis() {
    const po = state.form.options.porosimetry;
    const poro = `<div class="g2"><div><label class="f">Invading fluid</label><select data-k="options.porosimetry.fluid"><option value="mercury">Mercury (MIP)</option><option value="water">Water</option><option value="isopropanol">Isopropanol</option><option value="custom">Custom</option></select></div>${num("options.porosimetry.steps", "Pressure steps", "", "1")}
      ${po.fluid === "custom" ? num("options.porosimetry.surface_tension_N_m", "Surface tension", "N/m") + num("options.porosimetry.contact_angle_deg", "Contact angle", "°") : ""}</div>
      <div class="hint">Bubble points for water and isopropanol are reported for every fluid.</div>`;
    return selectBar(["morphology", "porosimetry", "pore_network", "percolation", "grains"]) +
      anCard("morphology") + anCard("porosimetry", poro) + anCard("pore_network") +
      anCard("percolation", `<div class="hint">Pore space uses face connectivity (a fluid cannot pass through a corner); solid phases use full connectivity, as a voxel finite-element model conducts through edge and corner contacts.</div>`) +
      anCard("grains") +
      `<div class="note">Structure analyses run on the first realisation. Local-thickness, pore-entry, ligament, percolation-class and geodesic-path fields become available in the 3D and 2D views, and the percolation analysis adds the route of the largest sphere that passes, with the sphere drawn at its true size.</div>`;
  }
  function leftSimulation() {
    const o = state.form.options;
    const dirs = o.directions || "z";
    const pw = (state.planWarnings || []).length ? `<div class="note warn">${state.planWarnings.map(esc).join("<br>")}<br>These analyses cannot run with the present structure; untick them, or change the structure. The plan of the structure is shown on the Domain tab regardless.</div>` : "";
    const general = `${pw}<div class="sec"><div class="sh">${I("solver")}Solver settings</div><div class="sb">
        <label class="f">Load directions</label><div class="row">${["z", "x", "y"].map((d) => `<label class="chk inline"><input type="checkbox" data-dir="${d}" ${dirs.includes(d) ? "checked" : ""}> ${d}${d === "z" ? " (through-thickness)" : ""}</label>`).join("")}</div>
        <div class="hint">z only by default: one solve per property. x and y add the in-plane values and the anisotropy; z is solved first, and its fields, arrows and field lines are the ones kept for the 3D and 2D views. EMI uses an in-plane direction (x when only z is set), the direction of the field in a shielding layer.</div>
        <label class="f">Solvers</label><select data-k="options.backend"><option value="puma">Built-in periodic FV and FANS, NASA PuMA for flow and diffusion (default)</option><option value="puma_fv">Conduction with NASA PuMA's FV (fixed end faces, comparison)</option><option value="builtin">Built-in solvers only (without NASA PuMA)</option></select>
        <label class="f">Thermal conductivity (k)</label><select data-k="options.thermal_method"><option value="fv">Periodic finite volume on the voxels (default)</option><option value="tet">Finite elements on a tetrahedral mesh fitted to the particles (FEM)</option>${o.backend === "puma" || !o.backend ? `<option value="fe">PuMA periodic finite elements on the voxels</option>` : ""}</select>
        <div class="hint">${(o.thermal_method || "fv") === "tet"
          ? `<b>Body-fitted tetrahedral FEM (the default from 5.12.0 to 5.14.0).</b> The lattice of the voxel corners is cut into tetrahedra and every tetrahedron is cut where it crosses a particle's exact surface, so that the interfaces are the particles' own (no voxel staircase). The resin film between two particles that come closer than the mesh is carried as an interface element of its own width (Thinnest resin film, below), and the interface resistance R<sub>int</sub> and the contact resistance R<sub>c</sub> sit on the true surfaces: R<sub>int</sub> on a particle-matrix interface split in two, R<sub>c</sub> in series with the film between two particles. The finite volume on the voxels carries the same films, and the two close in on one value from both sides (45 vol% alumina with 5 vol% BN in epoxy, 32³ to 128³: 1.43 → 1.55 W/m·K on the finite volume, 1.72 → 1.65 on this FEM). Linear elements, AMG-preconditioned conjugate gradients on all cores; on the same mesh FEniCSx gives the same values, and spheres with an R<sub>int</sub> meet the Hasselman–Johnson model to 0.03 %. It takes several times as long as the finite volume and about 3 GB at 128³. Anisotropic fillers, coated particles, networks, images and compressed structures are solved on the voxels (the run says so).`
          : `One value per voxel. Where two particles share voxel faces, the faces carry the thin resin film between them, with R<sub>int</sub> and R<sub>c</sub> in series (guide 5.5). On the Auto grid, 20 voxels across a particle, a dense packing reads about 3 % low for spheres and 9 % for irregular grains against the converged value. The tetrahedral FEM meshes the particles' own surfaces and approaches it from above, at several times the time and memory.`}</div>
        ${o.backend === "puma" || !o.backend ? `<label class="f">Other conduction properties (σ, Dk, μ<sub>r</sub>)</label><select data-k="options.cond_method"><option value="fv">Periodic finite volume on the voxels (default, fastest)</option><option value="tet">Finite elements on a tetrahedral mesh fitted to the particles (FEM)</option><option value="fe">PuMA periodic finite elements on the voxels</option></select>
        ${(o.cond_method || "fv") === "tet" ? `<div class="hint">The electrical conductivity, permittivity and permeability on the tetrahedral FEM of the thermal conductivity (the default from 5.13.0 to 5.14.0). On the voxels two particles in neighbouring voxels share a face, so the contacts of a packing are set by the grid: silver spheres 5 µm at 45 vol% in epoxy, one and the same arrangement, conduct 8.9·10<sup>5</sup> / 1.0·10<sup>5</sup> / 10<sup>-12</sup> S/m on voxels of 0.63 / 0.31 / 0.16 µm. Anisotropic fillers, coated particles, networks, images and compressed structures stay with the finite volume (the run says so).</div>` : ""}` : ""}
        ${o.backend === "puma" || !o.backend || (o.thermal_method || "fv") === "tet" ? `<label class="chk"><span class="switch"><input type="checkbox" data-k="options.crosscheck"><span></span></span> Also solve with the other method and compare</label>
        <div class="hint">Each problem is solved once. Ticked, a property on the FEM is solved again on the voxels with the periodic finite volume (and one on the voxels with the other voxel method), and both values are shown: the difference is the discretisation error of the voxels. It adds the time of the second solve. Flow uses PuMA's finite elements.</div>` : ""}
        <label class="f">Elasticity and CTE</label><select data-k="options.elastic_method"><option value="fans">Voxel FE, FFT-preconditioned (FANS, default)</option><option value="tet">Finite elements on a tetrahedral mesh fitted to the particles (FEM)</option><option value="puma">NASA PuMA FE (MINRES)</option><option value="fft">FFT, Moulinec–Suquet</option></select>
        ${(o.elastic_method || "fans") === "tet" ? `<div class="hint"><b>Body-fitted tetrahedral FEM for C, E, G, ν and α (the default from 5.13.0 to 5.14.0).</b> The mesh of the conduction FEM with linear displacement elements: the six unit strains and the thermal strain are solved together on all cores (multigrid-preconditioned conjugate gradients). A film of matrix between two particles thinner than the mesh is an interface element with the stiffness of a thin layer held between two stiff faces. On the same mesh FEniCSx gives the same stiffness and thermal stress to twelve digits. Against a measurement (glass spheres in epoxy, Smith 1976, 23 to 50 vol%) it is within −7 to +5 % where the voxel elements of the same grid are 6 to 20 % high: FANS carries the resin films between touching particles in the elements beside a contact (5.17.3), but a staircase of such elements along a slanted film shears less freely than the film - 10-25 % stiffer where stiff particles touch in a glassy resin, more in a soft or rubbery one (an EMC above T<sub>g</sub>: hot modulus +45 %). Up to 5.17.2 two touching particles shared a whole voxel face, bonded on both sides: 15 to 35 % high against the measurement, 55 vol% alumina in epoxy 35 GPa against 15 GPa on the FEM, and above T<sub>g</sub> a voxel skeleton (0.41-0.68 GPa against 0.15). It needs about 10 kB per voxel (2.7 GB at 64³, 5.0 GB at 80³) and 3-5 times the time of FANS; the Domain tab names the memory. It solves the particles as generated, touching at points; particles bonded over an area take a neck (Bonded contacts below; guide 12.2). Interfaces are bonded. The state above T<sub>g</sub>, the moisture swelling and the mechanical test are solved on the same mesh; films, coated particles, networks, images and compressed structures stay with FANS (the run says so), and so do the coupled analyses of a film. 'Also solve with the other method' adds the FANS values beside it.</div>` : `<div class="hint">FANS solves the voxel finite elements; since 5.17.3 an element of a particle beside another particle is a laminate of the particle and half the resin film between them, as the FEM's interface elements are (PuMA FE and the FFT scheme join touching particles through the faces they share). A staircase of such elements along a slanted film stays stiffer than the film: E about 10-25 % above the FEM where stiff particles touch in a glassy resin, more in a soft matrix such as silicone. The FEM meshes the particles' own surfaces and the films between them (guide 12.2).</div>`}
        ${(o.elastic_method || "fans") === "fans" ? `<div class="hint">FANS (the default again since 5.15.0, for its speed) solves the same voxel finite elements as PuMA (identical results) with conjugate gradients preconditioned by the exact inverse of a homogeneous reference medium. Its iteration count does not grow with the grid (about 60 for 10<sup>-6</sup>), where PuMA's MINRES needs more iterations the larger the grid.</div>` : ""}
        ${o.elastic_method === "tet" || o.cond_method === "tet" || (o.thermal_method || "fv") === "tet" ? `<label class="f">Tetrahedral mesh</label><select data-k="options.tet_mesh"><option value="auto">Auto: graded where it has a quarter fewer tetrahedra, the lattice otherwise (default)</option><option value="lattice">On the lattice of the voxel corners</option><option value="graded">Graded: cells sized by the particles (octree)</option></select>
        <div class="g2"><div><label class="f">Touching and overlapping particles</label><select data-k="options.tet_overlap"><option value="separate">Separated by a resin film, on the FEM and on the voxels (default)</option><option value="merged">Merged into one solid where they touch or overlap</option></select></div><div><label class="f">Thinnest resin film <span class="u">nm · auto</span></label><input type="text" data-k="options.tet_film_nm" placeholder="auto"></div></div>
        <div class="hint"><b>On the voxels</b> (5.16.0) every voxel face two particles share carries the resistance of the resin film at that place - the thinnest film where they are closest, the gap of the two surfaces beside it - so that touching particles meet through a film as on the FEM, not through whole voxel faces as one solid (up to 5.15.0). Measured against the FEM with films on alumina in epoxy (spheres 40 and 60 vol%, cubes 45 vol%, irregular grains 50 vol%, two grids each): films on the voxels 3-14 % below the FEM and moving with the grid about as much as the FEM does; merged voxel faces 13-196 % above it, a uniform contact resistance of the thinnest film 6-116 % above, and an isolation gap in voxels changes with the grid and could not be kept above 45 vol% (guide 5.5). The contacts of conductive fillers (metals, carbon) chosen as true contacts keep their contact resistance R_c. <b>Overlapping particles</b> on the FEM. Particles that overlap in the structure (a loading finished by growing in place, or an overlap share entered on the Structure tab) are separated by default: the mesh cuts the two apart at the plane between them and keeps the depth of their overlap as a resin film of that width, so that they meet as two touching particles do and not as one particle joined by a neck. Measured on 60 vol% spheres with a 150:1 conductivity contrast (four structures each), separated overlaps of up to 2 % of the size gave −8 to 0 % on average against packings made without any overlap (single structures −11 to +5 %, as their arrangement varies), where merged ones gave +55 to +75 % (guide 7.2). Merged makes each overlap one solid: a neck the size of the overlap, as in a sintered or reacted contact (whose neck Bonded contacts sets directly). Particles of a phase whose overlap is permitted overlap on purpose and stay merged either way. <b>Thinnest resin film.</b> Two particle surfaces closer than this are held this far apart by the resin between them. Auto: the larger of the closest approach of two surfaces (1 nm), twice a resin layer bound to the surfaces (0 nm) and the surface roughness (5 nm), the roughness taken at most 1 % of the smallest dimension of the finest particles - the surface values of the particle-dynamics viscosity, so that one set describes both the flow and the contacts. A value entered is used as it is; the mesh raises a film thinner than 0.2 % of its spacing to that.</div>
        <label class="f">Contacts between particles</label><select data-k="options.particle_contacts"><option value="">By the structure (default): Auto for a packing the generator makes, the pairs drawn touching for a periodic array, a particle list or an image</option><option value="auto">Auto: the contacts of a cured composite, Z = Z<sub>max</sub> φ / φ<sub>m</sub> per particle</option><option value="touching">Only the pairs drawn touching</option>${!["auto", "touching", "", undefined, null, "2", "4", "6"].includes(String(o.particle_contacts ?? "")) ? `<option value="${esc(String(o.particle_contacts))}">${esc(String(o.particle_contacts))} contacts per particle</option>` : ""}<option value="2">2 contacts per particle</option><option value="4">4 contacts per particle</option><option value="6">6 contacts per particle (a jammed packing)</option></select>
        <label class="f">Particles that form contacts</label><select data-k="options.contact_set"><option value="conductive">The conductive fillers - metals, carbon - which flocculate in the resin (default); the others as drawn</option><option value="all">Every filler (a pressed or sintered powder)</option></select>
        <div class="hint"><b>Contacts between particles</b> (every property on the FEM: thermal and electrical conductivity, permittivity, permeability, elasticity and expansion, above T<sub>g</sub>, swelling, the mechanical test). The particles of a generated structure are almost all a resin gap apart (silver 45 vol%: 0.10 pairs per particle closer than 7.5 nm), while in a cured composite the particles flocculate in the uncured resin and the cure shrinkage presses them together. <b>Auto</b> takes the closest pairs, relative to their size, as contacts until Z = Z<sub>max</sub> φ / φ<sub>m</sub> per particle (Bueche 1972, Janzen 1975; φ<sub>m</sub> the maximum packing of the filler, Z<sub>max</sub> its contacts per particle: 6 for spheres, about 10 for elongated or flat particles, Donev et al. 2004), so that a network forms at the 1.5 contacts per particle Gurland measured for random dispersions of spheres (Trans. Metall. Soc. AIME 236 (1966) 642) - at φ<sub>c</sub> = 0.16 for equal spheres, 0.06-0.08 for flakes and rods. One network serves every property. A contact is a spot of radius √(2 R<sub>eff</sub> t<sub>0</sub>) where the two particles meet - Holm's constriction on each side, with R<sub>c,e</sub> (electrical) or R<sub>c</sub> (thermal) over the spot in series; Hertz-Mindlin springs 2E*a and 8G*a for the elasticity - and around it the gap the structure has drawn closed through the matrix film (Batchelor and O'Brien 1977). It is measured on the particles' exact shapes, not on the grid (touching silver spheres: within 1.5 % of the exact result from 10 to 40 cells across a particle). The contacts form among the conductive fillers (metals, carbon: an electrical conductivity of at least 100 S/m and 10<sup>3</sup> times the matrix's), which flocculate in the uncured resin - the case the model was derived and measured for. The other fillers keep the arrangement as drawn: glass spheres in a cast epoxy (Smith 1976, 39.6 vol%, measured 7.94 GPa) give 8.15 GPa as drawn and 10.9-11.0 GPa with Auto contacts among them. <span class="ui">Every filler</span> gives a pressed or sintered powder its contacts. In each property a pair takes part where both particles are at least twice the matrix (a thousand times for the electrical conductivity); a conductive matrix carries the current itself. A periodic array, a particle list or an image keeps the contacts it has. A network the closest pairs do not describe (aligned fibres, segregated networks) takes a number of contacts, or a calibration (guide 8.10).</div>
        <div class="g2">${num("options.tet_neck", "Bonded contacts: neck radius / particle radius", "", "0.05")}<div><label class="f">Material of the necks</label><select data-k="options.tet_neck_volume"><option value="keep">From the particles they join: the loading stays as entered (default)</option><option value="add">Added to the particles: the content rises (a powder free to shrink)</option></select></div></div>
        <div class="hint"><b>Bonded contacts.</b> At 0 (default) two particles meet at a point with matrix around it - a filler wetted by its resin. Glass spheres in epoxy measured by Smith (1976) are reproduced this way: 5.12 / 6.32 / 8.15 / 11.22 GPa against the measured 5.08 / 6.01 / 7.94 / 12.09 at 23 / 30 / 40 / 50 vol%, where the voxel elements of the same grid give 5.66 / 7.14 / 9.52 / 12.85. Above 0 two particles are joined where their surfaces come close: a neck of this radius (times the smaller particle's radius) where they touch, smaller where a gap is left - the contact of sintered, pressed or reacted particles, which conducts and carries load as the particle does. It is a property of the material's processing, not of the mesh; for AlSiC with 63 vol% SiC (measured 8.21 ppm/K) the expansion is 9.29 at 0, 8.97 at 0.45 and 8.83 at 0.6. Fit it to one measurement and predict the others. <b>Material of the necks</b> (5.18.2): each particle gives half of each of its necks from its own surface, so that particles and necks together hold the loading entered; or the necks come on top, and the log states the content reached (guide 12.2).</div>
        ${o.tet_mesh === "graded" || (o.tet_mesh || "auto") === "auto" ? `<div class="g3"><div><label class="f">Cells across a particle's smallest dimension</label><select data-k="options.tet_res">${[["auto", "Auto: by the accuracy level (Fast 6, Standard 10, Accurate 14)"], ["4", "4"], ["6", "6"], ["8", "8"], ["10", "10"], ["14", "14"], ["16", "16"]].map(([v, t]) => `<option value="${v}" ${String(o.tet_res ?? "auto") === v ? "selected" : ""}>${t}</option>`).join("")}</select></div><div><label class="f">Finest cell${(o.tet_mesh || "auto") === "auto" ? " (graded only; Auto: the voxel)" : ""}</label><select data-k="options.tet_refine"><option value="auto">Auto: as fine as the finest particle needs</option><option value="0">The voxel</option><option value="1">Voxel / 2</option><option value="2">Voxel / 4</option><option value="3">Voxel / 8</option><option value="4">Voxel / 16</option></select></div>${num("options.tet_contact", "Further levels where two particles meet", "", "1")}</div>
        <div class="hint"><b>Auto</b> (default) counts the cells of the graded octree before any tetrahedron is made and takes it where they are under 42 % of the voxels, with the voxel as the finest cell: the surfaces keep the resolution entered and the coarser cells away from them save the rest. Measured at the same voxel: 15 vol% voids in solder, 57 % of the tetrahedra and 62 % of the memory at +0.05 %; dense fillers (50 vol% alumina or silica) 79-93 %, where the lattice is kept - the surfaces are everywhere there. The accuracy lives at the surfaces: 4 cells across a particle instead of 10 made a 50 vol% TIM 7 % too conductive and an EMC 5 % too stiff.</div><div class="hint"><b>Graded mesh.</b> The lattice mesh carries the resolution of the finest particle through the whole RVE. The graded mesh is an octree: a cell is halved while a particle's surface runs through it and the cell is larger than that particle's smallest dimension over the number entered, neighbours differ by one level at most, and the cells are cut at the particles' exact surfaces as the lattice is. The finest cell may be smaller than the voxel, so a fibre or a fine filler that the voxel grid does not resolve is still meshed. It pays where the fine particles are few among coarse ones (grains with 0.6 vol% fibres 20 times thinner: 3.6 times fewer tetrahedra at the same finest cell, 14 times fewer one level finer); in a dense blend whose fines fill the gaps everywhere the surfaces are everywhere too, and it saves little (guide 7.2).</div>` : ""}` : ""}
        <label class="chk"><span class="switch"><input type="checkbox" data-k="options.resolution_check"><span></span></span> Resolution check: solve again on a 1.5× finer grid</label>
        <div class="hint">Off by default. When ticked, the same particles are drawn on a 1.5× finer grid and the conduction-type properties solved once more in the first direction (about 3.4× the cells); the result shows the change and a value extrapolated to fine voxels. Worth ticking when particles touch: a contact's area is set by the voxel size.</div>
        <label class="f">A structure that misses its loading</label><select data-k="options.loading_short"><option value="continue">Is solved as built, at the loading reached (default)</option><option value="stop">Is not solved: the run stops</option></select>
        <div class="hint">When a particle phase's voxels miss the loading entered by more than three times the tolerance of the quality level (Standard: 6 %), the volume-fraction check fails. By default (from 5.16.0) the structure is then solved as built: the loading reached is stated in the log, above the results, in the run list and in the report, so a value is never read as that of the loading entered. <b>Is not solved</b> stops the run before any solve and says what was reached (the default from 5.9.0 to 5.15.0); the structure stays in the run folder.</div>
        <label class="chk"><span class="switch"><input type="checkbox" data-k="options.reuse_runs"><span></span></span> Reuse the structure of a matching run</label>
        <div class="hint">A run keeps the structure it generated. Another run with the same geometry, grid and seed uses it instead of generating it again, and when nothing but the choice of analyses differs it continues that run: the analyses already there are kept and only the new ones are computed.</div>
        <label class="f">Structure generation</label><select data-k="options.gen_gpu"><option value="auto">The packing's relaxation on an NVIDIA GPU where one answers (default), on every CPU core otherwise</option><option value="off">On the CPU</option></select>
        <div class="hint">The particles of a dense packing are grown and pushed apart step by step (the clump relaxation: spheres, polyhedra, platelets and fibres as clumps of spheres) - most of the generation time of a dense structure. With an NVIDIA GPU these steps run on it (Taichi, CUDA), after a one-time check of the GPU's steps against the CPU's from the same states (the run log says the result); the steps are the same, and the packing is another sample of the same arrangement. Without a GPU, or when the check fails, they run on every CPU core as before.</div>
        <label class="f">Finite-volume solves (k, σ, Dk, μ<sub>r</sub>)</label><select data-k="options.fv_solver"><option value="auto">Auto: on an NVIDIA GPU where one answers and the grid fits in its memory, on the CPU otherwise (default)</option><option value="builtin">On the CPU</option><option value="amrex">AMReX adaptive grid with multigrid (GPU or CPU; needs 7 times the memory)</option></select>
        <div class="hint">All three solve the same periodic finite volume (interfaces, contacts and resin films included) and give the same values. <b>Auto</b> and <b>On the CPU</b> run the same conjugate gradients with an FFT preconditioner, about 44 bytes per voxel on the GPU and 38 on the CPU (a 656³ grid: 12 and 11 GB); a grid that does not fit in the GPU's free memory is solved on the CPU, never in shared memory. The GPU is checked once against the CPU. <b>AMReX</b> is an independent open-source solver to compare with: its adaptive grid with GMRES and multigrid takes 280 bytes per voxel and more. The log says before every solve where it runs, how much memory it takes and, where a GPU is present but not used, why.</div>
        <label class="f">Independent solves</label><select data-k="options.parallel_solves"><option value="auto">Side by side on the run's cores (default)</option><option value="off">One after another</option></select>
        <div class="hint">Each property, each load direction and each elastic load case is its own problem. A run splits its ${((state.settings || {}).threads) || 4} cores between these problems and the threads inside each one, whichever finishes first (13 problems on 16 cores: 8 side by side × 2 threads), within the free memory and longest first; when no problem is left waiting, the cores of each finished one go to those still running.</div>
        ${state.form.rve.film ? `${num("options.tol", "Tolerance", "")}<div class="hint">Area-specific resistance, sheet resistance and capacitance refer to the film thickness set on the Domain tab (${fmt(state.form.rve.T_um)} µm).</div></div></div>`
          : `<div class="g2">${num("options.tol", "Tolerance", "")}${num("options.thickness_mm", "Layer thickness", "mm")}</div>
        <div class="hint">The layer thickness converts effective properties into area-specific resistance, sheet resistance and capacitance.</div></div></div>`}`;
    return general + selectBar(["thermal", "electrical", "dielectric", "magnetic", "emi", "cte", "mechtest", "permeability", "filtration", "tortuosity", "acoustics", "radiation", "viscosity"]) +
      anCard("thermal", `<label class="chk"><span class="switch"><input type="checkbox" data-k="options.knudsen"><span></span></span> Rarefied gas in small pores (Knudsen)</label>${num("options.temperature_K", "Gas temperature", "K")}
        <div class="hint">${state.form.phases.some((p) => (+p.r_int || 0) > 0 || (+p.r_contact || 0) > 0) ? `Interfacial resistances are set (${state.form.phases.filter((p) => (+p.r_int || 0) > 0 || (+p.r_contact || 0) > 0).map((p) => esc(p.name)).join(", ")}): the thermal solve runs on the built-in periodic finite-volume solver, which carries a resistance on every interface face.` : "Interfacial thermal resistances (filler–matrix R<sub>int</sub>, filler–filler contact R<sub>c</sub>) are set per phase on the Structure tab."}</div>`) +
      anCard("electrical") + anCard("dielectric") + anCard("magnetic") +
      anCard("emi", `<div class="g3">${num("options.emi.thickness_mm", "Thickness", "mm")}${num("options.emi.f_min_hz", "f min", "Hz")}${num("options.emi.f_max_hz", "f max", "Hz")}</div>
        <div class="g2"><div><label class="f">Method</label><select data-k="options.emi.method"><option value="complex">Frequency-resolved (σ + jωε on the RVE)</option><option value="static">Static σ and ε (earlier method)</option></select></div>${num("options.emi.n_freq", "Solved frequencies", "", "1")}</div>
        <div class="hint">Frequency-resolved: the RVE is solved with the complex admittivity of every region at each frequency, which captures the interfacial polarisation of conducting fillers and metal particles acting as conductors. Each frequency costs about one conduction solve per in-plane direction.</div>
        <label class="chk"><span class="switch"><input type="checkbox" data-k="options.emi.fullwave"><span></span></span> Full-wave simulation (10-100 GHz)</label>
        <label class="f">Full-wave solver</label><select data-k="options.emi.fullwave_engine"><option value="builtin">Built-in FDTD: an NVIDIA GPU where one answers, every CPU core otherwise (default)</option><option value="openems">openEMS (independent program, about 4 times as long)</option></select>
        <div class="hint">On by default. Simulates the RVE itself as a slab with Maxwell's equations (FDTD, voxel by voxel, no homogenisation) and compares its shielding with the homogenised slab. Takes minutes. The two can only agree while conducting fillers are thinner than their skin depth (see Validity) and the shielding stays below about 80 dB.</div>`) +
      anCard("cte", `${num("options.delta_T", "ΔT for thermal stresses", "K")}<label class="f">Stress maps</label><select data-k="options.thermal_bc"><option value="constrained">Constrained — zero mean strain (layer held rigidly)</option><option value="free">Free expansion — zero mean stress (phase mismatch only)</option></select><div class="hint">Constrained adds the stress of holding the whole composite still; free expansion leaves only what the phases do to each other, which is what a filler feels inside a free film. α and the stiffness do not depend on this choice.</div>
        <label class="chk"><span class="switch"><input type="checkbox" data-k="options.above_tg"><span></span></span> Also above Tg (rubbery resin: E above Tg, α2)</label>
        <div class="hint">Solves elasticity and CTE a second time with every material that has a glass transition in its rubbery state (optional properties E above Tg and CTE above Tg, ν 0.45, B-bar elements): the α2 and hot modulus of an EMC or underfill, which set warpage at reflow.</div>`) +
      anCard("mechtest", mechOptions()) +
      anCard("permeability", gasDetails()) +
      anCard("viscosity", viscosityOptions()) +
      anCard("thermomech", tmOptions()) + anCard("joule", jhOptions()) + anCard("via", viaOptions()) +
      anCard("cure", cureOptions()) +
      anCard("moisture", `<div class="g3">${num("options.moisture.thickness_mm", "Thickness", "mm")}${num("options.moisture.hours", "Exposure", "h")}<div><label class="f">Exposed faces</label><select data-k="options.moisture.sides"><option value="both">Both</option><option value="one">One (the other sealed)</option></select></div></div>
        <div class="hint">Uses the optional moisture properties of each material (Material tab): diffusivity D_w and saturated uptake c_sat at the test condition (e.g. 85 °C / 85 % RH) and the swelling coefficient CME. A material without them takes up no water. The uptake curve is Crank's solution for a plate of the given thickness; 168 h is the JEDEC level-1 soak.</div>`) +
      anCard("filtration", `<div class="g3">${num("options.filtration.face_velocity_m_s", "Face velocity", "m/s")}${num("options.filtration.n_particles", "Particles per size", "", "1")}${num("options.filtration.particle_density_kg_m3", "Particle density", "kg/m³")}</div>
        <div class="g3">${num("options.filtration.d_min_um", "Smallest particle", "µm")}${num("options.filtration.d_max_um", "Largest particle", "µm")}${num("options.filtration.n_sizes", "Sizes", "", "1")}</div>
        <div class="hint">Includes permeability automatically. Particles are followed through the solved flow with inertia, Brownian motion and interception; the pressure drop and the quality factor come from the computed K.</div>`) +
      anCard("tortuosity") +
      anCard("acoustics", `<div class="g3">${num("options.acoustics.thickness_mm", "Thickness", "mm")}${num("options.acoustics.f_min_hz", "f min", "Hz")}${num("options.acoustics.f_max_hz", "f max", "Hz")}</div><div class="hint">Includes permeability and diffusion automatically.</div>`) +
      anCard("radiation", `<div class="g2">${num("options.radiation.temperature_K", "Temperature", "K")}${num("options.radiation.refractive_index", "Refractive index", "")}${num("options.radiation.sources", "Ray sources", "", "1")}${num("options.radiation.rays", "Rays per source", "", "1")}</div>`) +
      `<div class="note">Problem size: ${state.plan ? `${gridTxt(state.plan.plan)} voxels, ${state.plan.plan.seeds} realisation(s)` : "—"}. Elasticity requires seven load cases and dominates the run time; server grid limits apply per solver. Flux, current, field and velocity solutions are stored as vectors, so the 3D and 2D views can show arrows and field lines beside the contour.</div>`;
  }
  // one run of the list
  // a structure solved as built short of the loading entered (pipeline: loading_short)
  function shortTxt(ls) {
    return `${fmt(100 * ls.reached)} vol% reached of ${fmt(100 * ls.target)} vol% entered`;
  }
  function shortNote(ls) {
    if (!ls) return "";
    const ph = (ls.phases || []).length > 1 ? ` (${ls.phases.map((p) => `${esc(p.name)} ${fmt(100 * p.reached)} of ${fmt(100 * p.target)} %`).join(", ")})` : "";
    // what the particles hold (5.16.0): the densest packing of the random starts, the spheres' random close packing
    const lim = (ls.densest ? ` The densest packing found holds ${fmt(100 * ls.densest)} vol%${ls.starts ? ` (${ls.starts} random starts)` : ""}.` : "")
      + (ls.rcp ? ` Random close packing of these spheres (Farr-Groot): ${fmt(100 * ls.rcp)} vol%.` : "");
    return `<div class="note warn"><b>Solved at the loading reached: ${shortTxt(ls)}</b>${ph}.${lim} The structure missed the loading entered, and every value here is that of the loading reached. Progressive overlap with a larger share (Structure - Gap between particles), a broader size distribution or a finer voxel reaches it; <span class="ui">A structure that misses its loading</span> (Simulation → Solver settings) can stop such a run instead.</div>`;
  }
  function runRow(j) {
    // what each run did: a structure only, or which analyses (one chip each),
    // its grid and its phases; a DOE case shows its variable values instead
    const chips = (j) => j.kind === "calibration" ? `<span class="rtag" style="--c:#8250df">Calibration</span>`
      : (j.kind === "structure" || !(j.analyses || []).length)
      ? `<span class="rtag struct">Structure</span>`
      : (j.analyses || []).map((a) => `<span class="rtag" style="--c:${(AN[a] || {}).color || "var(--accent)"}">${esc(SHORT_AN[a] || (AN[a] || {}).title || a)}</span>`).join("");
    return `<div class="run ${j.id === state.resultJob ? "on" : ""}" data-open="${j.id}">
      <i class="dot ${j.state}"></i><div class="nm">${esc(j.name || j.id)}
        <div class="rtags">${chips(j)}${j.grid ? `<span class="rgrid">${esc(j.grid)}</span>` : ""}${j.loading_short ? `<span class="rtag" style="--c:#d97706" title="Solved as built: the structure missed the loading entered">${esc(shortTxt(j.loading_short))}</span>` : ""}</div>
        ${j.doe_label ? `<small class="rvars">${esc(j.doe_label)}</small>` : (j.structure ? `<small class="rstruct" title="${esc(j.structure)}">${esc(j.structure)}</small>` : "")}
        <small>${STATE[j.state]}${j.state === "running" ? (j.phase === "gate" ? ` · ${esc(j.wait || "structure built, waiting for memory to solve")}` : " · " + Math.round(100 * j.progress) + " %" + (j.phase === "structure" ? " · structure" : j.phase === "solve" ? " · solving" : "") + (j.threads ? ` · ${j.threads} cores` : "")) : ""}${j.state === "queued" ? " · " + esc(j.wait || "position " + j.queue_position) : ""} · ${secs(j.elapsed_s)}</small></div>
      <div class="acts">${["running", "queued"].includes(j.state) ? `<button class="btn sm danger" data-stop="${j.id}" title="Stop">${I("stop")}</button>`
        : `${["stopped", "failed"].includes(j.state) ? `<button class="btn sm" data-restart="${j.id}" title="Start this run again: its own inputs in its own folder; a structure it had finished is used again">${I("play")}</button>` : ""}<button class="btn sm" data-del="${j.id}" title="Delete">${I("delete")}</button>`}</div></div>`;
  }
  function runsHTML() {
    if (!state.jobs.length) return '<div class="empty">' + I("runs") + '<div>No runs yet.</div></div>';
    // runs of the other work folders of the workspace (earlier days, other
    // sessions or browsers, folders opened in Runs), folded per folder below
    // the open one; a study in such a folder folds into one row there too
    const here = state.jobs.filter((j) => j.in_current !== false), there = state.jobs.filter((j) => j.in_current === false);
    const folders = [...new Set(there.map((j) => j.folder || "—"))].sort().reverse();
    const tail = folders.map((fd) => {
      const js = there.filter((j) => (j.folder || "—") === fd), open = !!(state.openFolders || {})[fd];
      return `<div class="run study fgroup ${open ? "open" : ""}" data-fgroup="${esc(fd)}"><i class="dot done"></i><div class="nm">${I("open")} ${esc(fd)}
          <small>Work folder · ${js.length} run${js.length === 1 ? "" : "s"}</small></div><div class="acts"><button class="btn sm" data-fgroup="${esc(fd)}" title="${open ? "Collapse" : "Show its runs"}">${open ? "−" : "+"}</button></div></div>`
        + (open ? `<div class="substack">${grouped(js).join("")}</div>` : "");
    });
    const out = grouped(here);
    if (tail.length) out.push(`<div class="hint" style="margin:8px 2px 4px">Other work folders of this workspace</div>`, ...tail);
    return out.join("") || '<div class="empty">' + I("runs") + '<div>No runs in this work folder yet.</div></div>';
  }
  // the rows of a list of runs. A study queues up to 64 cases; listed one by
  // one they bury every earlier result, so a study collapses into a single
  // row that opens on a click.
  function grouped(list) {
    const one = runRow;
    const seen = new Set(), out = [];
    list.forEach((j) => {
      if (!j.doe) { out.push(one(j)); return; }
      if (seen.has(j.doe)) return;
      seen.add(j.doe);
      const cases = state.jobs.filter((x) => x.doe === j.doe);
      const n = (st) => cases.filter((x) => x.state === st).length;
      const open = !!state.openDoe[j.doe];
      const study = (state.doeList || []).find((s) => s.id === j.doe);
      const live = n("running") + n("queued");
      const dot = live ? "running" : (n("failed") + n("stopped") ? "failed" : "done");
      const el = cases.reduce((s, x) => s + (x.elapsed_s || 0), 0);
      out.push(`<div class="run study ${open ? "open" : ""}" data-doegroup="${j.doe}">
        <i class="dot ${dot}"></i><div class="nm">${esc((study && study.name) || "DOE study")}
          <small>DOE · ${cases.length} case${cases.length === 1 ? "" : "s"} · ${n("done")} done${live ? ` · ${n("running")} running, ${n("queued")} queued` : ""}${n("failed") ? ` · ${n("failed")} failed` : ""}${n("stopped") ? ` · ${n("stopped")} stopped` : ""} · ${secs(el)}</small></div>
        <div class="acts">${live ? `<button class="btn sm danger" data-doestop="${j.doe}" title="Stop the study: its running and queued cases">${I("stop")}</button>` : ""}<button class="btn sm" data-doeopen2="${j.doe}" title="Open the study">${I("preset")}</button>
          <button class="btn sm" data-doedel="${j.doe}" title="Delete the study and all its runs">${I("delete")}</button>
          <button class="btn sm" data-doetoggle="${j.doe}" title="${open ? "Collapse" : "Show the cases"}">${open ? "−" : "+"}</button></div></div>`
        + (open ? `<div class="substack">${cases.map(one).join("")}</div>` : ""));
    });
    return out;
  }
  function leftResults() {
    const r = state.result;
    let sel = '<div class="hint">No completed run is selected.</div>';
    if (r) {
      sel = `<div style="font-weight:700">${esc(r.name)}</div><div class="hint">${esc(r.created)} · ${secs(r.elapsed_s)} · ${backendTxt(r)}</div>${shortNote(r.loading_short)}
        <div class="tiles">${(r.headline || []).filter((h) => !h.dir).slice(0, 8).map((h) => `<div class="tile"><div class="v">${fmt(h.value)}</div><div class="l">${esc(h.label)}</div><div class="d">${esc(unitTxt(h.unit))}</div></div>`).join("")}</div>
        <div class="row wrap">${pill("pass")} ${r.check_counts.pass} ${pill("warn")} ${r.check_counts.warn} ${pill("fail")} ${r.check_counts.fail}</div>
        <div class="row wrap" style="margin-top:8px"><button class="btn sm primary" data-center="res">${I("table")}Result Viewer</button><button class="btn sm" data-center="vis">${I("view3d")}3D view</button><button class="btn sm" data-center="rep">${I("report")}Report</button><button class="btn sm" data-editspec>${I("open")}Edit this input</button></div>`;
    }
    return `<div class="sec"><div class="sh">${I("table")}Selected run</div><div class="sb">${sel}</div></div><div class="sec"><div class="sh">${I("runs")}Runs</div><div class="sb">${runsHTML()}</div></div>`;
  }

  /* ================================================================ inputs */
  // lengths stored in µm and shown in the unit chosen next to the input
  const LEN_UNITS = { nm: 1e-3, um: 1, mm: 1e3, cm: 1e4 };
  const LEN_LABEL = { nm: "nm", um: "µm", mm: "mm", cm: "cm" };
  const unitOpts = () => Object.keys(LEN_UNITS).map((u) => `<option value="${u}">${LEN_LABEL[u]}</option>`).join("");
  // a cube N³, a film N × N × Nz
  // a compressed box is no longer a cube: its own shape (the plan carries it), not N³
  const gridTxt = (pl) => (pl.shape && new Set(pl.shape).size > 1 ? pl.shape.join(" × ")
    : pl.film ? `${pl.N} × ${pl.N} × ${pl.Nz}` : `${pl.N}³`);
  const nVox = (pl) => pl.N * pl.N * (pl.film ? pl.Nz : pl.N);
  const unitScale = (el) => (el.dataset.uk ? LEN_UNITS[getPath(state.form, el.dataset.uk) || "um"] || 1 : 1);
  function fillInputs(root) {
    $$("[data-k]", root).forEach((el) => {
      let v = getPath(state.form, el.dataset.k);
      if (el.type === "checkbox") el.checked = !!v;
      else if (document.activeElement !== el) {
        if (el.dataset.uk && typeof v === "number") v = parseFloat((v / unitScale(el)).toPrecision(10));
        el.value = v === null || v === undefined ? "" : v;
        // an entry the form does not state is at its default, the first of the list
        if (el.tagName === "SELECT" && el.selectedIndex < 0 && (v === null || v === undefined || v === "")) el.selectedIndex = 0;
      }
    });
  }
  const RERENDER = /(\.shape|\.stack_layers|\.overlap|shell\.enabled|size\.unit|dist\.type|fraction\.basis|orientation\.mode|rve\.auto|rve\.L_unit|rve\.h_unit|rve\.T_unit|rve\.film|rve\.press_cure|rve\.sint_mode|options\.cure\.mode|rve\.periodic_array|rve\.press_control|rve\.press_lateral|rve\.realisations\.mode|porosimetry\.fluid|\.props\.E|\.name|particle_gap_vox|overlap_steps\.on|overlap_steps\.share|rve\.quality|fraction\.value|size\.d|section\.(?:from|to))$/;
  function onField(e) {
    const el = e.target;
    if (!el.dataset || !el.dataset.k) return;
    let v;
    if (el.type === "checkbox") v = el.checked;
    else if ("num" in el.dataset) v = el.value === "" ? null : Number(el.value) * unitScale(el);
    else v = el.value;
    setPath(state.form, el.dataset.k, v);
    const mcols = /^phases\.(\d+)\.(?:dist|dists\.(\w+))\.cols$/.exec(el.dataset.k);
    if (mcols) { psdReorder(+mcols[1], mcols[2]); saveForm(); renderLeft(); schedulePlan(0); return; }
    // the grid size follows from the edge length and the voxel size; an old
    // form's fixed grid size would otherwise override them silently
    if (/^rve\.(L_um|voxel_um)$/.test(el.dataset.k)) state.form.rve.N = null;
    if (/\.section\.mode$/.test(el.dataset.k) && v === "section") {
      const sec = getPath(state.form, el.dataset.k.replace(/\.mode$/, ""));
      if (sec && (+sec.from || 0) <= 0 && (+(sec.to ?? 100)) >= 100) { sec.from = 0; sec.to = 50; }
    }
    if (el.dataset.k === "rve.auto" && !v) manualFromPlan();
    if (el.dataset.ref !== undefined && el.dataset.ref !== "") el.classList.toggle("mod", Number(el.value) !== Number(el.dataset.ref));
    saveForm();
    // a choice (a select or a checkbox) can change what the panel shows - the
    // polyhedron kind, a distribution, an option's own fields - so it redraws
    // the panel at once; typed numbers redraw only for the keys in RERENDER
    if (e.type === "change" && (RERENDER.test(el.dataset.k) || el.tagName === "SELECT" || el.type === "checkbox")) { renderLeft(); renderRibbon(); }
    if (el.id === "caseName") $("#cTitle").textContent = state.form.name;
    schedulePlan();
  }
  function onDoeField(e) {
    const t = e.target;
    if (t.dataset.doe) {
      state.doe[t.dataset.doe] = t.type === "number" ? Number(t.value) : t.value;
      if (t.dataset.doe === "design" || t.dataset.doe === "edge") renderLeft();
      else if (t.dataset.doe !== "name") { const el = $(".note", $("#lbody")); if (el) el.textContent = `${doeCaseCount()} cases will be queued.`; }
      return;
    }
    const i = +t.dataset.pi, f = t.dataset.pf, p = state.doe.parameters[i];
    if (!p) return;
    if (f === "path") {
      const c = state.doeCat.find((x) => x.path === t.value);
      if (c) state.doe.parameters[i] = paramFrom(c);
      renderLeft();
      return;
    }
    if (f === "values") {
      // a list of levels: "22.51, 30.25, 39.6" (the study takes them as they are)
      p.values = t.value.split(/[,;\s]+/).filter(Boolean).map(Number).filter((v) => isFinite(v));
      const el = $(".note", $("#lbody")); if (el) el.textContent = `${doeCaseCount()} cases will be queued.`;
      return;
    }
    p[f] = f === "scale" ? t.value : Number(t.value);
    if (f === "steps") renderLeft();
  }
  function doeHasValues(p) { return Array.isArray(p.values) && p.values.length > 0; }
  function doeRangeLevels(p) {
    // the levels a range gives, as the study spaces them (doe.levels)
    const n = Math.max(1, Math.min(+p.steps || 1, 24)), lo = +p.min, hi = +p.max;
    if (n === 1) return [lo];
    const log = p.scale === "log" && lo > 0 && hi > 0;
    return Array.from({ length: n }, (_, k) => {
      const s = k / (n - 1);
      return +(log ? Math.exp(Math.log(lo) + s * (Math.log(hi) - Math.log(lo))) : lo + s * (hi - lo)).toPrecision(6);
    });
  }
  function onLibField(e) {
    const el = e.target, key = el.dataset.lk, id = state.libSel;
    if (!mat(id)) return;
    let m = state.custom[id];
    if (!m) m = state.custom[id] = Object.assign(clone(state.byId[id]), { override: true });
    if (key.startsWith("props.")) {
      const k0 = key.slice(6);
      // an optional value cleared is no longer set (not absorbing, no Tg)
      if (el.value === "" && OPT_ALL.some(([o]) => o === k0)) { delete m.props[k0]; libChanged(id); return; }
      if (el.value === "" || !isFinite(Number(el.value))) return;
      const k = key.slice(6), v = Number(el.value);
      m.props[k] = v;
      // anisotropic: k is the mean of the three axes (the closed-form estimates use it)
      if (ANISO_PROPS.some(([a]) => a === k)) {
        m.props.k = +((ANISO_PROPS.reduce((s, [a]) => s + Number(m.props[a] ?? m.props.k), 0) / 3).toPrecision(6));
        const kEl = $('#lbody [data-lk="props.k"]');
        if (kEl && document.activeElement !== kEl) kEl.value = m.props.k;
      }
      const base = state.byId[id];
      el.classList.toggle("mod", !!base && Number(base.props[k]) !== v);
    } else m[key] = el.value;
    const n = libChanged(id);
    // re-drawn on change only: re-drawing on every keystroke would take the focus
    if (e.type === "change") { renderLeft(); renderRibbon(); if (n && key.startsWith("props.")) toast(`Applied to ${n} region(s) of this case.`); }
  }
  async function importLibrary(input) {
    const file = input.files && input.files[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      const list = Array.isArray(data) ? data : data.materials || [];
      let n = 0;
      for (const m of list) {
        if (!m || !m.id || !m.props || !m.name) continue;
        state.custom[m.id] = { id: m.id, name: m.name, group: m.group || "custom", note: m.note || "", props: clone(m.props), override: !!state.byId[m.id] };
        libChanged(m.id); n++;
      }
      saveCustom(); renderLeft(); renderRibbon(); toast(`${n} material(s) imported.`);
    } catch (err) { toast("The file could not be read: " + err.message); }
    input.value = "";
  }
  function onMaterial(e) {
    const el = e.target;
    const path = el.dataset.mat, id = el.value, m = mat(id);
    if (!m) return;
    const entry = getPath(state.form, path);
    const prevMat = mat(entry.material_id);
    const prevName = entry.name;
    entry.material_id = id; entry.props = clone(m.props);
    if (path.startsWith("matrix_regions")) {
      // a matrix region keeps "· section" after its material's name
      if (!prevName || (prevMat && (prevName === prevMat.name || prevName === `${prevMat.name} · section`))) entry.name = `${m.name} · section`;
    } else if (!prevName || (prevMat && prevName === prevMat.name) || path === "matrix") entry.name = m.name;
    saveForm(); renderLeft(); renderRibbon(); schedulePlan(0);
  }

  let planTimer = null, planSeq = 0;
  function schedulePlan(delay = 450) {
    clearTimeout(planTimer);
    planTimer = setTimeout(async () => {
      const my = ++planSeq;
      try {
        const res = await api("POST", "/api/plan", state.form);
        if (my !== planSeq) return;
        const before = JSON.stringify(state.planWarnings || []);
        if (res.ok) { state.plan = res; state.lastPlan = res.plan; state.planErrors = []; state.planWarnings = res.warnings || []; } else { state.plan = null; state.planErrors = res.errors || ["Input error"]; state.planWarnings = []; }
        if (state.tab === "simulation" && JSON.stringify(state.planWarnings) !== before && !document.activeElement.closest("#lbody")) renderLeft();
      } catch (err) { state.plan = null; state.planErrors = [String(err.message || err)]; }
      renderComposition();
      const forced = state.forceRedraw;
      state.forceRedraw = false;
      if ((state.tab === "domain" || state.tab === "structure") && (forced || !document.activeElement.closest("#lbody"))) renderLeft();
      refreshLive();
      renderPlanInfo();
    }, delay);
  }
  // the planner's memory check when the case needs more than this PC has (status "fail": above 90 % of its RAM)
  function memShort(pl) {
    const c = pl && (pl.checks || []).find((x) => x.id === "memory");
    if (!c || c.status !== "fail") return null;
    const mem = pl.memory_gb || {}, big = Object.keys(mem).sort((a, b) => mem[b] - mem[a])[0];
    const ram = (state.settings && state.settings.ram_gb) || (state.health && state.health.ram_gb) || null;
    return { need: c.value, ram, solver: big };
  }
  function renderPlanInfo() {
    const pl = state.plan && state.plan.plan;
    const ms = memShort(pl);
    const warn = (state.planWarnings || []).length ? ` · ${state.planWarnings[0]}`
      : ms ? ` · needs about ${fmt(ms.need)} GB of memory${ms.ram ? ` (this PC has ${fmt(ms.ram)} GB)` : ""} - see RVE checks` : "";
    $("#sbGrid").textContent = pl ? `Grid ${gridTxt(pl)} · voxel ${fmt(pl.h_um)} µm · ${pl.film ? `film ${fmt(pl.L_um)} × ${fmt(pl.L_um)} × ${fmt(pl.T_um)} µm` : `RVE ${fmt(pl.L_um)} µm`} · ${pl.quality_label}${warn}` : (state.planErrors.length ? "Input error: " + state.planErrors[0] : "");
    $("#sbGrid").style.color = state.planErrors.length || ms ? "var(--red)" : warn ? "var(--orange, #bc4c00)" : "";
    if (!pl) { $("#rveChecks").innerHTML = ""; $("#chkBadge").innerHTML = ""; return; }
    $("#rveChecks").innerHTML = checksRows(pl.checks);
    const bad = pl.checks.filter((c) => c.status !== "pass" && c.status !== "info").length;
    $("#chkBadge").innerHTML = bad ? `<span class="pill warn">${bad}</span>` : `<span class="pill pass">${pl.checks.length}</span>`;
  }
  function checksRows(checks) {
    return `<tr><th>Group</th><th>Check</th><th class="n">Value</th><th class="n">Criterion</th><th>Status</th><th>Note</th></tr>` +
      checks.map((c) => `<tr><td>${esc(c.group)}</td><td>${esc(c.label)}</td><td class="n">${Array.isArray(c.value) ? c.value.map(fmt).join("–") : fmt(c.value)} ${c.unit && c.unit !== "rel" ? esc(c.unit) : ""}</td>
        <td class="n">${Array.isArray(c.target) ? c.target.map(fmt).join(" – ") : fmt(c.target)}</td><td>${pill(c.status)}</td><td class="hint">${esc(c.note || "")}</td></tr>`).join("");
  }

  /* ================================================================ run */
  function queueRoom() {
    const st = state.settings;
    const cap = (st && st.concurrency) || (state.health && state.health.concurrency) || 1;
    // mine, for naming one of them in the message
    const busy = state.jobs.filter((j) => ["running", "queued"].includes(j.state));
    // everyone's, because the limit belongs to the machine: on a shared server
    // another person's run fills a slot that will not appear in my list
    const total = st && st.running !== undefined ? st.running + (st.queued || 0) : busy.length;
    return { cap, busy, total, free: cap - total };
  }
  async function submit(preview) {
    // One machine, one set of cores: the server starts the chosen number of
    // runs at once, within the memory budget. While runs are under way the
    // button reads "Add analysis" and a case goes into the queue, to start by
    // itself when a place and its memory are free (5.6; before, a full
    // machine refused it until a run ended).
    // A case that needs more memory than the PC has is not refused - the user knows the machine - but said
    // before it starts: it would page to the disk for hours or fail. Generating the structure alone needs little.
    const ms = !preview && memShort(state.plan && state.plan.plan);
    if (ms && !confirm(`This case needs about ${fmt(ms.need)} GB of memory${ms.solver ? ` (${ms.solver})` : ""}`
        + `${ms.ram ? `, and this PC has ${fmt(ms.ram)} GB` : ""}: it would page to the disk for hours or fail.\n\n`
        + `The Fast accuracy level (Domain tab), a smaller RVE, or the finite volume (Simulation → Solver settings) needs far less.\n\n`
        + `Run it anyway?`)) return;
    const q = queueRoom(), adding = anyLive();
    const body = clone(state.form);
    body.preview = !!preview;
    // the run on screen is the one to continue when it holds the same structure
    if (state.resultJob) body._continue = state.resultJob;
    try {
      const res = await api("POST", "/api/jobs", body);
      if (res.continued && state.resultJob === res.continued) { state.result = null; state.resultJob = null; state.viewerJob = null; }
      if (adding && !res.continued) {
        // the console stays on the run it follows; the new case waits in Runs
        await pollRuns();
        const nj = (state.jobs || []).find((x) => x.id === res.id);
        toast(`Added to the queue: "${esc(body.name || "case")}"`
          + (nj && nj.state === "queued" ? ` - ${nj.queue_position > 1 ? `${nj.queue_position - 1} ahead of it` : "next in line"}${q.free <= 0 ? `, it starts when one of the ${q.cap} places is free` : ""}` : " - started beside the others")
          + ". A click on it in Runs shows its inputs.", 7000);
        return;
      }
      attach(res.id, preview);
      toast(res.continued
        ? (res.kept && res.kept.length
          ? `Continuing the run with this structure: ${res.kept.join(", ")} kept, only the new analyses are computed.`
          : "Continuing the run with this structure: it is not generated again.")
        : res.structure_from ? "A new run on the structure an earlier run generated: it is not generated again."
        : preview ? "Structure generation has started." : "The analysis has been queued.", 6000);
      pollRuns();
    } catch (err) {
      toast("The run could not be started:\n" + err.message, 7000);
    }
  }
  /* Stop means stop, now: the server ends the run's process at once. A case of
     a DOE study stops its whole study (queued cases first, so that none starts
     in the place a stopped one leaves); the run list stops a single case. With
     no run followed here, every run in flight stops. */
  const isLive = (j) => j && ["running", "queued"].includes(j.state);
  function anyLive() { return (state.jobs || []).some(isLive); }
  async function stopActive() {
    const act = (state.jobs || []).find((j) => j.id === state.active);
    const activeLive = ["running", "queued"].includes(state.activeState);
    try {
      if (activeLive && act && act.doe) {
        const r = await api("POST", `/api/doe/${act.doe}/stop`);
        toast(`The DOE study is stopped: ${r.stopped} case${r.stopped === 1 ? "" : "s"}.`);
      } else if (activeLive && state.active) {
        await api("POST", `/api/jobs/${state.active}/stop`);
        toast("The run is stopped.");
      } else {
        const ls = (state.jobs || []).filter(isLive);
        const sids = [...new Set(ls.filter((j) => j.doe).map((j) => j.doe))];
        for (const sid of sids) await api("POST", `/api/doe/${sid}/stop`);
        for (const j of ls.filter((x) => !x.doe)) await api("POST", `/api/jobs/${j.id}/stop`);
        toast(ls.length ? `${ls.length} run${ls.length === 1 ? "" : "s"} stopped.` : "No run is going.");
      }
    } catch (err) { toast("The stop failed: " + err.message); }
    pollRuns();
  }
  function attach(id, preview) {
    state.active = id; state.seq = 0; state.history = {}; state.partial = {}; state.activeState = null; state.activePreview = !!preview;
    state.lastStage = null;
    state.liveFigs = []; state.livePick = null;
    // the run being followed takes over the Result Viewer with its provisional result
    if (state.resultJob && state.resultJob !== id) { state.result = null; state.resultJob = null; }
    try { localStorage.setItem("mpsim.active", id); } catch (e) { }
    $("#console").textContent = "";
    termReset();
    setDock("console", true);
    pollActive();
  }
  /* The Terminal tab: the run being followed as a terminal shows it - every
     line it writes, each stage, the iterations of the solvers as they go
     (a line per solve every few seconds) and, every 15 s or after a quiet
     spell, a heartbeat with its process tree's CPU use and memory - and on
     top whether the process is alive, working, waiting or silent. */
  const term = { lastSolve: {}, lastLine: 0, lastBeat: 0, follow: true, proc: null, busy: false };
  const hhmmss = () => new Date().toTimeString().slice(0, 8);
  function termPut(html) {
    const t = $("#term");
    if (!t) return;
    const pane = t;
    const near = pane.scrollTop + pane.clientHeight > pane.scrollHeight - 40;
    t.insertAdjacentHTML("beforeend", html);
    if (t.innerHTML.length > 600000) t.innerHTML = t.innerHTML.slice(-350000);
    if (term.follow && near) pane.scrollTop = pane.scrollHeight;
    term.lastLine = Date.now();
  }
  function termReset() {
    const t = $("#term");
    if (t) t.textContent = "";
    term.lastSolve = {}; term.lastLine = Date.now(); term.lastBeat = 0; term.lastStageName = null; term.endState = null;
  }
  function termEvents(ev) {
    let html = "";
    const ts = `<span class="t">[${hhmmss()}]</span> `;
    for (const e of ev.events) {
      if (e.kind === "line") {
        const tx = e.data.text || "";
        html += ts + `<span class="${/^\s*!!/.test(tx) ? "w" : ""}">${esc(tx)}</span>\n`;
      } else if (e.kind === "stage" && e.data.name !== term.lastStageName) {
        html += ts + `<span class="s">▶ ${esc(e.data.name)}</span> ${esc(e.data.detail || "")}\n`;
        term.lastStageName = e.data.name;
      }
    }
    // the solver's iteration, once every 3 s for each solve
    const sv = ev.solver;
    if (sv && sv.name && ev.state === "running") {
      const k = sv.name, last = term.lastSolve[k] || { t: 0, it: -1 };
      if (Date.now() - last.t > 3000 && sv.it !== last.it) {
        html += ts + `<span class="v">${esc(sv.name)}</span> · iteration ${sv.it} · residual ${fmt(sv.res)}${sv.target ? ` (target ${fmt(sv.target)})` : ""}\n`;
        term.lastSolve[k] = { t: Date.now(), it: sv.it };
      }
    }
    if (["done", "failed", "stopped"].includes(ev.state) && term.endState !== ev.state + state.active) {
      html += ts + `<span class="${ev.state === "done" ? "v" : "e"}">== ${STATE[ev.state] || ev.state}</span>\n`;
      term.endState = ev.state + state.active;
    }
    if (html) termPut(html);
  }
  async function pollProc() {
    const bar = $("#termBar");
    if (!bar || term.busy || !state.active) return;
    term.busy = true;
    try {
      const p = await api("GET", `/api/jobs/${state.active}/proc`);
      term.proc = p;
      const job = (state.jobs || []).find((j) => j.id === state.active);
      const nm = esc((job && job.name) || state.active);
      let lv = "", cls = "";
      const quiet = p.since_s || 0, cpu = p.cpu_pct || 0;
      if (p.state === "queued") { lv = "Queued"; cls = "wait"; }
      else if (p.state !== "running") { lv = STATE[p.state] || p.state; cls = p.state === "done" ? "ok" : "bad"; }
      else if (!p.alive) { lv = "Process not found"; cls = "bad"; }
      else if (p.phase === "gate") { lv = "Waiting for memory to solve"; cls = "wait"; }
      else if (cpu >= 20 || quiet < 20) { lv = "Working"; cls = "ok"; }
      else if (quiet < 180) { lv = "Quiet"; cls = "wait"; }
      else { lv = "No CPU use and no output"; cls = "bad"; }
      const cores = p.cpus || 1;
      bar.innerHTML = `<span class="lv ${cls}"><i></i>${lv}</span><span>${nm}</span>`
        + (p.state === "running" && p.alive ? `<span title="CPU use of the run's process tree, 100 % = one core">CPU ${Math.round(cpu)} % <span class="hint">of ${100 * cores} %</span></span>
          <span title="Memory of the run's processes">${(p.rss_gb || 0).toFixed(2)} GB <span class="hint">· ${(p.mem_free_gb || 0).toFixed(1)} GB free</span></span>
          <span>${p.n_procs} process${p.n_procs === 1 ? "" : "es"} · ${p.n_threads} threads</span>
          <span title="Seconds since the run last reported a line, a stage or a solver iteration">last output ${quiet < 1 ? "now" : secs(quiet) + " ago"}</span>` : "")
        + `<span>${esc(p.stage || "")}${p.solver && p.solver.name ? ` · ${esc(p.solver.name)} it ${p.solver.it}` : ""}</span>`
        + `<label style="margin-left:auto"><input type="checkbox" id="termFollow" ${term.follow ? "checked" : ""}> Follow</label>`;
      const fl = $("#termFollow");
      if (fl) fl.onchange = (e) => { term.follow = e.target.checked; };
      if (p.state === "running" && p.alive) {
        const since = Date.now() - term.lastLine;
        if (Date.now() - term.lastBeat > 15000 && since > 4000) {
          termPut(`<span class="t">[${hhmmss()}]</span> <span class="h">· alive: CPU ${Math.round(cpu)} % · ${(p.rss_gb || 0).toFixed(2)} GB · ${p.n_procs} processes · ${esc(p.stage || "")}${quiet > 30 ? ` · no output for ${secs(quiet)}` : ""}</span>\n`);
          term.lastBeat = Date.now();
        }
      }
    } catch (e) { /* the run's record is gone */ }
    finally { term.busy = false; }
  }
  let polling = false;
  async function pollActive() {
    if (!state.active || polling) return;
    polling = true;
    try {
      const jid = state.active;
      const ev = await api("GET", `/api/jobs/${jid}/events?after=${state.seq}`);
      if (state.active !== jid) return;              // another run was attached meanwhile
      const con = $("#console"), pane = $("#d-console");
      const nearBottom = pane.scrollTop + pane.clientHeight > pane.scrollHeight - 40;
      let text = "", liveDirty = false, partialDirty = false;
      for (const e of ev.events) {
        if (e.kind === "line") text += esc(e.data.text) + "\n";
        else if (e.kind === "stage") {
          // a stage's progress updates (same name) go to the status bar only
          if (e.data.name !== state.lastStage) text += `<span class="st">▶ ${esc(e.data.name)}</span> — ${esc(e.data.detail || "")}\n`;
          state.lastStage = e.data.name;
        }
        else if (e.kind === "partial") state.partial[e.data.key] = e.data.value;
        else if (e.kind === "figure") { if (!state.liveFigs.some((f) => f.name === e.data.name)) state.liveFigs.push(e.data); liveDirty = true; }
        else if (e.kind === "partial_result") partialDirty = true;
      }
      if (text) { con.insertAdjacentHTML("beforeend", text); if (con.innerHTML.length > 500000) con.innerHTML = con.innerHTML.slice(-300000); if (nearBottom) pane.scrollTop = pane.scrollHeight; }
      termEvents(ev);
      state.seq = ev.seq;
      state.history = ev.history || {};
      const prev = state.activeState;
      state.activeState = ev.state;
      const pct = Math.round(100 * (ev.state === "done" ? 1 : ev.progress || 0));
      $("#progBar").style.width = `${pct}%`;
      $("#sbState").innerHTML = `<i class="dot ${ev.state}"></i>${STATE[ev.state] || ev.state}${["running", "queued"].includes(ev.state) ? ` · ${pct} %` : ""}`;
      const sv = ev.solver;
      $("#sbStage").textContent = ev.state === "queued" ? `Queue position ${ev.queue_position}${ev.wait ? " · " + ev.wait : ""}` : `${ev.stage || ""}${ev.stage_detail ? " · " + ev.stage_detail : ""}${sv ? ` · ${sv.name}: iteration ${sv.it}, residual ${fmt(sv.res)}` : ""} · ${secs(ev.elapsed_s)}`;
      const running = ["running", "queued"].includes(ev.state);
      $("#btnStop").disabled = !running && !anyLive();
      if (prev !== ev.state && state.tab && ["home", "analysis", "simulation"].includes(state.tab)) renderRibbon();
      if (state.dtab === "conv") drawConv(sv);
      renderPartial();
      if (liveDirty || prev !== ev.state) renderLive(ev.state);
      if (running) pollLive();
      if (partialDirty && running) loadPartialResult(state.active);
      // a run that ended before the first poll after it was opened (a short DOE case clicked while running): its
      // result now - the Result Viewer otherwise kept saying it was running
      if (prev === null && ["done", "failed", "stopped"].includes(ev.state) && state.noResult && state.noResult.id === jid) {
        if (ev.state === "done") { state.noResult = null; await loadResult(jid); }
        else { state.noResult.state = ev.state; if (state.center === "res") renderResults(); }
      }
      if (["done", "failed", "stopped"].includes(ev.state) && prev !== ev.state && prev !== null) {
        const viewingOther = !!(state.resultJob && state.resultJob !== state.active && state.result && !state.result.partial);
        if (ev.state === "done" && viewingOther) {
          // another run is on display: it stays, the finished one waits in Runs
          const jj = (state.jobs || []).find((x) => x.id === state.active);
          toast(`"${esc((jj && jj.name) || "The run")}" is complete; a click on it in Runs opens its results.`, 6000);
        } else if (ev.state === "done") {
          await loadResult(state.active);
          if (state.cal && state.cal.resultJob === state.active) toast("The calibration is complete.");
          else if (state.activePreview) { toast("The structure has been generated."); setCenter("vis"); }
          // a reader on a study's page (a case of it was opened and finished meanwhile) stays there
          else if (["doe", "opt", "cal", "ai"].includes(state.center)) toast("The analysis is complete; its results are in the Result Viewer.");
          else { toast("The analysis is complete. The Result Viewer shows all results."); setCenter("res"); }
        } else toast(ev.state === "failed" ? "The run failed; the console contains the details." : "The run was stopped.", 6000);
        pollRuns();
      }
    } catch (err) {
      console.warn(err);
    } finally { polling = false; }
  }
  // one curve per solve: the load cases of an elastic run one after the
  // other, or the problems a run solves side by side at the same time
  const CONV_COLORS = ["#0b62c4", "#d1242f", "#1a7f37", "#8250df", "#bf8700", "#0a8ca6", "#cf222e", "#57606a",
    "#e36209", "#116329", "#953800", "#6639ba"];
  /* While a run goes on, each analysis' figures are drawn by a background
     process as soon as it finishes and appear here in the 3D/2D View, newest
     first; a click shows one large. The Result Viewer meanwhile shows the
     analyses finished so far (result.partial.json). */
  function renderLive(st) {
    const box = $("#liveBox");
    if (!box) return;
    const running = ["running", "queued"].includes(st || state.activeState);
    const figs = state.liveFigs || [];
    // a finished run opened from Runs while another one runs: its own 3D
    // view, not the live solve of the run the console follows
    const other = !!(state.resultJob && state.resultJob !== state.active && state.result && !state.result.partial);
    const showing = !!(running && state.active) && !other;
    if (!showing) { box.hidden = true; liveStop(); return; }
    const url = (f) => `/api/jobs/${state.active}/figures/${encodeURIComponent(f.name)}?t=${f.seconds || 0}`;
    const pick = figs.find((f) => f.name === state.livePick) || figs[figs.length - 1];
    box.hidden = false;
    liveShell(box);
    const ft = box.querySelector('[data-lt="figs"]');
    if (ft) ft.textContent = `Figures so far${figs.length ? ` (${figs.length})` : ""}`;
    box.querySelector("#liveFigs").innerHTML = !figs.length
      ? `<div class="livewait">${I("view3d")}<div><b>Results so far</b><br>The figures of each analysis appear here as soon as it finishes; the interactive 3D view opens when the run is complete.</div></div>`
      : `<div class="livemain"><div class="livehead"><b>Results so far</b> · ${figs.length} figure${figs.length === 1 ? "" : "s"} · <span class="hint">${esc(pick.title || pick.name)}</span></div>
          <img src="${url(pick)}" alt="${esc(pick.title || "")}"></div>
        <div class="livestrip">${figs.slice().reverse().map((f) => `<figure class="${f === pick ? "on" : ""}" data-livepick="${esc(f.name)}"><img src="${url(f)}" loading="lazy"><figcaption>${esc(f.group || "")}<br><small>${esc(f.title || f.name)}</small></figcaption></figure>`).join("")}</div>`;
  }
  /* ---- the live solve: the frames the running solves write about once a
     second (mpsim/live.py) - a section of a field as it converges, or the
     particles of the particle dynamics as they move. Solves side by side
     each have a slot; the list picks the one to watch (by default the
     newest one still running). */
  const LIVE = { pick: null, user: false, seq: {}, dem: null, demSlot: null, tab: "solve", busy: false };
  function liveShell(box) {
    if (box.querySelector("#liveSolve")) return;
    box.innerHTML = `<div class="livetabs"><button data-lt="solve" class="${LIVE.tab === "solve" ? "on" : ""}">Live solve</button><button data-lt="figs" class="${LIVE.tab === "figs" ? "on" : ""}">Figures so far</button>
        <span class="hint" style="margin-left:8px">The interactive 3D view opens when the run is complete.</span></div>
      <div class="livesolve" id="liveSolve" ${LIVE.tab === "solve" ? "" : "hidden"}><div class="lshead"><select id="liveSlot"><option value="">waiting for a solve…</option></select><span class="hint" id="liveRead"></span></div>
        <div class="lsbody" id="liveBody"><div class="livewait">${I("view3d")}<div><b>Live solve</b><br>The conduction, elasticity and viscosity solves show a section of their field here while they converge, and the particle dynamics its moving particles. PuMA's solves report their residual only (Solver convergence).</div></div></div></div>
      <div class="livefigs" id="liveFigs" ${LIVE.tab === "figs" ? "" : "hidden"}></div>`;
    box.querySelector(".livetabs").addEventListener("click", (e) => {
      const b = e.target.closest("[data-lt]");
      if (!b) return;
      LIVE.tab = b.dataset.lt;
      box.querySelectorAll("[data-lt]").forEach((x) => x.classList.toggle("on", x === b));
      box.querySelector("#liveSolve").hidden = LIVE.tab !== "solve";
      box.querySelector("#liveFigs").hidden = LIVE.tab !== "figs";
      if (LIVE.tab === "solve") { LIVE.seq = {}; pollLive(); }
    });
    box.querySelector("#liveSlot").addEventListener("change", (e) => { LIVE.pick = e.target.value; LIVE.user = true; LIVE.seq = {}; pollLive(); });
  }
  function liveStop() {
    if (LIVE.dem) { LIVE.dem.dispose(); LIVE.dem = null; LIVE.demSlot = null; }
    LIVE.seq = {}; LIVE.pick = null; LIVE.user = false;
  }
  async function liveBin(name) {
    const r = await fetch(`/api/jobs/${state.active}/live/${encodeURIComponent(name)}`, { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    return r.arrayBuffer();
  }
  async function pollLive() {
    const box = $("#liveBox");
    if (LIVE.busy || !state.active || !box || box.hidden || !box.offsetParent || LIVE.tab !== "solve") return;
    LIVE.busy = true;
    try {
      const slots = await api("GET", `/api/jobs/${state.active}/live`);
      const sel = $("#liveSlot");
      if (!sel) return;
      const opts = slots.map((h) => `<option value="${esc(h.slot)}">${esc(h.name)}${h.state === "done" ? " — done" : ""}</option>`).join("");
      if (sel.dataset.sig !== opts) { sel.innerHTML = opts || `<option value="">waiting for a solve…</option>`; sel.dataset.sig = opts; }
      // the newest solve still running, unless one was picked by hand
      const running = slots.find((h) => h.state !== "done");
      if (!LIVE.user || !slots.some((h) => h.slot === LIVE.pick)) LIVE.pick = (running || slots[0] || {}).slot || null;
      sel.value = LIVE.pick || "";
      const h = slots.find((x) => x.slot === LIVE.pick);
      if (h && LIVE.seq[h.slot] !== h.seq) { LIVE.seq[h.slot] = h.seq; await drawLive(h); }
    } catch (e) { /* the run folder may not exist yet */ }
    finally { LIVE.busy = false; }
  }
  async function drawLive(h) {
    const body = $("#liveBody"), read = $("#liveRead");
    if (!body) return;
    if (h.kind === "particles") {
      if (!LIVE.dem || LIVE.demSlot !== h.slot || LIVE.dem.n !== h.n) {
        if (LIVE.dem) LIVE.dem.dispose();
        const [rad, ph] = await Promise.all([liveBin(`${h.slot}_radii.f32`), liveBin(`${h.slot}_phase.u8`)]);
        LIVE.dem = window.DemLive(body, { slot: h.slot, radii: new Float32Array(rad), phase: new Uint8Array(ph), box_um: h.box_um, n: h.n });
        LIVE.demSlot = h.slot;
      }
      const [pos, sp] = await Promise.all([liveBin(`${h.slot}_pos.f32`), liveBin(`${h.slot}_speed.f32`)]);
      if (LIVE.dem) LIVE.dem.frame(new Float32Array(pos), new Float32Array(sp), h);
      read.innerHTML = `strain ${fmt(h.strain)} · μr ${h.eta != null ? fmt(h.eta) : "—"} · ${h.n.toLocaleString()}${h.n_total && h.n_total !== h.n ? ` of ${h.n_total.toLocaleString()}` : ""} spheres${h.state === "done" ? " · finished" : ""}`;
      return;
    }
    if (LIVE.dem) { LIVE.dem.dispose(); LIVE.dem = null; LIVE.demSlot = null; }
    const img = new Float32Array(await liveBin(`${h.slot}.f32`));
    const [ny, nx] = h.shape;
    let cv = body.querySelector("canvas");
    if (!cv) { body.innerHTML = `<canvas></canvas><div class="lsleg"></div>`; cv = body.querySelector("canvas"); }
    const W = body.clientWidth || 600, H = body.clientHeight || 400, dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const g = cv.getContext("2d");
    const off = document.createElement("canvas");
    off.width = nx; off.height = ny;
    const og = off.getContext("2d"), id = og.createImageData(nx, ny);
    const lo = h.vmin, hi = h.vmax, cm = (V.CMAPS && V.CMAPS.jet) || ((t) => [t, t, t]);
    for (let r = 0; r < ny; r++) for (let c = 0; c < nx; c++) {
      const v = img[r * nx + c], t = Math.min(1, Math.max(0, (v - lo) / (hi - lo || 1)));
      const [R, G, B] = cm(t), o = 4 * ((ny - 1 - r) * nx + c);          // y up
      id.data[o] = R * 255; id.data[o + 1] = G * 255; id.data[o + 2] = B * 255; id.data[o + 3] = 255;
    }
    og.putImageData(id, 0, 0);
    g.fillStyle = "#fff"; g.fillRect(0, 0, cv.width, cv.height);
    g.imageSmoothingEnabled = false;
    const s = Math.min((cv.width - 20 * dpr) / nx, (cv.height - 20 * dpr) / ny);
    g.drawImage(off, (cv.width - nx * s) / 2, (cv.height - ny * s) / 2, nx * s, ny * s);
    const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => { const [R, G, B] = cm(t); return `rgb(${Math.round(R * 255)},${Math.round(G * 255)},${Math.round(B * 255)}) ${t * 100}%`; }).join(",");
    body.querySelector(".lsleg").innerHTML = `<b>${esc(h.label || "")}</b><div style="display:flex;align-items:center;gap:6px;margin-top:4px"><span>${fmt(lo)}</span><div style="width:110px;height:10px;border:1px solid #afb8c1;background:linear-gradient(to right,${stops})"></div><span>${fmt(hi)}</span></div>`;
    read.innerHTML = `${esc(h.plane || "")} · iteration ${h.it ?? "—"} · residual ${h.res != null ? fmt(h.res) : "—"}${h.state === "done" ? " · converged" : ""}`;
  }
  async function loadPartialResult(id) {
    if (!id || (state.resultJob && state.resultJob !== id && state.result && !state.result.partial)) return;
    try {
      const r = await api("GET", `/api/jobs/${id}/result?partial=1`);
      if (state.activeState === "done") return;
      const j = state.jobs.find((x) => x.id === id);
      r.ended = j && ["stopped", "failed"].includes(j.state) ? j.state : null;
      state.result = r; state.resultJob = id;
      if (state.center === "res") renderResults();
    } catch (e) { /* not written yet */ }
  }

  function drawConv(sv) {
    const cv = $("#convChart");
    if (!cv || !cv.offsetParent) return;
    const hist = Array.isArray(state.history) ? { Residual: state.history } : (state.history || {});
    const names = Object.keys(hist);
    const series = [];
    let t0 = Infinity, t1 = -Infinity;
    names.forEach((n, i) => {
      const h = (hist[n] || []).filter((p) => p[1] > 0);
      if (!h.length) return;
      t0 = Math.min(t0, h[0][0]); t1 = Math.max(t1, h[h.length - 1][0]);
      series.push({ x: h.map((p) => p[0]), y: h.map((p) => p[1]), color: CONV_COLORS[i % CONV_COLORS.length], label: n,
                    width: names.length > 6 ? 1.4 : 2 });
    });
    const tgt = sv && sv.target;
    if (tgt && series.length) series.push({ x: [t0, t1], y: [tgt, tgt], color: "#e36209", dash: [5, 4], width: 1.4, label: "Target" });
    CH.line(cv, { series, ylog: true, xlabel: "Elapsed time (s)", ylabel: "Residual" });
  }
  function renderPartial() {
    const p = state.partial, rows = [];
    const lab = { thermal: ["Thermal conductivity", "W/m·K"], electrical: ["Electrical conductivity", "S/m"], dielectric: ["Relative permittivity", "-"], magnetic: ["Relative permeability", "-"], cte: ["CTE α", "ppm/K"] };
    for (const [k, [l, un]] of Object.entries(lab)) if (p[k]) rows.push(`<tr><td>${l}</td><td class="n">${p[k].map(fmt).join(" / ")}</td><td>${un}</td></tr>`);
    $("#partialBox").innerHTML = rows.length ? `<table class="grid"><tr><th>Property (xx / yy / zz)</th><th class="n">Value</th><th>Unit</th></tr>${rows.join("")}</table>` : '<div class="hint">Intermediate values appear here while a run is in progress.</div>';
  }
  // the run list, replaced only when it changed (it was rebuilt every 4 s under the pointer)
  function drawRuns() {
    const rl = $("#runsList"), rh = runsHTML();
    if (rl._html !== rh) { rl.innerHTML = rh; rl._html = rh; }
  }
  async function pollRuns() {
    try { state.jobs = await api("GET", "/api/jobs"); } catch (e) { return; }
    // /api/jobs is filtered to this user, but the concurrency limit is the
    // machine's and counts everyone. On a shared server that difference matters:
    // another person's run would not appear here, the Run button would stay
    // enabled, and the click would silently queue behind them. The settings
    // endpoint carries the authoritative counts, and it is a few bytes.
    try { state.settings = await api("GET", "/api/settings"); } catch (e) { /* keep the last */ }
    drawRuns();
    if (state.tab === "results") renderLeft();
    const running = state.jobs.filter((j) => j.state === "running").length, queued = state.jobs.filter((j) => j.state === "queued").length;
    // The Run button is disabled once the machine is full, but that only shows
    // if the ribbon is redrawn when the count changes. Polling the run list
    // alone left the button looking clickable for the whole of a run, which is
    // what made a second click seem to do something. Redrawn on change only, so
    // the ribbon is not rebuilt under the pointer every four seconds.
    const inflight = running + queued;
    if (inflight !== state._inflight) {
      state._inflight = inflight; renderRibbon();
      // the header's button too: Run, or Add while runs are under way; and the study's own
      headerRun();
      const mk = $('[data-act="doeCreate"]');
      if (mk) mk.innerHTML = doeCreateLabel();
    }
    $("#btnStop").disabled = !inflight && !["running", "queued"].includes(state.activeState || "");
    // a run going on (started in another tab, a study, or before this page
    // loaded) is followed when the one followed here has finished: its live
    // solve, console and result then appear here as for a run started here
    const live = state.jobs.find((j) => ["running", "queued"].includes(j.state) && j.kind !== "calibration" && !j.doe);
    if (live && live.id !== state.active && !["running", "queued"].includes(state.activeState || "")) attach(live.id, !(live.analyses || []).length);
    // the limit is read from the live setting, not from the value the server
    // happened to start with, or the status bar contradicts the Home tab
    const st = state.settings;
    if (state.health) {
      const memWait = state.jobs.some((j) => (j.state === "queued" || j.phase === "gate") && /memory/.test(j.wait || ""));
      $("#sbServer").textContent = `${running} running · ${queued} queued${memWait ? " (waiting for memory)" : ""} · `
        + (st ? `${st.concurrency} at a time × ${st.threads} of ${st.cores} cores`
              : `${state.health.cores} cores`);
    }
  }
  /* A case of a DOE study: the console, status bar and live view follow it as
     when it is picked in the Runs list, and the Result Viewer shows its result
     - the analyses finished so far while it runs, or a note that it has none
     yet - never the result of the case opened before. */
  async function openDoeCase(id) {
    const j = state.jobs.find((x) => x.id === id);
    const st = j ? j.state : null;
    const c0 = state.center;
    attach(id, false);
    state.result = null; state.resultJob = null;
    state.noResult = st === "done" ? null : { id, state: st || "queued", label: (j && ((j.meta && j.meta.doe_label) || j.doe_label || j.name)) || "" };
    if (st === "done") await loadResult(id);
    // a case stopped (or failed) after its structure was built keeps what it had finished: the structure and the analyses
    // done (5.16.0; it read as never started once the page had been left)
    else if (["running", "stopped", "failed"].includes(st)) await loadPartialResult(id);
    // the reader moved on while the case loaded (to the 3D view, say): the page they chose stays, showing this case
    // (5.14.0: the Result Viewer was forced back over it, and the 3D view kept the case before)
    if (state.center !== c0 && state.center !== "res") return;
    setCenter("res");
    renderResults();
  }
  async function openJob(id) {
    const j = state.jobs.find((x) => x.id === id);
    if (j && j.state === "done") {
      await loadResult(id);
      renderLive();                         // the live solve of another run gives way
      setCenter(state.center === "rep" ? "rep" : state.center);
      return;
    }
    // queued, running, stopped or failed: the console follows it and the
    // Result Viewer shows its inputs (the analyses it finishes replace them)
    attach(id, j && !(j.analyses || []).length);
    state.result = null; state.resultJob = null;
    state.noResult = { id, state: (j && j.state) || "queued", label: (j && (j.doe_label || j.name)) || "" };
    if (j && ["running", "stopped", "failed"].includes(j.state)) await loadPartialResult(id);
    setCenter("res");
    renderResults();
  }
  // the result of the last run asked for: a click on one run and then another, quicker than the first one loaded,
  // left the first one on screen (5.14.0)
  let resultSeq = 0;
  async function loadResult(id, fromViewer) {
    const tok = ++resultSeq;
    try {
      const got = await api("GET", `/api/jobs/${id}/result`);
      if (tok !== resultSeq) return;
      if (got && got.kind === "calibration") {
        // a calibration has its own page; the Result Viewer keeps its run
        const c = CAL();
        c.result = got; c.resultJob = id;
        drawRuns();
        setCenter("cal");
        if (state.tab === "calibration") { renderLeft(); renderRibbon(); }
        return;
      }
      state.result = got;
      state.resultJob = id;
      $("#cTitle").textContent = state.result.name;
      drawRuns();
      if (state.center === "res") renderResults();
      if (state.center === "rep") renderReport();
      // the 3D view on screen follows the run just loaded
      if (state.center === "vis" && !fromViewer) openViewer();
      if (state.tab === "results") { renderLeft(); renderRibbon(); }
    } catch (err) { toast("The result could not be loaded: " + err.message); }
  }

  /* A page refreshed while runs go on keeps the reader where they are. Replacing a page whole put its scroll
     boxes back at the top, and figures that had no height yet shortened it for a moment, which also threw a
     reader near the end up the page. keepScroll runs a rebuild and puts the scroll back, and holds it while
     figures above load, until the reader scrolls (at most 4 s); only a jump up is undone, so the browser's own
     anchoring still follows content that grows above. patchParts replaces only the parts of a page (elements
     with data-part) whose HTML changed and adds or removes parts, so nothing else is redrawn. */
  function keepScroll(box, rebuild) {
    const top = box.scrollTop, left = box.scrollLeft, beh = box.style.scrollBehavior;
    box.style.scrollBehavior = "auto";
    rebuild();
    const put = () => { if (box.scrollTop < top - 1) box.scrollTop = top; if (box.scrollLeft !== left) box.scrollLeft = left; };
    put();
    if (box._unhold) box._unhold();
    const ev = ["wheel", "pointerdown", "touchstart", "keydown"];
    const onload = () => put();
    const off = () => {
      ev.forEach((t) => box.removeEventListener(t, off));
      box.removeEventListener("load", onload, true);
      clearTimeout(timer); box._unhold = null; box.style.scrollBehavior = beh;
    };
    const timer = setTimeout(off, 4000);
    ev.forEach((t) => box.addEventListener(t, off, { passive: true }));
    box.addEventListener("load", onload, true);              // images: load does not bubble, capture does
    box._unhold = off;
    requestAnimationFrame(() => { if (box._unhold === off) put(); });
  }
  function patchParts(box, parts) {
    const old = new Map($$(":scope > [data-part]", box).map((e) => [e.dataset.part, e]));
    const make = (html) => { const t = document.createElement("template"); t.innerHTML = html; const n = t.content.firstElementChild; n._html = html; return n; };
    let prev = null;
    parts.forEach(([k, html]) => {
      let e = old.get(k);
      if (e && e._html !== html) { const n = make(html); e.replaceWith(n); e = n; }
      else if (!e) { e = make(html); if (prev) prev.after(e); else box.prepend(e); }
      old.delete(k);
      prev = e;
    });
    old.forEach((e) => e.remove());
  }

  /* ================================================================ result viewer */
  const jobUrl = (p) => `/api/jobs/${state.resultJob}/${p}`;
  // a finite-element field drawn in 3D on its own mesh (tetview.py), shown in the section it belongs to
  // the content of the structure with its bonded contacts (5.18.2, tetfem.keep_content)
  const neckText = (c) => (c.content_kept != null
    ? ` The necks (${fmt(100 * (c.content_added - c.content))} vol%) take their material from the particles they join, so that the content stays at ${fmt(100 * c.content_kept)} vol%${c.kept ? "" : " - more than was entered: some necks are as large as their particles"}.`
    : ` The necks are added to the particles: ${fmt(100 * c.content)} → ${fmt(100 * c.content_added)} vol%.`)
    + (c.neck_cells != null ? ` ${fmt(c.neck_cells)} cells span a neck's radius${c.neck_cells < 2 ? " - with fewer than 2 the value depends on the mesh: refine it (more cells across a particle, or a finer voxel)" : ""}.` : "");
  const meshFig = (n) => (n && ((state.result || {}).figures || {})[n]) ? `<figure style="margin:10px 0 0"><a href="${jobUrl("figures/" + n)}" target="_blank"><img loading="lazy" style="max-width:100%" src="${jobUrl("figures/" + n)}"></a><figcaption>${esc(state.result.figures[n])}</figcaption></figure>` : "";
  let draws = [];
  const canvas = (id, h = 260) => `<canvas class="chart" id="${id}" style="height:${h}px"></canvas>`;
  function renderResults() {
    const r = state.result, nav = $("#rvNav"), body = $("#rvBody");
    if (!r) {
      nav.innerHTML = ""; nav._html = ""; body._rid = null;
      const nr = state.noResult;
      body.innerHTML = nr && nr.id === state.active
        ? `<div class="note" style="margin-bottom:8px"><b>${esc(nr.label || "This case")}</b> has no result${["queued", "running"].includes(nr.state) ? " yet" : ""}: it is ${esc((STATE[nr.state] || nr.state).toLowerCase())}. ${nr.state === "queued" ? "It starts when a place and its memory are free; below are the inputs it will run with." : nr.state === "running" ? "The console below follows it; the analyses it finishes replace this page as they are done." : "The console below shows its log; below are the inputs it ran with."}</div>
          <iframe class="inrep" src="/api/jobs/${nr.id}/input_report" title="Inputs of this run"></iframe>`
        : `<div class="empty">${I("table")}<div><b>No result is selected.</b><br>Completed runs are opened from the Runs list on the right.</div></div>`;
      return;
    }
    draws = [];
    const P = r.properties || {};
    const secs_ = [];
    const add = (id, title, icon, color, group, html) => secs_.push({ id, title, icon, color, group, html });
    add("overview", "Summary", "info", "var(--c-gen)", "Overview", secOverview(r));
    if (P.thermal) add("thermal", "Thermal conductivity", "thermal", "var(--c-thermal)", "Simulation", secCond("thermal"));
    if (P.electrical) add("electrical", "Electrical conductivity", "electrical", "var(--c-electrical)", "Simulation", secCond("electrical"));
    if (P.dielectric) add("dielectric", "Permittivity and loss", "dielectric", "var(--c-diel)", "Simulation", secCond("dielectric"));
    if (P.magnetic) add("magnetic", "Magnetic permeability", "magnetic", "var(--c-mag)", "Simulation", secCond("magnetic"));
    if (P.emi) add("emi", "EMI shielding", "emi", "var(--c-mag)", "Simulation", secEmi(P.emi));
    if (P.cte) add("cte", "Elasticity and thermal expansion", "cte", "var(--c-mech)", "Simulation", secCte(P.cte));
    if (P.mechtest) add("mechtest", "Mechanical test", "cte", "var(--c-mech)", "Simulation", secMech(P.mechtest));
    if (P.permeability) add("permeability", "Permeability", "permeability", "var(--c-flow)", "Simulation", secPerm(P.permeability));
    if (P.viscosity) add("viscosity", "Viscosity and flowability", "permeability", "var(--c-flow)", "Simulation", secVisc(P.viscosity));
    if (P.moisture) add("moisture", "Moisture uptake and swelling", "tortuosity", "var(--c-flow)", "Simulation", secMoist(P.moisture));
    if (P.cure) add("cure", "Curing", "thermal", "var(--c-thermal)", "Simulation", secCure(P.cure));
    if (P.thermomech) add("thermomech", "Thermal stress and warpage", "cte", "var(--c-thermal)", "Multiphysics", secTM(P.thermomech));
    if (P.joule) add("joule", "Joule heating", "electrical", "var(--c-electrical)", "Multiphysics", secJoule(P.joule));
    if (P.via) add("via", "Through via", "electrical", "var(--c-electrical)", "Electrical", secVia(P.via));
    if (P.filtration) add("filtration", "Filtration efficiency", "pores", "var(--c-flow)", "Simulation", secFiltration(P.filtration));
    if (P.tortuosity) add("tortuosity", "Diffusion and tortuosity", "tortuosity", "var(--c-diff)", "Simulation", secTort(P.tortuosity));
    if (P.acoustics) add("acoustics", "Acoustic absorption", "acoustics", "var(--c-ac)", "Simulation", secAcoustics(P.acoustics));
    if (P.radiation) add("radiation", "Radiative extinction", "radiation", "var(--c-rad)", "Simulation", secRadiation(P.radiation));
    if (P.porosity || P.morphology) add("morphology", "Porosity and size distributions", "morphology", "var(--c-struct)", "Structure analysis", secMorph(P));
    if (P.percolation) add("percolation", "Percolation paths", "tortuosity", "var(--c-struct)", "Structure analysis", secPercolation(P.percolation));
    if (P.porosimetry) add("porosimetry", "Porosimetry", "porosimetry", "var(--c-struct)", "Structure analysis", secPorosimetry(P.porosimetry));
    if (P.pore_network) add("pore_network", "Pore network", "pore_network", "var(--c-struct)", "Structure analysis", secNetwork(P.pore_network));
    if (P.grains) add("grains", "Grain analysis", "grains", "var(--c-struct)", "Structure analysis", secGrains(P.grains, realSizes(r)));
    // without a grain analysis the sizes realised stand on their own
    else if (realSizes(r)) add("sizes", "Particle sizes", "grains", "var(--c-struct)", "Structure analysis", (((r.realisations || [])[0] || {}).sintered ? `<div class="note">After sintering the realised sizes are those of the spheres as drawn: larger than the powder's, because what the approaching particles gave up is part of them and of their necks.</div>` : "") + secSizes(realSizes(r)));
    // each realisation's own values under the section of its property
    secs_.forEach((s) => { const p = P[s.id]; if (p && (p.by_realisation || []).length) s.html += realTables(p.by_realisation); });
    add("checks", `Verification (${r.check_counts.fail ? r.check_counts.fail + " failed" : r.check_counts.warn ? `${r.check_counts.warn} warning${r.check_counts.warn > 1 ? "s" : ""}` : r.check_counts.pass + " passed"})`, "checks", "var(--c-diff)", "Verification", `<div class="box">${`<div class="tablewrap"><table class="grid">${checksRows(r.checks)}</table></div>`}</div>`);
    add("input", "Input and RVE", "cube", "var(--c-gen)", "Verification", secInput(r));
    let lastGroup = "";
    const navHtml = secs_.map((s) => {
      const cap = s.group !== lastGroup ? `<div class="cap">${s.group}</div>` : "";
      lastGroup = s.group;
      return `${cap}<button data-sec="${s.id}" style="--ic:${s.color}">${I(s.icon)}<span>${esc(s.title)}</span></button>`;
    }).join("");
    const parts = [["head", `<div class="rvhead" data-part="head">${I("logo")}<div class="grow"><h2>${esc(r.name)}</h2><div class="hint">${esc(r.created)} · ${secs(r.elapsed_s)} · ${r.dem_direct ? "particle dynamics, no voxel RVE" : `${backendTxt(r)}${runMethods(r).puma ? ` · PuMA ${esc((r.versions || {}).puma || "—")}` : ""}`}</div></div>
        <div class="row wrap">${r.view === false ? "" : `<button class="btn sm" data-center="vis">${I("view3d")}3D view</button>`}<a class="btn sm primary" href="${jobUrl("report")}" target="_blank">${I("report")}Report</a><a class="btn sm" href="${jobUrl("download/bundle")}">${I("zip")}ZIP</a></div></div>`],
      ...secs_.map((s) => [s.id, `<section class="rsec" id="sec-${s.id}" data-part="${s.id}"><h3 style="--ic:${s.color}">${I(s.icon)}${esc(s.title)}</h3>${s.html}</section>`])];
    // the same run again (its provisional result growing, or its final one): only the sections that changed are
    // replaced and the reader stays where they are; another run opens at its top
    const rid = state.resultJob || r.name;
    if (body._rid === rid) {
      if (nav._html !== navHtml) {
        const on = ($("button.on", nav) || {}).dataset;
        nav.innerHTML = navHtml; nav._html = navHtml;
        const b = (on && $(`button[data-sec="${on.sec}"]`, nav)) || $("button", nav);
        if (b) b.classList.add("on");
      }
      keepScroll(body, () => patchParts(body, parts));
    } else {
      nav.innerHTML = navHtml; nav._html = navHtml;
      body.innerHTML = "";
      patchParts(body, parts);
      body.style.scrollBehavior = "auto"; body.scrollTop = 0; body.style.scrollBehavior = "";
      $$("button", nav)[0] && $$("button", nav)[0].classList.add("on");
    }
    body._rid = rid;
    requestAnimationFrame(() => { draws.forEach((d) => { try { d(); } catch (e) { console.warn(e); } }); });
  }
  // the values of every realisation, their mean and the 95 % interval
  function realTables(list) {
    return list.map((b) => {
      const n = b.rows.length;
      const mean = b.labels.map((_, j) => { const v = b.rows.map((r) => r[j]).filter((x) => x != null && isFinite(x)); return v.length ? v.reduce((a, c) => a + c, 0) / v.length : null; });
      const sd = b.labels.map((_, j) => { const v = b.rows.map((r) => r[j]).filter((x) => x != null && isFinite(x)); if (v.length < 2) return null; const m = mean[j]; return Math.sqrt(v.reduce((a, c) => a + (c - m) ** 2, 0) / (v.length - 1)); });
      const t95 = [12.71, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262][Math.min(n, 10) - 2] || 2.0;
      const rows = b.rows.map((r, i) => [`Realisation ${i + 1} <span class="hint">seed ${b.seeds[i]}</span>`, ...r.map((v) => v == null ? "—" : fmt(v))]);
      rows.push(["<b>Mean</b>", ...mean.map((v) => v == null ? "—" : `<b>${fmt(v)}</b>`)]);
      rows.push(["95 % interval ±", ...sd.map((v) => v == null ? "—" : fmt(t95 * v / Math.sqrt(n)))]);
      return `<div class="box" style="grid-column:1/-1"><div class="bt">${esc(b.title)} per realisation <span class="hint">${n} arrangements of the same recipe${b.unit && b.unit !== "-" ? ` · ${esc(b.unit)}` : ""}</span></div>${tbl(["", ...b.labels.map(esc)], rows)}</div>`;
    }).join("");
  }
  function tiles(headline) {
    // a mean over two solved directions says so (one direction is that direction's value)
    const lab = (h) => esc(h.label) + (h.diag && solvedDirs(h.diag).length === 2 ? ` <span class="hint">(mean of ${solvedDirs(h.diag).join(", ")})</span>` : "");
    return `<div class="big">${headline.map((h) => `<div class="tile"><div class="l">${lab(h)}</div><div class="v">${fmt(h.value)} <span style="font-size:12px;color:var(--muted)">${esc(unitTxt(h.unit))}</span></div>
      <div class="d">${h.diag ? "xx / yy / zz " + h.diag.map(fmt).join(" / ") : esc(h.sub || "")}</div>${h.fv ? `<div class="d" title="Same RVE, independent periodic finite-volume discretisation">periodic FV ${fmt(h.fv)} (${h.value / h.fv >= 1 ? "+" : ""}${fmt(100 * (h.value / h.fv - 1))} %)</div>` : ""}</div>`).join("")}</div>`;
  }
  // up to 5.19.0 only spheres were moved at random after their packing
  function oldPacking(r) {
    const v = String(r.version || "").split(".").map(Number);
    if (v.length !== 3 || v[0] > 5 || (v[0] === 5 && v[1] >= 20)) return "";
    const P = (r.spec || {}).phases || [], solid = P.filter((p) => !["sphere", "network", "image"].includes(p.shape) && !p.overlap);
    const vf = P.reduce((a, p) => a + (+p.vf || 0), 0);
    if (!solid.length || vf < 0.245 || !(r.realisations || []).length || /^image|particle list|dynamics only/.test((r.realisations[0] || {}).route || "")) return "";
    return `<div class="note warn"><b>Packed before MPSim 5.20.0.</b> Particles other than spheres were left where the packing had pushed them, and more of them lay against a neighbour than in a mixed resin: at 35 to 50 vol% the conductivity of such a structure came out 20 to 54 % too high, with platelets at 25 vol% up to 17 %. Run it again.</div>`;
  }
  function secOverview(r) {
    const cc = r.check_counts;
    const done_ = (r.analyses || []).map((a) => esc(SHORT_AN[a] || a)).join(", ");
    const prov = !r.partial ? ""
      : r.ended ? `<div class="note warn"><b>The run was ${r.ended === "failed" ? "ended by an error" : "stopped"}</b> — shown is what it had finished: the structure${done_ ? ` and ${done_}` : " (no analysis had finished)"}, from the first realisation. Restart (Runs list) solves it again on the structure it built.</div>`
      : `<div class="note warn"><b>Provisional result</b> — the run is still going. Shown are the analyses finished so far (${done_ || "none yet"}), from the first realisation; the figures, the statistics over realisations and the report are completed when the run ends.</div>`;
    const figs = Object.entries(r.figures || {}).map(([n, t]) => `<figure><a href="${jobUrl("figures/" + n)}" target="_blank"><img loading="lazy" src="${jobUrl("figures/" + n)}"></a><figcaption>${esc(t)}</figcaption></figure>`).join("");
    const comp = r.composition.labels.map((l) => [esc(l.name), esc(l.kind), fmt(100 * l.vf), fmt(100 * l.wt)]);
    // per-direction entries exist for DOE targets; the tiles show the average
    return prov + shortNote(r.loading_short) + oldPacking(r) + tiles((r.headline || []).filter((h) => !h.dir)) +
      `<div class="rgrid"><div class="box"><div class="bt">Verification</div><p>${pill("pass")} ${cc.pass} passed · ${pill("warn")} ${cc.warn} warnings · ${pill("fail")} ${cc.fail} failed</p>
        <div class="row wrap"><a class="btn sm" href="${jobUrl("download/layer_card")}">${I("layers")}Layer card</a><a class="btn sm" href="${jobUrl("download/result")}">${I("json")}Result JSON</a>${r.dem_direct ? "" : `<a class="btn sm" href="${jobUrl("download/structure")}">${I("image")}Structure TIFF</a>`}<button class="btn sm" data-editspec>${I("open")}Edit this input</button></div>
        ${r.dem_direct ? `<p class="hint">No voxel RVE: viscosity alone of particles above 35 vol% — the particle dynamics packed and sheared its own particles (Viscosity section). The option <span class="ui">Also solve the resin flow on the RVE</span> builds an RVE for the 3D resin flow.</p>`
          : `<p class="hint">Grid ${gridTxt(r.plan)} · voxel ${fmt(r.plan.h_um)} µm · ${((r.realisations[0] || {}).pressed || {}).box_um ? `box ${r.realisations[0].pressed.box_um.map(fmt).join(" × ")} µm after the compression` : ((r.realisations[0] || {}).sintered || {}).box_um ? `box ${r.realisations[0].sintered.box_um.map(fmt).join(" × ")} µm after sintering` : r.plan.film ? `film ${fmt(r.plan.L_um)} × ${fmt(r.plan.L_um)} µm × ${fmt(r.plan.T_um)} µm thick` : `edge ${fmt(r.plan.L_um)} µm`} · ${r.plan.seeds} realisation(s) · ${esc(r.realisations[0].route || "")}</p>`}${r.plan.notes.map((n) => `<div class="note warn">${esc(n)}</div>`).join("")}</div>
      <div class="box"><div class="bt">Realised composition (voxels)</div>${tbl(["Region", "Kind", "vol %", "wt %"], comp)}<p class="hint">Density ${fmt(r.composition.density)} g/cm³ · specific heat ${fmt(r.composition.cp)} J/kg·K · porosity ${fmt(100 * r.composition.porosity)} %</p>${overlapLine(r)}</div>${dispersionBox(r)}${pressBox(r)}${sinterBox(r)}</div>
      ${figs ? `<div class="box" style="margin-top:12px"><div class="bt">Figures (PyVista · matplotlib)</div><div class="figs">${figs}</div></div>` : ""}`;
  }
  // the arrangement after compression: the stresses over the compression,
  // the strain and von Mises stress of every region, and the compression in
  // 3D step by step (press_player.js)
  function pressBox(r) {
    const p = !r.dem_direct && r.realisations && r.realisations[0] && r.realisations[0].pressed;
    if (!p || !p.series) return "";
    const s = p.series, c = s.compression.map((v) => 100 * v);
    const side = { xy: "x and y free", x: "x free, y held", none: "x and y held" }[p.lateral] || p.lateral;
    const box = (b) => b.map((v) => fmt(v)).join(" × ");
    const ser = [{ x: c, y: s.sigma_zz_Pa.map((v) => -v), color: "#0b62c4", width: 2.2, marker: true, label: "Axial stress −σzz" }];
    if (p.lateral !== "xy") ser.push({ x: c, y: s.sigma_yy_Pa.map((v) => -v), color: "#e8590c", dash: [5, 4], label: "Stress across y −σyy (held)" });
    if (p.lateral === "none") ser.push({ x: c, y: s.sigma_xx_Pa.map((v) => -v), color: "#8250df", dash: [2, 3], label: "Stress across x −σxx (held)" });
    const pcn = p.contact;
    if (pcn) {
      ser[0].label = "Resin flow on the voxels −σzz";
      ser.push({ x: pcn.compression.map((v) => 100 * v), y: pcn.sigma_zz_Pa.map((v) => -v), color: "#d1242f", width: 2.4, label: `Contacts and friction (μ ${fmt(pcn.mu_f)}) −σzz` });
      ser.push({ x: pcn.compression.map((v) => 100 * v), y: pcn.contact_Pa.map((v) => -v), color: "#d1242f", dash: [4, 3], label: "of it carried by contacts" });
    }
    // a cure near its gel point raises the stress by decades: a log axis then
    const sz = s.sigma_zz_Pa.map((v) => -v).filter((v) => v > 0), wide = sz.length && Math.max(...sz) / Math.min(...sz) > 1e3;
    draws.push(() => CH.line($("#pressCurve"), { xlabel: "Compression along z (% of the height)", ylabel: "Compressive stress (Pa)", xmin: 0, ...(wide ? { ylog: true } : { ymin: 0 }), series: ser }));
    const pores = (p.pore_fraction || [0, 0])[0] > 0;
    const ser2 = pores ? [{ x: c, y: s.pore_fraction.map((v) => 100 * v), color: "#57606a", width: 2.2, marker: true, label: "Pores" }]
      : [{ x: c, y: s.strain_x.map((v) => 100 * v), color: "#d1242f", width: 2, label: "Box strain x" }, { x: c, y: s.strain_y.map((v) => 100 * v), color: "#1a7f37", width: 2, dash: [5, 4], label: "Box strain y" }];
    draws.push(() => CH.line($("#pressCurve2"), { xlabel: "Compression along z (% of the height)", ylabel: pores ? "Pore content (vol%)" : "Lateral strain of the box (%)", xmin: 0, ymin: 0, series: ser2 }));
    draws.push(async () => {
      const host = $("#pressPlayer");
      if (!host || !window.PressPlayer || !state.resultJob) return;
      if (state.pressPlayer) { state.pressPlayer.stop(); state.pressPlayer = null; }
      try {
        const m = await (await fetch(`/api/jobs/${state.resultJob}/view/meta.json`, { cache: "no-store" })).json();
        if (m.press && m.press.steps3d && window.Press3D) {
          state.pressPlayer = await window.Press3D(host, state.resultJob, m, { name: state.result && state.result.name });
          const t = $("#pressPlayerHint");
          if (t) t.textContent = "every step of the compression, the whole box in 3D: play, step or scrub; whole box, cut at the middle or the particles alone; materials or von Mises stress";
        }
        if (!state.pressPlayer && m.press) state.pressPlayer = await window.PressPlayer(host, state.resultJob, m.press);
      } catch (e) { host.innerHTML = `<div class="hint">The compression could not be shown: ${esc(String(e))}</div>`; }
    });
    const cure = p.cure && s.time_s ? cureBox(p) : "";
    const pc = (v) => `${(100 * v) >= 0 ? "+" : ""}${(100 * v).toFixed(1)} %`;
    const rows = Object.entries(p.regions || {}).map(([n, v]) => [esc(n), `${fmt(100 * v.share0)} → ${fmt(100 * v.share)} %`,
      pc(v.strain_all[2]), pc(v.strain_all[0]), pc(v.strain_all[1]), pc(v.strain[2]), fmt(v.vm_Pa[v.vm_Pa.length - 1])]);
    const resins = Object.entries(p.resins || {}).map(([n, v]) => `${esc(n)} ${fmt(v)} Pa·s`).join(", ");
    return `<div class="box" style="grid-column:1/-1"><div class="bt">Compression <span class="hint">${fmt(100 * p.compression)} % along z at ${fmt(p.rate_1_s)} 1/s · ${side} · box ${box(p.box0_um)} → ${box(p.box_um)} µm (${p.shape.join(" × ")} voxels) · ${p.steps} steps, ${secs(p.seconds)}</span></div>
      <div class="g2"><div>${canvas("pressCurve", 230)}</div><div>${canvas("pressCurve2", 230)}</div></div>
      <div class="tablewrap"><table class="grid"><tr><th>Region</th><th class="nh">Share of the box</th><th class="nh">Strain z</th><th class="nh">Strain x</th><th class="nh">Strain y</th><th class="nh">Its resin alone, z</th><th class="nh">von Mises in the resin (Pa)</th></tr>
        ${rows.map((rw) => `<tr>${rw.map((v, i) => `<td class="${i ? "n" : ""}">${v}</td>`).join("")}</tr>`).join("")}</table></div>
      ${pcn ? `<p class="hint"><b>Contacts and friction.</b> The red curve is the same ${pcn.n} spheres pressed as rigid bodies by particle dynamics: lubrication films of their real width (roughness ${fmt(pcn.roughness_nm)} nm), contacts and Coulomb friction μ = ${fmt(pcn.mu_f)} (the contact inputs of Viscosity → particle dynamics). Its axial stress is ${fmt(-pcn.sigma_zz_Pa[0])} Pa at the start and ${fmt(-pcn.sigma_zz_Pa[pcn.sigma_zz_Pa.length - 1])} Pa at the end (${fmt(pcn.eta_end_Pa_s / (pcn.trouton * pcn.mu_resin_Pa_s))} times the plain resin's; ${fmt(pcn.contacts_per_particle[pcn.contacts_per_particle.length - 1])} contacts per sphere, ${fmt(100 * pcn.contact_Pa[pcn.contact_Pa.length - 1] / pcn.sigma_zz_Pa[pcn.sigma_zz_Pa.length - 1])} % of the stress carried by them). The blue curve is the resin's flow on the voxels, where a film is one voxel wide and nothing acts between sliding surfaces: above about 40 vol% it depends on the voxel and has no friction. The compressed structure and its fields come from the flow solve; the stress to compare with a press is the red one.</p>` : ""}
      <p class="hint">Strains are true (logarithmic) strains of each region with the spheres in it (a sphere belongs to the resin around it); the resin alone strains more where rigid spheres take none of the deformation. Resins: ${resins} at the equivalent shear rate ${fmt(p.gd_eq)} 1/s; compression viscosity ${fmt(p.eta_compression_Pa_s)} Pa·s at the end (−σzz over the strain rate${p.lateral === "none" ? "" : `; the plain resin's is ${p.lateral === "x" ? 4 : 3} times its viscosity, ${fmt((p.lateral === "x" ? 4 : 3) * Math.min(...Object.values(p.resins || { a: 1 })))} Pa·s`}). Where the spheres crowd closer than a voxel or two the resin films between them are not resolved and the stress comes out high, as in the voxel viscosity.
        ${p.n_spheres} spheres, ${p.crossed_resin} now surrounded by another resin than at the start${pores ? `; pores ${fmt(100 * p.pore_fraction[0])} → ${fmt(100 * p.pore_fraction[1])} vol%` : ""}. In a periodic RVE an incompressible resin keeps its volume share, and a sphere moves with the resin around it: the regions change shape, not size.</p>
      ${cure}
      <div class="bt" style="margin-top:10px">The compression in 3D <span class="hint" id="pressPlayerHint">the box at every step: its three outer faces, or the three middle sections; materials or von Mises stress</span></div><div id="pressPlayer"></div></div>`;
  }
  // the arrangement after sintering: how density, necks, shrinkage and conduction went over the profile, and the steps in 3D
  function sinterBox(r) {
    const p = !r.dem_direct && r.realisations && r.realisations[0] && r.realisations[0].sintered;
    if (!p || !p.series) return "";
    const s = p.series, t = s.time_s.map((v) => v / 60), mk = t.length < 40;
    const n = (r.realisations || []).length;
    draws.push(() => CH.line($("#sintT"), { xlabel: "Time (min)", ylabel: "Temperature (°C)", xmin: 0, series: [{ x: p.profile.map((q) => q[0]), y: p.profile.map((q) => q[1]), color: "#d1242f", width: 2.4, label: "Temperature" }] }));
    draws.push(() => CH.line($("#sintX"), { xlabel: "Time (min)", ylabel: "Neck radius / particle radius", xmin: 0, ymin: 0, series: [
      { x: t, y: s.neck, color: "#0b62c4", width: 2.4, marker: mk, label: "Mean of the contacts" }, { x: t, y: s.neck_p90, color: "#e8590c", dash: [5, 4], width: 1.6, label: "90 % of them below" }, { x: t, y: s.neck_p10, color: "#1a7f37", dash: [5, 4], width: 1.6, label: "10 % of them below" }] }));
    draws.push(() => CH.line($("#sintD"), { xlabel: "Time (min)", ylabel: "Relative density (%)", xmin: 0, series: [{ x: t, y: s.density.map((v) => 100 * v), color: "#8250df", width: 2.4, marker: mk, label: "Relative density" }] }));
    const ok = s.sigma_rel_z.map((v) => v > 1e-6);
    draws.push(() => CH.line($("#sintR"), { xlabel: "Time (min)", ylabel: "Resistivity / that of the solid", xmin: 0, ylog: true, series: [
      { x: t.filter((_, i) => ok[i]), y: s.sigma_rel_z.filter((_, i) => ok[i]).map((v) => 1 / v), color: "#0b62c4", width: 2.4, marker: mk, label: "Along z" },
      ...(p.constraint === "film" ? [{ x: t.filter((_, i) => ok[i]), y: s.sigma_rel_x.filter((_, i) => ok[i]).map((v) => 1 / v), color: "#e8590c", width: 1.8, dash: [5, 4], label: "In the film (x)" }] : [])] }));
    const nh = (p.neck_hist || []).reduce((a, b) => a + b, 0);
    if (nh) draws.push(() => CH.hist($("#sintH"), { x: p.neck_hist.map((_, i) => 0.04 * i + 0.02), y: p.neck_hist.map((v) => v / nh), xlabel: "Neck radius / radius of the smaller particle", ylabel: "Share of the contacts", color: "#0b62c4", label: "Contacts at the end" }));
    draws.push(async () => {
      const host = $("#sintPlayer");
      if (!host || !window.Press3D || !state.resultJob) return;
      if (state.pressPlayer) { state.pressPlayer.stop(); state.pressPlayer = null; }
      try {
        const m = await (await fetch(`/api/jobs/${state.resultJob}/view/meta.json`, { cache: "no-store" })).json();
        if (m.press && m.press.steps3d) state.pressPlayer = await window.Press3D(host, state.resultJob, m, { name: state.result && state.result.name });
      } catch (e) { host.innerHTML = `<div class="hint">The steps could not be shown: ${esc(String(e))}</div>`; }
    });
    const box = (b) => b.map((v) => fmt(v)).join(" × "), pc = (v) => `${(100 * v).toFixed(2)} %`;
    const idle = p.inert || [], mats = Object.entries(p.constants || {}).filter(([n_]) => !idle.includes(n_)), dq = (a, b) => (a ? `${fmt(a)}, ${fmt(b)}` : "—");
    const cst = [["Surface diffusion δD₀ (m³/s), Q (kJ/mol)", (c) => dq(c.sint_dDs, c.sint_Qs)], ["Grain-boundary diffusion δD₀ (m³/s), Q", (c) => dq(c.sint_dDb, c.sint_Qb)], ["Lattice diffusion D₀ (m²/s), Q", (c) => dq(c.sint_Dv, c.sint_Qv)],
      ["Surface energy (J/m²)", (c) => fmt(c.sint_gamma)], ["Volume of an atom (10⁻²⁹ m³)", (c) => fmt(c.sint_omega)], ["Dihedral angle (°)", (c) => (c.sint_psi ? fmt(c.sint_psi) : fmt(p.dihedral))],
      ...(mats.some(([, c]) => c.sint_Kg) ? [["Particle growth K₀ (m²/s), Q (kJ/mol)", (c) => dq(c.sint_Kg, c.sint_Qg)]] : [])].map(([n_, f_]) => [n_, ...mats.map(([, c]) => f_(c))]);
    return `<div class="box" style="grid-column:1/-1"><div class="bt">Sintering <span class="hint">${p.n} spheres · ${{ free: "free to shrink", film: "shrinks along z only", fixed: "held at its size" }[p.constraint]} · ${p.steps} steps, ${secs(p.seconds)}${n > 1 ? ` · the first of ${n} realisations` : ""}</span></div>
      <div class="g2"><div>${canvas("sintT", 210)}</div><div>${canvas("sintX", 210)}</div></div>
      <div class="g2"><div>${canvas("sintD", 210)}</div><div>${canvas("sintR", 210)}</div></div>
      <div class="g2"><div>${nh ? canvas("sintH", 210) : ""}</div><div>${kv([
        ["Solids: paste → dried → sintered", `${pc(p.phi0)} → ${pc(p.green)} → <b class="mono">${pc(p.density)}</b>`],
        ...(p.grain > 1.005 ? [["Mean particle size / at the start", `<b class="mono">${fmt(p.grain)}</b>`]] : []),
        ...(idle.length ? [["Inert inclusions", esc(idle.join(", ")) + " (no sintering here)"]] : []),
        ["Neck radius, mean", `<b class="mono">${fmt(p.neck_mean)}</b> of the particle radius (${fmt(p.neck_um)} µm)`],
        ["Contacts per particle", `${p.z0 ? fmt(p.z0) + " → " : ""}${fmt(p.contacts_per_particle)}`],
        ["Linear shrinkage in sintering (x / y / z)", p.shrink.map((v) => pc(v)).join(" / ")],
        ["Box", `${box(p.box0_um)} → ${box(p.box_um)} µm`],
        ["Rate factor", fmt(p.rate)], p.stopped_at_density ? ["Stopped", "at the relative density asked for"] : null])}</div></div>
      ${mats.length ? tbl(["Constant", ...mats.map(([m]) => esc(m))], cst) : ""}
      <p class="hint">The resistivity curve is a network of the necks (within 6 % of the FEM of the same necks); the analyses below solve the last state itself. The time axis rests on the diffusion constants above: they are the material's, not this powder's, unless fitted to it. A neck joins two particles over the area where a grain boundary would lie; the box ends on the solver's grid, which rounds its edges by less than half a voxel (${p.neck_voxels ? `the necks' radius spans ${fmt(p.neck_voxels)} voxels` : "no necks"}).</p>
      ${p.array ? "" : `<div class="bt" style="margin-top:10px">Drying and sintering in 3D <span class="hint">every step kept, the whole box: play, step or scrub; coloured by material or by the size of the necks</span></div>`}<div id="sintPlayer"></div></div>`;
  }
  // the cure of the matrix over the oven's profile (solvers/curing.py)
  function secCure(p) {
    const t = p.t_s.map((v) => v / 60), c = p.composite;
    draws.push(() => CH.line($("#cuT"), { xlabel: "Time (min)", ylabel: "Temperature (°C)", xmin: 0, series: [
      { x: t, y: p.T_oven_C, color: "#8c959f", width: 1.8, dash: [5, 4], label: "Oven" }, { x: t, y: p.T_mid_C, color: "#d1242f", width: 2.4, label: "Resin, mid-plane" },
      { x: t, y: p.T_face_C, color: "#e8590c", width: 1.6, label: "Resin, face" }, ...(p.Tg_C ? [{ x: t, y: p.Tg_C, color: "#0b62c4", width: 2, label: "Glass transition Tg" }] : [])] }));
    draws.push(() => CH.line($("#cuX"), { xlabel: "Time (min)", ylabel: "Conversion", xmin: 0, ymin: 0, series: [
      { x: t, y: p.X_mid, color: "#0b62c4", width: 2.4, label: "Mid-plane" }, { x: t, y: p.X_face, color: "#1a7f37", width: 1.6, dash: [5, 4], label: "Face" },
      { x: [t[0], t[t.length - 1]], y: [p.X_load, p.X_load], color: "#8c959f", dash: [3, 4], width: 1.2, label: "carries load from here" }] }));
    const pct = (a) => a.map((v) => 100 * v);
    draws.push(() => CH.line($("#cuS"), { xlabel: "Time (min)", ylabel: "Linear strain (%)", xmin: 0, series: [
      { x: t, y: pct(p.strain_chem.map((v, i) => v + p.strain_therm[i])), color: "#d1242f", width: 2.4, label: "Resin alone" }, { x: t, y: pct(p.strain_chem), color: "#8250df", width: 1.6, dash: [5, 4], label: "of it chemical" },
      ...(p.strain_compound ? [{ x: t, y: pct(p.strain_compound), color: "#0b62c4", width: 2.4, label: "Compound" }] : [])] }));
    if (p.eta_rel) draws.push(() => CH.line($("#cuE"), { xlabel: "Time (min)", ylabel: "Resin viscosity / that at the start", xmin: 0, ylog: true, series: [{ x: t, y: p.eta_rel.map((v) => (v === null || !isFinite(v) || v > 1e8 ? null : v)), color: "#e8590c", width: 2.4, label: "Castro–Macosko" }] }));
    const min = (v) => (v === null || v === undefined ? "not reached" : `${fmt(v / 60)} min`), sp = (v) => `${v >= 0 ? "+" : ""}${fmt(100 * v)} %`;
    return `<div class="g2"><div class="box">${canvas("cuT", 250)}</div><div class="box">${canvas("cuX", 250)}</div></div>
      <div class="g2" style="align-items:start"><div class="box">${canvas("cuS", 250)}</div><div class="box">${p.eta_rel ? canvas("cuE", 250) : ""}${kv([
        ["Conversion at the end (mid-plane)", `<b class="mono">${fmt(p.X_end)}</b>`], ["Hottest point", `${fmt(p.T_max_C)} °C, ${fmt(p.overshoot_K)} K above the oven`],
        p.Tg_end_C !== null && p.Tg_end_C !== undefined ? ["Glass transition at the end", `<b class="mono">${fmt(p.Tg_end_C)}</b> °C`] : null,
        p.gel_s !== undefined && p.constants.gel_alpha ? ["Gel point", min(p.gel_s)] : null, [`Carries load (conversion ${fmt(p.X_load)})`, min(p.load_s)],
        p.Tg_C ? ["Vitrifies (Tg passes the resin's temperature)", min(p.vitrify_s)] : null,
        ["Strain of the resin alone at the end", `${sp(p.strain_end)} (chemical ${sp(p.strain_chem_end)}, thermal ${sp(p.strain_therm_end)})`],
        c ? ["Strain of the compound at the end", `<b class="mono">${sp(c.strain_end)}</b>`] : null,
        c && c.solids_after ? ["Solids, before → after the resin's shrinkage", `${fmt(100 * c.solids_before)} → ${fmt(100 * c.solids_after)} vol%`] : null])}</div></div>
      <div class="box" style="margin-top:12px"><p class="hint">Conversion by Kamal and Sourour's rate with diffusion control, together with the heat through a ${fmt(p.thickness_mm)} mm part heated from both faces (${p.h_conv ? `${fmt(p.h_conv)} W/m²K from the oven's air` : "faces at the oven's temperature"}; k ${fmt(p.k)} W/m·K, ${esc(p.k_source)}; heat of reaction ${fmt(p.heat_J_g)} J per gram${p.resin_weight_share < 0.999 ? ` of compound, ${fmt(100 * p.resin_weight_share)} wt% resin` : ""}). Tg over the conversion by DiBenedetto. The strain counts from the conversion at which the resin carries load: before it the resin flows and the shrinkage changes the thickness, not the stress.
        ${p.has_shrinkage ? "" : " <b>No shrinkage constant</b> (Material tab, Cure): the strain here is the thermal one alone."}${p.Tg_C ? "" : " No Tg of the uncured resin is given: Tg over the conversion is left out and the cured Tg separates the glass from the rubber."}</p>
        ${c ? `<p class="hint">The compound: the filled RVE solved with the resin glassy${c.rubbery ? " and rubbery" : ""} (${c.method === "tet-fe" ? "tetrahedral FEM" : "FANS on the voxels"}). It strains by ${fmt(c.A_glass)} (glassy)${c.rubbery ? ` and ${fmt(c.A_rubber)} (rubbery)` : ""} of what the resin alone would, the stiff fillers holding it back.${c.rubbery ? "" : " E above Tg is not given: the glassy response is used throughout."}</p>` : ""}</div>`;
  }
  function cureOptions() {
    const o = (state.form.options || {}).cure || {}, tab = o.mode === "table", p = (state.form.matrix || {}).props || {};
    const need = ["cure_E2", "cure_logA2", "cure_m", "cure_n"].filter((k) => p[k] === undefined || p[k] === null || p[k] === "");
    return `${need.length ? `<div class="note warn">${esc((state.form.matrix || {}).name || "The matrix")} has no cure kinetics (Material tab → Cure). Epoxy and Epoxy (infusion resin) carry published sets.</div>` : ""}
      <label class="f">Oven</label><select data-k="options.cure.mode"><option value="steps" ${tab ? "" : "selected"}>heat up, hold, cool</option><option value="table" ${tab ? "selected" : ""}>table of time and temperature</option></select>
      ${tab ? `<label class="f">Time (min) and temperature (°C), one pair a line</label><textarea rows="5" data-k="options.cure.table" placeholder="0 25&#10;10 60&#10;130 60" spellcheck="false"></textarea>`
        : `<div class="g3">${num("options.cure.start_C", "Start", "°C")}${num("options.cure.ramp", "Heating rate (0: at once)", "°C/min")}${num("options.cure.hold_C", "Hold", "°C")}</div><div class="g3">${num("options.cure.hold_min", "Hold time", "min")}${num("options.cure.cool", "Cooling to 25 °C (0: none)", "°C/min")}</div>`}
      <div class="g3">${num("options.cure.thickness_mm", "Part thickness", "mm")}${num("options.cure.h_conv", "Heat transfer from the air (0: ideal)", "W/m²K")}</div>
      <label class="chk"><span class="switch"><input type="checkbox" data-k="options.cure.composite"><span></span></span> Strain of the filled compound too (elastic solves of the RVE)</label>
      <div class="hint">How the matrix cures over the oven's temperature: conversion, the heat it releases and the temperature it reaches, the glass transition, and the chemical and thermal strain it leaves. Material tab → Cure holds the constants: kinetics from DSC, Tg before and after, the volume shrinkage, the conversion at which the resin carries load, CTE below and above Tg.</div>`;
  }
  // The voxel overlap check of every realisation (pipeline: overlap_check):
  // every particle drawn again after the structure was made, and the voxels
  // two particles claim - always shown, whatever made the structure
  // progressive overlap: the largest share of the particle voxels in two
  // particles - Auto (from the analyses, materials, particle size in voxels
  // and loading, shown as the plan comes, like the recommended RVE), a value,
  // or no limit
  function ovShareAutoHtml() {
    const os = state.plan && state.plan.plan && state.plan.plan.overlap_share;
    if (!os) return "planning…";
    return os.pct == null ? esc(os.text || "") : `<b>${os.pct > 0 ? Number(os.pct.toPrecision(2)) + " %" : "no overlap"}</b>${os.pct > 0 ? " - " + esc(os.text.replace(/^[^-]*- /, "")) : " - " + esc(os.text.replace(/^no overlap - /, ""))}`;
  }
  function overlapShareHTML(f) {
    const o = f.options.overlap_steps || {};
    const mode = ["value", "none"].includes(o.share) ? o.share : "auto";
    return `<div class="${mode === "value" ? "g2" : ""}"><div><label class="f">Overlap</label><select data-k="options.overlap_steps.share"><option value="auto"${mode === "auto" ? " selected" : ""}>Auto: grown in place up to 2 % of the size</option><option value="value"${mode === "value" ? " selected" : ""}>Voxel steps, with a largest share</option><option value="none"${mode === "none" ? " selected" : ""}>Voxel steps, no share limit</option></select></div>`
      + (mode === "value" ? `<div><label class="f">Largest share in two particles <span class="u">% of particle voxels, 0 = no overlap</span></label><input type="number" min="0" max="100" step="0.01" data-k="options.overlap_steps.max_pct" data-num></div>`
        : "")
      + `</div>`
      + (mode === "auto" ? `<div class="hint" style="margin-top:4px">Auto: <span data-live="ovshare">${ovShareAutoHtml()}</span></div>`
        : `<div class="g2"><div><label class="f">Packings per step</label><input type="number" min="1" max="50" step="1" data-k="options.overlap_steps.tries" data-num></div><div><label class="f">Largest overlap <span class="u">voxels</span></label><input type="number" min="1" max="20" step="1" data-k="options.overlap_steps.max_vox" data-num></div></div>`);
  }
  function overlapLine(r) {
    const ocs = (r.realisations || []).map((x) => x.overlap_check).filter((o) => o && o.particles && !o.error);
    if (!ocs.length || ((r.realisations || [])[0] || {}).sintered) return "";
    const worst = ocs.reduce((a, o) => (o.of_particles > a.of_particles ? o : a), ocs[0]);
    const allowed = Math.max(0, ...(r.realisations || []).map((x) => +x.overlap_vox || 0));
    const lims = (r.realisations || []).map((x) => x.overlap_limit).filter((o) => o && o.max_pct != null);
    const lim = lims.length ? lims[0].max_pct : null;
    const ok = worst.shared === 0 || (lim != null && 100 * worst.of_particles <= lim + 1e-9);
    const pct = (v) => (v === 0 ? "0" : v < 1e-5 ? (100 * v).toExponential(1) : (100 * v).toPrecision(3));
    return `<p class="${ok ? "hint" : "warnline"}" style="margin-top:6px"><b>Voxel overlap check</b> (every particle drawn again${ocs.length > 1 ? `, ${ocs.length} realisations, the largest shown` : ""}): `
      + `${worst.shared.toLocaleString()} voxels lie in two particles - <b>${pct(worst.of_particles)} %</b> of the ${worst.particle_voxels.toLocaleString()} particle voxels, ${pct(worst.of_rve)} % of the RVE`
      + (worst.shared === 0 ? "; no particle overlaps another." : allowed ? `; the overlap of up to ${allowed} voxel${allowed > 1 ? "s" : ""} progressive overlap allowed, each voxel kept by one of the two.` : "; each voxel is kept by one of the two particles.")
      + (worst.permitted ? ` ${worst.permitted.toLocaleString()} more voxels where a phase's overlap is permitted (not counted).` : "")
      + (lim != null ? ` <b>At most ${Number((+lim).toPrecision(2))} % allowed</b>${lims[0].auto ? ` (Auto: ${esc(lims[0].auto)})` : ""}: ${100 * worst.of_particles <= lim + 1e-9 ? "within it" : "above it"}`
        + (lim <= 0 ? "; no overlap allowed, so the structure was built without it."
          : lims.some((o) => o.without_overlap) ? "; the overlap went beyond it, so the structure was built without overlap."
          : lims.some((o) => (o.n_builds || 1) > 1) ? "; built again with less overlap to keep within it." : ".") : "")
      + `</p>`;
  }
  // the compression with cure: each resin's conversion and viscosity, the
  // closing and the temperature against time
  const CURE_STOP = {
    compressed: "the compression was reached", gelled: "every resin gelled before the compression was reached",
    time: "the longest time passed before the compression was reached", stalled: "the press stalled: the resins too thick to flow at the stress",
    steps: "the step limit (200) was reached",
  };
  function cureBox(p) {
    const c = p.cure, s = p.series, t = c.time_s, cols = ["#0b62c4", "#e8590c", "#1a7f37", "#8250df"];
    const names = Object.keys(c.resins || {}), al = s.alpha || {}, et = s.eta_Pa_s || {};
    const keys = Object.keys(al);
    const sa = keys.map((k, i) => ({ x: t, y: al[k], color: cols[i % 4], width: 2.2, marker: t.length < 40, label: names[i] || k }));
    keys.forEach((k, i) => { const g = (c.resins[names[i]] || {}).gel; if (g) sa.push({ x: [t[0], t[t.length - 1]], y: [g, g], color: cols[i % 4], dash: [4, 4], width: 1.2, label: `${names[i] || k}: gel point` }); });
    const se = keys.map((k, i) => ({ x: t, y: et[k].map((v) => (v >= 1e29 ? null : v)), color: cols[i % 4], width: 2.2, marker: t.length < 40, label: names[i] || k }));
    draws.push(() => CH.line($("#cureAlpha"), { xlabel: "Time (s)", ylabel: "Conversion α", xmin: 0, ymin: 0, series: sa }));
    draws.push(() => CH.line($("#cureEta"), { xlabel: "Time (s)", ylabel: "Viscosity (Pa·s)", xmin: 0, ylog: true, series: se }));
    draws.push(() => CH.line($("#cureComp"), { xlabel: "Time (s)", ylabel: "Compression along z (%)", xmin: 0, ymin: 0,
      series: [{ x: t, y: s.compression.map((v) => 100 * v), color: "#0b62c4", width: 2.2, marker: t.length < 40, label: "Compression" }] }));
    draws.push(() => CH.line($("#cureT"), { xlabel: "Time (s)", ylabel: "Temperature (°C)", xmin: 0,
      series: [{ x: t, y: c.T_C, color: "#d1242f", width: 2.2, label: "Temperature of the RVE" }] }));
    const rows = names.map((n) => { const r = c.resins[n]; return [esc(n), fmt(r.alpha[r.alpha.length - 1]), fmt(r.gel), r.gelled ? "∞ (gelled)" : fmt(r.eta_Pa_s[r.eta_Pa_s.length - 1]), r.gelled ? "yes" : "no"]; });
    return `<div class="bt" style="margin-top:10px">Cure during the compression <span class="hint">mould ${fmt(c.mold_C)} °C · ${c.control === "stress" ? `at most ${fmt(c.stress_Pa)} Pa` : `at ${fmt(p.rate_1_s)} 1/s`} · ${fmt(t[t.length - 1])} s · ended: ${esc(CURE_STOP[c.stop] || c.stop || "")}</span></div>
      <div class="g2"><div>${canvas("cureAlpha", 220)}</div><div>${canvas("cureEta", 220)}</div></div>
      <div class="g2"><div>${canvas("cureComp", 220)}</div><div>${canvas("cureT", 220)}</div></div>
      ${tbl(["Resin", "Conversion at the end", "Gel point", "Viscosity at the end (Pa·s)", "Gelled"], rows)}
      <p class="hint">Kamal–Sourour conversion and Castro–Macosko viscosity of every curing resin at the temperature of the RVE, which starts at the mould's and rises with the heat of reaction (exchange time with the mould ${fmt(c.tau_s)} s for a ${fmt(c.part_mm)} mm part). ${c.control === "stress" ? "The press closes no faster than the axial stress allows, so the closing slows as the resins thicken; a resin past its gel point no longer flows." : "The press closes at its strain rate; the axial stress (above) rises as the resins thicken."} The structure the analyses solve is the one where the compression ended.</p>`;
  }
  // the uneven dispersion as generated: the loading profile against the one
  // asked for (region, gradient), or the clusters' share and loadings
  function dispersionBox(r) {
    const d = !r.dem_direct && r.realisations && r.realisations[0] && r.realisations[0].dispersion;
    if (!d) return "";
    if (d.mode === "clusters") {
      return `<div class="box" style="grid-column:1/-1"><div class="bt">Particle dispersion: clusters</div>${tbl(["", "Asked", "Realised"], [
        ["Particles in the clusters (volume of those centred in them)", `${fmt(100 * d.share)} %`, `${fmt(100 * d.share_realised)} %`],
        ["Loading inside the clusters (voxels)", `${fmt(100 * d.vf_in_target)} vol%`, `${fmt(100 * d.vf_in)} vol%`],
        ["Loading between the clusters (voxels)", `${fmt(100 * d.vf_out_target)} vol%`, `${fmt(100 * d.vf_out)} vol%`],
        ["Clusters", `${d.n_clusters} of ${fmt(d.cluster_d_um)} µm`, `${fmt(100 * d.cluster_vol)} % of the box`]])}
        <p class="hint">Particles at the edge of a cluster reach out of it, so the loading by voxels is lower inside and higher outside than the share by centres suggests. Compare with the even dispersion of the same recipe to see what the clustering does to each property.</p></div>`;
    }
    const id = "dispProf";
    draws.push(() => CH.line($("#" + id), { xlabel: `Position along ${d.axis} (fraction of the edge)`, ylabel: "Particle loading (vol%)", xmin: 0, xmax: 1, ymin: 0, series: [
      { x: d.x, y: d.target.map((v) => 100 * v), color: "#8c959f", dash: [5, 4], label: "Asked" },
      { x: d.x, y: d.realised.map((v) => 100 * v), color: "#0b62c4", label: "Realised (voxels)", marker: true }] }));
    const sub = d.mode === "gradient" ? `ratio end / start ${fmt(d.ratio_target)} asked, ${fmt(d.ratio)} realised (straight-line fit)`
      : `${fmt(100 * (d.share_in_region || 0))} % of the particle volume inside the region, ${fmt(100 * (d.vf_in_region || 0))} vol% there`;
    return `<div class="box" style="grid-column:1/-1"><div class="bt">Particle dispersion: ${d.mode === "gradient" ? "gradient" : "region"} <span class="hint">${sub}</span></div>${canvas(id, 220)}
      <p class="hint">Loading of the particles in slices across ${d.axis}, from the voxels.${d.mode === "gradient" ? " The first slice of a periodic box can hold particles of the dense end that continue through the face." : ""}</p></div>`;
  }
  // what a mean over the diagonal is: the isotropic mean only when all three directions were solved; with fewer,
  // the mean of those solved (the mean of an in-plane and a through-plane value is not the isotropic one)
  function solvedDirs(diag) { return ["x", "y", "z"].filter((a, i) => diag && diag[i] !== null && diag[i] !== undefined && Number.isFinite(+diag[i])); }
  function meanLabel(diag) {
    const s = solvedDirs(diag);
    return s.length === 3 || !diag ? "Isotropic mean" : s.length === 1 ? `Value along ${s[0]} (the one direction solved)` : `Mean of ${s.join(" and ")} (the directions solved)`;
  }
  function tensorTable(p, unit) {
    const T = p.tensor, ax = ["x", "y", "z"];
    const rows = ax.map((a, i) => [a, ...ax.map((b, j) => (T[i][j] === null ? "—" : fmt(T[i][j])))]);
    return tbl(["", "x", "y", "z"], rows) + `<p>${meanLabel(p.diag)} <b class="mono">${fmt(p.iso)}</b> ${unit && unit !== "-" ? esc(unit) : ""}${p.ci95 ? ` · 95 % CI ± ${p.ci95.map(fmt).join(" / ")}` : ""}${p.fv_iso ? ` · ${p.xc_method === "fe" ? "check with PuMA periodic FE" : "independent periodic FV"} <b class="mono">${fmt(p.fv_iso)}</b>` : ""}</p>${p.resolution ? `<p class="hint">Resolution check (${p.resolution.direction}): ${p.resolution.grid || p.resolution.N + "³"} ${fmt(p.resolution.base)} → ${p.resolution.grid_fine || p.resolution.N_fine + "³"} <b class="mono">${fmt(p.resolution.fine)}</b> (${p.resolution.change >= 0 ? "+" : ""}${fmt(100 * p.resolution.change)} %) · ${p.resolution.extrapolated != null ? `extrapolated to fine voxels <b class="mono">${fmt(p.resolution.extrapolated)}</b>` : `not extrapolated: ${esc(p.resolution.extrapolation_note || "the change is too large for a first-order correction")}`}</p>` : ""}`;
  }
  function refsChart(p) {
    const bands = [], points = [], refs = p.refs || {};
    if (refs["Wiener bounds"]) bands.push({ label: "Wiener bounds", lo: refs["Wiener bounds"][0], hi: refs["Wiener bounds"][1], color: "#d0d7de" });
    if (refs["Hashin–Shtrikman"]) bands.push({ label: "Hashin–Shtrikman bounds", lo: refs["Hashin–Shtrikman"][0], hi: refs["Hashin–Shtrikman"][1], color: "#9cc3f0" });
    const how = ({ fe: "PuMA FE", fv: "PuMA FV", "fv-periodic": "periodic FV", "fv-interface": "periodic FV", "fv-film": "film FV", "fv-anisotropic": "periodic FV" })[String(((p.stats || [])[0] || {}).method || "").replace(/-(gpu|amrex)$/, "")] || "solved";
    ["x", "y", "z"].forEach((a, i) => { if (p.diag[i] !== null) points.push({ label: `RVE ${a}${a} (${how})`, value: p.diag[i], color: "#0b62c4", bold: true }); });
    if (p.fv_iso) points.push({ label: p.xc_method === "fe" ? "RVE mean (PuMA FE check)" : "RVE mean (periodic FV)", value: p.fv_iso, color: "#5aa0e8" });
    if (refs["Maxwell-Garnett / Mori–Tanaka"]) points.push({ label: "Maxwell-Garnett / Mori–Tanaka", value: refs["Maxwell-Garnett / Mori–Tanaka"].reduce((s, v) => s + v, 0) / 3, color: "#e36209", shape: "diamond" });
    if (refs["Bruggeman (EMA)"] !== undefined) points.push({ label: "Bruggeman (EMA)", value: refs["Bruggeman (EMA)"], color: "#1a7f37", shape: "diamond" });
    return CH.refs({ bands, points, unit: p.unit, log: true });
  }
  function polarFromTensor(T) {
    const th = Array.from({ length: 73 }, (_, i) => i * 5);
    const out = [];
    [["xy", 0, 1, "#0b62c4"], ["xz", 0, 2, "#e36209"], ["yz", 1, 2, "#1a7f37"]].forEach(([nm, i, j, col]) => {
      const vals = [T[i][i], T[j][j], T[i][j], T[j][i]];
      if (vals.some((v) => v === null || !isFinite(v))) return;
      out.push({ label: nm + " plane", color: col, theta_deg: th, r: th.map((d) => { const c = Math.cos((d * Math.PI) / 180), s = Math.sin((d * Math.PI) / 180); return T[i][i] * c * c + (T[i][j] + T[j][i]) * c * s + T[j][j] * s * s; }) });
    });
    return out;
  }
  function viewBtn(prefix, label = "Show field") { return state.result.view ? `<button class="btn sm" data-goviewer="${prefix}">${I("view3d")}${label}</button>` : ""; }
  function linesBtn(prefix, label = "Show the field lines") { return state.result.view ? `<button class="btn sm" data-goviewer="lines:${prefix}">${I("tortuosity")}${label}</button>` : ""; }
  function lineRows(fl, byContacts) {
    if (!fl) return [];
    // a connected conductive filler: the current passes from particle to particle through the contact spots, which are
    // links of the solve and not voxels a line could follow (guide 8.10)
    if (byContacts && !fl.n_through) return [["Field lines", "not traced (the current crosses the contacts between particles)"]];
    // with no line crossing, a mean length would read as a tortuosity below
    // one, so only the count is reported
    const rows = [["Field lines that cross the sample", `${fl.n_through} of ${fl.n_lines}`]];
    if (fl.tortuosity) rows.unshift(["Field-line tortuosity (mean line length / straight distance)", fmt(fl.tortuosity)]);
    return rows;
  }
  function secCond(key) {
    const r = state.result, p = r.properties[key], d = p.derived || {};
    const id = "c_" + key;
    // with z beside another direction the layer values of z are listed too, and those of the mean say so
    const zRow = d.area_resistance_z_mm2K_W !== undefined || d.capacitance_z_pF_mm2 !== undefined;
    const noY = !(p.diag && Number.isFinite(p.diag[1]));
    const names = {
      resistivity_mK_W: ["Thermal resistivity", "m·K/W"], area_resistance_mm2K_W: [zRow ? "Area-specific thermal resistance (mean k)" : "Area-specific thermal resistance", "mm²·K/W"], area_resistance_z_mm2K_W: ["Area-specific thermal resistance (through z)", "mm²·K/W"],
      diffusivity_mm2_s: ["Thermal diffusivity", "mm²/s"], volumetric_heat_capacity_MJ_m3K: ["Volumetric heat capacity", "MJ/m³·K"], resistivity_ohm_m: ["Electrical resistivity", "Ω·m"],
      sheet_resistance_ohm_sq: ["Sheet resistance", "Ω/sq"], capacitance_pF_mm2: [zRow ? "Capacitance per area (mean)" : "Capacitance per area", "pF/mm²"], capacitance_z_pF_mm2: ["Capacitance per area (z)", "pF/mm²"], anisotropy_inplane_over_z: [noY ? "Anisotropy xx : zz" : "Anisotropy (xx+yy)/2 : zz", ""],
    };
    const drows = Object.entries(d).filter(([k]) => names[k]).map(([k, v]) => [names[k][0], withUnit(v, names[k][1])]);
    if (key === "dielectric") drows.unshift(["Dissipation factor Df (energy-weighted)", fmt(p.tan_d_iso)]);
    if (p.percolation) drows.push(["Connected high-value phase (x / y / z)", p.percolation.map((v) => (v ? "●" : "○")).join(" ")]);
    const fs = p.field_stats || {}, stats = fs.enhancement || fs.flux;
    drows.push(...lineRows(fs.field_lines, key === "electrical" && (p.percolation || []).some(Boolean)));
    const statsTbl = stats ? tbl(["Region", key === "dielectric" || key === "magnetic" ? "Mean enhancement" : "Mean", "99th percentile", "Maximum"], stats.map((s) => [esc(s.label), fmt(s.mean), fmt(s.p99), fmt(s.max)])) : "";
    const labels = r.spec.labels.map((l) => l.name);
    const d0 = Object.keys(p.energy_frac || {})[0];
    const colors = regionColors(r.spec.labels.map((l) => ({ kind: l.kind, material_id: l.material_id, region: l.region, void: +((l.props || {}).E ?? 1) <= 0 })));
    const pol = polarFromTensor(p.tensor);
    if (d0) draws.push(() => CH.bars($("#" + id + "_e"), { labels, values: p.energy_frac[d0].map((v) => 100 * v), unit: " %", max: 100, colors }));
    if (pol.length) draws.push(() => CH.polar($("#" + id + "_p"), { series: pol, unit: p.unit }));
    const kn = p.knudsen;
    const contacts = (p.contacts || []).length ? `<div class="box" style="grid-column:1/-1"><div class="bt">Contact resistance between particles <span class="hint">on the voxel faces where two particles touch</span></div>${tbl(["Particles in contact", "R<sub>c</sub> (m²K/W)", "Source", "Contact faces"], p.contacts.map((c) => [esc(c.names[0] === c.names[1] ? `${c.names[0]} – ${c.names[1]} (same filler)` : `${c.names[0]} – ${c.names[1]}`), fmt(c.r_c), c.pair[0] === c.pair[1] ? "filler card" : (c.set ? "set for the pair" : "mean of the two"), (c.faces || 0).toLocaleString()]))}</div>` : "";
    return contacts + `<div class="rgrid">
      <div class="box"><div class="bt">${esc(p.title)} tensor ${p.unit !== "-" ? `<span class="hint">${esc(p.unit)}</span>` : ""}<div class="grow"></div>${viewBtn(key)}${fs.field_lines && fs.field_lines.published ? linesBtn(key + "_") : ""}</div>${tensorTable(p, p.unit)}
        ${drows.length ? `<div class="bt" style="margin-top:8px">Derived quantities <span class="hint">layer thickness ${fmt(d.thickness_mm)} mm</span></div>${kv(drows)}` : ""}
        ${kn ? `<div class="note">Rarefied gas: pore diameter ${fmt(kn.d_pore_um)} µm, Kn = ${fmt(kn.knudsen_number)} (${esc(kn.regime)}); gas conductivity × ${fmt(kn.gas_factor)}.</div>` : ""}</div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Bounds and mean-field models</div><div class="hint">A value outside the rigorous bounds indicates an analysis error; distance from the models reflects the microstructure.</div>${refsChart(p)}</div>
      ${pol.length ? `<div class="box"><div class="bt">Directional value n·K·n</div>${canvas(id + "_p", 300)}</div>` : ""}
      ${d0 ? `<div class="box"><div class="bt">Energy share by region (${d0} gradient)</div>${canvas(id + "_e", 24 * labels.length + 16)}${statsTbl ? `<div class="bt" style="margin-top:10px">Field statistics by region</div>${statsTbl}` : ""}</div>` : ""}
      <div class="box" style="grid-column:1/-1"><div class="bt">Solver record</div>${tbl(["Direction", "Method", "Contrast policy", "Iterations", "Residual / target", "Converged", "Time", "Cross-check"], p.stats.map((s) => [s.direction, (({ fe: "PuMA periodic FE", fv: "PuMA FV (fixed faces)", "fv-periodic": "Periodic FV", "fv-interface": "Periodic FV + interface resistances", "fv-film": "Film FV (plates in z, insulated sides)", "tet-fe": "Body-fitted tetrahedral FE (periodic)", "tet-fe-plates": "Body-fitted tetrahedral FE (plates in z)" })[String(s.method || "").replace(/-(gpu|amrex)$/, "")] || "Periodic FV") + (/-gpu$/.test(s.method || "") ? " · GPU" : /-amrex$/.test(s.method || "") ? " · AMReX" : ""), s.policy, s.iterations ?? "—", `${fmt(s.residual)} / ${fmt(s.target)}`, s.converged === null || s.converged === undefined ? "—" : s.converged ? pill("pass") : pill("fail"), `${fmt(s.seconds)} s`, s.crosscheck ? `${fmt(s.crosscheck)} (${s.crosscheck_method === "fe" ? "PuMA FE" : "FV"})` : "—"]))}
        ${p.tet_mesh ? `<p class="hint">Body-fitted tetrahedral mesh: ${p.tet_mesh.n_tets.toLocaleString()} tetrahedra on ${p.tet_mesh.n_vertices.toLocaleString()} vertices; ${p.tet_mesh.n_cut.toLocaleString()} edges cut at the particles' exact surfaces${p.tet_mesh.graded ? ` (graded: ${fmt(p.tet_mesh.finest_um)} µm cells at the finest particles, up to ${fmt(p.tet_mesh.coarsest_um)} µm away from them)` : ""}. ${p.tet_mesh.n_film_edges.toLocaleString()} of them run from one particle straight into another through a film of matrix thinner than a voxel (median ${fmt(p.tet_mesh.film_gap_um)} µm), carried as interface elements of the film's width - where the voxel solvers see two touching voxels and a contact.${p.tet_mesh.neck > 0 ? ` Bonded contacts with a neck of ${fmt(p.tet_mesh.neck)} × the particle radius join ${p.tet_mesh.n_bonded.toLocaleString()} pairs of particles.`+(p.tet_mesh.neck_content ? neckText(p.tet_mesh.neck_content) : "") : ""} A cross-check with the finite volume therefore differs most where particles are close and the contrast is high.</p>${meshFig(Object.keys((state.result || {}).figures || {}).find((n) => n.startsWith(key + "_") && n.endsWith("_mesh_3d.png")))}` : ""}</div></div>`;
  }
  function secEmi(p) {
    const v = p.validity;
    // no floor at 0 dB: the multiple-reflection term is negative for thin layers
    draws.push(() => { const sp = p.spectrum; CH.line($("#emiChart"), { xlog: true, xlabel: "Frequency (Hz)", ylabel: "SE (dB)", series: [
      { x: sp.freq_hz, y: sp.se_db, color: "#0b62c4", width: 2.8, label: "Total SE" }, { x: sp.freq_hz, y: sp.se_r_db, color: "#e36209", dash: [6, 4], width: 1.6, label: "Reflection" },
      { x: sp.freq_hz, y: sp.se_a_db, color: "#1a7f37", dash: [2, 3], width: 1.6, label: "Absorption" }, { x: sp.freq_hz, y: sp.se_m_db, color: "#8250df", dash: [8, 3, 2, 3], width: 1.2, label: "Multiple reflection" }]
      .concat(sp.se_db_static ? [{ x: sp.freq_hz, y: sp.se_db_static, color: "#8c959f", dash: [4, 3], width: 1.4, label: "Static σ, ε (comparison)" }] : []) }); });
    const fw = p.fullwave;
    if (fw && !fw.error) draws.push(() => CH.line($("#emiFw"), { xlabel: "Frequency (Hz)", ylabel: "SE (dB)", series: [
      { x: fw.freq_hz, y: fw.se_fullwave_db, color: "#d1242f", width: 2.4, label: "Full wave, voxel structure" },
      { x: fw.freq_hz, y: fw.se_model_db, color: "#0b62c4", dash: [6, 4], width: 2.0, label: "Homogenised slab" }] }));
    const fwBox = !fw ? "" : fw.error ? `<div class="box" style="grid-column:1/-1"><div class="bt">Full-wave simulation</div><p class="hint">Skipped: ${esc(fw.error)}</p></div>`
      : `<div class="box" style="grid-column:1/-1"><div class="bt">Full-wave simulation <span class="hint">FDTD (${esc(fw.engine || "openEMS")}) of the ${fmt(fw.thickness_um)} µm RVE slab, voxel by voxel, against the same slab homogenised · ${fw.cells.toLocaleString()} cells · ${fmt(fw.seconds)} s</span></div>${canvas("emiFw", 260)}
        <p>Largest difference <b class="mono">${fmt(fw.max_diff_db)} dB</b> (mean ${fmt(fw.mean_diff_db)} dB). |S11| at ${fmt(fw.freq_hz[0])} Hz: ${fmt(fw.s11_fullwave[0])} full-wave, ${fmt(fw.s11_model[0])} homogenised.</p>
        ${(fw.notes || []).map((n) => `<div class="note warn">${esc(n)}</div>`).join("")}</div>`;
    const cx = p.complex;
    const cxBox = cx ? `<div class="box" style="grid-column:1/-1"><div class="bt">Frequency-resolved effective properties <span class="hint">σ + jωε solved on the RVE at each frequency (${esc(cx.directions.join(", "))}, ${esc(cx.bc)})</span></div>
      ${tbl(["Frequency", "σ′ (S/m)", "ε′", "Contrast limit"], cx.freq_hz.map((f, i) => [`${fmt(f)} Hz`, fmt(cx.sigma_eff[i]), cx.eps_resolved ? fmt(cx.eps_eff[i]) : "—", esc([...new Set(cx.policy[i])].join(", "))]))}
      <p class="hint">The grey dashed line is the earlier static method: DC σ and static ε solved separately and combined. ${cx.eps_resolved ? "" : "A conducting network carries the current, so ε′ (below 1/10⁶ of σ′) is not resolved and not shown."}</p></div>` : "";
    return `<div class="rgrid"><div class="box" style="grid-column:1/-1"><div class="bt">Shielding effectiveness <span class="hint">thickness ${fmt(p.thickness_mm)} mm · σ ${fmt(p.sigma_inplane)} S/m · εr ${fmt(p.eps_inplane)} · μr ${fmt(p.mu_inplane)}</span></div>${canvas("emiChart", 320)}</div>
      ${cxBox}${fwBox}
      <div class="box"><div class="bt">SE by frequency</div>${tbl(["Frequency", "SE (dB)"], Object.entries(p.at).map(([f, s]) => [`${f} Hz`, fmt(s)]))}</div>
      <div class="box"><div class="bt">Validity</div><p>Quasi-static homogenisation holds when the RVE is much smaller than the wavelength and conductive fillers are thinner than their skin depth.</p>
        ${kv([["Wavelength condition", `f < ${fmt(v.f_wavelength_hz)} Hz`], ...v.filler.map((x) => [`Skin depth of ${esc(x.name)}`, `f < ${fmt(x.f_skin_hz)} Hz`])])}
        <p class="hint">scikit-rf: ${p.skrf_check.available ? `v${p.skrf_check.version}, largest difference ${fmt(p.skrf_check.max_diff_db)} dB` : esc(p.skrf_check.error || "unavailable")}</p></div></div>`;
  }
  function secMech(p) {
    const st = p.state, o = p.options || {}, ax = st.axis, on = p.onset;
    const word = st.mode === "tension" ? "Tension" : "Compression";
    const abs = (v) => Math.abs(v);
    // the line a testing machine draws (linear elastic: straight)
    const xs = [0, abs(st.displacement_um)], ys = [0, abs(st.force_N)];
    const series = [{ x: xs, y: ys, color: "#0b62c4", label: `${word} along ${ax}`, width: 2.5 },
      { x: [xs[1]], y: [ys[1]], color: "#0b62c4", label: "Test load", marker: true, width: 0 }];
    // beyond the test load the same straight line, dashed, up to where the matrix reaches its strength
    if (on && on.fraction_of_load > 1) series.push({ x: [xs[1], abs(on.displacement_um)], y: [ys[1], abs(on.force_N)], color: "#0b62c4", dash: [5, 4], width: 1.5, label: "Same line beyond the test load" });
    if (on) series.push({ x: [abs(on.displacement_um)], y: [abs(on.force_N)], color: "#d1242f", label: "Matrix strength reached (0.1 % of the matrix)", marker: true, width: 0 });
    const xEnd = Math.max(xs[1], on ? abs(on.displacement_um) : 0);
    draws.push(() => CH.line($("#mtCurve"), { xlabel: "Displacement (µm)", ylabel: "Force (N)", xmin: 0, ymin: 0, xmax: 1.08 * xEnd, series }));
    const tiles_ = [
      [`${fmt(p.modulus_mean_GPa)} GPa`, `Apparent modulus E${ax}${ax}`, st.lateral === "confined" ? "constrained modulus C*" + "aa".replace(/a/g, ax) : `1 / S*${ax}${ax}${p.modulus_ci95 ? ` · 95 % CI ± ${fmt(p.modulus_ci95)}` : ""}`],
      [`${fmt(abs(st.force_N))} N`, "Force", `${fmt(st.area_mm2)} mm² loaded`],
      [`${fmt(abs(st.displacement_um))} µm`, "Displacement", `over ${fmt(st.length_mm)} mm`],
      [`${fmt(abs(st.stress_MPa))} MPa`, "Stress", `strain ${fmt(100 * abs(st.strain))} %`]];
    const tile = (v, l, d) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div><div class="d">${esc(d || "")}</div></div>`;
    const lat = st.lateral === "confined"
      ? tbl(["Across the load", ...Object.keys(st.lateral_stress_MPa)], [["Lateral stress held by the platens [MPa]", ...Object.values(st.lateral_stress_MPa).map(fmt)]])
      : tbl(["Across the load", ...Object.keys(st.poisson).map((k) => k[1])], [["Poisson's ratio ν", ...Object.values(st.poisson).map(fmt)], ["Lateral strain [%]", ...Object.values(st.lateral_strain).map((v) => fmt(100 * v))]]);
    const ss = p.stats || {}, ea = Object.fromEntries((ss.axial_stress || []).map((s) => [s.label, s])), ee = Object.fromEntries((ss.axial_strain || []).map((s) => [s.label, s]));
    const conc = (s) => (abs(st.stress_MPa) > 0 ? fmt(s.p99 / abs(st.stress_MPa)) : "—");
    return `<div class="tiles">${tiles_.map((t) => tile(...t)).join("")}</div><div class="rgrid">
      <div class="box"><div class="bt">Force–displacement <span class="hint">${word.toLowerCase()} along ${ax}, ${st.lateral === "confined" ? "confined sides" : "free sides"}, controlled by ${esc(o.control || st.control)}</span></div>${canvas("mtCurve", 260)}
        <p class="hint">Linear elastic: the line is straight up to any load, and tension gives the same line with the opposite sign. Stored energy ${fmt(abs(st.energy_kJ_m3))} kJ/m³ at the test load.</p></div>
      <div class="box"><div class="bt">At the test load</div>${kv([["Engineering stress", `${fmt(st.stress_MPa)} MPa`], ["Engineering strain", `${fmt(100 * st.strain)} %`], ["Force", `${fmt(st.force_N)} N`], ["Change of length", `${fmt(st.displacement_um)} µm`]])}
        ${lat}${st.area_change !== undefined ? `<p class="hint">The loaded cross-section changes by ${fmt(100 * st.area_change)} %.</p>` : ""}
        ${on ? `<div class="bt" style="margin-top:8px">Matrix strength ${fmt(on.strength_MPa)} MPa</div>${kv([["Reached at", `${fmt(on.force_N)} N · ${fmt(on.stress_MPa)} MPa · ${fmt(100 * on.strain)} % strain`], ["Fraction of the test load", `${fmt(100 * on.fraction_of_load)} %`]])}
          <p class="hint">The load at which the most stressed 0.1 % of the matrix reaches the strength (von Mises): where yielding or cracking would begin between the particles. The specimen fails later; that needs damage and plasticity, which this linear analysis does not follow.</p>` : ""}</div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Stresses and strains by region <span class="hint">MPa, % · at the test load</span><div class="grow"></div>${viewBtn("mt_", "Stress fields")}</div>
        ${tbl(["Region", "Mean von Mises", "99th percentile", "Maximum", `Mean σ${ax}${ax}`, `Mean ε${ax}${ax} [%]`, "Concentration (99th pct. / applied)"], (ss.von_mises || []).map((s) => [esc(s.label), fmt(s.mean), fmt(s.p99), fmt(s.max), fmt((ea[s.label] || {}).mean), fmt(100 * ((ee[s.label] || {}).mean || 0)), conc(s)]))}
        <p class="hint">The stiff filler carries more of the load than its share and the matrix between close particles the highest strains: the concentration factor says how far the local stress exceeds the applied one. The fields show where: von Mises, the axial stress and strain, and the displacement along the load inside the RVE.</p></div></div>`;
  }
  function secTM(p) {
    const o = p.options || {}, w = p.warpage_um, pr = p.profile || {};
    const sup = { free: "free film", held: "held flat", substrate: `on ${String((o.substrate || {}).name || "a substrate").split(" (")[0]}` }[o.support] || o.support;
    const tile = (v, l, d) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div><div class="d">${esc(d || "")}</div></div>`;
    const tiles_ = [
      [`${fmt(w)} µm`, `Warpage over ${fmt(p.span_mm)} mm`, o.support === "held" ? "held flat" : w < 0 ? "edges up (top face shrinks more)" : w > 0 ? "edges down" : "flat"],
      [`${fmt(p.kappa_1_m)} 1/m`, "Curvature κ", p.radius_m ? `radius ${fmt(Math.abs(p.radius_m))} m` : ""],
      [`${fmt(1e6 * p.eps0)} µε`, "In-plane strain of the bottom face", "after the release"],
      [`${fmt(p.T_min)} … ${fmt(p.T_max)} °C`, "Temperature in the film", `${fmt(p.q_W_m2)} W/m² through it · k ${fmt(p.k_eff)} W/m·K`]];
    const z = pr.z_um || [];
    draws.push(() => CH.line($("#tmProf"), { xlabel: "Height in the film z (µm)", ylabel: "In-plane stress (MPa)", series: [
      { x: z, y: pr.s_MPa, color: "#0b62c4", width: 2.2, label: `Released (${sup})` },
      { x: z, y: pr.s_held_MPa, color: "#8c959f", dash: [5, 4], width: 1.6, label: "Held in its plane" }] }));
    draws.push(() => CH.line($("#tmT"), { xlabel: "Height in the film z (µm)", ylabel: "Temperature (°C)", series: [
      { x: z, y: pr.T_C, color: "#d1242f", width: 2.2, label: "Mean of each slab" }] }));
    const st = Object.values(p.stress_stats || {});
    const rows = st.map((s) => [esc(s.name), `${fmt(s.vm_mean)} / ${fmt(s.vm_p999)}`, `${fmt(s.p1_mean)} / ${fmt(s.p1_max)}`, fmt(s.szz_p999), `${fmt(s.T_mean)} / ${fmt(s.T_max)}`, s.above_tg === null || s.above_tg === undefined ? "—" : `${fmt(100 * s.above_tg)} %`]);
    const u = p.uniform;
    const ss = p.substrate_stress;
    return `<div class="tiles">${tiles_.map((t) => tile(...t)).join("")}</div><div class="rgrid">
      <div class="box"><div class="bt">Stress through the film <span class="hint">in-plane stress, mean of each slab</span></div>${canvas("tmProf", 240)}
        <p class="hint">Held in its plane, every slab carries the stress of its own thermal strain; the release lets the film stretch and bend until no force and no moment remain. Cooled from ${fmt(o.T_ref)} °C a resin-rich film is in tension (it shrinks more than its fillers or the substrate).</p></div>
      <div class="box"><div class="bt">Temperature through the film <span class="hint">${fmt(o.T_bottom)} °C bottom, ${fmt(o.T_top)} °C top</span></div>${canvas("tmT", 240)}
        <p class="hint">The steady heat flow between the two faces; where the conductivity changes (fillers, interface resistances) the gradient changes. Stress-free at ${fmt(o.T_ref)} °C.</p></div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Stresses by region <span class="hint">MPa · after the release</span><div class="grow"></div>${viewBtn("tm_", "Stress fields")}</div>
        ${tbl(["Region", "von Mises, mean / 99.9 %", "Largest principal, mean / 99.9 %", "Peeling |σzz|, 99.9 %", "T, mean / max (°C)", "Above Tg"], rows)}
        <p class="hint">The largest principal stress is the one that opens cracks (tension positive); the through-thickness stress σzz peels particles from the resin and the film from its substrate. The 99.9th percentile leaves out single voxels at sharp corners of the voxel geometry.</p>
        ${kv([["Support", sup], ["In-plane strain ε₀ (bottom face)", `${fmt(1e6 * p.eps0)} µε`], ["Curvature κ", `${fmt(p.kappa_1_m)} 1/m`], ...(ss ? [["Substrate stress, top / bottom face", `${fmt(ss.top_MPa)} / ${fmt(ss.bottom_MPa)} MPa`]] : []),
          ...(u ? [["At the uniform mean temperature", `warpage ${fmt(u.warpage_um)} µm (κ ${fmt(u.kappa_1_m)} 1/m): the gradient adds ${fmt(w - u.warpage_um)} µm`]] : []),
          ["Solver", `heat ${p.heat ? p.heat.iterations : "—"} iterations · FANS ${(p.iterations || []).join(" + ")} iterations · ${secs(p.seconds)}`]])}
        <p class="hint">Classical laminate theory on the solved film: the stiffness of every slab from a unit in-plane strain, its held thermal stress from the temperature field, released together (x and y averaged). Warpage κL²/8 is the height of the centre over the edges of a span L; negative means the edges rise. Elastic: viscoelastic relaxation and cure shrinkage are not included.</p></div></div>`;
  }
  function secJoule(p) {
    if (p.error) return `<div class="box"><div class="note warn">Joule heating was not computed: ${esc(p.error)}.</div></div>`;
    const st = p.steps || [], cur = p.control === "current";
    const ok = st.filter((s) => s.status === "converged"), last = ok.length ? ok[ok.length - 1] : st[st.length - 1];
    if (!last) return "";
    const tile = (v, l, d) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div><div class="d">${esc(d || "")}</div></div>`;
    const Rmm = (r) => fmt(r * 1e6);
    const tiles_ = [
      [`${fmt(last.T_max)} °C`, "Peak temperature", `at ${fmt(last.J_A_m2)} A/m², ${fmt(last.V)} V`],
      [`${fmt(last.T_max - last.T_sink)} K`, "Rise inside the film", `faces at ${fmt(last.T_sink)} °C`],
      [`${Rmm(last.R_ohm_m2)} Ω·mm²`, "Area resistance", `σ ${fmt(last.sigma_eff)} S/m through the film`],
      [`${fmt(last.P_W_m2)} W/m²`, "Joule heat per area", p.stopped ? (p.stopped === "runaway" ? "thermal runaway at the next step" : "above 1000 °C at the next step") : "every step settled"]];
    draws.push(() => CH.line($("#jhIV"), { xlabel: "Current density (A/m²)", ylabel: "Voltage (V)", xmin: 0, ymin: 0, series: [
      { x: st.map((s) => s.J_A_m2), y: st.map((s) => s.V), color: "#0b62c4", width: 2.2, marker: true, label: "Steady state at each step" }] }));
    draws.push(() => CH.line($("#jhT"), { xlabel: "Current density (A/m²)", ylabel: "Temperature (°C)", xmin: 0, series: [
      { x: st.map((s) => s.J_A_m2), y: st.map((s) => s.T_max), color: "#d1242f", width: 2.2, marker: true, label: "Peak in the film" },
      { x: st.map((s) => s.J_A_m2), y: st.map((s) => s.T_sink), color: "#8c959f", dash: [5, 4], width: 1.6, marker: true, label: "Faces (sink)" }] }));
    const STAT = { converged: "settled", runaway: "runaway", "too hot": "> 1000 °C" };
    const rows = st.map((s) => [fmt(s.J_A_m2), fmt(s.V), Rmm(s.R_ohm_m2), fmt(s.P_W_m2), `${fmt(s.T_sink)} / ${fmt(s.T_max)}`, fmt(s.T_max - s.T_sink), String(s.iterations), (STAT[s.status] || s.status) + (s.T_predicted ? ` (≈ ${fmt(s.T_predicted)} °C)` : "")]);
    return `<div class="tiles">${tiles_.map((t) => tile(...t)).join("")}</div><div class="rgrid">
      <div class="box"><div class="bt">Current and voltage</div>${canvas("jhIV", 240)}<p class="hint">Straight while the conductivities stay put; it bends up when the conductor heats and its resistance rises (TCR).</p></div>
      <div class="box"><div class="bt">Temperature at each step</div>${canvas("jhT", 240)}<p class="hint">The faces follow T<sub>amb</sub> + R<sub>th</sub>·P (R<sub>th</sub> ${fmt(p.R_th)} K·m²/W, ambient ${fmt(p.T_amb)} °C); the peak adds the rise inside the film where the current crowds through particle contacts.</p></div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Steps <span class="hint">driven by the ${cur ? "current density" : "voltage"}</span><div class="grow"></div>${viewBtn("jh_", "Temperature and current fields")}</div>
        ${tbl(["J (A/m²)", "V (V)", "R (Ω·mm²)", "Heat (W/m²)", "Faces / peak (°C)", "Rise (K)", "Passes", "State"], rows, "tight")}
        ${p.lumped ? `<p class="hint">As one resistor R(T) = R₂₀ (1 + a (T − 20 °C)) from the first and last settled steps: a = ${fmt(p.lumped.tcr_eff)} 1/K, R₂₀ = ${Rmm(p.lumped.R20_ohm_m2)} Ω·mm²${p.lumped.J_crit_A_m2 ? `; a set current runs away above J ≈ 1/√(a R₂₀ R<sub>th</sub>) = <b>${fmt(p.lumped.J_crit_A_m2)} A/m²</b>, where the heating R<sub>th</sub>J²R grows faster with temperature than the temperature itself` : ""}.</p>` : ""}
        <p class="hint">Each step solves the potential with every voxel's conductivity at its temperature, the heat of the current, and the temperature, in turn, until the temperature changes by less than 1 mK. The fields of the last step that settled are in the 3D and 2D views: temperature, heat per volume (log), current density (log) and potential. Direct current, steady state; the thermal conductivities are taken constant. Conductive particles that touch conduct through a spot of its own size, with the electrical contact resistance R<sub>c,e</sub> where one is entered (guide 8.10).</p></div></div>`;
  }
  function secVia(p) {
    const tile = (v, l, d) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div><div class="d">${esc(d || "")}</div></div>`;
    const f = p.freq_hz, ar = p.at_ref, GHz = fmt(p.f_ref / 1e9);
    const tiles_ = [
      [`${fmt(p.R_dc_mohm)} mΩ`, "DC resistance per via", `${fmt(100 * p.fill_share_dc)} % through the fill; wall alone ${fmt(p.R_dc_wall_only_mohm)} mΩ`],
      [`${fmt(p.Z0_lossless_ohm)} Ω`, "Characteristic impedance", `${p.n_returns} return via(s) at ${fmt(p.pitch_um)} µm, εr ${fmt(p.eps_r)}`],
      [`${fmt(ar.S21_dB)} dB`, `S21 at ${GHz} GHz`, `S11 ${fmt(ar.S11_dB)} dB · ports ${fmt(p.z_ref)} Ω`],
      [`${fmt(p.f_wall_Hz / 1e6)} MHz`, "Skin depth = wall (mid-hole)", "above it the fill carries next to no current"]];
    const pal = ["#0b62c4", "#1a7f37", "#e36209", "#d1242f", "#8250df", "#bf8700", "#0a7480"];
    draws.push(() => CH.line($("#viaR"), { xlog: true, ylog: true, xlabel: "Frequency (Hz)", ylabel: "Resistance (mΩ)", series:
      p.sweep.map((s, i) => ({ x: f, y: s.R_via_mohm, color: pal[i % pal.length], width: s.t_um === p.plating_um ? 2.6 : 1.5, label: `wall ${fmt(s.t_um)} µm` })) }));
    draws.push(() => CH.line($("#viaShare"), { xlog: true, ymin: 0, xlabel: "Frequency (Hz)", ylabel: "In the fill (%)", series:
      p.sweep.map((s, i) => ({ x: f, y: s.fill_share.map((v) => 100 * v), color: pal[i % pal.length], width: s.t_um === p.plating_um ? 2.6 : 1.5, label: `wall ${fmt(s.t_um)} µm` })) }));
    draws.push(() => CH.line($("#viaS"), { xlog: true, xlabel: "Frequency (Hz)", ylabel: "S-parameters (dB)", series: [
      { x: f, y: p.S21_dB, color: "#0b62c4", width: 2.2, label: "S21" }, { x: f, y: p.S11_dB, color: "#8250df", width: 1.8, dash: [5, 4], label: "S11" }] }));
    draws.push(() => CH.line($("#viaZ"), { xlog: true, ylog: true, xlabel: "Frequency (Hz)", ylabel: "|Z0| (Ω)", series: [
      { x: f, y: p.Z0_abs_ohm, color: "#0b62c4", width: 2.2, label: "|Z0|" },
      { x: f, y: f.map(() => p.Z0_lossless_ohm), color: "#8c959f", width: 1.4, dash: [5, 4], label: "lossless √(L/C)" }] }));
    const rows = p.sweep.map((s) => [fmt(s.t_um), fmt(s.t_mid_um), fmt(s.R_dc_mohm), fmt(s.R_dc_wall_only_mohm), `${fmt(100 * s.fill_share_dc)} %`, fmt(s.R_ref_mohm), fmt(s.S21_ref_dB)]);
    return `<div class="tiles">${tiles_.map((x) => tile(...x)).join("")}</div><div class="rgrid">
      <div class="box"><div class="bt">Resistance of one via against frequency</div>${canvas("viaR", 240)}<p class="hint">The wall and the fill in parallel at DC; the current leaves the fill and crowds into the wall's outer skin as the frequency rises (Bessel solution of the plated wall around the fill).</p></div>
      <div class="box"><div class="bt">Share of the current in the fill</div>${canvas("viaShare", 240)}<p class="hint">σ of the fill ${fmt(p.sigma_fill_S_m)} S/m (${p.fill_from === "rve" ? "this composite along z" : "entered"}), wall ${fmt(p.sigma_wall_S_m)} S/m.</p></div>
      <div class="box"><div class="bt">S-parameters <span class="hint">ports ${fmt(p.z_ref)} Ω</span></div>${canvas("viaS", 240)}</div>
      <div class="box"><div class="bt">Characteristic impedance</div>${canvas("viaZ", 240)}<p class="hint">${esc(p.layout_text)}, pitch ${fmt(p.pitch_um)} µm; laminate εr ${fmt(p.eps_r)}, tan δ ${fmt(p.tan_d)}; delay ${fmt(p.delay_ps)} ps through ${fmt(p.length_mm)} mm. Loop inductance of the signal and its return vias ${fmt(ar.L_loop_pH)} pH at ${GHz} GHz. Below a few MHz the line's resistance dominates and |Z0| rises above the lossless value.</p></div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Wall thicknesses compared <span class="hint">hole ${fmt(p.hole_d_um)} µm, ${fmt(p.length_mm)} mm (${fmt(p.aspect_ratio)}:1), throwing power ${fmt(p.throw)}</span></div>
        ${tbl(["Wall at the ends (µm)", "Middle (µm)", "DC per via (mΩ)", "Wall alone (mΩ)", "Fill share DC", `R at ${GHz} GHz (mΩ)`, `S21 at ${GHz} GHz (dB)`], rows, "tight")}
        <p class="hint">The via as a transmission line along its axis (quasi-TEM). Not included: pads, antipads and planes of the stack-up and the transitions to traces (a 3D full-wave model), the proximity effect between the vias, the frequency dependence of the fill's conductivity and of the laminate.</p></div>${p.layouts ? secViaLayouts(p) : ""}${p.stress ? secViaStress(p.stress) : ""}</div>`;
  }
  function secViaLayouts(p) {
    const GHz = fmt(p.f_ref / 1e9), FMX = fmt(p.freq_hz[p.freq_hz.length - 1] / 1e9);
    const SHORT = { coax8: "8 around", coax4: "4 around", gsg: "Ground-signal-ground", sg: "One beside" };
    const rows = Object.entries(p.layouts).map(([k, l]) => [`<span title="${esc(l.text)}" style="white-space:nowrap">${SHORT[k] || esc(l.text)}${k === p.layout ? " (this via)" : ""}</span>`, `<span title="C′ ${fmt(l.C_pF_m)} pF/m, L′ ${fmt(l.L_ext_nH_m)} nH/m">${fmt(l.Z0_ohm)}</span>`,
      fmt(l.S11_ref_dB), fmt(l.S21_ref_dB), fmt(l.S11_max_dB), fmt(+l.S21_low_dB.toPrecision(3)), fmt(+l.f_S21_low_GHz.toPrecision(3))]);
    return `<div class="box" style="grid-column:1/-1"><div class="bt">Return-via layouts compared <span class="hint">pitch ${fmt(p.pitch_um)} µm, εr ${fmt(p.eps_r)}, ports ${fmt(p.z_ref)} Ω; S in dB</span></div>
        ${tbl(["Layout", "Z0 (Ω)", `S11 ${GHz} GHz`, `S21 ${GHz} GHz`, `S11 ${FMX} GHz`, "Lowest S21", "at (GHz)"], rows, "tight")}
        <p class="hint">The same via and wall with each arrangement of return vias at the pitch: their number and distance set the capacitance and inductance per length, so Z0 = √(L′/C′) and the reflection against the ports. The lowest S21 above 1 GHz of a mismatched line falls where the via is a quarter wavelength long in the substrate.</p></div>`;
  }
  function secViaStress(st) {
    const m = st.main, mt = st.materials, NAME = { fill: "This via", none: "Conformal (empty)", cu: "Fully plated" };
    const COL = { fill: "#c8703c", none: "#1f8fa6", cu: "#d7263d" };
    const comp = st.compare || {};
    draws.push(() => CH.line($("#vsT"), { ymin: 0, xlabel: "Wall at the ends (µm)", ylabel: "Substrate tension (MPa)", series:
      Object.entries(comp).flatMap(([k, arr]) => [
        { x: arr.map((c) => c.t_um), y: arr.map((c) => c.mid.rr), color: COL[k], width: 2.2, marker: true, label: `${NAME[k]}: mid-height` },
        { x: arr.map((c) => c.t_um), y: arr.map((c) => c.top_p1[2]), color: COL[k], width: 1.6, dash: [5, 4], marker: true, label: `${NAME[k]}: top, 5 µm` }]) }));
    draws.push(() => CH.line($("#vsD"), { xlog: true, xlabel: "Depth below the top surface (µm)", ylabel: "Substrate at the interface (MPa)", series: [
      { x: m.depth_um, y: m.depth_p1, color: "#c8703c", width: 2.2, label: "largest principal" },
      { x: m.depth_um, y: m.depth_rz, color: "#8250df", width: 1.6, dash: [5, 4], label: "shear τrz" }] }));
    const rows = [];
    Object.entries(comp).forEach(([k, arr]) => arr.forEach((c) => rows.push([NAME[k], fmt(c.t_um), fmt(c.mid.rr), fmt(c.top_p1[0]), fmt(c.top_p1[2]), fmt(c.top_p1[3]), fmt(c.wall_mises_mid), fmt(c.top_dz_nm)])));
    const tile = (v, l, d) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div><div class="d">${esc(d || "")}</div></div>`;
    const core = st.core_kind === "rve" ? "this composite" : st.core_kind === "value" ? "entered" : st.core_kind === "cu" ? "copper" : "empty";
    return `<div class="box" style="grid-column:1/-1"><div class="bt">Thermal stress <span class="hint">ΔT ${fmt(st.dT)} K (${fmt(st.T_free)} → ${fmt(st.T_use)} °C) · ${esc(st.solver)}</span></div>
        <div class="tiles">${tile(`${fmt(m.mid.rr)} MPa`, "Substrate at mid-height", "radial tension at the interface")}${tile(`${fmt(m.top_p1[2])} MPa`, "Substrate at the top", "5 µm from the hole's edge")}${tile(`${fmt(m.wall_mises_mid)} MPa`, "Wall von Mises", "mid-height")}${tile(`${fmt(m.top_dz_nm)} nm`, "Top of the via", "against the substrate far away")}</div>
        <div class="rgrid"><div class="box"><div class="bt">Substrate tension against the wall thickness</div>${canvas("vsT", 240)}</div>
        <div class="box"><div class="bt">Along the interface</div>${canvas("vsD", 240)}<p class="hint">The substrate side of the wall, from the top surface down to mid-height (log scale).</p></div></div>
        ${tbl(["Via", "Wall (µm)", "Mid-height (MPa)", "Top 1 µm", "Top 5 µm", "Top 10 µm", "Wall von Mises", "Top Δz (nm)"], rows, "tight")}
        <p class="hint">Core ${core}${mt.fill ? ` (E ${fmt(mt.fill.E_GPa)} GPa, ν ${fmt(mt.fill.nu)}, α ${fmt(mt.fill.alpha_ppm)} ppm/K)` : ""}; wall E ${fmt(mt.wall.E_GPa)} GPa, ν ${fmt(mt.wall.nu)}, α ${fmt(mt.wall.alpha_ppm)} ppm/K; substrate E ${fmt(mt.sub.E_GPa)} GPa, ν ${fmt(mt.sub.nu)}, α ${fmt(mt.sub.alpha_ppm)} ppm/K. Mid-height against the concentric-cylinder solution: ${fmt(100 * st.lame_dev)} %. ${fmt(m.n_dofs)} unknowns. The map of the largest principal stress near the top is among the figures (via_stress_map.png). Linear elastic: a stress beyond the copper's yield is an upper bound. Results scale with ΔT.</p></div>`;
  }
  function secCte(p) {
    const c = p.constants, vo = ["xx", "yy", "zz", "yz", "xz", "xy"];
    const bands = [], points = [{ label: "RVE volumetric mean", value: p.alpha_vol, color: "#0b62c4", bold: true }];
    ["xx", "yy", "zz"].forEach((a, i) => points.push({ label: `RVE α${a}`, value: p.alpha[i], color: "#5aa0e8" }));
    for (const [k, v] of Object.entries(p.refs)) {
      if (Array.isArray(v)) bands.push({ label: k, lo: v[0], hi: v[1], color: "#9cc3f0" });
      else points.push({ label: k, value: v, color: "#e36209", shape: "diamond" });
    }
    if (p.polar_E) draws.push(() => CH.polar($("#cteP"), { unit: "GPa", series: [["xy", "#0b62c4"], ["xz", "#e36209"], ["yz", "#1a7f37"]].map(([pl, col]) => ({ label: pl + " plane", color: col, theta_deg: p.polar_E.theta_deg, r: p.polar_E[pl] })) }));
    const ss = p.stress_stats || {};
    const hyd = Object.fromEntries((ss.hydrostatic || []).map((s) => [s.label, s]));
    const mat6 = (M, dig) => tbl(["", ...vo], M.map((row, i) => [vo[i], ...row.map(fmt)]));
    return `<div class="rgrid">
      <div class="box"><div class="bt">Thermal expansion α <span class="hint">ppm/K</span><div class="grow"></div>${viewBtn("cte", "Stress fields")}</div>${tbl(vo, [p.alpha.map((v, i) => fmt(i < 3 ? v : v / 2))])}
        <p class="hint">Tensor components α<sub>ij</sub>. The layer card stores the Voigt vector that pairs with C*, whose shear entries are 2α<sub>ij</sub>.</p>
        <p>Volumetric mean α = <b class="mono">${fmt(p.alpha_vol)}</b> ppm/K${p.alpha_ci95 ? " · 95 % CI ± " + p.alpha_ci95.map(fmt).join(" / ") : ""}</p>
        <div class="bt" style="margin-top:6px">Engineering constants</div>
        ${tbl(["", "x", "y", "z"], [["E [GPa]", ...c.E.map(fmt)], ["G (yz, xz, xy) [GPa]", ...c.G.map(fmt)], ["ν (xy, yz, zx)", fmt(c.nu_xy), fmt(c.nu_yz), fmt(c.nu_zx)], ["ν (yx, zy, xz)", fmt(c.nu_yx), fmt(c.nu_zy), fmt(c.nu_xz)]])}
        ${tbl(["Average", "K [GPa]", "G [GPa]"], [["Voigt", fmt(c.K_voigt), fmt(c.G_voigt)], ["Reuss", fmt(c.K_reuss), fmt(c.G_reuss)], ["Hill", fmt(c.K_hill), fmt(c.G_hill)]])}
        <p>Hill E ${fmt(c.E_hill)} GPa · ν ${fmt(c.nu_hill)} · universal anisotropy index A<sup>U</sup> = ${fmt(c.anisotropy_index)}</p></div>
      <div class="box"><div class="bt">Directional Young's modulus E(n)</div>${canvas("cteP", 320)}</div>
      <div class="box" style="grid-column:1/-1"><div class="bt">α compared with analytical models</div>${CH.refs({ bands, points, unit: "ppm/K" })}</div>
      <div class="box"><div class="bt">Stiffness matrix C* <span class="hint">GPa</span></div>${mat6(p.C)}<div class="bt" style="margin-top:8px">Compliance matrix S* <span class="hint">1/TPa</span></div>${mat6(p.S)}</div>
      ${(ss.von_mises || []).length ? `<div class="box" style="grid-column:1/-1"><div class="bt">Thermal stresses by region <span class="hint">ΔT = ${fmt(p.delta_T)} K, ${ss.bc === "free expansion" ? "free expansion (zero mean stress)" : "zero macroscopic strain"}, MPa</span></div>${tbl(["Region", "Mean von Mises", "99th percentile", "Maximum", "Mean hydrostatic"], ss.von_mises.map((s) => [esc(s.label), fmt(s.mean), fmt(s.p99), fmt(s.max), fmt((hyd[s.label] || {}).mean)]))}
        ${p.void_ratio ? `<p class="hint">The stiffness of pores is the smallest solid E × ${p.void_ratio}.</p>` : ""}</div>` : ""}
      ${p.above_tg ? (() => { const a = p.above_tg, ca = a.constants;
        return `<div class="box" style="grid-column:1/-1"><div class="bt">Above Tg <span class="hint">rubbery: ${esc(a.rubbery.join(", "))}</span></div>
          ${tbl(["", "Below Tg", "Above Tg", "Ratio"], [["α volumetric mean [ppm/K]", fmt(p.alpha_vol), fmt((a.alpha[0] + a.alpha[1] + a.alpha[2]) / 3), fmt((a.alpha[0] + a.alpha[1] + a.alpha[2]) / 3 / p.alpha_vol)],
            ["α xx / yy / zz", p.alpha.slice(0, 3).map(fmt).join(" / "), a.alpha.slice(0, 3).map(fmt).join(" / "), ""],
            ["Hill E [GPa]", fmt(c.E_hill), fmt(ca.E_hill), fmt(ca.E_hill / c.E_hill)], ["Hill ν", fmt(c.nu_hill), fmt(ca.nu_hill), ""],
            ["E xx / yy / zz [GPa]", c.E.map(fmt).join(" / "), ca.E.map(fmt).join(" / "), ""]])}
          <p class="hint">α1 and α2 of the composite, as on an EMC data sheet. Above Tg the stiff fillers carry the load and hold the rubbery resin back, so α2 rises far less than the resin's own.</p></div>`; })() : ""}
      <div class="box" style="grid-column:1/-1"><div class="bt">Solver record by load case</div>${tbl(["Load case", "Iterations", "Residual / target", "Converged", "Time"], p.stats.map((s) => [s.load, s.iterations ?? "—", `${fmt(s.residual)} / ${fmt(s.target)}`, s.converged === null || s.converged === undefined ? "—" : s.converged ? pill("pass") : pill("fail"), `${fmt(s.seconds)} s`]))}
        ${p.tet_mesh ? `<p class="hint">Solved by finite elements on the body-fitted tetrahedral mesh (the loads together on all cores): ${p.tet_mesh.n_tets.toLocaleString()} tetrahedra on ${p.tet_mesh.n_vertices.toLocaleString()} vertices${p.tet_mesh.graded ? `, graded from ${fmt(p.tet_mesh.finest_um)} µm cells at the finest particles to ${fmt(p.tet_mesh.coarsest_um)} µm` : ""}; ${p.tet_mesh.n_film_edges.toLocaleString()} edges cross a film of matrix between two particles thinner than the mesh (median ${fmt(p.tet_mesh.film_gap_um)} µm), carried as interface elements.${p.tet_mesh.neck > 0 ? ` Bonded contacts with a neck of ${fmt(p.tet_mesh.neck)} × the particle radius: ${p.tet_mesh.n_bonded.toLocaleString()} pairs of particles are close enough to be joined.`+(p.tet_mesh.neck_content ? neckText(p.tet_mesh.neck_content) : "") : ""}${p.crosscheck ? ` Voxel finite elements (FANS) on the same structure: E = ${p.crosscheck.E.map((v) => fmt(v)).join(" / ")} GPa, α = ${p.crosscheck.alpha.map((v) => fmt(v)).join(" / ")} ppm/K.` : ""}</p>${meshFig("cte_vm_mesh_3d.png")}` : ""}</div></div>`;
  }
  function secMoist(p) {
    const fmtT = (h) => !isFinite(h) ? "—" : h < 1 ? `${fmt(h * 60)} min` : h < 72 ? `${fmt(h)} h` : `${fmt(h / 24)} days`;
    const c = p.curve;
    draws.push(() => CH.line($("#moistCurve"), { xlog: true, xlabel: "Exposure time (h)", ylabel: "Moisture uptake (wt%)", ymin: 0, series: [
      { x: c.t_h, y: c.wt_pct, color: "#0b62c4", width: 2.4, label: `${fmt(p.thickness_mm)} mm, ${p.sides === "one" ? "one face" : "both faces"} exposed` },
      { x: [p.hours, p.hours], y: [0, p.wt_pct], color: "#8c959f", dash: [4, 4], label: `${fmt(p.hours)} h` }] }));
    const sw = p.swelling;
    const ax = ["x", "y", "z"];
    return `<div class="rgrid">
      <div class="box"><div class="bt">Diffusion and uptake</div>
        ${kv([["Effective diffusivity D_eff (x / y / z)", p.D_eff.map((v) => (v === null || !isFinite(v) ? "—" : fmt(v))).join(" / ") + " m²/s"],
              p.ratio ? ["D_eff / D_matrix", p.ratio.map((v) => (v === null || !isFinite(v) ? "—" : fmt(v))).join(" / ")] : null,
              ["Saturated uptake", `<b class="mono">${fmt(p.wt_pct)}</b> wt% (${fmt(p.c_sat_kg_m3)} kg/m³)`],
              ["Half saturation t₅₀", fmtT(p.t50_h)], ["95 % saturation", fmtT(p.t95_h)],
              [`Uptake after ${fmt(p.hours)} h`, `${fmt(p.wt_pct_at_hours)} wt% (${fmt(100 * p.fraction_at_hours)} % of saturation)`]])}
        ${Object.keys(p.refs || {}).length ? `<div class="bt" style="margin-top:8px">Reference</div>${kv(Object.entries(p.refs).map(([k, v]) => [esc(k), fmt(v)]))}` : ""}
        <p class="hint">Water moves by the gradient of its activity c/c_sat, which is continuous across an interface where the materials take up different amounts; the solve carries the permeability D·c_sat and D_eff = P_eff / ⟨c_sat⟩. Fillers that take up nothing are impermeable obstacles.</p></div>
      <div class="box"><div class="bt">Uptake of the part <span class="hint">Crank, plate of ${fmt(p.thickness_mm)} mm</span><div class="grow"></div>${viewBtn("moist", "Activity and flux")}</div>${canvas("moistCurve", 280)}</div>
      ${sw ? `<div class="box"><div class="bt">Hygroscopic swelling at saturation</div>
        ${kv([["Swelling strain (x / y / z)", sw.strain.slice(0, 3).map((v) => fmt(1e3 * v)).join(" / ") + " ‰"],
              ["Volumetric mean", `<b class="mono">${fmt(1e3 * sw.strain_vol)}</b> ‰`],
              sw.cme_eff ? ["Effective CME (x / y / z)", sw.cme_eff.map(fmt).join(" / ") + " per mass fraction"] : null,
              p.equivalent_dT ? ["Same strain as a temperature rise of", `${fmt(p.equivalent_dT)} K`] : null])}
        <p class="hint">Every material swells by its CME times its own moisture mass fraction at saturation; the RVE gives what the composite does with stiff, dry fillers holding the resin back.${sw.reused_stiffness ? " The stiffness of the elastic solve was reused: one extra load case." : ""}</p></div>` : ""}
      <div class="box"><div class="bt">Solver record</div>${tbl(["Direction", "Iterations", "Residual", "Converged", "Time"], (p.stats || []).map((s) => [s.direction, s.iterations, fmt(s.residual), s.converged ? pill("pass") : pill("fail"), secs(s.seconds)]))}</div>
    </div>`;
  }
  const poroNote = (o) => (o && o.open_porosity !== undefined && o.open_porosity !== null ? `<p class="hint">Open porosity ${fmt(100 * o.open_porosity)} % · closed porosity ${fmt(100 * o.closed_porosity)} %. Flow and diffusion use the open porosity only.</p>` : "");
  function viscosityOptions() {
    const v = ((state.form.options || {}).viscosity) || {};
    const t = ((v.model || {}).type) || "newtonian";
    const mrow = {
      newtonian: num("options.viscosity.model.mu", "Resin viscosity μ", "Pa·s"),
      power: `<div class="g2">${num("options.viscosity.model.K", "Consistency K", "Pa·sⁿ")}${num("options.viscosity.model.n", "Flow index n", "")}</div>`,
      carreau: `<div class="g2">${num("options.viscosity.model.mu0", "μ₀", "Pa·s")}${num("options.viscosity.model.mu_inf", "μ∞", "Pa·s")}${num("options.viscosity.model.lam", "Time constant λ", "s")}${num("options.viscosity.model.n", "Index n", "")}</div>`,
      cross: `<div class="g2">${num("options.viscosity.model.mu0", "μ₀", "Pa·s")}${num("options.viscosity.model.mu_inf", "μ∞", "Pa·s")}${num("options.viscosity.model.lam", "Time constant λ", "s")}${num("options.viscosity.model.n", "Index n", "")}</div>`,
    }[t];
    return `<div class="hint">The matrix is taken as the uncured liquid resin at the process temperature and the fillers as rigid particles. The relative viscosity μr = μ/μ<sub>resin</sub> does not depend on the resin's viscosity; the absolute values and the flow curve use the resin model below.</div>
      <label class="f">Resin rheology</label><select data-k="options.viscosity.model.type"><option value="newtonian">Newtonian</option><option value="power">Power law</option><option value="carreau">Carreau</option><option value="cross">Cross</option></select>
      ${mrow}${num("options.viscosity.yield_Pa", "Resin yield stress", "Pa")}
      <div class="g3">${num("options.viscosity.gd_min", "Shear rate from", "1/s")}${num("options.viscosity.gd_max", "to", "1/s")}${num("options.viscosity.gd_ref", "Reference shear rate", "1/s")}</div>
      <label class="f">Maximum packing fraction φ<sub>m</sub></label><select data-k="options.viscosity.phi_m_mode"><option value="auto">Automatic: Farr–Groot for spheres, jammed packing otherwise (default)</option><option value="farr_groot">Farr–Groot random close packing (spheres)</option><option value="jamming">Jammed packing of these particles (simulated)</option><option value="manual">Entered</option></select>
      ${v.phi_m_mode === "manual" ? num("options.viscosity.phi_m", "φm", "") : `<label class="f">Particle friction (for the Krieger–Dougherty φm; the particle dynamics has its own friction coefficient below)</label><select data-k="options.viscosity.friction"><option value="none">Frictionless or lubricated: φm = random close packing (default)</option><option value="frictional">Frictional: φm × 0.585/0.64 (Boyer et al. 2011)</option></select>`}
      <div class="hint">Farr–Groot maps the sphere size distribution (several fillers, log-normal spreads, coatings included) onto rods on a line; it reproduced 3D packings of bidisperse spheres to within 0.01 up to a 1:10 size ratio, and gives 0.6435 for equal spheres. Other shapes are packed by the structure generator itself until they jam. Frictional particles jam in shear earlier; the result shows the other case as a range.</div>
      <label class="chk"><span class="switch"><input type="checkbox" data-k="options.viscosity.dilute_rve"><span></span></span> Intrinsic viscosity of non-spherical fillers from a dilute RVE</label>
      <div class="subh">Particle dynamics</div>
      <label class="chk"><span class="switch"><input type="checkbox" data-k="options.viscosity.dem.on"><span></span></span> Shear the fillers as moving particles (on by default)</label>
      <label class="chk"><span class="switch"><input type="checkbox" data-k="options.viscosity.dem.from_structure"><span></span></span> Start from the structure's own particles where they are - a structure from an image or a particle list (on by default)</label>
      <div class="hint">An image's particles (touching ones separated) or a list's spheres start where the structure has them, as spheres of their volume-equivalent sizes in its box, instead of a packing of the same sizes made anew. The structure is one periodic cell: where it holds fewer particles than the number below, the cell is repeated (2 × 2 × 2 and up, at most 4 × 4 × 4) - the same arrangement with more particles, which narrows the scatter. A box that is not cubic, a film or fewer than 40 particles pack anew. A generated structure's spheres always pack anew (validated against Krieger–Dougherty); its other shapes start from the RVE.</div>
      <div class="g3">${num("options.viscosity.dem.n", "Particles", "", "1")}${num("options.viscosity.dem.strain", "Sheared strain", "")}${num("options.viscosity.dem.mu_f", "Friction coefficient", "")}</div>
      <div class="hint">More particles narrow the scatter between runs (about 2.5 / √(particles × strain): 6 % at 500 and a strain of 5, 0.6 % at 50 000) and are needed for blends of very different sizes. The neighbour search grows with the count, not its square: the time per step grows in proportion, and the memory is about 2 GB per 100 000 particles, on the GPU or in RAM. Hundreds of thousands are for an NVIDIA GPU; a laptop CPU took 2.3 s per step at 128 000.</div>
      <div class="g3">${num("options.viscosity.dem.roughness_nm", "Surface roughness", "nm")}${num("options.viscosity.dem.hmin_nm", "Closest approach", "nm")}${num("options.viscosity.dem.hamaker_J", "Hamaker constant (empty: auto)", "J")}</div>
      <div class="g2">${num("options.viscosity.dem.bound_nm", "Bound resin layer", "nm")}${num("options.viscosity.dem.adhesion_mJ_m2", "Work of adhesion", "mJ/m²")}</div>
      <div class="hint">Surface chemistry that bulk data cannot give: a resin layer that moves with the particle (adsorbed resin, coupling agent) adds (1 + b/a)³ to the filler volume, and adhesion of touching surfaces (hydrogen bonding of untreated silica) pulls them together with 2πW·R*. Both weigh most on a fine filler. Leave them at 0, or fit them to one measured viscosity and predict other sizes and loadings.</div>
      <div class="g2">${num("options.viscosity.dem.rates", "Further shear rates (flow curve)", "", "1")}<div></div></div>
      <div class="hint">The attraction weighs against the viscous force as 1/(μγ̇): with van der Waals or adhesion a compound flows more easily the faster it is sheared. The particles are sheared again at this many rates, log-spaced over the flow curve's range, and the curve follows them (0: only the reference rate; skipped where the attraction is negligible).</div>
      <label class="f">Computed on</label><select data-k="options.viscosity.dem.backend"><option value="auto">Automatic: the NVIDIA GPU (CUDA) first, all CPU cores when there is none or a GPU run fails</option><option value="cuda">NVIDIA GPU (CUDA), the CPU if it fails</option><option value="cpu">CPU only</option></select>
      <div class="hint">Every filler particle moves, turns and collides in the sheared resin: lubrication between close surfaces, contacts with friction, and the van der Waals attraction of the filler across the resin (Hamaker constant from the refractive indices of the library, or entered). Roughness and the closest approach are lengths, so a fine filler meets them at a larger share of its size than a coarse one — this is where the particle-size effect comes from. Friction 0 gives the frictionless Krieger–Dougherty curve (11.8 against 11.4 at 50 vol%). The measured law of non-Brownian spheres (Boyer et al. 2011, eq. 8: 7.39 / 31.9 / 145 at 40 / 50 / 55 vol%) is followed by no single friction coefficient: 0.25 (default) gives 6.1 / 22.9 / 104, 0.5 gives 6.4 / 30.3 / 409 - fit it to a measured viscosity where there is one (guide 13.3, B.7). It is the best estimate above about 35 vol% or where particles touch.</div>
      <label class="chk"><span class="switch"><input type="checkbox" data-k="options.viscosity.rve_with_dem"><span></span></span> Also solve the resin flow on the RVE where the particle dynamics gives the answer</label>
      <div class="hint">Off (default): for particles above 35 vol%, or touching, the particle dynamics gives the viscosity and the voxel flow solve is skipped — it cannot resolve the resin films between such particles, and its value would not be used; with viscosity as the only analysis no voxel RVE is generated at all. On: it is solved for its 3D resin flow (local shear rate, streamlines), at the same time as the particle dynamics when there is an NVIDIA GPU; without a GPU, one after the other.</div>
      <div class="subh">Capillary underfill (parallel plates)</div>
      <div class="g2">${num("options.viscosity.underfill.gap_um", "Gap", "µm")}${num("options.viscosity.underfill.length_mm", "Flow length", "mm")}${num("options.viscosity.underfill.gamma_mN_m", "Surface tension", "mN/m")}${num("options.viscosity.underfill.theta_deg", "Contact angle", "°")}</div>
      <div class="subh">Filler settling</div>
      <div class="g2">${num("options.viscosity.density_resin", "Resin density", "kg/m³")}${num("options.viscosity.settle_min", "Time before gelation", "min")}</div>
      <div class="hint">The RVE flow solve is reliable while every particle stays surrounded by resin on the grid (up to about 35 vol%); above that the particle dynamics carries the result (spheres, and rigid clumps of spheres for other shapes).</div>`;
  }
  function secVisc(p) {
    const fmtT = (s) => !isFinite(s) ? "—" : s < 60 ? `${fmt(s)} s` : s < 3600 ? `${fmt(s / 60)} min` : `${fmt(s / 3600)} h`;
    const c = p.curve;
    draws.push(() => CH.line($("#viscCurve"), { ylog: true, xlabel: "Filler volume fraction φ", ylabel: "Relative viscosity μr", series: [
      { x: c.phi, y: c.kd, color: "#0b62c4", width: 2.4, label: `Krieger–Dougherty (φm ${fmt(p.phi_m)}, [η] ${fmt(p.eta)})` },
      ...(c.kd_alt ? [{ x: c.phi, y: c.kd_alt, color: "#0b62c4", dash: [2, 3], label: `Krieger–Dougherty, ${p.friction ? "frictionless" : "frictional"} (φm ${fmt(p.phi_m_alt)})` }] : []),
      { x: c.phi, y: c.mp, color: "#8250df", dash: [6, 4], label: "Maron–Pierce" },
      { x: c.phi, y: c.batchelor, color: "#1a7f37", dash: [3, 3], label: "Batchelor" },
      { x: c.phi, y: c.hs, color: "#57606a", dash: [2, 3], label: "Hashin–Shtrikman lower bound" },
      ...(p.mu_r_rve != null ? [{ x: [p.phi], y: [p.mu_r_rve], color: "#d1242f", marker: true, width: 0, label: "RVE flow solve" }] : []),
      ...(p.dem && !p.dem.error ? [{ x: [p.phi], y: [p.dem.mu_r], color: "#bf8700", marker: true, width: 0, label: "Particle dynamics" }] : [])] }));
    const dm = p.dem;
    if (dm && !dm.error) draws.push(() => CH.line($("#viscDem"), { xlabel: "Sheared strain", ylabel: "Relative viscosity μr", series: [
      { x: dm.strain, y: dm.eta, color: "#bf8700", width: 1.8, label: "Instantaneous" },
      { x: [dm.settle ?? 1, dm.strain[dm.strain.length - 1]], y: [dm.mu_r, dm.mu_r], color: "#0b62c4", dash: [6, 4], width: 1.6, label: `Mean from strain ${fmt(dm.settle ?? 1)}` }] }));
    if (dm && !dm.error && dm.anim) draws.push(async () => {
      // the solver's own sheared box, played in a small 3D view
      try {
        if (state.demPlayer) { state.demPlayer.stop(); state.demPlayer = null; }
        const id = state.resultJob, host = $("#demPlayer");
        if (!id || !host || !window.DemPlayer) return;
        const m = await (await fetch(`/api/jobs/${id}/view/meta.json`, { cache: "no-store" })).json();
        if (m.dem) state.demPlayer = await window.DemPlayer(host, id, m.dem, m.built, state.result && state.result.name);
      } catch (e) { console.warn("particle dynamics player", e); }
    });
    const demBox = !dm ? "" : dm.error ? `<div class="box" style="grid-column:1/-1"><div class="bt">Particle dynamics</div><p class="hint">Not run: ${esc(dm.error)}</p></div>`
      : `<div class="box" style="grid-column:1/-1"><div class="bt">Particle dynamics <span class="hint">${dm.rigid ? `${dm.n} particles (${dm.spheres} spheres in rigid clumps)` : `${dm.n} spheres`} moving, turning and colliding in the resin sheared at ${fmt(dm.gd)} 1/s · ${dm.backend === "cuda" ? "NVIDIA GPU" : dm.gpu_fallback ? "CPU (the GPU run failed)" : "CPU"} · ${secs(dm.seconds)}</span></div>
        <div class="rgrid"><div>${canvas("viscDem", 230)}</div><div>
        ${kv([["Relative viscosity", `<b class="mono">${fmt(dm.mu_r)}</b> ± ${fmt(dm.se)} <span class="hint">mean after a strain of 1; ± with the scatter between packings</span>`],
              ["From lubrication / contacts", `${fmt(dm.eta_lub)} / ${fmt(dm.eta_contact)} <span class="hint">plus 1 + [η]φ (resin and each particle's own stresslet, [η] ${fmt(dm.intrinsic || 2.5)}${dm.intrinsic_basis ? `, ${esc(dm.intrinsic_basis)}` : ""})</span>`],
              dm.rigid ? ["Shapes", dm.rigid.filter((b) => b.shape !== "sphere").map((b) => `${esc(b.phase)}: ${b.count} ${esc(b.shape)} particles of ${b.spheres} spheres <span class="hint">rigid multi-sphere particles</span>`).join("<br>")] : null,
              ["Contacts per particle", fmt(dm.contacts_per_particle)],
              ["Particles", dm.counts.map((c, i) => `${c} × ${fmt(dm.d_um[i])} µm`).join(" + ") + ` <span class="hint">box ${fmt(dm.box_um)} µm</span>`],
              dm.from_structure ? ["Start", `the structure's own particles where they are${dm.from_structure.repeat > 1 ? `, its cell repeated ${dm.from_structure.repeat} × ${dm.from_structure.repeat} × ${dm.from_structure.repeat}` : ""} <span class="hint">${dm.from_structure.n} spheres of their volume-equivalent sizes in a ${fmt(dm.from_structure.box_um)} µm box; no packing of its own</span>`] : null,
              ["Friction · roughness · closest approach", `${fmt(dm.mu_f)} · ${fmt(dm.roughness_nm)} nm · ${fmt(dm.hmin_nm)} nm`],
              ["Bound layer · adhesion", `${fmt(dm.bound_nm)} nm · ${fmt(dm.adhesion_mJ_m2)} mJ/m²${dm.bound_nm ? ` <span class="hint">effective φ ${fmt(dm.phi_effective)}</span>` : ""}`],
              ["Hamaker constant", dm.hamaker.map((h) => `${esc(h.phase)} ${fmt(h.J)} J <span class="hint">${esc(h.basis)}</span>`).join("<br>")]])}
        </div></div>
        ${dm.anim ? `<div class="bt" style="margin-top:10px">The sheared particles <span class="hint">${dm.from_structure ? "the structure's own box and particles, sheared" : "the solver's own box (not the RVE above)"}, the top moving +x and the bottom −x; drag to turn it</span></div><div id="demPlayer"></div>` : ""}
        <p class="hint">The fillers are not held: each one moves and turns with the resin, the films between close surfaces resist squeezing and sliding (lubrication), touching surfaces push and rub (friction), and the van der Waals attraction pulls them together. Roughness, the closest approach and the attraction carry lengths of their own, so the same loading of a finer filler comes out stiffer. Above about 35 vol%, or where the particles of the RVE touch, this is the best estimate.</p></div>`;
    const f = p.flow;
    draws.push(() => CH.line($("#viscFlow"), { xlog: true, ylog: true, xlabel: "Shear rate (1/s)", ylabel: "Viscosity (Pa·s)", series: [
      { x: f.gd, y: f.mu_compound, color: "#d1242f", width: 2.4, label: "Compound" },
      { x: f.gd, y: f.mu_resin, color: "#0b62c4", dash: [6, 4], label: "Resin" },
      ...(f.dem_points ? [{ x: f.dem_points.gd, y: f.dem_points.mu, color: "#bf8700", marker: true, width: 0, label: "Particle dynamics" }] : [])] }));
    const uf = p.underfill;
    draws.push(() => setupUfAnim(p));
    const refs = Object.entries(p.refs).map(([k, v]) => [esc(k), fmt(v)]);
    return `<div class="rgrid">
      <div class="box"><div class="bt">Relative viscosity <span class="hint">μ / μ<sub>resin</sub>, φ = ${fmt(100 * p.phi)} vol% filler${p.bubbles ? ` · ${fmt(100 * p.bubbles)} vol% bubbles` : ""}</span></div>
        ${kv([["Best estimate", `<b class="mono">${fmt(p.mu_r)}</b> <span class="hint">${esc(p.basis)}</span>`],
              p.rve_skipped ? ["RVE flow solve", `<span class="hint">not run (not needed here)</span>`]
                : ["RVE flow solve (isotropic mean)", fmt(p.mu_r_rve) + (p.ci95 ? ` ± ${fmt(p.ci95)}` : "")],
              p.dem && !p.dem.error ? ["Particle dynamics", `${fmt(p.dem.mu_r)} ± ${fmt(p.dem.se)}`] : null,
              p.shear ? ["Shear yz / xz / xy", ["yz", "xz", "xy"].map((k) => fmt(p.shear[k])).join(" / ")] : null,
              p.shear ? ["Extension (η<sub>E</sub> / 3μ)", fmt(p.extension)] : null,
              ["Maximum packing fraction φm", `${fmt(p.phi_m)} <span class="hint">${esc(p.phi_m_basis || "")}${p.jamming ? ` · ${p.jamming.n_particles} particles` : ""}${p.friction ? ` · frictional (random close packing ${fmt(p.phi_m_rcp)} × 0.914)` : ""}</span>`],
              p.farr_groot != null && !/Farr/.test(p.phi_m_basis || "") ? ["Farr–Groot random close packing", fmt(p.farr_groot)] : null,
              p.desmond_weeks ? ["Desmond–Weeks φ<sub>RCP</sub>", `${fmt(p.desmond_weeks.phi)} <span class="hint">δ ${fmt(p.desmond_weeks.delta)}, skewness ${fmt(p.desmond_weeks.skewness)}${p.desmond_weeks.in_range ? "" : " · outside its fitted range δ ≤ 0.4"}</span>`] : null,
              p.kd_alt != null ? [`Krieger–Dougherty, ${p.friction ? "frictionless" : "frictional"} particles`, `${fmt(p.kd_alt)} <span class="hint">φm ${fmt(p.phi_m_alt)}</span>`] : null,
              ["Intrinsic viscosity [η]", `${fmt(p.eta)} <span class="hint">${esc(p.eta_basis)}</span>`],
              p.kd_phi_m_fit ? ["φm that puts Krieger–Dougherty through the RVE value", fmt(p.kd_phi_m_fit)] : null])}
        <div class="bt" style="margin-top:8px">Closed forms at this φ</div>${kv(refs)}</div>
      <div class="box"><div class="bt">Relative viscosity against filler loading</div>${canvas("viscCurve", 300)}</div>
      ${demBox}
      ${p.from_image ? `<div class="box" style="grid-column:1/-1"><div class="bt">Particles found in the image <span class="hint">touching particles separated by a periodic watershed of the distance to their surface</span></div>
        ${tbl(["Filler", "Particles", "vol%", "Mean d (µm)", "D10 / D50 / D90, by volume (µm)", "Circumscribed d (µm)"],
              Object.values(p.from_image).map((s) => [esc(s.name), s.n_particles, fmt(100 * s.vf), fmt(s.eqd_um_mean), s.eqd_um_d10_d50_d90_volume.map(fmt).join(" / "), fmt(s.circ_um_mean)]))}
        <p class="hint">The particle dynamics, the maximum packing fraction, the closed forms and the settling take these particles as spheres with their volume-equivalent diameters (the measured number distribution), at the image's content; the particle dynamics packs them anew in its own box. Their shapes are not kept there: an elongated or flaky filler shears like spheres of its volume. The RVE flow solve, when it runs, takes the image itself.</p></div>` : ""}
      <div class="box"><div class="bt">Flow curve <span class="hint">resin ${esc(f.model.type)}${f.yield_Pa ? `, yield stress ${fmt(f.yield_Pa)} Pa` : ""}; shear-rate amplification in the resin ${fmt(f.amplification)}</span></div>${canvas("viscFlow", 280)}
        ${kv([[`Compound at ${fmt(p.gd_ref)} 1/s`, `<b class="mono">${fmt(p.mu_compound_ref)}</b> Pa·s`], [`Resin at ${fmt(p.gd_ref)} 1/s`, `${fmt(p.mu_resin_ref)} Pa·s`]])}
        ${f.dem_rates ? `<div class="hint">The compound follows the particle dynamics at ${f.dem_rates.gd.length} shear rates (dots; relative viscosity ${f.dem_rates.mu_r.map(fmt).join(" → ")} from ${fmt(f.dem_rates.gd[0])} to ${fmt(f.dem_rates.gd[f.dem_rates.gd.length - 1])} 1/s), linear in log-log between them.</div>` : (p.dem && p.dem.rate_note ? `<div class="hint">Particle dynamics: ${esc(p.dem.rate_note)}.</div>` : "")}</div>
      <div class="box"><div class="bt">Capillary underfill <span class="hint">parallel plates, gap ${fmt(uf.gap_um)} µm, flow length ${fmt(uf.length_mm)} mm, γ ${fmt(uf.gamma_mN_m)} mN/m, θ ${fmt(uf.theta_deg)}°</span></div>
        ${kv([["Filling time, compound", `<b class="mono">${fmtT(uf.t_compound_s)}</b>`], ["Filling time, resin alone", fmtT(uf.t_resin_s)]])}
        <div class="hint">Washburn's law t = 3μL² / (hγ cos θ) with the compound's viscosity at the reference shear rate; bumps, the dispensing pattern and curing during the flow are not included.</div></div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Flow front under the die <span class="hint">top view, the same gap for the resin alone and the compound; the front advances as x = L·√(t / t_fill)</span>
          <div class="grow"></div><button class="btn sm" id="ufPlay">${I("play")}Play</button><button class="btn sm" id="ufGif" title="Save the filling as an animated GIF">${I("download")}GIF</button></div>
        ${canvas("ufAnim", 230)}
        <div class="row gap" style="align-items:center;margin-top:4px"><input type="range" id="ufTime" min="0" max="1000" value="0" style="flex:1"><span class="mono" id="ufRead" style="min-width:330px;text-align:right"></span></div>
        <div class="hint">The dots are the bumps (schematic). The compound's front starts as fast as it can and slows as the wetted length grows; the resin alone fills ${fmt(uf.t_compound_s / uf.t_resin_s)}× faster.</div></div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Resin flow inside the RVE <span class="hint">simple shear in the xy plane at the reference shear rate</span><div class="grow"></div>
          ${p.rve_skipped ? "" : viewBtn("visc_gd", "Local shear rate") + linesBtn("visc_v", "Animated resin flow")}</div>
        ${p.rve_skipped ? `<p class="hint">Not computed in this run: ${esc(p.rve_skipped)}. Switch on <span class="ui">Also solve the resin flow on the RVE</span> in the viscosity options to see the resin flow — on a PC with an NVIDIA GPU it runs at the same time as the particle dynamics.</p>` : ""}
        <p class="hint" ${p.rve_skipped ? 'style="display:none"' : ""}>The animated view moves tracers along the resin streamlines at the local speed: the layers slide past each other, the resin swerves around the fillers and hurries through the narrow gaps between them — the places where the local shear rate, and so the extra dissipation that makes the compound viscous, is highest.</p></div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Filler settling before gelation <span class="hint">${fmt(p.settle_min)} min, Stokes velocity × hindered settling (1 − φ)^4.65</span></div>
        ${tbl(["Filler", "Diameter (µm)", "Density (g/cm³)", "Velocity (µm/min)", "Distance (µm)"], p.settling.map((s) => [esc(s.name), fmt(s.d_um), fmt(s.rho), fmt(s.v_m_s * 6e7), fmt(s.distance_m * 1e6)]))}</div>
      ${Object.keys(p.stats || {}).length ? `<div class="box" style="grid-column:1/-1"><div class="bt">Solver record</div>${tbl(["Load", "Iterations", "Residual", "Converged", "Time"], Object.entries(p.stats).map(([k, s]) => [k, s.iterations, fmt(s.residual), s.converged ? "yes" : "no", secs(s.seconds)]))}</div>` : ""}
    </div>`;
  }
  /* Underfill flow front: two lanes under the same die, the resin alone and
     the compound, each front at x = L sqrt(t / t_fill) (Washburn). Played over
     eight seconds from 0 to the compound's filling time, or scrubbed with the
     slider. */
  let ufAnimState = null;
  function setupUfAnim(p) {
    const cv = $("#ufAnim"), sl = $("#ufTime"), rd = $("#ufRead"), btn = $("#ufPlay");
    if (!cv || !sl) return;
    if (ufAnimState && ufAnimState.raf) cancelAnimationFrame(ufAnimState.raf);
    const uf = p.underfill, tR = uf.t_resin_s, tC = uf.t_compound_s, tEnd = 1.05 * Math.max(tR, tC);
    const fmtT = (s) => s < 60 ? `${s.toFixed(0)} s` : s < 3600 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(2)} h`;
    const st = ufAnimState = { raf: null, playing: false, t: 0 };
    const draw = () => {
      const dpr = window.devicePixelRatio || 1, w = cv.clientWidth || 600, h = cv.clientHeight || 230;
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
      const g = cv.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, h);
      g.font = '11px "Segoe UI", system-ui, sans-serif';
      const L0 = 118, R0 = 14, laneH = (h - 46) / 2, W = w - L0 - R0;
      const lanes = [["Resin alone", tR, "#0b62c4", "rgba(11,98,196,0.16)"], ["Compound", tC, "#d1242f", "rgba(209,36,47,0.16)"]];
      lanes.forEach(([name, tf, col, fill], k) => {
        const y0 = 14 + k * (laneH + 14);
        const x = Math.min(1, Math.sqrt(st.t / tf));
        g.fillStyle = "#f6f8fa"; g.fillRect(L0, y0, W, laneH);
        g.fillStyle = fill; g.fillRect(L0, y0, W * x, laneH);
        // bumps: a staggered array, schematic
        g.fillStyle = "#afb8c1";
        const nb = 22, pitch = W / nb;
        for (let i = 0; i < nb; i++) for (let j = 0; j < 4; j++) {
          const bx = L0 + (i + 0.5 + (j % 2) * 0.5) * pitch, by = y0 + (j + 0.5) * laneH / 4;
          if (bx < L0 + W) { g.beginPath(); g.arc(bx, by, Math.min(pitch, laneH / 4) * 0.22, 0, 2 * Math.PI); g.fill(); }
        }
        g.strokeStyle = col; g.lineWidth = 2.4; g.beginPath();
        // a slightly wavy front: the bumps hold it back where it meets them
        for (let yy = 0; yy <= laneH; yy += 2) {
          const xf = L0 + W * x - (x > 0 && x < 1 ? 3 * Math.abs(Math.sin(yy / laneH * 4 * Math.PI)) : 0);
          if (yy === 0) g.moveTo(xf, y0 + yy); else g.lineTo(xf, y0 + yy);
        }
        g.stroke();
        g.strokeStyle = "#d0d7de"; g.lineWidth = 1; g.strokeRect(L0 + 0.5, y0 + 0.5, W - 1, laneH - 1);
        g.fillStyle = "#1f2328"; g.textAlign = "right";
        g.fillText(name, L0 - 8, y0 + laneH / 2 - 2);
        g.fillStyle = "#57606a";
        g.fillText(x >= 1 ? `filled at ${fmtT(tf)}` : `${(x * uf.length_mm).toFixed(1)} mm`, L0 - 8, y0 + laneH / 2 + 13);
      });
      g.fillStyle = "#57606a"; g.textAlign = "left";
      g.fillText("dispensed edge", L0, h - 8);
      g.textAlign = "right"; g.fillText(`far edge, ${fmt(uf.length_mm)} mm`, L0 + W, h - 8);
      const xr = Math.min(1, Math.sqrt(st.t / tR)), xc = Math.min(1, Math.sqrt(st.t / tC));
      rd.textContent = `t = ${fmtT(st.t)} · resin ${(xr * uf.length_mm).toFixed(1)} mm · compound ${(xc * uf.length_mm).toFixed(1)} mm`;
    };
    const setT = (t) => { st.t = Math.max(0, Math.min(tEnd, t)); sl.value = Math.round(1000 * st.t / tEnd); draw(); };
    sl.oninput = () => { st.playing = false; btn.innerHTML = `${I("play")}Play`; setT(tEnd * sl.value / 1000); };
    btn.onclick = () => {
      st.playing = !st.playing;
      btn.innerHTML = st.playing ? `${I("stop")}Pause` : `${I("play")}Play`;
      if (st.playing) {
        if (st.t >= tEnd) st.t = 0;
        let last = performance.now();
        const step = (now) => {
          if (!st.playing || ufAnimState !== st || !document.body.contains(cv)) return;
          setT(st.t + (now - last) / 8000 * tEnd);
          last = now;
          if (st.t >= tEnd) { st.playing = false; btn.innerHTML = `${I("play")}Play`; return; }
          st.raf = requestAnimationFrame(step);
        };
        st.raf = requestAnimationFrame(step);
      }
    };
    const gb = $("#ufGif");
    if (gb) gb.onclick = async () => {
      if (!window.GifRec) return;
      st.playing = false; btn.innerHTML = `${I("play")}Play`;
      const keep = st.t, n = 60;
      gb.disabled = true;
      try {
        await window.GifRec.record({ count: n + 1, delay: 90, maxWidth: 900, top: 22,
          filename: `${(state.result ? state.result.name : "underfill").replace(/[^\w.-]+/g, "_")}_underfill.gif`,
          frame: async (k) => { setT(tEnd * k / n); return cv; },
          overlay: (g, w) => { g.font = "13px system-ui, sans-serif"; g.fillStyle = "#1f2328"; g.textAlign = "left"; g.fillText(`Capillary underfill · ${rd.textContent}`, 10, 16); },
          onProgress: (i, m) => { gb.textContent = `${Math.round(100 * i / m)} %`; } });
      } catch (e) { console.warn("GIF", e); }
      finally { gb.disabled = false; gb.innerHTML = `${I("download")}GIF`; setT(keep); }
    };
    setT(0.35 * tR);
  }
  function secPerm(p) {
    const fl = Object.values(p.stats || {}).map((s) => s.field_lines).find(Boolean);
    return `<div class="rgrid"><div class="box"><div class="bt">Permeability tensor (diagonal)<div class="grow"></div>${viewBtn("perm", "Velocity field")}${fl && fl.published ? linesBtn("perm_", "Streamlines") : ""}</div>
        ${tbl(["Component", "m²", "darcy", "Connected"], ["x", "y", "z"].map((a, i) => [`${a}${a}`, fmt(p.diag[i]), fmt(p.darcy[i]), p.percolation[i] ? "●" : "○"]))}${poroNote(p)}</div>
      <div class="box"><div class="bt">Derived quantities</div>${kv([["Static flow resistivity (gas viscosity)", withUnit(p.flow_resistivity_Pa_s_m2, "Pa·s/m²")], ["Kozeny–Carman constant φ³/(K·S_v²)", fmt(p.kozeny_constant)],
        ["Hydraulic tortuosity ⟨|u|⟩ / ⟨u∥⟩", fmt(p.hydraulic_tortuosity)], ["Open-pore specific surface S_v", withUnit(p.specific_surface_open_1pm, "1/m")],
        ["Forchheimer coefficient β", withUnit(p.forchheimer_beta_1_m, "1/m")], ["Velocity at which inertia adds 10 %", withUnit(p.non_darcy_velocity_m_s, "m/s")],
        ["Klinkenberg slip factor b", withUnit(p.klinkenberg_b_Pa, "Pa")], ["Apparent gas permeability (1 atm)", withUnit(p.apparent_gas_permeability_m2, "m²")],
        ...lineRows(fl)])}
        ${p.forchheimer_beta_1_m ? '<p class="hint">Darcy\'s law is linear in the velocity; the Forchheimer coefficient (Ergun correlation on the computed K) says where that stops holding. The Klinkenberg factor is the gas-slip correction for the same pore size, so a gas measurement reads higher than the intrinsic permeability. Both are correlations on top of the solve, not separate solves.</p>' : ""}
        ${tbl(["Direction", "Iterations", "Converged", "Time"], Object.entries(p.stats || {}).map(([d, s]) => [d, s.iterations ?? "—", s.converged === null || s.converged === undefined ? "—" : s.converged ? pill("pass") : pill("fail"), `${fmt(s.seconds)} s`]))}</div></div>`;
  }
  function secFiltration(p) {
    if (p.error) return `<div class="box"><div class="errs">${esc(p.error)}</div></div>`;
    const rows = p.by_size || [];
    const hasQ = rows.some((r) => r.quality_factor_1_Pa);
    draws.push(() => CH.line($("#filtE"), { xlog: true, xlabel: "Particle diameter (µm)", ylabel: "Single-pass efficiency (%)", ymin: 0, ymax: 100,
      series: [{ x: rows.map((r) => r.diameter_um), y: rows.map((r) => 100 * r.efficiency), color: "#0a8fa8", width: 2.8, marker: true, label: "Efficiency" }] }));
    const qr = rows.filter((r) => r.quality_factor_1_Pa);
    if (hasQ) draws.push(() => CH.line($("#filtQ"), { xlog: true, xlabel: "Particle diameter (µm)", ylabel: "Quality factor (1/Pa)", ymin: 0,
      series: [{ x: qr.map((r) => r.diameter_um), y: qr.map((r) => r.quality_factor_1_Pa), color: "#8250df", width: 2.4, marker: true, label: "−ln(P) / Δp" }] }));
    const tiles = [["Most penetrating size", p.mpps_um, "µm"], ["Efficiency at that size", 100 * (p.mpps_efficiency || 0), "%"],
      ["Pressure drop", p.pressure_drop_Pa, "Pa"], ["Face velocity", p.face_velocity_m_s, "m/s"]];
    const old = rows.length && !rows.some((r) => "efficiency_se" in r)
      ? `<div class="note warn">This run was solved before MPSim 5.19.0. The air velocity was read half a voxel beside each particle, and particles too small to touch the solid were caught by it: the efficiencies are too high. Run it again.</div>` : "";
    return `${old}<div class="big">${tiles.map(([l, v, un]) => `<div class="tile"><div class="l">${l}</div><div class="v">${fmt(v)} <span style="font-size:12px;color:var(--muted)">${un}</span></div></div>`).join("")}</div>
      <div class="rgrid"><div class="box"><div class="bt">Efficiency against particle size<div class="grow"></div>${viewBtn(p.mpps_path_key || "path_filt_", "Show the particle tracks")}</div>${canvas("filtE", 300)}
        <p class="hint">The smallest particles are caught by Brownian motion and the largest by interception and impaction, so the efficiency passes through a minimum — the most penetrating particle size, which is what a filter is specified by.</p></div>
      ${hasQ ? `<div class="box"><div class="bt">Quality factor</div>${canvas("filtQ", 300)}<p class="hint">−ln(penetration) divided by the pressure drop: the efficiency weighed against the energy it costs. The pressure drop follows from the computed permeability. Where none of the particles passed, only a lower bound is known (≥ in the table).</p></div>` : ""}
      <div class="box" style="grid-column:1/-1"><div class="bt">Per particle size <span class="hint">${p.n_particles} particles per size · ${fmt(p.thickness_um)} µm thick · ${esc(p.direction)} direction · mean free path ${fmt(p.mean_free_path_nm)} nm</span></div>
        ${tbl(["Diameter (µm)", "Efficiency", "Penetration", "Captured", "Back out", "Stokes no.", "Péclet no.", "Quality (1/Pa)"],
          rows.map((r) => [String(Number(r.diameter_um.toPrecision(3))), fmt(100 * r.efficiency) + (r.efficiency_se ? ` ± ${(100 * r.efficiency_se).toFixed(1)}` : "") + " %", fmt(100 * r.penetration) + " %",
            `${r.captured} of ${r.captured + r.passed}`, String(r.returned_to_inlet ?? 0),
            fmt(r.stokes_number), fmt(r.peclet), r.quality_factor_min_1_Pa ? "≥ " + fmt(r.quality_factor_min_1_Pa) : fmt(r.quality_factor_1_Pa)]))}
        <p class="hint">The efficiency is the share of the particles that were captured, with the standard error of that count (four times as many particles halve it). A particle that diffuses back to the inlet face is brought in again by the stream; one that the flow itself carries back out of the inlet has not passed the filter and is excluded.</p>
        <p class="hint">A Stokes number well below one means the particle follows the streamlines; a Péclet number well below one means Brownian motion dominates over convection. Electrostatic capture, rebound and loading as particles deposit are not modelled.</p></div></div>`;
  }
  function secTort(p) {
    const kn = p.knudsen;
    return `<div class="rgrid"><div class="box"><div class="bt">Tortuosity and effective diffusivity<div class="grow"></div>${viewBtn("tort", "Concentration field")}</div>
        ${tbl(["Direction", "τ", "D_eff/D₀", "Formation factor F"], Object.entries(p.by_direction).map(([d, v]) => [d, fmt(v.tortuosity), fmt(v.d_eff), fmt(v.formation_factor)]))}${poroNote(p)}
        ${kv([["Mean tortuosity factor", fmt(p.mean_tortuosity)], ["MacMullin number", fmt(p.macmullin_number)], ["Archie cementation exponent m", fmt(p.archie_exponent)]])}</div>
      ${kn ? `<div class="box"><div class="bt">Gas diffusion with Knudsen effects <span class="hint">${fmt(state.result.spec.options.temperature_K)} K</span></div>${kv([["Mean open-pore diameter", withUnit(kn.d_pore_um, "µm")], ["Mean free path", withUnit(kn.mean_free_path_nm, "nm")],
        ["Knudsen number", `${fmt(kn.knudsen_number)} (${esc(kn.regime)} regime)`], ["Knudsen diffusivity D_K", withUnit(kn.D_knudsen_m2_s, "m²/s")], ["Bosanquet pore diffusivity", withUnit(kn.D_bosanquet_m2_s, "m²/s")],
        ["Effective diffusivity, molecular", withUnit(kn.D_eff_molecular_m2_s, "m²/s")], ["Effective diffusivity, with Knudsen", withUnit(kn.D_eff_bosanquet_m2_s, "m²/s")]])}</div>` : ""}</div>`;
  }
  function secAcoustics(p) {
    if (p.error) return `<div class="box"><div class="errs">${esc(p.error)}</div></div>`;
    const sp = p.spectrum;
    draws.push(() => CH.line($("#acA"), { xlog: true, xlabel: "Frequency (Hz)", ylabel: "Absorption coefficient α", ymin: 0, ymax: 1, series: [{ x: sp.freq_hz, y: sp.alpha, color: "#bf3989", width: 2.8, label: `Hard-backed layer, ${fmt(p.thickness_mm)} mm` }] }));
    draws.push(() => CH.line($("#acZ"), { xlog: true, xlabel: "Frequency (Hz)", ylabel: "Z_s / ρ₀c₀", series: [{ x: sp.freq_hz, y: sp.z_real, color: "#0b62c4", label: "Real part" }, { x: sp.freq_hz, y: sp.z_imag, color: "#e36209", dash: [6, 4], label: "Imaginary part" }] }));
    return `<div class="big">${[["NRC", p.nrc, ""], ["Flow resistivity", p.flow_resistivity_Pa_s_m2, "Pa·s/m²"], ["Tortuosity α∞", p.tortuosity, ""], ["Viscous length Λ", p.viscous_length_um, "µm"], ["Thermal length Λ'", p.thermal_length_um, "µm"], ["Open porosity", p.porosity, ""]]
        .map(([l, v, un]) => `<div class="tile"><div class="l">${l}</div><div class="v">${fmt(v)} <span style="font-size:12px;color:var(--muted)">${un}</span></div></div>`).join("")}</div>
      <div class="rgrid"><div class="box"><div class="bt">Normal-incidence absorption</div>${canvas("acA", 300)}</div><div class="box"><div class="bt">Surface impedance</div>${canvas("acZ", 300)}</div>
      <div class="box"><div class="bt">Octave bands</div>${tbl(["Frequency", "α"], Object.entries(p.alpha_at || {}).map(([f, a]) => [`${f} Hz`, fmt(a)]))}<p class="hint">Johnson–Champoux–Allard model; all five parameters are computed from the RVE fields, none is fitted.</p></div></div>`;
  }
  function secRadiation(p) {
    if (p.error) return `<div class="box"><div class="errs">${esc(p.error)}</div></div>`;
    draws.push(() => CH.line($("#radK"), { xlabel: "Temperature (K)", ylabel: "k_rad (W/m·K)", ymin: 0, series: [{ x: p.k_rad_curve.T_K, y: p.k_rad_curve.k_W_mK, color: "#d15704", width: 2.6, label: "Rosseland radiative conductivity" }] }));
    if (p.free_path) draws.push(() => CH.hist($("#radF"), { x: p.free_path.length_um, y: p.free_path.probability, color: "#d4a72c", color2: "#ffe8a3", xlabel: "Ray free path (µm)", ylabel: "Probability", label: "Ray free-path distribution" }));
    return `<div class="rgrid"><div class="box"><div class="bt">Extinction coefficient</div>${kv([["β along x / y / z", p.beta_1pm.map(fmt).join(" / ") + " 1/m"], ["Mean β", withUnit(p.beta_mean_1pm, "1/m") + (p.beta_mean_se_1pm ? ` ± ${fmt(p.beta_mean_se_1pm)}` : "")],
        ...(p.mean_free_path_um ? [["Mean free path 1/β", withUnit(p.mean_free_path_um, "µm")], ["Standard error x / y / z (ray sources)", p.beta_se_1pm.map(fmt).join(" / ") + " 1/m"]] : []),
        ["Geometric reference S_v/(4φ)", withUnit(p.mean_chord_beta_1pm, "1/m")], [`Radiative conductivity at ${fmt(p.temperature_K)} K`, withUnit(p.k_rad_W_mK, "W/m·K")],
        ...(p.k_rad_axes_W_mK ? [["… along x / y / z", p.k_rad_axes_W_mK.map(fmt).join(" / ") + " W/m·K"]] : []),
        ...(p.k_total_W_mK ? [["Conduction alone (solved)", withUnit(p.k_conduction_W_mK, "W/m·K")],
                              ["Conduction + radiation", withUnit(p.k_total_W_mK, "W/m·K")],
                              ["Radiative share of the total", fmt(100 * p.radiation_share) + " %"]] : []),
        ["Rays", `${p.sources} sources × ${p.rays} rays`]])}
        ${p.mean_free_path_um ? `<p class="hint">Rays cast through the pore space to an opaque solid (PuMA's rays); β is the inverse of their mean length, along an axis 1 / (3⟨s·cos²⟩). The Rosseland conductivity is 16 n² σ_SB φ T³ / (3β): only the pores' share φ of a section lets radiation through.</p>`
          : `<div class="note warn">This run was solved before MPSim 5.19.0. Its β was fitted to the rays' lengths along each axis, which are projections, and is 2.3 to 2.6 times too large; the radiative conductivity is too small in a porous insulation. Run it again.</div>`}</div>
      <div class="box"><div class="bt">Radiative conductivity</div>${canvas("radK", 260)}</div>${p.free_path ? `<div class="box"><div class="bt">Free path of the rays</div>${canvas("radF", 260)}</div>` : ""}</div>`;
  }
  function secMorph(P) {
    let h = "";
    if (P.porosity) {
      const q = P.porosity;
      h += `<div class="big">${[["Total porosity", 100 * q.total, "%"], ["Open porosity", 100 * q.open, "%"], ["Closed porosity", 100 * q.closed, "%"]].map(([l, v, un]) => `<div class="tile"><div class="l">${l}</div><div class="v">${fmt(v)} <span style="font-size:12px;color:var(--muted)">${un}</span></div></div>`).join("")}
        <div class="tile"><div class="l">Connected along</div><div class="v">${["x", "y", "z"].map((a) => (q.connected_axes[a] ? a : "·")).join(" ")}</div></div></div>`;
    }
    const M = P.morphology || {};
    h += `<div class="rgrid">` + Object.entries(M).map(([k, m]) => {
      if (m.error) return `<div class="box"><div class="bt">${esc(m.name)}</div><div class="errs">${esc(m.error)}</div></div>`;
      const sd = m.size_distribution || {}, ch = m.chords || {}, tp = m.two_point || {};
      if (sd.diameter_um) draws.push(() => CH.hist($("#psd_" + k), { x: sd.diameter_um, y: sd.volume_fraction, xlabel: "Local thickness (µm)", ylabel: "Volume fraction", label: "Distribution", line: { y: sd.cdf, label: "Cumulative", color: "#e36209" } }));
      if (tp.r_um) draws.push(() => CH.line($("#tp_" + k), { xlabel: "Distance r (µm)", ylabel: "S₂(r)", series: [{ x: tp.r_um, y: tp.s2, color: "#8250df", label: "Two-point correlation" }] }));
      return `<div class="box"><div class="bt">${esc(m.name)}<div class="grow"></div>${viewBtn("lt_" + k, "Local thickness")}</div>
        ${kv([["Volume fraction", withUnit(100 * m.volume_fraction, "%")], ["D10 / D50 / D90 (local thickness)", `${fmt(sd.d10_um)} / ${fmt(sd.d50_um)} / ${fmt(sd.d90_um)} µm`], ["Specific surface area", withUnit(m.specific_surface_1pm, "1/m")],
          ["Mean intercept length x / y / z", m.mean_intercept_length_um ? m.mean_intercept_length_um.map(fmt).join(" / ") + " µm" : "—"], ["Mean chord length x / y / z", ["x", "y", "z"].map((a) => fmt(ch[a] && ch[a].mean_um)).join(" / ") + " µm"],
          ["Clusters (periodic) / largest share", `${m.clusters.n_clusters} / ${fmt(100 * m.clusters.largest_fraction)} %`], ["Connected x / y / z", ["x", "y", "z"].map((a) => (m.percolates[a] ? "●" : "○")).join(" ")], ["Correlation length", withUnit(tp.correlation_length_um, "µm")]])}
        ${sd.diameter_um ? canvas("psd_" + k, 220) : ""}${tp.r_um ? canvas("tp_" + k, 200) : ""}</div>`;
    }).join("");
    const pr = P.profiles;
    if (pr) {
      const labels = state.result.spec.labels;
      const rc = regionColors(labels.map((l) => ({ kind: l.kind, material_id: l.material_id, void: +((l.props || {}).E ?? 1) <= 0 })));
      draws.push(() => CH.line($("#profZ"), { xlabel: "z (µm)", ylabel: "Volume fraction", ymin: 0, series: labels.map((l, i) => ({ x: pr.position_um.z, y: pr.profiles.z[i], color: rc[i] === MATRIX_COLOR ? "#8c959f" : rc[i], label: l.name })) }));
      h += `<div class="box"><div class="bt">Volume fraction profile along z</div>${canvas("profZ", 240)}<p class="hint">Slice averages over the xy plane; a flat profile indicates a homogeneous structure.</p></div>`;
    }
    return h + "</div>";
  }
  function secPercolation(pc) {
    return `<div class="rgrid">` + Object.entries(pc).map(([gkey, g]) => {
      if (g.error) return `<div class="box"><div class="bt">${esc(g.name)}</div><div class="errs">${esc(g.error)}</div></div>`;
      const rows = Object.entries(g.by_direction).map(([d, v]) => [d, v.percolates ? "● spanning" : "○ blocked", fmt(v.geodesic_tortuosity),
        v.spanning_fraction ? fmt(100 * v.spanning_fraction) : "—", fmt(100 * v.dead_end_fraction), fmt(100 * v.isolated_fraction)]);
      const box = `<div class="box" style="grid-column:1/-1"><div class="bt">${esc(g.name)} <span class="hint">${g.connectivity}-connectivity</span><div class="grow"></div>
          ${viewBtn("perc_" + gkey, "Path classes")}${viewBtn("geo_" + gkey, "Geodesic length")}</div>
        ${tbl(["Direction", "Percolation", "Geodesic tortuosity", "Spanning %", "Dead end %", "Isolated %"], rows)}
        <p class="hint">The geodesic tortuosity is the mean shortest path through the spanning cluster divided by the straight distance, a lower bound for the diffusive tortuosity factor. The path field shows 3 = spanning, 2 = dead end, 1 = isolated.</p></div>`;
      // which particle actually gets through, largest first
      const withSph = Object.entries(g.by_direction).filter(([, v]) => (v.passable_spheres || []).length);
      if (!withSph.length) return box;
      const cid = "sph_" + gkey;
      draws.push(() => CH.line($("#" + cid), { xlabel: "Sphere diameter (µm)", ylabel: "Detour of the route (path / straight)", series: withSph.map(([d, v], i) => ({
        x: v.passable_spheres.map((r) => r.diameter_um).reverse(), y: v.passable_spheres.map((r) => r.tortuosity).reverse(),
        color: ["#0b62c4", "#e36209", "#1a7f37"][i % 3], width: 2.4, marker: true, label: `${d} direction` })) }));
      const tiles = `<div class="big">${withSph.map(([d, v]) => `<div class="tile"><div class="l">Largest sphere through ${d}</div>
        <div class="v">${fmt(v.passable_spheres[0].diameter_um)} <span style="font-size:12px;color:var(--muted)">µm</span></div>
        <div class="d">${v.passable_spheres[0].n_paths} route${v.passable_spheres[0].n_paths === 1 ? "" : "s"}</div></div>`).join("")}</div>`;
      const tables = withSph.map(([d, v]) => `<div class="bt" style="margin-top:10px">Sizes that pass along ${d}<div class="grow"></div>${viewBtn(`path_${gkey}_${d}`, "Show the particle and its path")}</div>
        ${tbl(["Sphere diameter", "Independent routes", "Shortest route", "Detour"], v.passable_spheres.map((r) => [withUnit(r.diameter_um, "µm"), String(r.n_paths), withUnit(r.path_length_um, "µm"), fmt(r.tortuosity)]))}`).join("");
      return box + `<div class="box" style="grid-column:1/-1"><div class="bt">Which particle passes through</div>
        <div class="hint">A sphere of diameter d passes when the points that stay at least d/2 away from the solid form a connected set from one face to the opposite one. The list starts with the largest size that still passes — the bubble-point size of that direction — and the 3D view shows the sphere travelling along the route of its centre.</div>
        ${tiles}${tables}${canvas(cid, 250)}</div>`;
    }).join("") + "</div>";
  }
  function secPorosimetry(p) {
    if (p.error) return `<div class="box"><div class="errs">${esc(p.error)}</div></div>`;
    const it = p.intrusion, sd = p.entry_size_distribution;
    const ex = p.extrusion;
    if (it) draws.push(() => CH.line($("#mipC"), { xlog: true, xlabel: "Pressure (Pa)", ylabel: "Intruded pore volume fraction", ymin: 0, ymax: 1, series: [
      { x: it.pressure_Pa, y: it.saturation, color: "#0a8fa8", width: 2.6, marker: true, label: `Intrusion (${p.fluid})` },
      ...(ex ? [{ x: ex.pressure_Pa, y: ex.saturation, color: "#e36209", width: 2, dash: [6, 4], label: "Extrusion" }] : [])] }));
    if (sd) draws.push(() => CH.hist($("#mipD"), { xlog: true, x: sd.diameter_um, y: sd.dS, xlabel: "Pore-entry diameter (µm)", ylabel: "Intruded fraction per step", color: "#8250df", color2: "#d8c7f7", label: "Pore volume entered through this diameter" }));
    const tp = p.through_pore || {};
    return `<div class="big">${[["Median entry diameter", p.d50_um, "µm"], ["Threshold pressure", p.threshold_pressure_Pa, "Pa"], ["Maximum intrusion", p.max_intrusion, ""]].map(([l, v, un]) => `<div class="tile"><div class="l">${l}</div><div class="v">${fmt(v)} <span style="font-size:12px;color:var(--muted)">${un}</span></div></div>`).join("")}</div>
      <div class="rgrid"><div class="box"><div class="bt">Intrusion curve<div class="grow"></div>${viewBtn("mip_d", "Entry-diameter field")}</div>${canvas("mipC", 280)}</div>
      <div class="box"><div class="bt">Pore-entry size distribution</div>${canvas("mipD", 280)}<p class="hint">Entry diameters at 10 / 50 / 90 % intrusion: ${fmt(p.d10_um)} / ${fmt(p.d50_um)} / ${fmt(p.d90_um)} µm.</p></div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Largest through-pore and bubble point</div>${tbl(["Direction", "Diameter", `Pressure (${p.fluid})`, "Bubble point, water", "Bubble point, isopropanol"], Object.entries(tp).map(([d, v]) => (v ? [d, withUnit(v.diameter_um, "µm"), withUnit(v.pressure_fluid_Pa, "Pa"), withUnit(v.bubble_point_water_Pa, "Pa"), withUnit(v.bubble_point_ipa_Pa, "Pa")] : [d, "no through-pore", "—", "—", "—"])))}
        <p class="hint">The largest sphere that passes from one face to the opposite face; its Young–Laplace pressure is the bubble point of a fully wetting liquid.</p></div></div>`;
  }
  function secNetwork(p) {
    if (p.error) return `<div class="box"><div class="errs">${esc(p.error)}</div></div>`;
    const h1 = p.pore_inscribed_diameter_um, h2 = p.throat_inscribed_diameter_um, cd = p.coordination_distribution;
    if (h1) draws.push(() => CH.hist($("#pnP"), { x: h1.center, y: h1.fraction, xlabel: "Pore inscribed diameter (µm)", ylabel: "Number fraction", color: "#0b62c4", label: "Pores" }));
    if (h2) draws.push(() => CH.hist($("#pnT"), { x: h2.center, y: h2.fraction, xlabel: "Throat inscribed diameter (µm)", ylabel: "Number fraction", color: "#e36209", color2: "#ffd8b5", label: "Throats" }));
    if (cd && cd.center.length) draws.push(() => CH.hist($("#pnZ"), { x: cd.center, y: cd.fraction, xlabel: "Coordination number", ylabel: "Fraction of pores", color: "#1a7f37", color2: "#b4e5c2", label: "Coordination" }));
    return `<div class="big">${[["Pores", p.n_pores, ""], ["Throats", p.n_throats, ""], ["Mean coordination", p.coordination_mean, ""], ["Isolated pores", p.isolated_pores, ""], ["Pore density", p.pore_density_per_mm3, "1/mm³"], ["Mean throat length", (p.throat_length_um || {}).mean, "µm"]]
        .map(([l, v, un]) => `<div class="tile"><div class="l">${l}</div><div class="v">${fmt(v)} <span style="font-size:12px;color:var(--muted)">${un}</span></div></div>`).join("")}</div>
      <div class="rgrid"><div class="box"><div class="bt">Pore sizes<div class="grow"></div>${state.result.view ? `<button class="btn sm" data-network>${I("pore_network")}Show network</button>` : ""}</div>${canvas("pnP", 240)}</div><div class="box"><div class="bt">Throat sizes</div>${canvas("pnT", 240)}</div><div class="box"><div class="bt">Coordination numbers</div>${canvas("pnZ", 240)}</div></div>`;
  }
  // the sizes the structure holds against the input, every dimension (5.6.6): from the first realisation
  const realSizes = (r) => { const z = ((r || {}).realisations || [])[0]; const s = z && z.particle_sizes; return s && Object.keys(s).length ? s : null; };
  function secSizes(sizes) {
    return `<div class="rgrid">${Object.entries(sizes).map(([pi, e]) => sizeBox(pi, e)).join("")}</div>${sizeFilesNote()}`;
  }
  function sizeFilesNote(img) {
    if (img) return `<div class="row wrap" style="gap:6px;margin-top:6px"><a class="btn sm" href="${jobUrl("download/psa_set")}">${I("zip")}Size distributions (CSV)</a>${(state.result || {}).particles_csv ? `<a class="btn sm" href="${jobUrl("download/particles_set")}">${I("zip")}Particles (CSV)</a><button class="btn sm" data-plfromrun title="Draw these particles as the structure of the case (Structure - Particle list): no generation">${I("table")}Use as the structure</button>` : ""}</div>
      <p class="hint">grains.csv lists every particle of every phase, touching ones separated (voxels, volume, volume-equivalent and circumscribed diameters, centre); psa.csv their distribution in bins (number and volume %, per bin and cumulative), psa_summary.csv its statistics.</p>`;
    return `<div class="row wrap" style="gap:6px;margin-top:6px"><a class="btn sm" href="${jobUrl("download/particles_set")}">${I("zip")}Particles (CSV)</a><a class="btn sm" href="${jobUrl("download/psa_set")}">${I("zip")}Size distributions (CSV)</a><button class="btn sm" data-plfromrun title="Draw these particles as the structure of the case (Structure - Particle list): no generation">${I("table")}Use as the structure</button></div>
      <p class="hint">particles.csv lists every particle as built - centre, size d, volume-equivalent diameter, volume, the extents along its own axes, length, aspect ratios, polyhedron shape and orientation (rows of the rotation = the particle's axes in the box) - so that another program draws the same structure (polyhedra.csv: the vertices of each polyhedron; particles_README.txt: the conventions). psa.csv holds the realised and the input distributions of every dimension in common bins (number and volume %, per bin and cumulative), psa_summary.csv their statistics. The structure drawn from particles.csv at the voxel centres reproduces structure.tif voxel for voxel.</p>`;
  }
  function sizeBox(pi, e, li) {
    const v = state.szView[pi] || (state.szView[pi] = { dim: e.basis === "eqd" ? "eqd" : "d", w: "number", cum: false });
    if (!(e.dimensions || []).some((d) => d.key === v.dim)) v.dim = (e.dimensions[0] || {}).key;
    const un = (d) => (d.unit === "um" ? " µm" : "");
    const dev = (a, b) => (b ? `${a / b - 1 >= 0 ? "+" : ""}${fmt(100 * (a / b - 1))} %` : "—");
    const rows = [];
    (e.dimensions || []).forEach((d) => {
      const r = d.real, own = (e.own || []).includes(d.key);
      if (!d.input) {
        // an image: its regions, no input to set them against
        const row = [`${esc(d.label)}<span class="hint">${un(d)}</span>`, "<b>regions</b>", `<b>${fmt(r.number_mean)}</b>`, fmt(r.std), fmt(r.cv), `<b>${fmt(r.d10)} / ${fmt(r.d50)} / ${fmt(r.d90)}</b>`, fmt(r.volume_mean), `<b>${fmt(r.d10v)} / ${fmt(r.d50v)} / ${fmt(r.d90v)}</b>`, "—", "—"];
        row._cls = "sum";
        rows.push(row);
        return;
      }
      const s = d.input;
      const lab = `${esc(d.label)}<span class="hint">${un(d)}${own ? " · own distribution" : ""}${d.key === (e.basis || "d") ? " · as entered" : ""}</span>`;
      rows.push([lab, "input", fmt(s.number_mean), fmt(s.std), fmt(s.cv), `${fmt(s.d10)} / ${fmt(s.d50)} / ${fmt(s.d90)}`, fmt(s.volume_mean), `${fmt(s.d10v)} / ${fmt(s.d50v)} / ${fmt(s.d90v)}`, "", ""]);
      const ks = d.ks || {}, bad = ks.p !== undefined && ks.p < 0.01;
      const row = ["", `<b>realised</b>`, `<b>${fmt(r.number_mean)}</b>`, fmt(r.std), fmt(r.cv), `<b>${fmt(r.d10)} / ${fmt(r.d50)} / ${fmt(r.d90)}</b>`, fmt(r.volume_mean), `<b>${fmt(r.d10v)} / ${fmt(r.d50v)} / ${fmt(r.d90v)}</b>`, dev(r.number_mean, s.number_mean), ks.D !== undefined ? `${fmt(ks.D)} (p ${fmt(ks.p)})${bad ? " ⚠" : ""}` : "—"];
      row._cls = "sum";
      rows.push(row);
    });
    const opt = (val, txt, cur) => `<option value="${val}" ${val === cur ? "selected" : ""}>${txt}</option>`;
    draws.push(() => drawSize(pi, e));
    return `<div class="box" style="grid-column:1/-1"><div class="bt">${esc(e.name)} <span class="hint">${e.regions ? "connected regions of the image" : esc((SHAPES[e.shape] || {}).label || e.shape)} · ${e.n_particles} ${e.regions ? "regions" : "particles"}${e.shell_um ? ` · sizes include the ${fmt(e.shell_um)} µm shell` : ""}</span></div>
      ${tbl(["Dimension", "", "Mean", "Std", "CV", "D10 / D50 / D90", "Mean by volume", "D10 / D50 / D90 by volume", "Mean vs input", "Two-sample test D"], rows)}
      <div class="row wrap" style="gap:6px;margin:8px 0 2px">
        <select style="width:auto" data-szdim="${pi}">${(e.dimensions || []).map((d) => opt(d.key, esc(d.label), v.dim)).join("")}</select>
        <select style="width:auto" data-szw="${pi}">${opt("number", "By number", v.w)}${opt("volume", "By volume", v.w)}</select>
        <select style="width:auto" data-szcum="${pi}">${opt("bin", "Per bin", v.cum ? "cum" : "bin")}${opt("cum", "Cumulative", v.cum ? "cum" : "bin")}</select></div>
      ${canvas("szc_" + pi, 240)}
      <p class="hint">Bars: the particles the structure holds; line: the distribution entered, sampled as the generator samples it (100,000 particles), in the same bins - after its cut at the bounds or at ±2σ, so that its standard deviation is up to about 12 % below the one entered. The two-sample (Kolmogorov–Smirnov) test compares the cumulative number distributions: D is their largest gap, and a p below 0.01 (⚠) says the particles are unlikely to be a sample of the input - with few particles (a small box) the largest may be missing and the realised spread is narrower.</p></div>`;
  }
  function drawSize(pi, e) {
    const v = state.szView[pi], d = (e.dimensions || []).find((x) => x.key === v.dim), cv = $("#szc_" + pi);
    if (!d || !cv) return;
    const b = d.bins, w = v.w === "volume" ? "volume" : "number", c = v.cum ? "_cum" : "";
    CH.compare(cv, { edges: b.edges, real: b[`real_${w}${c}`], input: b[`input_${w}${c}`], xlog: d.unit === "um" && b.edges[0] > 0, cumulative: v.cum,
      xlabel: d.label + (d.unit === "um" ? " (µm)" : ""), ylabel: `${w === "volume" ? "Volume" : "Number"} %${v.cum ? ", cumulative" : " per bin"}`,
      labels: [e.regions ? `Connected regions (${e.n_particles})` : `Realised (${e.n_particles} particles)`, d.input ? "Input" : ""] });
  }
  // both diameters of the particles as built, by number and by volume (5.9.0)
  function diamTable(D) {
    if (!D) return "";
    const rows = [["volume_equivalent", "Volume-equivalent"], ["circumscribed", "Circumscribed"]].filter(([k]) => D[k] && D[k].count).map(([k, lab]) => {
      const s = D[k];
      return [lab, `${fmt(s.number_mean)} (${fmt(s.cv)})`, `${fmt(s.d10)} / ${fmt(s.d50)} / ${fmt(s.d90)}`, fmt(s.volume_mean), `${fmt(s.d10v)} / ${fmt(s.d50v)} / ${fmt(s.d90v)}`];
    });
    return rows.length ? `<div class="bt" style="margin-top:6px">Diameters (µm) <span class="hint">by number: mean (CV), D10 / D50 / D90; by volume: mean, D10 / D50 / D90</span></div>${tbl(["Diameter", "Mean (CV)", "D10 / D50 / D90", "Mean, vol.", "D10 / D50 / D90, vol."], rows)}` : "";
  }
  function secGrains(g, sizes) {
    if (g.error) return `<div class="box"><div class="errs">${esc(g.error)}</div></div>`;
    let h = `<div class="rgrid">`;
    const sz = sizes || g.sizes || {};
    Object.entries(g.phases || {}).forEach(([li, p]) => {
      if (!p.n_particles) return;
      const hs = p.size_histogram;
      // the sizes against the input replace the histogram where they exist (5.6.6)
      // by the phase's number (two phases may carry one name); by name for results before 5.9.0
      const se = Object.entries(sz).find(([k, e]) => (p.phase !== undefined ? String(p.phase) === k : e.name === p.name));
      if (g.image) {
        // an image: every phase's connected regions (joined across the periodic faces)
        h += `<div class="box"><div class="bt">${esc(p.name)} <span class="hint">connected regions of the image</span></div>
          ${kv([["Regions in the RVE", String(p.n_particles)], ["Number density", withUnit(p.number_density_per_mm3, "1/mm³")], ["Equivalent diameter D10 / D50 / D90 (number)", `${fmt(p.eq_diameter_um.number.d10)} / ${fmt(p.eq_diameter_um.number.d50)} / ${fmt(p.eq_diameter_um.number.d90)} µm`],
            ["D50 (volume)", withUnit(p.eq_diameter_um.volume.d50, "µm")], ["Regions of a single voxel", String(p.single_voxel_regions)], ["Specific surface (voxel faces)", withUnit(p.specific_surface_voxel_1pm, "1/m")],
            ["Percolating x / y / z", ["x", "y", "z"].map((a) => (p.voxel.percolates[a] ? "●" : "○")).join(" ")]])}
          <p class="hint">Grains that touch are one region (no watershed separation), so a packed powder reads as fewer, larger grains than it holds; regions of one voxel are often noise of the segmentation.</p></div>`;
        if (se) h += sizeBox(se[0], se[1]);
        return;
      }
      if (hs && !se) draws.push(() => CH.hist($("#gr_" + li), { x: hs.center_um, y: hs.number, xlabel: "Equivalent diameter (µm)", ylabel: "Fraction", label: "Number-weighted", line: { y: hs.volume, label: "Volume-weighted", color: "#e36209" } }));
      const T = p.orientation_tensor, Ti = p.orientation_tensor_image;
      h += `<div class="box" style="grid-column:1/-1"><div class="bt">${esc(p.name)} <span class="hint">${esc(p.shape)}</span></div>
        ${kv([["Particles in the RVE", String(p.n_particles)], ["Number density", withUnit(p.number_density_per_mm3, "1/mm³")], p.diameters ? null : ["D10 / D50 / D90 (number)", `${fmt(p.eq_diameter_um.number.d10)} / ${fmt(p.eq_diameter_um.number.d50)} / ${fmt(p.eq_diameter_um.number.d90)} µm`],
          p.diameters ? null : ["D50 (volume)", withUnit(p.eq_diameter_um.volume.d50, "µm")], ["Sphericity (Wadell) / aspect ratio", `${fmt(p.sphericity)} / ${fmt(p.aspect_ratio)}`], p.hermans ? ["Hermans order parameter x / y / z", `${fmt(p.hermans.x)} / ${fmt(p.hermans.y)} / ${fmt(p.hermans.z)}`] : null,
          p.nearest_neighbour_um ? ["Nearest-neighbour distance (CV)", `${fmt(p.nearest_neighbour_um.mean)} µm (${fmt(p.nearest_neighbour_um.cv)})`] : null, p.surface_gap_um ? ["Mean / minimum surface gap", `${fmt(p.surface_gap_um.mean)} / ${fmt(p.surface_gap_um.min)} µm`] : null,
          ["Clark–Evans index (1 = random, > 1 regular)", fmt(p.clark_evans_index)], ["Clusters / particles per cluster", `${p.voxel.clusters.n_clusters} / ${fmt(p.voxel.particles_per_cluster)}`], ["Percolating x / y / z", ["x", "y", "z"].map((a) => (p.voxel.percolates[a] ? "●" : "○")).join(" ")]])}
        ${diamTable(p.diameters)}
        ${T ? `<div class="bt" style="margin-top:6px">Orientation tensor ⟨u u⟩ <span class="hint">particle list</span></div>${tbl(["", "x", "y", "z"], ["x", "y", "z"].map((a, i) => [a, ...T[i].map(fmt)]))}` : ""}
        ${Ti ? `<div class="bt" style="margin-top:6px">Orientation tensor <span class="hint">PuMA structure tensor of the voxel image</span></div>${tbl(["", "x", "y", "z"], ["x", "y", "z"].map((a, i) => [a, ...Ti[i].map(fmt)]))}` : ""}
        ${hs && !se ? canvas("gr_" + li, 220) : ""}</div>`;
      if (se) h += sizeBox(se[0], se[1]);
    });
    if (Object.keys(sz).length) h += `<div style="grid-column:1/-1">${sizeFilesNote(!!g.image)}</div>`;
    const ml = g.matrix_ligament;
    if (ml) {
      draws.push(() => CH.hist($("#grML"), { x: ml.diameter_um, y: ml.volume_fraction, xlabel: "Matrix ligament thickness (µm)", ylabel: "Volume fraction", color: "#8c959f", color2: "#e1e4e8", label: "Distribution", line: { y: ml.cdf, label: "Cumulative", color: "#0b62c4" } }));
      h += `<div class="box"><div class="bt">Matrix between particles<div class="grow"></div>${viewBtn("grain_matrix_lt", "Ligament field")}</div>${kv([["D10 / D50 / D90", `${fmt(ml.d10_um)} / ${fmt(ml.d50_um)} / ${fmt(ml.d90_um)} µm`], ["Mean", withUnit(ml.mean_um, "µm")]])}${canvas("grML", 220)}
        <p class="hint">Local thickness of the matrix: the width of the matrix films and ligaments that separate the particles.</p></div>`;
    }
    return h + "</div>";
  }
  function secInput(r) {
    const pl = r.plan;
    const rz = r.realisations.map((z) => [String(z.seed), esc(z.route || ""), `${fmt(z.seconds)} s`, z.contacts_mode === "separate" ? `${z.contacts_removed} trimmed` : `${(z.touching_pairs || 0).toLocaleString()} pairs · ${(z.contact_faces || 0).toLocaleString()} faces`, r.spec.labels.map((l, i) => `${esc(l.name)} ${fmt(100 * z.vf_labels[i])} %`).join(" · ")]);
    const phases = r.spec.phases.map((p) => [esc(p.name), p.shape === "image" ? "Image voxels" : (SHAPES[p.shape] || { label: p.shape }).label, p.shape === "image" ? "—" : `${fmt(p.size_um.d)} µm`, `${fmt(100 * p.vf)} %`, p.orientation.mode, p.overlap ? "overlapping" : "separated", p.shell ? fmt(p.shell.thickness_um) + " µm" : "—", p.r_int ? fmt(p.r_int) : "—"]);
    return `<div class="rgrid"><div class="box"><div class="bt">Input</div><p>Matrix: ${esc(r.spec.matrix.name)}</p>${tbl(["Phase", "Shape", "Size", "vol %", "Orientation", "Placement", "Shell", "R_int"], phases)}</div>
      <div class="box"><div class="bt">RVE plan</div><p>Grid ${gridTxt(pl)}${pl.film ? ` (film ${fmt(pl.T_um)} µm thick)` : ""} · voxel ${fmt(pl.h_um)} µm (recommended ${fmt(pl.recommended.h_um)}) · edge ${fmt(pl.L_um)} µm (recommended ${fmt(pl.recommended.L_um)}, ${esc(pl.recommended.reason)})</p>
        ${pl.notes.map((n) => `<div class="note warn">${esc(n)}</div>`).join("")}<div class="tablewrap"><table class="grid">${checksRows(pl.checks)}</table></div></div>
      <div class="box" style="grid-column:1/-1"><div class="bt">Generated structures</div>${tbl(["Seed", "Placement method", "Time", "Touching particles", "Voxel volume fractions"], rz)}
        <p class="hint">Software: ${Object.entries(r.versions || {}).map(([k, v]) => `${k} ${v || "—"}`).join(" · ")}</p></div></div>`;
  }

  /* ================================================================ DOE */
  /* ================================================================ calibration */
  // A calibration finds unknown material values - an interfacial resistance,
  // the conductivity of a filler grade - from measured effective properties.
  // The case open in the editor is the base; each measurement is that case with
  // a few entries changed (content, particle size) and the value measured on it.
  const CAL_PROPS = { k: ["Thermal conductivity", "W/m·K"], sigma: ["Electrical conductivity", "S/m"], eps_r: ["Relative permittivity", "-"], E: ["Young's modulus", "GPa"], alpha: ["CTE", "ppm/K"],
    mu_r: ["Relative viscosity (compound / resin)", "-"], mu: ["Viscosity of the compound", "Pa·s"] };
  const calVisc = (p) => p === "mu_r" || p === "mu";
  let calDraws = [];
  function CAL() {
    if (!state.cal) {
      state.cal = { name: "", measurements: [], unknowns: [], options: { model_unc: 2, refine_rounds: 3 }, preview: null, theory: null, result: null, resultJob: null, busy: false };
      try {
        const s = JSON.parse(localStorage.getItem("mpsim.cal") || "null");
        if (s) ["name", "measurements", "unknowns", "options"].forEach((k) => { if (s[k] !== undefined) state.cal[k] = s[k]; });
      } catch (e) { }
    }
    return state.cal;
  }
  function calSave() {
    const c = CAL();
    try { localStorage.setItem("mpsim.cal", JSON.stringify({ name: c.name, measurements: c.measurements, unknowns: c.unknowns, options: c.options })); } catch (e) { }
  }
  function calCandidates() {
    const f = state.form, out = [];
    const r3 = (v) => +(+v).toPrecision(3);
    const add = (path, label, unit, cur, lo, hi, scale) => {
      cur = Number(cur);
      if (scale === "log" && !(lo > 0)) { lo = 1e-3; hi = 1e3; }
      out.push({ path, label, unit, current: isFinite(cur) ? cur : null, lo, hi, scale });
    };
    const mp = (f.matrix || {}).props || {}, mn = (f.matrix || {}).name || "Matrix";
    add("matrix.props.k", `${mn}: thermal conductivity`, "W/m·K", mp.k, r3(mp.k * 0.5), r3(mp.k * 2), "log");
    add("matrix.props.E", `${mn}: Young's modulus`, "GPa", mp.E, r3(mp.E * 0.3), r3(mp.E * 2), "log");
    add("matrix.props.alpha", `${mn}: CTE`, "ppm/K", mp.alpha, r3(mp.alpha * 0.5), r3(mp.alpha * 1.5), "lin");
    add("matrix.props.eps_r", `${mn}: permittivity`, "-", mp.eps_r, r3(mp.eps_r * 0.7), r3(mp.eps_r * 1.5), "lin");
    (f.phases || []).forEach((ph, i) => {
      const n = ph.name || `Phase ${i + 1}`, p = ph.props || {};
      add(`phases.${i}.r_int`, `${n}: interfacial resistance R_int`, "m²K/W", ph.r_int || 0, 1e-9, 1e-5, "log");
      add(`phases.${i}.r_contact`, `${n}: contact resistance R_c`, "m²K/W", ph.r_contact || 0, 1e-9, 1e-4, "log");
      add(`phases.${i}.rc_elec`, `${n}: electrical contact resistance R_c,e`, "Ω·m²", ph.rc_elec || 0, 1e-16, 1e-11, "log");
      add(`phases.${i}.props.k`, `${n}: thermal conductivity`, "W/m·K", p.k, r3(p.k * 0.1), r3(p.k * 2), "log");
      add(`phases.${i}.props.E`, `${n}: Young's modulus`, "GPa", p.E, r3(p.E * 0.1), r3(p.E * 1.5), "log");
      add(`phases.${i}.props.alpha`, `${n}: CTE`, "ppm/K", p.alpha, r3(Math.max(p.alpha * 0.3, 0.1)), r3(p.alpha * 2 + 0.5), "lin");
      add(`phases.${i}.props.eps_r`, `${n}: permittivity`, "-", p.eps_r, r3(p.eps_r * 0.5), r3(p.eps_r * 2), "lin");
      add(`phases.${i}.props.sigma`, `${n}: electrical conductivity`, "S/m", p.sigma, r3(Math.max(p.sigma * 1e-3, 1e-12)), r3(Math.max(p.sigma * 10, 1e-6)), "log");
    });
    const ph = f.phases || [];
    for (let i = 0; i < ph.length; i++) for (let j = i + 1; j < ph.length; j++)
      add(`contact_rc.${i}-${j}`, `${ph[i].name || "Phase " + (i + 1)} – ${ph[j].name || "Phase " + (j + 1)}: contact resistance`, "m²K/W", (f.contact_rc || {})[`${i}-${j}`] || 0, 1e-9, 1e-4, "log");
    // the particle surface of the particle dynamics, from a measured viscosity
    if (ph.some((p) => p.shape === "sphere")) {
      const dm = ((f.options || {}).viscosity || {}).dem || {}, P = "options.viscosity.dem.";
      add(P + "bound_nm", "Particle dynamics: bound resin layer", "nm", dm.bound_nm ?? 0, 0, 20, "lin");
      add(P + "adhesion_mJ_m2", "Particle dynamics: work of adhesion", "mJ/m²", dm.adhesion_mJ_m2 ?? 0, 0, 0.5, "lin");
      add(P + "mu_f", "Particle dynamics: friction coefficient", "-", dm.mu_f ?? 0.25, 0.05, 1, "lin");
      add(P + "roughness_nm", "Particle dynamics: surface roughness", "nm", dm.roughness_nm ?? 5, 1, 50, "log");
      add(P + "hamaker_J", "Particle dynamics: Hamaker constant (all fillers)", "J", dm.hamaker_J || undefined, 1e-21, 1e-19, "log");
    }
    return out;
  }
  function calTheoryFor(path) {
    const m = /^phases\.(\d+)\.r_int$/.exec(path || "");
    const t = CAL().theory;
    if (!m || !t || !t.pairs) return null;
    return t.pairs.find((p) => p.phase === +m[1]) || null;
  }
  // R_int with touching particles: whether the contacts follow it
  function calContactHint(u, i) {
    const m = /^phases\.(\d+)\.r_int$/.exec(u.path || "");
    if (!m || !calTouching()) return "";
    const c = CAL(), rc = `phases.${m[1]}.r_contact`, ln = (u.links || []).find((l) => l.path === rc);
    if (calFilmed(+m[1])) {
      // the resin films carry both fillers' R_int (5.17.1): nothing bypasses it, no contact resistance is needed
      const rcOn = ln || c.unknowns.some((x) => x.path === rc);
      return `<div class="hint">The particles touch (gap 0) and meet across resin films (overlap treatment Separated): heat crosses each film through the resin interfaces of both particles, so R<sub>int</sub> acts on the films as on every other particle–resin surface, in the run and in this calibration alike. No contact resistance is needed.${rcOn ? " R<sub>c</sub> adds in series to the films, on the FEM and on the voxel solvers alike; one measurement fixes a combination of the two." : ""}</div>`;
    }
    // here a contact bypasses R_int: the spots of a conductive filler beside the films, or particles joined into one (Merged)
    if ((state.form.options.thermal_method || "fv") === "tet") {
      if (ln) return `<div class="hint">The particles touch (gap 0): heat also crosses the contact spots of a conductive filler, or the joined faces of merged particles, which R<sub>int</sub> does not cover; they take R<sub>c</sub> = ${esc(ln.expr)}. One unknown, so one measurement gives a value, but the factor is an assumption. <button class="btn xs" data-curcsep="${i}">Calibrate R<sub>c</sub> separately</button></div>`;
      if (c.unknowns.some((x) => x.path === rc)) return `<div class="hint">The particles touch (gap 0): R<sub>c</sub> of their contacts is calibrated alongside. R<sub>int</sub> acts on every particle–resin surface and R<sub>c</sub> on the contact spots of a conductive filler, or the joined faces of merged particles, so one measurement fixes a combination of the two and leaves each open; a sample in which the contacts weigh differently — a lower content or another particle size — separates them. <button class="btn xs" data-curclink="${i}">Link R<sub>c</sub> = 2·R<sub>int</sub> instead</button></div>`;
      if (!calContactFree(u.path, u)) return "";
      return `<div class="hint">The particles touch (gap 0): heat also crosses the contact spots of a conductive filler, or the joined faces of merged particles, which R<sub>int</sub> does not cover. <button class="btn xs" data-curcadd="${i}">${I("plus")}R<sub>c</sub> as an unknown</button> <button class="btn xs" data-curclink="${i}">${I("plus")}Link R<sub>c</sub> = 2·R<sub>int</sub></button></div>`;
    }
    if (ln) return `<div class="hint">The particles touch (gap 0): their contact faces take R<sub>c</sub> = ${esc(ln.expr)} — with 2·x, the two filler–resin interfaces of the resin film between two particles, thinner than a voxel. One unknown, so one measurement gives a value, but the factor is an assumption. <button class="btn xs" data-curcsep="${i}">Calibrate R<sub>c</sub> separately</button></div>`;
    if (c.unknowns.some((x) => x.path === rc)) return `<div class="hint">The particles touch (gap 0): R<sub>c</sub> on their contact faces is calibrated alongside. In a dense filling the contacts carry most of the heat, so one measurement fixes R<sub>c</sub> (or a combination of the two) and leaves R<sub>int</sub> open; a sample with fewer contacts — a lower content or another particle size — separates them. <button class="btn xs" data-curclink="${i}">Link R<sub>c</sub> = 2·R<sub>int</sub> instead</button></div>`;
    if (!calContactFree(u.path, u)) return "";
    return `<div class="note">The particles touch (gap 0) and their contacts have no resistance: heat crosses the contact faces, which R<sub>int</sub> does not cover, so a dense filling can stay above the measurement at any R<sub>int</sub>. <button class="btn xs" data-curcadd="${i}">${I("plus")}R<sub>c</sub> as an unknown</button> <button class="btn xs" data-curclink="${i}">${I("plus")}Link R<sub>c</sub> = 2·R<sub>int</sub></button></div>`;
  }
  // a series of samples at once (5.17.1): one condition changed from sample to sample, one row per sample
  function calSeriesHTML(catOpts) {
    const z = state.calSeries;
    return `<div class="param calseries">
      <div class="g2 calg"><div><label>Changed from sample to sample</label><select data-calser="path">${catOpts(z.path)}</select></div>
        <div><label>Property</label><select data-calser="property">${Object.entries(CAL_PROPS).filter(([k]) => !calVisc(k)).map(([k, v]) => `<option value="${k}" ${z.property === k ? "selected" : ""}>${v[0]}</option>`).join("")}</select></div></div>
      <div class="g2 calg"><div><label>Direction</label><select data-calser="direction">${[["iso", "Mean of x, y, z"], ["x", "x"], ["y", "y"], ["z", "z (through-plane)"]].map(([k, v]) => `<option value="${k}" ${z.direction === k ? "selected" : ""}>${v}</option>`).join("")}</select></div>
        <div><label>Uncertainty ± %</label><input type="number" step="any" min="0.1" data-calser="unc" value="${esc(z.unc ?? 10)}"></div></div>
      <label class="f">One row per sample: the changed value, the measured value [, uncertainty %] [, check]</label>
      <textarea data-calser="text" rows="6" class="mono" placeholder="20  0.292&#10;30  0.533&#10;40  0.533  12&#10;50  0.767  10  check">${esc(z.text || "")}</textarea>
      <div class="row gap"><button class="btn sm primary" data-act="calSeriesMake">${I("plus")}Add these samples</button><button class="btn sm" data-act="calSeries">Cancel</button></div>
      <div class="hint">Columns may be separated by spaces, tabs, commas or semicolons; a row ending in "check" is held out. Pasted from a spreadsheet, two columns are enough.</div></div>`;
  }
  function calSeriesMake() {
    const z = state.calSeries, c = CAL();
    if (!z || !z.path) { toast("Choose what changes from sample to sample."); return; }
    const cat = (state.doeCat || []).find((x) => x.path === z.path) || {};
    const rows = String(z.text || "").split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !/^#/.test(l));
    let n = 0;
    const bad = [];
    rows.forEach((l) => {
      const tok = l.split(/[\s,;]+/).filter(Boolean);
      const chk = tok.length && /^check$/i.test(tok[tok.length - 1]);
      const num = tok.filter((t) => !/^check$/i.test(t)).map(Number);
      if (num.length < 2 || !num.slice(0, 2).every(isFinite) || !(num[1] > 0)) { bad.push(l); return; }
      const unc = num.length > 2 && num[2] > 0 ? num[2] : Number(z.unc || 10);
      const unit = cat.unit && cat.unit !== "-" ? " " + cat.unit : "";
      c.measurements.push({ label: `${(cat.label || z.path).split(": ").pop()} ${num[0]}${unit}`, set: [{ path: z.path, value: num[0] }],
        property: z.property || "k", direction: z.direction || "iso", value: num[1], unc, role: chk ? "check" : "fit" });
      n++;
    });
    if (!n) { toast("No row was read: each row needs the changed value and the measured value."); return; }
    state.calSeries = null;
    calSave(); renderLeft();
    toast(`${n} sample${n > 1 ? "s" : ""} added` + (bad.length ? `; not read: ${bad.join(" | ")}` : ""), bad.length ? 9000 : 4000);
  }
  // touching particles of this filler meet across resin films (the overlap treatment Separated, the default) unless
  // they are conductive fillers, whose contacts stay true contacts with R_c (pipeline.voxel_films, contact_network)
  function calFilmed(i) {
    const f = state.form, o = f.options || {}, ph = (f.phases || [])[i] || {};
    if ((o.tet_overlap || "separate") === "merged" || o.contact_set === "all") return false;
    const sg = Number((ph.props || {}).sigma), sm = Number(((f.matrix || {}).props || {}).sigma) || 1e-300;
    return !(sg >= 100 && sg >= 1e3 * sm);
  }
  function calAddMeasurement() {
    const c = CAL();
    c.measurements.push({ label: c.measurements.length ? `Sample ${c.measurements.length + 1}` : "As in the case", set: [], property: "k", direction: "iso", value: "", unc: 5 });
    calSave(); renderLeft();
  }
  function calAddUnknown() {
    const c = CAL(), used = new Set(c.unknowns.map((u) => u.path));
    const pref = c.measurements.some((m) => calVisc(m.property)) ? /dem\.bound_nm$/ : /r_int$/;
    const cand = calCandidates().find((x) => !used.has(x.path) && pref.test(x.path)) || calCandidates().find((x) => !used.has(x.path));
    if (!cand) { toast("Every candidate is already an unknown."); return; }
    if (c.unknowns.length >= 3) { toast("At most three unknowns: a few effective-property measurements cannot determine more. Fix the others at theory or literature values.", 7000); return; }
    c.unknowns.push(calUnknownFrom(cand));
    calWithContact(c.unknowns.length - 1);
    calSave(); renderLeft();
  }
  function calUnknownFrom(cand) {
    return { path: cand.path, label: cand.label, unit: cand.unit, lo: cand.lo, hi: cand.hi, scale: cand.scale, prior: "uniform", center: "", sigma_dec: 1 };
  }
  // touching particles: an R_int unknown brings the contact resistance of the
  // same filler as a second unknown (both are unknown; the data say how far
  // they can be told apart)
  function calWithContact(i) {
    const c = CAL(), u = c.unknowns[i], rc = u && calContactFree(u.path, u);
    if (!rc || c.unknowns.length >= 3) return;
    const cand = calCandidates().find((x) => x.path === rc);
    if (cand) c.unknowns.splice(i + 1, 0, Object.assign(calUnknownFrom(cand), { lo: u.lo, hi: u.hi, scale: u.scale }));
  }
  // do the particles of the case touch (gap 0, contacts kept)?
  function calTouching() {
    const o = state.form.options || {};
    if (o.contacts === "separate") return false;
    const g = o.particle_gap_vox === undefined || o.particle_gap_vox === null || o.particle_gap_vox === "" ? (o.contacts === "apart" ? 2 : 0) : Number(o.particle_gap_vox);
    return !(g > 0);
  }
  // for an R_int path: the R_c path of the same filler if its particles touch
  // with no contact resistance and nothing else sets it, else null
  function calContactFree(path, self) {
    const m = /^phases\.(\d+)\.r_int$/.exec(path || "");
    if (!m || !calTouching()) return null;
    const i = +m[1], ph = (state.form.phases || [])[i] || {}, rc = `phases.${i}.r_contact`;
    if (Number(ph.r_contact) > 0 || ph.void || ph.shape === "network" || calFilmed(i)) return null;
    if (Object.entries(state.form.contact_rc || {}).some(([k, v]) => k.split("-").includes(String(i)) && Number(v) > 0)) return null;
    if (CAL().unknowns.some((x) => x !== self && (x.path === rc || (x.links || []).some((l) => l.path === rc)))) return null;
    return rc;
  }
  async function calLoadTheory() {
    try { const r = await api("POST", "/api/calibration/theory", { form: state.form }); CAL().theory = r.theory || null; } catch (e) { CAL().theory = null; }
    if (state.tab === "calibration") renderLeft();
  }
  function calJob() {
    const c = CAL();
    return {
      name: c.name || `${state.form.name} · calibration`, base: clone(state.form),
      measurements: c.measurements.map((m) => ({ label: m.label, property: m.property, direction: calVisc(m.property) ? "iso" : m.direction, value: Number(m.value), rel_unc: Number(m.unc || 5) / 100,
        role: m.role === "check" ? "check" : "fit",
        set: Object.assign(Object.fromEntries((m.set || []).filter((s) => s.path && s.value !== "" && s.value !== null).map((s) => [s.path, Number(s.value)])),
          calVisc(m.property) && Number(m.gd) > 0 ? { "options.viscosity.gd_ref": Number(m.gd) } : {}) })),
      unknowns: c.unknowns.map((u) => ({ path: u.path, label: u.label, unit: u.unit, lo: Number(u.lo), hi: Number(u.hi), scale: u.scale, prior: u.prior,
        center: u.prior === "normal" && u.center !== "" ? Number(u.center) : null, sigma_dec: Number(u.sigma_dec || 1),
        theory: (calTheoryFor(u.path) || {}).kapitza || null,
        links: (u.links || []).filter((l) => l.path).map((l) => ({ path: l.path, expr: (l.expr || "x").trim() || "x" })) })),
      options: { model_unc: Number(c.options.model_unc || 2) / 100, refine_rounds: Number(c.options.refine_rounds || 3) },
    };
  }
  async function calPreview() {
    const c = CAL();
    if (!c.measurements.length || !c.unknowns.length) { toast("Add at least one measurement and one unknown first."); return; }
    c.busy = true; renderCal();
    try {
      const r = await api("POST", "/api/calibration/theory", calJob());
      c.theory = r.theory || c.theory;
      c.preview = r.preview || { available: false, reason: r.preview_error || "No preview" };
    } catch (e) { c.preview = { available: false, reason: e.message }; }
    c.busy = false;
    setCenter("cal");
    if (state.tab === "calibration") renderLeft();
  }
  async function calRun() {
    const c = CAL();
    if (!c.measurements.length || !c.unknowns.length) { toast("Add at least one measurement and one unknown first."); return; }
    try {
      const r = await api("POST", "/api/calibration", calJob());
      toast("The calibration has been queued. The console follows it; the result opens here when it is done.", 6000);
      attach(r.id, false);
      pollRuns();
      return r.id;
    } catch (err) { toast("The calibration could not be started:\n" + err.message, 9000); }
  }
  function calApply() {
    const c = CAL(), r = c.result;
    if (!r) return;
    const done = [], skipped = [];
    r.unknowns.forEach((u) => {
      const st = calStatus(u, r.identifiability);
      if (st.kind !== "ok") { skipped.push(`${u.label} (${st.tag.toLowerCase()})`); return; }
      if (u.path.startsWith("contact_rc.")) { state.form.contact_rc = state.form.contact_rc || {}; state.form.contact_rc[u.path.split(".")[1]] = u.map; }
      else setPath(state.form, u.path, u.map);
      done.push(`${u.label} = ${fmt(u.map)}`);
    });
    saveForm(); schedulePlan(0);
    toast((done.length ? "Set in the case: " + done.join(", ") : "Nothing was set.") + (skipped.length ? `\nNot set (not determined by the measurements): ${skipped.join(", ")}` : ""), 9000);
  }
  // what the data say about one unknown, in one word and one line
  function calStatus(u, ident) {
    const ins = ((ident || {}).insensitive || []).includes(u.label);
    if (u.unreached) return { kind: "far", tag: "Not reached", text: `no value from ${fmt(u.lo)} to ${fmt(u.hi)} reproduces the measurement; the closest solve came at ${fmt(u.map)} — see "Every parameter set solved"` };
    if (u.edge === "low") return { kind: "bound", tag: "Upper bound", text: `below ${fmt(u.ci95[1])} (95 %) · most probable ${fmt(u.map)}; smaller values still fit` };
    if (u.edge === "high") return { kind: "bound", tag: "Lower bound", text: `above ${fmt(u.ci95[0])} (95 %) · most probable ${fmt(u.map)}; larger values still fit` };
    if (ins || u.edge === "both" || u.narrowing < 1.5) return { kind: "none", tag: "Not determined", text: `the measurements do not fix it; range ${fmt(u.lo)} … ${fmt(u.hi)}` };
    return { kind: "ok", tag: "Determined", text: `95 % interval ${fmt(u.ci95[0])} … ${fmt(u.ci95[1])} · narrowed ×${fmt(u.narrowing)}` };
  }
  function leftCalibration() {
    const c = CAL(), cands = calCandidates();
    const cat = (state.doeCat || []).filter((x) => !/props\.|r_int|r_contact|gd_ref/.test(x.path));
    const gdRef = (((state.form.options || {}).viscosity || {}).gd_ref) ?? 10;
    const catOpts = (sel) => `<option value="">— choose —</option>` + cat.map((x) => `<option value="${esc(x.path)}" ${x.path === sel ? "selected" : ""}>${esc(x.label)}${x.unit ? ` [${esc(x.unit)}]` : ""}</option>`).join("");
    const meas = c.measurements.map((m, i) => {
      const unit = (CAL_PROPS[m.property] || ["", ""])[1];
      const sets = (m.set || []).map((s, k) => `<div class="calset"><select data-cm="${i}" data-cs="${k}">${catOpts(s.path)}</select><input type="number" step="any" data-cm="${i}" data-csv="${k}" value="${esc(s.value ?? "")}" placeholder="value"><button class="btn sm" data-csdel="${i}:${k}" title="Remove">×</button></div>`).join("");
      return `<div class="param">
        <div class="prow1"><input data-cm="${i}" data-cf="label" value="${esc(m.label || "")}" placeholder="Sample name"><select data-cm="${i}" data-cf="role" title="Fit: the unknowns are found to reproduce it. Check: held out - the calibrated model predicts it, which tests the calibration on a measurement it was not fitted to" style="max-width:9.5em"><option value="fit" ${m.role !== "check" ? "selected" : ""}>Fit</option><option value="check" ${m.role === "check" ? "selected" : ""}>Check (held out)</option></select><button class="btn sm danger" data-cmdel="${i}" title="Remove this measurement">${I("delete")}</button></div>
        <div class="g2 calg">
          <div><label>Property</label><select data-cm="${i}" data-cf="property">${Object.entries(CAL_PROPS).map(([k, v]) => `<option value="${k}" ${m.property === k ? "selected" : ""}>${v[0]}</option>`).join("")}</select></div>
          ${calVisc(m.property) ? `<div><label>Shear rate [1/s]</label><input type="number" step="any" min="0" data-cm="${i}" data-cf="gd" value="${esc(m.gd ?? "")}" placeholder="${esc(gdRef)} (the case)"></div>`
            : `<div><label>Direction</label><select data-cm="${i}" data-cf="direction">${[["iso", "Mean of x, y, z"], ["x", "x"], ["y", "y"], ["z", "z (through-plane)"]].map(([k, v]) => `<option value="${k}" ${m.direction === k ? "selected" : ""}>${v}</option>`).join("")}</select></div>`}
        </div><div class="g2 calg">
          <div><label>Measured [${esc(unit)}]</label><input type="number" step="any" data-cm="${i}" data-cf="value" value="${esc(m.value ?? "")}"></div>
          <div><label>Uncertainty ± %</label><input type="number" step="any" min="0.1" data-cm="${i}" data-cf="unc" value="${esc(m.unc ?? 5)}"></div>
        </div>
        ${calVisc(m.property) ? '<div class="hint">Solved by the particle dynamics (spheres): one run per parameter set, a few minutes each on a CPU. The relative viscosity needs no resin data; the compound viscosity uses the resin flow model of the case.</div>' : ""}
        <div class="hint">Differs from the case in:</div>${sets || '<div class="hint">nothing — the case as it is.</div>'}
        <button class="btn sm" data-csadd="${i}">${I("plus")}Condition</button></div>`;
    }).join("");
    const unk = c.unknowns.map((u, i) => {
      const th = calTheoryFor(u.path), kz = th && th.kapitza;
      const cur = (cands.find((x) => x.path === u.path) || {}).current;
      return `<div class="param">
        <div class="prow1"><span class="sym" title="The symbol of this unknown in link expressions">x${i + 1}</span><select data-cu="${i}" data-uf="path">${cands.map((x) => `<option value="${esc(x.path)}" ${x.path === u.path ? "selected" : ""}>${esc(x.label)}</option>`).join("")}</select><button class="btn sm danger" data-cudel="${i}" title="Remove this unknown">${I("delete")}</button></div>
        <div class="g2 calg">
          <div><label>From [${esc(u.unit || "")}]</label><input type="number" step="any" data-cu="${i}" data-uf="lo" value="${u.lo}"></div>
          <div><label>To</label><input type="number" step="any" data-cu="${i}" data-uf="hi" value="${u.hi}"></div>
        </div><div class="g2 calg">
          <div><label>Scale</label><select data-cu="${i}" data-uf="scale"><option value="log" ${u.scale === "log" ? "selected" : ""}>Logarithmic</option><option value="lin" ${u.scale !== "log" ? "selected" : ""}>Linear</option></select></div>
          <div><label>Prior</label><select data-cu="${i}" data-uf="prior"><option value="uniform" ${u.prior !== "normal" ? "selected" : ""}>Uniform over the range</option><option value="normal" ${u.prior === "normal" ? "selected" : ""}>Centred on a value</option></select></div>
        </div>
        ${u.prior === "normal" ? `<div class="g2"><div><label class="f">Centre</label><input type="number" step="any" data-cu="${i}" data-uf="center" value="${esc(u.center ?? "")}"></div><div><label class="f">Spread (${u.scale === "log" ? "decades" : esc(u.unit || "units")}, 1σ)</label><input type="number" step="any" data-cu="${i}" data-uf="sigma_dec" value="${esc(u.sigma_dec ?? 1)}"></div></div>` : ""}
        ${calContactHint(u, i)}
        <div class="hint">Value in the case: ${cur === null || cur === undefined ? "—" : fmt(cur)} ${esc(u.unit || "")}${kz && kz.dmm ? ` · theory for a perfect interface (phonon mismatch): DMM ${fmt(kz.dmm)}, AMM ${fmt(kz.amm)} m²K/W — a real interface lies at or above <button class="btn xs" data-cutheory="${i}" title="Centre the prior one decade wide on the DMM value">use as prior</button>` : ""}</div>${linksHTML("cal", i, u)}</div>`;
    }).join("");
    const runs = state.jobs.filter((j) => j.kind === "calibration").map((j) => `<div class="run ${j.id === c.resultJob ? "on" : ""}" data-open="${j.id}"><i class="dot ${j.state}"></i><div class="nm">${esc(j.name)}<small>${STATE[j.state] || j.state} · ${secs(j.elapsed_s)}</small></div><div class="acts"></div></div>`).join("") || '<div class="hint">No calibration yet.</div>';
    const theoryRows = ((c.theory || {}).pairs || []).filter((p) => p.kapitza).map((p) => [esc(p.name), fmt(p.kapitza.dmm), fmt(p.kapitza.amm), fmt(p.d_crit_um)]);
    if (c.unknowns.some((u) => (u.links || []).length)) setTimeout(() => linkPreview("cal"), 0);
    return `<div class="sec"><div class="sh">${I("calibrate")}Problem</div><div class="sb">
        <div class="hint">The case in the editor is the base: matrix, fillers, structure and RVE. Each measurement is a sample of it — the case itself or with its content, particle size or another entry changed — and the value measured on it. The unknowns are found so that the RVE reproduces every measurement.</div>
        <label class="f">Name</label><input data-cal="name" value="${esc(c.name || "")}" placeholder="${esc(state.form.name)} · calibration">
      </div></div>
      <div class="sec"><div class="sh">${I("table")}Measurements</div><div class="sb">${meas || '<div class="hint">No measurement yet.</div>'}
        <div class="row gap wrap"><button class="btn sm" data-act="calAddM">${I("plus")}Add measurement</button><button class="btn sm" data-act="calSeries" title="Several samples at once: a content (or another entry) changed from sample to sample, one row per sample">${I("plus")}Add a series</button></div>
        ${state.calSeries ? calSeriesHTML(catOpts) : ""}
        <div class="hint">Several samples — the contents of a loading series, two particle sizes — calibrate the unknowns together: one set of values must reproduce them all, which is what separates an interface resistance from a filler conductivity. Mark some as <b>Check</b> to hold them out: the calibrated model then predicts them. Every fitted sample is also predicted from the others alone (leave one out), with no further solve.</div></div></div>
      <div class="sec"><div class="sh">${I("surrogate")}Unknowns (up to 3)</div><div class="sb">${unk || '<div class="hint">No unknown yet.</div>'}
        <button class="btn sm" data-act="calAddU">${I("plus")}Add unknown</button>
        <div class="hint">Whatever theory, the data sheet or an MD/DFT result already gives is better entered in the case than calibrated: every extra unknown needs more measurements. Two unknowns from one measurement have a curve of solutions, not one — the identifiability check shows it before any solve.</div></div></div>
      ${theoryRows.length ? `<div class="sec"><div class="sh">${I("info")}Theory: phonon-limited interfacial resistance</div><div class="sb">
        ${tbl(["Filler", "DMM", "AMM", "Critical d"], theoryRows, "tight")}
        <div class="hint">DMM and AMM in m²K/W; critical diameter in µm, 2 R k<sub>m</sub> k<sub>p</sub> / (k<sub>p</sub> − k<sub>m</sub>) with the DMM value.</div>
        <div class="hint">Acoustic and diffuse mismatch models from the sound speeds (E, ν, ρ) and the matrix heat capacity (Swartz and Pohl 1989): the resistance of a perfect interface. Particles smaller than the critical diameter conduct worse than the matrix around them (Hasselman and Johnson 1987).</div></div></div>` : ""}
      <div class="sec"><div class="sh">${I("solver")}Settings</div><div class="sb">
        <div class="g2"><div><label class="f">RVE model uncertainty ± %</label><input type="number" step="any" min="0" data-calopt="model_unc" value="${esc(c.options.model_unc)}"></div>
        <div><label class="f">Refinement rounds</label><input type="number" min="0" max="6" data-calopt="refine_rounds" value="${esc(c.options.refine_rounds)}"></div></div>
        <div class="hint">The model uncertainty covers what one RVE realisation and its voxel size leave open (about 2 % for a converged RVE). Each refinement round solves the RVE at a few more parameter sets where the answer lies. A viscosity measurement adds the statistical error of its particle-dynamics runs.</div>
        <div class="row gap" style="margin-top:8px;flex-wrap:wrap"><button class="btn" data-act="calPreview">${I("checks")}Check identifiability</button><button class="btn primary" data-act="calRun">${I("play")}Calibrate on the RVE</button></div>
      </div></div>
      <div class="sec"><div class="sh">${I("runs")}Calibrations</div><div class="sb">${runs}</div></div>`;
  }
  function onCalField(e) {
    const t = e.target, c = CAL();
    if (t.dataset.cal) { c[t.dataset.cal] = t.value; calSave(); return; }
    if (t.dataset.calopt) { c.options[t.dataset.calopt] = t.value; calSave(); return; }
    if (t.dataset.calser && state.calSeries) { state.calSeries[t.dataset.calser] = t.value; return; }
    if (t.dataset.cm !== undefined) {
      const m = c.measurements[+t.dataset.cm];
      if (!m) return;
      if (t.dataset.cf) { m[t.dataset.cf] = t.value; if (t.dataset.cf === "property" && e.type === "change") renderLeft(); }
      else if (t.dataset.cs !== undefined) {
        const s = m.set[+t.dataset.cs];
        s.path = t.value;
        const x = (state.doeCat || []).find((q) => q.path === t.value);
        if (x && (s.value === "" || s.value === null || s.value === undefined)) s.value = x.current;
        if (e.type === "change") renderLeft();
      } else if (t.dataset.csv !== undefined) m.set[+t.dataset.csv].value = t.value;
      calSave();
      return;
    }
    if (t.dataset.cu !== undefined) {
      const u = c.unknowns[+t.dataset.cu];
      if (!u) return;
      const f = t.dataset.uf;
      if (f === "path") {
        const x = calCandidates().find((q) => q.path === t.value);
        if (x) { c.unknowns[+t.dataset.cu] = calUnknownFrom(x); calWithContact(+t.dataset.cu); }
        calSave(); renderLeft(); return;
      }
      u[f] = ["scale", "prior"].includes(f) ? t.value : t.value;
      calSave();
      if (["scale", "prior"].includes(f) && e.type === "change") renderLeft();
    }
  }
  function onCalClick(t) {
    const c = CAL();
    if (t.dataset.cmdel !== undefined) { c.measurements.splice(+t.dataset.cmdel, 1); calSave(); renderLeft(); return true; }
    if (t.dataset.cudel !== undefined) { c.unknowns.splice(+t.dataset.cudel, 1); calSave(); renderLeft(); return true; }
    if (t.dataset.csadd !== undefined) { c.measurements[+t.dataset.csadd].set.push({ path: "", value: "" }); calSave(); renderLeft(); return true; }
    if (t.dataset.csdel !== undefined) { const [i, k] = t.dataset.csdel.split(":").map(Number); c.measurements[i].set.splice(k, 1); calSave(); renderLeft(); return true; }
    if (t.dataset.curclink !== undefined) {
      const u = c.unknowns[+t.dataset.curclink], m = u && /^phases\.(\d+)\.r_int$/.exec(u.path);
      if (m) {
        const rc = `phases.${m[1]}.r_contact`;
        c.unknowns = c.unknowns.filter((x) => x.path !== rc);
        if (calContactFree(u.path, u)) u.links = (u.links || []).concat([{ path: rc, expr: "2*x" }]);
        calSave(); renderLeft();
      }
      return true;
    }
    if (t.dataset.curcsep !== undefined || t.dataset.curcadd !== undefined) {
      const i = +(t.dataset.curcsep ?? t.dataset.curcadd), u = c.unknowns[i], m = u && /^phases\.(\d+)\.r_int$/.exec(u.path);
      if (m) {
        const rc = `phases.${m[1]}.r_contact`;
        u.links = (u.links || []).filter((l) => l.path !== rc);
        if (c.unknowns.length >= 3) toast("At most three unknowns: remove one first.", 6000);
        else calWithContact(i);
        calSave(); renderLeft();
      }
      return true;
    }
    if (t.dataset.cutheory !== undefined) {
      const u = c.unknowns[+t.dataset.cutheory], th = calTheoryFor(u.path);
      if (th && th.kapitza && th.kapitza.dmm) {
        u.prior = "normal"; u.center = +th.kapitza.dmm.toPrecision(3); u.sigma_dec = 1; u.scale = "log";
        if (!(u.lo < u.center && u.center < u.hi)) { u.lo = +(u.center / 100).toPrecision(2); u.hi = +(u.center * 1e3).toPrecision(2); }
        calSave(); renderLeft();
      }
      return true;
    }
    return false;
  }
  /* ---- the calibration page (centre) ---- */
  function calUnknownTiles(us, ident) {
    return `<div class="tiles">` + us.map((u) => {
      const st = calStatus(u, ident);
      return `<div class="tile cal-${st.kind}"><div class="l">${esc(u.label)}</div>
        <div class="v">${st.kind === "none" || st.kind === "far" ? "—" : st.kind === "bound" ? (u.edge === "low" ? "≤ " + fmt(u.ci95[1]) : "≥ " + fmt(u.ci95[0])) : fmt(u.map)} <small>${esc(u.unit || "")}</small></div>
        <div class="d"><span class="calchip ${st.kind}">${st.tag}</span> ${st.text}</div></div>`;
    }).join("") + "</div>";
  }
  function calIdentHTML(ident, us) {
    if (!ident) return "";
    const lab = us.map((u) => u.label.split(": ").pop());
    const combo = (cb) => {
      const first = cb.weights.find((w) => Math.abs(w) >= 0.02) || 1;
      if (first < 0) cb = Object.assign({}, cb, { weights: cb.weights.map((w) => -w) });
      const terms = cb.weights.map((w, k) => Math.abs(w) < 0.02 ? "" : `${w < 0 ? "−" : "+"} ${Math.abs(w) === 1 ? "" : fmt(Math.abs(w)) + "·"}ln ${esc(lab[k])}`).filter(Boolean).join(" ").replace(/^\+ /, "");
      const f = cb.sigma_ln ? Math.exp(cb.sigma_ln) : null;
      return `<tr><td>${terms}</td><td>${cb.determined ? `<span class="calchip ok">to ×/÷ ${fmt(f)}</span>` : `<span class="calchip none">not determined</span>`}</td></tr>`;
    };
    const ci = ident.collinearity;
    return `<div class="box"><div class="bt">Identifiability <span class="hint">what these measurements can determine at the estimate</span></div>
      ${kv([["Collinearity index γ", ci === null || ci === undefined ? "—" : (ci > 1000 ? "> 1000" : fmt(ci))]])}
      <p class="hint">${ci === null || ci === undefined ? "" : ci > 15 ? "Not identifiable: a change of one unknown is compensated by the others." : ci > 10 ? "Borderline: the unknowns partly compensate each other." : "The unknowns act differently on the measurements: as a set they are identifiable."} Brun et al. (2001): above 10–15 a set is not identifiable.</p>
      <div class="tablewrap"><table class="grid"><tr><th>Combination of the unknowns</th><th>Fixed by the data (1σ)</th></tr>${(ident.combos || []).map(combo).join("")}</table></div>
      <div class="hint">The singular vectors of the measurement sensitivities: a combination the data fix to within a factor of a few is determined; the others are carried by the prior. Fixing one unknown by theory, or a measurement that responds to it differently (another particle size, another content), turns a combination into separate values.</div></div>`;
  }
  function calJointDraw(id, joint, us, marks) {
    if (!joint || !us || us.length < 2) return "";
    const pairs = joint.pairs || [{ a: 0, b: 1, x: joint.x, y: joint.y, p: joint.p }];
    return pairs.map((pr, k) => {
      const cid = `${id}${k}`;
      calDraws.push(() => CH.heat($("#" + cid), { x: pr.x, y: pr.y, p: pr.p, xlog: !!us[pr.a].log, ylog: !!us[pr.b].log,
        xlabel: `${us[pr.a].label} [${us[pr.a].unit || ""}]`, ylabel: `${us[pr.b].label} [${us[pr.b].unit || ""}]`,
        marks: (marks || []).map((m) => ({ x: m.v[pr.a], y: m.v[pr.b], label: m.label, color: m.color })) }));
      return `<div class="box"><div class="bt">Joint posterior <span class="hint">darker is more probable; a long valley is a trade-off the data cannot resolve</span></div>${canvas(cid, 300)}</div>`;
    }).join("");
  }
  // a table whose listed columns are numbers (right-aligned, monospace); the others are text
  function ctbl(head, rows, numCols) {
    const n = new Set(numCols);
    return `<div class="tablewrap"><table class="grid"><tr>${head.map((h, i) => `<th class="${n.has(i) ? "n" : ""}">${h}</th>`).join("")}</tr>` +
      rows.map((r) => `<tr>${r.map((c, i) => `<td class="${n.has(i) ? "n" : ""}">${c ?? "—"}</td>`).join("")}</tr>`).join("") + "</table></div>";
  }
  function calCondText(set) {
    const lab = (path) => ((state.doeCat || []).find((x) => x.path === path) || {}).label || path;
    return Object.entries(set || {}).map(([k, v]) => `${lab(k)} ${fmt(v)}`).join(", ") || "as the case";
  }
  // every parameter set the calibration solved: the values put in, what
  // followed them through links, and what each sample gave against its
  // measurement
  function calEvalHTML(r) {
    const us = r.unknowns, ms = r.measurements, d = r.design || {}, lk = d.links || [];
    const ev = d.evaluations || (d.points || []).map((v, i) => ({ stage: "", values: v, linked: [], results: (d.values || [])[i] || [] }));
    if (!ev.length) return "";
    const zOf = (y, m) => Math.log(y / m.measured) / Math.log(1 + (m.rel_unc || 0.05));
    const score = (e) => ms.reduce((a, m, k) => { const y = e.results[k]; return a + (y > 0 ? zOf(y, m) ** 2 : 1e9); }, 0);
    let best = 0;
    ev.forEach((e, i) => { if (score(e) < score(ev[best])) best = i; });
    const order = ev.map((_, i) => i);
    if (us.length === 1) order.sort((a, b) => ev[a].values[0] - ev[b].values[0] || a - b);
    const STAGE = { design: "initial design", check: "check at the estimate" };
    const stage = (t) => STAGE[t] || (t ? t.replace(/^round (\d+)$/, "refinement $1") : "—");
    const head = ["Set", "Solved in"].concat(us.map((u) => `${esc(u.label)}${u.unit ? ` [${esc(u.unit)}]` : ""}`),
      lk.map((l) => `${esc(l.label)} <span class="hint">= ${esc(l.expr)}</span>`),
      ms.map((m) => `${esc(m.label)} · ${esc((CAL_PROPS[m.property] || [m.property])[0])}${m.unit && m.unit !== "-" ? ` [${esc(m.unit)}]` : ""}<br><span class="hint">measured ${fmt(m.measured)} ± ${fmt(100 * m.rel_unc)} %</span>`));
    const rows = order.map((i) => {
      const e = ev[i];
      const res = ms.map((m, k) => {
        const y = e.results[k];
        if (!(y > 0)) return `<span class="hint">not solved</span>`;
        const dv = 100 * (y / m.measured - 1), inside = Math.abs(zOf(y, m)) <= 1;
        return `${fmt(y)} <span class="${inside ? "good" : "hint"}">(${dv >= 0 ? "+" : ""}${dv.toFixed(1)} %)</span>`;
      });
      const cells = [i + 1, stage(e.stage)].concat(e.values.map((v) => fmt(v)), (e.linked || []).map((v) => fmt(v)), res);
      const cls = [i === best ? "calbest" : "", e.stage === "check" ? "calchk" : ""].filter(Boolean).join(" ");
      return `<tr class="${cls}">${cells.map((c, j) => `<td class="${j >= 2 ? "n" : ""}">${c}</td>`).join("")}</tr>`;
    }).join("");
    // where the measurement lies against everything computed
    const span = ms.map((m, k) => {
      const ys = ev.map((e) => e.results[k]).filter((y) => y > 0);
      if (!ys.length) return "";
      const lo = Math.min(...ys), hi = Math.max(...ys), u = m.rel_unc || 0.05;
      const where = m.measured * (1 + u) < lo ? `<b class="bad">below every computed value</b>` : m.measured / (1 + u) > hi ? `<b class="bad">above every computed value</b>` : "inside the computed span";
      return `<li>${esc(m.label)}: computed ${fmt(lo)} … ${fmt(hi)} ${esc(m.unit || "")} over ${ys.length} sets; measured ${fmt(m.measured)} lies ${where}</li>`;
    }).join("");
    // one unknown: the response of each sample to it
    let charts = "";
    if (us.length === 1) {
      const u = us[0];
      charts = ms.map((m, k) => {
        const pts = order.map((i) => [ev[i].values[0], ev[i].results[k]]).filter((q) => q[1] > 0);
        const ser = [{ x: pts.map((q) => q[0]), y: pts.map((q) => q[1]), color: "#0b62c4", width: 2, marker: true, label: "RVE solves" },
          { x: [u.lo, u.hi], y: [m.measured, m.measured], color: "#d1242f", width: 1.8, dash: [6, 4], label: `measured ${fmt(m.measured)}` },
          { x: [u.lo, u.hi], y: [m.measured * (1 + m.rel_unc), m.measured * (1 + m.rel_unc)], color: "#d1242f", width: 1, dash: [2, 3] },
          { x: [u.lo, u.hi], y: [m.measured / (1 + m.rel_unc), m.measured / (1 + m.rel_unc)], color: "#d1242f", width: 1, dash: [2, 3] }];
        if (!u.unreached) ser.push({ x: [u.map, u.map], y: [Math.min(m.measured / 1.5, ...pts.map((q) => q[1])), Math.max(m.measured * 1.5, ...pts.map((q) => q[1]))], color: "#1a7f37", width: 1.4, dash: [1, 3], label: "estimate" });
        calDraws.push(() => CH.line($("#calResp" + k), { series: ser, xlog: !!u.log, xmin: u.lo, xmax: u.hi, xlabel: `${u.label} [${u.unit || ""}]`, ylabel: `${(CAL_PROPS[m.property] || [m.property])[0]}${m.unit && m.unit !== "-" ? " [" + m.unit + "]" : ""}` }));
        return `<div class="box"><div class="bt">${esc(m.label)}: response to ${esc(u.label)} <span class="hint">each point a full solve; dotted lines ± the measurement uncertainty</span></div>${canvas("calResp" + k, 240)}</div>`;
      }).join("");
    }
    return `${charts}<div class="box" style="grid-column:1/-1"><div class="bt">Every parameter set solved <span class="hint">${ev.length} sets · the values put in and what each sample gave; yellow = closest to the measurements, blue = the direct check at the estimate</span></div>
      <ul class="calspan">${span}</ul>
      <div class="tablewrap"><table class="grid"><tr>${head.map((h, i) => `<th class="${i >= 2 ? "nh" : ""}">${h}</th>`).join("")}</tr>${rows}</table></div>
      <div class="hint">The percentages are the deviation from the measured value, green within its uncertainty. ${lk.length ? "Linked entries follow the unknowns by their expressions. " : ""}The estimate comes from a surrogate fitted through these points; when it is not determined, this table shows what the ranges can and cannot reach.</div></div>`;
  }
  function calResultHTML(r) {
    const us = r.unknowns, ident = r.identifiability;
    const anyVal = r.measurements.some((m) => m.predicted);
    const meas = ctbl(["Sample", "Role", "Conditions", "Property", "Measured", "Solved at the estimate", "Deviation", "Surrogate", "Effective medium"].concat(anyVal ? ["Predicted (95 %)", "Predicted without it"] : []),
      r.measurements.map((m) => [esc(m.label), m.role === "check" ? '<b>Check</b>' : "Fit", esc(m.conditions ? (m.conditions.map((c) => `${c.label} ${fmt(c.value)}${c.unit && c.unit !== "-" ? " " + c.unit : ""}`).join(", ") || "as the case") : calCondText(m.set)),
        `${esc((CAL_PROPS[m.property] || [m.property])[0])} ${m.direction === "iso" ? "" : "(" + m.direction + ")"}`, `${fmt(m.measured)} ± ${fmt(100 * m.rel_unc)} %`,
        `<b>${fmt(m.direct)}</b> ${esc(m.unit)}${m.model === "particle dynamics" ? ` <span class="hint">particle dynamics${m.run_unc ? `, ± ${fmt(100 * m.run_unc)} %` : ""}</span>` : ""}`, `<span class="${Math.abs(m.residual_sigma) > 2 ? "bad" : ""}">${(100 * (m.direct / m.measured - 1)).toFixed(1)} % (${m.residual_sigma.toFixed(1)}σ)</span>`,
        fmt(m.surrogate), m.theory_k ? fmt(m.theory_k) : "—"].concat(anyVal ? [
          m.predicted ? `${fmt(m.predicted.median)} <span class="hint">${fmt(m.predicted.lo)} … ${fmt(m.predicted.hi)}</span>${m.check_sigma !== null && m.check_sigma !== undefined ? ` <span class="${Math.abs(m.check_sigma) > 2 ? "bad" : ""}">(${m.check_sigma.toFixed(1)}σ)</span>` : ""}` : "—",
          m.loo ? `${fmt(m.loo.median)} <span class="hint">${fmt(m.loo.lo)} … ${fmt(m.loo.hi)}</span> <span class="${Math.abs(m.loo_sigma) > 2 ? "bad" : ""}">(${(100 * (m.loo.median / m.measured - 1)).toFixed(1)} %, ${m.loo_sigma.toFixed(1)}σ)</span>` : "—"] : [])),
      [4, 5, 6, 7, 8].concat(anyVal ? [9, 10] : []));
    const series = calSeriesChart(r);
    us.forEach((u, j) => {
      const th = (u.theory || {});
      const ser = [{ x: u.marginal.x, y: u.marginal.p, color: "#0b62c4", width: 2.4, label: "Posterior" }];
      if (th.dmm) ser.push({ x: [th.dmm, th.dmm], y: [0, 1], color: "#8250df", dash: [5, 4], label: "DMM (perfect interface)" });
      if (th.amm) ser.push({ x: [th.amm, th.amm], y: [0, 1], color: "#bf8700", dash: [2, 3], label: "AMM" });
      if (u.prior === "normal" && u.center) ser.push({ x: [u.center, u.center], y: [0, 1], color: "#57606a", dash: [1, 3], label: "Prior centre" });
      calDraws.push(() => CH.line($("#calMarg" + j), { series: ser, xlog: !!u.log, xlabel: `${u.label} [${u.unit || ""}]`, ylabel: "Probability (relative)", ymin: 0, ymax: 1.05 }));
    });
    const marg = us.map((u, j) => `<div class="box"><div class="bt">${esc(u.label)} <span class="hint">MAP ${fmt(u.map)} · median ${fmt(u.median)} · 95 % ${fmt(u.ci95[0])} … ${fmt(u.ci95[1])} ${esc(u.unit || "")}</span></div>${canvas("calMarg" + j, 220)}</div>`).join("");
    const sug = (r.suggestions || []).length ? `<div class="box" style="grid-column:1/-1"><div class="bt">What to measure next <span class="hint">ranked by the information it adds (effective-medium model at the estimate)</span></div>
      ${ctbl(["Measurement", "Predicted k [W/m·K]", "Information gain"].concat(us.map((u) => `${esc(u.label.split(": ").pop())}: uncertainty ÷`)),
        r.suggestions.map((s) => [esc(s.label.replace(/^sample (\d+) with /, "Sample $1 with ")), fmt(s.predicted), fmt(s.gain)].concat(s.narrowing.map((v) => v ? fmt(v) : "—"))),
        [1, 2].concat(us.map((_, j) => 3 + j)))}
      <div class="hint">A gain near zero adds nothing; a factor above 2 in a column halves that unknown's uncertainty. Sizes and contents that change how much the interface matters separate it from the bulk values.</div></div>`
      : (r.suggestions_note ? `<div class="note" style="grid-column:1/-1">${esc(r.suggestions_note)}</div>` : "");
    const marks = [{ v: us.map((u) => u.map), label: "estimate", color: "#d1242f" }];
    return `<div class="calhead"><b>${esc(r.name)}</b> <span class="hint">RVE calibration · ${(r.design.evaluations || r.design.points).length} parameter sets solved · ${secs(r.elapsed_s)} · ${esc(r.created || "")}</span>
        <div class="grow"></div><button class="btn sm primary" data-act="calApply">${I("save")}Apply the estimates to the case</button></div>
      ${calUnknownTiles(us, ident)}
      ${(r.notes || []).map((n) => `<div class="note">${esc(n)}</div>`).join("")}
      <div class="rgrid">
        <div class="box" style="grid-column:1/-1"><div class="bt">Measurements against the RVE at the estimate</div>${meas}
          <div class="hint">"Solved at the estimate" is a direct RVE solve (a particle-dynamics run for a viscosity) with the calibrated values, not the surrogate. A deviation within about 2σ is a fit; larger means no value in the ranges explains that sample.${anyVal ? " \"Predicted\" carries the calibrated values with their uncertainty through the RVE surrogate (95 % interval); \"Predicted without it\" is the calibration of the other samples alone predicting this one (leave one out) — the test of a calibration on measurements it was not fitted to." : ""}</div></div>
        ${series}
        ${calEvalHTML(r)}
        ${marg}
        ${calJointDraw("calJoint", r.joint, us, marks)}
        ${calIdentHTML(ident, us)}
        ${sug}
        <div class="box"><div class="bt">Surrogate refinement</div>${tbl(["Round", "Parameter sets", "Surrogate error at the estimate (÷ measurement σ)", "Estimate"],
          (r.history || []).map((h) => [h.round, h.points, fmt(h.gp_sd_rel), h.map.map((v) => fmt(v)).join(", ")]))}</div>
      </div>`;
  }
  // measured, solved and predicted values over the one condition a series changes (a loading series)
  function calSeriesChart(r) {
    const ms = r.measurements || [];
    if (ms.length < 2) return "";
    const keys = new Set(ms.map((m) => Object.keys(m.set || {}).join("|")));
    if (keys.size !== 1) return "";
    const key = [...keys][0];
    if (!key || key.includes("|")) return "";
    const pts = ms.map((m) => ({ x: Number(m.set[key]), m })).filter((q) => isFinite(q.x)).sort((a, b) => a.x - b.x);
    if (pts.length < 2) return "";
    const cond = (ms[0].conditions || [])[0] || {};
    const unit = ms[0].unit || "";
    const fit = pts.filter((q) => q.m.role !== "check"), chk = pts.filter((q) => q.m.role === "check");
    const ser = [];
    if (pts.every((q) => q.m.predicted)) {
      ser.push({ x: pts.map((q) => q.x), y: pts.map((q) => q.m.predicted.median), color: "#0b62c4", width: 2.2, label: "Calibrated model (median)" });
      ser.push({ x: pts.map((q) => q.x), y: pts.map((q) => q.m.predicted.lo), color: "#0b62c4", width: 1, dash: [4, 3], label: "95 % interval" });
      ser.push({ x: pts.map((q) => q.x), y: pts.map((q) => q.m.predicted.hi), color: "#0b62c4", width: 1, dash: [4, 3] });
    }
    ser.push({ x: pts.map((q) => q.x), y: pts.map((q) => q.m.direct), color: "#1a7f37", width: 0, marker: true, label: "RVE solved at the estimate" });
    pts.forEach((q) => ser.push({ x: [q.x, q.x], y: [q.m.measured * (1 - q.m.rel_unc), q.m.measured * (1 + q.m.rel_unc)], color: q.m.role === "check" ? "#d1242f" : "#24292f", width: 1.4 }));
    if (fit.length) ser.push({ x: fit.map((q) => q.x), y: fit.map((q) => q.m.measured), color: "#24292f", width: 0, marker: true, label: "Measured (fit)" });
    if (chk.length) ser.push({ x: chk.map((q) => q.x), y: chk.map((q) => q.m.measured), color: "#d1242f", width: 0, marker: true, label: "Measured (check, held out)" });
    const loo = pts.filter((q) => q.m.loo);
    if (loo.length) ser.push({ x: loo.map((q) => q.x), y: loo.map((q) => q.m.loo.median), color: "#bf3989", width: 0, marker: true, label: "Predicted without it" });
    calDraws.push(() => CH.line($("#calSeriesCh"), { series: ser, xlabel: `${cond.label || key}${cond.unit && cond.unit !== "-" ? " [" + cond.unit + "]" : ""}`, ylabel: `${(CAL_PROPS[ms[0].property] || [ms[0].property])[0]} [${unit}]` }));
    return `<div class="box" style="grid-column:1/-1"><div class="bt">The series <span class="hint">measured (± its uncertainty) against the calibrated model over ${esc(cond.label || key)}</span></div>${canvas("calSeriesCh", 280)}</div>`;
  }
  function calPreviewHTML(p) {
    if (!p.available) return `<div class="note">Effective-medium preview: ${esc(p.reason || "not available")}</div>`;
    const us = p.unknowns;
    return `<div class="calhead"><b>Identifiability check</b> <span class="hint">instant, on the ${esc(p.model)}; model uncertainty ±${fmt(100 * p.model_unc)} %</span></div>
      ${calUnknownTiles(us, p.identifiability)}
      ${(p.notes || []).map((n) => `<div class="note">${esc(n)}</div>`).join("")}
      <div class="rgrid">${calIdentHTML(p.identifiability, us)}${calJointDraw("calPJoint", p.joint, us, [{ v: us.map((u) => u.map), label: "estimate", color: "#d1242f" }])}</div>
      <div class="hint">This uses a mean-field model, not the RVE: it is quick and says whether the problem is well posed. The RVE calibration then resolves the particle arrangement, contacts and the real interface area.</div>`;
  }
  function renderCal() {
    const body = $("#calBody");
    if (!body) return;
    const c = CAL();
    calDraws = [];
    let html = "";
    if (c.busy) html += `<div class="note">Checking…</div>`;
    if (c.result) html += calResultHTML(c.result);
    if (c.preview) html += (c.result ? '<hr class="sep">' : "") + calPreviewHTML(c.preview);
    if (!html) html = `<div class="empty">${I("calibrate")}<div><b>Calibration of unknown material values</b><br>
      1 · In the Calibration tab, enter the measured samples (the case, or the case with another content or particle size) and their measured values.<br>
      2 · Choose up to three unknowns — an interfacial resistance, a contact resistance, a filler's conductivity — with their ranges. Theory values are shown where theory has them.<br>
      3 · "Check identifiability" says in a second whether the measurements can determine the unknowns at all; "Calibrate on the RVE" then finds them with full RVE solves.</div></div>`;
    body.innerHTML = html;
    setTimeout(() => calDraws.forEach((f) => { try { f(); } catch (e) { console.warn(e); } }), 20);
  }

  async function loadDoeCatalogue() {
    try { state.doeCat = await api("POST", "/api/doe/parameters", state.form); } catch (e) { state.doeCat = []; }
  }

  /* Linked inputs (mpsim/links.py). A DOE parameter or a calibration unknown
     can set further entries of the form: the same value ("x"), a ratio
     ("0.8*x"), or a function of all factors ("sqrt(x1*x2)"). Two grades of
     one filler then share one interfacial resistance, one conductivity, one
     contact resistance - one factor instead of two, and they cannot drift
     apart. The server parses and checks the expressions (one parser for the
     editor, the study and the calibration); the editor shows the range each
     linked entry takes. */
  function linkFactors(kind) {
    return kind === "cal" ? CAL().unknowns : state.doe.parameters;
  }
  function linkTargets(kind) {
    return kind === "cal" ? calCandidates() : (state.doeCat || []);
  }
  function linkSuggestions(kind, f) {
    // the same entry of the other fillers, those of the same material first
    const m = /^phases\.(\d+)\.(.+)$/.exec(f.path || "");
    if (!m) return [];
    const ph = state.form.phases || [], i = +m[1], rest = m[2];
    const cat = new Set(linkTargets(kind).map((c) => c.path));
    const taken = new Set(linkFactors(kind).map((x) => x.path).concat((f.links || []).map((l) => l.path)));
    const mine = (ph[i] || {}).material_id;
    return ph.map((q, j) => ({ j, q })).filter(({ j }) => j !== i && cat.has(`phases.${j}.${rest}`) && !taken.has(`phases.${j}.${rest}`))
      .sort((a, b) => (b.q.material_id === mine) - (a.q.material_id === mine))
      .map(({ j, q }) => ({ path: `phases.${j}.${rest}`, name: q.name || `Phase ${j + 1}`, same: q.material_id === mine }));
  }
  function linksHTML(kind, i, f) {
    const cat = linkTargets(kind);
    const groups = {};
    cat.forEach((c) => { (groups[c.group || "Entries"] = groups[c.group || "Entries"] || []).push(c); });
    const own = new Set(linkFactors(kind).map((x) => x.path));
    const opts = (sel) => `<option value="">— choose an entry —</option>` + Object.entries(groups).map(([g, items]) => `<optgroup label="${esc(g)}">` +
      items.filter((c) => !own.has(c.path) || c.path === sel).map((c) => `<option value="${esc(c.path)}" ${c.path === sel ? "selected" : ""}>${esc(c.label)}${c.unit ? ` [${esc(c.unit)}]` : ""}</option>`).join("") + "</optgroup>").join("");
    const rows = (f.links || []).map((ln, k) => `<div class="lrow">
        <select data-ln="${kind}:${i}:${k}" data-lnf="path" title="The entry that follows">${opts(ln.path)}</select>
        <div class="lexpr"><span>=</span><input class="mono" data-ln="${kind}:${i}:${k}" data-lnf="expr" value="${esc(ln.expr || "x")}" placeholder="x" spellcheck="false" title="x: this factor; x1, x2 ...: the factors in order; + - * / ^, sqrt, exp, log, log10, min, max, abs, pi"><button class="btn xs" data-lndel="${kind}:${i}:${k}" title="Remove this link">${I("delete")}</button></div>
        <div class="lprev hint" data-lnprev="${kind}:${i}:${k}"></div></div>`).join("");
    const sug = linkSuggestions(kind, f);
    return `<div class="links">
        <div class="lhead">Linked inputs <span class="hint">entries set with x${i + 1}</span></div>${rows}
        <div class="row wrap lbtns">${sug.map((x) => `<button class="btn xs" data-lnadd="${kind}:${i}" data-lnpath="${esc(x.path)}" title="${esc(x.name)} takes the same value${x.same ? " (same material)" : ""}">${I("plus")}${esc(x.name)}${x.same ? " · same material" : ""}</button>`).join("")}
          <button class="btn xs" data-lnadd="${kind}:${i}">${I("plus")}Link an entry</button></div></div>`;
  }
  let linkTimer = null;
  function scheduleLinkPreview(kind) {
    clearTimeout(linkTimer);
    linkTimer = setTimeout(() => linkPreview(kind), 250);
  }
  async function linkPreview(kind) {
    const fs = linkFactors(kind);
    if (!fs.some((f) => (f.links || []).length)) return;
    const factors = fs.map((f) => (kind === "cal"
      ? { path: f.path, lo: Number(f.lo), hi: Number(f.hi), scale: f.scale, links: (f.links || []).filter((l) => l.path) }
      : { path: f.path, min: Number(f.min), max: Number(f.max), scale: f.scale, links: (f.links || []).filter((l) => l.path) }));
    let r;
    try { r = await api("POST", "/api/links/preview", { kind, form: state.form, factors }); } catch (e) { return; }
    const cat = linkTargets(kind);
    fs.forEach((f, i) => {
      let k2 = 0;
      (f.links || []).forEach((ln, k) => {
        const el = $(`[data-lnprev="${kind}:${i}:${k}"]`);
        if (!el) return;
        if (!ln.path) { el.textContent = ""; return; }
        const res = (r.links || []).filter((x) => x.factor === i)[k2++];
        const unit = (cat.find((c) => c.path === ln.path) || {}).unit || "";
        const errs = (r.errors || []).filter((m) => m.includes(ln.path));
        if (res && res.error) { el.innerHTML = `<span class="bad">${esc(res.error)}</span>`; return; }
        if (errs.length) { el.innerHTML = `<span class="bad">${esc(errs[0])}</span>`; return; }
        if (res) el.textContent = `→ ${fmt(res.lo)}${res.hi !== res.lo ? " … " + fmt(res.hi) : ""} ${unit && unit !== "-" ? unit : ""}`;
      });
    });
  }
  function onLinkField(e) {
    const t = e.target, [kind, i, k] = t.dataset.ln.split(":");
    const f = linkFactors(kind)[+i];
    if (!f || !f.links || !f.links[+k]) return;
    f.links[+k][t.dataset.lnf] = t.value;
    if (kind === "cal") calSave();
    if (t.dataset.lnf === "path" && e.type === "change") renderLeft();
    scheduleLinkPreview(kind);
  }
  function onLinkClick(t) {
    if (t.dataset.lnadd !== undefined) {
      const [kind, i] = t.dataset.lnadd.split(":");
      const f = linkFactors(kind)[+i];
      if (!f) return true;
      (f.links = f.links || []).push({ path: t.dataset.lnpath || "", expr: "x" });
      if (kind === "cal") calSave();
      renderLeft(); scheduleLinkPreview(kind);
      return true;
    }
    if (t.dataset.lndel !== undefined) {
      const [kind, i, k] = t.dataset.lndel.split(":");
      const f = linkFactors(kind)[+i];
      if (f && f.links) f.links.splice(+k, 1);
      if (kind === "cal") calSave();
      renderLeft(); scheduleLinkPreview(kind);
      return true;
    }
    return false;
  }
  function doeAddParam() {
    const used = new Set(state.doe.parameters.map((p) => p.path));
    const cand = state.doeCat.find((c) => !used.has(c.path) && Number(c.current) > 0) || state.doeCat.find((c) => !used.has(c.path));
    if (!cand) { toast("No parameter is available for this case."); return; }
    state.doe.parameters.push(paramFrom(cand));
    renderLeft();
  }
  function paramFrom(c) {
    const v = Number(c.current);
    const base = isFinite(v) && v !== 0 ? Math.abs(v) : 1;
    return { path: c.path, label: c.label, unit: c.unit, min: +(base * 0.5).toPrecision(3), max: +(base * 1.5).toPrecision(3), steps: 3, scale: "lin" };
  }
  function doeCaseCount() {
    const ps = state.doe.parameters.filter((p) => p.path);
    if (!ps.length) return 0;
    if (state.doe.design === "lhs") return Math.max(2, +state.doe.samples || 2);
    const lv = ps.map((p) => doeHasValues(p) ? Math.min(p.values.length, 24) : Math.max(1, Math.min(+p.steps || 1, 24)));
    if (state.doe.design === "oat") return 1 + lv.reduce((s, n) => s + Math.max(n - 1, 0), 0);
    return lv.reduce((s, n) => s * n, 1);
  }
  function leftDoe() {
    const d = state.doe;
    const groups = {};
    state.doeCat.forEach((c) => { (groups[c.group] = groups[c.group] || []).push(c); });
    const opts = (sel) => Object.entries(groups).map(([g, items]) => `<optgroup label="${esc(g)}">` +
      items.map((c) => `<option value="${esc(c.path)}" ${c.path === sel ? "selected" : ""}>${esc(c.label)}${c.unit ? ` [${esc(c.unit)}]` : ""}</option>`).join("") + "</optgroup>").join("");
    const params = d.parameters.map((p, i) => `<div class="param">
        <div class="prow1"><span class="sym" title="The symbol of this parameter in link expressions">x${i + 1}</span><select data-pi="${i}" data-pf="path">${opts(p.path)}</select><button class="btn sm danger" data-pdel="${i}" title="Remove this parameter">${I("delete")}</button></div>
        ${doeHasValues(p) ? `<div class="prow2"><div style="grid-column:1/-1"><label>Values <span class="u">comma-separated, each a case</span></label><input type="text" data-pi="${i}" data-pf="values" value="${esc(p.values.join(", "))}"></div></div>`
          : `<div class="prow2">
          <div><label>Minimum</label><input type="number" step="any" data-pi="${i}" data-pf="min" value="${p.min ?? ""}"></div>
          <div><label>Maximum</label><input type="number" step="any" data-pi="${i}" data-pf="max" value="${p.max ?? ""}"></div>
          <div><label>Levels</label><input type="number" min="1" max="24" data-pi="${i}" data-pf="steps" value="${p.steps ?? ""}"></div>
          <div><label>Spacing</label><select data-pi="${i}" data-pf="scale"><option value="lin" ${p.scale !== "log" ? "selected" : ""}>Linear</option><option value="log" ${p.scale === "log" ? "selected" : ""}>Logarithmic</option></select></div>
        </div>`}
        <div class="row" style="margin-top:2px"><button class="btn xs" data-pmode="${i}" title="${doeHasValues(p) ? "Spread the levels evenly between a minimum and a maximum" : "Give the levels one by one (uneven levels, as measured samples)"}">${doeHasValues(p) ? "Use a range" : "List the values"}</button></div>${linksHTML("doe", i, p)}</div>`).join("");
    const n = doeCaseCount();
    const an = Object.keys(state.form.analyses || {}).filter((k) => state.form.analyses[k] && AN[k]);
    const studies = state.doeList.map((s) => {
      const c = s.counts || {};
      const st = c.running ? "running" : (c.done === s.n_cases ? "done" : (c.failed ? "failed" : "queued"));
      return `<div class="run ${s.id === state.doeId ? "on" : ""}" data-doeopen="${s.id}"><i class="dot ${st}"></i>
        <div class="nm">${esc(s.name)}<small>${s.n_cases} cases · ${Object.entries(c).map(([k, v]) => `${v} ${STATE[k] || k}`).join(" · ") || "queued"}</small></div><div class="acts"></div></div>`;
    }).join("") || '<div class="hint">No study yet.</div>';
    if (d.parameters.some((p) => (p.links || []).length)) setTimeout(() => linkPreview("doe"), 0);
    return `<div class="sec"><div class="sh">${I("preset")}New study</div><div class="sb">
        <div class="hint">The current case is the base: its material, structure, domain and the ${an.length} selected analyses (${an.map((k) => AN[k].title).join(", ") || "none"}) apply to every case.</div>
        <label class="f">Study name</label><input data-doe="name" value="${esc(d.name || (state.form.name + " · DOE"))}">
        <label class="f">Parameters</label>${params || '<div class="hint">No parameter yet. "Add parameter" takes the current value of the case as the centre of its range.</div>'}
        <div class="row gap" style="margin-top:6px"><button class="btn sm" data-act="doeAdd">${I("plus")}Add parameter</button>${d.parameters.length ? '<button class="btn sm" data-act="doeClear">Clear</button>' : ""}</div>
        <label class="f">Design</label><select data-doe="design">
          <option value="full" ${d.design === "full" ? "selected" : ""}>Full factorial (every combination)</option>
          <option value="oat" ${d.design === "oat" ? "selected" : ""}>One factor at a time</option>
          <option value="lhs" ${d.design === "lhs" ? "selected" : ""}>Latin hypercube</option></select>
        ${d.design === "lhs" ? `<div class="g2"><div><label class="f">Samples</label><input type="number" min="2" max="64" data-doe="samples" value="${d.samples}"></div>
          <div><label class="f">Random seed</label><input type="number" min="0" data-doe="seed" value="${d.seed}"></div></div>` : ""}
        ${(() => {
          const pl = state.plan && state.plan.plan, rv = state.form.rve;
          const vVar = d.parameters.some((p) => p.path === "rve.voxel_um"), lVar = d.parameters.some((p) => p.path === "rve.L_um" || p.path === "rve.N");
          const dom = `<span data-live="doedom">${doeDomHtml()}</span>`;
          return `<label class="f">RVE edge of the cases</label><select data-doe="edge" ${lVar ? "disabled" : ""}>
              <option value="fixed" ${!["adaptive", "own"].includes(d.edge) ? "selected" : ""}>Fixed: the Domain's edge for every case (default)</option>
              <option value="adaptive" ${d.edge === "adaptive" ? "selected" : ""}>Adaptive: each case's own edge at the Domain's accuracy level</option>
              <option value="own" ${d.edge === "own" ? "selected" : ""}>Own grid: each case's edge and voxel at the Domain's accuracy level</option></select>
            <div class="hint">The Domain tab applies to every case as it is: <b>${dom}</b>; arrangement, dispersion and realisations as set there.
              ${vVar ? "The voxel size is a parameter of the study and takes its values." : d.edge === "own" ? "The voxel size is planned for each case's smallest particle, for studies that vary a particle size (a voxel planned for the base under-resolves the small ones)." : "The voxel size stays the Domain's in every case; it changes only as a parameter of the study."}
              ${lVar ? "The edge is a parameter of the study and takes its values." : ["adaptive", "own"].includes(d.edge) ? "Each case's edge is planned for its own particles (a larger filler, a larger RVE)." : "So the cases differ only in the parameters varied."}</div>`;
        })()}
        <div class="note ${n > 64 ? "bad" : ""}">${n} case${n === 1 ? "" : "s"}${n > 64 ? " — at most 64 are accepted" : " will be queued"}. Each case is a complete run with its own result, figures and report.</div>
        <button class="btn primary" data-act="doeCreate" ${n < 1 || n > 64 ? "disabled" : ""}>${doeCreateLabel()}</button>
      </div></div>
      <div class="sec"><div class="sh">${I("runs")}Studies</div><div class="sb">${studies}</div></div>`;
  }
  async function doeCreate() {
    const d = state.doe;
    if (!d.parameters.length) { toast("At least one parameter is required."); return; }
    const body = {
      name: d.name || (state.form.name + " · DOE"), design: d.design, samples: +d.samples || 12, seed: +d.seed || 1,
      // a parameter given as a list of values keeps it (Smith's four loadings): the study takes them as they are
      parameters: d.parameters.map((p) => Object.assign({ path: p.path, label: p.label, unit: p.unit, scale: p.scale,
        links: (p.links || []).filter((l) => l.path).map((l) => ({ path: l.path, expr: (l.expr || "x").trim() || "x" })) },
        doeHasValues(p) ? { values: p.values.map(Number), min: Math.min(...p.values.map(Number)), max: Math.max(...p.values.map(Number)), steps: p.values.length }
          : { min: +p.min, max: +p.max, steps: +p.steps })),
      form: clone(state.form),
    };
    body.grid = { edge: ["adaptive", "own"].includes(d.edge) ? d.edge : "fixed" };
    const ahead = (state.jobs || []).filter((j) => ["running", "queued"].includes(j.state)).length;
    try {
      const res = await api("POST", "/api/doe", body);
      toast(ahead
        ? `Added to the queue: the study "${esc(body.name)}", ${res.n_cases} case${res.n_cases === 1 ? "" : "s"} behind the ${ahead} run${ahead === 1 ? "" : "s"} under way or waiting; they start when a place and their memory are free.`
        : `The study has been created: ${res.n_cases} runs queued.`, ahead ? 7000 : 4000);
      await loadDoeList();
      await openDoe(res.id);
      setCenter("doe");
      pollRuns();
    } catch (err) { toast("The study could not be created:\n" + err.message, 8000); }
  }
  const doeCreateLabel = () => (anyLive() ? `${I("plus")}Add the study to the queue` : `${I("play")}Create study and queue runs`);
  async function loadDoeList() {
    try { state.doeList = await api("GET", "/api/doe"); } catch (e) { return; }
    if (!state.doeId && state.doeList.length) state.doeId = state.doeList[0].id;
    if (state.tab === "doe" || state.tab === "optimization" || state.tab === "sensitivity") renderLeft();
    if (state.center === "opt") renderOpt();
    if (state.center === "sa") renderSA();
  }
  async function openDoe(id) {
    if (!id) return;
    if (id !== state.doeId) { state.sa.data = null; state.sa.overview = null; state.sa.inputs = null; }
    try { state.doeData = await api("GET", "/api/doe/" + id); state.doeId = id; }
    catch (err) { toast("The study could not be loaded: " + err.message); return; }
    // the list beside it: its counts are those of the cases just read (it kept those of the moment the study was made)
    const li = (state.doeList || []).find((s) => s.id === id);
    if (li) li.counts = state.doeData.rows.reduce((c, r) => { if (r.state) c[r.state] = (c[r.state] || 0) + 1; return c; }, {});
    if (state.center === "doe") renderDoe();
    if (state.center === "opt") renderOpt();
    if (state.center === "sa") renderSA();
    if (state.tab === "doe" || state.tab === "optimization" || state.tab === "sensitivity") renderLeft();
  }
  async function pollDoe() {
    if (!state.doeId || !state.doeData) return;
    const busy = state.doeData.rows.some((r) => ["running", "queued"].includes(r.state));
    if (!busy && state.center !== "doe") return;
    if (busy) await openDoe(state.doeId);
  }
  /* Every input and every response of a study, either of them on either axis,
     with a third on the colour and a fourth on the size. A fixed set of charts
     answers the questions it was built for; this answers the ones that come up. */
  function scatterFields(d) {
    return [
      ...d.parameters.map((p) => ({ key: "p:" + p.path, label: p.label + (p.unit ? ` [${p.unit}]` : ""),
                                    get: (r) => r.values[p.path] })),
      ...d.metrics.map((m) => ({ key: "m:" + m.key, label: m.label + (m.unit && m.unit !== "-" ? ` [${m.unit}]` : ""),
                                 get: (r) => r.metrics[m.key] })),
    ];
  }
  function drawScatter(d) {
    if (!d) return;
    const fields = scatterFields(d), sc = state.scatter;
    if (!fields.length) return;
    const has = (k) => fields.some((f) => f.key === k);
    if (!has(sc.x)) sc.x = fields[0].key;
    // the first response that is a property, not a realised content. A study whose cases have no results yet has
    // only its factors: the choice made then is the program's, not the user's, and is made again once results come
    // (it stayed on the factor itself, x against x, after a study had run)
    if (!has(sc.y) || sc.yAuto) {
      // the response that moves most over the finished cases (a density that every case shares says nothing)
      const spread = (f) => {
        const v = d.rows.map((r) => +f.get(r)).filter((x) => Number.isFinite(x));
        if (v.length < 2) return -1;
        const lo = Math.min(...v), hi = Math.max(...v), m = v.reduce((a, b) => a + Math.abs(b), 0) / v.length;
        return m > 0 ? (hi - lo) / m : 0;
      };
      const props = fields.filter((f) => f.key.startsWith("m:") && !f.key.startsWith("m:real_"));
      const best = props.slice().sort((a, b) => (spread(b) - (b.key === "m:density" ? 1 : 0)) - (spread(a) - (a.key === "m:density" ? 1 : 0)))[0];
      const resp = best || fields.find((f) => f.key.startsWith("m:"));
      sc.y = (resp || fields[fields.length - 1]).key;
      sc.yAuto = !resp || spread(resp) <= 0;
    }
    if (sc.c && !has(sc.c)) sc.c = "";
    if (sc.s && !has(sc.s)) sc.s = "";
    const fill = (id, cur, none) => {
      const el = $(id);
      if (!el) return;
      el.innerHTML = (none ? `<option value="">${none}</option>` : "")
        + fields.map((f) => `<option value="${esc(f.key)}" ${f.key === cur ? "selected" : ""}>${esc(f.label)}</option>`).join("");
      // assigned rather than added, so re-rendering cannot stack listeners
      el.onchange = () => {
        state.scatter[id.slice(3).toLowerCase()] = el.value;
        if (id === "#scY") state.scatter.yAuto = false;
        drawScatter(state.doeData);
      };
    };
    fill("#scX", sc.x); fill("#scY", sc.y);
    fill("#scC", sc.c, "— none —"); fill("#scS", sc.s, "— none —");
    const F = (k) => fields.find((f) => f.key === k);
    const fx = F(sc.x), fy = F(sc.y), fc = F(sc.c), fs = F(sc.s);
    const cv = $("#doeScatter");
    if (!cv || !fx || !fy) return;
    const pts = d.rows.filter((r) => r.state === "done").map((r) => ({
      x: +fx.get(r), y: +fy.get(r),
      c: fc ? +fc.get(r) : NaN, s: fs ? +fs.get(r) : NaN, label: r.label }));
    CH.bubble(cv, { points: pts, xlabel: fx.label, ylabel: fy.label, clabel: fc ? fc.label : "" });
  }

  /* The DOE page is built once per study and set of columns. While the study runs (a refresh every 5 s) only
     what changed is replaced - the tiles, the buttons, the notes, the rows of the Cases table, the charts once a
     case finishes - so the table keeps its scroll and its columns their widths. Rebuilding the whole page put
     the table back at its top-left corner every 5 s and shifted the columns as values came in. */
  function renderDoe() {
    const el = $("#doeBody"), sel = $("#doeSel");
    const opts = state.doeList.map((s) => `<option value="${s.id}" ${s.id === state.doeId ? "selected" : ""}>${esc(s.name)} (${s.n_cases})</option>`).join("") || '<option value="">No study</option>';
    if (sel._html !== opts) { sel.innerHTML = opts; sel._html = opts; }
    const d = state.doeData;
    if (!d) {
      el._doe = null;
      el.innerHTML = `<div class="empty">${I("preset")}<div><b>No DOE study is selected.</b><br>The DOE tab in the ribbon creates a study from the current case.</div></div>`;
      $("#doeInfo").textContent = "";
      return;
    }
    const counts = {};
    d.rows.forEach((r) => (counts[r.state] = (counts[r.state] || 0) + 1));
    const design = { full: "full factorial", oat: "one factor at a time", lhs: "Latin hypercube" }[d.design] || d.design;
    const g = d.grid || {};
    const grid = g.edge ? `${g.film ? `thin film ${fmt(g.T_um)} µm · ` : ""}${g.edge === "own" ? "edge and voxel planned per case" : `${g.edge === "adaptive" ? "edge adapted per case" : `edge ${fmt(g.L_um)} µm`} · voxel ${fmt(g.voxel_um)} µm (Domain)`}`
      : g.mode === "fixed" ? `fixed grid ${g.N}³ (${fmt(g.L_um)} µm, voxel ${fmt(g.voxel_um)} µm)` : `grid adaptive per case${g.quality ? ` (${g.quality})` : ""}`;
    const info = `${d.name} · ${d.n_cases} cases · ${design} · ${grid}`;
    if ($("#doeInfo").textContent !== info) $("#doeInfo").textContent = info;
    const tile = (l, v, dd) => `<div class="tile"><div class="l">${l}</div><div class="v">${v}</div><div class="d">${dd || ""}</div></div>`;
    const elapsed = d.rows.reduce((s, r) => s + (r.elapsed_s || 0), 0);
    const nbad = (counts.failed || 0) + (counts.stopped || 0) + (counts.missing || 0);
    // what each case really holds (the generated structure) beside what was
    // asked for: right after the inputs, a cell marked where it differs from
    // the target by more than 2 % - a dense packing can fall short of it
    const realM = d.metrics.filter((m) => m.realised), propM = d.metrics.filter((m) => !m.realised);
    const allM = [...realM, ...propM], chartM = [...propM.slice(0, 6), ...realM.slice(0, 2)];
    const devOf = (r, m) => {
      const t = (r.targets || {})[m.key], v = r.metrics[m.key];
      return t && v !== undefined && v !== null ? Math.abs(v - t) / Math.abs(t) : 0;
    };
    // fixed column widths (headers wrap): the columns no longer shift as progress bars give way to values, and
    // the number and the case stay at the left while the table scrolls sideways
    const head = [["#", "sl0"], ["Case", "sl1"], ["State", ""], ...d.parameters.map((p) => [`${p.label}${p.unit ? ` [${p.unit}]` : ""}`, "n"]),
                  ...allM.map((m) => [`${m.label}${m.unit && m.unit !== "-" ? ` [${m.unit}]` : ""}`, m.realised ? "n real" : "n"])];
    const widths = [36, 150, 86, ...d.parameters.map(() => 96), ...allM.map(() => 100)];
    const rows = d.rows.map((r, i) => {
      const cells = [String(i + 1), esc(r.label),
        r.state === "running" ? `<div class="bar"><div style="width:${Math.round(100 * r.progress)}%"></div></div>` : (STATE[r.state] || r.state)];
      d.parameters.forEach((p) => cells.push(fmt(r.values[p.path])));
      realM.forEach((m) => {
        const t = (r.targets || {})[m.key], dv = devOf(r, m);
        cells.push(r.metrics[m.key] === undefined ? "—" : `<span class="${dv > 0.02 ? "dev" : ""}" title="${t ? `target ${fmt(t)}, ${dv >= 0.0005 ? (100 * dv).toFixed(1) + " % off" : "reached"}` : ""}">${fmt(r.metrics[m.key])}</span>`);
      });
      propM.forEach((m) => cells.push(fmt(r.metrics[m.key])));
      return `<tr class="doerow ${r.state}" data-doerun="${r.job_id}">${cells.map((c, k) => `<td class="${k > 1 ? "n" : ""}${k === 0 ? "sl0" : ""}${k === 1 ? "case sl1" : ""}${k >= 3 + d.parameters.length && k < 3 + d.parameters.length + realM.length ? " real" : ""}"${k === 1 ? ` title="${esc(r.label)}"` : ""}>${c}</td>`).join("")}</tr>`;
    });
    let worst = 0, nOff = 0;
    d.rows.forEach((r) => { const w = Math.max(0, ...realM.map((m) => devOf(r, m))); worst = Math.max(worst, w); nOff += w > 0.02; });
    const realNote = nOff ? `<div class="note">In ${nOff} case${nOff === 1 ? "" : "s"} the generated structure differs from what the case asked for by more than 2 % (up to ${(100 * worst).toFixed(1)} %, marked ▲): a content the packing could not fit at these settings, or particles placed smaller or larger than the size given. The <b>realised</b> columns give what each case really holds; read the results against them (they can also be chosen as a scatter axis).</div>` : "";
    const scatterBox = `<div class="box" style="grid-column:1/-1"><div class="bt">Scatter<div class="grow"></div>
        <span class="hint">the selectors above the page choose what each axis, the colour and the size show</span></div>
      ${canvas("doeScatter", 360)}</div>`;
    const charts = scatterBox + chartM.map((m) => `<div class="box"><div class="bt">${esc(m.label)}${m.unit && m.unit !== "-" ? ` <span class="hint">${esc(m.unit)}</span>` : ""}</div>${canvas("doe_" + m.key.replace(/[^A-Za-z0-9_-]/g, "_"), 250)}</div>`).join("");
    // why the queued cases wait (a free place or memory), from the run list
    const live = (counts.running || 0) + (counts.queued || 0);
    const waitJob = (state.jobs || []).find((j) => j.doe === state.doeId && j.state === "queued" && j.wait);
    const waitTxt = waitJob ? waitJob.wait.replace(/^\d+ ahead · /, "") : "";
    const tilesHtml = `${tile("Cases", d.n_cases, design)}${tile("Completed", counts.done || 0, "")}${tile("Running / queued", `${counts.running || 0} / ${counts.queued || 0}`, "")}
        ${tile("Failed / stopped", `${counts.failed || 0} / ${counts.stopped || 0}`, "")}${tile("Total solver time", secs(elapsed), "")}`;
    const btnsHtml = `${live ? `<button class="btn sm danger" data-doestop="${state.doeId}" title="Stop the running and queued cases of this study now">${I("stop")}Stop study</button>` : ""}${nbad ? `<button class="btn sm" data-doeretry title="Queue these cases again with their own values; the study then points at the new runs">${I("run")}Re-run ${nbad} failed case${nbad === 1 ? "" : "s"}</button>` : ""}`;
    // below the table, so that a note coming and going does not move it
    const rebuiltNote = d.rebuilt ? `<div class="note">This study was rebuilt from its runs (a folder opened in Runs held no study file): its factors are read from the names of the cases and traced to the inputs of each run${d.parameters.some((p) => p.path.startsWith("_label.")) ? "; a factor that could not be traced is shown as named, and no cases can be added" : ""}.</div>` : "";
    const notesHtml = `${waitTxt ? `<div class="note">Queued cases: ${esc(waitTxt)}. The memory for runs side by side is set in Home → Machine.</div>` : ""}${realNote}${rebuiltNote}`;
    const sig = `${d.id}|${head.map((h) => h[0]).join("|")}`;
    const chartSig = JSON.stringify(d.rows.map((r) => (r.state === "done" ? [r.values, r.metrics] : 0)));
    const st = el._doe;
    const put = (id, html) => { const e = $(id, el); if (e && e._html !== html) { e.innerHTML = html; e._html = html; } };
    if (st && st.sig === sig && st.n === rows.length) {
      put("#doeTiles", tilesHtml); put("#doeBtns", btnsHtml); put("#doeNotes", notesHtml);
      const trs = $$("#doeTab tr.doerow", el);
      rows.forEach((h, i) => { if (st.rows[i] !== h && trs[i]) trs[i].outerHTML = h; });
      st.rows = rows;
      if (st.chartSig !== chartSig) { st.chartSig = chartSig; drawDoeCharts(d, chartM); }
      return;
    }
    const tw0 = $(".tablewrap", el), keep = st && st.id === d.id && tw0 ? [tw0.scrollTop, tw0.scrollLeft] : null;
    const build = () => {
      el.innerHTML = `<div class="big" id="doeTiles">${tilesHtml}</div>
      <div class="box"><div class="bt">Cases<div class="grow"></div><span id="doeBtns">${btnsHtml}</span><span class="hint">a row opens that case: its results, console, convergence and checks</span></div>
        <div class="tablewrap" style="max-height:52vh"><table class="grid doetab" id="doeTab" style="width:${widths.reduce((a, b) => a + b, 0)}px">
          <colgroup>${widths.map((w) => `<col style="width:${w}px">`).join("")}</colgroup>
          <tr>${head.map(([h, c]) => `<th class="${c}" title="${esc(h)}">${esc(h)}</th>`).join("")}</tr>${rows.join("")}</table></div></div>
      <div id="doeNotes">${notesHtml}</div>
      ${d.metrics.length ? `<div class="rgrid" style="margin-top:12px">${charts}</div>` : ""}`;
      $("#doeTiles", el)._html = tilesHtml; $("#doeBtns", el)._html = btnsHtml; $("#doeNotes", el)._html = notesHtml;
      const tw = $(".tablewrap", el);
      if (keep && tw) { tw.scrollTop = keep[0]; tw.scrollLeft = keep[1]; }
    };
    // another study opens at its top; the same one keeps the reader where they were
    if (st && st.id === d.id) keepScroll(el, build); else { build(); el.scrollTop = 0; }
    el._doe = { id: d.id, sig, n: rows.length, rows, chartSig };
    drawDoeCharts(d, chartM);
  }
  function drawDoeCharts(d, chartM) {
    drawScatter(d);
    const p0 = d.parameters[0], p1 = d.parameters[1];
    if (!p0) return;
    chartM.forEach((m) => {
      const cv = $("#doe_" + m.key.replace(/[^A-Za-z0-9_-]/g, "_"));
      if (!cv) return;
      const pts = d.rows.filter((r) => r.metrics[m.key] !== undefined && r.metrics[m.key] !== null);
      if (!pts.length) { CH.line(cv, { series: [{ x: [], y: [] }], xlabel: p0.label, ylabel: "" }); return; }
      const series = [];
      if (p1) {
        const lv = [...new Set(pts.map((r) => r.values[p1.path]))].sort((a, b) => a - b);
        lv.forEach((v, k) => {
          const sub = pts.filter((r) => r.values[p1.path] === v).sort((a, b) => a.values[p0.path] - b.values[p0.path]);
          series.push({ x: sub.map((r) => r.values[p0.path]), y: sub.map((r) => r.metrics[m.key]), color: CH.PALETTE[k % CH.PALETTE.length], marker: true, label: `${p1.label} ${fmt(v)}` });
        });
      } else {
        const sub = [...pts].sort((a, b) => a.values[p0.path] - b.values[p0.path]);
        series.push({ x: sub.map((r) => r.values[p0.path]), y: sub.map((r) => r.metrics[m.key]), color: CH.PALETTE[0], marker: true, label: m.label });
      }
      CH.line(cv, { series, xlabel: `${p0.label}${p0.unit ? ` [${p0.unit}]` : ""}`, ylabel: m.unit && m.unit !== "-" ? m.unit : "" });
    });
  }

  /* ================================================================ sensitivity analysis (5.11.0) */
  const SAX = () => window.MPSSA;
  const SA_VIEWS = [["summary", "Summary"], ["stats", "Statistics"], ["ml", "Machine learning"], ["var", "Variance & screening"],
                    ["inter", "Interactions"], ["all", "All responses"], ["data", "Data"]];
  const SA_FAMILY_TEXT = [
    ["Correlation", "Pearson, Spearman, Kendall; partial (PCC) and partial rank (PRCC) correlation, bootstrap intervals"],
    ["Regression", "standardised (rank) regression coefficients SRC/SRRC; ANOVA of a quadratic response surface; LASSO path"],
    ["Dependence", "correlation ratio; mutual information; distance correlation; HSIC — any shape, permutation p-values"],
    ["Machine learning", "Gaussian process (ARD), random forest (impurity, permutation), gradient boosting; SHAP; PD/ICE; ALE"],
    ["Variance-based", "Sobol S₁, S_T, S₂ (Saltelli); polynomial chaos expansion; eFAST"],
    ["Screening", "Morris elementary effects (μ*, σ); derivative-based measures (DGSM)"],
    ["Moment-independent", "PAWN (Kolmogorov–Smirnov over the whole distribution)"],
  ];
  function saMetrics() {
    const d = state.doeData;
    return (d && d.metrics) || [];
  }
  // the response offered first: a property the study was run for, not a realised content or the density
  const saDefaultResponse = (metrics) => (metrics.find((m) => !m.realised && m.key !== "density") || metrics.find((m) => !m.realised) || metrics[0]).key;
  function leftSensitivity() {
    const sa = state.sa, d = state.doeData, X = SAX();
    const studies = state.doeList.map((s) => {
      const c = s.counts || {};
      const st = c.running ? "running" : (c.done === s.n_cases ? "done" : (c.failed ? "failed" : "queued"));
      return `<div class="run ${s.id === state.doeId ? "on" : ""}" data-saopen="${s.id}"><i class="dot ${st}"></i>
        <div class="nm">${esc(s.name)}<small>${s.n_cases} cases · ${c.done || 0} finished</small></div><div class="acts"></div></div>`;
    }).join("") || '<div class="hint">No study yet. A study is created on the DOE tab from the current case; its finished cases are the data of this analysis.</div>';
    const metrics = saMetrics();
    if (metrics.length && !metrics.some((m) => m.key === sa.response)) sa.response = saDefaultResponse(metrics);
    const ready = d ? d.rows.filter((x) => x.state === "done").length : 0;
    const params = (d && d.parameters) || [];
    const realOf = (p) => metrics.some((m) => m.key === "real_" + p.path);
    const inputs = params.map((p, i) => `<label class="chk" style="margin:2px 0"><input type="checkbox" data-sainp="${esc(p.path)}" ${!sa.inputs || sa.inputs.includes(p.path) ? "checked" : ""}>
        <i class="sadot" style="background:${X ? X.inputColor(i) : "#888"}"></i>${esc(p.label)}${p.unit ? ` <span class="hint">[${esc(p.unit)}]</span>` : ""}${realOf(p) ? ' <span class="hint">· realised</span>' : ""}</label>`).join("");
    const o = sa.options, r = sa.data;
    const res = !r ? '<div class="hint">Nothing analysed yet: choose a response and press Analyse.</div>'
      : r.error ? `<div class="note warn">${esc(r.error)}</div>`
      : `<div class="tiles">
          <div class="tile"><div class="v txt">${esc((r.inputs[r.consensus.order[0]] || {}).name || "—")}</div><div class="l">Leading input</div><div class="d">consensus ${r.consensus.score[r.consensus.order[0]].toFixed(2)}</div></div>
          <div class="tile"><div class="v">${r.consensus.kendall_w !== null && r.consensus.kendall_w !== undefined ? r.consensus.kendall_w.toFixed(2) : "—"}</div><div class="l">Agreement (Kendall W)</div><div class="d">${r.consensus.methods.length} measures</div></div>
        </div>
        ${r.consensus.order.slice(0, 5).map((i, k) => `<div class="sarank"><b>${k + 1}</b><i class="sadot" style="background:${X.inputColor(i)}"></i><span>${esc(r.inputs[i].name)}</span><em>${r.consensus.score[i].toFixed(2)}</em></div>`).join("")}`;
    return `<div class="sec"><div class="sh">${I("sensitivity")}Sensitivity analysis</div><div class="sb">
        <div class="hint">The finished cases of a DOE study are asked, by every family of method in common use, which inputs move the chosen response — alone, through curvature, and together with other inputs. A finding rests on their agreement; every model-based measure carries the cross-validated Q² of its model and is weighted by it.</div>
        <div class="note ${ready < 4 ? "warn" : ""}">${ready} finished case${ready === 1 ? "" : "s"}${ready < 4 ? " — at least four are needed" : ""}${d ? ` in ${esc(d.name)}` : ""}.</div>
      </div></div>
      <div class="sec"><div class="sh">${I("table")}Response and inputs</div><div class="sb">
        <label class="f">Response</label>
        <select data-saresp>${metrics.map((m) => `<option value="${esc(m.key)}" ${m.key === sa.response ? "selected" : ""}>${esc(m.label)}${m.unit && m.unit !== "-" ? ` [${esc(m.unit)}]` : ""}</option>`).join("") || '<option value="">No finished case yet</option>'}</select>
        <label class="f">Inputs (the study's parameters)</label>
        ${inputs || '<div class="hint">The study varies no parameter.</div>'}
        <label class="chk" style="margin-top:6px"><input type="checkbox" data-sareal ${sa.realised ? "checked" : ""}> Use the realised values where a case recorded them</label>
        <div class="hint">A content the packing fell short of, or a size realised, is then the input rather than the value asked for (the DOE page marks such cases ▲).</div>
        <button class="btn primary" data-saact="run" style="margin-top:8px" ${sa.busy || !metrics.length ? "disabled" : ""}>${I("play")}${sa.busy ? "Analysing…" : "Analyse"}</button>
      </div></div>
      <div class="sec"><div class="sh">${I("checks")}Methods</div><div class="sb">
        ${SA_FAMILY_TEXT.map(([f, t]) => `<div class="safam"><i class="sadot" style="background:${X ? X.familyColor(f) : "#888"}"></i><div><b>${f}</b><br><span class="hint">${t}</span></div></div>`).join("")}
        <details class="optprops"><summary>Settings <span class="hint">(defaults suit most studies)</span></summary>
          <div class="g2" style="margin-top:6px">
            <div><label class="f">Bootstrap resamples</label><input type="number" min="100" max="5000" step="100" data-saopt="bootstrap" value="${o.bootstrap}"></div>
            <div><label class="f">Permutations</label><input type="number" min="49" max="2000" step="50" data-saopt="permutations" value="${o.permutations}"></div>
            <div><label class="f">Sobol base samples</label><select data-saopt="sobol_n">${[512, 1024, 2048, 4096, 8192].map((n) => `<option value="${n}" ${+o.sobol_n === n ? "selected" : ""}>${n}</option>`).join("")}</select></div>
            <div><label class="f">Random seed</label><input type="number" min="0" step="1" data-saopt="seed" value="${o.seed}"></div>
            <div><label class="f">Surrogate (variance-based)</label><select data-saopt="surrogate">${[["auto", "Auto: best smooth model"], ["gp", "Gaussian process"], ["pce", "Polynomial chaos"], ["quadratic", "Quadratic surface"]].map(([k, l]) => `<option value="${k}" ${o.surrogate === k ? "selected" : ""}>${l}</option>`).join("")}</select></div>
            <div><label class="f">Model explained (SHAP, PD)</label><select data-saopt="explainer">${[["auto", "Auto: best model"], ["gp", "Gaussian process"], ["rf", "Random forest"], ["gbm", "Gradient boosting"], ["pce", "Polynomial chaos"]].map(([k, l]) => `<option value="${k}" ${o.explainer === k ? "selected" : ""}>${l}</option>`).join("")}</select></div>
          </div>
          <div class="hint">Auto takes the model with the best cross-validated Q²; the variance-based indices need a smooth one (a forest's steps have no derivative).</div>
        </details>
      </div></div>
      <div class="sec"><div class="sh">${I("sensitivity")}Result</div><div class="sb">${res}</div></div>
      <div class="sec"><div class="sh">${I("runs")}Studies</div><div class="sb">${studies}</div></div>`;
  }
  function onSAField(e) {
    const t = e.target, sa = state.sa;
    if (t.dataset.saresp !== undefined) { sa.response = t.value; sa.data = null; renderSA(); renderLeft(); renderRibbon(); return true; }
    if (t.dataset.sainp !== undefined) {
      const all = ((state.doeData && state.doeData.parameters) || []).map((p) => p.path);
      const on = $$("[data-sainp]", $("#lbody")).filter((c) => c.checked).map((c) => c.dataset.sainp);
      sa.inputs = on.length === all.length ? null : on;
      sa.data = null; renderSA(); renderRibbon(); return true;
    }
    if (t.dataset.sareal !== undefined) { sa.realised = t.checked; sa.data = null; sa.overview = null; renderSA(); renderRibbon(); return true; }
    if (t.dataset.saopt) {
      const k = t.dataset.saopt;
      sa.options[k] = ["surrogate", "explainer"].includes(k) ? t.value : Number(t.value);
      return true;
    }
    return false;
  }
  async function runSA() {
    const sa = state.sa;
    if (!state.doeId) { toast("No DOE study is selected."); return; }
    if (!sa.response) { toast("No response is available yet; the study needs finished cases."); return; }
    if (sa.inputs && !sa.inputs.length) { toast("Choose at least one input."); return; }
    sa.busy = true; sa.t0 = Date.now(); renderSA(); renderLeft();
    const tick = setInterval(() => { const el = $("#saElapsed"); if (el) el.textContent = `${((Date.now() - sa.t0) / 1000).toFixed(0)} s`; }, 500);
    try {
      const opt = Object.assign({}, sa.options);
      if (opt.surrogate === "auto") delete opt.surrogate;
      if (opt.explainer === "auto") delete opt.explainer;
      sa.data = await api("POST", `/api/doe/${state.doeId}/sensitivity`, { response: sa.response, inputs: sa.inputs, realised: sa.realised, options: opt });
      if (sa.data.error) toast(sa.data.error, 7000);
      else if (sa.view === "all") sa.view = "summary";
    } catch (err) { toast("The sensitivity analysis failed: " + err.message, 8000); sa.data = null; }
    finally { clearInterval(tick); sa.busy = false; renderSA(); renderLeft(); renderRibbon(); }
  }
  async function runSAOverview() {
    const sa = state.sa;
    if (!state.doeId) { toast("No DOE study is selected."); return; }
    sa.ovBusy = true; renderSA();
    try { sa.overview = await api("POST", `/api/doe/${state.doeId}/sensitivity/overview`, { inputs: sa.inputs, realised: sa.realised, properties_only: true }); }
    catch (err) { toast("The overview failed: " + err.message, 7000); sa.overview = null; }
    finally { sa.ovBusy = false; renderSA(); }
  }
  function saCsv() {
    const r = state.sa.data;
    if (!r || r.error) return;
    const M = r.methods, d = r.d, head = ["measure", "family", "model"].concat(r.inputs.map((x) => x.name));
    const lines = [head];
    const info = {};
    (r.method_info || []).forEach((m) => (info[m.id] = m));
    const row = (lab, fam, model, vals) => lines.push([lab, fam, model || ""].concat(vals.map((v) => (v === null || v === undefined ? "" : v))));
    [["pearson", "value"], ["spearman", "value"], ["kendall", "value"], ["pcc", "value"], ["prcc", "value"], ["src", "value"], ["srrc", "value"],
     ["corr_ratio", "value"], ["mi", "value"], ["dcor", "value"], ["hsic", "value"], ["gp_ard", "value"], ["rf_mdi", "value"], ["rf_perm", "value"], ["gbm_perm", "value"], ["shap", "value"]]
      .forEach(([k, s]) => { if (M[k] && M[k][s]) row((info[k] || {}).label || k, (info[k] || {}).family || "", (info[k] || {}).model, M[k][s]); });
    ["pearson", "spearman", "kendall", "pcc", "prcc", "mi", "dcor", "hsic"].forEach((k) => { if (M[k] && M[k].p) row(`${(info[k] || {}).label || k} p-value`, (info[k] || {}).family || "", null, M[k].p); });
    if (M.anova) row("ANOVA share (η², main + quadratic + half of interactions)", "Regression", null, M.anova.share);
    if (M.lasso) row("LASSO entry penalty", "Regression", null, M.lasso.enter);
    [["sobol", "S1"], ["sobol", "ST"], ["pce", "S1"], ["pce", "ST"], ["efast", "S1"], ["efast", "ST"]].forEach(([k, s]) => { if (M[k]) row(`${k} ${s}`, "Variance-based", M[k].model || (k === "pce" ? "pce" : ""), M[k][s]); });
    if (M.morris) { row("Morris mu*", "Screening", M.morris.model, M.morris.mu_star); row("Morris sigma", "Screening", M.morris.model, M.morris.sigma); }
    if (M.dgsm) { row("DGSM nu", "Screening", M.dgsm.model, M.dgsm.nu); row("DGSM bound on ST", "Screening", M.dgsm.model, M.dgsm.bound); }
    if (M.pawn) row("PAWN median KS", "Moment-independent", M.pawn.model, M.pawn.median);
    if (M.h_stat) row("H-statistic total", "Interaction", r.surrogate.explainer, M.h_stat.total);
    row("CONSENSUS score", "", "", r.consensus.score);
    row("CONSENSUS mean rank", "", "", r.consensus.mean_rank);
    lines.push([]);
    lines.push(["pair", "Sobol S2", "Sobol S2 lo", "Sobol S2 hi", "PCE S2", "SHAP interaction share", "H2", "ANOVA eta2", "ANOVA p", "found by"]);
    (r.interactions || []).forEach((p) => lines.push([p.name, p.sobol_s2, (p.sobol_s2_ci || [])[0], (p.sobol_s2_ci || [])[1], p.pce_s2, p.shap_int, p.h2, p.anova_eta2, p.anova_p, (p.detected_by || []).join(" + ")].map((v) => (v === undefined || v === null ? "" : v))));
    void d;
    const csv = lines.map((l) => l.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
    download(`sensitivity_${r.response.key}.csv`, new Blob(["﻿" + csv], { type: "text/csv" }));
  }
  // one figure card: a panel letter, a title, the model or method behind it, the figure, how to read it
  function saCard(id, letter, title, sub, svgStr, how, wide) {
    return `<div class="box sacard ${wide ? "wide" : ""}" data-fig="${id}"><div class="bt"><b class="plet">${letter}</b><span>${title}</span>${sub ? `<span class="hint">${sub}</span>` : ""}<div class="grow"></div>
        ${svgStr ? `<button class="btn xs" data-saexp="svg:${id}" title="Download as SVG (vector, for a publication)">SVG</button><button class="btn xs" data-saexp="png:${id}" title="Download as PNG at four times the screen size">PNG</button>` : ""}</div>
      <div class="safig">${svgStr || '<div class="hint" style="padding:18px 4px">Not available for this analysis (see the notes).</div>'}</div>${how ? `<div class="sahow">${how}</div>` : ""}</div>`;
  }
  const qtxt = (q) => (q === null || q === undefined ? "—" : `Q² ${fmt(q)}`);
  function renderSA() {
    const sel = $("#saSel"), resp = $("#saResp"), body = $("#saBody"), info = $("#saInfo");
    if (!body) return;
    const sa = state.sa, d = state.doeData, X = SAX();
    if (X) X.setCmap(sa.cmap);
    const opts = state.doeList.map((s) => `<option value="${s.id}" ${s.id === state.doeId ? "selected" : ""}>${esc(s.name)} (${s.n_cases})</option>`).join("") || '<option value="">No study</option>';
    if (sel && sel._html !== opts) { sel.innerHTML = opts; sel._html = opts; }
    const metrics = saMetrics();
    if (metrics.length && !metrics.some((m) => m.key === sa.response)) sa.response = saDefaultResponse(metrics);
    const ropts = metrics.map((m) => `<option value="${esc(m.key)}" ${m.key === sa.response ? "selected" : ""}>${esc(m.label)}${m.unit && m.unit !== "-" ? ` [${esc(m.unit)}]` : ""}</option>`).join("") || '<option value="">No finished case yet</option>';
    if (resp && resp._html !== ropts) { resp.innerHTML = ropts; resp._html = ropts; }
    $$("#saView button").forEach((b) => b.classList.toggle("on", b.dataset.v === sa.view));
    const run = $("#saRun");
    if (run) { run.disabled = sa.busy || !metrics.length; run.innerHTML = `${I(sa.busy ? "reset" : "play")}${sa.busy ? "Analysing…" : "Analyse"}`; }
    const r = sa.data;
    if (info) info.textContent = r && !r.error ? `${r.n} runs · ${r.d} inputs · ${r.consensus.methods.length} measures · ${fmt(r.timing.total)} s${r.cached ? " (kept)" : ""}` : "";
    if (!X) { body.innerHTML = '<div class="empty">The figure module (sa_charts.js) is missing; reload the page.</div>'; return; }
    if (!d) {
      body.innerHTML = `<div class="empty">${I("sensitivity")}<div><b>No DOE study is selected.</b><br>A study is created on the DOE tab; when some of its cases have finished, they are analysed here.</div></div>`;
      return;
    }
    if (sa.view === "all") { renderSAOverviewPage(body); return; }
    if (sa.busy) {
      body.innerHTML = `<div class="empty"><div class="saspin"></div><div><b>Analysing ${esc((metrics.find((m) => m.key === sa.response) || {}).label || sa.response)}</b> <span id="saElapsed"></span><br>
        <span class="hint">correlations and bootstrap intervals · ANOVA · dependence tests · six models scored by cross-validation · SHAP · Sobol, PCE, eFAST, Morris, DGSM, PAWN — usually 5–30 s</span></div></div>`;
      return;
    }
    if (!r) {
      const ready = d.rows.filter((x) => x.state === "done").length;
      body.innerHTML = `<div class="empty">${I("sensitivity")}<div><b>${esc(d.name)}</b> · ${ready} finished case${ready === 1 ? "" : "s"}<br>Choose the response above and press <b>Analyse</b>: every method in the left panel runs on it, and the views above compare them.</div>
        <button class="btn primary" data-saact="run" ${ready < 4 ? "disabled" : ""}>${I("play")}Analyse</button></div>`;
      return;
    }
    if (r.error) { body.innerHTML = `<div class="empty">${I("warn")}<div><b>${esc(r.error)}</b></div></div>`; return; }
    const keep = body.scrollTop;
    const views = { summary: saSummary, stats: saStats, ml: saML, var: saVar, inter: saInter, data: saData };
    body.innerHTML = (views[sa.view] || saSummary)(r);
    body.scrollTop = sa._lastView === sa.view ? keep : 0;
    sa._lastView = sa.view;
    X.bindTips(body);
  }
  function saHead(r) {
    const u = r.response.unit && r.response.unit !== "-" ? ` [${esc(r.response.unit)}]` : "";
    const notes = (r.notes || []).map((n) => `<div class="note warn">${esc(n)}</div>`).join("");
    const skipped = Object.entries(r.skipped || {}).map(([k, v]) => `<div class="note">${esc(k)}: ${esc(v)}</div>`).join("");
    return `<div class="sahead"><div><b>${esc(r.response.label)}</b>${u}<span class="hint"> · ${esc(r.study ? r.study.name : "")} · ${r.n} runs · ${r.d} inputs</span></div></div>${notes}${skipped}`;
  }
  function saSummary(r) {
    const X = SAX(), lead = r.consensus.order[0], tile = (l, v, dd) => `<div class="tile"><div class="l">${l}</div><div class="v">${v}</div><div class="d">${dd || ""}</div></div>`;
    const sur = r.surrogate || {};
    const ICON = { lead: "★", important: "▲", weak: "○", shape: "∿", interaction: "⇄", share: "◐", agreement: "≡" };
    const findings = (r.findings || []).map((f) => `<li class="saf-${f.kind}"><i>${ICON[f.kind] || "•"}</i><span>${esc(f.text)}</span></li>`).join("");
    const ttile = (l, v, dd) => `<div class="tile"><div class="l">${l}</div><div class="v txt" title="${v}">${v}</div><div class="d">${dd || ""}</div></div>`;
    return saHead(r) + `<div class="big">
        ${ttile("Leading input", esc(r.inputs[lead].name), `consensus ${r.consensus.score[lead].toFixed(2)} · first in ${r.consensus.top_count[lead]} of ${r.consensus.methods.length}`)}
        ${tile("Agreement of the methods", r.consensus.kendall_w !== null && r.consensus.kendall_w !== undefined ? r.consensus.kendall_w.toFixed(2) : "—", "Kendall's W (1 = identical rankings)")}
        ${ttile("Global surrogate", esc((r.models[sur.global] || {}).label || "—"), qtxt(sur.global_q2) + " (cross-validated)")}
        ${ttile("Model explained", esc((r.models[sur.explainer] || {}).label || "—"), qtxt(sur.explainer_q2) + " · SHAP, PD, ALE, H")}
        ${tile("Through interactions", r.interaction_share !== undefined && r.interaction_share !== null ? `${(100 * r.interaction_share).toFixed(0)} %` : "—", "of the variance: 1 − ΣS₁ (Sobol)")}
      </div>
      <div class="box safind"><div class="bt">${I("sensitivity")}Findings<span class="hint">each with the evidence behind it</span></div><ul>${findings}</ul></div>
      <div class="sagrid">
        ${saCard("strip", "a", "Consensus importance", "every measure as a dot, the weighted consensus as a bar", X.consensusStrip(r), "Each dot is one method's importance of that input, scaled so the method's strongest input is 1; its colour is the family. The bar and ◆ are the consensus: the mean weighted by the Q² of the model behind each method, shared within a family. ↑ ↓: the response rises or falls with the input; ∩ ∪: an optimum inside the range.")}
        ${saCard("bump", "b", "Rank by family of methods", "flat lines: the families agree", X.bump(r), "Each line is an input, each column a family of methods. A line that stays at the top is important by every criterion; one that climbs at Variance-based or Machine learning has a non-linear or interacting effect the trend statistics miss.")}
        ${saCard("heat", "c", "Every method × every input", "normalised importance, rows grouped by family", X.consensusHeatmap(r), "Read a column to see whether all methods agree on an input; read a row for one method's ranking. The grey bar at the right of a row is that method's weight in the consensus.", true)}
        ${saCard("models", "d", "Model accuracy", "cross-validated Q² of every model", X.modelQuality(r), "Measures taken from a model are only as good as its prediction of runs it never saw. Above 0.5 (dashed) the model is trusted; below, its measures are weighted down and its interaction flags not counted. S: the global surrogate (Sobol, eFAST, Morris, DGSM, PAWN); E: the model explained (SHAP, PD, ALE, H).")}
        ${saCard("net", "e", "Interaction network", "inputs that act together", X.network(r), "Node area: the input's total Sobol index. An edge joins two inputs whose effects depend on each other; its width is the interaction consensus and its colour how many of five measures found it (Sobol S₂, PCE S₂, SHAP interaction, H², ANOVA).")}
      </div>`;
  }
  function saStats(r) {
    const X = SAX(), M = r.methods, an = M.anova;
    const anRows = an ? an.terms.slice().sort((a, b) => (a.p ?? 1) - (b.p ?? 1)).map((t) => [esc(t.name), t.kind, fmt(t.coef), fmt(t.se), fmt(t.t), fmt(t.F), `<b>${fmt(t.p)}</b> ${t.p !== null && t.p < 0.05 ? "*" : ""}`, fmt(t.eta2 !== null ? 100 * t.eta2 : null)]) : [];
    return saHead(r) + `<div class="sagrid">
        ${saCard("forest", "a", "Correlation coefficients", "Pearson · Spearman · Kendall · PCC · PRCC", X.forest(r), "Pearson reads a straight-line trend, Spearman and Kendall any monotonic one; PCC and PRCC hold the other inputs fixed, so a factor varied together with a stronger one is not credited with its effect. Filled: p < 0.05. An input near zero here may still matter through an optimum or an interaction (see Variance & screening).")}
        ${saCard("src", "b", "Standardised regression coefficients", "SRC (values) and SRRC (ranks)", X.srcBars(r), "The change of the response, in standard deviations, per standard deviation of the input with the others fixed. Their squares add up to R² when the inputs are independent; a low R² means a linear model misses much of the response.")}
        ${saCard("pareto", "c", "Pareto chart of standardised effects", an ? `ANOVA of a ${{ full: "full quadratic", inter: "two-factor", quad: "quadratic", main: "linear" }[an.model]} surface · R² ${fmt(an.r2)} · adj. ${fmt(an.adj_r2)} · Q² ${fmt(an.q2)}` : "", X.paretoEffects(r), "The classic design-of-experiments view: every main, quadratic and two-factor term of the response surface on coded inputs (−1…1), by |t|. Beyond the red line a term is significant at 5 %; a quadratic term there means curvature, a two-factor term an interaction. + / −: the sign of the coefficient.")}
        ${saCard("donut", "d", "Where the variation comes from", "ANOVA η² of the response surface", X.varianceDonut(r), "The share of the total variation of the runs carried by each input's main and quadratic terms, by all interaction terms together, and left unexplained (residual: noise of the random structures, or effects the surface cannot shape).")}
        ${saCard("dep", "e", "Dependence of any shape", "correlation ratio · mutual information · distance correlation · HSIC", X.dependenceBars(r), "These detect a dependence whatever its form — a peak, a step — where a correlation coefficient sees nothing. Faded bars are not significant (permutation test, 5 %). An input high here and low in panel a has a non-monotonic effect.")}
        ${saCard("lasso", "f", "LASSO path", "standardised coefficients as the penalty weakens", X.lassoPath(r), "Moving right, the penalty falls and inputs enter the model one after the other: the first to leave zero is the strongest linear effect. The red line is the penalty chosen by cross-validation; an input still at zero there adds nothing a linear model can use.")}
        ${an ? `<div class="box sacard wide"><div class="bt"><b class="plet">g</b>ANOVA table<span class="hint">Type III sums of squares${an.lenth ? " · saturated design: Lenth's pseudo standard error" : ` · ${an.df_resid} residual degrees of freedom`}</span></div>
          ${tbl(["Term", "Kind", "Coefficient (coded)", "Std. error", "t", "F", "p", "η² [%]"], anRows)}</div>` : ""}
      </div>`;
  }
  function saML(r) {
    const X = SAX(), sh = r.methods.shap, ex = (r.models[r.surrogate.explainer] || {}).label || "";
    return saHead(r) + `<div class="sagrid">
        ${saCard("parity", "a", "Cross-validated predictions", "every model, on the runs it did not see", X.parity(r), "Each point is a run predicted by a model fitted without it (leave-one-out up to 12 runs, five folds above). Points on the dashed line: the model generalises. Grey points: Q² below 0.5 — the measures of that model are weighted down.", true)}
        ${saCard("perm", "b", "Permutation importance", "random forest and gradient boosting, held-out runs", X.permBox(r), "How much worse a model predicts the held-out runs when one input's values are shuffled, as a share of the response's variance: box 25–75 %, whiskers 5–95 % over folds and repeats. At the right, the forest's impurity importance (biased towards inputs with many distinct values).")}
        ${saCard("bee", "c", "SHAP summary", `${esc(ex)} · ${sh && sh.exact ? "exact Shapley values" : "sampled Shapley values"}`, X.beeswarm(r), "One dot per run: how much that input moved the model's prediction for that run away from the average. Colour: the input's value in that run (blue low, red high). Red dots on the right: raising the input raises the response; mixed colours on both sides: the effect depends on the other inputs.")}
        ${saCard("shapdep", "d", "SHAP dependence of the leading input", "coloured by its strongest interaction partner", X.shapDependence(r), "The leading input's contribution against its value. A single thin curve is a clean main effect; a vertical spread sorted by colour is an interaction with the partner shown in the colour bar.")}
        ${saCard("effects", "e", "Effect of each input", `partial dependence and ICE of the ${esc(ex.toLowerCase())}, ALE, and the runs' means`, X.effects(r), "The thick line is the average prediction as one input moves across its range (partial dependence); thin lines are the same for each run (ICE) — fanning lines mean interaction. Dashed: accumulated local effects, which stay honest when inputs are correlated. Black: the mean of the runs at each level ± standard error.", true)}
      </div>`;
  }
  function saVar(r) {
    const X = SAX(), M = r.methods, sur = (r.models[r.surrogate.global] || {}).label || "";
    const rows = r.inputs.map((it, i) => [esc(it.name), M.sobol ? `${fmt(M.sobol.S1[i])} <span class="hint">[${fmt(M.sobol.S1_ci ? M.sobol.S1_ci[i][0] : null)}, ${fmt(M.sobol.S1_ci ? M.sobol.S1_ci[i][1] : null)}]</span>` : "—",
      M.sobol ? `${fmt(M.sobol.ST[i])} <span class="hint">[${fmt(M.sobol.ST_ci ? M.sobol.ST_ci[i][0] : null)}, ${fmt(M.sobol.ST_ci ? M.sobol.ST_ci[i][1] : null)}]</span>` : "—",
      M.pce ? fmt(M.pce.S1[i]) : "—", M.pce ? fmt(M.pce.ST[i]) : "—", M.efast ? fmt(M.efast.S1[i]) : "—", M.efast ? fmt(M.efast.ST[i]) : "—",
      M.morris ? fmt(M.morris.mu_star[i]) : "—", M.morris ? fmt(M.morris.sigma[i]) : "—", M.dgsm ? fmt(M.dgsm.bound[i]) : "—", M.pawn ? fmt(M.pawn.median[i]) : "—"]);
    return saHead(r) + `<div class="sagrid">
        ${saCard("sobol", "a", "Sobol indices, three estimators", `${esc(sur)} (${qtxt(r.surrogate.global_q2)}) · PCE degree ${M.pce ? M.pce.degree : "—"}, ${qtxt((r.models.pce || {}).q2)}`, X.sobolBars(r), "The share of the response's variance an input explains alone (S₁, solid) and in everything it takes part in (S_T, solid + hatched); the hatched part is its interactions. Three independent estimators — Monte Carlo on the surrogate (Saltelli, with the 95 % bootstrap interval of S_T), the polynomial chaos expansion in closed form, and eFAST — should agree; where they do not, the surrogate's Q² decides.")}
        ${saCard("morris", "b", "Morris screening", `elementary effects on the ${esc(sur.toLowerCase())}`, X.morris(r), "Right: the input changes the response strongly (μ*). Up: its effect differs from place to place — curvature or interaction (σ). Below the σ/μ* = 0.1 line an input acts linearly; above 1 its effect is dominated by non-linearity or by the other inputs.")}
        ${saCard("dgsm", "c", "Derivative-based measures", "DGSM bound against the Sobol total index", X.dgsm(r), "The mean squared derivative ν bounds the total index from above (ST ≤ ν/π²V for a uniform input). A bar near zero proves an input negligible; ◆ well inside the bar is normal.")}
        ${saCard("pawn", "d", "PAWN, moment-independent", "how far the whole distribution moves", X.pawn(r), "The Kolmogorov–Smirnov distance between the response's distribution and its distribution with the input held in one tenth of its range: it reads changes of spread and shape, not only of the mean. Inside the grey band the shift is within sampling noise.")}
        <div class="box sacard wide"><div class="bt"><b class="plet">e</b>Indices<span class="hint">Sobol with 95 % bootstrap intervals · PCE · eFAST · Morris · DGSM · PAWN</span></div>
          ${tbl(["Input", "Sobol S₁", "Sobol S_T", "PCE S₁", "PCE S_T", "eFAST S₁", "eFAST S_T", "Morris μ*", "Morris σ", "DGSM bound", "PAWN"], rows)}</div>
      </div>`;
  }
  function saInter(r) {
    const X = SAX(), pairs = r.interactions || [];
    const rows = pairs.map((p) => [esc(p.name), fmt(p.sobol_s2) + (p.sobol_s2_ci ? ` <span class="hint">[${fmt(p.sobol_s2_ci[0])}, ${fmt(p.sobol_s2_ci[1])}]</span>` : ""), fmt(p.pce_s2), fmt(p.shap_int), fmt(p.h2),
      p.anova_p !== undefined ? `${fmt(p.anova_eta2)} <span class="hint">p ${fmt(p.anova_p)}</span>` : "—", fmt(p.score), p.detected_by.length ? `<b>${p.detected_by.length}</b> · ${esc(p.detected_by.join(", "))}` : "—"]);
    const p2 = (r.pdp2 || []).map((p, k) => saCard("pdp2_" + k, String.fromCharCode(99 + k), `Joint effect of ${esc(r.inputs[p.i].name)} and ${esc(r.inputs[p.j].name)}`, "two-dimensional partial dependence with the runs", X.pdp2(r, k), "The model's prediction over the plane of the two inputs, the others averaged out. Parallel straight contours: the two act separately. Bent or fanning contours: the best value of one depends on the other — optimise them together.")).join("");
    const top = pairs[0];
    return saHead(r) + `<div class="sagrid">
        ${saCard("ih", "a", "Interaction strength by five measures", "every pair of inputs", X.interHeatmaps(r), "Sobol S₂ and PCE S₂: the share of variance only the pair explains together. SHAP interaction: the part of the Shapley values that belongs to the pair. Friedman's H²: the share of the pair's joint partial dependence that is not the sum of the two single ones. ANOVA η²: the two-factor term of the response surface. Each is scaled to its own largest pair.", true)}
        ${saCard("net2", "b", "Interaction network", "", X.network(r), "As in the Summary: node area is the total Sobol index, edges are interactions, coloured by how many measures found them.")}
        ${p2}
        ${top ? saCard("iplot", String.fromCharCode(99 + (r.pdp2 || []).length), `Interaction plot of the runs: ${esc(top.name)}`, "the response against one input at low and high levels of the other", X.interactionPlot(r, top), "Straight from the runs, no model: the mean response at each level of the first input, for each level of the second. Parallel lines: no interaction; lines that diverge or cross: the effect of one depends on the other.") : ""}
        <div class="box sacard wide"><div class="bt"><b class="plet">${String.fromCharCode(100 + (r.pdp2 || []).length)}</b>Pairs<span class="hint">a pair counts as found by a model-based measure only when that model's Q² ≥ 0.5</span></div>
          ${tbl(["Pair", "Sobol S₂ [95 %]", "PCE S₂", "SHAP interaction", "H²", "ANOVA η²", "Consensus", "Found by"], rows)}</div>
      </div>`;
  }
  function saData(r) {
    const head = ["#"].concat(r.inputs.map((x) => `${x.symbol} ${x.name}${x.unit ? ` [${x.unit}]` : ""}${x.realised ? " (realised)" : ""}`), [`${r.response.label}${r.response.unit && r.response.unit !== "-" ? ` [${r.response.unit}]` : ""}`]);
    const rows = r.data.X.map((x, k) => [`<span title="${esc(r.data.labels[k])}">${k + 1}</span>`].concat(x.map(fmt), [`<b>${fmt(r.data.y[k])}</b>`]));
    const cor = r.input_corr ? tbl([""].concat(r.inputs.map((x) => x.symbol)), r.input_corr.map((row, i) => [r.inputs[i].symbol].concat(row.map((v) => fmt(v))))) : "";
    const tm = Object.entries(r.timing || {}).map(([k, v]) => [esc(k), fmt(v)]);
    return saHead(r) + `<div class="sagrid">
        <div class="box sacard wide"><div class="bt"><b class="plet">a</b>The runs analysed<span class="hint">${r.n} finished cases with this response</span></div>${tbl(head, rows)}</div>
        ${cor ? `<div class="box sacard"><div class="bt"><b class="plet">b</b>Correlation between the inputs<span class="hint">0 for a design with independent factors</span></div>${cor}</div>` : ""}
        <div class="box sacard"><div class="bt"><b class="plet">${cor ? "c" : "b"}</b>Computing time<span class="hint">seconds per step</span></div>${tbl(["Step", "s"], tm)}</div>
      </div>`;
  }
  function renderSAOverviewPage(body) {
    const sa = state.sa, X = SAX(), ov = sa.overview;
    if (sa.ovBusy) { body.innerHTML = `<div class="empty"><div class="saspin"></div><div><b>Every response of the study</b><br><span class="hint">a Gaussian process and its Sobol indices per response</span></div></div>`; return; }
    if (!ov) {
      body.innerHTML = `<div class="empty">${I("table")}<div><b>Which input drives which response</b><br>A light pass over every response of the study: Spearman's ρ and the total Sobol index of a Gaussian process fitted to each.</div>
        <button class="btn primary" data-saact="all">${I("play")}Analyse all responses</button></div>`;
      return;
    }
    const svgS = X.overview(ov);
    body.innerHTML = `<div class="sagrid">${saCard("overview", "a", "Every response × every input", "total Sobol index of a Gaussian process per response; ▲ ▼ the sign of Spearman's ρ", svgS,
      "Read a column to see every property an input moves — the inputs that matter for one response and not for another are where a trade-off can be made. Q² at the right: how well that response's model predicts its held-out runs (below 0.5 the row is uncertain). The realised contents and sizes are left out: they are what the inputs became, not properties. Choose a response above and Analyse for its full analysis.", true)}</div>`;
    X.bindTips(body);
  }
  function bindSA() {
    const page = $("#c-sa");
    if (!page) return;
    $("#saView").innerHTML = SA_VIEWS.map(([k, l]) => `<button data-v="${k}" class="${state.sa.view === k ? "on" : ""}">${l}</button>`).join("");
    $("#saView").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]"); if (!b) return;
      state.sa.view = b.dataset.v;
      renderSA();
      if (b.dataset.v === "all" && !state.sa.overview && !state.sa.ovBusy && state.doeData) runSAOverview();
    });
    $("#saSel").addEventListener("change", (e) => openDoe(e.target.value));
    $("#saResp").addEventListener("change", (e) => { state.sa.response = e.target.value; state.sa.data = null; renderSA(); if (state.tab === "sensitivity") renderLeft(); renderRibbon(); });
    $("#saRun").addEventListener("click", runSA);
    $("#saCmap").addEventListener("change", (e) => { state.sa.cmap = e.target.value; renderSA(); });
    document.body.addEventListener("click", (e) => {
      const ex = e.target.closest("[data-saexp]");
      if (ex) {
        const [kind, id] = ex.dataset.saexp.split(":");
        const el = $(`[data-fig="${id}"] svg`);
        const name = `${(state.sa.data && state.sa.data.response ? state.sa.data.response.key : "sensitivity")}_${id}`.replace(/[^\w.-]+/g, "_");
        if (el) (kind === "svg" ? SAX().exportSvg : SAX().exportPng)(el, name);
        return;
      }
      const a = e.target.closest("[data-saact]");
      if (a) { if (a.dataset.saact === "run") runSA(); else if (a.dataset.saact === "all") runSAOverview(); return; }
      const o = e.target.closest("[data-saopen]");
      if (o) { openDoe(o.dataset.saopen).then(() => renderLeft()); }
    });
  }

  /* ================================================================ optimization */
  function leftOptimization() {
    const o = state.opt, d = state.doeData;
    const studies = state.doeList.map((s) => {
      const c = s.counts || {};
      const st = c.running ? "running" : (c.done === s.n_cases ? "done" : (c.failed ? "failed" : "queued"));
      return `<div class="run ${s.id === state.doeId ? "on" : ""}" data-optopen="${s.id}"><i class="dot ${st}"></i>
        <div class="nm">${esc(s.name)}<small>${s.n_cases} cases · ${c.done || 0} finished</small></div><div class="acts"></div></div>`;
    }).join("") || '<div class="hint">No study yet. A study is created on the DOE tab from the current case.</div>';
    const r = o.data;
    const ready = d ? d.rows.filter((x) => x.state === "done").length : 0;
    const summary = !r ? '<div class="hint">Nothing has been fitted yet.</div>'
      : (r.error ? `<div class="note warn">${esc(r.error)}</div>` : `
        <div class="tiles">
          <div class="tile"><div class="v">${r.optimum ? fmt(r.optimum.predicted) : "—"}</div><div class="l">Predicted optimum</div><div class="d">${r.optimum ? "± " + fmt(r.optimum.std) : ""}</div></div>
          <div class="tile"><div class="v">${r.surrogate && r.surrogate.cv ? fmt(r.surrogate.cv.r2) : "—"}</div><div class="l">Cross-validated R²</div><div class="d">${r.n_points} runs</div></div>
        </div>
        <div class="hint">${esc(r.surrogate ? r.surrogate.kind : "")}</div>`)
      + (r.error ? "" : `
        <div class="row gap" style="margin-top:8px"><button class="btn sm primary" data-optqueue="optimum" ${r.optimum ? "" : "disabled"}>${I("play")}Run the optimum</button>
          <button class="btn sm" data-optqueue="next" ${r.next_run ? "" : "disabled"}>${I("plus")}Run the suggestion</button></div>
        <div class="hint" style="margin-top:6px">The optimum is a prediction of the surrogate; queueing a real run there is how it is confirmed.</div>`);
    const oo = state.opt.options;
    const KERNEL_OPTS = [["matern52", "Matérn 5/2 — smooth, the usual choice"], ["matern32", "Matérn 3/2 — less smooth"],
      ["matern12", "Matérn 1/2 — rough responses"], ["rbf", "Squared exponential — very smooth"],
      ["quadratic", "Quadratic surface — few points, no tuning"]];
    return `<div class="sec"><div class="sh">${I("optimize")}Two steps</div><div class="sb">
        <div class="hint"><b>1 · Surrogate model.</b> A model is fitted to the finished runs and scored by cross-validation, so its accuracy is known before anything is decided from it.
          <b>2 · Optimisation.</b> That model is then searched — one response for a single optimum, or several at once for the trade-off front.</div>
        <div class="note ${ready < 3 ? "warn" : ""}">${ready} finished run${ready === 1 ? "" : "s"} available${ready < 3 ? " — at least three are needed" : ""}.</div>
      </div></div>
      <div class="sec"><div class="sh">${I("surrogate")}Surrogate tuning</div><div class="sb">
        <label class="f">Model</label>
        <select data-opt="kernel">${KERNEL_OPTS.map(([k, l]) => `<option value="${k}" ${oo.kernel === k ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>
        <div class="g2" style="margin-top:6px">
          <div><label class="f">Noise <span class="u">blank = fitted</span></label><input type="number" step="any" min="0" data-opt="noise" value="${oo.noise}"></div>
          <div><label class="f">Restarts</label><input type="number" min="0" max="20" step="1" data-opt="restarts" value="${oo.restarts}"></div>
        </div>
        <div class="hint" style="margin-top:6px">Which model fits best is a property of the response, not a setting that can be decided once. Change it, refit, and compare the cross-validated R² — that number is measured on points the model never saw.</div>
        <div class="hint">A fixed noise stops the model from interpolating scatter, which matters when every case is a fresh random structure.</div>
      </div></div>
      <div class="sec"><div class="sh">${I("table")}Result</div><div class="sb">${summary}</div></div>
      <div class="sec"><div class="sh">${I("runs")}Studies</div><div class="sb">${studies}</div></div>`;
  }

  function onOptOption(e) {
    const el = e.target, k = el.dataset.opt;
    state.opt.options[k] = k === "kernel" ? el.value : (el.value === "" ? "" : Number(el.value));
    // the fit is not redone on its own: changing a setting and seeing the score
    // change should be a deliberate step, not a surprise
    renderLeft();
  }
  async function runOptimize() {
    const o = state.opt;
    if (!state.doeId) { toast("No DOE study is selected."); return; }
    if (!o.response) { toast("No response quantity is available yet; a study needs finished runs."); return; }
    o.busy = true; renderOpt();
    try {
      o.data = await api("POST", `/api/doe/${state.doeId}/optimize`,
        { response: o.response, goal: o.goal, target: o.goal === "target" ? o.target : null,
          options: o.options });
    } catch (err) {
      toast("The optimisation failed: " + err.message, 7000);
      o.data = null;
    } finally {
      o.busy = false;
      renderOpt();
      renderRibbon();
      if (state.tab === "optimization") renderLeft();
    }
  }

  async function queueOptPoint(which) {
    const r = state.opt.data;
    const src = r && (which === "next" ? r.next_run : r.optimum);
    if (!src || !src.values) { toast("No point is available yet."); return; }
    try {
      const res = await api("POST", `/api/doe/${state.doeId}/point`,
        { values: src.values, label: which === "next" ? "suggested run" : "predicted optimum" });
      toast(`Queued: ${res.name}`);
      pollRuns();
    } catch (err) { toast("The run could not be queued: " + err.message, 7000); }
  }

  function bindOptStage() {
    const seg = $("#optStage");
    if (!seg) return;
    $$("#optStage button").forEach((b) => b.classList.toggle("on", b.dataset.stage === state.opt.stage));
    seg.onclick = (e) => {
      const b = e.target.closest("button[data-stage]");
      if (!b) return;
      state.opt.stage = b.dataset.stage;
      renderOpt();
    };
  }

  /* Step 2. One response has a single best point; several have a set of points
     where nothing can be improved without giving something else up. NSGA-II
     returns that set, so the trade-off can be seen rather than guessed. */
  async function runPareto() {
    const o = state.opt, mu = o.multi;
    if (!state.doeId) { toast("No DOE study is selected."); return; }
    if (mu.responses.length < 2) { toast("Choose two or more responses for a trade-off."); return; }
    mu.busy = true; renderOpt();
    try {
      mu.data = await api("POST", `/api/doe/${state.doeId}/pareto`, {
        responses: mu.responses, goals: mu.responses.map((k) => mu.goals[k] || "max"),
        options: o.options, pop: mu.pop, generations: mu.generations, seed: 0 });
      if (mu.data && mu.data.error) toast(mu.data.error, 7000);
    } catch (err) { toast("The trade-off search failed: " + err.message, 7000); mu.data = null; }
    finally { mu.busy = false; renderOpt(); }
  }

  function renderOptStage2(body, r, metrics) {
    const o = state.opt, mu = o.multi, m = metrics.find((x) => x.key === r.response) || { label: r.response, unit: "" };
    const u = m.unit && m.unit !== "-" ? ` ${m.unit}` : "";
    const cv = r.surrogate && r.surrogate.cv;
    const tile = (l, v, d) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div><div class="d">${d || ""}</div></div>`;
    const optRows = r.optimum ? r.parameters.map((n, i) => [esc(n), `<b>${fmt(r.optimum.x[i])}</b>`,
      `${fmt(r.bounds[i][0])} … ${fmt(r.bounds[i][1])}`, r.next_run ? fmt(r.next_run.x[i]) : "—"]) : [];
    const picks = metrics.map((x) => `<label class="chk" style="display:inline-flex;margin-right:12px">
        <input type="checkbox" data-mresp="${esc(x.key)}" ${mu.responses.includes(x.key) ? "checked" : ""}> ${esc(x.label)}
        <select data-mgoal="${esc(x.key)}" style="margin-left:6px;width:auto">
          <option value="max" ${(mu.goals[x.key] || "max") === "max" ? "selected" : ""}>max</option>
          <option value="min" ${mu.goals[x.key] === "min" ? "selected" : ""}>min</option></select></label>`).join("");
    const d = mu.data;
    const front = d && !d.error && d.y ? d.y : null;
    body.innerHTML = `<div class="big">
        ${r.optimum ? tile("Predicted optimum", fmt(r.optimum.predicted) + u, `± ${fmt(r.optimum.std)} (1σ)`) : ""}
        ${cv ? tile("Model accuracy", "R² " + fmt(cv.r2), `cross-validated · RMSE ${fmt(cv.rmse)}${u}`) : ""}
        ${front ? tile("Trade-off points", String(d.n_front), `${d.generations} generations of ${d.pop}`) : ""}</div>
      <div class="rgrid">
        <div class="box"><div class="bt">Single objective <span class="hint">${esc(m.label)}</span></div>
          ${tbl(["Parameter", "Optimum", "Range searched", "Suggested next run"], optRows)}
          <div class="row gap"><button class="btn sm primary" data-optqueue="optimum" ${r.optimum ? "" : "disabled"}>${I("play")}Queue a run at the optimum</button>
            <button class="btn sm" data-optqueue="next" ${r.next_run ? "" : "disabled"}>${I("plus")}Queue the suggested run</button></div>
          <p class="hint">An optimum sitting on the edge of the range searched almost always means the real one lies outside it — widen the study and run it again.</p></div>
        <div class="box"><div class="bt">Several objectives at once <span class="hint">NSGA-II</span></div>
          <div style="margin:4px 0 8px">${picks || '<div class="hint">No finished response yet.</div>'}</div>
          <button class="btn sm primary" id="optPareto" ${mu.busy || mu.responses.length < 2 ? "disabled" : ""}>${I("optimize")}${mu.busy ? "Searching…" : "Find the trade-off front"}</button>
          ${front ? canvas("optPareto2", 300) : ""}
          ${d && d.error ? `<div class="note warn" style="margin-top:8px">${esc(d.error)}</div>` : ""}
          ${front && d.knee_y ? `<p class="hint">Each point is a design where nothing can be improved without giving something else up. The most balanced of them is at ${d.responses.map((k, i) => `${esc((metrics.find((x) => x.key === k) || {}).label || k)} ${fmt(d.knee_y[i])}`).join(", ")}.</p>` : ""}
          ${front ? `<p class="hint">Every front is only as good as the models under it: ${d.surrogates.map((s) => `${esc((metrics.find((x) => x.key === s.response) || {}).label || s.response)} R² ${fmt(s.r2)}`).join(" · ")}.</p>` : ""}
        </div>
      </div>`;
    $$("[data-mresp]").forEach((el) => { el.onchange = () => {
      const k = el.dataset.mresp;
      mu.responses = el.checked ? [...new Set([...mu.responses, k])] : mu.responses.filter((x) => x !== k);
      renderOpt();
    }; });
    $$("[data-mgoal]").forEach((el) => { el.onchange = () => { mu.goals[el.dataset.mgoal] = el.value; }; });
    const pb = $("#optPareto");
    if (pb) pb.onclick = runPareto;
    if (front) {
      const ix = 0, iy = Math.min(1, d.responses.length - 1);
      const lab = (i) => { const mm = metrics.find((x) => x.key === d.responses[i]) || {}; return (mm.label || d.responses[i]) + (mm.unit && mm.unit !== "-" ? ` [${mm.unit}]` : ""); };
      CH.bubble($("#optPareto2"), {
        points: front.map((row) => ({ x: row[ix], y: row[iy], c: NaN, s: NaN })),
        xlabel: lab(ix), ylabel: lab(iy) });
    }
  }

  function renderOpt() {
    const sel = $("#optSel"), resp = $("#optResp"), goalSel = $("#optGoal"), body = $("#optBody"), info = $("#optInfo");
    if (!sel || !body || !resp) return;
    const o = state.opt, d = state.doeData;
    sel.innerHTML = state.doeList.map((s) => `<option value="${s.id}" ${s.id === state.doeId ? "selected" : ""}>${esc(s.name)} (${s.n_cases})</option>`).join("") || '<option value="">No study</option>';
    const metrics = (d && d.metrics) || [];
    // a property the study computed, not a realised input (the default of the Sensitivity tab too)
    if (metrics.length && !metrics.some((m) => m.key === o.response)) o.response = saDefaultResponse(metrics);
    resp.innerHTML = metrics.map((m) => `<option value="${esc(m.key)}" ${m.key === o.response ? "selected" : ""}>${esc(m.label)}${m.unit && m.unit !== "-" ? ` [${esc(m.unit)}]` : ""}</option>`).join("") || '<option value="">No finished run yet</option>';
    if (goalSel) goalSel.value = o.goal;
    const tgt = $("#optTarget");
    if (tgt) { tgt.hidden = o.goal !== "target"; if (o.target !== null && o.target !== undefined) tgt.value = o.target; }
    const btn = $("#optRun");
    if (btn) { btn.innerHTML = `${I("surrogate")}${o.busy ? "Working…" : "Run optimisation"}`; btn.disabled = !!o.busy || !metrics.length; }
    const done = d ? d.rows.filter((r) => r.state === "done").length : 0;
    if (info) info.textContent = d ? `${d.name} · ${done} of ${d.n_cases} runs finished` : "No study is selected";
    // bound before the early return below: on a tab that has not been run yet
    // the stage buttons exist but would carry no handler, so the second step
    // could not be reached at all
    bindOptStage();
    const r = o.data;
    if (!r || r.error) {
      body.innerHTML = `<div class="empty">${I("optimize")}<div><b>${r && r.error ? esc(r.error) : "No optimisation has been run yet."}</b><br>
        Choose a study and a response, then <i>Run optimisation</i>: the key design factors, a surrogate model of the study and its optimum are computed from the finished runs.</div></div>`;
      return;
    }
    bindOptStage();
    // step 1 answers "is this model any good", step 2 "what does it tell me to
    // build" - mixing them hid whether the answer rested on anything
    if (o.stage === "optimise") { renderOptStage2(body, r, metrics); return; }
    const m = metrics.find((x) => x.key === r.response) || { label: r.response, unit: "" };
    const u = m.unit && m.unit !== "-" ? ` ${m.unit}` : "";
    const cv = r.surrogate && r.surrogate.cv;
    const eff = r.effects || [];
    const hasSobol = eff.some((e) => e.sobol_total !== undefined && e.sobol_total !== null);
    const goalTxt = { max: "maximise", min: "minimise", target: `reach ${fmt(r.target)}` }[r.goal] || r.goal;
    const tile = (l, v, dd) => `<div class="tile"><div class="l">${l}</div><div class="v">${v}</div><div class="d">${dd || ""}</div></div>`;
    const ob = r.observed_best || {};
    const rows = eff.map((e) => [esc(e.name),
      hasSobol ? fmt(100 * (e.sobol_total || 0)) + " %" : "—",
      hasSobol ? fmt(100 * (e.sobol_first || 0)) + " %" : "—",
      fmt(e.src), fmt(e.pearson), `${fmt(e.sampled_min)} … ${fmt(e.sampled_max)}`]);
    const optRows = r.optimum ? r.parameters.map((n, i) => [esc(n), `<b>${fmt(r.optimum.x[i])}</b>`,
      `${fmt(r.bounds[i][0])} … ${fmt(r.bounds[i][1])}`, r.next_run ? fmt(r.next_run.x[i]) : "—"]) : [];
    body.innerHTML = `<div class="big">
        ${tile("Best run so far", fmt(ob.value) + u, esc(ob.label || ""))}
        ${r.optimum ? tile("Predicted optimum", fmt(r.optimum.predicted) + u, `± ${fmt(r.optimum.std)} (1σ of the surrogate)`) : ""}
        ${cv ? tile("Surrogate accuracy", "R² " + fmt(cv.r2), `${cv.folds === r.n_points ? "leave-one-out" : cv.folds + "-fold"} · RMSE ${fmt(cv.rmse)}${u}`) : ""}
        ${tile("Runs used", String(r.n_points), `${r.parameters.length} parameter${r.parameters.length === 1 ? "" : "s"} · ${goalTxt}`)}</div>
      <div class="rgrid">
        <div class="box" style="grid-column:1/-1"><div class="bt">Key design factors <span class="hint">${hasSobol ? "share of the response variance each input explains" : "standardised regression coefficients"}</span></div>
          ${canvas("optSens", 30 * Math.max(eff.length, 1) + 26)}
          ${tbl(["Parameter", "Sobol total", "Sobol first order", "Std. regression coeff.", "Pearson r", "Range covered"], rows)}
          <p class="hint">The total index counts everything an input takes part in, the first-order index only what it does on its own; the difference is interaction with other inputs. The standardised coefficient keeps the sign, so it also says in which direction the response moves.${r.linear_r2 === null || r.linear_r2 === undefined ? "" : ` A purely linear model explains R² = ${fmt(r.linear_r2)} of this response.`}</p></div>
        ${cv ? `<div class="box"><div class="bt">Surrogate check <span class="hint">${esc(r.surrogate.kind)}</span></div>${canvas("optParity", 280)}
          <p class="hint">Every point was predicted by a model fitted without it, so this is the error to expect from the optimum below, not the fit quality on its own training data.</p></div>` : ""}
        <div class="box"><div class="bt">Optimum and the next run</div>
          ${tbl(["Parameter", "Optimum", "Range searched", "Suggested next run"], optRows)}
          ${r.next_run ? '<p class="hint">The suggestion maximises expected improvement: a good predicted value weighed against the uncertainty of the surrogate, so it is where one more real run adds most.</p>' : ""}
          <div class="row gap"><button class="btn sm primary" data-optqueue="optimum" ${r.optimum ? "" : "disabled"}>${I("play")}Queue a run at the optimum</button>
            <button class="btn sm" data-optqueue="next" ${r.next_run ? "" : "disabled"}>${I("plus")}Queue the suggested run</button></div></div>
      </div>`;
    if (eff.length) CH.bars($("#optSens"), { labels: eff.map((e) => e.name),
      values: eff.map((e) => 100 * (hasSobol ? (e.sobol_total || 0) : Math.abs(e.src || 0))),
      unit: " %", max: 100, colors: eff.map((_, i) => VIVID[i % VIVID.length]) });
    if (cv) CH.scatter($("#optParity"), { points: cv.actual.map((a, i) => ({ x: a, y: cv.predicted[i] })),
      xlabel: `Computed ${m.label}${u}`, ylabel: `Predicted${u}`, unity: true, label: "Cross-validated prediction" });
  }

  /* ================================================================ viewer */
  function syncViewerControls() {
    const S = V.state;
    $("#vField").value = state.demShown ? "@dem" : state.pressShown ? "@press" : S.field;
    $("#vLog").checked = S.log;
    $("#vRange").value = S.range;
    $("#vFaces").checked = S.faces;
    $("#vParticles").checked = S.particles;
    $$("#vSurfStyle button").forEach((b) => b.classList.toggle("on", b.dataset.style === S.surfStyle));
    const hasVox = S.meta && (S.meta.voxel_style || S.meta.voxel_volume);
    const hasFem = !!(S.meta && S.meta.fem && (S.meta.fem.fields || []).length);
    const vsb = $("#vSurfStyle"); if (vsb) vsb.style.display = hasVox || hasFem ? "" : "none";
    const vsh = $("#vSurfStyleHint"); if (vsh) vsh.style.display = hasVox || hasFem ? "" : "none";
    const fb = $("#vStyleFem"); if (fb) fb.style.display = hasFem ? "" : "none";
    const fer = $("#vFemEdgesRow"); if (fer) fer.style.display = hasFem && S.surfStyle === "fem" ? "" : "none";
    const fe = $("#vFemEdges"); if (fe) fe.checked = !!S.femEdges;
    // a large RVE whose particles are drawn in a corner region says so
    const rn = $("#vRegionNote");
    if (rn) { const t = V.regionNote ? V.regionNote() : ""; rn.textContent = t; rn.hidden = !t; }
    // the same, on the 3D view itself: a smooth view of a corner region is
    // otherwise easily taken for the whole RVE
    const rb = $("#vRegionBanner");
    if (rb) {
      const sr = S.meta && S.meta.surface_region;
      const on = !!sr && S.surfStyle !== "voxels" && S.particles;
      rb.hidden = !on;
      if (on) rb.textContent = `Smooth surfaces of a corner region only (${Number(sr.n_particles).toLocaleString("en-US")} of ${Number(sr.n_total).toLocaleString("en-US")} particles, outlined in orange) - Voxels shows the whole RVE. Results use the whole RVE.`;
    }
    $("#vVolume").checked = S.volume;
    // the volume rendering is of a field: with the structure alone it has nothing to draw
    $("#vVolume").disabled = !S.field;
    const vvr = $("#vVolumeRow"); if (vvr) vvr.title = S.field ? "" : "Choose a field to render it as a volume";
    $("#vNetwork").checked = S.networkOn;
    $("#vShowX").checked = S.show.x; $("#vShowY").checked = S.show.y; $("#vShowZ").checked = S.show.z;
    $$("#vMode button").forEach((b) => b.classList.toggle("on", b.dataset.m === S.mode));
    $$("#vAxis2d button").forEach((b) => b.classList.toggle("on", b.dataset.a === S.axis2d));
    const op = $("#vOpacity");
    if (op) { op.value = S.opacity; $("#vOpacityV").textContent = S.opacity.toFixed(2); }
    renderPhaseRows();
    // the phase list belongs to the loaded run, so the swatches are rebuilt
    // whenever the controls are synchronised rather than once at start-up
    renderColourSwatches();
    [["vAmbient", "ambient"], ["vDiffuse", "diffuse"], ["vSpecular", "specular"]].forEach(([id, k]) => {
      const el = $("#" + id), out = $("#" + id + "V");
      if (el) { el.value = S.light[k]; if (out) out.textContent = S.light[k].toFixed(2); }
    });
    const sh = $("#vShade"); if (sh) sh.checked = !!S.light.shade;
    const vc = $("#vVoxCrisp"); if (vc) vc.checked = S.voxCrisp !== false;
    const vg = $("#vVoxGrid"); if (vg) { vg.checked = !!S.voxGrid; vg.disabled = S.voxCrisp === false; }
    ["vVoxCrispRow", "vVoxGridRow"].forEach((id) => { const r = $("#" + id); if (r) r.style.display = S.surfStyle === "voxels" ? "" : "none"; });
    const ed = $("#vEdges"); if (ed) ed.checked = !!S.light.edges;
    // arrows exist only for a quantity that was solved as a vector
    const vm = V.vectorFor ? V.vectorFor(S.field) : null;
    const vv = $("#vVectors");
    if (vv) { vv.checked = S.vectors && !!vm; vv.disabled = !vm; }
    const vrow = $("#vVectorsRow");
    if (vrow) vrow.title = vm ? `Arrows of ${vm.label}` : "The displayed quantity has no vector field";
    const ps = $("#vPath");
    if (ps) ps.value = S.pathKey || "";
    const an = $("#vAnimate");
    if (an) an.checked = S.pathAnim;
    const pinfo = $("#vPathInfo");
    if (pinfo) {
      const pm = V.pathMeta ? V.pathMeta() : null, sm = pm ? pm.summary || {} : {};
      pinfo.textContent = !pm ? "Field lines are written for solved vector fields; a percolation run adds the route of the largest sphere that passes."
        : pm.kind === "particle" ? `A sphere of ${fmt(pm.diameter_um)} µm follows the route of its centre; the tube is the route itself.`
        : `${pm.n_lines} field lines${sm.tortuosity ? `, mean length / straight distance ${fmt(sm.tortuosity)}` : ""}.`;
    }
    const [lo, hi] = V.currentRange();
    if (S.range !== "manual") { $("#vMin").value = S.field ? +lo.toPrecision(4) : ""; $("#vMax").value = S.field ? +hi.toPrecision(4) : ""; }
  }
  /* The particle dynamics in the 3D/2D View: its own sheared box, chosen in
     the displayed-quantity list like a field (or shown alone when the run
     made no voxel RVE). */
  let demView = null;
  async function showDemInView(on) {
    const host = $("#vDem");
    state.demShown = !!on;
    const sw = $("#vDemOn");
    if (sw) sw.checked = !!on;
    if (!on) { if (demView) { demView.stop(); demView = null; } host.hidden = true; return; }
    host.hidden = false;
    const id = state.resultJob;
    try {
      const m = await (await fetch(`/api/jobs/${id}/view/meta.json`, { cache: "no-store" })).json();
      if (!m.dem) { host.innerHTML = `<div class="hint" style="margin:auto">This run has no particle dynamics.</div>`; return; }
      if (demView) demView.stop();
      demView = await window.DemPlayer(host, id, m.dem, m.built, state.result && state.result.name, { fill: true });
    } catch (e) { host.innerHTML = `<div class="hint" style="margin:auto">The particle dynamics could not be shown: ${esc(e.message)}</div>`; }
  }
  /* The compression step by step in the 3D/2D View: the whole box of every
     step (a run that kept them), chosen in the displayed-quantity list like a
     field or with the switch of its Display section. */
  let pressView = null;
  async function showPressInView(on) {
    const host = $("#vPress");
    if (!host) return;
    state.pressShown = !!on;
    const sw = $("#vPressOn");
    if (sw) sw.checked = !!on;
    if (!on) { if (pressView) { pressView.stop(); pressView = null; } host.hidden = true; host.innerHTML = ""; return; }
    if (state.demShown) await showDemInView(false);
    host.hidden = false;
    const id = state.resultJob;
    try {
      const m = await (await fetch(`/api/jobs/${id}/view/meta.json`, { cache: "no-store" })).json();
      if (pressView) { pressView.stop(); pressView = null; }
      pressView = await window.Press3D(host, id, m, { fill: true, name: state.result && state.result.name });
      if (!pressView) host.innerHTML = `<div class="hint" style="margin:auto">This run kept no steps of a compression in 3D.</div>`;
    } catch (e) { host.innerHTML = `<div class="hint" style="margin:auto">The compression could not be shown: ${esc(e.message)}</div>`; }
  }
  const hasDem = (r) => !!(r && r.properties && r.properties.viscosity && r.properties.viscosity.dem && r.properties.viscosity.dem.anim);
  async function openViewer(prefer) {
    // a finished run followed here whose result the page has not loaded yet
    if (!state.result && state.active && state.activeState === "done") await loadResult(state.active, true);
    const id = state.resultJob;
    const info = $("#vInfo");
    let viewDem = false;
    if (id && state.result && !state.result.view) {
      // no voxel view: the particle dynamics may be the run's view
      try { viewDem = !!(await (await fetch(`/api/jobs/${id}/view/meta.json`, { cache: "no-store" })).json()).dem; } catch (e) { viewDem = false; }
    }
    $("#vDemSec").style.display = viewDem ? "" : "none";
    if (id && state.result && !state.result.view && (viewDem || hasDem(state.result))) {
      // no voxel RVE in this run: the particle dynamics is the view
      $("#vField").innerHTML = `<optgroup label="Particle dynamics"><option value="@dem">Sheared particles (the particle-dynamics box)</option></optgroup>`;
      $("#vField").value = "@dem";
      state.viewerJob = id; state.viewerSig = "dem";
      $("#vDemSec").style.display = "";
      info.textContent = "No voxel RVE in this run: the particle dynamics packed and sheared its own particles";
      await showDemInView(true);
      return;
    }
    if (state.demShown && state.viewerJob !== id) await showDemInView(false);
    if (state.pressShown && state.viewerJob !== id) await showPressInView(false);
    if (!id || !state.result || !state.result.view) {
      // a run or DOE case without a structure says why, not the Home-tab hint (5.14.0: a failed DOE case read as
      // "a preset is selected")
      const nr = state.noResult && state.noResult.id === state.active ? state.noResult : null;
      const who = nr ? `<b>${esc(nr.label || "This run")}</b>` : "";
      const why = !nr ? `<b>No structure is displayed.</b><br>A preset is selected on the Home tab; <i>Generate structure</i> or <i>Run analyses</i> then fills this view.`
        : nr.state === "failed" ? `${who} failed and left no structure to show.<br>Its console (Runs list → the run) gives the reason.`
        : nr.state === "stopped" ? `${who} was stopped and left no structure to show.`
        : `${who} has no structure yet: it is ${esc((STATE[nr.state] || nr.state).toLowerCase())}.<br>This view fills when the run has built its structure.`;
      V.showEmpty(`${I("cube")}<div>${why}</div>`);
      info.textContent = "";
      return;
    }
    try {
      const meta = await V.open(id);
      // a later request (another run clicked meanwhile) has taken over
      if (!meta) return;
      const S = V.state;
      // the lists are rebuilt when the run's view has gained fields too, not
      // only for another run: a run continued with more analyses keeps its id
      const sig = V.metaSig(meta);
      if (state.viewerJob !== id || state.viewerSig !== sig) {
        state.viewerJob = id;
        state.viewerSig = sig;
        const groups = {};
        meta.fields.forEach((f) => { (groups[f.group] = groups[f.group] || []).push(f); });
        $("#vField").innerHTML = `<option value="">Structure (phases)</option>` + Object.entries(groups).map(([g, fs]) => `<optgroup label="${esc(g)}">${fs.map((f) => `<option value="${f.key}">${esc(f.label)}</option>`).join("")}</optgroup>`).join("")
          + (meta.dem ? `<optgroup label="Particle dynamics"><option value="@dem">Sheared particles (the particle-dynamics box)</option></optgroup>` : "")
          + (meta.press && meta.press.steps3d ? `<optgroup label="${meta.press.kind === "sintering" ? "Sintering" : "Compression"}"><option value="@press">The ${meta.press.kind === "sintering" ? "drying and sintering" : "compression"} step by step (the whole box)</option></optgroup>` : "");
        $("#vDemSec").style.display = meta.dem ? "" : "none";
        $("#vPressSec").style.display = meta.press && meta.press.steps3d ? "" : "none";
        if (meta.press) $("#vPressLab").textContent = meta.press.kind === "sintering" ? "Show the drying and sintering step by step" : "Show the compression step by step";
        renderPhaseRows();
        $("#vNetworkRow").style.display = meta.network ? "" : "none";
        $("#vVolumeRow").style.display = V.can.volume() ? "" : "none";
        const paths = meta.paths || [], vecs = meta.vectors || [];
        const psel = $("#vPath"), psec = $("#vPathsSec");
        if (psel) psel.innerHTML = `<option value="">None</option>` + paths.map((p) => `<option value="${p.key}">${esc(p.label)}</option>`).join("");
        if (psec) psec.style.display = paths.length || vecs.length ? "" : "none";
        V.syncSliders();
        info.textContent = `Grid ${meta.full_shape.join("×")} → viewer ${meta.shape.join("×")} (${V.fmtL ? V.fmtL(meta.spacing_um) : fmt(meta.spacing_um) + " µm"}) · ${meta.surfaces.reduce((s, x) => s + x.n_tris, 0).toLocaleString()} surface triangles`;
        syncViewerControls();
        setTimeout(async () => { await V.refresh(true); V.camera("iso"); }, 30);
      }
      if (prefer !== undefined) {
        // "lines:<key>" and "path_…" ask for a route through the structure,
        // anything else for a scalar field
        const want = prefer.startsWith("lines:") ? prefer.slice(6) : (prefer.startsWith("path_") ? prefer : null);
        const pp = want ? (meta.paths || []).find((x) => x.key === want || x.key.startsWith(want)) : null;
        if (pp) {
          S.pathKey = pp.key;
          S.pathAnim = true;
          S.networkOn = false;
          // a translucent structure with the route inside it, the way a
          // percolation path is normally presented
          S.field = "";
          S.faces = false;
          S.particles = true;
          S.opacity = 0.22;
        } else {
          const f = prefer === "" ? null : meta.fields.find((x) => x.key.startsWith(prefer));
          S.field = f ? f.key : (prefer === "" ? "" : S.field);
          if (f) S.log = !!f.log;
          S.particles = true;
          if (!(meta.surfaces || []).length) S.faces = !!S.field;
          S.range = "auto";
        }
        V.fitStyle();
      }
      syncViewerControls();
      await V.refresh(true);
    } catch (err) {
      V.showEmpty(`${I("warn")}<div>The viewer could not be opened: ${esc(err.message)}</div>`);
    }
  }
  let rafPending = false;
  function sliceMoved() {
    V.syncSliders();
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(async () => { rafPending = false; await V.refresh(false); });
  }
  async function screenshot() {
    const url = await V.screenshot();
    if (!url) { toast("No 3D view is available."); return; }
    download(`${state.result ? state.result.name : "view"}_screen.png`, await (await fetch(url)).blob());
  }
  async function recordGif() {
    if (!V.hasData()) { toast("No structure is displayed."); return; }
    if (V.state.mode === "2d") { toast("The animated GIF is made of the 3D view."); return; }
    const btn = $("#vGif");
    btn.disabled = true;
    try {
      const S = V.state, what = S.pathKey || S.field || "structure";
      const name = `${(state.result ? state.result.name : "view").replace(/[^\w.-]+/g, "_")}_${String(what).replace(/[^\w.-]+/g, "_")}.gif`;
      const size = await V.recordGif({ filename: name, onProgress: (i, n) => { btn.innerHTML = `<span style="font:600 9px system-ui">${Math.round(100 * i / n)}%</span>`; } });
      if (size) toast(`Saved ${name} (${(size / 1e6).toFixed(1)} MB).`);
    } catch (e) { toast("The GIF could not be made: " + e.message, 6000); }
    finally { btn.disabled = false; btn.innerHTML = `<span style="font:600 10px system-ui;letter-spacing:.3px">GIF</span>`; }
  }
  async function hiresRender() {
    if (!V.hasData()) { toast("No structure is displayed."); return; }
    const S = V.state, req = V.renderRequest(), kind = S.mode === "2d" ? "slice" : "scene";
    const btn = $("#vRender");
    btn.disabled = true; btn.innerHTML = "…";
    try {
      const r = await fetch(`/api/jobs/${state.resultJob}/render`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, req }) });
      if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error || r.statusText); }
      download(`${state.result.name}_${req.field || "structure"}_${kind}.png`, await r.blob());
      toast("The PyVista figure has been saved.");
    } catch (err) { toast("Rendering failed: " + err.message.slice(0, 400), 7000); }
    finally { btn.disabled = false; btn.innerHTML = I("image"); }
  }
  /* Every phase drawn in 3D on its own row (5.11.0): shown or hidden, its own opacity (times the overall one),
     and Solo - the others turned to ghosts - so that one filler of a blend can be looked at through the rest, in
     the structure and with a result alike. */
  const GHOST = 0.1;
  function renderPhaseRows() {
    const box = $("#vPhaseToggles");
    if (!box) return;
    const S = V.state, meta = S.meta;
    if (!meta) { box.innerHTML = '<div class="hint">Open a run to see its phases.</div>'; return; }
    const shown = new Set([...(meta.surfaces || []).map((s) => s.label), ...Object.keys((meta.fem || {}).labels || {}).map(Number),
      ...meta.labels.filter((l) => !(l.kind === "matrix" || l.kind === "interphase") && l.vf > 0).map((l) => l.value)]);
    const rows = meta.labels.filter((l) => shown.has(l.value));
    if (!rows.length) { box.innerHTML = '<div class="hint">No particle or pore phase in this run.</div>'; return; }
    const solo = S._solo;
    box.innerHTML = rows.map((l) => {
      const p = S.popac[l.value] === undefined ? 1 : +S.popac[l.value];
      return `<div class="phrow ${S.hidden[l.value] ? "off" : ""} ${solo === l.value ? "solo" : ""}" title="${esc(l.name)}${l.vf !== undefined ? ` · ${(100 * l.vf).toFixed(1)} vol%` : ""}">
          <input type="checkbox" data-hide="${l.value}" ${S.hidden[l.value] ? "" : "checked"} title="Show or hide this phase">
          <i style="background:${S.colours[l.value] || l.color}"></i><span>${esc(l.name)}</span>
          <input type="range" min="0" max="1" step="0.05" value="${p}" data-popac="${l.value}" title="This phase's opacity (times the overall opacity)">
          <em>${p.toFixed(2)}</em>
          <button class="btn xs ${solo === l.value ? "on" : ""}" data-solo="${l.value}" title="This phase alone: the others become faint ghosts (again: everything back)">Solo</button></div>`;
    }).join("") + `<div class="row gap" style="margin-top:4px"><button class="btn xs" data-phreset>All shown, opaque</button>
        <button class="btn xs" data-phghost title="Every phase translucent (0.3): the inside of the packing shows">All translucent</button></div>
      <div class="hint">The opacity reaches its value through about six voxels of a phase (Voxels style) or on each surface (Smooth, FEM mesh); a field is coloured on whatever stays visible.</div>`;
  }
  function onPhaseRows(e) {
    const S = V.state, t = e.target;
    if (t.dataset.popac !== undefined) {
      S.popac[t.dataset.popac] = +t.value;
      const em = t.nextElementSibling; if (em) em.textContent = (+t.value).toFixed(2);
      if (e.type === "input") { clearTimeout(S._popT); S._popT = setTimeout(() => V.refresh(true), 60); } else V.refresh(true);
      return true;
    }
    if (t.dataset.hide !== undefined && e.type === "change") {
      S.hidden[t.dataset.hide] = !t.checked; renderPhaseRows(); V.refresh(true); return true;
    }
    return false;
  }
  function onPhaseClick(e) {
    const S = V.state, b = e.target.closest("[data-solo],[data-phreset],[data-phghost]");
    if (!b || !S.meta) return;
    const labs = S.meta.labels.map((l) => l.value);
    if (b.dataset.solo !== undefined) {
      const k = +b.dataset.solo;
      if (S._solo === k) { S._solo = null; S.popac = S._soloBefore || {}; S.hidden = S._soloHidden || {}; }
      else {
        if (S._solo === null || S._solo === undefined) { S._soloBefore = Object.assign({}, S.popac); S._soloHidden = Object.assign({}, S.hidden); }
        S._solo = k;
        labs.forEach((v) => { S.popac[v] = v === k ? 1 : GHOST; });
        S.hidden = {};
      }
    } else if (b.dataset.phreset !== undefined) { S.popac = {}; S.hidden = {}; S._solo = null; S.opacity = 1; }
    else if (b.dataset.phghost !== undefined) { labs.forEach((v) => { S.popac[v] = 0.3; }); S._solo = null; }
    renderPhaseRows(); syncViewerControls(); V.refresh(true);
  }

  /* One swatch per phase. The colour belongs to the phase, not to the view, so
     it is taken from the labels of the loaded run and applies at once to the 3D
     surfaces, the 2D sections and every legend. */
  function renderColourSwatches() {
    const box = $("#vColours");
    if (!box) return;
    const S = V.state, labels = (S.meta && S.meta.labels) || [];
    if (!labels.length) { box.innerHTML = '<div class="hint">Open a run to choose its phase colours.</div>'; return; }
    // not .slrow: that is a 46px / 1fr / 62px grid built for sliders, and it
    // crushes a phase name like "Epoxy (EMC / underfill matrix)" into its label column
    box.innerHTML = labels.map((l, i) => (l.kind === "interphase" ? ""
      : `<label class="colrow" title="${esc(l.name)}">
           <input type="color" data-phcol="${i}" value="${S.colours[i] || l.color}">
           <span>${esc(l.name)}</span></label>`)).join("");
    $$("[data-phcol]", box).forEach((el) => {
      el.oninput = () => { V.state.colours[+el.dataset.phcol] = el.value; V.refresh(true); };
    });
  }

  function bindViewer() {
    const S = V.state;
    $("#vMode").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      S.mode = b.dataset.m; syncViewerControls(); V.syncSliders();
      setTimeout(() => V.refresh(true), 20);
    });
    $("#vAxis2d").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; S.axis2d = b.dataset.a; syncViewerControls(); V.syncSliders(); V.refresh(false); });
    $("#v2dSlice").addEventListener("input", (e) => { S.slices[S.axis2d] = +e.target.value; sliceMoved(); });
    $("#vField").addEventListener("change", (e) => {
      if (e.target.value === "@dem") { showPressInView(false); showDemInView(true); return; }
      if (e.target.value === "@press") { showPressInView(true); return; }
      if (state.demShown) showDemInView(false);
      if (state.pressShown) showPressInView(false);
      S.field = e.target.value;
      const f = S.meta && S.meta.fields.find((x) => x.key === S.field);
      // a field reads best on the RVE faces; surfaces return for the structure
      // the field colours the surfaces; whether the RVE faces are drawn is the
      // viewer's own setting and is left as the user put it
      S.log = f ? !!f.log : false; S.range = "auto"; S.particles = true;
      if (S._facesForParticles) { S.faces = false; S._facesForParticles = false; }
      if (S.field) S.networkOn = false;
      // no field, no volume rendering: the view it had changed for comes back
      if (!S.field && S.volume) {
        S.volume = false;
        if (!S.networkOn && S._insideBefore) { S.faces = S._insideBefore.faces; S.opacity = S._insideBefore.opacity; S._insideBefore = null; }
      }
      V.fitStyle();
      syncViewerControls(); V.refresh(true);
    });
    $("#vCmap").addEventListener("change", (e) => { S.cmap = e.target.value; V.refresh(true); });
    $("#vRange").addEventListener("change", (e) => { S.range = e.target.value; syncViewerControls(); V.refresh(true); });
    ["vMin", "vMax"].forEach((id) => $("#" + id).addEventListener("change", () => {
      S.vmin = $("#vMin").value === "" ? null : +$("#vMin").value; S.vmax = $("#vMax").value === "" ? null : +$("#vMax").value;
      S.range = "manual"; $("#vRange").value = "manual"; V.refresh(true);
    }));
    $("#vLog").addEventListener("change", (e) => { S.log = e.target.checked; syncViewerControls(); V.refresh(true); });
    ["x", "y", "z"].forEach((a) => {
      $("#vS" + a).addEventListener("input", (e) => { S.slices[a] = +e.target.value; sliceMoved(); });
      $("#vShow" + a.toUpperCase()).addEventListener("change", (e) => { S.show[a] = e.target.checked; V.refresh(true); });
    });
    // a control missing from an older cached page must not stop the rest of the UI
    const tog = (id, key) => { const el = $("#" + id); if (el) el.addEventListener("change", (e) => { S[key] = e.target.checked; V.refresh(true); }); };
    tog("vFaces", "faces"); tog("vClip", "clip"); tog("vColorParticles", "colorParticles");
    // a field with the RVE faces off and the particles switched off left an empty box under a colour bar (5.14.0):
    // the faces then show the field; the particles back, the faces are put back as they were (a faces tick of the
    // user's own in between is kept)
    { const fEl = $("#vFaces"); if (fEl) fEl.addEventListener("change", () => { S._facesForParticles = false; }); }
    { const pEl = $("#vParticles");
      if (pEl) pEl.addEventListener("change", (e) => {
        S.particles = e.target.checked;
        const inner = S.volume || S.networkOn || S.show.x || S.show.y || S.show.z;
        if (!S.particles && S.field && !S.faces && !inner) { S.faces = true; S._facesForParticles = true; }
        else if (S.particles && S._facesForParticles) { S.faces = false; S._facesForParticles = false; }
        syncViewerControls(); V.refresh(true);
      }); }
    tog("vVoxCrisp", "voxCrisp"); tog("vVoxGrid", "voxGrid");
    const styleSeg = $("#vSurfStyle");
    if (styleSeg) styleSeg.addEventListener("click", (e) => {
      const b = e.target.closest("[data-style]");
      if (!b) return;
      S.surfStyle = b.dataset.style; S.particles = true; S._femAuto = false;
      if (S._facesForParticles) { S.faces = false; S._facesForParticles = false; }
      syncViewerControls(); V.refresh(true);
    });
    tog("vOutline", "outline"); tog("vOutlines2d", "outlines2d"); tog("vPbounds2d", "pbounds2d"); tog("vParallel", "parallel"); tog("vAxes", "axes");
    // the pore network and the volume rendering are inside the RVE: the opaque faces and particles hid them, so a
    // tick changed nothing on screen (5.14.0). Switched on, the faces go and the particles turn see-through; switched
    // off, the view is put back as it was.
    const inside = (id, key) => {
      const el = $("#" + id);
      if (!el) return;
      el.addEventListener("change", (e) => {
        S[key] = e.target.checked;
        if (S[key]) {
          if (!S._insideBefore) S._insideBefore = { faces: S.faces, opacity: S.opacity };
          S.faces = false;
          S.opacity = Math.min(S.opacity, key === "volume" ? 0.15 : 0.25);
        } else if (!S.volume && !S.networkOn && S._insideBefore) {
          S.faces = S._insideBefore.faces; S.opacity = S._insideBefore.opacity; S._insideBefore = null;
        }
        syncViewerControls(); V.refresh(true);
      });
    };
    inside("vVolume", "volume"); inside("vNetwork", "networkOn");
    tog("vAnimate", "pathAnim");
    // lighting is re-applied to the actors already on screen, so a slider moves
    // the structure that is being looked at rather than only the next one
    const lightSlider = (id, key) => {
      const el = $("#" + id), out = $("#" + id + "V");
      if (!el) return;
      el.addEventListener("input", () => {
        S.light[key] = +el.value;
        if (out) out.textContent = (+el.value).toFixed(2);
        V.refresh(true);
      });
    };
    lightSlider("vAmbient", "ambient"); lightSlider("vDiffuse", "diffuse"); lightSlider("vSpecular", "specular");
    const lightTog = (id, key) => { const el = $("#" + id); if (el) el.addEventListener("change", (e) => { S.light[key] = e.target.checked; V.refresh(true); }); };
    lightTog("vShade", "shade"); lightTog("vEdges", "edges");
    const creset = $("#vColourReset");
    if (creset) creset.addEventListener("click", () => { V.state.colours = {}; renderColourSwatches(); V.refresh(true); });
    // arrows and routes live inside the sample: opaque RVE faces would hide
    // every one of them, so switching either on clears the view first
    const vecBox = $("#vVectors");
    if (vecBox) vecBox.addEventListener("change", (e) => {
      S.vectors = e.target.checked;
      // the arrows stand in the matrix and inside the particles: opaque
      // particles hid most of them, so the particles turn see-through
      if (S.vectors) { S.faces = false; S.volume = false; if (S.opacity > 0.35) { S._opacityBefore = S.opacity; S.opacity = 0.3; } }
      else { if (S.field) S.faces = true; if (S._opacityBefore) { S.opacity = S._opacityBefore; S._opacityBefore = null; } }
      syncViewerControls(); V.refresh(true);
    });
    // the label follows the slider, the scene is rebuilt when it is released
    [["vVecDensity", "vecDensity"], ["vVecScale", "vecScale"]].forEach(([id, key]) => {
      const el = $("#" + id);
      if (!el) return;
      el.addEventListener("input", (e) => { S[key] = +e.target.value; $("#" + id + "V").textContent = S[key].toFixed(1); });
      el.addEventListener("change", () => V.refresh(true));
    });
    const vecUni = $("#vVecUniform");
    if (vecUni) vecUni.addEventListener("change", (e) => { S.vecUniform = e.target.checked; V.refresh(true); });
    const pathSel = $("#vPath");
    if (pathSel) pathSel.addEventListener("change", (e) => {
      S.pathKey = e.target.value;
      if (S.pathKey) {
        S.faces = false; S.networkOn = false; S.particles = true;
        S.opacity = Math.min(S.opacity, 0.25);
      } else if (S.field) {
        S.faces = true; S.particles = false; S.opacity = 1;
      }
      syncViewerControls(); V.refresh(true);
    });
    $("#vOpacity").addEventListener("input", (e) => { S.opacity = +e.target.value; $("#vOpacityV").textContent = S.opacity.toFixed(2); V.refresh(true); });
    $("#vPhaseToggles").addEventListener("change", onPhaseRows);
    $("#vPhaseToggles").addEventListener("input", onPhaseRows);
    $("#vPhaseToggles").addEventListener("click", onPhaseClick);
    tog("vFemEdges", "femEdges");
    $$("[data-cam]").forEach((b) => b.addEventListener("click", () => V.camera(b.dataset.cam)));
    $("#vShot").addEventListener("click", screenshot);
    $("#vGif").addEventListener("click", recordGif);
    const lbox = $("#liveBox");
    if (lbox) lbox.addEventListener("click", (e) => {
      const f = e.target.closest("[data-livepick]");
      if (f) { state.livePick = f.dataset.livepick; renderLive(); return; }
      const img = e.target.closest(".livemain img");
      if (img) window.open(img.src, "_blank");
    });
    $("#vRender").addEventListener("click", hiresRender);
    let redraw = null;
    window.addEventListener("resize", () => {
      if (state.center === "vis") V.refresh(false);
      // the charts of the results are drawn for the width they had: draw them again, or the browser stretches them
      clearTimeout(redraw); redraw = setTimeout(() => { if (state.center === "res") draws.forEach((d) => { try { d(); } catch (e) { console.warn(e); } }); }, 200);
    });
  }

  /* ================================================================ report and database */
  function renderReport() {
    const id = state.resultJob;
    if (!id) { $("#reportBar").innerHTML = '<span class="hint">No completed run is selected.</span>'; $("#reportFrame").removeAttribute("src"); return; }
    $("#reportBar").innerHTML = `${I("report")}<b>${esc(state.result ? state.result.name : id)}</b><div class="grow"></div>
      <a class="btn sm" href="/api/jobs/${id}/report" target="_blank">Open in a new tab</a><a class="btn sm" href="/api/jobs/${id}/download/report">${I("download")}Save HTML</a><a class="btn sm primary" href="/api/jobs/${id}/download/bundle">${I("zip")}Complete ZIP</a>`;
    const src = `/api/jobs/${id}/report`;
    if ($("#reportFrame").getAttribute("src") !== src) $("#reportFrame").setAttribute("src", src);
  }
  function openDatabase() {
    const g = Object.fromEntries(state.lib.groups.map((x) => [x.id, x.label]));
    const rows = allMaterials();
    $("#mTitle").innerHTML = `Material database <span class="hint">${rows.length} materials · ${esc(state.lib.note)}</span>`;
    $("#mBody").innerHTML = `<table class="grid" id="dbTable"><tr><th>Material</th><th>Group</th>${PROPS.map(([, l, un]) => `<th class="n">${l}<br><span class="hint">${un}</span></th>`).join("")}<th></th></tr>` +
      rows.map((r) => `<tr data-name="${esc((r.name + " " + (g[groupOf(r)] || "user")).toLowerCase())}" title="${esc(r.note || "")}"><td>${esc(r.name)}${isOverride(r.id) ? " (edited)" : ""}</td><td>${esc(g[groupOf(r)] || "User materials")}</td>` +
        PROPS.map(([k]) => `<td class="n">${fmt(r.props[k])}</td>`).join("") +
        `<td style="white-space:nowrap"><button class="btn sm" data-libmatrix="${r.id}">Use as matrix</button> <button class="btn sm" data-libadd="${r.id}">Add as phase</button></td></tr>`).join("") + "</table>";
    $("#mFilter").value = "";
    $("#modal").hidden = false;
    $("#mFilter").focus();
  }

  /* ================================================================ binding */
  function bind() {
    $("#brand").innerHTML = `${I("logo")}<div><b>MPSim</b><small>Material Property Simulation · RVE homogenisation of semiconductor materials</small></div>`;
    $("#btnRun").innerHTML = `${I("play")}Run`;
    $("#btnStop").innerHTML = `${I("stop")}Stop`;
    $("#ctabs [data-c=vis]").innerHTML = `${I("view3d")}3D / 2D View`;
    $("#ctabs [data-c=res]").innerHTML = `${I("table")}Result Viewer`;
    $("#ctabs [data-c=doe]").innerHTML = `${I("preset")}DOE`;
    const optTab = $("#ctabs [data-c=opt]");
    if (optTab) optTab.innerHTML = `${I("optimize")}Optimization`;
    const saTab = $("#ctabs [data-c=sa]");
    if (saTab) saTab.innerHTML = `${I("sensitivity")}Sensitivity`;
    bindSA();
    $("#ctabs [data-c=rep]").innerHTML = `${I("report")}Report`;
    if ($("#ctabs [data-c=ai]")) $("#ctabs [data-c=ai]").innerHTML = `${I("ai")}AI`;
    $("#ctabs [data-c=cal]").innerHTML = `${I("calibrate")}Calibration`;
    $("#doeCsv").innerHTML = `${I("download")}CSV`;
    $("#doeCsv").title = "Download the Cases table as it stands, also while the study runs";
    $("#doeDelete").innerHTML = `${I("delete")}Delete study`;
    $("#rptabs [data-r=display]").innerHTML = `${I("display")}Display`;
    $("#rptabs [data-r=runs]").innerHTML = `${I("runs")}Runs`;
    $("#hScene").innerHTML = `${I("view3d")}Scene`;
    $("#hDem").innerHTML = `${I("permeability")}Particle dynamics`;
    // runs kept on disk: a folder path, or a run saved as a ZIP
    $("#runsOpen").innerHTML = `${I("open")}Open folder`;
    $("#runsImport").innerHTML = `${I("zip")}Import ZIP`;
    $("#runsOpen").addEventListener("click", () => { const r = $("#runsOpenRow"); r.hidden = !r.hidden; if (!r.hidden) $("#runsOpenPath").focus(); });
    const openRuns = async () => {
      const p = $("#runsOpenPath").value.trim();
      if (!p) return;
      try {
        const r = await api("POST", "/api/runs/open", { path: p });
        // the DOE studies of the folder open in the DOE tab as they were (5.6.7)
        const studies = r.studies || [], rebuilt = studies.filter((s) => s.source === "rebuilt").length;
        toast(r.kind === "run" ? "The run is in the list."
          : `${r.runs} run${r.runs === 1 ? "" : "s"} of ${r.folder} are in the list (under Other work folders).`
            + (studies.length ? ` ${studies.length} DOE stud${studies.length === 1 ? "y is" : "ies are"} in the DOE tab${rebuilt ? ` (${rebuilt} rebuilt from ${rebuilt === 1 ? "its" : "their"} runs)` : ""}.` : ""), 8000);
        $("#runsOpenRow").hidden = true; $("#runsOpenPath").value = "";
        await pollRuns();
        if (r.kind === "run" && r.ids && r.ids[0]) openJob(r.ids[0]);
        else if (studies.length) { await loadDoeList(); await openDoe(studies[0].id); setCenter("doe"); }
      } catch (err) { toast(err.message, 8000); }
    };
    $("#runsOpenGo").addEventListener("click", openRuns);
    $("#runsOpenPath").addEventListener("keydown", (e) => { if (e.key === "Enter") openRuns(); });
    $("#runsImport").addEventListener("click", () => $("#runsImportFile").click());
    $("#runsImportFile").addEventListener("change", async (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      toast(`Unpacking ${f.name} …`);
      try {
        const r = await (await fetch("/api/runs/import", { method: "POST", body: fd })).json();
        if (!r.ok) throw new Error(r.error || "the import failed");
        toast(r.view ? "The run is in the list, with its 3D view." : "The run is in the list (results, figures and report; a Complete ZIP holds no 3D view - Export - Run folder ZIP does).", 7000);
        await pollRuns();
        openJob(r.id);
      } catch (err) { toast("The ZIP could not be imported: " + err.message, 8000); }
    });
    $("#vDemOn").addEventListener("change", async (e) => {
      if (e.target.checked && state.pressShown) await showPressInView(false);
      await showDemInView(e.target.checked);
      $("#vField").value = state.demShown ? "@dem" : V.state.field;
    });
    $("#hPress").innerHTML = `${I("view3d")}Process steps`;
    $("#vPressOn").addEventListener("change", async (e) => {
      await showPressInView(e.target.checked);
      $("#vField").value = state.pressShown ? "@press" : V.state.field;
    });
    $("#hPhases").innerHTML = `${I("grains")}Phases: visibility and opacity`;
    $("#hSections").innerHTML = `${I("matrix")}Section planes`;
    // guarded like #hVectors: a page held in an old cache will not have these
    const hCol = $("#hColours");
    if (hCol) hCol.innerHTML = `${I("image")}Phase colours`;
    const hLit = $("#hLight");
    if (hLit) hLit.innerHTML = `${I("cube")}Lighting and depth`;
    const hVec = $("#hVectors");
    if (hVec) hVec.innerHTML = `${I("tortuosity")}Vectors and paths`;
    $("#camFit").innerHTML = I("fit");
    $("#vShot").innerHTML = I("camera");
    $("#vGif").innerHTML = `<span style="font:600 10px system-ui;letter-spacing:.3px">GIF</span>`;
    $("#vRender").innerHTML = I("image");
    $("#dockToggle").innerHTML = I("collapse");

    $("#rtabs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setTab(b.dataset.tab); });
    $("#rbar").addEventListener("click", (e) => {
      if (e.target.matches("input[type=file]")) return;
      const b = e.target.closest("[data-rb]"); if (b) ribbonAction(b.dataset.rb, b);
    });
    $("#rbar").addEventListener("change", async (e) => {
      if (!e.target.matches("[data-rbfile]")) return;
      const f = e.target.files[0]; if (!f) return;
      try { state.form = completeForm(JSON.parse(await f.text()), "record"); state.sel = 0; renderAll(); schedulePlan(0); saveForm(); toast("The input has been opened."); }
      catch (err) { toast("The JSON file could not be read: " + err.message); }
      e.target.value = "";
    });
    $("#ctabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-c]"); if (b) setCenter(b.dataset.c); });
    $("#rptabs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setRight(b.dataset.r); });
    $("#dtabs").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      if (b.id === "dockToggle") toggleDock(); else setDock(b.dataset.d, true);
    });
    $("#btnRun").addEventListener("click", () => (state.tab === "doe" ? doeCreate()
      : state.tab === "ai" && window.AIMPSim && window.AIMPSim.ready() ? window.AIMPSim.runReady() : submit(false)));
    $("#btnStop").addEventListener("click", stopActive);
    $("#caseName").addEventListener("input", onField);
    $("#doeSel").addEventListener("change", (e) => openDoe(e.target.value));
    const optSel = $("#optSel");
    if (optSel) optSel.addEventListener("change", (e) => { state.opt.data = null; openDoe(e.target.value); });
    const optResp = $("#optResp");
    if (optResp) optResp.addEventListener("change", (e) => { state.opt.response = e.target.value; state.opt.data = null; renderOpt(); });
    const optGoal = $("#optGoal");
    if (optGoal) optGoal.addEventListener("change", (e) => { state.opt.goal = e.target.value; state.opt.data = null; renderOpt(); });
    const optTgt = $("#optTarget");
    if (optTgt) optTgt.addEventListener("change", (e) => { state.opt.target = e.target.value === "" ? null : +e.target.value; });
    const optRunBtn = $("#optRun");
    if (optRunBtn) optRunBtn.addEventListener("click", runOptimize);
    // the table as it stands - also while the study runs - to the browser's downloads
    $("#doeCsv").addEventListener("click", () => {
      if (!state.doeId) return;
      const d = state.doeData, rows = (d && d.rows) || [];
      const done = rows.filter((r) => r.state === "done").length;
      window.location.href = `/api/doe/${state.doeId}/csv`;
      toast(`The table (${rows.length} case${rows.length === 1 ? "" : "s"}, ${done} finished) is saved to the downloads folder; the file name carries the time.`, 6000);
    });
    $("#doeDelete").addEventListener("click", async () => {
      if (!state.doeId || !confirm("Delete this study and all of its runs?")) return;
      try {
        await api("DELETE", `/api/doe/${state.doeId}?runs=1`);
        state.doeId = null; state.doeData = null;
        await loadDoeList(); renderDoe(); pollRuns();
        toast("The study has been deleted.");
      } catch (err) { toast(err.message); }
    });

    const lb = $("#lbody");
    lb.addEventListener("input", (e) => {
      const t = e.target;
      if (!t.dataset) return;
      if (t.dataset.lk) onLibField(e);
      else if (t.dataset.libfilter !== undefined) {
        state.libFilter = t.value; const pos = t.selectionStart; renderLeft();
        const el = $("#lbody [data-libfilter]"); if (el) { el.focus(); el.setSelectionRange(pos, pos); }
      }
      else if (t.dataset.imgk !== undefined) {
        // the slice follows the slider at once
        state.imgK = +t.value;
        const im = state.form.image, ax = state.imgAxis || "z", img = $("#imgSlice");
        const tq = im.split === "ranges" && (im.thresholds || []).length ? `&t=${im.thresholds.join(",")}` : "";
        if (img) img.src = `/api/images/${encodeURIComponent(im.id)}/slice?axis=${ax}&k=${t.value}${tq}`;
        const lab = t.nextElementSibling; if (lab) lab.textContent = `${+t.value + 1} / ${+t.max + 1}`;
      }
      else if (t.dataset.k) { onField(e); refreshLive(); }
      else if (t.dataset.ln) onLinkField(e);
      else if (t.dataset.pi !== undefined || t.dataset.doe) onDoeField(e);
      else if (t.dataset.cm !== undefined || t.dataset.cu !== undefined || t.dataset.cal || t.dataset.calopt) onCalField(e);
    });
    lb.addEventListener("change", (e) => {
      const t = e.target;
      if (state.tab === "sensitivity" && onSAField(e)) return;
      if (t.dataset.lk) onLibField(e);
      else if (t.dataset.laniso !== undefined) {
        // anisotropic thermal conductivity on: every axis starts at k; off: k in every direction
        const id = state.libSel;
        if (!mat(id)) return;
        const m = state.custom[id] || (state.custom[id] = Object.assign(clone(state.byId[id]), { override: true }));
        if (t.checked) ANISO_PROPS.forEach(([a]) => { if (m.props[a] === undefined || m.props[a] === null || m.props[a] === "") m.props[a] = m.props.k; });
        else ANISO_PROPS.forEach(([a]) => { delete m.props[a]; });
        const n = libChanged(id);
        renderLeft(); renderRibbon();
        if (n) toast(`Applied to ${n} region(s) of this case.`);
      }
      else if (t.dataset.libimport !== undefined) importLibrary(t);
      else if (t.dataset.psdfile !== undefined) readPsdFile(t);
      else if (t.dataset.imgfile !== undefined) uploadImage(t);
      else if (t.dataset.plfile !== undefined) uploadParticles(t);
      else if (t.dataset.plmat !== undefined) {
        const c = ((state.form.particles_in || {}).classes || []).find((x) => String(x.key) === t.dataset.plmat), m = mat(t.value);
        if (c && m) { const auto = !c.name || c.name === (mat(c.material_id) || {}).name; c.material_id = m.id; c.props = clone(m.props); if (auto) c.name = m.name; }
        saveForm(); schedulePlan(0); renderLeft();
      }
      else if (t.dataset.plname !== undefined) {
        const c = ((state.form.particles_in || {}).classes || []).find((x) => String(x.key) === t.dataset.plname);
        if (c) c.name = t.value;
        saveForm(); schedulePlan(0);
      }
      else if (t.dataset.plmatrix !== undefined) {
        const m = mat(t.value);
        if (m) state.form.matrix = { name: m.name, material_id: m.id, props: clone(m.props) };
        saveForm(); schedulePlan(0); renderLeft();
      }
      else if (t.dataset.imgmatrix !== undefined) {
        (state.form.image.classes || []).forEach((c) => { c.role = String(c.key) === t.dataset.imgmatrix ? "matrix" : "phase"; });
        saveForm(); schedulePlan(0); renderComposition();
      }
      else if (t.dataset.imgmat !== undefined) {
        const c = (state.form.image.classes || []).find((x) => String(x.key) === t.dataset.imgmat), m = mat(t.value);
        if (c && m) { const auto = !c.name || c.name === (mat(c.material_id) || {}).name; c.material_id = m.id; c.props = clone(m.props); if (auto) c.name = m.name; }
        saveForm(); schedulePlan(0); renderLeft();
      }
      else if (t.dataset.imgname !== undefined) {
        const c = (state.form.image.classes || []).find((x) => String(x.key) === t.dataset.imgname);
        if (c) c.name = t.value;
        saveForm(); schedulePlan(0);
      }
      else if (t.dataset.imgthr !== undefined) {
        const v = t.value.split(/[,;\s]+/).map(Number).filter((x) => isFinite(x)).sort((a, b) => a - b);
        state.form.image.thresholds = v;
        imageClasses(`t=${v.join(",")}`);
      }
      else if (t.dataset.imgauton !== undefined) state.form.image.auto_n = +t.value;
      else if (t.dataset.imgaxis !== undefined) { state.imgAxis = t.value; state.imgK = null; renderLeft(); }
      else if (t.dataset.k === "image.split") {
        onField(e);
        const im = state.form.image;
        if (im.split === "values") { im.classes = imageDefaults(im.values_classes || [], null); im.thresholds = []; saveForm(); renderLeft(); schedulePlan(0); }
        else imageClasses(`t=${(im.thresholds || []).join(",")}`);
      }
      else if (t.dataset.k) onField(e);
      else if (t.dataset.mat) onMaterial(e);
      else if (t.dataset.an) { state.form.analyses[t.dataset.an] = t.checked; saveForm(); schedulePlan(); renderLeft(); renderRibbon(); }
      else if (t.dataset.dir !== undefined) { state.form.options.directions = $$("[data-dir]", lb).filter((c) => c.checked).map((c) => c.dataset.dir).join("") || "z"; saveForm(); schedulePlan(); }
      else if (t.dataset.wfpick !== undefined) useWorkFolder(t.value);
      else if (t.dataset.wspick !== undefined) useWorkspace(t.value);
      else if (t.dataset.casepick !== undefined) useCase(t.value);
      // on change rather than on input: a half-typed core count must not be sent
      else if (t.dataset.set) onSetting(e);
      else if (t.dataset.opt) onOptOption(e);
      else if (t.dataset.ln) onLinkField(e);
      else if (t.dataset.pi !== undefined || t.dataset.doe) onDoeField(e);
      else if (t.dataset.cm !== undefined || t.dataset.cu !== undefined || t.dataset.cal || t.dataset.calopt) onCalField(e);
    });
    lb.addEventListener("click", (e) => {
      const t = e.target.closest("[data-src],[data-imgauto],[data-libsel],[data-editmat],[data-uselib],[data-preset],[data-go],[data-sel],[data-shape],[data-add],[data-act],[data-q],[data-film],[data-arr],[data-disp],[data-anall],[data-annone],[data-pdel],[data-pmode],[data-doeopen],[data-wfmake],[data-wsmake],[data-casemake],[data-cmdel],[data-cudel],[data-csadd],[data-csdel],[data-cutheory],[data-curclink],[data-curcsep],[data-curcadd],[data-lnadd],[data-lndel]");
      if (!t) return;
      if (onLinkClick(t)) return;
      if (onCalClick(t)) return;
      if (t.dataset.src) { state.form.source = t.dataset.src; saveForm(); renderLeft(); renderRibbon(); schedulePlan(0); return; }
      if (t.dataset.imgauto !== undefined) { imageClasses(`auto=${(state.form.image || {}).auto_n || 2}`); return; }
      if (t.dataset.libsel) { state.libSel = t.dataset.libsel; renderLeft(); renderRibbon(); return; }
      // an explicit button, not a click on the matrix row, opens the library
      if (t.dataset.editmat) { state.libSel = t.dataset.editmat; setTab("material"); return; }
      if (t.dataset.uselib) {
        const en = getPath(state.form, t.dataset.uselib), m = mat(en.material_id);
        if (m) { en.props = clone(m.props); saveForm(); schedulePlan(0); renderLeft(); toast("The library values are used."); }
        return;
      }
      if (t.dataset.disp) {
        const d = state.form.rve.dispersion || (state.form.rve.dispersion = {});
        d.mode = t.dataset.disp;
        // the defaults the section shows, written into the form
        if (d.mode === "region") { if (d.from === undefined) d.from = 0; if (d.to === undefined) d.to = 50; if (!d.axis) d.axis = "z"; }
        if (d.mode === "gradient") { if (d.ratio === undefined) d.ratio = 3; if (!d.axis) d.axis = "z"; }
        if (d.mode === "clusters") { if (d.n_clusters === undefined) d.n_clusters = 4; if (d.cluster_vol === undefined) d.cluster_vol = 30; if (d.share === undefined) d.share = 45; }
        saveForm(); renderLeft(); schedulePlan(0);
        return;
      }
      if (t.dataset.arr) {
        state.form.rve.arrangement = t.dataset.arr;
        if (!state.form.rve.shear_strain) state.form.rve.shear_strain = 10;
        if (!state.form.rve.press_compression) state.form.rve.press_compression = 30;
        if (!state.form.rve.press_rate) state.form.rve.press_rate = 1;
        if (!state.form.rve.press_lateral) state.form.rve.press_lateral = "xy";
        const rv = state.form.rve;
        if (rv.press_mold_C === undefined || rv.press_mold_C === null) rv.press_mold_C = 175;
        if (!rv.press_control) rv.press_control = "rate";
        if (rv.press_stress_Pa === undefined || rv.press_stress_Pa === null) rv.press_stress_Pa = 100;
        if (rv.press_part_mm === undefined || rv.press_part_mm === null) rv.press_part_mm = 1;
        if (!rv.press_time_s) rv.press_time_s = 600;
        if (rv.arrangement === "sintered") Object.entries(SINT_DEF).forEach(([k, v]) => { if (rv[k] === undefined || rv[k] === null || rv[k] === "") rv[k] = v; });
        saveForm(); renderLeft(); schedulePlan(0);
        return;
      }
      if (t.dataset.film !== undefined) {
        const on = t.dataset.film === "1";
        state.form.rve.film = on;
        if (on && !state.form.rve.T_um) {
          // a first guess the user overwrites: three of the largest particles
          const pl = state.plan && state.plan.plan;
          const dmax = pl ? Math.max(0, ...pl.features.filter((x) => !x.network).map((x) => x.eqd_max || 0)) : 0;
          state.form.rve.T_um = dmax ? +(3 * dmax).toPrecision(3) : pl ? +(pl.L_um / 4).toPrecision(3) : 10;
        }
        saveForm(); renderLeft(); renderRibbon(); schedulePlan(0);
        return;
      }
      if (t.dataset.wsmake !== undefined) {
        const box = $("[data-wsnew]", lb);
        if (box && box.value.trim()) useWorkspace(box.value.trim());
        else toast("Type the full path of the workspace first.", 5000);
        return;
      }
      if (t.dataset.wfmake !== undefined) {
        const box = $("[data-wfnew]", lb);
        useWorkFolder((box && box.value.trim()) || todayName());
        return;
      }
      if (t.dataset.casemake !== undefined) {
        const box = $("[data-casenew]", lb);
        const n = (state.case && state.case.cases ? state.case.cases.length : 0) + 1;
        useCase((box && box.value.trim()) || ("case-" + String(n).padStart(2, "0")));
        return;
      }
      if (t.dataset.anall || t.dataset.annone) {
        const keys = (t.dataset.anall || t.dataset.annone).split(",");
        const on = !!t.dataset.anall;
        keys.forEach((k) => { if (!on || !disabledReason(k)) state.form.analyses[k] = on; });
        saveForm(); schedulePlan(); renderLeft(); renderRibbon();
        return;
      }
      if (t.dataset.pdel !== undefined) { state.doe.parameters.splice(+t.dataset.pdel, 1); renderLeft(); return; }
      if (t.dataset.pmode !== undefined) {
        // a list of values <-> an even range between a minimum and a maximum
        const p = state.doe.parameters[+t.dataset.pmode];
        if (p && doeHasValues(p)) {
          const v = p.values.map(Number);
          Object.assign(p, { min: Math.min(...v), max: Math.max(...v), steps: v.length, scale: p.scale || "lin" });
          delete p.values;
        } else if (p) p.values = doeRangeLevels(p);
        renderLeft(); return;
      }
      if (t.dataset.doeopen) { openDoe(t.dataset.doeopen); setCenter("doe"); return; }
      if (t.dataset.preset) {
        const p = state.presets.find((x) => x.id === t.dataset.preset);
        state.form = completeForm(p.form); state.sel = 0;
        if (state.form.source === "image") exampleImage();
        if (state.form.source === "particle_list") exampleParticles();
        if (p.doe) {
          // a DOE preset: the study's settings too, ready in the DOE tab
          state.doe = Object.assign({ name: "", design: "full", samples: 12, seed: 1, parameters: [], edge: "fixed" }, clone(p.doe));
          renderAll(); schedulePlan(0); saveForm();
          setTab("doe");
          toast(`Preset loaded with its DOE study: ${p.name}. Check the settings and press "${anyLive() ? "Add the study to the queue" : "Create study and queue runs"}".`, 7000);
        } else if (p.cal) {
          // a calibration preset: the measurements and unknowns too, ready in
          // the Calibration tab
          const c = CAL();
          Object.assign(c, { name: "", measurements: [], unknowns: [], options: { model_unc: 2, refine_rounds: 3 } }, clone(p.cal), { result: null, resultJob: null, preview: null });
          calSave();
          renderAll(); schedulePlan(0); saveForm();
          setTab("calibration");
          calLoadTheory();
          toast(`Preset loaded with its calibration: ${p.name}. Check the measurements and unknowns, then press "Calibrate on the RVE".`, 7000);
        } else {
          renderAll(); schedulePlan(0); saveForm();
          toast(`Preset loaded: ${p.name}`);
        }
      } else if (t.dataset.go) { if (t.dataset.go === "run") submit(false); else setTab(t.dataset.go); }
      else if (t.dataset.sel !== undefined) { state.sel = +t.dataset.sel; renderLeft(); }
      else if (t.dataset.shape) {
        const ph = state.form.phases[state.sel];
        ph.shape = t.dataset.shape;
        if (ph.shape === "network") ph.overlap = false;
        if (ph.shape === "spherocylinder" && +ph.size.length < +ph.size.d) ph.size.length = 6 * ph.size.d;
        renderLeft(); schedulePlan(0); saveForm();
      } else if (t.dataset.add) ribbonAction("add:" + t.dataset.add);
      else if (t.dataset.q) ribbonAction("q:" + t.dataset.q);
      else if (t.dataset.act) ribbonAction(t.dataset.act);
    });

    document.body.addEventListener("click", async (e) => {
      const b = e.target.closest("[data-plfromrun],[data-open],[data-stop],[data-restart],[data-del],[data-goviewer],[data-editspec],[data-center],[data-sec],[data-network],[data-libmatrix],[data-libadd],[data-doerun],[data-optopen],[data-optqueue],[data-doetoggle],[data-doeopen2],[data-doegroup],[data-doeretry],[data-doedel],[data-doestop],[data-fgroup]");
      if (!b) return;
      if (b.dataset.fgroup) {
        e.stopPropagation();
        state.openFolders = state.openFolders || {};
        state.openFolders[b.dataset.fgroup] = !state.openFolders[b.dataset.fgroup];
        drawRuns();
        if (state.tab === "results") renderLeft();
        return;
      }
      // the cases of a study are shown only when asked for; the study row itself
      // opens the study rather than any one of its runs
      if (b.dataset.doetoggle !== undefined && b.dataset.doetoggle) {
        e.stopPropagation();
        state.openDoe[b.dataset.doetoggle] = !state.openDoe[b.dataset.doetoggle];
        drawRuns();
        if (state.tab === "results") renderLeft();
        return;
      }
      if (b.dataset.doeopen2) { e.stopPropagation(); await openDoe(b.dataset.doeopen2); setCenter("doe"); return; }
      if (b.dataset.doegroup) {
        state.openDoe[b.dataset.doegroup] = !state.openDoe[b.dataset.doegroup];
        drawRuns();
        if (state.tab === "results") renderLeft();
        return;
      }
      if (b.dataset.doerun) { await openDoeCase(b.dataset.doerun); return; }
      if (b.dataset.doeretry !== undefined && state.doeId) {
        try {
          const r = await api("POST", `/api/doe/${state.doeId}/retry`, {});
          toast(r.requeued ? `${r.requeued} case(s) queued again` : "No case needed re-running");
        } catch (err) { toast("The cases could not be queued: " + err.message, 8000); }
        await openDoe(state.doeId); pollRuns();
        return;
      }
      if (b.dataset.optopen) { state.opt.data = null; await openDoe(b.dataset.optopen); renderLeft(); return; }
      if (b.dataset.optqueue) { await queueOptPoint(b.dataset.optqueue); return; }
      if (b.dataset.stop) { e.stopPropagation(); await api("POST", `/api/jobs/${b.dataset.stop}/stop`); pollRuns(); }
      else if (b.dataset.restart) {
        // the run starts again in its place and is followed like a new one
        e.stopPropagation();
        try {
          const r = await api("POST", `/api/jobs/${b.dataset.restart}/restart`, {});
          if (state.resultJob === b.dataset.restart) { state.result = null; state.resultJob = null; state.viewerJob = null; }
          toast("The run is started again in its own folder; a structure it had finished is used again.");
          attach(r.id);
        } catch (err) { toast("The run could not be started again: " + err.message, 8000); }
        pollRuns();
      }
      else if (b.dataset.doestop) {
        e.stopPropagation();
        try { const r = await api("POST", `/api/doe/${b.dataset.doestop}/stop`); toast(`The DOE study is stopped: ${r.stopped} case${r.stopped === 1 ? "" : "s"}.`); }
        catch (err) { toast("The stop failed: " + err.message); }
        await pollRuns();
        if (state.center === "doe" && state.doeId) openDoe(state.doeId);
      }
      else if (b.dataset.del) {
        e.stopPropagation();
        if (confirm("Delete this result permanently?")) {
          try { await api("DELETE", `/api/jobs/${b.dataset.del}`); if (state.resultJob === b.dataset.del) { state.result = null; state.resultJob = null; state.viewerJob = null; } pollRuns(); if (state.center === "res") renderResults(); }
          catch (err) { toast(err.message); }
        }
      }
      else if (b.dataset.doedel) {
        // the whole study at once: its cases still going are stopped first
        e.stopPropagation();
        const sid = b.dataset.doedel;
        const cases = state.jobs.filter((x) => x.doe === sid);
        const live = cases.filter((x) => ["running", "queued"].includes(x.state));
        const study = (state.doeList || []).find((x) => x.id === sid);
        const name = (study && study.name) ? `the study "${study.name}"` : "this DOE study";
        if (!confirm(`Delete ${name} and all its ${cases.length} run${cases.length === 1 ? "" : "s"} permanently?`
          + (live.length ? `
${live.length} case${live.length === 1 ? " is" : "s are"} still going and will be stopped first.` : ""))) return;
        try {
          for (const j of live) await api("POST", `/api/jobs/${j.id}/stop`);
          for (let k = 0; k < 60 && live.length; k++) {
            await pollRuns();
            if (!state.jobs.some((x) => x.doe === sid && ["running", "queued"].includes(x.state))) break;
            await new Promise((r) => setTimeout(r, 500));
          }
          // the study and its runs on the server (whether or not this page has
          // loaded the study list yet)
          try { await api("DELETE", `/api/doe/${sid}?runs=1`); } catch (e2) { /* the study file is gone already */ }
          // runs of a study the server no longer knows: one by one
          for (const j of state.jobs.filter((x) => x.doe === sid && !["running", "queued"].includes(x.state))) {
            try { await api("DELETE", `/api/jobs/${j.id}`); } catch (e2) { /* already gone */ }
          }
          if (cases.some((x) => x.id === state.resultJob)) { state.result = null; state.resultJob = null; state.viewerJob = null; }
          delete state.openDoe[sid];
          if (state.doeId === sid) { state.doeId = null; state.doeData = null; }
          toast(`${name[0].toUpperCase()}${name.slice(1)} has been deleted.`);
          try { state.doeList = await api("GET", "/api/doe"); } catch (e2) { /* the list is refreshed later */ }
          await pollRuns();
          if (state.center === "res") renderResults();
          if (state.center === "doe") renderDoe();
        } catch (err) { toast("The study could not be deleted: " + err.message, 7000); }
      }
      else if (b.dataset.open) openJob(b.dataset.open);
      else if (b.dataset.goviewer !== undefined) { setCenter("vis"); openViewer(b.dataset.goviewer); }
      else if (b.dataset.network !== undefined) { setCenter("vis"); await openViewer(""); V.state.networkOn = true; V.state.field = ""; V.state.faces = false; syncViewerControls(); V.refresh(true); }
      else if (b.dataset.center) setCenter(b.dataset.center);
      else if (b.dataset.plfromrun !== undefined) particlesFromRun();
      else if (b.dataset.sec) {
        $$("#rvNav button").forEach((x) => x.classList.toggle("on", x === b));
        const s = $("#sec-" + b.dataset.sec); if (s) s.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      else if (b.dataset.editspec !== undefined) {
        try { const f = await api("GET", `/api/jobs/${state.resultJob}/download/spec`); delete f._limits; delete f.preview; state.form = completeForm(f, "record"); state.sel = 0; renderAll(); schedulePlan(0); saveForm(); setTab("structure"); toast("The input of this run has been loaded."); }
        catch (err) { toast(err.message); }
      }
      else if (b.dataset.libmatrix) { state.form.matrix = matEntry(b.dataset.libmatrix); state.sel = -1; $("#modal").hidden = true; setTab("structure"); schedulePlan(0); saveForm(); toast("The matrix material has been changed."); }
      else if (b.dataset.libadd) { const m = mat(b.dataset.libadd); state.form.phases.push(phaseEntry(m.id, "sphere")); state.sel = state.form.phases.length - 1; $("#modal").hidden = true; setTab("structure"); schedulePlan(0); saveForm(); toast(`Phase added: ${m.name}`); }
    });
    // the size charts: which dimension, by number or volume, per bin or cumulative
    $("#rvBody").addEventListener("change", (e) => {
      const t = e.target, pi = t.dataset.szdim ?? t.dataset.szw ?? t.dataset.szcum;
      if (pi === undefined || !state.result) return;
      const v = state.szView[pi];
      if (!v) return;
      if (t.dataset.szdim !== undefined) v.dim = t.value;
      else if (t.dataset.szw !== undefined) v.w = t.value;
      else v.cum = t.value === "cum";
      const sizes = realSizes(state.result) || ((state.result.properties || {}).grains || {}).sizes || {};
      if (sizes[pi]) drawSize(pi, sizes[pi]);
    });
    $("#rvBody").addEventListener("scroll", () => {
      const top = $("#rvBody").getBoundingClientRect().top;
      let cur = null;
      $$(".rsec").forEach((s) => { if (s.getBoundingClientRect().top - top < 80) cur = s.id.slice(4); });
      if (cur) $$("#rvNav button").forEach((x) => x.classList.toggle("on", x.dataset.sec === cur));
    });
    $("#mClose").addEventListener("click", () => ($("#modal").hidden = true));
    $("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") $("#modal").hidden = true; });
    $("#mFilter").addEventListener("input", (e) => { const q = e.target.value.toLowerCase(); $$("#dbTable tr[data-name]").forEach((tr) => (tr.style.display = tr.dataset.name.includes(q) ? "" : "none")); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#modal").hidden = true; });
    bindViewer();
  }
  function renderAll() { $("#caseName").value = state.form.name || ""; renderRibbon(); renderLeft(); }
  // the interface AIMPSim (the AI tab) works through: it fills the case and
  // starts runs, studies and calibrations as the user would from the tabs
  window.MPSimHost = {
    state, api, toast, esc, fmt, I, AN,
    material: (id) => mat(id),
    applyForm(form) { state.form = completeForm(form); state.sel = 0; renderAll(); schedulePlan(0); saveForm(); },
    run: (preview) => submit(!!preview),
    setDoe(d) { state.doe = Object.assign({ name: "", design: "full", samples: 12, seed: 1, parameters: [], edge: "fixed" }, clone(d)); },
    createDoe: () => doeCreate(),
    setCal(c) {
      const C = CAL(), cands = calCandidates();
      // an unknown is a path (the tab's default range) or {path, lo, hi, scale, links} (a range of its own)
      const unk = (c.unknowns || []).map((p) => {
        const q = typeof p === "string" ? { path: p } : p;
        const k = cands.find((x) => x.path === q.path) || { path: q.path, label: q.path, unit: "", lo: 1e-9, hi: 1e-5, scale: "log" };
        return { path: k.path, label: q.label || k.label, unit: q.unit || k.unit, lo: q.lo ?? k.lo, hi: q.hi ?? k.hi, scale: q.scale || k.scale,
          prior: "uniform", center: "", sigma_dec: 1, links: clone(q.links || []) };
      });
      Object.assign(C, { name: c.name || "", measurements: clone(c.measurements || []), unknowns: unk, result: null, resultJob: null, preview: null });
      calSave();
    },
    runCal: () => calRun(),
    openDoe: (id) => openDoe(id),
    optimize(response, goal, target) {
      Object.assign(state.opt, { response, goal: goal || "max", target: goal === "target" ? target : state.opt.target });
      setTab("optimization"); setCenter("opt"); return runOptimize();
    },
    settings: (body) => api("POST", "/api/settings", body).then((s) => { state.settings = s; renderRibbon(); return s; }),
    setTab, setCenter, renderLeft, renderRibbon, pollRuns, attach,
  };

  async function init() {
    bind();
    try {
      const [lib, presets, health, settings] = await Promise.all([
        api("GET", "/api/materials"), api("GET", "/api/presets"),
        api("GET", "/api/health").catch(() => null),
        api("GET", "/api/settings").catch(() => null)]);
      state.lib = lib; lib.materials.forEach((m) => (state.byId[m.id] = m));
      state.presets = presets.presets; state.health = health; state.settings = settings;
      try { state.wf = await api("GET", "/api/workfolder"); } catch (e) { state.wf = null; }
      try { state.ws = await api("GET", "/api/workspace"); } catch (e) { state.ws = null; }
      try { state.case = await api("GET", "/api/case"); } catch (e) { state.case = null; }
    } catch (err) { toast("The server could not be reached: " + err.message, 10000); return; }
    loadCustom();
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem("mpsim.form") || "null"); } catch (e) { }
    // the full-wave run became the default; a case kept from before
    // carries the old default (off) and is switched on once
    try {
      if (localStorage.getItem("mpsim.fullwave_on") !== "1") {
        if (saved && saved.options && saved.options.emi) saved.options.emi.fullwave = true;
        localStorage.setItem("mpsim.fullwave_on", "1");
      }
    } catch (e) { }
    // without a form of its own the browser starts from a new case (epoxy with
    // alumina spheres, thermal conductivity), not from a preset whose
    // analyses would follow the user into a structure of their own
    try { state.form = saved ? completeForm(saved, "draft") : defaultForm(); }
    catch (e) { state.form = completeForm(state.presets[0].form); }
    // the dock starts collapsed so the viewport gets the height; a run opens it
    try { toggleDock(localStorage.getItem("mpsim.dock") !== "0"); } catch (e) { toggleDock(true); }
    renderAll();
    renderPartial();
    schedulePlan(0);
    if (state.health) {
      const v = state.health.versions;
      // same source and same wording as the poll below, so the first paint does
      // not disagree with the Home tab for the first four seconds
      $("#sbServer").textContent = state.settings
        ? `${state.settings.concurrency} at a time × ${state.settings.threads} of ${state.settings.cores} cores`
        : `${state.health.cores} cores · ${state.health.concurrency} concurrent run(s)`;
    }
    await pollRuns();
    await loadDoeCatalogue();
    await loadDoeList();
    // the run list was drawn before the studies were known, so a study row
    // showed a generic name until the next poll four seconds later
    drawRuns();
    setInterval(pollRuns, 4000);
    setInterval(pollActive, 1000);
    setInterval(() => { if (state.active && (state.dtab === "term" || state.activeState === "running")) pollProc(); }, 2000);
    setInterval(pollDoe, 5000);
    const last = localStorage.getItem("mpsim.active");
    const lj = last && state.jobs.find((j) => j.id === last);
    if (lj && ["running", "queued"].includes(lj.state)) attach(last, !(lj.analyses || []).length);
    const done = state.jobs.find((j) => j.state === "done");
    if (done) await loadResult(done.id);
    setCenter("vis");
  }
  init();
})();
