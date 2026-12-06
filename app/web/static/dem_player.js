/* The particle dynamics of the viscosity analysis, played in a small 3D view
   of its own: the periodic box sheared in the xy plane (the top moves +x,
   the bottom -x), every filler sphere at its size, moving and turning with
   the resin, frame after frame of the last strain the solver ran. Spheres are
   coloured by their phase, or by their speed relative to the shear flow -
   the particles the shear pushes past their neighbours light up. The box is
   the solver's own sample, not the RVE of the 3D view. */
(function () {
  "use strict";
  const ns = (path) => path.split(".").reduce((o, k) => (o ? o[k] : undefined), window.vtk);
  const JET = [[0, 0, 0, 0.5], [0.11, 0, 0, 1], [0.36, 0, 1, 1], [0.5, 0.5, 1, 0.5], [0.64, 1, 1, 0], [0.89, 1, 0, 0], [1, 0.5, 0, 0]];
  const hex = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16) / 255);

  async function bin(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${r.status} ${url}`);
    return r.arrayBuffer();
  }

  const jetAt = (t) => {
    for (let i = 1; i < JET.length; i++) {
      if (t <= JET[i][0]) {
        const [t0, r0, g0, b0] = JET[i - 1], [t1, r1, g1, b1] = JET[i], a = (t - t0) / Math.max(t1 - t0, 1e-9);
        return [r0 + a * (r1 - r0), g0 + a * (g1 - g0), b0 + a * (b1 - b0)];
      }
    }
    return JET[JET.length - 1].slice(1);
  };

  window.DemPlayer = async function (host, jobId, dem, built, name, opts) {
    const fill = !!(opts && opts.fill);          // the whole 3D/2D View instead of a box of the Result Viewer
    if (!window.vtk || !host) return null;
    const v = built || 0;
    const base = `/api/jobs/${jobId}/view/`;
    const [pos, spd, rad, ph] = await Promise.all([dem.pos, dem.speed, dem.radii, dem.phase]
      .map((f) => bin(`${base}${f}?v=${v}`)));
    const P = new Float32Array(pos), Sp = new Float32Array(spd), Rd = new Float32Array(rad), Ph = new Uint8Array(ph);
    const n = dem.n, F = dem.frames, L = dem.box_um;
    host.innerHTML = `<div style="position:relative${fill ? ";flex:1;min-height:0;display:flex;flex-direction:column" : ""}"><div class="demview" style="position:relative;${fill ? "flex:1;min-height:0" : "height:360px"};border:1px solid var(--line,#d0d7de);border-radius:6px;overflow:hidden"></div>
      <div data-dem="legend" style="position:absolute;right:10px;top:10px;background:rgba(255,255,255,.88);border:1px solid #d0d7de;border-radius:4px;padding:6px 8px;font:11px system-ui,sans-serif;color:#1f2328;pointer-events:none"></div></div>
      <div class="row gap" style="align-items:center;margin-top:6px;flex-wrap:wrap">
        <button class="btn sm" data-dem="play">Pause</button>
        <input type="range" data-dem="frame" min="0" max="${F - 1}" value="0" style="flex:1;min-width:160px">
        <span class="mono" data-dem="read" style="min-width:150px;text-align:right"></span>
        <select data-dem="color"><option value="speed">Colour: speed relative to the shear</option><option value="phase">Colour: filler</option></select>
        <button class="btn sm" data-dem="gif" title="Save the animation as an animated GIF (the view as it is turned now)">Save GIF</button>
      </div>${dem.slab_um ? `<div class="hint">Shown: a slab ${(dem.slab_um[1] - dem.slab_um[0]).toFixed(1)} µm thick across z (the direction the shear does not move particles along), ${n.toLocaleString()} of the ${(dem.n_total || n).toLocaleString()} spheres computed.</div>` : ""}`;
    const view = host.querySelector(".demview");
    const GRW = ns("Rendering.Misc.vtkGenericRenderWindow"), PD = ns("Common.DataModel.vtkPolyData");
    const DA = ns("Common.Core.vtkDataArray"), Glyph = ns("Rendering.Core.vtkGlyph3DMapper");
    const Sphere = ns("Filters.Sources.vtkSphereSource"), Actor = ns("Rendering.Core.vtkActor");
    const Mapper = ns("Rendering.Core.vtkMapper"), CTF = ns("Rendering.Core.vtkColorTransferFunction");
    const grw = GRW.newInstance({ background: [1, 1, 1] });
    grw.setContainer(view);
    grw.resize();
    const ren = grw.getRenderer(), rw = grw.getRenderWindow();
    // the spheres: points of frame 0, scaled by diameter, coloured by an array
    const pts = new Float32Array(3 * n);
    const diam = new Float32Array(n), col = new Float32Array(n);
    for (let i = 0; i < n; i++) diam[i] = 2 * Rd[i];
    const pd = PD.newInstance();
    pd.getPoints().setData(pts, 3);
    const dArr = DA.newInstance({ name: "diam", numberOfComponents: 1, values: diam });
    const cArr = DA.newInstance({ name: "c", numberOfComponents: 1, values: col });
    pd.getPointData().addArray(dArr);
    pd.getPointData().addArray(cArr);
    pd.getPointData().setScalars(cArr);
    const gm = Glyph.newInstance();
    gm.setInputData(pd, 0);
    gm.setInputConnection(Sphere.newInstance({ radius: 0.5, thetaResolution: 16, phiResolution: 12 }).getOutputPort(), 1);
    gm.setScaleArray("diam");
    gm.setScaleMode(Glyph.ScaleModes.SCALE_BY_MAGNITUDE);
    gm.setScaleFactor(1.0);
    gm.setScalarVisibility(true);
    gm.setUseLookupTableScalarRange(true);
    const actor = Actor.newInstance();
    actor.setMapper(gm);
    actor.getProperty().setSpecular(0.35);
    actor.getProperty().setSpecularPower(30);
    ren.addActor(actor);
    // the box edges
    const corners = [];
    const Z = dem.slab_um || [0, L];
    for (const z of Z) for (const y of [0, L]) for (const x of [0, L]) corners.push(x, y, z);
    const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    const lines = new Uint32Array(edges.length * 3);
    edges.forEach(([a, b], k) => { lines[3 * k] = 2; lines[3 * k + 1] = a; lines[3 * k + 2] = b; });
    const box = PD.newInstance();
    box.getPoints().setData(new Float32Array(corners), 3);
    box.getLines().setData(lines);
    const bm = Mapper.newInstance();
    bm.setInputData(box);
    const ba = Actor.newInstance();
    ba.setMapper(bm);
    ba.getProperty().setColor(0.35, 0.38, 0.42);
    ren.addActor(ba);

    const vmax = Math.max(dem.speed_p99 || 1, 1e-9);
    const lutSpeed = () => { const c = CTF.newInstance(); JET.forEach(([t, r, g, b]) => c.addRGBPoint(t * vmax, r, g, b)); return c; };
    const lutPhase = () => {
      const c = CTF.newInstance();
      (dem.colors || []).forEach((h, k) => { const [r, g, b] = hex(h); c.addRGBPoint(k, r, g, b); c.addRGBPoint(k + 0.999, r, g, b); });
      return c;
    };
    const state = { frame: 0, playing: true, mode: "speed", last: 0, id: null };
    const legend = host.querySelector('[data-dem="legend"]');
    const fmtv = (x) => (x === 0 ? "0" : Math.abs(x) >= 100 || Math.abs(x) < 0.01 ? x.toExponential(1) : x.toPrecision(2));
    function setMode(m) {
      state.mode = m;
      gm.setLookupTable(m === "speed" ? lutSpeed() : lutPhase());
      if (m === "speed") {
        const stops = JET.map(([t, r, g, b]) => `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)}) ${t * 100}%`).join(",");
        legend.innerHTML = `<b>Speed relative to the shear</b><br><span style="color:#57606a">in units of shear rate × largest radius</span>
          <div style="display:flex;align-items:center;gap:6px;margin-top:4px"><span>0</span><div style="width:110px;height:10px;border:1px solid #afb8c1;background:linear-gradient(to right,${stops})"></div><span>${fmtv(vmax)}</span></div>`;
      } else {
        legend.innerHTML = (dem.names || []).map((nm, k) => `<div style="display:flex;align-items:center;gap:6px"><i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${(dem.colors || [])[k] || "#888"}"></i>${nm}</div>`).join("");
      }
      show(state.frame);
    }
    const read = host.querySelector('[data-dem="read"]'), slider = host.querySelector('[data-dem="frame"]');
    function show(k) {
      const o = 3 * n * k;
      for (let i = 0; i < 3 * n; i++) pts[i] = P[o + i];
      for (let i = 0; i < n; i++) col[i] = state.mode === "speed" ? Sp[n * k + i] : Ph[i] + 0.5;
      pd.getPoints().modified();
      cArr.modified();
      pd.modified();
      rw.render();
      slider.value = String(k);
      read.textContent = `strain + ${(k * dem.strain_step).toFixed(2)} · frame ${k + 1}/${F}`;
    }
    function tick(ts) {
      state.id = requestAnimationFrame(tick);
      if (!state.playing || ts - state.last < 60) return;
      state.last = ts;
      state.frame = (state.frame + 1) % F;
      show(state.frame);
    }
    host.querySelector('[data-dem="play"]').addEventListener("click", (e) => {
      state.playing = !state.playing;
      e.target.textContent = state.playing ? "Pause" : "Play";
    });
    slider.addEventListener("input", () => { state.playing = false; host.querySelector('[data-dem="play"]').textContent = "Play"; state.frame = +slider.value; show(state.frame); });
    host.querySelector('[data-dem="color"]').addEventListener("change", (e) => setMode(e.target.value));
    // every frame of the run, as the view is turned now, with its legend
    host.querySelector('[data-dem="gif"]').addEventListener("click", async (e) => {
      if (!window.GifRec) return;
      const b = e.target, was = state.playing, keep = state.frame;
      state.playing = false;
      b.disabled = true;
      try {
        await window.GifRec.record({
          count: F, delay: 70, filename: `${(name || "particle_dynamics").replace(/[^\w.-]+/g, "_")}_particles.gif`,
          frame: async (k) => { show(k); const imgs = await rw.captureImages(); return imgs[0]; },
          overlay: (g, w, h, k) => {
            g.font = "13px system-ui, sans-serif"; g.fillStyle = "#1f2328"; g.textAlign = "left";
            g.fillText(`Particle dynamics · strain + ${(k * dem.strain_step).toFixed(2)}`, 12, h - 12);
            if (state.mode === "speed") {
              window.GifRec.colourBar(g, w - 80, 46, Math.round(h * 0.38), "Speed / γ̇a", 0, vmax, jetAt, fmtv);
            } else {
              (dem.names || []).forEach((nm, j) => {
                g.fillStyle = (dem.colors || [])[j] || "#888";
                g.beginPath(); g.arc(w - 150, 30 + 18 * j, 6, 0, 2 * Math.PI); g.fill();
                g.fillStyle = "#1f2328"; g.fillText(nm, w - 138, 34 + 18 * j);
              });
            }
          },
          onProgress: (i, n) => { b.textContent = `GIF ${Math.round(100 * i / n)} %`; },
        });
      } catch (err) { console.warn("GIF", err); }
      finally { b.disabled = false; b.textContent = "Save GIF"; state.frame = keep; show(keep); state.playing = was; }
    });
    // the camera from a corner, the shear plane facing the viewer
    const cam = ren.getActiveCamera();
    cam.setFocalPoint(L / 2, L / 2, (Z[0] + Z[1]) / 2);
    cam.setPosition(L / 2 + 0.9 * L, L / 2 + 0.7 * L, L / 2 + 2.3 * L);
    cam.setViewUp(0, 1, 0);
    // fitted to the box with a sphere's room around it, whatever the shape of the pane (5.14.0: a fixed distance cut
    // the spheres off at the bottom of the 3D View)
    const rmax = Rd.reduce((m, x) => (x > m ? x : m), 0);
    ren.resetCamera([-rmax, L + rmax, -rmax, L + rmax, Z[0] - rmax, Z[1] + rmax]);
    ren.resetCameraClippingRange();
    new ResizeObserver(() => { try { const c = grw.getContainer(), b = c && c.getBoundingClientRect(); if (b && (b.width < 2 || b.height < 2)) return; grw.resize(); rw.render(); } catch (e) { } }).observe(view);
    setMode("speed");
    state.id = requestAnimationFrame(tick);
    return {
      stop() { if (state.id) cancelAnimationFrame(state.id); state.id = null; try { grw.delete(); } catch (e) { } },
    };
  };

  /* The particle dynamics while it runs: the frames the solver writes about
     once a second (mpsim/live.py), the spheres coloured by their speed
     relative to the shear. init: {slot, radii, phase, box_um, names, colors,
     n, n_total}; frame(pos, speed, header) moves them. */
  window.DemLive = function (host, init) {
    if (!window.vtk || !host) return null;
    const n = init.n, L = init.box_um;
    host.innerHTML = `<div class="demview" style="position:absolute;inset:0"></div>
      <div data-dem="legend" style="position:absolute;right:10px;top:10px;background:rgba(255,255,255,.88);border:1px solid #d0d7de;border-radius:4px;padding:6px 8px;font:11px system-ui,sans-serif;color:#1f2328;pointer-events:none"></div>`;
    const view = host.querySelector(".demview");
    const GRW = ns("Rendering.Misc.vtkGenericRenderWindow"), PD = ns("Common.DataModel.vtkPolyData");
    const DA = ns("Common.Core.vtkDataArray"), Glyph = ns("Rendering.Core.vtkGlyph3DMapper");
    const Sphere = ns("Filters.Sources.vtkSphereSource"), Actor = ns("Rendering.Core.vtkActor");
    const Mapper = ns("Rendering.Core.vtkMapper"), CTF = ns("Rendering.Core.vtkColorTransferFunction");
    const grw = GRW.newInstance({ background: [1, 1, 1] });
    grw.setContainer(view);
    grw.resize();
    const ren = grw.getRenderer(), rw = grw.getRenderWindow();
    const pts = new Float32Array(3 * n), diam = new Float32Array(n), col = new Float32Array(n);
    for (let i = 0; i < n; i++) diam[i] = 2 * init.radii[i];
    const pd = PD.newInstance();
    pd.getPoints().setData(pts, 3);
    const cArr = DA.newInstance({ name: "c", numberOfComponents: 1, values: col });
    pd.getPointData().addArray(DA.newInstance({ name: "diam", numberOfComponents: 1, values: diam }));
    pd.getPointData().addArray(cArr);
    pd.getPointData().setScalars(cArr);
    const gm = Glyph.newInstance();
    gm.setInputData(pd, 0);
    gm.setInputConnection(Sphere.newInstance({ radius: 0.5, thetaResolution: 14, phiResolution: 10 }).getOutputPort(), 1);
    gm.setScaleArray("diam");
    gm.setScaleMode(Glyph.ScaleModes.SCALE_BY_MAGNITUDE);
    gm.setScaleFactor(1.0);
    gm.setScalarVisibility(true);
    gm.setUseLookupTableScalarRange(true);
    const actor = Actor.newInstance();
    actor.setMapper(gm);
    actor.getProperty().setSpecular(0.35);
    actor.getProperty().setSpecularPower(30);
    ren.addActor(actor);
    const corners = [];
    for (const z of [0, L]) for (const y of [0, L]) for (const x of [0, L]) corners.push(x, y, z);
    const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    const lines = new Uint32Array(edges.length * 3);
    edges.forEach(([a, b], k) => { lines[3 * k] = 2; lines[3 * k + 1] = a; lines[3 * k + 2] = b; });
    const box = PD.newInstance();
    box.getPoints().setData(new Float32Array(corners), 3);
    box.getLines().setData(lines);
    const bm = Mapper.newInstance();
    bm.setInputData(box);
    const ba = Actor.newInstance();
    ba.setMapper(bm);
    ba.getProperty().setColor(0.35, 0.38, 0.42);
    ren.addActor(ba);
    const legend = host.querySelector('[data-dem="legend"]');
    const fmtv = (x) => (x === 0 ? "0" : Math.abs(x) >= 100 || Math.abs(x) < 0.01 ? x.toExponential(1) : x.toPrecision(2));
    let vmax = 0;
    function lut(v) {
      vmax = v;
      const c = CTF.newInstance();
      JET.forEach(([t, r, g, b]) => c.addRGBPoint(t * v, r, g, b));
      gm.setLookupTable(c);
      const stops = JET.map(([t, r, g, b]) => `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)}) ${t * 100}%`).join(",");
      legend.innerHTML = `<b>Speed relative to the shear</b><br><span style="color:#57606a">shear rate × largest radius</span>
        <div style="display:flex;align-items:center;gap:6px;margin-top:4px"><span>0</span><div style="width:110px;height:10px;border:1px solid #afb8c1;background:linear-gradient(to right,${stops})"></div><span>${fmtv(v)}</span></div>`;
    }
    const cam = ren.getActiveCamera();
    cam.setFocalPoint(L / 2, L / 2, L / 2);
    cam.setPosition(L / 2 + 0.9 * L, L / 2 + 0.7 * L, L / 2 + 2.3 * L);
    cam.setViewUp(0, 1, 0);
    const rmax = Array.from(init.radii || []).reduce((m, x) => (x > m ? x : m), 0);
    ren.resetCamera([-rmax, L + rmax, -rmax, L + rmax, -rmax, L + rmax]);
    ren.resetCameraClippingRange();
    const ro = new ResizeObserver(() => { try { const c = grw.getContainer(), b = c && c.getBoundingClientRect(); if (b && (b.width < 2 || b.height < 2)) return; grw.resize(); rw.render(); } catch (e) { } });
    ro.observe(view);
    return {
      slot: init.slot, n,
      frame(pos, speed, h) {
        pts.set(pos.subarray(0, 3 * n));
        col.set(speed.subarray(0, n));
        // the colour range follows the speeds, without flickering at every frame
        const p99 = Math.max(h.speed_p99 || 1, 1e-9);
        if (!vmax || p99 > 1.25 * vmax || p99 < 0.6 * vmax) lut(p99);
        pd.getPoints().modified();
        cArr.modified();
        pd.modified();
        ren.resetCameraClippingRange();
        rw.render();
      },
      dispose() { ro.disconnect(); try { grw.delete(); } catch (e) { } host.innerHTML = ""; },
    };
  };
})();
