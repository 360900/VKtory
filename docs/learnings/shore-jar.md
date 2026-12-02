# shore-jar: the black mangrove bank and the glowing glass jar (2026-11-29)

Branch greenfield/shore-jar (worktree VIctory-gf-shorejar, off greenfield/test-1129 914e4c0a6), the roadmap row
0bank (+ jar speckles). Runs, tools and kept evidence: <scratch>/shorejar/.

## Current state

- **Black shore = geometry never drawn.** *Solid* (maintainer's probe frame play-1129-121852 at the bank, bin4).
  At the black band's pixels the main depth stays at its clear value (reverse-Z 0), no G-buffer target
  and no water draw writes; only the ambient compute adds ~0.02-0.12. The same frame logs 136 indirect
  mesh records with y or z = 0 (1,987 groups, 8 pipelines incl. ground 0x619c4a50 and shadow casters
  0x65368250). clamp.comp's `min(y,1), min(z,1)` ran them as 0 groups, silently. Fixed c20b90789
  (records run (x, 1, 1), port of VIctory-NVIDIA 216bca964; direct DispatchMesh too). The boat intro's
  black sea in the "man on the shore" shot (p2 shot-16: whole sea black to the horizon) is the same
  hole (no G-buffer/water write at its pixels).
  **Verified by the maintainer** at the bank on bin7 (probe-play run play-1129-124958): "the shore is perfect now".
- **The clamp now reports every record it changes** (rule 32, c20b90789): vk.log lines "... record changed
  by the clamp (...)" with the words read, pipeline and frame (first 16 per kind/reason), all counted.
  Not a draw record without instances (2026-12-02): it is empty before and after the clamp. Seen on
  NVIDIA at the world's start (issue #179): 192 Draw ops of one submission over 90 records of one
  argument buffer, [0, 0, 0, 0] before it, [X, 0 or 1, 0, 0] in it (one X of 2^23 or more, in title
  memory when the op is recorded), [720, 0 or 1, 0, 0] after; 190 had no instances. *Open:* who writes X.
- **Glass jar speckles: one draw makes them; partly explained.** *Solid*: the glass pipeline (mesh
  ba8d52f4 + pixel b37565055f2f7d3b) takes the 2560x1440 HDR target from ~0.0001 to up to 65504 (fp16's
  largest; nan/inf 0: finite values above 65504 exported round-toward-zero) at the jar; every later pass
  (R11G11B10 copies, bloom, DOF) only spreads them. Its blend is dual-source (dst = SRC1_COLOR) and
  vkback never told dxil-spirv: SV_Target1 sat at Location 1, so source 1 was undefined. Fixed c3cffcdde
  (first glass draw: max 117..321 -> 0.12). **Not the whole cause**: the second glass draw still writes
  11528..65504, and with blending off the shader's source 0 alone holds 65504 (VKB_DUALSRC_SHOW run s0).
  So the glass pixel shader itself computes values above 65504 at some texels. The jar still glows after
  both fixes (run v1, shot-17). Open.

## Tools

- **pixprobe** (9031d2e23): write `<shot>.probe` (lines `x y [win]`, 0..1 of each image) during a run; the
  next frame runs per-op and `<shot>.probe.txt` gets, per op, every 2D colour/UAV/depth square that
  changed at those points: op, pipeline shaders, centre texel, per-channel min/max, NaN/Inf count.
  Pixel history without RenderDoc. ~5-10 s for a 3-point frame; a 30-point grid took ~4.5 min (16k ops).
  It logs changes only: a target cleared to the value it already held shows nothing.
  <scratch>/shorejar/hist.py `<probe.txt> [point] [--bad] [--img id]` lists one point's history.
- **autoprobe.py / prun.sh**: shot every 1.5 s, arms a probe when a shot shows the glowing jar (saturated
  magenta cluster) or a black lower band under a bright sky; prun.sh ends the run once the probes are done.
- **probe-play.sh**: the maintainer plays (start saves/user); F9 = screenshot + probe of a 6x5 grid.
- **VKB_DUALSRC_SHOW=<pixel hash>:<0|1>**: that shader's dual-source pipelines write source 0 or 1
  unblended (debug; remove with the jar).
- RenderDoc was not used: the two maintainer captures (8.6/9.0 GB) do not replay in the RAM left (13.6 GB RSS
  in 15 s, maintainer). The probe answered "which draw" in one ~10 s frame.

## Findings on the way

- `Dev::buffer(.., true)` takes the first host-visible memory type, write-combined on RADV: CPU reads from
  it are uncached. The probe's readback took ~35 ms an op through it, ~2 ms with HOST_CACHED
  (`buffer_readback`). The target census, screenshots and dumps read the same uncached way (not changed).
- vkback's compute shaders (shaders/*.spv) were gitignored hand-made copies per worktree: a changed .comp
  did nothing where the copy was older. build.rs now compiles them (929aade35; needs glslc).
- be3beed05 (s_min/s_max SCC) does not change the glass shader's translation (byte compare); not ported.
- 295 dual-source pipelines in a boat run, none with outputs past target 1.
- RADV on this card: the glass shader reads 6 of its inputs PerVertexKHR and interpolates them itself from
  SV_Barycentrics (the translator's form of the console's own interpolation).

## Open

- **Jar**: why the glass pixel shader b37565055f2f7d3b's source 0 exceeds 65504 at some texels (the
  candies' positions; pink/blue = their albedo times a huge factor). Not the memory scope (known-wrong.md),
  not the builder (bad with it on and off), not be3beed05. Candidates not yet tested: a lighting input
  that is far too bright in a dark room (ray-filled GI probes that see no geometry, sky radiance ~200 in the
  512x512 R11G11B10 sky capture), a texture the shader reads that is empty/refused (roughness 0 makes a
  GGX term explode), the self-interpolated PerVertex attributes. Next step: the shader's inputs at one
  speckle texel (a capture that replays, or source-0/1 style output swaps of intermediate values).
- Jar hand-off for the next agent: <scratch>/shorejar/HANDOFF-jar.md.
- Seen once by the maintainer on bin7: the main character's face texture corrupted for ~0.5 s, not reproducible (likely a
  stream-in/refill transient of the vram-3 partial-fill base; not looked into).
- The other clamp reasons (draw count 2^23+, dispatch caps) are still repairs of title data; now reported,
  to be judged under rule 32 (b).
