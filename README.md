# Tangram 6+1 Tree Impostors

**Tangram 6+1 v3** cuts empty transparent overdraw on octahedral tree impostors with fitted polygons of 3 to 6 triangles. Each view uses 5 to 8 free vertices, with no triangle angle below 18°. The renderer falls back to a safe 2-triangle card when the fit is uncertified or the camera gets too close. **Far1** is a 1-triangle level of detail for trees under 18 pixels tall on screen.

**[Try the live WebGL2 demo (v1)](https://www.omid-saadat.com/demos/tangram-impostors/?lang=en&theme=dark)** · **[Read the interactive write-up and engine recipe (v1)](https://www.omid-saadat.com/writing/tangram-impostors/)** ([فارسی (v1)](https://www.omid-saadat.com/writing/tangram-impostors-fa/))

![A cyan wireframe of six fitted triangles around a Broadleaf tree](docs/cover.jpg)

*Broadleaf in the v3 demo, with six fitted triangles.*

## Quickstart

Install Node.js 22 or later with npm. Use a browser with WebGL2 support.

```sh
git clone https://github.com/omid3098/tangram-impostors.git
cd tangram-impostors
npm ci
npm run dev
```

Open the URL Vite prints with `?lang=en` for English. The demo defaults to Persian (`?lang=fa`). Use `?theme=dark` or `?theme=light` to set the theme, and combine settings with `&`, as in `?lang=en&theme=dark`.

For a standalone build, run `npm run build` and open `dist/index.html?lang=en` in your browser.

To rebake one species:

```sh
npm run bake:cutouts -- broadleaf
```

This captures deterministic CPU atlases if they are missing from the default capture directory, certifies 4,928 Broadleaf Tangram rows, and audits 65 fixed Broadleaf views. Conifer and Windswept each have 3,360 rows and 64 audited views. The default output is `.agent-work/tangram-v3/tmp-s5/baked-broadleaf.ts`. Copy its `broadleaf` entry into [the baked data](src/core/baked-cutouts.ts) and rebuild. Omitting the species rewrites `src/core/baked-cutouts.ts` for all three trees.

After changing a tree mesh, clear the saved captures or capture into a fresh directory with `npm run bake:cutouts -- --cpu-capture --captures-dir <dir>`, then set `CUTOUT_CAPTURE_DIR` to that directory for the rebake. Use `--capture` in place of `--cpu-capture` to capture explicit Radeon D3D11 GPU atlases. Run dense holdout and cross-GPU verification separately with [check-cutouts.mjs](scripts/check-cutouts.mjs).

## What the demo shows

The v3 comparison shows 3- to 6-triangle polygons across Broadleaf, Conifer, and Windswept. Each polygon fits the silhouette for the current viewing angle and distance.

![Broadleaf, Conifer, and Windswept side by side with cyan cutout wireframes](docs/species-strip.jpg)

The forest view shows the 18-pixel split between the fitted Tangram polygons and the one-triangle Far1. Use it to compare their rendering cost on your GPU.

![Forest from above with larger Tangram trees nearby and distant Far1 trees](docs/forest-lod.jpg)

Each packed Tangram v3 row uses 20 B. At runtime, upload expands each row to six `RGBA16UI` texels so the shader can read the vertices and edge flags from one texel per triangle. Each Far1 row uses 8 B, with 896 rows per species in the comparison table.

![Tangram v3 lookup layout with 20 packed bytes per row, six GPU texels, and an 8-byte Far1 row](docs/lut-layout.svg)

## Repository map

- **Rendering**. [shaders.ts](src/engine/shaders.ts) selects cutout geometry and samples the impostor textures. [octahedral.ts](src/core/octahedral.ts) builds the view atlases and maps viewing directions to rows. [atlas-raster.ts](src/core/atlas-raster.ts) rasterizes the 64-view atlas deterministically on the CPU, giving every GPU the same input.
- **Cutout data**. [cutouts.ts](src/core/cutouts.ts) decodes rows and validates coarse and fine certificates against the live atlas. [cutout-layout.ts](src/core/cutout-layout.ts) defines the 20 B row, validates the ear tree, and derives edge guard masks. [baked-cutouts.ts](src/core/baked-cutouts.ts) holds 4,928 Broadleaf rows and 3,360 rows each for Conifer and Windswept, plus certificates and an 896-row comparison table for Far1, Strips, and Star per species.
- **Offline bake and checks**. [bake-cutouts.mjs](scripts/bake-cutouts.mjs) captures the inputs and runs the bake. [cutout-baker.ts](scripts/cutout-baker.ts) certifies the cutouts fitted by [adaptive-fit.ts](scripts/adaptive-fit.ts). [cutout-holdout.ts](scripts/cutout-holdout.ts) checks for clipped pixels at held-out camera poses, and [check-cutouts.mjs](scripts/check-cutouts.mjs) runs the holdout and cross-GPU checks.
- **Tree input**. To use your own tree, replace the `broadleaf` case in `createProceduralTree` in [trees.ts](src/core/trees.ts) with a centered, non-indexed triangle mesh with vertex normals and colors. Set the old `broadleaf` depth overrides to `[]` in [cutout-reference-depth.ts](scripts/cutout-reference-depth.ts). Use a fresh `--captures-dir` and rebake as above. For alpha-masked foliage, apply the exact same alpha cutoff when baking the color and normal-depth atlases, and validate the certificates against the runtime atlas.

## Credits and license

Lincoln Margison originated the Star Polygon Rays cutout approach. Kvyverse described horizontal strip cutouts in *Octahedral Tree Impostors*. The octahedral impostor technique follows the work of Ryan Brucks.

By [Omid Saadat](https://www.omid-saadat.com). Released under the [MIT License](LICENSE).
