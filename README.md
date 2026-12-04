# Tangram 6+1 Tree Impostors

**Tangram 6+1** cuts empty transparent overdraw on octahedral tree impostors with 1 to 3 stacked trapezoids (2 to 6 triangles per tree) and **Far1**, a 1-triangle level of detail for trees under 18 pixels tall on screen.

**[Try the live WebGL2 demo](https://www.omid-saadat.com/demos/tangram-impostors/?lang=en&theme=dark)** · **[Read the interactive write-up and engine recipe](https://www.omid-saadat.com/writing/tangram-impostors/)** ([فارسی](https://www.omid-saadat.com/writing/tangram-impostors-fa/))

![Tangram cutout fitted around a tree silhouette in the WebGL2 demo](docs/cover.jpg)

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

This checks silhouette containment on all 896 lookup-table rows and tests coverage at held-out camera poses. The command prints the path to the generated `baked-broadleaf.ts`. Copy its `broadleaf` entry into [the baked data](src/core/baked-cutouts.ts) and rebuild to use the new cutouts.

## What the demo shows

Compare cutout shapes across broadleaf, conifer, and windswept trees. Each cutout follows the silhouette for the current view.

![Broadleaf, conifer, and windswept trees in the demo](docs/species-strip.jpg)

The forest view shows the 18-pixel split between Tangram and Far1. Use it to compare the cost of each approach on your GPU.

![Forest view with color-coded Tangram and Far1 regions](docs/forest-lod.jpg)

The shader reads the packed cutout coordinates for the current viewing angle and distance from a lookup table (LUT).

![Layout of the packed Tangram and Far1 lookup-table row](docs/lut-layout.svg)

## Repository map

- **Rendering**. [shaders.ts](src/engine/shaders.ts) selects cutout geometry and samples the impostor textures. [octahedral.ts](src/core/octahedral.ts) generates the view atlases and maps viewing directions to rows.
- **Cutout data**. [cutouts.ts](src/core/cutouts.ts) loads the baked rows and validates them against the atlas. [cutout-layout.ts](src/core/cutout-layout.ts) defines the byte layout. [baked-cutouts.ts](src/core/baked-cutouts.ts) contains the data for the three demo trees.
- **Offline bake**. [cutout-baker.ts](scripts/cutout-baker.ts) fits the polygons and verifies containment. [cutout-holdout.ts](scripts/cutout-holdout.ts) checks for clipped pixels at held-out poses.
- **Tree input**. [trees.ts](src/core/trees.ts) generates the demo meshes. To use your own tree, replace the `broadleaf` case in `createProceduralTree` with a centered, non-indexed triangle mesh with vertex normals and colors. Clear the old `broadleaf` depth overrides in [cutout-reference-depth.ts](scripts/cutout-reference-depth.ts), then rebake. For alpha-masked leaves, supply atlases baked with the alpha cutoff applied to both color and normal-depth.

## Credits and license

Lincoln Margison originated the Star Polygon Rays cutout approach. Kvyverse described horizontal strip cutouts in *Octahedral Tree Impostors*. The octahedral impostor technique follows the work of Ryan Brucks.

By [Omid Saadat](https://www.omid-saadat.com). Released under the [MIT License](LICENSE).
