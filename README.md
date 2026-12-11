# Emmanuel Dashboard for Pecan Thinning

A web dashboard for diagonal thinning of pecan orchards from drone images. Drop a drone image of any pecan orchard and it finds:

- the pecan canopy (never grass, soil or shadow);
- every crown, **young replanted trees included** (flag YOUNG_TREE): a small, round, sunlit crown as green as the pecan leaves on an empty planting position, standing on clean bare ground or casting its own shadow. Every empty position of the 40 × 20 ft planting grid, along the whole length of every row (also a row of replants with few or no big trees), is also searched for a sapling (an island of leaves on the tree strip). These saplings are counted only when the measured grid matches the 40 × 20 ft design and the same search finds far fewer lone green spots halfway between planting positions, where nothing was planted, so weeds and grass are not counted. A line of young trees one spacing apart halfway between the positions (a row planted half a spacing off the old trees) is counted too. A fainter or paler young crown also counts when it casts its own compact shadow on the side the big trees' shadows fall. Finally, every planting position still empty is looked at in the full-resolution drone image (about 2 in per pixel): a young crown of at least 3 ft² with its own dark tree shadow beside it is counted, while weeds and grass, which lie flat and cast no such shadow, are not. A small green crown standing alone on clean bare soil (a weeded tree strip) is counted too, when such crowns are found on the planting positions far more often than halfway between them;
- the planting grid;
- the EVEN / ODD thinning diagonals: each tree's colour comes from its planting position, so a diagonal runs straight on through a missing tree and never shifts;
- the canopy total of each diagonal;
- where thinning starts;
- a thinning plan: trees and canopy removed and left, canopy cover before and after, tree heights, and the list of trees to remove with their GPS positions.

Live site: <https://emmanueldashboard.github.io>

You can correct crowns before you export the plan.

The site runs entirely in the web browser: the images you open are not uploaded anywhere.

## Two ways to use it

| | Drop a drone image (and its DSM) | Drop a results ZIP from the notebook |
|---|---|---|
| Input | Orthomosaic GeoTIFF (any projection, 8 or 16 bit), or a JPG / PNG of an orchard; plus, for a GeoTIFF, the elevation (DSM) file of the same flight | `Pecan_Canopy_Results_….zip` from the Kaggle notebook |
| Where it is analysed | In the browser, in about a minute | On Kaggle, with the same engine (`js/analyze.js`, run with Node.js) |
| Canopy | Colour and texture; with the DSM also tree height (canopy at least 1 m tall), cast shadow trimmed | Identical: same crowns, same canopy to the m², same diagonals |
| Then | The same map, totals, thinning plan, checks, corrections and export | The same map, totals, thinning plan, checks, corrections and export |

Drop the orthomosaic and its DSM together (hold <kbd>Ctrl</kbd> to select both), or add the DSM in the window that opens. Without a DSM the canopy comes from the image only and can include some grass. A JPG or PNG has no coordinates, so you enter the ground size of one pixel (in cm). Areas are then in square metres, and exported shapes are in local metres instead of longitude / latitude.

## Decide

- **Thinning plan.** Choose to remove the EVEN (blue) or the ODD (red) trees. The dashboard shows the trees and canopy removed and left, the field's canopy cover before and after, the mean tree height of both groups (with a DSM), the in-row spacing after thinning, and where to start.
- **Trees to remove (CSV with GPS).** One row per tree to cut, ordered along each diagonal from its START end: crown ID, diagonal, row and tree number, canopy, height, longitude and latitude.
- **Quality checks.** Trees on neighbouring planting places of a row, and trees straight across a row, with the same colour (must be 0; *Show* goes to any that are left after corrections); how many crowns are centred on their own planting place; an earlier thinning found in the image (then the plan goes on with it); the part of the field analysed; whether the DSM was used; crowns crossed by their own line; crowns off the planting grid; and the cast shadow trimmed.

## Analyse window

- **Planting design** (in-row × between rows): 20 × 40, 17.5 × 35, 25 × 50 ft and others, or *Other spacing…* for any spacing. The planting grid is fitted to the trees near this design.
- **Rows to analyse**: all rows, or only the N rows counted from the east, west, north or south side (e.g. the 25 eastern rows). Only those rows are segmented, coloured and counted, and the diagonals are drawn over them (from the first to the last pecan of each diagonal).
- **Fields the grower described** are recognised from the file name, and their planting design and the part to be thinned are filled in: Barber 20 × 40 ft, the 25 eastern rows; Bennett 20 × 40 ft, the 36 eastern rows; General Folkert North 25 × 50 ft; General Folkert South 25 × 50 ft, only the older tree block to the north; Harpe North / South 17.5 × 35 ft; Peters 20 × 40 ft; Register 20 × 40 ft, the 13 northern rows. Every value can still be changed.

## What you see

- **The drone image** with every pecan crown tinted in the colour of its diagonal: blue for EVEN, red for ODD. Each tree has the colour of its planting place (the grower's choice, "keep the diagonals"): every diagonal line is one colour, trees on neighbouring places along a row and straight across a row always differ, and a line runs on straight through the place of a missing tree (so the two trees either side of ONE missing tree share a colour). Blocks thinned before are the exception: where an earlier thinning already took out every second tree of a row (b . b . b), the trees still standing are the planting grid now, and they alternate along the row, red, blue, red, blue; the straight diagonals through them alternate in colour too (Bennett rows 1 to 15, Register rows 2 to 12). Every line keeps ONE colour from the beginning of the field to its end: a red diagonal passes through red canopy, a blue one through blue (the grower's wish). In a block thinned before, a tree whose colour changes moves to the next diagonal of its new colour (one place over, where that line's own place is empty): that line bends over to it as a gentle wave, and a line with no tree of its colour in that row runs on unbroken through the open ground between the crowns (in the order of the lines, spread evenly over the widest bare stretch along the row). Every line is connected from the beginning of the field to its end, and lines never cross.
- **The thinning diagonals.** Each diagonal is **one straight line** along its planting places, from the edge of the field to its edge, as the grower draws it. Of the straight lines that keep within 0.4 of a tree spacing of its planting places (so neighbouring lines never meet), the one over the most of its own crowns is drawn, through their middle where it can; it goes on straight through the place of a missing tree, so it never jumps a tree. A crown standing a little off its planting place is still crossed: the line is nudged over to it by at most half a metre (1.6 ft), spread smoothly over the row before and after, so it still reads as a straight line (a nudge that would take the line off another crown is not made). The line never steps over (the grower: "the diagonal should be straight"): in a row planted shifted along (Bennett's young rows 16, 17, 18 and 29) it runs on straight at the place where the pecan should be by the spacing of the other rows, so the trees of that row stand beside their line and keep its colour; in a block thinned before every tree keeps the colour of its planting place. A small dot on each line in the middle of every row (Layers: *Planting places on the lines*, on unless switched off) shows where the pecan should be by the spacing: white where a pecan of that line stands, filled in the line's colour where none does. A tree standing further off its planting place than half a metre (it leans, or was planted off the grid) is passed beside by its straight line; Quality checks counts the crowns crossed by their own line. In the Analyse window, *Diagonal lines* can instead bend wherever a crown stands off the line (*Straight, but bending*: it also steps over into rows planted shifted, and makes the trees of a block thinned before alternate along the row, its lines stepping one place over), or run through the **centre** of every own crown as a smooth wavy line; none of them ever crosses another line. The places come from the planting grid fitted over the whole field, so the lines are parallel and evenly spaced and never cross. Each line runs from the beginning of the field to its end: from the edge of the analysed field (the rows or area chosen) on one side to the edge on the other, straight on through the places of missing trees, but not over ground outside the drone image; a diagonal with no pecan on it is not drawn. **Missing trees** (empty planting places inside the planted rows, from the design spacing) can be shown as small **red dots** (Layers: *Missing trees*, off unless switched on; places emptied by an earlier thinning are not counted), also on the exported map when switched on, and are listed with GPS in *Export → Missing trees (CSV with GPS, for replanting)*. On every crown its row and place (R12 P54 = row 12, place 54, as in the tree list with GPS positions) and its canopy area in ft² are written: on the map when zoomed in, and on the exported map image (Layers, *Label on each tree*: both, only one of them, or none). All arrows point the same way. Where the first diagonal of the family to thin is only a lone small crown at the field edge, thinning starts on the next real line of that family.
- **Dark young trees in weeds.** A young pecan in green weeds is no greener than the weeds, but it is a dark, round bush that stands alone on the strip, at least 6 ft from big trees. Such bushes are counted at the empty planting positions only when they stand on the positions far more often than halfway between them (the planting spacing is the check: weeds lie anywhere).
- **Young trees along every row.** Besides the planting positions, the dashboard walks along every row of trees to the end of its tree strip, so young trees are found also where a block was planted at another spacing. This walk also finds young trees replanted at their own spacing, off the old trees' positions, and young trees in half shade or with darker leaves (a second walk), and any plant standing on the bare tree strip whose leaves the image's own pecan-canopy classifier recognises (a third walk; young trees 20 ft apart or closer, down to about 8 ft), and each walk is counted only when the same walk along the grass alleys between the rows finds almost nothing there (otherwise the green spots are weeds); where the alleys show a few weeds too, but not more than the rows, only the finds standing right on an empty planting place count (weeds lie anywhere, young trees stand on the places). A young tree off the planting grid joins the diagonal whose line runs nearest to it before the lines are drawn, so its line passes through it too. The outline of every young tree covers the whole plant: it grows from the detected leaves over the leaves joined to them (up to about 1.5 ft out), but not into grass.
- **Only pecans are counted, and every young pecan on the rows is.** The young trees are looked for row by row, at the planting places of the farmer's spacing, on the row line only, never in the grass alleys. With the elevation model (DSM), a young tree counts when it stands up on its own: its own top at least 0.8 m (2.6 ft) high, measured away from the edge of any other crown, so a big neighbour's height does not count. A one- or two-year sapling is too thin for the drone's elevation model (the DSM shows it 0.1 to 0.5 m however tall it is), so a sapling flat in the DSM still counts when it is a pecan by the spacing: it sits right on its planting place (within 0.35 of the in-row spacing of the place and 0.2 of a row of the row line) on the bare tree strip (at least half of the ground within 3 ft around it bare), or, in a grassy strip, exactly on its place (within 0.2 of the spacing and 0.1 of a row); a young tree replanted at its own spacing (off the old places) counts when it stands exactly on the row line (within 0.08 of a row) on a clearly bare strip. In a grassy strip the outline of such a sapling keeps only its own leaves, never the grass around it. A flat green patch between the planting places, off the row line or in grass (weeds, grass tufts at the strip edge, stump sprouts) is not counted, however green it is. A young tree that touches a big neighbour is split off that neighbour's crown when the DSM shows its own top (at least 0.8 m) on its planting place with a dip to under half of that height between the two. **A pecan hidden in its neighbour's crown is cut out by the spacing** (the grower: "cut the overlapping and estimate the canopy of the hidden pecan"): where a crown reaches over the empty planting place next to it in its row and its outline narrows to a neck there (under 40 % of the big crown's width, or narrowing and widening again), and the canopy past the neck is a body of its own at least 1 m long, standing on that place (its middle within 0.4 of a step of the place and a quarter of a row of the row line) and made of pecan leaves, that canopy is a second tree grown into the big crown. It is cut off straight across the row at the neck and becomes the crown of its own place (flag CUT_FROM_NEIGHBOUR; a small one counts as a young tree), so each pecan's canopy goes from its own neck to its own edge. Grass or a weed joined to a crown is never taken for such a tree. A tiny piece under 1 m² that is over 3 m high next to a big crown is a sliver of that crown, not a young tree. Without an elevation model, green dots under 1 m² are not counted as young trees. The farmer's design spacing decides the rest: a crown on no planting place is not counted when it lies past the first or last planted row (woodline, hedge), when it stands in the alley between rows and is low for the field (under half the pecans' usual height: bushes, weeds, grass, a machine), when it is a small lone bush in the alley touching no crown, or when it touches the edge of the image and is low, far too high (the elevation model is noisy at the edge) or past the ends of the rows. A tree on its row line but off its place (a young tree replanted at its own spacing, a tree planted a little off) is a pecan and is kept. Grass beside a crown is not counted as its canopy: next to a tall tree the elevation model is smooth and grass reads 1 to 5 m high, so ground that is low for its own tree (under 35 % of the tree's top) and lighter than the tree's own leaves is taken off the crown from the outside in (a light patch inside a crown, sunlit leaves, is never cut). Quality checks lists what was left out and why.
- **The canopy total (ft²) of each diagonal**, written at the end of its line (zoom in to read it), plus a table, a chart per diagonal and an EVEN vs ODD total chart.
- **EVEN, ODD and overall totals**: canopy area (ft²), crowns and diagonals. Field area in acres, spacing and heights in feet (measured spacing and the planting design chosen).
- **Where to start.** Where an earlier thinning already took out one family (most of the empty planting places lie on its diagonals, far more than chance), the plan goes on with that family. Otherwise thinning removes the family (EVEN or ODD) with the smaller total canopy. It starts on the first diagonal of that family: D01 when ODD is smaller, D02 when EVEN is smaller. The start line is drawn thick with an arrow for the direction of travel and a small black "start" just beyond its first end; you can pick another one, and the thinning plan follows it. *Start only* hides the other lines.

## Corrections

Click a crown on the map, then:

| Action | What it does |
|---|---|
| ‹ › or the diagonal list | Moves the crown to another diagonal; its colour follows. |
| Not a pecan | Takes the crown out of all totals; it is shown grey. |
| Merge with… | Click a second crown: two pieces of one tree become one crown. |
| Add missed crown | Click around a crown the notebook missed, then double-click. Parts already covered by other crowns are left out. The diagonal comes from the planting grid. |

Undo and redo with <kbd>Ctrl</kbd>+<kbd>Z</kbd> and <kbd>Ctrl</kbd>+<kbd>Y</kbd>. Corrections are saved in the browser you used, until you click *Reset all*.

## Export

- **Trees to remove (CSV with GPS)**, for the field crew (canopy in ft², height in ft, young trees marked).
- **Result map image (JPG):** the whole field as on the screen (all of the drone image, also rows not analysed) with crowns, diagonals, the start line, canopy (ft²) per line and the totals. With a label on each tree (Layers, *Label on each tree*), the picture is made sharp enough to read every tree's row, place and ft² when you zoom in (about 70 pixels from tree to tree, up to 100 million pixels; if the browser cannot make it that large, it is made smaller without the tree labels). The footer text is sized to fit the picture's width, and the canopy written past each line's end stays inside the picture.
- **EVEN vs ODD total chart (JPG).**- **Canopy per diagonal (CSV, ft²):** one row per diagonal, then the EVEN, ODD and ALL totals at the end.
- **Crowns table (CSV)** and **corrected crowns (GeoJSON, WGS84)**, for GIS software. The crowns table has one row per crown on the map: its diagonal and colour, its row and place and the label written on it (R12 P54 / 1,234 ft²), canopy in ft², pecan or not, height, young tree, off grid, and the GPS position of the crown's middle (the same position as in the trees-to-remove list).
- **Every download matches the screen.** All exports are made from the same results the dashboard shows: the trees to remove are the trees and canopy of the thinning plan, the canopy per diagonal is the diagonal table, the crowns table and GeoJSON hold every crown on the map with the same colours, rows, places and areas, and the map and the EVEN vs ODD chart carry the totals of the tiles. Corrections made on the map (moved, merged, "not a pecan") are in every download made after them.
- **Corrections log (CSV).**
- **Print / save the map as PDF.**

## The Kaggle notebook (same results)

The dashboard also opens the results ZIP made by the pecan canopy notebook (`notebook/Pecan_Canopy_Only_FIXED.ipynb`, run on Kaggle). With `ENGINE = "dashboard"` (the default) the notebook runs **this dashboard's own engine** (`js/analyze.js`, embedded in the notebook, run with Node.js), so the same image, DSM and Detail give exactly the same crowns, canopy and diagonals in both places. If Kaggle has no Node.js, the notebook installs it (`nodejs-bin`; switch *Internet* on in the notebook settings). `ENGINE = "python"` runs the older full-resolution Python analysis instead (numbers about 1–2 % different). The notebook works on **any pecan orchard orthomosaic**:

- any file name;
- lat/long, Web Mercator or a projected CRS;
- 8- or 16-bit;
- clipped to the orchard or not.

Several fields can be analysed in one run, one ZIP per image.

1. Attach the orthomosaic(s) (GeoTIFF) and, if you have them, the elevation / DSM GeoTIFF(s) to the notebook, then *Run All*. Each orthomosaic uses the DSM that covers it.
2. Download `Pecan_Canopy_Results_<image name>_….zip` from the notebook's *Output*.
3. Open the dashboard and drag the ZIP onto the map, or click **Open results**.

The ZIP needs `crowns_wgs84.geojson` and `guides_wgs84.geojson`. The drone image is shown when the ZIP also has `web_preview.jpg` and `web_preview.json`; results from the current notebook have both.

## Put the dashboard online (GitHub Pages, free)

This site is the repository `EmmanuelDashboard/EmmanuelDashboard.github.io`, published by GitHub Pages at <https://emmanueldashboard.github.io>. Anyone with the link can use it with their own drone images or results ZIPs.

To update the site, upload the changed files to the same repository (**Add file → Upload files**, keep the folder names), then **Commit changes**; GitHub Pages republishes by itself within a minute or two.

*Optional:* you can share a link that opens a results ZIP straight away. Upload the ZIP to the repository, for example as `data/field.zip`, and share `https://emmanueldashboard.github.io/?data=data/field.zip`. In a public repository, anyone can then download that ZIP, so only do this with data you are allowed to share.

## Files

| Path | Contents |
|---|---|
| `index.html` | The page |
| `css/app.css` | Layout and colours |
| `js/app.js` | Map, totals, corrections, export, image reading |
| `js/analyze.js` | Image analysis in the browser: canopy (with the DSM: tree heights), crowns, planting grid, EVEN / ODD diagonals from the planting positions |
| `assets/` | Site icon |
| `notebook/` | The pecan canopy notebook that makes the results ZIP |
| `.nojekyll` | Tells GitHub Pages to serve the files as they are (optional) |

The libraries load from public CDNs, so the page needs an internet connection:

- Leaflet 1.9.4
- Chart.js 4.4.1
- JSZip 3.10.1
- proj4js 2.11.0
- polygon-clipping 0.15.7
- geotiff.js 2.1.3

There is no build step.

## Method in short

- **Pecan canopy only.** Grass, weeds, soil and shadow are excluded with a colour and texture classifier trained on the image itself. With a DSM, canopy must also stand at least 1 m above the ground. The ground level comes from the bare ground seen in the image and, where weeds or lush grass hide the ground (on slopes and in hollows), from the low surface of the DSM itself, so trees there are not taken for low plants. Clear cast shadow (dark, not leaf-green, at ground level) is trimmed from the crown edges.
- **One crown per planting position.** One planting grid is fitted over the whole field at once (the 2D Fourier peak of the crown centres, near the planting design chosen), so it cannot drift along a long row; it bends gently with the image where the drone mosaic is slightly warped. Each row is planted as its own straight line of equally spaced trees from its own start point, so the places of a row follow the trees of that row (some fields have whole rows planted a few feet along from their neighbours: in Bennett the young replanted rows 16, 17, 18, 22 and 29 stand 7 to 8.5 ft along, still 20 ft apart in the row). Quality checks shows the spacing measured on the trees (*Equal spacing*): the whole-field grid against the design, row by row, and any shifted rows. Every tree gets its row and its place in the row; a crown whose middle lies nearer to an empty neighbouring place than to its own takes that place (checked again once every crown has its final shape: more than 0.6 of a step off, or more than half with its top, over the trunk, on that place too). A tree whose crown middle is nearly halfway (more than 0.45 of a step) toward an empty neighbouring place is marked CHECK_PLACE: from the image alone its trunk may stand on either place, so Quality checks lists these trees (*Check* zooms to each) for a look in the field before thinning. A planting place covered by canopy whose treetop was not found on its own (two crowns grown together) gets its tree only where the tree height shows a treetop of its own near the place; that crown is then grown over the canopy from its top, against the neighbours grown from theirs, so it meets them along the valley between the trees like a real crown edge (never a straight cut). The place is taken from the planting grid itself (the neighbours' tops may lean), and a smaller tree squeezed between big ones (a replant) counts from 2 m² when its top stands at least 0.5 m above the dip toward each neighbour's top. Canopy over a place without a treetop of its own (the neighbours' branches, a sliver at the edge of a gap) is not counted as a tree, so a big tree is never cut into a red and a blue half. In old orchards where the crowns touch, the tree-to-tree distance is not clear; the direction of the rows is then taken from where the treetops line up in parallel rows one row spacing apart, so the rows (and the diagonals across them) are never turned. A crown is never cut into two pieces. Where the young trees of a field stand on bare tree strips (most young crowns with bare soil around them), a "young tree" with grass all around it is a tuft of grass at the strip edge and is not counted; in weedy strips (Register, Harpe South) real young trees have weeds around them too, so there only a small one (under 2 m²) is taken for a tuft of grass. A young tree's planting place, and so its colour, comes from the planting grid like every other tree's, never from a neighbouring tree whose crown may lean.
- **Diagonals: true or oblique.** In the Analyse window, *Diagonals* chooses how the lines join the trees: the true diagonal (each tree to the next tree in the next row, about 63° to the rows; the trees left form the offset pattern) or oblique 45° lines (each tree to the tree two places along in the next row; the same trees are then removed in every row). *Automatic* (the default) follows the pattern of an earlier thinning where the image shows one (e.g. Register: 83 % of the bare empty places lie on one colour of the true diagonal), else the true diagonal.
- **Diagonal thinning removes alternate trees in each row and column**, so every crown belongs to exactly one diagonal: EVEN or ODD, set by its planting position (row and place). A diagonal goes on straight through a missing tree's place; it never shifts by a tree.
- **Canopy areas** are in square metres, in the projected coordinates of the drone image.

