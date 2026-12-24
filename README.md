# ARPA-I INSIGHTS Dataset

A large-scale, high-density (~85 pts/m²) geiger-mode aerial LiDAR dataset covering over 1,600 km² across the Salt Lake City, UT and Denver, CO metropolitan regions.
![ARPA-I Teaser Image](examples/figures/INSIGHTS-Teaser-long.png)

Collected in June 2025 for a U.S. DOT ARPA-I–funded project executed by MIT Lincoln Laboratory,
the dataset is designed to support transportation digital twins: virtual inspection,
measurement, and inventory of infrastructure assets at corridor and regional scales.

Everything is public and **requires no AWS credentials** — read it anonymously over HTTPS or
with unsigned S3 requests. Dataset page:
[Registry of Open Data on AWS](https://registry.opendata.aws/arpa-i-insights/).

## Overview

- **Coverage:** 1,600+ km² across Salt Lake City and Denver
- **Point Count:** ~140 billion points in 82,429 LAS tiles
- **Resolution:** ~30 cm vertical/horizontal spacing
- **Collection Date:** June 2025
- **Format:** LAS/COPC LAZ point clouds with STAC catalog (GeoParquet index)
- **License:** CC-BY-4.0 (data), MIT (code)

## Which product do I want?

The release contains three products. They differ in coverage, label provenance, and how much
you should trust the labels. An experimental set of model predictions is also published. It is
not one of the three products and is not validated.

| Product | What it is | Tiles | Best for |
|---|---|---:|---|
| **INSIGHTS-LiDAR** | The unlabeled point cloud, full coverage | 82,429 | Any geometric analysis; the canonical reference version |
| **INSIGHTS-GIS-Surface-Labels** | Surface classes derived by fusing DRCOG planimetric polygons with the point cloud | 37,495 | Weak supervision, large-area surface analysis, pretraining |
| **INSIGHTS-Manual-Semantic-Labels** | Human-annotated semantic labels, QC-stratified | 63 | Evaluation and benchmarking; small but reviewed |
| *INSIGHTS-Model-Predictions (experimental)* | Example model predictions of power line points for a subset of the data, the Salt Lake City (SLC) sortie | 4,377 | Finding candidate power line locations for review; **not** ground truth |

Start from a **GeoParquet index** rather than listing the bucket — it carries one row per tile
with footprints, CRS, point counts, and asset URLs, so you can filter spatially or by content
before downloading anything.

## Data access

Every path below is also reachable as an S3 URI: replace
`https://arpa-i-insights.s3.us-west-2.amazonaws.com/` with `s3://arpa-i-insights/`.

### Indexes and catalogs

| Artifact | Size | Link |
|---|---:|---|
| INSIGHTS-LiDAR STAC GeoParquet index | 29 MB | [`items.parquet`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/stac/index/items.parquet) |
| INSIGHTS-LiDAR STAC collection | 4.7 KB | [`collection.json`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/stac/collection.json) |
| GIS-Surface-Labels index | 13 MB | [`gis-surface-labels-index.geoparquet`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/gis-surface/v1/index/gis-surface-labels-index.geoparquet) |
| Manual-Semantic-Labels index | 89 KB | [`manual-semantic-labels-index.geoparquet`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/manual-semantic/v1/index/manual-semantic-labels-index.geoparquet) |
| Model-Predictions index (experimental) | 1.3 MB | [`predictions-index.parquet`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/predictions/experimental/index/predictions-index.parquet) |

### Class maps

Machine-readable class definitions. Map raw `Classification` values through these before
interpreting or combining label products.

| Artifact | Size | Link |
|---|---:|---|
| GIS-Surface-Labels class map | 3.0 KB | [`class-map.metadata.json`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/gis-surface/v1/metadata/class-map.metadata.json) |
| Manual-Semantic-Labels class map | 6.1 KB | [`class-map.metadata.json`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/manual-semantic/v1/metadata/class-map.metadata.json) |
| JSON Schema validating both (canonical) | 8.8 KB | [`class-map.schema.json`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/schemas/class-map.schema.json) |

One schema covers both products. `labels/schemas/class-map.schema.json` always serves the
current format, with identical mirrors beside each class map.

Class maps carry two version numbers. `schema_version` is the document format — whether your
parser can read it. `content_version` is the taxonomy — whether the meaning of your labels
changed. Only a MAJOR content change alters what a code means, and that forces a new data
product version rather than an update in place. Every revision is archived immutably at
`class-map/<content_version>/`, chained through `supersedes`, and described in a `CHANGELOG.md`
beside each class map. Validate against the URL in the document's own `$schema` field, which is
version-pinned, rather than the unversioned schema above.

### Manual-Semantic-Labels bulk download and QC

| Artifact | Size | Link |
|---|---:|---|
| All 63 released tiles, single archive | 530 MB | [`qc-splits-final.zip`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/manual-semantic/v1/data/qc-splits-final.zip) |
| QC record for all 106 reviewed tiles | 61 KB | [`manual_semantic_labels_qc.jsonl`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/manual-semantic/v1/metadata/manual_semantic_labels_qc.jsonl) |

## Dataset Structure

```text
s3://arpa-i-insights/
├── lidar/v1/
│   ├── data/<sortie>/...
│   │   ├── tile-level COPC LAZ files        # canonical INSIGHTS-LiDAR access path
│   │   ├── tile-level LAS files             # provenance and legacy-tool compatibility
│   │   └── L3_unified_copc/<sortie>.copc.laz
│   └── stac/
│       ├── collection.json
│       ├── items/<sortie>/...
│       └── index/items.parquet              # STAC GeoParquet index
├── labels/
│   ├── schemas/
│   │   ├── class-map.schema.json                      # current format, validates both class maps
│   │   └── class-map/<schema_version>/...             # every format version, kept for old documents
│   ├── gis-surface/v1/
│   │   ├── index/gis-surface-labels-index.geoparquet
│   │   ├── data/<sortie>/...                          # per-tile COPC LAZ
│   │   └── metadata/
│   │       ├── class-map.metadata.json                # current class definitions
│   │       ├── class-map/<content_version>/...        # immutable copy of each revision
│   │       ├── class-map.schema.json                  # mirror of labels/schemas/
│   │       └── CHANGELOG.md                           # what changed at each revision
│   ├── manual-semantic/v1/
│   │   ├── index/manual-semantic-labels-index.geoparquet   # per-tile index, QC + class counts
│   │   ├── data/
│   │   │   ├── qc-splits-final/tier_{0,1,2}/...            # per-tile COPC LAZ
│   │   │   └── qc-splits-final.zip                         # same 63 tiles, bulk download
│   │   └── metadata/
│   │       ├── class-map.metadata.json                     # current class definitions
│   │       ├── class-map/<content_version>/...             # immutable copy of each revision
│   │       ├── class-map.schema.json                       # mirror of labels/schemas/
│   │       ├── CHANGELOG.md                                # what changed at each revision
│   │       └── manual_semantic_labels_qc.jsonl             # QC record for all 106 reviewed tiles
│   └── predictions/experimental/                           # unvalidated model predictions
│       ├── index/predictions-index.parquet                 # one row per SLC tile
│       └── data/SLC/Dissemination/L3_copc_powerlines/      # per-tile COPC LAZ, predicted points only
```

## Quick Start

Load the LiDAR index and plot the dataset's spatial extent (requires `geopandas` and
`pyarrow`; `contextily` is optional, for the basemap only).

```python
from io import BytesIO

import boto3
# Optional contextily for basemap visualization
import contextily as ctx
import geopandas as gpd
from botocore import UNSIGNED
from botocore.config import Config

bucket = "arpa-i-insights"
s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))
STAC_INDEX_URL = "lidar/v1/stac/index/items.parquet"

# Load STAC catalog
stac_gdf = gpd.read_parquet(BytesIO(s3.get_object(Bucket=bucket, Key=STAC_INDEX_URL)["Body"].read()))
print(f"Available tiles: {len(stac_gdf):,}")
print(stac_gdf.head())

# Plot spatial extent of dataset
ax = stac_gdf.plot(figsize=(10,10))
# optionally add basemap
ctx.add_basemap(ax, crs=stac_gdf.crs)
ax.set_title("ARPA-I INSIGHTS Spatial Coverage")
```

For a guided tour of all three products, see
[`examples/get-to-know-ARPA-I-INSIGHTS.ipynb`](examples/get-to-know-ARPA-I-INSIGHTS.ipynb).

### Browse a whole sortie in your browser

Each sortie is also published as a single unified COPC, best suited to interactive
visualization rather than scripted analysis.

<details>
<summary>Unified COPC LAZ downloads and web viewers (17 sorties)</summary>

| Sortie | Unified COPC LAZ | Web view |
|---|---|---|
| DRCOG | [DRCOG.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/DRCOG/Dissemination/L3_unified_copc/DRCOG.copc.laz) | [DRCOG unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FDRCOG%2FDissemination%2FL3_unified_copc%2FDRCOG.copc.laz) |
| FrontRange | [FrontRange.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/FrontRange/Dissemination/L3_unified_copc/FrontRange.copc.laz) | [FrontRange unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FFrontRange%2FDissemination%2FL3_unified_copc%2FFrontRange.copc.laz) |
| I15South | [I15South.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I15South/Dissemination/L3_unified_copc/I15South.copc.laz) | [I15South unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI15South%2FDissemination%2FL3_unified_copc%2FI15South.copc.laz) |
| I25N | [I25N.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I25N/Dissemination/L3_unified_copc/I25N.copc.laz) | [I25N unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI25N%2FDissemination%2FL3_unified_copc%2FI25N.copc.laz) |
| I25S2 | [I25S2.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I25S2/Dissemination/L3_unified_copc/I25S2.copc.laz) | [I25S2 unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI25S2%2FDissemination%2FL3_unified_copc%2FI25S2.copc.laz) |
| I70A | [I70A.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I70A/Dissemination/L3_unified_copc/I70A.copc.laz) | [I70A unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI70A%2FDissemination%2FL3_unified_copc%2FI70A.copc.laz) |
| I70BC | [I70BC.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I70BC/Dissemination/L3_unified_copc/I70BC.copc.laz) | [I70BC unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI70BC%2FDissemination%2FL3_unified_copc%2FI70BC.copc.laz) |
| I70D | [I70D.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I70D/Dissemination/L3_unified_copc/I70D.copc.laz) | [I70D unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI70D%2FDissemination%2FL3_unified_copc%2FI70D.copc.laz) |
| I70E | [I70E.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I70E/Dissemination/L3_unified_copc/I70E.copc.laz) | [I70E unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI70E%2FDissemination%2FL3_unified_copc%2FI70E.copc.laz) |
| I70F | [I70F.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I70F/Dissemination/L3_unified_copc/I70F.copc.laz) | [I70F unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI70F%2FDissemination%2FL3_unified_copc%2FI70F.copc.laz) |
| I70G | [I70G.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I70G/Dissemination/L3_unified_copc/I70G.copc.laz) | [I70G unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI70G%2FDissemination%2FL3_unified_copc%2FI70G.copc.laz) |
| I70H | [I70H.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I70H/Dissemination/L3_unified_copc/I70H.copc.laz) | [I70H unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI70H%2FDissemination%2FL3_unified_copc%2FI70H.copc.laz) |
| I70I | [I70I.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I70I/Dissemination/L3_unified_copc/I70I.copc.laz) | [I70I unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI70I%2FDissemination%2FL3_unified_copc%2FI70I.copc.laz) |
| I80East | [I80East.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I80East/Dissemination/L3_unified_copc/I80East.copc.laz) | [I80East unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI80East%2FDissemination%2FL3_unified_copc%2FI80East.copc.laz) |
| I80P1 | [I80P1.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I80P1/Dissemination/L3_unified_copc/I80P1.copc.laz) | [I80P1 unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI80P1%2FDissemination%2FL3_unified_copc%2FI80P1.copc.laz) |
| I80P2 | [I80P2.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/I80P2/Dissemination/L3_unified_copc/I80P2.copc.laz) | [I80P2 unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FI80P2%2FDissemination%2FL3_unified_copc%2FI80P2.copc.laz) |
| SLC | [SLC.copc.laz](https://arpa-i-insights.s3.us-west-2.amazonaws.com/lidar/v1/data/SLC/Dissemination/L3_unified_copc/SLC.copc.laz) | [SLC unified COPC web view](https://eptium.com/?copc=https%3A%2F%2Farpa-i-insights.s3.us-west-2.amazonaws.com%2Flidar%2Fv1%2Fdata%2FSLC%2FDissemination%2FL3_unified_copc%2FSLC.copc.laz) |

</details>

## Label Products

Two label products are published alongside the LiDAR, plus one experimental set of model
predictions. **Their `Classification` codes are
product-specific and are not interchangeable** — code `64` is a sidewalk in GIS-Surface-Labels
but a traffic signal in Manual-Semantic-Labels. Always map codes through the relevant
product's class map before combining them.

### INSIGHTS-GIS-Surface-Labels

Surface labels derived by fusing 2024 DRCOG planimetric polygons with the point cloud,
available for the DRCOG and I25S2 sorties (37,495 tiles). Tiles are georeferenced COPC LAZ
(LAS 1.4, point data record format 7).

| Code | Class | Code source |
|---:|---|---|
| 1 | `Unclassified` (background, non-surface) | ASPRS |
| 2 | `Other Surface` | ASPRS |
| 11 | `Road` | ASPRS |
| 64 | `Sidewalk` | user-defined |
| 65 | `Driveway` | user-defined |

Class `0` is not used — every point carries a class, so `1` is this product's background
value. Authoritative definitions:
[`class-map.metadata.json`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/gis-surface/v1/metadata/class-map.metadata.json).

**Class semantics come from the source GIS layers, not from an annotation guideline**, so a
class here can be scoped differently from the same-named class in Manual-Semantic-Labels.
`Driveway` is the clearest case: DRCOG models driveways in a principally residential sense and
does not represent commercial or structured-parking access, whereas the manual class (code
`72`) covers access to buildings and parking areas generally. DRCOG driveway coverage is also
per-municipality — member jurisdictions commissioned the layer individually — so an unlabeled
ground point is not evidence that no driveway is there. Compare both class maps before
combining the products.

### INSIGHTS-Manual-Semantic-Labels

Human-annotated semantic segmentation labels covering transportation surfaces *and* roadside
infrastructure. 63 tiles are released (1.08 km², 16.3 M labeled points of 119.9 M total).

Class codes are ASPRS-compatible: classes with an ASPRS equivalent reuse the standard code,
and the rest occupy the LAS user-defined range (64–255).
[`class-map.metadata.json`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/manual-semantic/v1/metadata/class-map.metadata.json)
is the authoritative definition.

| Code | Class | Code source | Released points |
|---:|---|---|---:|
| 0 | `Unclassified` (background) | ASPRS | 103,536,485 |
| 10 | `Surface/Vehicular/Rail` | ASPRS | 154,964 |
| 11 | `Surface/Vehicular/Road` | ASPRS | 8,024,455 |
| 14 | `Infrastructure/Power Line` | ASPRS | 231,663 |
| 17 | `Surface/Vehicular/Bridge` | ASPRS | 42,327 |
| 64 | `Infrastructure/Traffic Signal` | user-defined | 10,750 |
| 65 | `Infrastructure/Light Pole` | user-defined | 13,189 |
| 66 | `Infrastructure/Utility Box` | user-defined | 5,393 |
| 67 | `Infrastructure/Misc` | user-defined | 35,211 |
| 68 | `Infrastructure/Barrier/Guardrail` | user-defined | 118,039 |
| 69 | `Infrastructure/Barrier/Misc` | user-defined | 280,770 |
| 70 | `Surface/Pedestrian/Trail` | user-defined | 286,940 |
| 71 | `Surface/Pedestrian/Sidewalk` | user-defined | 1,311,858 |
| 72 | `Surface/Vehicular/Driveway` | user-defined | 929,205 |
| 73 | `Surface/Vehicular/Misc` | user-defined | 4,891,719 |

Per-tile counts for every class are columns in the label index (`count:<class name>`), so
tiles can be selected by class content without downloading any point clouds.

Labels are released **QC-stratified rather than as a train/validation/test split**, because
cuboid-based annotation produces spatially structured errors. Report primary metrics on
Tier 1 alone; use Tier 0 to measure false positives; keep Tier 2 results separate.

| Tier | Status | Tiles | Released | Use |
|---:|---|---:|---|---|
| 0 | `confirmed_empty` | 8 | yes | Negative controls |
| 1 | `curated_evaluation` | 31 | yes | Primary evaluation (est. ≥90% precision/recall) |
| 2 | `auxiliary_with_caveats` | 24 | yes | Training, noisy-label studies (est. ≥75%) |
| 3 | `withheld_major_rework_required` | 36 | no | — |
| 4 | `withheld_unannotated_or_unusable` | 7 | no | — |

[`manual_semantic_labels_qc.jsonl`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/manual-semantic/v1/metadata/manual_semantic_labels_qc.jsonl)
records all 106 reviewed tiles, including the withheld ones, with structured per-class issue
fields. Those fields are **non-exhaustive**: a blank field means "not noted during QC", not
"verified absent".

> **These tiles are normalized, not georeferenced.** Each is centered on its own footprint
> and scaled so its longest axis spans 100 units, so the files carry no CRS, and intensity,
> GPS time, and return numbers are zeroed. The transform inverts exactly from the `norm:*`
> columns of the label index; use
> [`examples/scripts/georeference_manual_labels.py`](examples/scripts/georeference_manual_labels.py)
> to restore projected coordinates, and the index's `source_lidar_https_path` to recover the
> zeroed dimensions.

### INSIGHTS-Model-Predictions (experimental): SLC power lines

> **Experimental and unvalidated.** These are raw model predictions, not labels. They contain
> many false positives. Do not use them as ground truth, as training labels, or to report
> results. The paths use `experimental/` rather than a version number, and they can change or
> be removed in a later release.

This release is an example of model predictions on INSIGHTS, provided for a subset of the
data: power line points in the Salt Lake City (SLC) sortie. An in-house model based on
FocusNet, a PointNet++ variant, made the predictions. Each point is either "power line" or
"not power line". The model does not yet perform at a reasonable level (see *Measured
quality* below). More training data and more model development are necessary to get there.

**Files.** Each tile is one COPC LAZ file under
`labels/predictions/experimental/data/SLC/Dissemination/L3_copc_powerlines/`, with the same
file name as its source tile. A file holds **only the predicted power line points**, not the
full tile. Every point has `Classification` 14, which is `Infrastructure/Power Line` in the
Manual-Semantic-Labels class map. Unlike the manual labels, these files are georeferenced.
They use the CRS of the source tile, NAD83(2011) / Utah North (ftUS) + NAVD88 height (ftUS),
and the same scale (0.01) and offset (0). Each file also carries a JSON provenance record
(VLR user ID `INSIGHTS`, record ID 1) with the source tile links and the release status.

**Index.** [`predictions-index.parquet`](https://arpa-i-insights.s3.us-west-2.amazonaws.com/labels/predictions/experimental/index/predictions-index.parquet)
is a GeoParquet file with one row for each of the 4,380 SLC tiles. It keeps the tile ID,
footprint, and CRS columns of the INSIGHTS-LiDAR index. `source_lidar_s3_path` and
`source_lidar_https_path` link each row to its source tile.

| Column | Meaning |
|---|---|
| `powerlines:status` | `written`: a prediction file exists (4,377 tiles). `empty`: the model ran and predicted no power line points, so there is no file (1 tile). `not_run`: no prediction was made (2 tiles). |
| `powerlines:point_count` | Number of predicted points. 0 for `empty`, null for `not_run`. |
| `powerlines:fraction` | `point_count` divided by the tile point count `pc:count`. |
| `powerlines:s3_path`, `powerlines:https_path` | Location of the prediction file. Null unless the status is `written`. |
| `prediction:release_status` | Always `experimental`. The file metadata key `insights:prediction_release` holds the same status. |

**Join to the source tile.** The prediction points are copies of source points. Because the
scale and offset are the same, the integer `X`, `Y`, `Z` values of a prediction point are equal
to those of its source point. This marks the predicted points in a source tile:

```python
import laspy
import numpy as np

src = laspy.read("<stem>.copc.laz")   # source INSIGHTS-LiDAR tile
pred = laspy.read("<stem>.copc.laz")  # prediction file for the same tile

def point_keys(las):
    """One record per point from the integer X, Y, Z values."""
    xyz = np.column_stack([las.X, las.Y, las.Z]).astype(np.int64)
    return xyz.view([("x", np.int64), ("y", np.int64), ("z", np.int64)]).ravel()

is_power_line = np.isin(point_keys(src), point_keys(pred))
```

**Measured quality.** We compared the predictions with the six SLC tiles of
INSIGHTS-Manual-Semantic-Labels, point by point:

| Tile | QC tier | Labeled power line points | Predicted points | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `SLC_X025_Y027` | 1 | 26,435 | 33,715 | 0.78 | 0.99 |
| `SLC_X040_Y004` | 1 | 4,477 | 81,846 | 0.05 | 0.87 |
| `SLC_X060_Y019` | 1 | 12,097 | 15,920 | 0.75 | 0.99 |
| `SLC_X067_Y005` | 1 | 1,264 | 11,869 | 0.11 | 1.00 |
| `SLC_X058_Y040` | 2 | 0 | 4,886 | 0.00 | — |
| `SLC_X059_Y028` | 2 | 24,008 | 30,708 | 0.66 | 0.85 |
| **Tier 1 (4 tiles)** | | 44,273 | 143,350 | **0.30** | **0.98** |

The model finds almost all labeled power line points, but precision changes a lot from tile
to tile. 93% of the false positives fall on points that the manual labels mark as background.
Most of the rest fall on light poles (3%) and traffic signals (2%). On most tiles, the false
positives sit lower than the real lines. On `SLC_X040_Y004`, most false positives are on the
side of a building, 40 to 84 ft above the ground. Expect the same error on other tall building
walls. Six tiles are a
small sample, so treat these numbers as indicative only. They show that the model needs more
training data and more work before its predictions are reliable.

**Use these predictions to find candidate power line locations for a person to review.** A
high `powerlines:point_count` does not mean that a tile has more power lines, because one
false-positive object can add tens of thousands of points.

## Usage Examples

- **Notebook:** See [`examples/get-to-know-ARPA-I-INSIGHTS.ipynb`](examples/get-to-know-ARPA-I-INSIGHTS.ipynb) for a guided tour of all three products
- **Analysis Script:** See [`examples/scripts/analyze_las.py`](examples/scripts/analyze_las.py) for ground classification and DEM generation
- **Georeferencing Script:** See [`examples/scripts/georeference_manual_labels.py`](examples/scripts/georeference_manual_labels.py) to restore projected coordinates to manual-semantic label tiles
- **Quality-control analyses:** See [`validation/`](validation/) for runnable reference implementations of the quality-control measurements reported in the data descriptor — per-sortie noise rates, coverage gaps, footprint area and density, and inter-sortie vertical offsets. Start with [`validation/README.md`](validation/README.md), which also covers what to check before committing to a study area.

## Tools & Libraries

- **Point Cloud:** laspy, PDAL, CloudCompare
- **Spatial Data:** geopandas, pyarrow
- **Cloud Access:** boto3

## Sponsors & Maintainers

- **Sponsor:** U.S. Department of Transportation ARPA-I
- **Maintainer:** MIT Lincoln Laboratory

## Citation

If you use this dataset, please cite the [paper](https://arxiv.org/abs/2612.17098) and dataset:

```bibtex
% Writeup
@misc{liu2026insights,
      title={INSIGHTS: a High-Density, Multi-Metropolitan-Scale Aerial LiDAR Dataset for Transportation Digital Twins}, 
      author={Jeffrey Liu and James Kuczynski and Richard Gervin and Emma McDaniel and John Aldridge},
      year={2026},
      eprint={2612.17098},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.17098}, 
}

% Dataset
@dataset{liu_2026_25019558,
  author       = {Liu, Jeffrey and
                  Kuczynski, James and
                  Gervin, Richard and
                  Vornehm, Joseph and
                  McDaniel, Emma and
                  Aldridge, John and
                  Flynn, Dan and
                  MIT Lincoln Laboratory},
  title        = {ARPA-I INSIGHTS LiDAR Dataset},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.25019558},
  url          = {https://doi.org/10.5281/zenodo.25019558},
}
```

## Distribution Statement

> DISTRIBUTION STATEMENT A. Approved for public release. Distribution is unlimited.
> 
> This material is based upon work supported by the Department of Transportation under Air Force Contract No. FA8702-15-D-0001 or FA8702-25-D-B002. Any opinions, findings, conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the Department of Transportation.
> 
> © 2026 Massachusetts Institute of Technology.
> 
> Delivered to the U.S. Government with Unlimited Rights, as defined in DFARS Part 252.227-7013 or 7014 (Feb 2014). Notwithstanding any copyright notice, U.S. Government rights in this work are defined by DFARS 252.227-7013 or DFARS 252.227-7014 as detailed above. Use of this work other than as specifically authorized by the U.S. Government may violate any copyrights that exist in this work.
