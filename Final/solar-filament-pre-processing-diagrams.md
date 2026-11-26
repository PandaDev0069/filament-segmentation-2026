# Solar filament preprocessing workflow diagrams

These diagrams follow [solar-filament-pre-processing.ipynb](solar-filament-pre-processing.ipynb) and its [saved final configuration](processed_images/solar_preprocessed/preview/experiment_journey/final_recommended_config.json). **The order of experiments differs from the order filters run on an image.**

## 1. How the notebook progresses

Solid arrows follow the retained workflow. Dashed arrows show comparison experiments.

```mermaid
flowchart TD
    A["Sections 1–2<br/>Load data and freeze train/validation split"]
    B["Sections 3–8<br/>Define preprocessing, candidate detection and export"]
    C["Section 9<br/>Run baseline on six training previews"]
    D["Sections 10–11<br/>Measure training annotations<br/>Fit and apply component size bounds"]
    E["Section 13<br/>Add whole-component solar-edge rejection"]
    F["Section 14: test Laplacian kernels<br/>Keep original 3×3, gain 1"]
    G["Section 15: test final normalization<br/>Select 5th–99.5th percentiles"]
    H["Section 16: test CLAHE settings<br/>Select clip limit 1, grid 4×4"]
    I["Section 19<br/>Retain selected settings<br/>Bilateral disabled"]
    J["Section 20<br/>Convert candidates into filament instances<br/>Evaluate three-image pilot"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J

    D -.-> K["Section 12<br/>Compare individual annotators<br/>Separate 30-image experiment"]
    C -.-> L["Section 13<br/>Radius-only comparison"]
    H -.-> M["Sections 17–18<br/>Test bilateral parameters<br/>and four insertion locations"]
    M -.-> I
```

## 2. Actual image-enhancement order

This shows the final retained settings. Processing preserves the original **2048×2048 pixel grid**.

```mermaid
flowchart TD
    A["Original image<br/>Validate uint8 grayscale and dimensions"]
    B["Detect solar disk on original image<br/>Coarse Hough → fine Hough<br/>Otsu-contour fallback if needed"]
    C["3×3 median filter on original image<br/>Reduce isolated noise<br/>Then zero pixels outside detected disk"]
    D["Radial limb-darkening correction<br/>Estimate brightness versus radius<br/>Multiply by capped correction gain"]
    E["Degree-3 polynomial background correction<br/>Fit smooth 2-D background<br/>Subtract its variation, preserve median brightness"]
    F["Pre-CLAHE normalization<br/>1st–99.5th on-disk percentiles → uint8<br/>Neutral fill outside disk"]
    G["CLAHE<br/>Local contrast enhancement<br/>Clip limit 1; tile grid 4×4"]
    H["Final normalization<br/>5th–99.5th on-disk percentiles → uint8<br/>Zero outside disk"]
    I["Enhanced grayscale image"]

    A --> B --> C --> D --> E --> F --> G --> H --> I
```

Disk detection also uses **5×5 median smoothing on reduced copies**. That is separate from the **3×3 median filter** in the full-resolution image path.

## 3. Candidate detection and filtering order

The Laplacian helps **select an intensity threshold**. The binary candidates are then formed by thresholding the enhanced image.

```mermaid
flowchart TD
    A["Enhanced image<br/>Scale intensity to 0–1"]
    B["Eligible region<br/>Erode disk mask twice with 3×3 kernel<br/>Exclude immediate limb boundary"]
    C["Signed 3×3 Laplacian<br/>Positive response at dark structures"]
    D["Measure eligible-pixel median and standard deviation<br/>Create 20 intensity intervals<br/>From median − 3×std to median"]
    E["Score each nonempty interval<br/>Mean signed Laplacian of pixels in that interval"]
    F["Choose interval with highest positive score<br/>Threshold T = its upper edge"]
    G["Raw candidates<br/>Eligible pixels with enhanced intensity below T"]
    H["Find 8-connected components<br/>Remove area below max of<br/>16 px² and ceil of disk area × 0.00001"]
    I["Optional morphological closing<br/>DISABLED in retained pipeline"]
    J["Apply annotation-derived size bounds<br/>209 ≤ component area ≤ 35,251 px²<br/>Longest bounding-box side ≤ 850 px"]
    K["Reject whole edge-touching components<br/>Edge width w = max of 8 px and 0.02R<br/>Reject if any pixel has distance ≥ R − w"]
    L["Final binary candidate mask"]
    M["RGB feature image<br/>R = original<br/>G = enhanced<br/>B = final candidates"]
    N["Section 20: instance labeling<br/>Each 8-connected component gets one filament ID"]

    A --> C
    A --> D
    B --> C
    B --> D
    C --> E
    D --> E
    E --> F --> G --> H --> I --> J --> K --> L
    A --> G
    B --> G
    L --> M
    L --> N
```

If no interval provides positive evidence, the candidate mask is empty. The size bounds are fitted from **training annotations**; edge rejection uses detected disk geometry and removes an entire connected component.

## 4. Where bilateral filtering was tested

Each enabled trial inserts bilateral filtering **once** at one of these locations:

| Experiment | Filter order at insertion |
|---|---|
| Before median | Original → **bilateral** → median |
| After median | Masked median output → **bilateral** → radial correction |
| Before CLAHE | Pre-CLAHE normalized input → **bilateral** → CLAHE |
| After final normalization | Enhanced image → **bilateral** → Laplacian and thresholding |

**Bilateral filtering remains off in the selected result.** The earlier global `CONFIG` still contains the baseline CLAHE settings—clip 2, grid 8×8—and final normalization of 1st–99.5th percentiles; later experiments save their selected settings separately.
