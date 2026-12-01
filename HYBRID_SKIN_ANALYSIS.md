# Hybrid skin-analysis status

The existing acne detector, its `/api/acne-detections` response, DECA/FLAME
reconstruction, photo texture, and UV mapping are preserved. The eight-class
MobileNet model is an image-folder classifier, not a pixel-localization model.
Seven additional channels now return **automatic, sparse experimental
image-cue candidates**: relative chromatic contrast for redness and brown/dark
marks, local morphology for pores and comedone-like spots, and oriented
dark-line responses for wrinkle-like texture. These are not validated
detections, diagnoses, probabilities, severity measures, or lesion boundaries.

## Local quality/debug run

Run the availability and quality checks on a local portrait:

```bash
.venv/bin/python run_hybrid_skin_analysis.py /path/to/portrait.jpg
```

Supply an existing pixel-aligned grayscale face/skin mask with `--mask
/path/to/mask.png`. The CLI writes `face_skin_mask.png`, `hybrid_debug.png`,
and `analysis_summary.json` to `runs/hybrid-skin-analysis/debug/` by default.
The debug montage includes the original, the landmark/mask region, explicit
"Unable to assess" panels, and an unmodified preview. It does not save
pigmentation/redness arrays or UV atlases. The legacy `--project-uv` argument
is accepted for compatibility but intentionally does not project unavailable
channels.

The mask is based on existing facial landmarks with eye-contour, eyebrow, lip,
and nostril exclusions plus coarse Lab filtering. This is not semantic skin
segmentation and cannot guarantee exclusion of hair or makeup. Quality checks
reject empty/unreliable regions, blur, severe exposure problems, strong uneven
illumination, and unsuitable face pose/size. Passing those checks only permits
experimental patch responses; it does not establish a finding. Under-eye skin
is not blanket-excluded. The wrinkle candidate ROI additionally excludes
landmark-derived brow and eye contours with an anisotropic safety margin
relative to estimated face width: 3% laterally and 9% vertically, preserving
eligible outer-eye skin beyond that lateral margin. The lip contour is
excluded with a 7% margin. If facial landmarks are unavailable, wrinkle
localization is withheld. This reduces eyebrow and eyelid-edge responses but
cannot distinguish wrinkles from natural folds, makeup, eyelashes, or other
texture reliably; wrinkle-like lines remain experimental candidates.

The debug command runs the same image-evidence localizers, face mask, and DECA
projection as the API:

```bash
.venv/bin/python run_multi_feature_skin_analysis.py \
  "dataset copy/Redness/combination_-_0cffc2b612a2bc5cb048_jpg.rf.2c462c656d628c44071aede82a59b386.jpg"
```

It writes the source portrait, landmark-derived skin mask, sparse candidate
maps/previews, UV atlases, and `analysis_summary.json` to
`runs/multi-feature-debug/`. A poor-quality photo is reported as "Unable to
assess" and gets no candidate or UV maps. Completed analyses with no qualifying
regions report `no_regions_detected`, not technical unavailability.

## Cause of the previous false overlays

The previous pigmentation response was `0.75 * local_darkness + 0.25 *
local_brown_shift`; redness was `0.65 * local_Lab_a_residual + 0.35 *
local_red_green_residual`. Both were then normalized independently between
image-specific 5th and 99.5th percentiles. That relative stretch can turn weak
ordinary skin variation into high-valued colors; local darkness also responds
to eyelid/nose shadows, and color residuals respond to makeup, lighting, and
skin tone. The old landmark mask removed eye/brow/lip polygons and small
nostril ellipses, but it was not semantic skin segmentation. The 3D route
called this mask directly and did not apply the existing blurry-image quality
gate.

The preserved `hybrid_debug.png` shows the resulting eyelid, nose, and mouth
edge responses. The prior run summary records that the portrait was blurry and
that the CLI used the landmark/color-mask fallback. Its generated 1024x1024
UV atlases contain nonzero values in 91,210 pigmentation pixels and 74,599
redness pixels. The source-image maps were transferred through the same-image
DECA photo/UV correspondences; the observed false signal originates in the
heuristic response/mask and automatic rendering, not a guessed coordinate
transform. Those saved atlases are historical artifacts and must not be used
as detections.

## API and viewer

After reconstruction the viewer calls `POST /api/hybrid-skin-maps` with the
same uploaded image and exact DECA `projection` string. Form field
`experimental` remains accepted for backward compatibility, but does not
enable any classifier-derived localization. The response keeps the existing
channel schema and labels the maps as `experimental_image_evidence_candidates`.
Only nonempty, skin-masked source maps that pass the sparse-response and
same-photo projection checks include source and UV PNGs. Empty maps report
`no_candidate_found`; invalid or diffuse responses report `map_withheld`;
projection failures report `projection_unavailable` or
`invalid_projected_map`; unsuitable input reports `unable_to_assess`.
Classification scores remain unavailable in these spatial channels and are
never used as feature intensity or severity.

Feature toggles are independent and start off. In 2D the source overlay is
displayed over the matching uploaded image; in 3D the corresponding
feature-colored UV overlay is attached only when the matching DECA projection
and map quality checks pass. Both views use the same feature palette and
transparent alpha, preserving the source photo texture. Acne remains on its
unchanged detector API.

The heuristic methods are: (1) local CIELAB darkness/chroma residuals for
brown/dark marks; (2) local Lab red-chroma residuals for redness; (3)
morphological blackhat/tophat local spot responses for blackhead-/whitehead-
like appearances; (4) small-scale blackhat texture for pore-like contrast;
and (5) oriented blackhat responses for wrinkle-like lines. Responses are
thresholded into localized connected regions and clipped to an eroded
landmark-derived skin mask. The same colour cues cannot reliably distinguish
pigmentation from dark spots, nor can shape/texture prove pores, comedones, or
wrinkles. Normal skin variation, makeup, occlusion, camera processing, and
shadows can still create false candidates. There is no suitable pixel-labelled
validation set; these candidates must not be used for diagnosis or clinical
decisions.

The category classifier is not used as a segmentation/localization model:
its image-folder labels are only image-level supervision. `transfer_maps_to_uv`
reuses the exact same-photo DECA projection correspondences and does not infer
UV coordinates. Successful projection proves coordinate transfer, not the
accuracy of the candidate regions. Relative elevation remains unavailable:
DECA displacement is inferred geometry, not a separately validated
skin-height field or calibrated surface measurement.
