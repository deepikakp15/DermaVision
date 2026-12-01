# DermaVision — end-to-end project overview

**Status checked: 11 November 2026**

This document describes the project as it exists in this workspace: its user
flow, services, model files, training data, 3D path, and known limitations. It
distinguishes code that is present from capabilities that depend on local model
assets and external services. It is a technical project summary, not a clinical
assessment.

## 1. What the project is

DermaVision is a browser-based skin-image exploration prototype. A user uploads
a portrait, receives image-category scores, and can open a photo-textured,
single-view 3D facial-surface estimate. Depending on local runtime assets, the
viewer can also show generic acne-detector boxes projected approximately onto
the visible 3D surface, and experimental appearance/attention visualizations.
The app has general skincare information and optional source-based
recommendation retrieval.

It is **not** a diagnostic system or a medical device. Its image classifiers
predict training-folder categories, not independently verified conditions.
They do not measure severity or percentage of skin affected. The 3D result is
an inferred parametric surface from one image, not measured skin topography,
physical depth, or a genuine multi-view scan.

## 2. What is working in the checked local runtime

The local API was started with `bash ./start_deca_api.sh --host 127.0.0.1
--port 8000`. On 11 November 2026, the launcher started it using
`~/.cache/dermavision/deca-venv/bin/python`, and the following were verified:

- `GET /health` returned healthy with the main image classifier and five-class
  image classifier loaded.
- `GET /api/reconstruct-face/capabilities` reported DECA reconstruction
  available, using the configured Apple-Silicon/MPS runtime and local DECA and
  FLAME assets.
- API startup logs reported the acne detector loaded with the expected
  `0: acne_lesion` mapping.
- The browser could reach the local API and create a photo session.
- Focused test runs passed: 25 photo-storage tests and 31 reconstruction
  tests.

These are local environment checks, not a guarantee that every uploaded photo
is suitable or that every external provider is reachable. The Supabase photo
upload flow is **not yet fully working against the configured database**:
photo bytes reached Storage, but PostgREST rejected the metadata insert
because its schema cache did not contain `training_consent_at`. The forward
migration
[`supabase/migrations/20261111000000_repair_photo_training_consent_column.sql`](./supabase/migrations/20261111000000_repair_photo_training_consent_column.sql)
has been added, but still needs to be run in the Supabase SQL Editor. Until
then, saved-photo operations that depend on that metadata schema can fail.
Ordinary image analysis can continue from the selected file without a saved
copy.

## 3. Working application features

### Photo input and analysis

- The dashboard accepts a portrait from the photo picker or a supported
  browser camera. It supports JPG, PNG, and WEBP, reports invalid selections,
  and falls back to gallery selection when camera access is unavailable.
- A selected photo is analyzed by the FastAPI backend. The main eight-class
  classifier returns ranked, image-level scores for redness, dark spots,
  inflammatory acne, non-inflammatory blackheads, non-inflammatory
  whiteheads, pigmentation, pores, and wrinkles.
- When its weights load, a second five-class classifier returns scores for
  inflammatory acne, pigmentation, pores, redness, and wrinkles. Results are
  displayed separately from the eight-class classifier.
- The results view renders the scores and predicted category, quick insights,
  and associated guidance. It presents scores as estimates and communicates
  analysis failures rather than silently presenting empty results.
- Optional stored-photo analysis uses the saved source image and records the
  analysis result and model version on that photo record. It is available only
  when the photo-storage database schema and service are working.

### Face View and spatial visualizations

- Face View uses MediaPipe landmarks to align an input image, DECA/FLAME to
  infer a single-view face mesh, and the source photo to texture the
  photo-visible surface.
- The browser loads the returned GLB in Three.js. The viewer supports
  constrained orbit/zoom and provides controls for available overlays.
- When the compatible acne detector is loaded, it returns generic acne boxes
  in photo coordinates. The viewer can render approximate box-center markers
  on the photo and, when matched projection data is available, on the UV
  surface.
- The Heatmaps view can display the hybrid map endpoint's available
  classifier-attention or experimental appearance candidates for redness,
  pigmentation, pores, and wrinkles. Returned channels can be unavailable for
  a particular portrait; unavailable channels are not replaced with invented
  findings.
- Facial landmarks are also exposed as a separate API operation. The legacy
  skin-map operation provides heuristic image-space output, not validated
  localization.

### Guidance, learning, and nearby services

- **Treatment Guidance** provides general suggestions for acne, pigmentation
  or dark spots, redness, wrinkles, and pores, with dermatology-source links.
  The concern can be selected manually; a valid five-class score can suggest
  one when it meets the UI threshold.
- **Nutrition Insights** presents concern-related nutrition context,
  limitations, food examples, and source links. It does not infer a deficiency
  from an image or prescribe supplements.
- **Ayurvedic and household-practice information** describes selected
  traditional practices alongside evidence context, limitations, and sources.
  Traditional ingredients are not represented as proven cures.
- **Skin Simulator** is an interactive educational animation covering pore
  and acne processes, the skin barrier, pigmentation, hydration, and skin
  aging. Controls allow users to change illustrative parameters, pause, adjust
  speed, and restart.
- **Pore Defender** is a short canvas-based educational game in which users
  clear illustrative oil and dead-skin-cell particles. It includes a timer,
  score, pause/restart controls, and skin-science notes.
- **Nearby Dermatologists** can search using device coordinates or a typed
  locality. It queries OpenStreetMap's Nominatim and Overpass services, returns
  nearby mapped results and approximate straight-line distances, and has
  request limits and an explicit coverage/availability caveat.

### Private photo and optional training-data workflow

The code includes an anonymous, tab-scoped photo session; private Supabase
Storage uploads; owner-scoped photo listing, retrieval, and deletion; optional
per-photo model-development consent and consent withdrawal; saved analysis
metadata; and tools for exporting only eligible, consented, independently
verified records. Uploads are validated as JPG, PNG, or WEBP and limited to
15 MB. The browser does not receive the Supabase service-role credential.

This workflow depends on correct Supabase configuration, permissions, and
schema. As noted above, the present database reports a missing
`training_consent_at` field in PostgREST's schema cache. Apply the newest
forward migration before considering private photo persistence operational.
Training consent is separate from the permission needed to store a photo;
predictions are never treated as training labels.

## 4. User workflow, from upload to results

1. **Browser UI:** The user selects a JPG, PNG, or WEBP portrait in the
   single-page HTML/CSS/JavaScript application.
2. **Image-category analysis:** The browser sends the image as base64 JSON to
   `POST /api/analyze`. The backend decodes and EXIF-orients it, runs the
   active eight-class image classifier, and returns ranked scores. If the
   optional five-class YOLO classifier is available, its scores are returned
   separately in the same response.
3. **Results rendering:** The page renders the category scores, highest
   category, recommendations/insights, and the informational disclaimer.
   Displayed percentages are model scores—not affected-skin coverage,
   diagnosis, severity, or calibrated clinical probabilities. The category
   scores from each single-label classifier compete with one another.
4. **Optional 3D face view:** When requested by the UI, the browser submits the
   portrait to `POST /api/reconstruct-face`. MediaPipe face landmarks guide
   alignment; DECA infers a FLAME-based face surface and returns a textured GLB
   plus source-photo-to-UV projection data.
5. **Browser 3D rendering:** Three.js loads the GLB, and OrbitControls allow
   constrained rotation and zoom. The texture comes from the uploaded photo
   and is baked only onto the selected, photo-visible surface. Unseen areas
   are not claimed to be observed.
6. **Optional overlays:** The viewer calls `POST /api/acne-detections` for
   actual boxes from the generic acne detector, then maps marker centers
   through the same-photo projection when possible. It also calls
   `POST /api/hybrid-skin-maps` for classifier-attention or experimental
   image-processing candidates. The latter are explicitly approximate and
   are not validated feature detections or segmentations. Each can be
   unavailable for missing assets, unsuitable image quality, empty evidence,
   or failed projection.
7. **Guidance:** The Treatment panel offers general, concern-specific
   information, Indian hot-weather skincare context, and cautious at-home care
   ideas. These are general comfort and routine suggestions, not homemade
   treatments or cures; traditional ingredients are not presented as proven
   therapies. It does not diagnose or generate a personalized treatment from
   the image. A separate, optional backend retrieval endpoint can return
   curator-reviewed, source-cited corpus records.

## 5. Models and training data

| Model/checkpoint | Purpose and current role | Data and what is known | Important limits |
|---|---|---|---|
| `runs/pigmentation_training/best.pt` | **Active eight-category classifier** used for the main `/api/analyze` results. It is a fine-tuned MobileNetV3-Small model. | Trained by `train_pigmentation_pipeline.py` from `dataset copy/`: 4,233 folder images across eight categories before preparation/deduplication. The prepared run recorded 2,815 train, 607 validation, and 606 held-out test images. It selected epoch 7 by validation macro-F1. | Folder labels provide one category per image, not multi-label truth, normal/negative examples, boxes, or masks. Scores are uncalibrated softmax category scores. |
| `models/skin_categories.pt` | Older eight-category `SkinCategoryNet` baseline. It is **not** the main API checkpoint. | Its trainer, `train_skin_classifier.py`, uses the same `dataset copy/` folder categories. The saved report documents 52.6% test accuracy and 0.487 macro-F1 on its own split. | Different model and split from the active MobileNet run; those metrics are not a controlled comparison. |
| `models/skin_five_classifier.pt` | Optional five-class Ultralytics YOLO classification model. The API returns its class scores separately; the Treatment panel can use valid scores to suggest a concern, but manual selection remains available. | A separate local `data/skin-five/` corpus exists with 3,022 images in train/validation/test folders and five image-level classes: inflammatory acne, pigmentation, pores, redness, and wrinkles. The workspace does not document enough of this checkpoint's training run to verify that exact file's full provenance, recipe, split, or evaluation. | Image-level single-label classifier only. Its scores are uncalibrated and do not locate features. Do not infer a finding from a high score. |
| `runs/acne/acne04-640-fullframe-nomosaic-cleanval/weights/best.pt` | Optional YOLO11n, one-class acne-lesion bounding-box detector. The current workspace contains this checkpoint; runtime still checks that it loads with class ID 0 named `acne_lesion`. | The training pipeline prepares ACNE04 as one generic box class. Local prepared metadata records 1,457 images and 18,983 boxes; the canonical test split is held out. Generic `yolo11n.pt` is a training initialization, not the acne inference model. | Boxes are approximate generic acne locations—not segmentation, subtype classification, depth, or physical lesion size. ACNE04 is documented for academic/research use; follow its terms. No clinical validation is established here. |
| `models/skin_features_seg.pt` | Standalone YOLO11n-seg model trained by `train_skin_features_seg.py`; **not used by the facial-feature API path**. | Associated with the prepared ISIC 2016 dermoscopic lesion segmentation dataset (`data/isic2016-skin-lesion-seg/`). ISIC masks outline generic dermoscopic lesions. | Not a face-skin model and not trained to segment acne subtypes, wrinkles, pores, redness, or pigmentation. Its existence does not provide facial feature localization. |
| DECA pretrained checkpoint and FLAME assets | Optional single-image 3D reconstruction dependencies, loaded from locally configured DECA/FLAME asset directories rather than committed model files. | The project uses the DECA Apple-Silicon port and its pretrained DECA/FLAME assets, obtained through their authorized instructions. MediaPipe uses the bundled `face_landmarker.task` for landmark detection/alignment. | DECA estimates a parametric face from one photo. It does not measure true skin elevation, lesion depth, scale, or hidden sides. DECA and FLAME have separate non-commercial/research and registration/license restrictions; see the README before use. |

### Main classifier: exact score interpretation

The active eight-class model predicts one of `Redness`, `dark spots`,
`inflammatory acne`, `non inflammatory acne black heads`,
`non inflammatory acne white heads`, `pigmentation`, `pores`, or `wrinkles`.
Its scores are mutually exclusive softmax outputs. For example, “100% wrinkles”
means the model assigned nearly all of its category score to that folder class
for the input image; it does not mean that the whole face has wrinkles.

The saved held-out test report for the active run has 606 images, 83.0%
accuracy, and 0.817 macro-F1 against folder labels. These are internal
dataset-label metrics, **not** clinical accuracy. The report itself shows
confusion between `dark spots` and `pigmentation` (38 of 81 dark-spots test
images were classified as pigmentation). The dataset's labels and composition
limit what these metrics establish.

## 6. Datasets: what is used and what is not

### Associated with trained checkpoints

- **`dataset copy/`** — 4,233 images in eight category-named folders. Used by
  the active MobileNetV3-Small training pipeline and the older eight-class
  baseline trainer. The folders supply image-level labels only. No face masks,
  lesion boxes, or pixel boundaries are provided. The source/license
  provenance is not fully documented in this workspace. The positive-only
  `pigmentation/_classes.csv` is not used to train the active pipeline.
- **`data/skin-five/`** — 3,022 images in five image-level classes, with
  train/validation/test directory structure. Associated with a separate
  five-class classifier corpus, but the precise checkpoint lineage and source
  rights are not established by the available project records.
- **ACNE04 / `data/acne04-yolo/`** — prepared one-class YOLO boxes for generic
  acne lesions. The source project states academic-use terms; consult its
  current dataset card and README before reuse. The project records 1,457
  source images and 18,983 boxes in its prepared dataset metadata.
- **ISIC 2016 / `data/isic2016-skin-lesion-seg/`** — prepared dermoscopic
  lesion images and generic lesion masks for the standalone segmentation
  experiment. These are not annotations for facial skin conditions.

### Reviewed or present, but not active supervision for the main analysis

- `dataset copy/` does not supply spatial labels. Its folders cannot be
  repurposed as confirmed negatives for other categories.
- The local `pigmentation/_classes.csv` is positive-only and has missing
  referenced filenames; it is not used to create negative examples.
- SkinCon/Fitzpatrick17k and DDI were investigated as possible image-level
  concept sources, but this workspace does not contain their source image
  archives for training. Their concepts are not spatial masks, and access and
  image-level rights need separate verification.
- The reviewed erythema paper describes 100 clinician-masked images, but the
  paired image/mask files and reuse rights were not verified as downloadable
  training data.
- ISIC 2016 is generic dermoscopic lesion segmentation, not a source of
  pigmentation, acne, comedone, pore, redness, or wrinkle masks.
- ACNE04-v2 point/radius annotations were reviewed as a possible source, but
  their annotation reuse terms were not established. They are not used by the
  active acne pipeline described above.

The more detailed dataset findings, annotation counts, and rights caveats are
in [`DATASET_AUDIT.md`](./DATASET_AUDIT.md).

## 7. 3D reconstruction and projection

The 3D path is a single-image parametric estimate:

1. The uploaded image is decoded and EXIF-oriented.
2. The bundled MediaPipe Tasks face-landmarker model returns facial landmarks.
   Those landmarks guide the DECA crop/alignment; they are not the source of
   the 3D geometry.
3. DECA estimates FLAME identity, expression, pose, and learned detail.
4. The backend uses DECA's UV face-and-eye mask and photo visibility checks to
   select the surface represented by the input photograph.
5. Source RGB pixels are projected into the corresponding DECA UV coordinates.
   The API exports a GLB mesh and projection data for later overlays.
6. Three.js renders the textured mesh. The view is constrained toward the
   observed front because unseen surfaces are not reconstructed from evidence.

The mesh is an inferred surface, not a scan, measured skin topography,
calibrated physical scale, or validated skin-height field. Eye, nostril, and
mouth openings are not synthetically capped. Empty UV areas are not filled
with generated skin. Acne markers, when available, are approximate projections
of detector box centers onto photo-visible mesh triangles; they do not encode
depth or exact anatomical boundaries.

DECA source code, pretrained weights, and FLAME assets are not all bundled in
the project. The API's `GET /api/reconstruct-face/capabilities` endpoint
reports whether the required local assets and dependencies are configured.
Check DECA/FLAME terms and the setup section in [`README.md`](./README.md)
before acquiring or using those assets.

## 8. Spatial maps and analysis are different

- **Image-category scores** come from classifiers and refer to the whole image.
  They do not contain locations.
- **Grad-CAM** is an approximate visualization of image regions influencing
  some classifier outputs. It is not a lesion boundary, segmentation, or
  proof that a finding exists.
- **Experimental appearance candidates** use face-masked image processing
  (colour/local contrast and texture/line filters) for dark/brown marks,
  redness, pore-like texture, and wrinkle-like texture. Shadows, lighting,
  makeup, camera processing, normal skin texture, and face-mask errors can
  produce candidates.
- **Acne boxes** are the only trained feature localization in the current
  project. They are model-produced generic boxes from the acne detector, not
  pixel masks or clinical confirmation.
- **UV projection** transfers image coordinates through a same-photo
  correspondence. Correct coordinate transfer does not prove a candidate is a
  real feature.

The `/api/hybrid-skin-maps` route may return classifier attention where its
checks allow, or fall back to explicitly identified experimental RGB/texture
appearance candidates. These spatial results must not be described as
validated detections or severity. The legacy `/api/skin-map` endpoint is a
heuristic image-space analysis and is not a model-backed 3D localization
route.

## 9. Technology stack

| Area | Technologies in this workspace |
|---|---|
| Web interface | HTML, CSS, browser JavaScript; separate JS modules for analysis display, acne controls, recommendations, and nutrition insights |
| 3D browser rendering | Three.js, GLTFLoader, OrbitControls; modules loaded from jsDelivr |
| API server | Python, FastAPI, Uvicorn, Pydantic, multipart upload handling |
| Image/numeric processing | Pillow, NumPy, OpenCV, SciPy, scikit-image |
| Deep learning | PyTorch and torchvision for the MobileNet classifier; Ultralytics YOLO for optional classification, detection, and standalone segmentation |
| Face landmarks and geometry | MediaPipe Tasks face landmarker; DECA with FLAME assets; trimesh and GLB/UV texture handling |
| Optional recommendation retrieval | sentence-transformers (`all-MiniLM-L6-v2` by default), NumPy, SQLite; Ollama is optional for local ingestion workflows |
| Optional data ingestion | PyMuPDF for PDF text extraction; OCR additionally needs the Tesseract executable and language data |
| Test tooling | Python `unittest` and Node.js built-in test runner in the existing tests |

The base dependencies are listed in `requirements.txt`; optional groups are in
`requirements-acne.txt`, `requirements-deca.txt`, `requirements-rag.txt`, and
`requirements-charaka-ingest.txt`. The DECA integration is documented for a
separate Python 3.13 environment on Apple Silicon/MPS. The README states that
CUDA and PyTorch3D are not used by that DECA setup. Runtime capabilities depend
on installed packages and authorized local model assets.

## 10. API surface

| Route | Role |
|---|---|
| `GET /health` | Reports primary and optional five-class classifier availability. |
| `GET /api/analyze/capabilities` | Reports classifier labels, stored evaluation summary, and model availability. |
| `POST /api/analyze` | Returns the eight-class ranked scores and, when loaded, five-class scores. |
| `GET /api/reconstruct-face/capabilities` | Reports DECA/FLAME and runtime readiness. |
| `POST /api/reconstruct-face` | Returns the photo-visible DECA/FLAME estimate, textured GLB, and projection metadata. |
| `GET /api/acne-detector/capabilities` | Reports compatibility/availability of the optional one-class detector. |
| `POST /api/acne-detections` | Returns detector boxes and optionally a photo-to-UV marker overlay. |
| `POST /api/hybrid-skin-maps` | Returns available Grad-CAM or explicitly experimental appearance candidates and optional UV maps. |
| `POST /api/face-landmarks` | Returns normalized face landmarks from MediaPipe. |
| `POST /api/skin-map` | Legacy heuristic image-space appearance analysis; not a 3D finding detector. |
| `GET/POST /api/treatment-recommendations` and `/api/treatment-recommendations/capabilities` | Optional retrieval of curator-reviewed, source-cited corpus material. |
| `POST /api/clinics/search` | Searches OpenStreetMap for dermatologists using coordinates or a locality. |
| `POST /api/photos/session` | Creates a random anonymous photo-session token when private storage is configured. |
| `GET/POST /api/photos` | Lists owner-scoped photos or uploads a validated image to private storage. |
| `GET/DELETE /api/photos/{photo_id}` | Retrieves or deletes an owner-scoped saved photo. |
| `POST/DELETE /api/photos/{photo_id}/training-consent` | Grants or withdraws optional model-development consent. |
| `POST /api/photos/{photo_id}/analysis` | Analyzes the stored original and persists results/model version on its record. |

Unavailable models are reported as unavailable rather than replaced by generic
weights or fabricated predictions.

## 11. Running the project

The documented local browser/API arrangement is:

1. Install the base Python requirements and any optional requirements for the
   models/features being used.
2. For the configured local DECA environment, start the API with
   `bash ./start_deca_api.sh --host 127.0.0.1 --port 8000`. The launcher uses
   the dedicated Python environment and verifies its required imports and
   Ninja executable. Do not start it through an unrelated system or Conda
   Python if DECA is required.
3. Serve the static frontend at `http://127.0.0.1:5500`, for example with
   `python3 -m http.server 5500 --bind 127.0.0.1` or VS Code Live Server.
   The frontend uses the local API on localhost by default. When frontend and
   API are hosted on the same origin, it uses that origin; for another API
   host, configure `?api=https://your-api-host`.
4. Configure backend-only Supabase credentials and run migrations for private
   photo storage. For the current schema-cache error, apply the newest
   forward migration in the Supabase SQL Editor.
5. Check `/health` and relevant `/api/.../capabilities` routes. A present
   checkpoint does not by itself prove runtime loading or model quality.

The exact API startup command, optional detector setup, and DECA asset setup
are maintained in [`README.md`](./README.md).

## 12. Known gaps and safe interpretation

- No clinically validated, multi-label skin-condition model is established.
- The active classifier has image-level folder supervision, no verified normal
  class, no independent clinical labels, and no spatial annotations.
- Scores are uncalibrated; high values are not disease probabilities, severity,
  or affected-skin percentages.
- The eight-class test metrics measure agreement with dataset folder labels
  only. They do not establish generalization to a clinical population.
- The five-class checkpoint's exact training provenance and independent
  evaluation are not documented sufficiently in this workspace.
- The acne detector has generic boxes, not subtype labels or masks. Dataset
  licensing limits use to the terms of the source.
- No expert-validated facial localization masks were found for pigmentation,
  redness, pores, wrinkles, or acne subtypes. Experimental candidates can be
  wrong.
- Hydration is not measured. The proposed Acne Volume Index (AVI) is returned
  unavailable unless all required validated 0–100 inputs exist; it is not a
  physical volume measure or validated clinical index.
- DECA's geometry is a single-view estimate; hidden surfaces, true physical
  depth, and accurate skin elevation are not measured.
- Dataset provenance, consent, and licensing must be confirmed before
  redistribution, retraining, or deployment. Check each dataset and model's
  terms individually.
- Nothing in the application replaces a dermatologist's assessment. The UI
  itself says results are informational and not a diagnosis.

## 13. Related project records

- [`README.md`](./README.md) — setup, detailed API documentation, model
  limitations, and licensing.
- [`PIGMENTATION_TRAINING.md`](./PIGMENTATION_TRAINING.md) — active
  eight-category training pipeline and score limits.
- [`DATASET_AUDIT.md`](./DATASET_AUDIT.md) — dataset and annotation audit,
  provenance/access findings, and suitability.
- [`HYBRID_SKIN_ANALYSIS.md`](./HYBRID_SKIN_ANALYSIS.md) — experimental
  appearance-candidate and spatial-map details.
