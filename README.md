# DermaVision

For a point-to-point description of the current UI, APIs, models, datasets,
3D workflow, tech stack, and limitations, see
[`PROJECT_OVERVIEW.md`](./PROJECT_OVERVIEW.md).

DermaVision has these experimental capabilities:

- A trained, single-label image classifier for the eight categories represented by the imported folders.
- A single-photo, photo-visible facial-surface estimate using DECA's pretrained FLAME model. MediaPipe landmarks align the crop; DECA's UV face-and-eye mask selects the anatomical region, while image projection and visibility checks limit the returned surface to the uploaded view. Tiny disconnected fragments are removed without discarding the separately modeled eye surfaces. The API projects source-photo pixels into the selected dense-mesh triangles' DECA UV coordinates and applies a narrow alpha feather to the exported UV boundary. Smooth vertex normals are computed on the shared FLAME topology and copied across UV seams; inconsistent winding is repaired without changing vertex-to-UV correspondence. There is no 2D support plane: the viewer renders only the reconstructed mesh, avoiding a detached duplicate of the photograph during orbit. Native eye, nostril, and mouth openings are not synthetically capped. The viewer now uses a dark, neutral scene background for the reconstructed surface so these openings do not read as white texture artifacts; they remain limitations of the single-view mesh, not measured anatomy. Unused UV atlas pixels are blank rather than filled with generated skin texture.
- Approximate acne marker projections from the trained generic acne box detector. No validated facial localization model exists for pigmentation, redness, pores, or wrinkles. The hybrid map endpoint may return gated Grad-CAM attention or explicitly experimental image-cue candidates for these categories; they are not validated findings, segmentations, or severity measurements.

The API keeps acne detections and their face-view markers independent of AVI.
Its `avi` field represents the proposed experimental metric
`AVI = 0.35R + 0.20L + 0.20S + 0.15(100 - H) + 0.10P`, where redness (R),
lesion density (L), surface roughness (S), hydration (H), and pigmentation (P)
must each be reliable measurements on the same 0-100 scale. No existing model
provides all five measurements on verified scales: the acne detector returns
boxes, image classifiers return uncalibrated category scores, appearance maps
are experimental image cues, and hydration is not measured. Accordingly the
API returns AVI as unavailable and does not substitute detector counts or
classification scores. If valid measurements are later supplied, the formula
validates each value and returns a bounded 0-100 experimental index. It is not
a physical volume measurement or a clinically validated diagnostic.

The surface geometry is a single-view parametric estimate: DECA predicts FLAME identity, expression, pose, and learned detail from image appearance. It is not measured skin topography, physical acne depth, calibrated scale, or genuine multi-view reconstruction. Orbit remains constrained to a front-facing range because unseen rear views are not observed geometry. The eight-category and five-category classifiers return image-level scores only. No expert-validated facial pixel labels or validated spatial models are available for pigmentation, redness, pores, wrinkles, or inflammatory-acne localization. The hybrid map endpoint can return approximate Grad-CAM attention or experimental appearance candidates when its checks pass, but these are not validated detections or segmentations and may be unavailable for an image. Only actual boxes from the trained single-class acne detector produce approximate acne markers; if the detector is unavailable or returns no boxes, no markers are shown.

Both image classifiers are single-label classifiers. The eight-category model
uses a softmax trained with a one-category-per-image objective; its output
scores are mutually exclusive, uncalibrated probabilities over folder labels.
They do not indicate independent feature presence, severity, or affected-skin
area. The `/api/analyze` response marks these semantics explicitly and names
the highest-scoring category separately. The five-category classifier has the
same mutually exclusive score interpretation; its original training recipe
and an independently labelled held-out evaluation are not available in this
project. The eight-category checkpoint's saved held-out folder-label report is
an internal dataset result, not an external or clinical accuracy estimate.

The viewer keeps the original photo texture as its base material and uses a
separate cached material for solid inspection. Resize re-fits the camera
without discarding the orbit direction or zoom ratio. DECA's learned displacement contributes to the
inferred face mesh, but no separately validated skin-height field or reference
surface is returned, so relative-elevation display stays unavailable.

The optional YOLO11n acne detector uses the project-local
`runs/acne/acne04-640-fullframe-nomosaic-cleanval/weights/best.pt` checkpoint
when it exists and `ACNE_MODEL_PATH` is unset. Set `ACNE_MODEL_PATH` to
override it, or set the value to an empty string to disable detection. Its
required single class is `0: acne_lesion`; generic YOLO weights are never
treated as an acne detector. The frontend submits the same uploaded portrait
and DECA source-photo-to-UV
projection, then renders detector-derived marker pixels as a separate UV
alpha-map child mesh. The photo texture remains the base material and the
marker overlay is independently toggleable. Locations are approximate
single-view projections; they do not encode lesion depth or hidden anatomy.

Neither feature is a medical device or a diagnosis. A single photograph cannot reveal hidden surfaces or calibrated physical depth. DECA and its pretrained model are restricted to permitted non-commercial scientific research, education, or artistic use. Commercial use and making the model or service available to third parties require prior written permission or a separate license. FLAME assets have separate registration and license terms. Do not deploy DECA as a public or commercial service without written authorization. The application never substitutes a generated sphere, landmark surface, or generic face when the model is unavailable.

## Dataset audit and limits

`dataset copy/` contains 4,233 images in eight category folders: `Redness`, `dark spots`, `inflammatory acne`, `non inflammatory acne black heads`, `non inflammatory acne white heads`, `pigmentation`, `pores`, and `wrinkles`. Folder membership supplies the image-level category label. There are no bounding boxes or segmentation masks. The pigmentation `_classes.csv` has 97 positive-only rows, 49 of whose filenames are absent; it is not used for training.

The trained task is one category per image. The data does not provide normal examples or multi-label condition-presence labels, so classifier scores are uncalibrated folder-category scores, not confirmed findings or percentages of affected skin. This imported classifier dataset is not a source of lesion boxes. Hydration and clinical severity are not measured.

### Optional redness binary classifier

`train_redness_classifier.py` transfers the feature extractor from
`models/skin_categories.pt` and reuses its `SkinCategoryNet` architecture and
112-pixel preprocessing. It creates deterministic 70/15/15 train/validation/
test splits while grouping exact duplicates, filename variants, and perceptual
near-duplicates. It saves a separate checkpoint to
`models/redness_classifier.pt` and validation metrics/confusion matrix to
`models/redness_classifier.report.json`; it does not change the production API
or the existing eight-category checkpoint.

The current category folders do **not** confirm that redness is absent from
images in other folders. Therefore, the training script requires a separate
manually reviewed negative-image directory and will not use the other category
folders as negatives. Copy individually reviewed negative images into
`data/redness-binary/confirmed_non_redness`, then run:

```bash
.venv/bin/python train_redness_classifier.py \
  --negative-dir data/redness-binary/confirmed_non_redness \
  --output models/redness_classifier.pt
```

The script uses MPS when available, batch size 16, transfer learning, seeded
augmentation, and early stopping. `--dry-run` checks the input and grouped
split without training. The held-out test split is reserved and is not used to
select the checkpoint or report training-time metrics.

## Optional acne detector and training

If `ACNE_MODEL_PATH` is unset and the project-local checkpoint
`runs/acne/acne04-640-fullframe-nomosaic-cleanval/weights/best.pt` exists, the
API uses it. Set `ACNE_MODEL_PATH` to override that choice, or set it to an
empty string to disable detection. On API startup a checkpoint must load
through Ultralytics and expose exactly one class with ID 0 named
`acne_lesion`. Missing weights, dependencies, load failures, and generic or
mismatched class names leave detection unavailable. The class-name check is a
compatibility guard, **not** verification of model training quality.
`GET /api/acne-detector/capabilities` reports the state. With a compatible
checkpoint, `POST /api/acne-detections` accepts the EXIF-oriented uploaded
image and a confidence threshold and returns actual model-produced source
pixel boxes, normalized boxes, and confidences. When the `projection`
multipart field from `/api/reconstruct-face` is also supplied, the endpoint
rasterizes small hotspots at the returned box centers in source-image pixel
space, then projects that image map through the same photo-visible DECA
triangles into UV space. The textured mesh carries that UV overlay through
rotation and zoom. The viewer confidence slider reruns the detector; its
validation-selected starting threshold is 0.15 (the best-F1 point on the
saved clean-validation curve is 0.147), and its range is 0.05–0.90. High
thresholds can suppress all boxes; lowering the threshold can increase false
positives and does not guarantee more accurate detections. Boxes that cannot be projected onto
photo-visible triangles produce no markers. Empty detector results produce an
explicit no-detections state, not sample marks. A checkpoint name alone does
not establish model quality.

Validated localization support is limited to acne boxes. The five-class YOLO classifier
(`inflammatory_acne`, `pigmentation`, `pores`, `redness`, `wrinkles`) and the
eight-folder `SkinCategoryNet` are image-level classifiers, not detectors.
There are no trained localization models for pigmentation, pores, redness, or
wrinkles in this project. The experimental image-cue maps use local colour and
morphological texture contrasts; they are not trained detectors, cannot
reliably separate pigmentation from dark spots, and are not clinically
validated. MediaPipe landmarks locate facial keypoints for alignment; DECA
returns facial geometry and photo-to-UV correspondence, not measured skin
elevation or skin findings. Hydration is not measured.

Experimental wrinkle-like line candidates are restricted to eligible skin
outside landmark-derived brow and eye contours, dilated 3% laterally and 9%
vertically relative to estimated face width. Some outer-eye skin remains
eligible; the lip contour has a 7% margin, and missing landmarks withhold the
wrinkle map. This does not validate wrinkle detection or distinguish natural
folds, makeup, and other texture.

The preparation workflow reads the Hugging Face dataset
[Layered-Labs/ACNE04](https://huggingface.co/datasets/Layered-Labs/ACNE04).
It converts the provided `lesion_boxes` pixel bounds to YOLO normalized
center/size labels using each decoded image's actual dimensions. Missing or
invalid images, malformed/out-of-bounds boxes, parallel-list/count
mismatches are errors. Empty box lists are retained as negative examples; no labels are inferred from
image-level severity data. The card describes these as pixel coordinates and
identifies the source annotations as Pascal VOC, but does not specify
zero-based versus one-based or inclusive versus exclusive endpoints. The
converter applies the direct documented min/max formula
`center_x=(xmin+xmax)/(2*width)`, `width=(xmax-xmin)/width` (and likewise for
y), without an unverified one-pixel offset.

The canonical `split` (fold 0) is preserved: it has 1,165 source training
images and 292 test images. The test images and annotations stay in test;
exact decoded-image duplicates found on the training side are excluded from
training and counted in `acne_dataset_metadata.json`. Remaining unique
training images are deterministically divided into train and validation
(default 80/20, seed 42). Other cross-validation folds are not combined
because their test memberships overlap. The resulting YAML maps only class ID
0 to `acne_lesion`. Existing local image/YOLO-label preparation remains
supported:

```bash
python prepare_acne_dataset.py \
  --dataset Layered-Labs/ACNE04 \
  --output data/acne04-yolo \
  --validation-fraction 0.2 --seed 42
```

Preparation streams and materializes the dataset locally, writes
`acne_dataset.yaml`, and reports image/box counts. Before training, validate
the prepared files and inspect the generated box previews:

```bash
python prepare_acne_dataset.py \
  --validate data/acne04-yolo \
  --preview-count 5
```

This validation is local and does not contact Hugging Face. It checks image
and label pairs, normalized boxes, class mapping, and split leakage, then
writes up to five annotated previews per split under `data/acne04-yolo/previews/`.
For an existing local YOLO dataset, use:

```bash
python prepare_acne_dataset.py \
  --images /path/to/images \
  --labels /path/to/yolo_labels \
  --output data/acne04-yolo
```

Install the optional YOLO classifier/detector dependency:

```bash
python -m pip install -r requirements-acne.txt
```

The API process uses the DECA Python 3.13 environment, so install Ultralytics
there as well to enable the five-category classifier or a trained acne
detector:

```bash
~/.cache/dermavision/deca-venv/bin/python -m pip install "ultralytics>=8.3,<9"
```

ACNE04's dataset card reports a 1,129,317,681-byte (~1.05 GiB) dataset
artifact. Extracted/staged images, the Hugging Face cache, and training outputs
add variable storage; budget at least 5 GiB free for preparation and training.
The dataset is licensed for **academic/research use only**; it is not licensed
for commercial use or clinical deployment. See the
[dataset card and source license](https://huggingface.co/datasets/Layered-Labs/ACNE04)
before downloading or using it.

Train with memory-conscious defaults for an M1 Mac with 8 GB RAM (512-pixel
images, batch size 2, no RAM dataset cache, zero data-loader workers, MPS when
available). Training uses train/validation only; after training, the selected
checkpoint is evaluated on the untouched test split:

```bash
python train_acne_detector.py \
  --data data/acne04-yolo/acne_dataset.yaml \
  --epochs 50 --imgsz 512 --batch 2
```

The generic `yolo11n.pt` initialization is used **only as a training starting
point** and is never used for acne inference. The output is normally
`runs/acne/yolo11n-acne04/weights/best.pt` (YOLO adds a suffix if that run name
already exists). The training script verifies that the saved checkpoint has
the loader's exact `{0: "acne_lesion"}` class mapping and prints its actual
path. Review validation metrics, held-out test metrics, and qualitative
predictions before optionally overriding the local default via
`ACNE_MODEL_PATH` and restarting the API. Keep ACNE04 data and trained weights
local and respect their licenses.
Held-out performance is research evaluation, not clinical validation.

## Active image classifier

`/api/analyze` uses `runs/pigmentation_training/best.pt`, a MobileNetV3-Small
classifier with the exact eight-category mapping stored in its checkpoint.
Inference uses EXIF-oriented RGB images, `Resize(256)`, `CenterCrop(224)`, and
ImageNet normalization, matching validation and test preprocessing. To train
the pipeline and write the active checkpoint, run:

```bash
python train_pigmentation_pipeline.py --output-dir runs/pigmentation_training_retrained
```

The trainer does not overwrite existing run artifacts. Review the new run's
held-out metrics before promoting its checkpoint to the configured active path.
The current checkpoint was selected at epoch 7 and evaluated on its 606-image
held-out folder-label test split: accuracy 83.0%, macro F1 0.817. The report
includes per-class metrics and a confusion matrix. These are dataset-label
metrics, not independently confirmed clinical accuracy. In particular,
`dark spots` and `pigmentation` remain difficult to distinguish.

`train_skin_classifier.py` still produces the older `models/skin_categories.pt`
baseline for comparison, but that checkpoint is not loaded by `/api/analyze`.
Its prior held-out score was 52.6% accuracy and 0.487 macro F1 on a different
split; do not compare those figures as a controlled same-split benchmark.

### External classifier evaluation

`evaluate_skin_classifier.py` evaluates the active checkpoint without training
or changing model files. Use a separate folder containing at least 25 distinct
images and a CSV manifest with these columns:

```text
filename,source,rights_basis,rights_reference,rights_verified,Redness,dark spots,inflammatory acne,non inflammatory acne black heads,non inflammatory acne white heads,pigmentation,pores,wrinkles
```

Each category label must be `1`, `0`, or `unknown`; unknown labels are omitted
from that category's metrics. The optional columns `skin_tone_group`, `lighting`,
`view_angle`, and `image_quality` provide human-recorded diversity counts in the
report. The evaluator does not infer skin tone or other diversity attributes.

Before setting `rights_verified` to `true`, a reviewer must check the actual
license or consent terms and confirm they permit face-image classifier
evaluation. `source`, `rights_basis`, and `rights_reference` record that review.
The script checks that these fields are present, but cannot independently
verify a license or consent. Do not include images without documented permission.

The image folder must be separate from `dataset copy/`. The evaluator refuses
content-hash and perceptual near-duplicate matches against the recorded
train/validation/test images, and refuses duplicates within the evaluation set.
It records decode, face-detection, and inference success separately from
classification metrics. Per-class metrics use the single-label model's top-1
class as predicted presence; only explicit `0`/`1` labels count. The
multiclass confusion matrix uses only fully labeled rows with exactly one
positive class. The report indicates whether at least 25 images were processed
successfully and whether diversity metadata is complete. It does not establish
clinical accuracy or treat model scores as skin coverage.

No externally sourced, consented, rights-verified, independently labeled
25-image evaluation set is currently available in this project, so this command
has not been run on a qualifying dataset. Tests use synthetic fixtures only.
When such a set is available, run:

```bash
python evaluate_skin_classifier.py \
  --images /path/to/authorized-face-images \
  --manifest /path/to/evaluation-manifest.csv \
  --output /path/to/classifier-evaluation.json
```

## Private photo storage

Newly selected portraits are analyzed from the browser's selected file and are
not uploaded to private photo storage or saved as photo records. The Saved
photos area only manages copies created by earlier versions of the app.
Existing model-development consent can be withdrawn there. Only photos with
that opt-in and an independently verified label can enter a training export;
predictions are never used as labels. The private-storage API and Supabase
migrations below are retained for managing those existing records, but are not
required for new photo analysis.
The Supabase bucket is private; the frontend receives neither the Supabase URL
credentials nor a service-role key. Anonymous browser sessions get a random
session token, kept in tab-scoped `sessionStorage`; the server stores only its
SHA-256 owner hash with each photo. Anyone who clears that browser session loses
access to those photos, so retrieve or delete saved photos before clearing site
data. JPG, PNG, and WEBP uploads are limited to 15 MB.

To manage existing saved photos, create a Supabase project and run these
migrations in timestamp order:
   [`supabase/migrations/20261022000000_dermavision_private_photos.sql`](./supabase/migrations/20261022000000_dermavision_private_photos.sql)
   [`supabase/migrations/20261029000000_photo_analysis_and_training.sql`](./supabase/migrations/20261029000000_photo_analysis_and_training.sql),
   [`supabase/migrations/20261029010000_optional_photo_storage_consent.sql`](./supabase/migrations/20261029010000_optional_photo_storage_consent.sql),
   and [`supabase/migrations/20261030000000_reconcile_private_photo_storage.sql`](./supabase/migrations/20261030000000_reconcile_private_photo_storage.sql)
   and [`supabase/migrations/20261110000000_restore_private_photo_storage.sql`](./supabase/migrations/20261110000000_restore_private_photo_storage.sql)
   and [`supabase/migrations/20261110200000_repair_photo_metadata_insert.sql`](./supabase/migrations/20261110200000_repair_photo_metadata_insert.sql)
   and [`supabase/migrations/20261111000000_repair_photo_training_consent_column.sql`](./supabase/migrations/20261111000000_repair_photo_training_consent_column.sql)
   in timestamp order in the Supabase SQL Editor. The first creates the private
   bucket and deny-by-default photo table. The second adds analysis metadata and
   service-role-only tables for verified training labels and model releases.
   The third makes the legacy photo-consent timestamp nullable and sets the
   private bucket's upload limit to 15 MB. The fourth reconciles the bucket,
   table constraints, nullable consent field, and service-role permissions with
   the current backend. The fifth is a forward repair for existing deployments:
   it restores the analysis and optional training-consent columns, keeps storage
   private, removes the legacy consent `NOT NULL` blocker, and grants the
   backend service role the required access without changing existing photos.
   For an existing project whose bucket and table already exist, apply only this
   newest forward migration rather than replaying previously applied migrations.
   The fifth migration verifies the existing required column types and ID/path
   uniqueness, adds missing optional analysis and training-consent columns,
   makes the legacy storage-consent timestamp nullable, and reloads the
   PostgREST schema cache without modifying existing photo or analysis rows or
   Storage objects. The newest migration also adds the nullable
   `training_consent_at` column if missing and explicitly reloads the PostgREST
   schema cache. If photo uploads report that PostgREST cannot find this
   column, run that newest forward migration in the Supabase SQL Editor; it
   does not change existing photo data.
2. Create backend-only `.env` from `.env.example` and set
   `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` from Supabase project
   settings. The API loads `.env` relative to `photo_storage.py`, independent
   of its working directory. Keep the service-role key out of frontend code,
   logs, and version control:

```bash
cp .env.example .env
# edit .env with your private Supabase settings
chmod 600 .env
```

3. Install the photo API dependencies in both the default and DECA runtimes:

```bash
python -m pip install -r requirements.txt
~/.cache/dermavision/deca-venv/bin/python -m pip install httpx python-dotenv
```

4. Start the API; it loads the backend `.env` automatically:

```bash
bash ./start_deca_api.sh --host 127.0.0.1 --port 8000
```

5. In another terminal, serve the existing frontend and open it:

```bash
python3 -m http.server 5500 --bind 127.0.0.1
```

Open <http://127.0.0.1:5500>. New photo analysis and Face View do not require
Supabase photo storage; selected portraits are sent to the configured analysis
API and are not saved as private photo copies.

The separate model-development opt-in is not implied by photo-storage
consent. Only images with that opt-in can receive a manually verified label
through the backend dataset tooling; model predictions are never labels.
`training_dataset.py` exports only those consented, labeled images to a new,
versioned local dataset folder. Labels require an independent reviewer and
verification reference; the model's own predictions cannot be submitted as
labels. For each dataset version:

```bash
.venv/bin/python training_dataset.py add-label \
  --photo-id <photo-uuid> --dataset-version <version> \
  --label "Redness" --verified-by <reviewer-id> \
  --verification-reference <review-record>
.venv/bin/python training_dataset.py export --dataset-version <version>
.venv/bin/python train_pigmentation_pipeline.py \
  --dataset-root "runs/optin_training_datasets/<version>" \
  --output-dir "runs/optin_training_runs/<version>"
```

The existing trainer runs as a controlled batch, groups photos from one
browser session into the same split, and evaluates on a held-out test split.
It writes a new candidate and does not replace the active checkpoint. Promotion
is explicit and separately evaluates both checkpoints on the same independent,
rights-attested set of at least 25 successfully processed images:

```bash
.venv/bin/python promote_feature_model.py \
  --dataset-version <version> \
  --candidate-checkpoint "runs/optin_training_runs/<version>/best.pt" \
  --candidate-training-manifest "runs/optin_training_runs/<version>/manifest.csv" \
  --images /path/to/independent-held-out-images \
  --manifest /path/to/rights-verified-evaluation.csv \
  --promote
```

Promotion is refused unless class mappings match, candidate strict accuracy is
at least the active model's, every class has held-out support, and no
per-class F1 regresses by more than 0.02. Evaluation failures or fewer than 25
successful images block promotion. Prior checkpoints are retained for
rollback; restart the backend after a successful promotion. These are
engineering release checks, not clinical validation.

Deleting a saved photo removes its private Storage object and database row;
verified labels cascade with that row. The delete endpoint also revokes and
removes the generated local dataset and training-run directories containing
that photo, and rolls back an active model release from that dataset when a
retained checkpoint backup is available. If a rollback occurred, restart the
backend to load the previous checkpoint. A model cannot be guaranteed to
“unlearn” a photo retroactively; keep the consent, withdrawal, and release
retirement process aligned with applicable policy.

Run storage and existing API tests with:

```bash
.venv/bin/python -m unittest tests.test_photo_storage tests.test_hybrid_api -v
```

After applying the latest Supabase migration, run the opt-in live Storage and
metadata round-trip and cleanup tests against the configured project:

```bash
DERMAVISION_RUN_SUPABASE_INTEGRATION_TESTS=1 \
  .venv/bin/python -m unittest discover -s tests -p 'test_supabase_photo_integration.py' -v
```

These tests upload a synthetic image and delete the test photo afterward.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The DECA inference runtime is isolated from the default application environment.
The configured Apple-Silicon DECA port uses Python 3.13 and PyTorch 2.10. The
existing environment at `~/.cache/dermavision/deca-venv` is used as-is by the
launcher; do not recreate it. Only if that environment is absent, create it
with the Python version required by the DECA port and install dependencies:

```bash
python3.13 -m venv ~/.cache/dermavision/deca-venv
~/.cache/dermavision/deca-venv/bin/python -m pip install -r requirements-deca.txt
```

For an already-created environment, verify its interpreter and installed
packages without changing them:

```bash
~/.cache/dermavision/deca-venv/bin/python -V
~/.cache/dermavision/deca-venv/bin/python -m pip check
```

On Apple Silicon, DECA automatically uses MPS when available; set
`DERMAVISION_DECA_DEVICE=cpu` to force CPU inference. Linux deployments should
use CPU unless their runtime has a separately verified supported accelerator.
Inference is serialized to one image at a time to limit memory use.

Start the API and static frontend in separate terminals:

```bash
bash ./start_deca_api.sh --host 127.0.0.1 --port 8000
python3 -m http.server 5500 --bind 127.0.0.1
```

The API launcher pins Uvicorn to the absolute interpreter at
`~/.cache/dermavision/deca-venv/bin/python`, places that environment first on
`PATH` for Ninja and child processes, verifies imports and the Ninja executable
from that same environment, then starts Uvicorn. The VS Code task
**DermaVision: Start DECA API** invokes this launcher. Do not start the API with
a system `python`, Conda Python, or another environment's Uvicorn; those
processes cannot use the DECA environment's dependencies. If the capability
response reports `/opt/anaconda3/bin/python`, the running API process was
started outside the dedicated DECA launcher; stop that API and start it again
with the VS Code task or the launcher command above. Installing DECA packages
into Anaconda will not fix the environment mismatch.

Run real DECA endpoint verification with a portrait you are authorized to use:

```bash
DERMAVISION_DECA_TEST_IMAGE="/path/to/authorized-portrait.jpg" \
  ~/.cache/dermavision/deca-venv/bin/python -m unittest discover \
  -s tests -p 'test_deca_integration.py' -v
```

After training and reviewing the checkpoint, configure the detector in the API
environment before starting Uvicorn:

```bash
ACNE_MODEL_PATH="$PWD/runs/acne/yolo11n-acne04/weights/best.pt" \
  bash ./start_deca_api.sh --host 127.0.0.1 --port 8000
```

Use the actual checkpoint path printed by training if Ultralytics has
incremented the run name.

Open <http://127.0.0.1:5500>. Three.js is loaded in the browser from jsDelivr, so the browser needs network access for the viewer. On localhost, the frontend connects to `http://127.0.0.1:8000` for classification, face reconstruction, and skin maps. When hosted with the API on the same origin, it uses that origin automatically. If the API is hosted elsewhere, set it with `?api=https://your-api-host`; this setting is shared by all frontend requests.

## API

### Treatment guidance

The Treatment panel provides concern-specific general skincare suggestions
for acne, pigmentation/dark spots, redness, wrinkles, and pores. Each suggestion
links to an American Academy of Dermatology reference. Advice is gentle and
compatible with warm or humid routines; it is not a diagnosis, personalized
medical advice, or a claim that traditional ingredients are proven treatments.
No traditional remedy or ingredient is presented as a proven treatment.

The panel uses the actual five-class YOLO output names to select a concern.
The displayed category scores are uncalibrated single-label folder-category
outputs; they are not clinical probabilities, diagnosis, severity, or skin
coverage. Low or invalid scores do not force an automatic concern selection.

- `GET /health` — skin classifier availability.
- `GET /api/analyze/capabilities` — trained category labels, stored evaluation summary, and optional five-category model availability.
- `POST /api/analyze` — JSON `{ "image": "<base64>", "mediaType": "image/jpeg" }`; returns ranked eight-folder categories and, when the configured YOLO classification checkpoint is available, image-level scores for `inflammatory_acne`, `pigmentation`, `pores`, `redness`, and `wrinkles`.
- The older `GET/POST /api/treatment-recommendations` endpoints remain available for the separate curator-reviewed corpus.

To run the focused Treatment guidance and score formatting checks:

```bash
python3 -m unittest tests.test_recommendation_rag tests.test_skin_five_classifier -v
node --test tests/test_recommendation_panel.js
node --test tests/test_model_confidence.js
```

Open `http://127.0.0.1:5500` and run an image analysis. The Treatment panel
selects the highest valid five-class score when it is at least 0.40; the concern
buttons remain available for manual selection.

- `GET /api/reconstruct-face/capabilities` — reports whether DECA source, pretrained checkpoint (`deca_model.tar`), FLAME/UV assets, and runtime dependencies are configured.
- `POST /api/reconstruct-face` — multipart portrait; returns a GLB containing photo-visible triangles within DECA's UV-defined face-and-eye region from the dense DECA/FLAME estimate. The UV atlas is baked from input-photo pixels on those triangles. The response identifies the geometry as a single-view parametric estimate and includes mesh-validation diagnostics. Returns HTTP 503 with setup instructions when model assets are not configured.
- `GET /api/acne-detector/capabilities` — reports whether the configured/default local Ultralytics weights load with exactly the planned class mapping.
- `POST /api/acne-detections` — multipart image plus optional confidence and reconstruction `projection` fields; with compatible trained weights, returns model-produced boxes in EXIF-oriented source-image pixel and normalized coordinates, and (when requested) a UV texture derived from those boxes. The `avi` response is the proposed weighted index; it is unavailable until all five reliable 0-100 inputs exist. Detector boxes are not used as an index input. The endpoint returns HTTP 503 when no compatible checkpoint is configured.
- `POST /api/hybrid-skin-maps` — multipart image plus the exact `projection` returned by `/api/reconstruct-face`; returns sparse, experimental redness, pigmentation, pore-like texture, and wrinkle-like texture candidate maps when image-evidence, face-skin-mask, and matching DECA projection checks pass. Maps are not validated segmentations or diagnoses, and classification scores are not used as spatial severity. Unsupported, diffuse, invalid, or misaligned maps remain explicitly unavailable. The existing acne route and DECA/FLAME reconstruction are unchanged.
- `POST /api/face-landmarks` — multipart portrait; returns normalized landmarks from the bundled local MediaPipe task model.
- `POST /api/skin-map` — legacy heuristic image-appearance analysis; not used by the 3D viewer. It does not return UV-projected layers, and rejects a `projection` field so heuristic signals cannot be mistaken for model-backed 3D findings. It does not use classifier scores.

The eight-category and five-category classifiers are image-level only and cannot identify pixel locations. `/api/skin-map` remains a legacy heuristic response and its maps are not rendered by the 3D viewer. The hybrid route renders separately toggleable, feature-colored experimental appearance candidates using the existing face landmarks and matching photo-to-UV correspondences; color, lighting, makeup, texture, and image quality can produce misleading responses. These candidates are not validated localizations, disease findings, or severity measurements. Hydration is not measured. Reliable condition localization requires representative expert-reviewed box or mask annotations, appropriate negative/normal examples, person-separated train/validation/test splits, and separate evaluation.

## DECA setup and license

The sole 3D reconstruction engine is the [DECA Apple-Silicon port](https://github.com/ghif/DECA_pt-apple), checked out at revision `7a3dde2c7a1a9b58b6ada8836021f5cc632d49e1`. Its README specifies Python 3.13, PyTorch 2.10+, MPS on Apple Silicon, and a CPU C++ standard rasterizer; the inference requirements are in `requirements-deca.txt`. NVIDIA CUDA and PyTorch3D are not used.

DECA model files are not checked into this repository. Follow the fork's documented `fetch_data.sh` instructions and obtain the DECA checkpoint and FLAME 2020 model only from their authorized sources. FLAME requires registration and acceptance of its own license. Do not automate around that access step, redistribute either model, or commit model weights. The default source/data locations are `~/.cache/dermavision/DECA_pt-apple` and its `data/` directory; configure `DERMAVISION_DECA_ROOT` and `DERMAVISION_DECA_DATA` when using other local locations. `GET /api/reconstruct-face/capabilities` reports the exact missing file or dependency. The pretrained DECA model and source are licensed for permitted non-commercial research, education, or artistic projects; third-party access or commercial deployment requires prior written permission or a separate license. This repository therefore documents a local-only setup, not a public inference deployment.

MediaPipe landmarks guide the crop passed to DECA; they do not generate or replace 3D geometry. DECA estimates FLAME identity, expression, pose, and learned detail from one image; its native dense mesh is not a measurement of skin depth. The API uses DECA's own UV face-and-eye mask to define the exported anatomy, then retains only photo-visible, in-frame triangles and bakes source RGB pixels into their matching UV coordinates. Acne boxes are returned in the EXIF-oriented uploaded-image coordinate system; the same original-image-to-DECA crop transform is inverted to produce normalized photo coordinates for the visible-mesh projection. The marker texture is then rasterized over those source-image coordinates and baked only across the corresponding visible UV triangles, so markers remain attached to the textured surface during orbit and zoom. Tiny disconnected mesh fragments are excluded, while the much larger eye surfaces remain. The face region is model-defined and the visible texture image-derived. Uncovered atlas space is unused; unseen surfaces are not presented as observed geometry. The viewer does not synthesize caps across native eye, nostril, or mouth openings. Mesh checks report finite geometry/UV data, index bounds, degenerate triangles, topology boundaries, and texture dimensions; the GLB also contains smooth vertex normals with winding repaired while keeping UV correspondence. The classifiers' image-level scores are never used to infer coordinates. No trained localization exists for non-acne categories; DECA does not reconstruct microscopic lesion elevation. These outputs are not clinical diagnosis, severity, hydration, or calibrated depth.
