# Skin-finding dataset audit

## Finding

The linked resources add two sources of segmentation masks, but neither
currently supplies a verified, appropriately licensed face-image/mask set for
the requested feature classes:

- The erythema paper reports 100 clinician-masked images, but the paper does
  not link a downloadable image/mask package. It used DermNet images, whose
  individual image reuse rights are separate from the paper's CC BY 4.0
  license.
- ISIC 2016 directly publishes 900 paired dermoscopic images and binary lesion
  masks. Those masks mean "inside this dermoscopic lesion", not erythema,
  hyperpigmentation, acne, comedones, or pores. The image licenses are
  contributor-specific in general, but the official ISIC API confirms that
  all 900 images in its 2016 training collection are CC0. ISIC's Terms of Use
  separately license Archive annotations CC0.

DermSynth3D is GPLv3-licensed generation code, not a ready-to-use licensed
feature dataset. It requires separately licensed source images, annotations,
and 3D assets. Local class-folder and SkinCon labels remain image-level; local
ACNE04 labels are generic bounding boxes. A filename search found no local
files explicitly named as masks, segmentation maps, or polygons. No suitable,
verified feature-mask pairs are currently present locally.

## Dataset evidence

| Dataset | Access, source, size and terms | Annotations inspected and mapping | Suitability |
|---|---|---|---|
| [SkinCon](https://skincon-dataset.github.io/) on [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) | SkinCon publishes its annotation CSV directly (516,217 bytes); no separate license for that annotation file was identified on its project page. It describes 3,230 usable Fitzpatrick17k images; its CSV has 3,690 rows, 460 marked “Do not consider this image.” Fitzpatrick17k covers 16,577 clinical images and provides source URLs in its CSV; its maintainers say some links are broken and offer an access request form for the images. The Fitzpatrick17k repository states CC BY-NC-SA 3.0 for its work, but the underlying images come from DermaAmin and Atlas Dermatologico and may have separate rights. No aggregate image archive size was published on the inspected pages. | The actual SkinCon CSV has `ImageID` plus 48 binary clinical-concept columns, not boxes, polygons, or masks. In the 3,230 non-excluded rows, positive counts are `Erythema`: 2,139; `Brown(Hyperpigmentation)`: 760; `Comedo`: 24. Erythema is a clinical redness proxy; brown hyperpigmentation is not every kind of pigmentation; comedo does not distinguish open/black from closed/white comedones. No pore concept was found. | Could support carefully scoped image-level concept classification if image-level labels and rights are verified for the actual images. It cannot train segmentation, instance detection, or localize any finding. The very small comedo count is insufficient for a robust subtype classifier. |
| [SkinCon](https://skincon-dataset.github.io/) on [DDI](https://ddi-dataset.github.io/) | Annotation CSV is directly downloadable (74,711 bytes); the official page describes 656 images from 570 patients. The CSV has 656 rows, of which 20 are marked “Do not consider this image.” The image download requires individual registration. Stanford's Research Use Agreement permits use without charge for personal, non-commercial research only, prohibits redistribution and derivative works, and requires individual users to register. The image archive size is not stated on the inspected page. | Same 48 binary image-level concepts; no spatial annotations. In the CSV, target positives are `Erythema`: 235; `Brown(Hyperpigmentation)`: 363; `Comedo`: 3. The same concept-mapping limits as above apply. | Not a safe training source for this project without written permission that specifically covers the intended training/derivative model use. Not suitable for segmentation or localization. |
| Existing local `dataset copy/` | 4,233 readable images occupy about 260 MB across eight class-named folders. No dataset license, source manifest, or complete annotation specification was found in the inspected directory. | Folder membership is image-level only. The only annotation-like file found is `pigmentation/_classes.csv`: positive `Pigmentation` rows, without spatial coordinates; 49 referenced filenames were not found locally. Reviewed sample images from the redness, pigmentation, pore, blackhead, and whitehead folders; they show skin photographs/crops, but provide no verifiable pixel regions or lesion boundaries. A folder's other classes must not be presumed confirmed negatives. | Potential image-level data only, and provenance/licensing must be established before reuse. Not suitable for segmentation, detection, or model-grounded 3D markers. |
| Existing local `data/skin-five/` | 3,022 images arranged into train/validation/test directories and five category folders (inflammatory acne, pigmentation, pores, redness, wrinkles). Images have varied dimensions (measured range 150 x 149 to 6,900 x 5,312); no separate mask/polygon files were found. No source/license manifest was found in the directory. | Directory membership is a whole-image category label. No spatial annotations. Facial coverage varies and is not documented by metadata. | Image-level classifier data only. It cannot supervise feature masks or provide localized overlay coordinates; establish provenance/license before further use. |
| Existing local [ACNE04 prepared dataset](./data/acne04-yolo/acne_dataset.yaml) | The prepared dataset occupies about 2.4 GiB locally. Metadata records 1,457 source images and 18,983 boxes: train 922 images/12,022 boxes, validation 231/3,073, test 292/3,756. The source [ACNE04 project](https://github.com/xpwu95/LDL) states that the dataset is free for academic use; other purposes require contacting the authors. | YOLO format, one generic `acne_lesion` bounding-box class. These are instance boxes, not masks/polygons, and do not label whiteheads separately from blackheads. The prepared metadata records 12 train images/132 boxes excluded as train duplicates of test. | Suitable for generic acne-lesion detection in academic research, not subtype detection or segmentation. Keep the existing test split held out. |
| [ACNE04-v2 annotations](https://github.com/AIpourlapeau/acne04v2) | The repository describes annotations for 1,204 ACNE04 images and 32,443 lesions. No license/permission terms for the new annotation file were identified in the inspected repository. The underlying ACNE04 images retain their academic-use-only restriction. | COCO-inspired JSON with image IDs, dimensions, and lesion center coordinates plus radius. This is a point/radius annotation, not a mask or polygon, and does not identify blackhead/whitehead subtypes. The repository includes example visualizations, but its annotations cannot be presumed licensed for use. | Do not use unless permission is established. Even if permission is obtained, it supports generic acne localization at most, not the requested finding-specific masks. |

## Newly checked official segmentation resources

| Resource | Actual pairs, image type and annotation | Access, license and limitations | Audit result |
|---|---|---|---|
| [AI-based localization and classification of skin disease with erythema](https://www.nature.com/articles/s41598-021-84593-z) | The paper reports 15,851 DermNet images collected across 18 disease categories. Dermatologists masked erythema in 100 images; the segmentation experiment used 60 for training and 40 for testing. The U-Net target is a binary black/white mask of "normal" versus "abnormal" skin/erythema, not multiple feature classes. Model inputs and outputs were normalized to 304 x 304 pixels; the original image dimensions and face coverage are not specified. **Reported pairs: 100; directly downloadable pairs verified: 0.** The article links no image/mask archive or supplementary data containing these pairs. | The article is CC BY 4.0, but the text identifies the photographs as collected from DermNet, and third-party image material is not automatically covered by the article license. The authors' mask-file license and a license for the 100 paired images are not separately stated. DermNet's individual image terms therefore need verification, and the authors should be contacted for the actual masks and data-use terms. | Best evidence for erythema-specific binary segmentation, but not presently a cleared/downloadable training set. Do not scrape DermNet or recreate the missing masks. Request the paired data and written permissions from the authors/image rights holders. |
| [ISIC 2016 Task 1 segmentation](https://challenge.isic-archive.com/landing/2016/37/) | Official challenge page publishes 900 JPEG training images and 900 matching PNG masks; names pair as `ISIC_<id>.jpg` and `ISIC_<id>_Segmentation.png`. Masks are single-channel 8-bit binary images (0 outside, 255 inside), same dimensions as the image, manually traced by clinicians using semi-automated or manual methods. The archive page identifies dermoscopic lesion close-ups and provides no single fixed resolution, only same-size image/mask pairs. Direct archive sizes: images 631,625,308 bytes; masks 6,000,606 bytes. The archive central directories and ISIC collection API were inspected without downloading the archives: exactly 900 image/mask IDs match, and the API reports CC0 for all 900 images (sizes range from 576 x 542 to 4,288 x 2,848). | Both archives are publicly accessible by direct links. The official ISIC Terms of Use state that contributed images carry the contributor-selected license, while Archive annotations are CC0. The 2016 Task 1 collection metadata independently confirms CC0 for every image. The challenge page describes its masks as expert ground-truth annotations; these are used only as generic binary lesion masks, not mapped to any target finding subtype. | The only currently verified free candidate usable for training the generic `skin_lesion` class. It is dermoscopic, not a face-photo dataset, and cannot be relabeled as redness, pigment, acne, blackhead, whitehead, or pore masks. It is a poor domain match for direct DECA face-UV overlays. |
| [DermSynth3D code and data instructions](https://github.com/sfu-mial/DermSynth3D) | The repository describes a pipeline that can generate synthetic rendered dermatology images with semantic masks, lesion boxes, body-part labels, depth, and scene parameters. It is not a fixed downloadable set of image/mask pairs: output count/resolution depend on user generation settings and source assets. The README requires external data including 3DBodyTex.v1 meshes, Fitzpatrick17k, PH2, Dermofit, FUSeg, and Pratheepan; it distinguishes condition/lesion data from skin/body/anatomy annotations. The published repo includes no verified, ready-to-train count of pairs for any of the six requested classes. | The code repository identifies GPL-3.0 for its software; this does not license input datasets, their labels, or 3DBodyTex assets. The README says 3DBodyTex requires accepting its separate license; a dataset request page is linked for the project's additional annotations. Each input image/mask source requires its own terms review. The code was tested with CUDA on Ubuntu; the maintainers do not know whether it works on CPU, and MPS is not verified. | Potential research tooling for synthesizing masks only when a valid feature-specific source mask already exists and every input asset is cleared. It does not solve missing ground-truth feature labels. Its full-body textured meshes and rendered views also do not directly provide the uploaded face/DECA UV-coordinate supervision needed here. Do not generate training data without approval and license review. |

### Interpretation for DermaVision's 3D face

Pixel masks only yield meaningful face-surface heatmaps when they describe the
same target feature in a face image and can be transformed through the actual
face alignment/UV mapping. The erythema masks are the closest semantic match,
but their files and permissions are unverified. ISIC's dermoscopic lesion
boundaries and DermSynth3D's generated body/scene masks do not map directly to
the facial DECA texture. No current candidate should be connected to the
existing viewer or used to claim localized findings.

## Local image and label checks

The local `dataset copy/` corpus contains 4,233 readable images: inflammatory
acne (603), dark spots (619), non-inflammatory acne/whiteheads (300), redness
(600), wrinkles (600), non-inflammatory acne/blackheads (312), pores (600), and
pigmentation (599). Visual inspection of one image from each requested class
confirmed that the collection contains skin photographs and close crops, but
does not supply annotation boundaries. These folder names are not evidence of
where a finding appears in an image, and they do not establish that images in
other folders are true negatives for a target concept.

The separate `data/skin-five/` prepared classifier corpus contains 3,022
images split into five image-level classes; it likewise has no localized
targets. The ACNE04 image files have 155 distinct measured dimensions from
143 x 155 to 5,184 x 3,456 pixels and use paired YOLO `.txt` boxes (not masks).

The local ACNE04 validation image and the public ACNE04-v2 example visualization
were also inspected. The latter draws center/radius circles against the
original generic acne boxes; neither distinguishes the requested comedone
subtypes or supplies masks. SkinCon's CSV headers and sample rows were inspected,
but no SkinCon/Fitzpatrick17k or DDI source image archive was downloaded.
Fitzpatrick17k URLs can be broken and have source-specific rights, while DDI
images require registration and acceptance of its restrictive agreement.

## Feature-by-feature recommendation

| Target class | Best candidate evidence | Recommendation |
|---|---|---|
| Redness / erythema | The paper's 100 dermatologist-masked DermNet images are semantically relevant, but the paired files and their reuse rights are not publicly verified. SkinCon only has image-level `Erythema` labels. | Request the 100 image-mask pairs and written image/mask reuse terms from the paper authors and DermNet. If they cannot be cleared and obtained, collect consented face images and annotate erythema masks. Do not treat SkinCon labels as masks. |
| Pigmentation / hyperpigmentation | SkinCon `Brown(Hyperpigmentation)` is image-level only. ISIC masks outline dermoscopic lesions, not hyperpigmentation specifically. Local pigmentation data has image labels only and missing CSV references. | No usable feature-specific masks verified. Collect permission-cleared facial examples and expert-annotate pigmentation regions; don't convert generic lesion borders to pigment masks. |
| Acne | Local ACNE04 has 18,983 generic lesion boxes over 1,457 images; ACNE04-v2 reports center/radius points for 32,443 generic lesions over 1,204 images, but its annotation terms are unconfirmed. No true acne pixel masks found. | Boxes/points may support detection only, not segmentation ground truth. Ask permission from source/annotation owners for mask annotation or obtain consent-cleared acne photographs and manually label lesion masks. |
| Blackheads | No candidate has blackhead-specific pixel masks. SkinCon's sparse `Comedo` image-level concept is not subtype-specific; ACNE04 is generic acne. | Collect and annotate blackhead masks separately; do not infer these from generic acne boxes or comedo labels. |
| Whiteheads | No candidate has whitehead-specific pixel masks. SkinCon's `Comedo` does not separate closed comedones, and local folder membership is not spatial truth. | Collect and annotate whitehead masks separately with a written annotation guide and qualified review. |
| Enlarged pores | No pore-specific spatial labels were found in the reviewed public/local candidates. SkinCon has no pore concept; local pore folder labels images only. | Collect close-up, consented facial skin photographs with suitable optical resolution and annotate pore regions. Avoid claiming pore segmentation from image-level class labels. |

Across all classes, keep each subject/session in one split, document image and
mask rights independently, and reserve a duplicate-safe held-out test set.
The first technically promising next step is a rights/access request for the
100 erythema pairs; in parallel, define a permissioned face-image collection
and annotation protocol for the other five classes. No datasets were
downloaded and no training or application changes were made for this update.
