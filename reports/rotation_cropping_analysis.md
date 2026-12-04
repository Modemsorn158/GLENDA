# Rotation and possible annotation cropping

Rotating a square image without expanding its canvas can move part of the image outside the frame. To screen the proposed positive-image augmentation, we mathematically rotated the corners of COCO annotation bounding boxes after mapping their source images to the training transform's 224-by-224 square. The screen uses only positive **development** labels; it does not inspect images, validation scores, or the held-out test outcomes. Positive angles represent counterclockwise rotation in image coordinates. This is a geometric warning about bounding rectangles, not evidence that any lesion pixels were actually lost. It does not evaluate horizontal flipping, grayscale, blur, model performance, or clinical acceptability.

| Rotation | Development images with at least one box extending outside the canvas | Boxes extending outside |
|---:|---:|---:|
| -10° | 53 of 298 | 57 of 497 |
| -5° | 41 of 298 | 44 of 497 |
| +5° | 36 of 298 | 39 of 497 |
| +10° | 49 of 298 | 56 of 497 |

These are fixed-angle scenarios, not the fraction of images affected by the actual random rotation distribution. The annotations and their bounding rectangles may contain background, so a box crossing the edge does not prove loss of a lesion or its diagnostic content. Results also depend on the current resize-then-rotate order. Pixel interpolation and numerical boundary effects are not modeled.

The finding supports explicitly studying whether rotation is appropriate, including an augmentation-free or rotation-free control and, if clinically appropriate, a transform that preserves the relevant content. A content-preserving transform must itself be specified and assessed: padding, rescaling and artificial borders can introduce other artifacts. The currently running comparison is unchanged and must be interpreted as a comparison of bundled interventions, not as proof that rotation helps. Any future change needs a new experiment with the same group safeguards and no reuse of the consumed test set.

The [aggregate record](rotation_cropping_analysis.json) includes input hashes. Reproduce with `python scripts/analyze_rotation_cropping.py outputs/splits/v2/manifest.csv ../read_only/raw/pathology/coco.json outputs/search/rotation_cropping_analysis.json`. Compare input hashes to an independently trusted record; this screen does not authenticate inputs. No image or case identifiers appear in the aggregate outputs.
