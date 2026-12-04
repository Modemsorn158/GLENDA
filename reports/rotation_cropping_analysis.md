# Rotation and possible annotation cropping

Rotating a square image without expanding its canvas can move part of the image outside the frame. To screen the proposed positive-image augmentation, we mathematically rotated both COCO annotation bounding-box corners and polygon vertices after mapping their source images to the training transform's 224-by-224 square. The screen uses only positive **development** labels; it does not inspect images, validation scores, or the held-out test outcomes. Positive angles represent counterclockwise rotation in image coordinates. It does not evaluate horizontal flipping, grayscale, blur, model performance, or clinical acceptability.

| Rotation | Images with a box extending outside | Boxes extending outside | Images with an annotated polygon vertex outside | Annotations with a vertex outside |
|---:|---:|---:|---:|---:|
| -10° | 53 of 298 | 57 of 497 | 43 of 298 | 46 of 497 |
| -5° | 41 of 298 | 44 of 497 | 34 of 298 | 36 of 497 |
| +5° | 36 of 298 | 39 of 497 | 27 of 298 | 30 of 497 |
| +10° | 49 of 298 | 56 of 497 | 38 of 298 | 43 of 497 |

These are fixed-angle scenarios, not the fraction of images affected by the actual random rotation distribution. Bounding rectangles can include background; a polygon vertex outside the canvas gives more direct geometric evidence that the outlined annotated region extends beyond it, but does not quantify the area lost or establish the effect on diagnosis or model performance. These are calculations, not an inspection of transformed images. Results also depend on the current resize-then-rotate order. Pixel interpolation and numerical boundary effects are not modeled.

To approximate the effect of uniform random rotation over -10° to +10°, we also screened 20 equally spaced midpoint angles for every positive development image. Averaging over this angle grid and the 298 images, approximately **9.9% of image-and-angle combinations** had an annotation polygon vertex outside the fixed canvas; the corresponding bounding-box figure was 12.6%. These are numerical grid approximations, not observed outcomes from training or patient-level estimates. The training folds contain different subsets, and the fraction or clinical importance of the region outside is unknown. The horizontal flip before rotation reflects angles; averaging a symmetric angle grid over both signs preserves this aggregate calculation.

The finding supports explicitly studying whether rotation is appropriate, including an augmentation-free or rotation-free control and, if clinically appropriate, a transform that preserves the relevant content. A content-preserving transform must itself be specified and assessed: padding, rescaling and artificial borders can introduce other artifacts. The currently running comparison is unchanged and must be interpreted as a comparison of bundled interventions, not as proof that rotation helps. Any future change needs a new experiment with the same group safeguards and no reuse of the consumed test set.

The [aggregate record](rotation_cropping_analysis.json) includes input hashes. Reproduce with `python scripts/analyze_rotation_cropping.py outputs/splits/v2/manifest.csv ../read_only/raw/pathology/coco.json outputs/search/rotation_cropping_analysis.json`. Compare input hashes to an independently trusted record; this screen does not authenticate inputs. No image or case identifiers appear in the aggregate outputs.
