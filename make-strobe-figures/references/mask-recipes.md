# Mask recipes and failure recovery

## Fixed-camera temporal evidence

Build a plate from 15–31 frames sampled across the clip. Compute per-pixel RGB distance from
the plate and threshold both maximum-channel and mean-channel change. Clean small noise, but
do not use the residual boundary as the final edge. Use it to accept model-mask components.

## Multiple boxes or props

Threshold the prop color in an action-side ROI. Clean it, label connected components, and
create a hull for each physical object independently. Union the per-object hulls afterward.
A single hull across an airborne box and a stack fills the empty space between them.

## Touching robot and person

Preferred recovery:

1. Seed distinct SAM 2 masks before contact.
2. Propagate through contact and correct the ambiguous frame.
3. Refine boundaries only inside each tracked support region.

Fallback for still masks:

1. Estimate the person-side split from the large person component.
2. Remove the person component.
3. Restore only robot pixels supported by temporal motion inside a narrow contact band.
4. Use a tighter band below the torso; broad full-height dilation creates rectangular slabs.

## Missing hand, leg, or torso panel

- First check whether a color exclusion misclassified warm skin or painted metal.
- Restore the original model or temporal pixels inside a tight source-space polygon.
- Preserve the recovered part before trimming adjacent spill.
- If completeness matters more than a perfect boundary, broaden alpha over original pixels
  and report the spill. Never paint a replacement unless the user authorizes synthesis.

## Rigging and cords

Use a small erosion/dilation opening to remove narrow cords before selecting the main robot
component. For a support block or hook connected to the robot matte, subtract a tight
source-space shape. Inspect the new endpoint; avoid leaving a clipped line or detached stub.

## Alpha QA

Composite every RGBA asset over white and black. Confirm:

- alpha reaches 0 outside the target and 255 in the target interior;
- RGB under transparent pixels is irrelevant and does not indicate an alpha failure;
- no person-colored slab remains next to a robot hand or leg;
- no holes cut through real dark robot structure;
- no yellow prop pixels remain in a person cutout unless the user accepts that spill.
