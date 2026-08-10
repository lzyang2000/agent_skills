# Segmentation backend selection

## Recommended order

1. **SAM 2 for video identity tracking.** Seed separate masks for robot, person, and each
   independently moving prop. Propagate them through the sequence, review contact frames,
   and correct prompts where identities merge.
2. **Apple Vision for local prompt-free subject extraction on macOS.** Use
   `VNGenerateForegroundInstanceMaskRequest`. It can find foreground instances in a still
   image, but it does not supply application roles or robust video identity propagation.
   Vision may use the Apple Neural Engine; if a sandbox blocks its system model, rerun the
   helper with normal local application permissions.
3. **BiRefNet/rembg for soft single-frame mattes and refinement.** Use it for edge quality,
   transparent cutouts, or when SAM 2 is unavailable. Constrain it with motion and ROIs when
   subjects touch.

## What was used in the source project

The strobe figures that motivated this skill used BiRefNet through `rembg` with a local ONNX
model. They did not use Apple Vision or SAM 2. Additional steps included:

- temporal median background plates;
- frame-to-background residual masks;
- connected-component filtering;
- yellow-object color masks and per-component convex hulls;
- source-coordinate exclusions for cords, hooks, and person spill;
- chronological alpha compositing with the final outcome on top.

Describe this as local BiRefNet/ONNX inference. Do not call it Apple segmentation merely
because it ran on a Mac.

## Practical differences

| Backend | Best at | Main limitation |
| --- | --- | --- |
| SAM 2 | Prompted video tracking and persistent identities | Requires prompts, heavier setup, binary masks may need edge refinement |
| Apple Vision | Local prompt-free foreground instances on macOS | Apple-only, limited semantic control, no application-specific identity labels |
| BiRefNet/rembg | High-quality still-image foreground mattes | No temporal identity, can merge touching robot/person/props |

Use SAM 2 masks as the identity source and optionally refine their edges with BiRefNet. Keep
the SAM 2 support region as a hard constraint so the refinement cannot absorb a neighboring
person or prop.
