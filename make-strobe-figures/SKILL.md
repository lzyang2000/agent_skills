---
name: make-strobe-figures
description: Create source-faithful strobe composites and transparent RGBA cutouts from video frames, including robots, people, props, and state transitions. Use for selecting temporal exposures, segmenting and tracking subjects with SAM 2, Apple Vision, or BiRefNet/rembg, cleaning masks, constructing fixed-camera background plates, layering outcomes, matching a target aspect ratio, or diagnosing holes, spill, missing limbs, and merged subjects. Do not use image generation unless the user explicitly requests synthesized pixels.
---

# Make Strobe Figures

Build strobe figures from original frame pixels. Treat segmentation, temporal identity,
and compositing as separate stages so failures can be isolated.

## Preserve provenance

- State which segmentation backend actually produced the masks.
- Do not describe `rembg`, BiRefNet, ONNX Runtime, or SAM 2 as Apple segmentation.
- Treat Apple Vision as used only when a Vision request is actually run.
- Keep generated or painted pixels out of the result unless the user explicitly permits them.

For backend tradeoffs and provenance language, read
[references/backend-selection.md](references/backend-selection.md).

## Workflow

1. Inspect the full sequence, target aspect ratio, desired subjects, and event transition.
2. Select a small set of frames that communicates motion rather than sampling uniformly.
3. Build a clean fixed-camera plate from a temporal median or a verified empty frame.
4. Segment each semantic identity separately: robot, person, curtain, box, or other prop.
5. Clean masks without replacing source pixels.
6. Composite exposures chronologically, with the selected/final outcome on top.
7. Crop only after checking every subject and prop at full source resolution.
8. Export the composite and any requested tight RGBA cutouts.
9. Inspect the result on white, black, and checkerboard backgrounds.

## Choose the segmentation backend

Prefer SAM 2 for a video sequence when identities must remain stable across frames.
Prompt the robot, person, and each independently moving prop separately in a clear frame,
then propagate those masks through the sequence.

Use Apple Vision for local, prompt-free foreground instance masks on macOS 14 or later:

```bash
scripts/apple_foreground_mask.sh frame.png mask.png
```

This exports one grayscale PNG containing all detected foreground instances. Apple Vision
does not know application-specific roles; split robot, person, and props with spatial,
temporal, or color evidence after segmentation. Append one or more instance numbers to the
command to export only those instances, for example `frame.png robot.png 1`.

Use BiRefNet through `rembg` when a strong single-frame soft matte is more important than
video identity tracking. It is local and cross-platform, not an Apple API. For contact or
occlusion, use SAM 2 or constrain BiRefNet with temporal and spatial evidence.

## Construct masks

- Calculate temporal residual against the clean plate for fixed-camera footage.
- Use the model mask for boundaries and temporal residual as evidence, not as a broad fill.
- Track each independently moving object separately. Never take one convex hull across
  spatially separated boxes or subjects.
- Recover rigid colored props with a color mask, component filtering, and a hull per object.
- Remove narrow support cords with a small morphological opening before component selection.
- Preserve complete limbs and hands before removing adjacent person or background spill.
- If the robot and person touch, use identity tracking or a source-space split with a
  targeted contact-band restoration. Avoid a single global left/right cut.

Read [references/mask-recipes.md](references/mask-recipes.md) before repairing a mask or
extracting separate transparent subjects.

## Compose

Prepare a JSON manifest and run:

```bash
python3 scripts/compose_strobe.py manifest.json
```

The manifest format is:

```json
{
  "background": "plate.png",
  "output": "strobe.png",
  "layers": [
    {"image": "frame_10.png", "mask": "robot_10.png", "opacity": 0.55},
    {"image": "frame_20.png", "mask": "robot_20.png", "opacity": 0.75},
    {"image": "frame_30.png", "mask": "robot_30.png", "opacity": 1.0}
  ],
  "crop": [600, 0, 1920, 1080],
  "size": [954, 1086]
}
```

Manifest paths resolve relative to the manifest. A layer may include integer `dx` and `dy`.
Move the image and its mask together. Set `background` to `null` and provide `canvas_size`
to export a transparent composite.

Use decreasing transparency for earlier exposures. Paste the final selected state last.
Keep a person or final prop opaque unless the narrative specifically needs a ghosted state.

## Export cutouts

- Keep original RGB pixels and store the cleaned mask as alpha.
- Crop to the nonzero alpha bounding box with 8–24 pixels of transparent padding.
- Export one PNG per requested subject. Do not leave opaque RGB background in alpha.
- When a mask omits a real source part, broaden alpha over the real pixels; accept limited
  spill when the user prefers completeness. Do not synthesize the missing part silently.

## Verify

Reject the output if any of these checks fail:

- every selected robot, person limb, and moving prop is present;
- no detached limb, cable, hook, color blotch, rectangular matte slab, or halo remains;
- separated identities do not overwrite one another unexpectedly;
- the final/top exposure is visually dominant;
- the result matches the requested aspect ratio and pixel size;
- an RGBA cutout has alpha 0 outside the target and retains original colors;
- the workflow can name the model/backend and distinguish it from cleanup heuristics.
