# Observation

`robot.look("all", grid=True)` attaches a fresh synchronized pair. Use over_shoulder (alias external) and wrist. `robot.image(cam)`, `robot.depth(cam)`, `robot.camera(cam)` use that pair. Pixels are (column, row) from top left. `robot.to_world(cam, xy, z=None, pair=None).xyz` and `robot.to_pixel(xyz, cam)` use the exposure pose. `robot.complete_depth(cam)` fills missing depth on the current pair. Recheck with measured pixels for precision.

`robot.find(cam, text=None, at=None, points=None, labels=None, box=None, method="auto")` returns Masks. For text or point prompts use the configured SAM service. For peg and hole crops supply an XYXY box with the right and bottom edges excluded. Select bbox, circle, sam2 (station SAM 2.1) or sam (service). Use `robot.measure("peg", boxes={"external": e, "wrist": w}, method="circle")` or `robot.measure(masks)`. A Thing has .center in metres. Print `thing.report` for box-based measurements. Inspect the overlays and compare `views`, `valid_depth_pixels`, `issues` and any `xy_difference_mm` or `difference_mm`. A disputed centre is a diagnostic estimate. Never aim at the average of conflicting detections. `robot.things` lists measured objects.

## Choose the phase and travel distance

At each decision infer the current phase from `robot.state()`, both views, measured depth, grip and active TCP. Reassess after every action. Decide where a new observation could change the next move. You may return to observation at any time.

- **原地复看** — Take a fresh pair for a stale frame, blur or intermittent depth loss. Compare the new evidence with the last pair.
- **换方法** — If the feature is visible but the overlay misses it, correct the crop or switch between circle and sam2. For missing depth try another view or depth completion and check against raw pixels.
- **换视角** — If occlusion or parallax persists, consider a small lateral shift at clear height. Identify what the wrist should see from there. If a repeat gave no new information, change the method or viewpoint.
- **先靠近** — If the views support a direction and the path is clear, move to a better observation pose. A coarse fix can guide high travel while the precise grasp point is still uncertain.

Use the next place where you need to see or measure again as the endpoint.

- **自由移动 · 长移** — When the whole path is visible and clear, prefer one direct, fixed-orientation move to the next useful viewpoint. This can include the high part of a descent. End well clear of the workpiece, fixtures and any uncertain region. Use the smaller of the distance to that pose and the task card limit. Avoid splitting clear travel into repeated small steps.
- **近距调整 · 短移** — For a viewpoint correction, reorientation, final descent, initial lift or alignment, move only as far as the measured correction and clearance justify. Typically stay within 25 mm and use millimetre-scale corrections near the peg or rim. Respect any lower task card limit. If clearance is uncertain even for a short move, observe in place.
- **接触** — Where contact is intended, use the guarded primitives and their own travel and force limits. Never extend a free move into contact.

Before moving, check the entire swept volume of the jaws and any held object against both views. Preview each `goto` or `arc` with its exact target and angles, e.g. `preview = robot.goto(xyz=goal, dry_run=True)`. Print the result. A successful preview still requires visual obstacle checks. If `preview.ok` is false or the path is unclear, stay still and reassess.

Only in a live session, execute the same checked move separately if the scene, starting pose, grip and TCP are unchanged. Print the result and actual pose, then call `robot.look("all", grid=True)`. Re-localise before choosing the next distance. Report the limitation if no clear action remains.
