# Boston Dynamics Spot Control Console (SCOPE)

SCOPE (Spot Control, Observation, and Preview Environment) is a local browser console for a Spot robot. It shows the cameras, lets you drive manually, and lets you pick a target by text, pointing or a click on the map, with a destination preview before GO. An offline demo with a simulated room lets you try it without a robot.

This is an independent project, not a Boston Dynamics product, and nothing here is endorsed by them.

![Live page with a confirmed chair target, destination preview and the robot model panel](docs/browser-live-destination.png)

*Offline demo. The camera image is a generated fixture, not a Spot capture, and the robot model is the SDK model at its zero pose, not measured robot state.*

## Quick start

Python 3.11 to 3.14 is required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-console.txt
.venv/bin/python scope_web.py --demo
```

This opens a page on `http://127.0.0.1`. Useful options: `--port 8766`, `--no-browser`, and `--runs-dir PATH` (repeatable, default `./runs`) for the History page.

To connect to a robot, start without `--demo`, then use **Connection**:

```sh
.venv/bin/python scope_web.py
```

The form is prefilled with the class address and username. If the password is saved in the macOS Keychain (see below), leave it blank; otherwise it is used for that connection and not saved. The server listens on the loopback address only. Detection models run on the laptop and need no network once downloaded. Spot's Wi-Fi has no internet, so run one object search on a normal network first to download the detection models. After that SCOPE loads them from disk without network checks.

**macOS launcher.** Download the ZIP from GitHub, extract it, and run `zsh "Open SCOPE.command"`. It needs Git, Python 3.11 to 3.14 and an internet connection. It clones the repository to `~/Library/Application Support/SCOPE`, builds its own environment, and updates from `main` on each launch. The update logic was checked against a temporary Git repository; a fresh install from GitHub has not been run.

The Spot SDK, model bundles, credentials and camera captures are not in this repository. The robot model panel reads `spot-sdk/files/spot_base_urdf.zip` from a local SDK checkout and says so when it is missing.

## Using the console

| Page | What it is for |
| --- | --- |
| Live | Camera, world map, robot model and an inspector with **Target** and **Robot** tabs. |
| World | Occupancy map, entities and robot pose. **3D in Rerun** opens the advanced viewer. |
| History | The latest 500 maps, memory files, results and recordings under the `--runs-dir` folders. Read-only. `.rrd` files open in Rerun. |
| Debug | Copyable benchmark commands and module health. |

### Pick a target and preview a destination

1. Type `chair` in the search box. Other ways in: **Simulate pointing**, or **World**, select an entity, **Use as target**.
2. Pick a candidate and press **Confirm target**.
3. Check the destination, heading, standoff and route evidence in the inspector.
4. Press **GO**. Each preview works once and expires after 10 s, and evidence older than 1.5 s cannot be confirmed. In Robot control, manual drive, posture and gestures are blocked until the walk ends or you press Stop. On Spot the walk is limited to 2.5 m and 0.2 m/s, each trajectory command expires 0.75 s after it is sent, and the console checks the robot's state before every resend: standing to start, then standing, stepping or the transition between them while walking. A robot-state gap of up to 1 s while walking is waited out (the command has already expired, so Spot is standing still); a longer gap, a blocked route or a stop request ends the walk with zero velocity. Arrival is taken from the SDK's at-goal or near-goal feedback with a settled body, or from odometry alone once Spot has held the goal within 0.2 m and 0.25 rad for 1 s. The walk times out after 15 s or 10 s plus 10 s per metre, whichever is longer.

### Drive and posture (Robot control only)

| Control | Value |
| --- | --- |
| Speed limit | 0.05 to 0.35 m/s, starts at 0.20 m/s |
| Drive | Hold W/A/S/D, the arrow keys, or an on-screen direction button |
| Command expiry | 0.35 s without an update. Driving also stops after 0.30 s without a browser update and resumes when the updates continue. |
| Height offset | 0 to +10 cm |
| Roll and pitch | ±5° each |

Driving unlocks only after fresh robot state confirms Spot is standing. Releasing a key requests zero velocity. Stop, focus loss, a hidden tab, a connection failure and shutdown all clear movement. If robot state stops arriving or goes stale, movement locks and unlocks again on its own once fresh state shows Spot standing still; a gap longer than 10 s ends the connection. If the motors go off (the E-stop, the tablet or a fault), the console relocks and asks for **Power On** again. A Power On, Stand or Apply request that Spot rejects is reported in the status line without dropping the connection. The posture sliders set a request for **Apply**; they are not measured state, and Spot may not move by exactly the amount asked. The 0 to 10 cm and ±5° limits are conservative app limits, not verified safe ranges for this robot.

**STOP MOVEMENT** requests zero velocity and clears any approval. It is not the class E-stop.

### Perception models

**Models** on the Live camera panel picks the models used for object search. Each choice shows its measured speed and accuracy and what it means in practice.

| Setting | Choices |
| --- | --- |
| Object finder | Checked (Grounding DINO + OWLv2, the default) or Fast (Grounding DINO only) |
| Confidence needed | 0.35 (default), 0.45 or 0.55. The default is loose because Spot's grayscale fisheye images score lower than the photos the thresholds were tuned on; the checked finder still needs a second model to agree |
| Image detail | 512 px (default) or 800/768 px |
| Object outline | GrabCut (default) or SAM 2.1 Tiny |
| Re-check the target every | 1.0, 1.5 (default) or 3.0 s |
| Run models on | Apple GPU when available (default) or CPU |

The quoted numbers come from public indoor photos and the development Mac, not from Spot's cameras ([M4.5 report](docs/milestone-4.5.md)). When connected, the dialog also shows search and outline times measured on that connection. Applying a change clears the current target, keeps the map, and loads the new models in the background. GO must be stopped before you change models. In the offline demo, searches return fixture results, so settings are only saved for the next Spot connection.

### Record a session

The live map and entities are kept in memory and are lost when you disconnect, unless you record. **Record** in the top bar saves the session to a new `live-<date>-<time>` folder under the first `--runs-dir`:

| File | Contents |
| --- | --- |
| `session.rrd` | Rerun recording at about 2 Hz: the processed camera image as shown on Live, depth points (every 6th pixel, up to 5 m), camera and robot pose, entity boxes, and the occupancy map every 10 s |
| `map.npz`, `map_config.json` | Final occupancy map, readable by `scope view` and the History page |
| `entities.json`, `manifest.json` | Final entity list, and the source pair, pose source, duration, sample count and stop reason |

**Finish recording** writes the final map and entities. Disconnecting, changing the camera pair and quitting with Ctrl-C also finish it. A recording stops itself at 1 GB, and the status turns into a warning from 80%. Samples are dropped, not queued, if the disk falls behind, and recording never delays Stop or GO. In the demo the pose and entities are simulated; on Spot the pose is measured odometry, entities are perception estimates, and depth points are only logged after alignment is confirmed. The robot address and login are not recorded. If SCOPE is killed rather than closed, `session.rrd` keeps what was written so far (Rerun opens it, `rerun rrd verify` reports a missing footer) and the final map files are missing.

The demo session (320×240 synthetic camera) records about 4 MB per minute. Spot's 640×480 cameras will be larger; that rate has not been measured.

The **Record** button shows its label and timer above 1320 px wide, only a dot below that, and is hidden below 900 px, like **Connection**.

### Robot model and layout

The **Robot model** panel draws the SDK model. In **Measured** mode it follows the 12 leg joint angles from fresh robot telemetry, but only when the robot's skeleton matches the SDK model. Body tilt is not measured, so the model is always drawn level. In the demo it shows the zero pose, labeled simulated.

**Pose preview** is local and sends nothing to Spot. Drag a leg or the body (Alt-drag for roll), or type joint angles and body height, roll, pitch and yaw. The feet stay planted with an approximate solver, and the Stand pose assumes a 0.52 m body height that was never measured. **Copy height, roll & pitch to posture request** fills the posture sliders, clamped to the limits above. Yaw stays in the preview.

![Pose preview with the body rolled, pitched and yawed and the front-left knee selected](docs/browser-pose-preview.png)

Panels on Live and World can be rearranged: drag a panel bar onto another panel's edge to split it, onto its center to swap, or onto the workspace edge to dock. Drag the dividers to resize. **Layout** shows, hides and resets panels, and the arrangement is saved in the browser. Below 650 px wide the panels stack and cannot be dragged.

## Connecting to a real robot

Join Spot's Wi-Fi, make sure the tablet has powered off the motors and released control, then double-click **Start Spot.command** in the repository folder (or run `zsh "Start Spot.command"`).

- It first checks this laptop (the `.venv` environment, the SDK checkout, no second copy running) and that Spot answers at the robot address, and says what to fix if not.
- The first time, it asks for the robot password and saves it in the macOS Keychain under "SCOPE Spot". The password is not written to any file. The launcher hands it to SCOPE through that process's environment, so SCOPE does not need Keychain access of its own.
- That window becomes the class E-stop: space triggers it, `r` releases it, `q` quits. Keep it open.
- SCOPE starts in the background (log in `~/Library/Logs/SCOPE/scope.log`) and opens in the browser. The connection panel shows what it is waiting for. It connects in Robot control only after Spot reports this E-stop as active.
- If the tablet still holds control, SCOPE takes the lease and says so. The motors are already off at that point, because the E-stop setup requires it, and the tablet can take control back at any time.
- Press **Power On**, then **Stand**. Driving and GO stay locked until fresh robot state confirms Spot is standing still. If Power On is refused because the E-stop is engaged, press `r` in the E-stop window and try again; the connection stays up.
- Quitting the E-stop, or the E-stop failing to start, also closes SCOPE, which sends a final zero-velocity request and returns the lease. `MotorsOnError` means the tablet still has the motors on.

These connection paths were exercised with fakes in the test suite and in offline runs, not yet on a robot.

Set `SPOT_HOST` or `SPOT_USER` to use a different robot or account. To change the saved password, run `security delete-generic-password -s "SCOPE Spot" -a user` and start the launcher again.

To do it by hand instead, run the SDK's `estop_nogui.py` in one Terminal and `.venv/bin/python scope_web.py` in another, then use **Connection**.

The console starts on `frontleft_fisheye_image` with `frontleft_depth_in_visual_frame` when the robot lists them. For Spot's registered depth (`<camera>_depth_in_visual_frame`), SCOPE checks alignment automatically: it compares depth jumps with image edges at the true position and at 6 to 10 px shifts, and needs three passing frames. The check is advisory. Spot renders this depth into the camera's pixel grid itself, so if the check cannot confirm the pair within ten frames, or no usable pair arrives for 10 s, the map and GO go ahead with the pair as Spot delivers it and **Sources** reports the alignment as assumed. The camera keeps showing depth as a colored overlay (red near, blue far) until you tick the alignment box, and the check keeps running at a low rate and upgrades to confirmed when frames agree. The thresholds were tuned on synthetic frames and have not been validated on Spot captures; the overlay is the check that matters on the robot.

Camera settings (**Sources** on the Live camera panel) control acquisition, display and rate for each source, from above 0 up to 30 Hz. The other fisheye cameras are shown at 2 Hz by default. One visual and depth pair feeds perception, and the depth list only offers the depth image registered to the chosen camera. Mapping and destination preview need confirmed or assumed alignment plus valid calibration, timestamps and odom transforms. A pair is used only while both images were received within the last 1.0 s and were captured within 0.15 s of each other; otherwise the camera stays visible and the map pauses until fresh frames arrive. Spot renders the registered depth into the visual camera's pixel grid, so the pair is treated as one projection whichever camera model each source reports: if either reports fisheye (Kannala-Brandt) coefficients, both images are rectified with them; pinhole intrinsics the two sources both report must agree, otherwise the pair is refused. Neither the automatic check nor the checkbox calibrates anything. The front panorama is an approximate stitch.

Returning to Observe or Dry run stops movement but keeps an existing command lease until you press **Disconnect**.

## More tools

- [How SCOPE works](docs/how-scope-works.html): an illustrated guide to the driving, mapping, object search, destination and GO logic, with the math behind each step. Open the file in a browser.
- [Desktop (Qt) console](docs/qt-console.md): the original manual console, with supervised gesture mode and the front panorama.
- [Offline mapping and perception](docs/offline-tools.md): RGB-D mapping, semantic objects, persistent memory, human pointing and text object queries, all runnable without a robot.
- [Thermal tunnel inspection](docs/thermal-inspection-plan.md): a separate application in `thermal/` for finding steam leaks and hot spots with a thermal payload. See below.
- [Datasets and run output](docs/datasets.md): the public datasets used by the offline benchmarks, with download links, and what `runs/` holds.
- [Unified console guide](docs/unified-console.md), the [M5 checklist](docs/milestone-5.md) and the [development history](docs/development-history.md).

### Thermal tunnel inspection

A second application, in `thermal/`, for walking a steam tunnel with a thermal payload and
producing a list of places worth looking at. It reuses this project's projection, mapping and
recording code as a library and does not change the console. Full description and the design
decisions behind it are in [the plan](docs/thermal-inspection-plan.md).

There are two ways to drive it: a browser console, and the terminal commands below. The
console is the one to use at the robot.

```sh
.venv/bin/python -m thermal console
```

That serves a page on this laptop and prints its address. You pick a room or a tunnel from a
labelled toggle, press one button, and watch the run: captures taken, seconds per capture,
percent of pixels with depth, payload and battery temperature, and the findings count as it
grows. The knobs are there with a note on each saying when to turn it. The camera views and a
plan view of the walk are on the page; Rerun stays available as the full view. Nothing it
serves can command the robot, and its **End the run** button stops the capture and writes the
report — it is not an E-stop and does not claim to be. The reasoning, including why driving is
not in it, is in [the console note](docs/thermal-console.md).

Try it without a robot. This renders a simulated room — a radiator, two laptops, a person, a
cold window — and writes the same pictures a real run writes:

```sh
.venv/bin/python -m thermal demo
```

The same demo runs in the console: choose **Show me first** and press the button.

It names a folder holding `thermal-frame.png` (one frame with a Celsius scale),
`map-3d.png` (the room, the walk and the numbered places) and `overview.png`. Add
`--place tunnel` for the steam-tunnel fixture instead, or `--realistic` to blur and roughen
the frames towards what a real uncooled array on a moving robot produces: the fixture is built
from flat boxes, so its edges are sharper than any lens gives.

**Nothing is recognised.** There is no object detection and no model. A finding is "this patch
of surface is N degrees warmer than the surface around it, and it is here". It cannot say what
the warm thing is, and no output claims to.

For the full synthetic run, with the Rerun recording:

```sh
.venv/bin/python -m thermal inspect --output runs/tunnel-demo
```

```sh
.venv/bin/rerun runs/tunnel-demo/inspection.rrd
```

That walks a synthetic tunnel, finds the hot spots, places them, writes `report.md` with a crop
of each one, and records the run for Rerun. `-m thermal evaluate-detector` scores the detector
against injected truth, and `-m thermal compare --scenario grown` runs the same route twice and
says what changed.

Before a robot session, `.venv/bin/python -m thermal check --host 192.168.80.3` verifies the
capture path, the temperatures the heat abort needs, and whether Spot sees any fiducials, without
commanding anything.

On a robot, run `Start Thermal Inspection.command`. It asks where you are — a room, a tunnel, a
repeat visit, or the no-robot demo above — and a room is the default: in a room every height is
reported, while a tunnel applies a plausible-height band for pipework. The one-page version for a
first session is [the bring-up crib sheet](docs/bringup-crib-sheet.md).

It reads only: no lease, no E-stop, no
movement commands. You drive with the tablet, which keeps the E-stop. **That window is not an
E-stop**, unlike `Start Spot.command`, which is one because the console commands motion.

Driving from the tablet costs nothing here: the lease governs commanding the robot, not
reading from it, so the tablet can hold the lease and the E-stop while this captures. Boston
Dynamics' own SDK documentation says so — "some services will only read information from the
robot, and do not require a lease (e.g. image service or robot-state service)" — and the
client code agrees, with no lease anywhere in the image, robot-state or Spot CAM media-log
paths. Read from documentation and code, not measured on a robot; the thing to watch on the
first session is whether both clients connect at once at all. The run
stops itself if the payload or the robot gets too hot, and also if it stops being able to read
those temperatures at all, since an unanswered reading is not a safe one. It has never been run
on hardware.

To run the tests:

```sh
.venv/bin/python -m unittest discover
```

The suite has 392 tests, and 3 of them skip unless optional datasets are present. [Datasets](docs/datasets.md) lists them, with download links and licenses.

## Future plans

Ideas only, none of this is in the app.

| Area | Direction |
| --- | --- |
| Voice input | Connect a microphone for spoken commands. |
| Wearable interfaces | Explore control or viewing through VR headsets or Meta Ray-Ban smart glasses. |
| Emotion-aware interaction | Investigate visual cues for human emotion recognition. |
| Recognition and personalities | Explore opt-in facial recognition and distinct interaction personalities for known people. |

## Contact

Ideas or questions: [monishsaravana@college.harvard.edu](mailto:monishsaravana@college.harvard.edu).

## Licensing

- SCOPE's own files use the [MIT License](LICENSE). It does not cover the SDK or third-party models.
- The Spot SDK is excluded. If you redistribute SDK files, Boston Dynamics' [SDK license](https://github.com/boston-dynamics/spot-sdk/blob/master/LICENSE) requires its full text and notices, and it restricts trademark use that implies endorsement.
- The MediaPipe gesture bundles are excluded until their redistribution terms are confirmed.
- The Grounding DINO Tiny, OWLv2 Base and SAM 2.1 Tiny model cards list Apache-2.0, and the bundles are still excluded. Revisions and links are in the [M4.5 report](docs/milestone-4.5.md).
