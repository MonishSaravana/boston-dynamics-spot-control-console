"""Record an inspection run as a Rerun file: the walk, the thermal view, the findings.

Everything shares one timeline, so scrubbing moves the robot along the route,
the thermal image, the detections drawn on it, the ambient trace and the
findings as they are discovered, together.

Findings appear at the frame where that place was first seen, and their position
is fused from the observations up to that frame, so a marker visibly settles as
more sightings arrive rather than jumping to a final answer.
"""

from pathlib import Path

import numpy as np

from scope.mapping import FREE, OCCUPIED, UNKNOWN, VoxelMap
from scope.viewer import open_recording  # noqa: F401  (re-exported for the CLI)

from .findings import Finding, POSITION_SIGMA_FLOOR_M, _fuse
from .frames import unit_suffix

RECORDING = "inspection.rrd"
TARGET_COLOUR = (236, 128, 52)
DISTRACTOR_COLOUR = (120, 132, 150)


def _topdown_image(mapping: VoxelMap) -> np.ndarray:
    state = mapping.topdown().T[::-1]
    image = np.empty(state.shape + (3,), dtype=np.uint8)
    image[state == UNKNOWN] = [57, 64, 76]
    image[state == FREE] = [65, 153, 166]
    image[state == OCCUPIED] = [235, 156, 74]
    return image


def false_colour(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Inferno over a fixed range, so brightness means the same in every frame."""
    import matplotlib
    span = max(high - low, 1e-6)
    scaled = np.clip((values - low) / span, 0.0, 1.0)
    table = matplotlib.colormaps["inferno"](scaled)[..., :3]
    return (table * 255).astype(np.uint8)


def _blueprint(units: str):
    import rerun.blueprint as rrb
    suffix = unit_suffix(units).strip()
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="world", name="Route, map and findings",
                              contents=["world/**"], background=[17, 25, 35]),
            rrb.Vertical(
                rrb.Horizontal(
                    rrb.Spatial2DView(origin="world/thermal_camera/thermal",
                                      name="Thermal, false colour"),
                    rrb.Spatial2DView(origin="difference",
                                      name=f"Difference from local background ({suffix})")),
                rrb.Horizontal(
                    rrb.Spatial2DView(origin="map/topdown",
                                      name="Occupied orange - free teal - unknown gray"),
                    rrb.TimeSeriesView(origin="ambient",
                                       name=f"Ambient along the route ({suffix})"))),
            column_shares=[1.5, 1.0]),
        rrb.BlueprintPanel(expanded=False),
        rrb.SelectionPanel(expanded=False),
        rrb.TimePanel(expanded=True, timeline="frame"),
        auto_layout=False, auto_views=False)


def _progressive_findings(findings: list[Finding]) -> dict[str, list[tuple[Finding, int]]]:
    """For each frame id, the findings known by then, fused from what was seen."""
    by_frame: dict[str, list[tuple[Finding, int]]] = {}
    for finding in findings:
        running = Finding(finding.finding_id)
        for observation in sorted(finding.observations, key=lambda o: o.timestamp_s):
            running.observations.append(observation)
            _fuse(running, POSITION_SIGMA_FLOOR_M)
            snapshot = Finding(finding.finding_id, list(running.observations),
                               running.position.copy(), running.covariance.copy())
            by_frame.setdefault(observation.frame_id, []).append((snapshot, snapshot.sightings))
    return by_frame


def record_inspection(run, output: Path, *, truth: dict | None = None,
                      cloud_stride: int = 1) -> Path:
    """Write the run to `inspection.rrd` under `output`. Returns the file path."""
    import rerun as rr

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / RECORDING
    suffix = unit_suffix(run.units).strip()
    rr.init("Thermal tunnel inspection")
    rr.save(path, default_blueprint=_blueprint(run.units))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("ambient", rr.SeriesLines(colors=[235, 156, 74], names="frame median"), static=True)
    rr.log("notes", rr.TextLog(
        f"Simulated run from the synthetic tunnel fixture. Nothing here was captured by a "
        f"robot. Thermal values are apparent temperature in {suffix}; findings are differences "
        f"above the background estimated in the same frame, not absolute temperatures. "
        f"Marker size is the fused position uncertainty, which measures agreement between "
        f"sightings, not accuracy."), static=True)

    first_seen = _progressive_findings(run.findings)
    kinds = {}
    if truth:
        for match in truth.get("matches", []):
            kinds[match["finding_id"]] = match["kind"]

    low = float(np.percentile(run.frames[0].thermal.values, 2))
    high = max(float(np.percentile(run.frames[0].thermal.values, 99.9)), low + 10.0)
    for finding in run.findings:
        high = max(high, finding.observations[0].background + finding.peak_delta)

    known: dict[str, Finding] = {}
    mapping = VoxelMap(run.occupancy.config)
    trajectory = []
    for index, (frame, found) in enumerate(zip(run.frames, run.detections)):
        rr.set_time("frame", sequence=index)
        rr.set_time("elapsed", duration=frame.timestamp_s - run.frames[0].timestamp_s)
        thermal = frame.thermal
        pose = thermal.T_world_camera
        rr.log("world/thermal_camera", rr.Transform3D(translation=pose[:3, 3],
                                                      mat3x3=pose[:3, :3]))
        K = thermal.intrinsics
        rr.log("world/thermal_camera", rr.Pinhole(
            width=K.width, height=K.height, focal_length=[K.fx, K.fy],
            principal_point=[K.cx, K.cy], camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=0.5))
        rr.log("world/thermal_camera/thermal", rr.Image(false_colour(thermal.values, low, high)))
        rr.log("difference", rr.Image(false_colour(found.delta, 0.0, max(6.0, high - low) / 2)))

        boxes = [region.box_xyxy for region in found.regions]
        if boxes:
            centres = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in boxes]
            sizes = [(x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes]
            labels = [f"{region.peak_delta:+.0f} {suffix}" for region in found.regions]
            for entity in ("world/thermal_camera/thermal/detections", "difference/detections"):
                rr.log(entity, rr.Boxes2D(centers=centres, sizes=sizes, labels=labels,
                                          colors=[236, 128, 52]))
        else:
            rr.log("world/thermal_camera/thermal/detections", rr.Clear(recursive=False))
            rr.log("difference/detections", rr.Clear(recursive=False))

        if frame.rgbd is not None:
            mapping.integrate(frame.rgbd)
            points, colors, counts = mapping.cloud()
            if len(points):
                rr.log("world/occupancy", rr.Points3D(
                    points[::cloud_stride], colors=colors[::cloud_stride], radii=0.022))
            rr.log("map/topdown", rr.Image(_topdown_image(mapping)))

        trajectory.append(pose[:3, 3].copy())
        rr.log("world/route", rr.LineStrips3D([trajectory], colors=[35, 218, 219], radii=0.02))
        rr.log("ambient", rr.Scalars(found.ambient))

        for snapshot, _ in first_seen.get(frame.frame_id, []):
            known[snapshot.finding_id] = snapshot
        if known:
            ordered = sorted(known.values(), key=lambda f: f.finding_id)
            rr.log("world/findings", rr.Points3D(
                [f.position for f in ordered],
                radii=[max(0.09, f.position_sigma_m) for f in ordered],
                colors=[DISTRACTOR_COLOUR if kinds.get(f.finding_id) in ("decoy", "mirror")
                        else TARGET_COLOUR for f in ordered],
                labels=[f"{f.finding_id} {f.peak_delta:+.0f} {suffix} "
                        f"x{f.sightings}" for f in ordered]))
            hot, deltas = run.field_map.hot_voxels()
            if len(hot):
                strength = np.clip(deltas / max(deltas.max(), 1e-6), 0.15, 1.0)
                rr.log("world/hot_voxels", rr.Points3D(
                    hot, radii=0.05,
                    colors=np.column_stack([np.full(len(hot), 236), 90 + 90 * strength,
                                            np.full(len(hot), 40)]).astype(np.uint8)))
        rr.log("status", rr.TextLog(
            f"frame {index + 1}/{len(run.frames)} | {len(found)} detections | "
            f"{len(known)} places found | ambient {found.ambient:.1f} {suffix}"))
    rr.log("notes", rr.TextLog(
        f"Run complete: {run.frame_detections} detections across {len(run.frames)} frames "
        f"became {len(run.findings)} places. {len(run.unplaced)} detections had no depth to "
        f"place them."))
    return path


REPORTED_COLOUR = "#ec8034"
SET_ASIDE_COLOUR = "#8893a0"
TRUTH_COLOUR = "#4fae7a"
WRONG_COLOUR = "#c2506a"


def _plan_panel(axis, run, styles, caption):
    """The route in plan view, with each finding numbered where it sits.

    The numbers go inside the markers and the detail goes in a list below, so
    that two findings at the same place along the tunnel cannot write over each
    other or over their own markers.
    """
    points, _, _ = run.occupancy.cloud()
    if len(points):
        axis.scatter(points[:, 1], points[:, 0], s=1.0, c="#4a5260", linewidths=0)
    route = run.camera_positions
    axis.plot(route[:, 1], route[:, 0], color="#23dadb", linewidth=1.6, zorder=3,
              label="route walked")
    for number, finding in _numbered(run):
        face, edge, text = styles(finding)
        axis.scatter(finding.position[1], finding.position[0], s=230, marker="o",
                     facecolor=face, edgecolor=edge, linewidths=1.7, zorder=5)
        axis.annotate(str(number), (finding.position[1], finding.position[0]),
                      ha="center", va="center", fontsize=7.5, fontweight="bold",
                      color=text, zorder=6)
    axis.set_ylabel("across (m), exaggerated")
    axis.set_ylim(-1.9, 1.9)
    axis.set_title(caption, fontsize=10)
    axis.grid(alpha=.15)


def _numbered(run):
    """Findings numbered along the tunnel, so the picture reads left to right."""
    ordered = sorted(run.findings, key=lambda finding: finding.position[1])
    return list(enumerate(ordered, start=1))


def _ambient_panel(axis, run, suffix):
    axis.plot(run.camera_positions[:, 1], run.ambient, color="#eb9c4a", linewidth=1.6)
    axis.set_xlabel("distance along the tunnel (m)")
    axis.set_ylabel(f"ambient ({suffix})")
    axis.set_title("Ambient, as the frame median of the raw reading, against where the robot "
                   "was. It carries the sensor's offset,\nand it leads the warm stretch it "
                   "reports: the camera is looking several metres ahead of the robot.",
                   fontsize=9)
    axis.grid(alpha=.15)


def _detail_lines(run, suffix, note_for):
    lines = []
    for number, finding in _numbered(run):
        address = run.finding_routes.get(finding.finding_id)
        where = address.describe() if address else f"{finding.position[1]:.1f} m along"
        note = note_for(finding)
        lines.append(f"{number}.  {where}   {finding.peak_delta:+.0f} {suffix}   "
                     f"seen {finding.sightings}x" + (f"   {note}" if note else ""))
    return lines


def _write_figure(figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    import matplotlib.pyplot as plt
    plt.close(figure)
    return path


def _layout():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure = plt.figure(figsize=(13, 8.6))
    grid = figure.add_gridspec(3, 1, height_ratios=[1.35, 0.95, 0.62], hspace=0.42,
                               left=0.07, right=0.98, top=0.93, bottom=0.05)
    plan = figure.add_subplot(grid[0])
    trace = figure.add_subplot(grid[1], sharex=plan)
    listing = figure.add_subplot(grid[2])
    listing.axis("off")
    return figure, plan, trace, listing


def save_overview(run, path: Path, *, simulated: bool = True) -> Path:
    """A still of the run, drawn from what the system decided and nothing else.

    Reported findings and findings a plausibility check set aside are the two
    categories, and both exist whether the frames came from a scene or from a
    robot. Nothing here reads an answer key: a picture whose colours depend on
    ground truth is a picture that cannot be drawn on a real run, and drawing it
    anyway is how a real run ends up looking like it found nothing.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    suffix = unit_suffix(run.units).strip()
    figure, plan, trace, listing = _layout()

    def styles(finding):
        if finding.reported:
            return REPORTED_COLOUR, REPORTED_COLOUR, "white"
        return "none", SET_ASIDE_COLOUR, SET_ASIDE_COLOUR

    reported = len(run.reported_findings)
    aside = len(run.suppressed_findings)
    provenance = "simulated run" if simulated else "captured on a robot"
    _plan_panel(plan, run, styles,
                f"{run.scene_name}: {reported} "
                f"{'place' if reported == 1 else 'places'} to look at from "
                f"{run.frame_detections} detections"
                + (f", {aside} set aside" if aside else "")
                + f"  ({provenance})")
    plan.legend(handles=[
        Line2D([], [], color="#23dadb", linewidth=1.6, label="route walked"),
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=REPORTED_COLOUR, markeredgecolor=REPORTED_COLOUR,
               label="reported"),
        Line2D([], [], marker="o", linestyle="none", markersize=9, markerfacecolor="none",
               markeredgecolor=SET_ASIDE_COLOUR, label="set aside, not deleted")],
        loc="lower right", fontsize=8)
    _ambient_panel(trace, run, suffix)
    lines = _detail_lines(run, suffix,
                          lambda finding: "" if finding.reported
                          else f"set aside: {finding.suppressed_short}")
    listing.text(0.0, 1.0, "\n".join(lines) or "nothing was found on this route",
                 transform=listing.transAxes, va="top", ha="left", fontsize=8.5,
                 family="monospace", color="#2d3340")
    return _write_figure(figure, path)


def save_scored_overview(run, score, path: Path) -> Path:
    """The same route, coloured by the injected truth. Only a fixture has one.

    This is an evaluation artefact, not the picture to show anyone: it exists so
    that a synthetic run can be checked against its own answer key. `inspect`
    writes it; a live run cannot and does not.
    """
    from matplotlib.lines import Line2D

    suffix = unit_suffix(run.units).strip()
    kinds = {match["finding_id"]: (match["kind"], match["truth_id"])
             for match in score.summary()["matches"]}
    figure, plan, trace, listing = _layout()

    def styles(finding):
        kind, _ = kinds.get(finding.finding_id, ("unmatched", None))
        if kind == "target":
            return TRUTH_COLOUR, TRUTH_COLOUR, "white"
        return WRONG_COLOUR, WRONG_COLOUR, "white"

    real = sum(1 for kind, _ in kinds.values() if kind == "target")
    _plan_panel(plan, run, styles,
                f"{run.scene_name} scored against the injected truth: {real} of "
                f"{len(run.findings)} places are real targets  (simulated run; a run on a "
                f"robot has no truth to score against)")
    plan.legend(handles=[
        Line2D([], [], color="#23dadb", linewidth=1.6, label="route walked"),
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=TRUTH_COLOUR, markeredgecolor=TRUTH_COLOUR,
               label="an injected target"),
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor=WRONG_COLOUR, markeredgecolor=WRONG_COLOUR,
               label="a distractor or nothing injected")],
        loc="lower right", fontsize=8)
    _ambient_panel(trace, run, suffix)

    def note(finding):
        kind, truth_id = kinds.get(finding.finding_id, ("unmatched", None))
        label = truth_id or "nothing injected here"
        return (f"{label} [{kind}]"
                + ("" if finding.reported else "   set aside by the height band"))
    listing.text(0.0, 1.0, "\n".join(_detail_lines(run, suffix, note)),
                 transform=listing.transAxes, va="top", ha="left", fontsize=8.5,
                 family="monospace", color="#2d3340")
    return _write_figure(figure, path)
