#!/usr/bin/env python3
"""Detect doors and show camera-relative clearance from live or recorded RGB-D."""

import argparse
import hashlib
from math import isfinite
from pathlib import Path
from time import perf_counter


MIN_DETECTION_SCORE = 0.70


class AnnotatedVideo:
    def __init__(self, cv2, path):
        self.cv2 = cv2
        self.path = path
        self.fps = 30
        self.writer = None
        self.start_ms = None
        self.next_frame = 0
        self.previous_image = None

    def write(self, image, timestamp_ms):
        if self.writer is None:
            height, width = image.shape[:2]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            codec = self.cv2.VideoWriter_fourcc(*"mp4v")
            with self.path.open("xb"):
                writer = self.cv2.VideoWriter(str(self.path), codec, self.fps, (width, height))
            if not writer.isOpened():
                writer.release()
                self.path.unlink(missing_ok=True)
                raise RuntimeError(f"Could not open MP4 for recording: {self.path}")
            self.writer = writer
            self.start_ms = timestamp_ms
            print(f"Recording: {self.path} | Press q or Esc to finish.", flush=True)

        frame_index = round((timestamp_ms - self.start_ms) * self.fps / 1000)
        # Fill gaps between processed frames to preserve the camera's elapsed time.
        while self.next_frame < frame_index:
            self.writer.write(self.previous_image)
            self.next_frame += 1
        if self.next_frame == frame_index:
            self.writer.write(image)
            self.next_frame += 1
        self.previous_image = image

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print(f"Video saved: {self.path}", flush=True)


def opening_width_cm(left_px, right_px, plane_depth_m, focal_length_px):
    return (right_px - left_px) * plane_depth_m / focal_length_px * 100


def refine_opening(np, depth_m, gap, reference_depth_m):
    """Find two supported foreground edges around a farther opening."""
    height, width = depth_m.shape
    box_width = gap[2] - gap[0]
    padding = max(12, round(box_width * 0.15))
    start = max(0, round(gap[0]) - padding)
    stop = min(width, round(gap[2]) + padding)
    middle = round((gap[0] + gap[2]) / 2) - start
    if not 5 <= middle <= stop - start - 5:
        return None

    # Avoid the top and bottom, where lintel and floor can obscure the sides.
    rows = sorted({
        round(gap[1] + fraction * (gap[3] - gap[1]))
        for fraction in np.linspace(0.20, 0.80, 9)
    })
    edges = []
    for y in rows:
        if not 0 <= y < height:
            continue
        values = depth_m[y, start:stop]
        near = (values > 0) & (np.abs(values - reference_depth_m) <= 0.35)
        runs = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(near, 5).all(axis=1))
        left_runs = runs[runs + 5 <= middle]
        right_runs = runs[runs >= middle]
        if not left_runs.size or not right_runs.size:
            continue
        left = int(left_runs[-1]) + 5
        right = int(right_runs[0])
        between = values[left:right]
        if between.size < box_width * 0.45:
            continue
        far = np.isfinite(between) & (between > reference_depth_m + 0.35)
        if np.count_nonzero(far) < max(8, between.size * 0.15):
            continue
        edges.append((start + left, start + right, y))

    if len(edges) < 5:
        return None
    left_median, right_median = np.median([(left, right) for left, right, _ in edges], axis=0)
    tolerance = max(5, box_width * 0.06)
    consistent = [
        (left, right, y) for left, right, y in edges
        if abs(left - left_median) <= tolerance and abs(right - right_median) <= tolerance
    ]
    if len(consistent) < 5:
        return None
    left, right, row = min(
        consistent, key=lambda edge: abs(edge[0] - left_median) + abs(edge[1] - right_median)
    )
    return left, right, row, consistent, len(rows)


def clearance_status(distance_m, edge_rows, center_x, focal_length_px, required_cm):
    if distance_m > 1.0 + 1e-6:
        return None
    if not edge_rows:
        return "MEASUREMENT UNCERTAIN", None
    left = max(edge[0] for edge in edge_rows)
    right = min(edge[1] for edge in edge_rows)
    if right <= left:
        return "MEASUREMENT UNCERTAIN", None
    left_cm = opening_width_cm(left, center_x, distance_m, focal_length_px)
    right_cm = opening_width_cm(center_x, right, distance_m, focal_length_px)
    if left_cm + right_cm < required_cm:
        return "OPENING TOO NARROW", (left_cm, right_cm)
    if min(left_cm, right_cm) < required_cm / 2:
        return "ALIGNMENT NEEDED", (left_cm, right_cm)
    return "FORWARD WIDTH CLEAR", (left_cm, right_cm)


def draw_clearance(cv2, np, image, status, edge_rows, center_x, row, distance_m, sides_cm):
    colors = {
        "FORWARD WIDTH CLEAR": (0, 210, 0),
        "ALIGNMENT NEEDED": (0, 165, 255),
        "OPENING TOO NARROW": (0, 0, 255),
        "MEASUREMENT UNCERTAIN": (180, 180, 180),
    }
    color = colors[status]
    if sides_cm is not None:
        outline = [(left, y) for left, _, y in edge_rows]
        outline += [(right, y) for _, right, y in reversed(edge_rows)]
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(outline, dtype=np.int32)], 1)
        if status == "FORWARD WIDTH CLEAR":
            selected = mask.astype(bool)
            image[selected] = np.rint(image[selected] * 0.5 + np.array(color) * 0.5).astype(np.uint8)
        cv2.polylines(image, [np.array(outline, dtype=np.int32)], True, color, 2)
        cv2.drawMarker(image, (round(center_x), row), (255, 255, 255), cv2.MARKER_CROSS, 17, 2)
    cv2.rectangle(image, (0, 32), (image.shape[1], 59), (0, 0, 0), -1)
    cv2.putText(image, f"{status} | {distance_m:.3f} m",
                (10, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 1)


def overlap_area(first, second):
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def remove_overlapping_boxes(detections):
    """Keep the larger box when it covers at least 20% of the smaller box."""
    ranked = [(overlap_area(box, box), box, score) for box, score in detections]
    ranked.sort(key=lambda item: (item[0], item[2]), reverse=True)
    kept = []
    for area, box, score in ranked:
        if area > 0 and all(overlap_area(box, other) < 0.20 * area for other, _ in kept):
            kept.append((box, score))
    return kept


def detect_doorway(prediction, classes):
    doors, openings = [], []
    accepted = prediction["scores"] >= MIN_DETECTION_SCORE
    for box, label, score in zip(prediction["boxes"][accepted].cpu().tolist(),
                                 prediction["labels"][accepted].cpu().tolist(),
                                 prediction["scores"][accepted].cpu().tolist()):
        if classes[label] == "doorway":
            doors.append((box, score))
        elif classes[label] == "opening":
            openings.append((box, score))

    doors = remove_overlapping_boxes(doors)
    openings = remove_overlapping_boxes(openings)
    candidates = []
    for gap, gap_score in openings:
        gap_area = overlap_area(gap, gap)
        for door, door_score in doors:
            if overlap_area(door, gap) >= 0.85 * gap_area:
                candidates.append((gap_score * door_score, door, gap))
    return doors, max(candidates, key=lambda item: item[0], default=None)


def automatic_edges(np, depth_m, gap):
    width = gap[2] - gap[0]
    mid_y = round((gap[1] + gap[3]) / 2)
    half_height = max(4, round((gap[3] - gap[1]) * 0.18))
    image_height, image_width = depth_m.shape
    top, bottom = max(0, mid_y - half_height), min(image_height, mid_y + half_height)
    left, right = round(gap[0]), round(gap[2])
    inner = max(2, round(width * 0.02))
    outer = max(inner + 6, round(width * 0.12))
    strips = [
        depth_m[top:bottom, max(0, left - outer):max(0, left - inner)],
        depth_m[top:bottom, min(image_width, right + inner):min(image_width, right + outer)],
    ]
    seeds = []
    for strip in strips:
        valid = strip[np.isfinite(strip) & (strip > 0)]
        if valid.size < max(12, strip.size * 0.20):
            continue
        anchor = float(np.percentile(valid, 30))
        surface = valid[np.abs(valid - anchor) <= 0.15]
        if surface.size >= max(12, valid.size * 0.25):
            seeds.append(float(np.median(surface)))

    candidates = []
    for seed in seeds:
        refined = refine_opening(np, depth_m, gap, seed)
        if refined is None:
            continue
        _, _, _, rows, _ = refined
        left_samples, right_samples = [], []
        for x_left, x_right, y in rows:
            for patch, samples in (
                (depth_m[y, max(0, x_left - 8):x_left], left_samples),
                (depth_m[y, x_right:min(image_width, x_right + 8)], right_samples),
            ):
                usable = patch[np.isfinite(patch) & (patch > 0) & (np.abs(patch - seed) <= 0.35)]
                if usable.size >= 4:
                    samples.append(float(np.median(usable)))
        if min(len(left_samples), len(right_samples)) < 5:
            continue
        left_depth, right_depth = float(np.median(left_samples)), float(np.median(right_samples))
        if abs(left_depth - right_depth) <= 0.20:
            candidates.append((refined, (left_depth + right_depth) / 2))

    if not candidates:
        return None
    return max(candidates, key=lambda item: (len(item[0][3]), -item[1]))


def draw_result(cv2, np, image, detection, depth_m, intrinsics, required_width):
    doors, opening = detection
    header = "No doorway detected"
    for door, score in doors:
        dx1, dy1, dx2, dy2 = map(round, door)
        cv2.rectangle(image, (dx1, dy1), (dx2, dy2), (255, 170, 0), 2)
        cv2.putText(image, f"Doorway {score:.2f}", (dx1, max(78, dy1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 170, 0), 1)
    if doors:
        header = "Doorway detected | no opening confirmed"
    if opening is not None:
        _, _, gap = opening
        gx1, gy1, gx2, gy2 = map(round, gap)
        cv2.rectangle(image, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
        header = "Opening detected | depth uncertain"
        result = None
        if depth_m is not None and gap[0] > 2 and gap[2] < image.shape[1] - 3:
            result = automatic_edges(np, depth_m, gap)
        if result:
            (left, right, row, rows, _), distance = result
            cm = opening_width_cm(left, right, distance, intrinsics.fx)
            header = f"Width {cm:.1f} cm | Distance {distance:.3f} m"
            decision = clearance_status(distance, rows, intrinsics.ppx, intrinsics.fx, required_width)
            if decision is not None:
                status, sides = decision
                draw_clearance(cv2, np, image, status, rows, intrinsics.ppx, row, distance, sides)
                if sides is not None:
                    header += f" | L {sides[0]:.1f} R {sides[1]:.1f} cm"
            cv2.line(image, (left, row), (right, row), (0, 165, 255), 2)
    cv2.rectangle(image, (0, 0), (image.shape[1], 31), (0, 0, 0), -1)
    cv2.putText(image, header, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, help="Replay a recording instead of using the D435i")
    parser.add_argument("--save-video", type=Path, help="Save the annotated display to an MP4 file")
    parser.add_argument("--weights", type=Path, default=Path("runs/v12/doorway_model.pth"))
    parser.add_argument("--check-weights", action="store_true",
                        help="Print the selected checkpoint path and SHA-256, then exit")
    parser.add_argument("--required-width-cm", type=float)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"weights not found: {args.weights}")
    args.weights = args.weights.resolve()
    if args.check_weights:
        digest = hashlib.sha256()
        try:
            with args.weights.open("rb") as weights_file:
                for chunk in iter(lambda: weights_file.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as error:
            parser.error(f"could not read weights: {error}")
        print(f"Weights: {args.weights}\nSHA-256: {digest.hexdigest()}")
        return
    if args.required_width_cm is None or not isfinite(args.required_width_cm) or args.required_width_cm <= 0:
        parser.error("--required-width-cm must be a finite positive width")
    if args.recording is not None and not args.recording.is_file():
        parser.error(f"recording not found: {args.recording}")
    if args.save_video is not None:
        if args.save_video.suffix.lower() != ".mp4":
            parser.error("--save-video requires a path ending in .mp4")
        args.save_video = args.save_video.resolve()
        if args.save_video.exists():
            parser.error(f"video already exists: {args.save_video}")

    import cv2
    import numpy as np
    import pyrealsense2 as rs
    import torch
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_320_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms.functional import to_tensor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    )
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, len(classes))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    print(f"Source: {args.recording or 'D435i'} | Model: {args.weights} | "
          f"{device} | Min score: {MIN_DETECTION_SCORE:.2f}", flush=True)

    pipeline = rs.pipeline()
    config = rs.config()
    if args.recording is not None:
        config.enable_device_from_file(str(args.recording.resolve()), repeat_playback=False)
    else:
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    profile = pipeline.start(config)
    window = "Doorway clearance | Q or ESC to close"
    video = AnnotatedVideo(cv2, args.save_video) if args.save_video is not None else None
    count = 0
    start = perf_counter()
    last_image = None
    try:
        playback = None
        if args.recording is not None:
            playback = profile.get_device().as_playback()
            playback.set_real_time(False)
        align = rs.align(rs.stream.color)
        with torch.inference_mode():
            while True:
                received, frames = pipeline.try_wait_for_frames(1500)
                if not received and playback is not None and playback.current_status() == rs.playback_status.stopped:
                    if last_image is not None:
                        print("Playback finished. Press any key to close.", flush=True)
                        cv2.waitKey(0)
                    break
                if not received:
                    raise RuntimeError("Camera or recording stopped delivering frames.")

                aligned = align.process(frames) if frames.get_depth_frame() else frames
                color = aligned.get_color_frame()
                depth = aligned.get_depth_frame()
                if not color:
                    continue
                color_data = np.asanyarray(color.get_data())
                if color.profile.format() == rs.format.rgb8:
                    image = cv2.cvtColor(color_data, cv2.COLOR_RGB2BGR)
                elif color.profile.format() == rs.format.bgr8:
                    image = color_data.copy()
                else:
                    raise RuntimeError(f"Unsupported color format: {color.profile.format()}")

                tensor = to_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).to(device)
                detection = detect_doorway(model([tensor])[0], classes)
                depth_m = None
                if depth:
                    depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * depth.get_units()
                intrinsics = color.profile.as_video_stream_profile().get_intrinsics()
                draw_result(cv2, np, image, detection, depth_m, intrinsics, args.required_width_cm)
                count += 1
                elapsed = max(perf_counter() - start, 0.001)
                cv2.putText(image, f"{count / elapsed:.1f} processed FPS",
                            (10, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                if video is not None:
                    video.write(image, color.get_timestamp())
                cv2.imshow(window, image)
                last_image = image
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        if video is not None:
            video.close()
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
