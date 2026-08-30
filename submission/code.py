#!/usr/bin/env python3
"""Run the selected UWB localization model on one acquisition session."""

import argparse
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import tensorflow as tf


BINS_OFFSET = 5
BINS_LIMIT = 48
NUM_RADARS = 6
NUM_ANTENNAS = 3
NUM_SLOTS = 4
DECLUTTER_ALPHA = 0.05
RAW_FRAME_SHAPE = (NUM_RADARS, NUM_ANTENNAS, 120, 2)
MODEL_FRAME_SHAPE = (NUM_RADARS * NUM_ANTENNAS, BINS_LIMIT - BINS_OFFSET, 3)

# computed from training windows only
MEAN_AMP = 2.5073981285095215
STD_AMP = 1.1455795764923096

# convert normalized sigmoid coordinates back to metres
ROOM_X_MAX = 4.79
ROOM_Y_MAX = 7.19
CONFIDENCE_THRESHOLD = 0.75

# selected temporal post-processing policy
TRACK_DETECTION_THRESHOLD = 0.3
TRACK_MATCH_DISTANCE = 1.0
POSITION_ALPHA = 0.4
CONFIDENCE_ALPHA = 0.3
MAX_MISSES = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate up to four 2D person positions from UWB CIR data"
    )
    parser.add_argument(
        "--input-path",
        required=True,
        type=Path,
        help="Input .npy file with shape (T, 6, 3, 120, 2)",
    )
    parser.add_argument(
        "--output-path",
        required=True,
        type=Path,
        help="Destination .jsonl file",
    )
    return parser.parse_args()


def preprocess_session(radar_cir_iq: np.ndarray) -> np.ndarray:
    """Mirror the selected notebook preprocessing for one complete session."""
    radar_cir_iq = np.asarray(radar_cir_iq)
    if (
        radar_cir_iq.ndim != 5
        or tuple(radar_cir_iq.shape[1:]) != RAW_FRAME_SHAPE
    ):
        raise ValueError(
            f"Expected input shape (T, 6, 3, 120, 2), got {radar_cir_iq.shape}"
        )
    if not np.issubdtype(radar_cir_iq.dtype, np.number):
        raise TypeError(f"Expected numeric CIR data, got dtype {radar_cir_iq.dtype}")
    if len(radar_cir_iq) == 0:
        return np.empty((0, *MODEL_FRAME_SHAPE), dtype=np.float32)

    sliced = radar_cir_iq[..., BINS_OFFSET:BINS_LIMIT, :]  # discard direct coupling and distant bins
    complex_cir = (
        sliced[..., 0].astype(np.float32, copy=False)
        + 1j * sliced[..., 1].astype(np.float32, copy=False)
    ).astype(np.complex64, copy=False)

    background = complex_cir[0].copy()  # make the first decluttered frame exactly zero
    decluttered = np.empty_like(complex_cir, dtype=np.complex64)
    for frame in range(len(complex_cir)):
        background = (
            DECLUTTER_ALPHA * complex_cir[frame]
            + (1.0 - DECLUTTER_ALPHA) * background
        ).astype(np.complex64, copy=False)
        decluttered[frame] = complex_cir[frame] - background

    decluttered = decluttered.reshape(
        len(decluttered), *MODEL_FRAME_SHAPE[:2]
    )
    amplitude = np.abs(decluttered)
    normalized_amplitude = (  # reduce amplitude skew before standardization
        np.log1p(amplitude) - MEAN_AMP
    ) / STD_AMP
    phase = np.angle(decluttered)
    encoded = np.stack(
        (normalized_amplitude, np.sin(phase), np.cos(phase)), axis=-1
    )
    return encoded.astype(np.float32, copy=False)


def _per_tensor_quantization(tensor_detail: dict) -> tuple[float, int]:
    """Return the scale and zero point required by the selected model."""
    parameters = tensor_detail["quantization_parameters"]
    scales = parameters["scales"]
    zero_points = parameters["zero_points"]
    if len(scales) != 1 or len(zero_points) != 1 or float(scales[0]) <= 0:
        raise ValueError(
            "The selected model requires positive per-tensor quantization; "
            f"got scales={scales}, zero_points={zero_points}"
        )
    return float(scales[0]), int(zero_points[0])


def _quantize(values: np.ndarray, tensor_detail: dict) -> np.ndarray:
    """Map float values to the tensor's bounded integer representation."""
    scale, zero_point = _per_tensor_quantization(tensor_detail)
    quantized = np.rint(values / scale + zero_point)
    limits = np.iinfo(tensor_detail["dtype"])
    return np.clip(quantized, limits.min, limits.max).astype(
        tensor_detail["dtype"]
    )


def _dequantize(values: np.ndarray, tensor_detail: dict) -> np.ndarray:
    """Recover float values from one quantized output tensor."""
    scale, zero_point = _per_tensor_quantization(tensor_detail)
    return (values.astype(np.float32) - zero_point) * scale


def predict_int8(model_path: Path, inputs: np.ndarray) -> np.ndarray:
    """Run one conditional INT8 decision per frame and decode coordinates."""
    if len(inputs) == 0:
        return np.empty((0, NUM_SLOTS, 3), dtype=np.float32)

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 1 or len(output_details) != 1:
        raise ValueError(
            "Expected a model with exactly one input and one output, got "
            f"{len(input_details)} and {len(output_details)}"
        )
    input_detail = input_details[0]
    output_detail = output_details[0]

    expected_input_shape = (1, *MODEL_FRAME_SHAPE)  # IF gate is scalar per invocation
    if tuple(input_detail["shape"]) != expected_input_shape:
        raise ValueError(
            f"Expected model input {expected_input_shape}, "
            f"got {tuple(input_detail['shape'])}"
        )
    if tuple(output_detail["shape"]) != (1, NUM_SLOTS, 3):
        raise ValueError(
            f"Expected model output (1, {NUM_SLOTS}, 3), "
            f"got {tuple(output_detail['shape'])}"
        )
    if input_detail["dtype"] != np.int8 or output_detail["dtype"] != np.int8:
        raise TypeError(
            "The selected deployment model must use INT8 input and output"
        )

    outputs = np.empty((len(inputs), NUM_SLOTS, 3), dtype=np.float32)
    for frame_index, frame in enumerate(inputs):
        interpreter.set_tensor(
            input_detail["index"], _quantize(frame[np.newaxis], input_detail)
        )
        interpreter.invoke()
        quantized_output = interpreter.get_tensor(output_detail["index"])
        outputs[frame_index] = _dequantize(
            quantized_output, output_detail
        )[0]

    outputs[..., 0] *= ROOM_X_MAX
    outputs[..., 1] *= ROOM_Y_MAX
    return outputs


def _gated_assignment(cost: np.ndarray, max_distance: float) -> list[tuple[int, int]]:
    """Maximize valid matches, then minimize distance for at most four tracks."""
    track_count, detection_count = cost.shape
    for match_count in range(min(track_count, detection_count), 0, -1):
        best_pairs = None
        best_cost = np.inf
        for track_ids in combinations(range(track_count), match_count):
            for detection_ids in permutations(range(detection_count), match_count):
                distances = [
                    cost[track_id, detection_id]
                    for track_id, detection_id in zip(track_ids, detection_ids)
                ]
                if all(  # reject associations that would create implausible jumps
                    np.isfinite(distance) and distance <= max_distance
                    for distance in distances
                ):
                    total = float(sum(distances))
                    if total < best_cost:
                        best_cost = total
                        best_pairs = list(zip(track_ids, detection_ids))
        if best_pairs is not None:
            return best_pairs
    return []


def smooth_predictions(raw_predictions: np.ndarray) -> np.ndarray:
    """Track and smooth detections within this input session only."""
    tracks: list[dict] = []
    output = np.zeros_like(raw_predictions, dtype=np.float32)

    for frame_index, frame_predictions in enumerate(raw_predictions):
        detections = [  # low-confidence observations may update an existing track
            (slot[:2], float(slot[2]))
            for slot in frame_predictions
            if slot[2] >= TRACK_DETECTION_THRESHOLD
        ]

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        if tracks and detections:
            track_positions = np.array([track["position"] for track in tracks])
            detection_positions = np.array([item[0] for item in detections])
            cost = np.linalg.norm(  # all track-to-detection distances in metres
                track_positions[:, None, :] - detection_positions[None, :, :],
                axis=-1,
            )
            for track_index, detection_index in _gated_assignment(
                cost, TRACK_MATCH_DISTANCE
            ):
                position, confidence = detections[detection_index]
                track = tracks[track_index]
                track["position"] = (  # suppress frame-level localization jitter
                    POSITION_ALPHA * position
                    + (1.0 - POSITION_ALPHA) * track["position"]
                )
                track["confidence"] = (  # bridge short confidence dropouts
                    CONFIDENCE_ALPHA * confidence
                    + (1.0 - CONFIDENCE_ALPHA) * track["confidence"]
                )
                track["misses"] = 0
                matched_tracks.add(track_index)
                matched_detections.add(detection_index)

        for track_index, track in enumerate(tracks):
            if track_index not in matched_tracks:
                track["misses"] += 1
                track["confidence"] *= 1.0 - CONFIDENCE_ALPHA

        tracks = [  # discard tracks only after the allowed dropout interval
            track for track in tracks if track["misses"] <= MAX_MISSES
        ]
        for detection_index, (position, confidence) in enumerate(detections):
            if detection_index not in matched_detections:
                tracks.append(
                    {
                        "position": position.copy(),
                        "confidence": confidence,
                        "misses": 0,
                    }
                )

        tracks.sort(key=lambda track: track["confidence"], reverse=True)
        tracks = tracks[:NUM_SLOTS]
        for slot_index, track in enumerate(tracks):
            output[frame_index, slot_index, :2] = track["position"]
            output[frame_index, slot_index, 2] = track["confidence"]

    return output


def write_jsonl(output_path: Path, predictions: np.ndarray) -> None:
    """Write one bounded localization record for every input frame."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for frame_index, frame_predictions in enumerate(predictions):
            selected = frame_predictions[  # confidence is removed from graded output
                frame_predictions[:, 2] > CONFIDENCE_THRESHOLD, :2
            ].copy()
            if len(selected):
                selected[:, 0] = np.clip(selected[:, 0], 0.0, ROOM_X_MAX)
                selected[:, 1] = np.clip(selected[:, 1], 0.0, ROOM_Y_MAX)
            record = {
                "frame": frame_index,
                "localizations": selected.astype(np.float64).tolist(),
            }
            output_file.write(json.dumps(record, separators=(",", ":")) + "\n")


def main() -> None:
    args = parse_args()
    if not args.input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {args.input_path}")

    model_path = Path(__file__).resolve().with_name("model.tflite")  # independent of the current working directory
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    raw_session = np.load(args.input_path, allow_pickle=False)  # assignment input contains a numeric array only
    model_inputs = preprocess_session(raw_session)
    raw_predictions = predict_int8(model_path, model_inputs)
    smoothed_predictions = smooth_predictions(raw_predictions)
    write_jsonl(args.output_path, smoothed_predictions)


if __name__ == "__main__":
    main()
