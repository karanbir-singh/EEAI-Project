# Inference script for multi-person UWB radar localization.
#
# Input:  .npy file of shape (T, 6, 3, 120, 2)
#         T frames × 6 radars × 3 antennas × 120 range bins × [I, Q]
# Output: .jsonl file, one record per frame: {"frame": t, "localizations": [[x, y], ...]}
#
# Usage:
#   python submission/code.py --input-path <input.npy> --output-path <output.jsonl>

import argparse
import json
import sys
from pathlib import Path
from itertools import combinations, permutations

import numpy as np
import tensorflow as tf

# Radar configuration
BINS_OFFSET = 5
BINS_LIMIT = 48

# EMA Decluttering alpha
DECLUTTER_ALPHA = 0.05

# Normalization statistics used by the trained model.
MEAN_AMP = 2.5036213397979736
STD_AMP = 1.151618480682373

# Room size
ROOM_X_MAX = 4.79
ROOM_Y_MAX = 7.19

# Post processing configuration
CONFIDENCE_THRESHOLD = 0.75
SMOOTH_DETECTION_THRESHOLD = 0.3
SMOOTH_NEW_TRACK_THRESHOLD = 0.3
SMOOTH_MATCH_DISTANCE = 1.0
SMOOTH_POSITION_ALPHA = 0.4
SMOOTH_CONFIDENCE_ALPHA = 0.3
SMOOTH_MAX_MISSES = 5


class Preprocessor:
    """Raw CIR preprocessing with persistent EMA declutter state"""

    def __init__(self):
        self.background = None

    def process_frame(self, raw_frame):
        """Convert one raw frame of shape (6,3,120,2) to model input shape (18,43,3)"""

        # Keep the room limited range bins and reconstruct complex I + jQ
        sliced = raw_frame[:, :, BINS_OFFSET:BINS_LIMIT, :].astype(np.float32)
        complex_frame = (sliced[..., 0] + 1j * sliced[..., 1]).astype(np.complex64)

        # Adaptive EMA decluttering. The first frame initializes the background,
        # reproducing the training preprocessing exactly (first output is zero)
        if self.background is None:
            self.background = complex_frame.copy()

        self.background = (DECLUTTER_ALPHA * complex_frame + (1.0 - DECLUTTER_ALPHA) * self.background)
        decluttered = complex_frame - self.background

        # Flatten 6 radars x 3 antennas into 18.
        decluttered = decluttered.reshape(18, BINS_LIMIT - BINS_OFFSET)

        # Amp and phase encoding: normalized log-amplitude, sin and cos of phase.
        amplitude = np.abs(decluttered)
        norm_amp = (np.log1p(amplitude) - MEAN_AMP) / STD_AMP
        phase = np.angle(decluttered)

        encoded = np.stack(
            (norm_amp, np.sin(phase), np.cos(phase)),
            axis=-1,
        ).astype(np.float32, copy=False)

        return encoded

class Localizer:
    """Load submission/model.tflite and run one fixed batch INT8 inference"""

    def __init__(self, model_path):
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()

        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()
        self.input_detail = input_details[0]
        self.output_detail = output_details[0]

    @staticmethod
    def quantize(values, detail):
        """Quantization of values"""
        
        # Quantization params
        params = detail["quantization_parameters"]
        scale = float(np.asarray(params["scales"])[0])
        zero_point = float(np.asarray(params["zero_points"])[0])
        
        # Quantized values
        quantized = np.rint(values / scale + zero_point)
        limits = np.iinfo(detail["dtype"])
        return np.clip(quantized, limits.min, limits.max).astype(detail["dtype"])

    @staticmethod
    def dequantize(values, detail):
        """Dequantization of values"""
        
        # Quantization params
        params = detail["quantization_parameters"]
        scale = float(np.asarray(params["scales"])[0])
        zero_point = np.asarray(params["zero_points"])[0]
        
        # Dequantized values
        return (values.astype(np.float32) - int(zero_point)) * scale

    def predict(self, encoded_frame):
        """Return four decoded [x, y, confidence] slots for one frame"""
        
        # Quantize input
        q_input = self.quantize(encoded_frame[None, ...], self.input_detail)
        self.interpreter.set_tensor(self.input_detail["index"], q_input)

        # Model execution
        self.interpreter.invoke()

        # Dequantize output
        q_output = self.interpreter.get_tensor(self.output_detail["index"])
        prediction = self.dequantize(q_output, self.output_detail)[0]

        # The network predicts normalized room fractions: convert to metres
        prediction[:, 0] *= ROOM_X_MAX
        prediction[:, 1] *= ROOM_Y_MAX
        return prediction


class Postprocessor:
    """Post processing"""

    def __init__(self):
        self.tracks = []

    @staticmethod
    def gated_assignment(cost, max_distance):
        """
        Maximize valid matches first, then minimize total match distance
        
        This is necessary because the model output is an unordered set and 
        we should assign the correct detection to the correct person
        """
        n_tracks, n_detections = cost.shape

        for match_count in range(min(n_tracks, n_detections), 0, -1):
            best_pairs = None
            best_cost = np.inf

            for track_ids in combinations(range(n_tracks), match_count):
                for detection_ids in permutations(range(n_detections), match_count):
                    distances = [
                        cost[r, c] for r, c in zip(track_ids, detection_ids)
                    ]
                    if all(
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

    def update(self, raw_prediction):
        """Update temporal tracks and return one smoothed (4,3) prediction"""
        
        # Keep detections, even if with small confidence
        detections = [
            (raw_prediction[i, :2], float(raw_prediction[i, 2]))
            for i in range(raw_prediction.shape[0])
            if raw_prediction[i, 2] >= SMOOTH_DETECTION_THRESHOLD
        ]

        matched_tracks = set()
        matched_detections = set()

        # Smoothing process
        if self.tracks and detections:
            track_positions = np.asarray(
                [track["pos"] for track in self.tracks], dtype=np.float32
            )
            detection_positions = np.asarray(
                [detection[0] for detection in detections], dtype=np.float32
            )
            cost = np.linalg.norm(
                track_positions[:, None, :] - detection_positions[None, :, :],
                axis=-1,
            )

            for track_id, detection_id in self.gated_assignment(
                cost, SMOOTH_MATCH_DISTANCE
            ):
                det_xy, det_conf = detections[detection_id]
                track = self.tracks[track_id]
                track["pos"] = (
                    SMOOTH_POSITION_ALPHA * det_xy
                    + (1.0 - SMOOTH_POSITION_ALPHA) * track["pos"]
                )
                track["conf"] = (
                    SMOOTH_CONFIDENCE_ALPHA * det_conf
                    + (1.0 - SMOOTH_CONFIDENCE_ALPHA) * track["conf"]
                )
                track["misses"] = 0
                matched_tracks.add(track_id)
                matched_detections.add(detection_id)

        # Let existing tracks survive short missed, low confidence periods
        for track_id, track in enumerate(self.tracks):
            if track_id not in matched_tracks:
                track["misses"] += 1
                track["conf"] *= (1.0 - SMOOTH_CONFIDENCE_ALPHA)

        self.tracks = [
            track for track in self.tracks
            if track["misses"] <= SMOOTH_MAX_MISSES
        ]

        # Strong unmatched detections start new tracks
        for detection_id, (det_xy, det_conf) in enumerate(detections):
            if (
                detection_id not in matched_detections
                and det_conf >= SMOOTH_NEW_TRACK_THRESHOLD
            ):
                self.tracks.append(
                    {"pos": det_xy.copy(), "conf": det_conf, "misses": 0}
                )

        self.tracks.sort(key=lambda track: track["conf"], reverse=True)
        self.tracks = self.tracks[:4]

        smoothed = np.zeros((4, 3), dtype=np.float32)
        for i, track in enumerate(self.tracks):
            smoothed[i, :2] = track["pos"]
            smoothed[i, 2] = track["conf"]

        return smoothed


def prediction_to_localizations(prediction):
    """Convert one smoothed (4,3) prediction to valid [x,y] locations"""
    selected = prediction[prediction[:, 2] > CONFIDENCE_THRESHOLD, :2].copy()

    if selected.size == 0:
        return []

    selected[:, 0] = np.clip(selected[:, 0], 0.0, ROOM_X_MAX)
    selected[:, 1] = np.clip(selected[:, 1], 0.0, ROOM_Y_MAX)
    return [
        [round(float(x), 6), round(float(y), 6)]
        for x, y in selected
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inference script for multi-person UWB radar localization"
    )
    p.add_argument(
        "--input-path", required=True,
        help="Path to input .npy file of shape (T, 6, 3, 120, 2)"
    )
    p.add_argument(
        "--output-path", required=True,
        help="Path to write output .jsonl file"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Input path
    input_path = Path(args.input_path)
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    # Load data
    raw = np.load(input_path)
    T = raw.shape[0]

    # Check data format
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (6, 3, 120, 2):
        print(
            f"[ERROR] Expected input shape (T, 6, 3, 120, 2), got {raw.shape}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Prepare preprocessing, model and postprocessing
    model_path = Path(__file__).resolve().parent / "model.tflite"
    try:
        preprocessor = Preprocessor()
        localizer = Localizer(model_path)
        postprocessor = Postprocessor()
    except Exception as exc:
        print(f"[ERROR] Failed to initialize inference: {exc}", file=sys.stderr)
        sys.exit(1)

    # Output path
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as out_f:
        for t in range(T):
            # Frame preprocessing
            encoded_frame = preprocessor.process_frame(raw[t])
            
            # Prediction
            raw_prediction = localizer.predict(encoded_frame)
            
            # Prediction postprocessing
            smoothed_prediction = postprocessor.update(raw_prediction)
            localizations = prediction_to_localizations(smoothed_prediction)

            # Output
            record = {"frame": t, "localizations": localizations}
            out_f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
