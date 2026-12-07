import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import correlate

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)


def make_images(directory):
    images = {
        "small-2x2": np.array([[0, 255], [255, 0]], dtype=np.uint8),
        "small-1x7": np.arange(7, dtype=np.uint8).reshape(1, 7),
        "small-7x1": np.arange(7, dtype=np.uint8).reshape(7, 1),
        "constant": np.full((19, 13), 100, dtype=np.uint8),
    }

    vertical = np.zeros((17, 31), dtype=np.uint8)
    vertical[:, 15:] = 255
    images["vertical-step"] = vertical

    horizontal = np.zeros((23, 15), dtype=np.uint8)
    horizontal[11:, :] = 255
    images["horizontal-step"] = horizontal

    rng = np.random.default_rng(42)
    images["random-29x37"] = rng.integers(0, 256, size=(29, 37), dtype=np.uint8)

    paths = {}
    for name, pixels in images.items():
        path = directory / f"{name}.png"
        Image.fromarray(pixels).save(path)
        paths[name] = path

    return paths


def grayscale_reference(input_path):
    rgb = np.asarray(Image.open(input_path).convert("RGB"), dtype=np.uint32)
    gray = (299 * rgb[:, :, 0] + 587 * rgb[:, :, 1] + 114 * rgb[:, :, 2] + 500) // 1000
    return gray.astype(np.uint8)


def reference(gray):
    source = gray.astype(np.float32)
    gx = correlate(source, SOBEL_X, mode="constant", cval=0.0)
    gy = correlate(source, SOBEL_Y, mode="constant", cval=0.0)
    magnitude = np.sqrt(gx * gx + gy * gy)
    result = np.floor(np.clip(magnitude, 0.0, 255.0) + 0.5).astype(np.uint8)

    result[0, :] = 0
    result[-1, :] = 0
    result[:, 0] = 0
    result[:, -1] = 0

    if result.shape[0] < 3 or result.shape[1] < 3:
        result.fill(0)

    return result


def run(binary, input_path, output_path, mode, block, gray_path=None):
    command = [
        binary,
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--mode",
        mode,
        "--block",
        str(block),
        "--repeat",
        "2",
    ]

    if gray_path is not None:
        command.extend(["--gray-output", str(gray_path)])

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)
    return np.array(Image.open(output_path).convert("L"), dtype=np.uint8)


def compare(result, expected, name, mode, block):
    if result.shape != expected.shape:
        raise RuntimeError(
            f"{name}, mode={mode}, block={block}: "
            f"wrong shape {result.shape}, expected {expected.shape}"
        )

    errors = np.abs(result.astype(np.int16) - expected.astype(np.int16))
    mismatch_count = int(np.count_nonzero(errors))
    max_error = int(errors.max()) if errors.size else 0

    print(
        f"{name}, mode={mode}, block={block}: "
        f"max_error={max_error}, mismatched_pixels={mismatch_count}"
    )

    if mismatch_count != 0:
        raise RuntimeError(f"{name}: {mode} result differs from SciPy reference")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", help="Path to build/submission")
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        paths = make_images(directory)
        example = Path(__file__).resolve().parents[1] / "data" / "example.png"
        paths["color-example"] = example

        for name, input_path in paths.items():
            for block in (8, 16, 32):
                gray_path = directory / "gray.png"
                results = {}

                for mode in ("global", "shared", "shared_opt"):
                    output_path = directory / f"{mode}.png"
                    gray_output = gray_path if mode == "global" else None
                    results[mode] = run(
                        binary, input_path, output_path, mode, block, gray_output
                    )

                gray = np.array(Image.open(gray_path).convert("L"), dtype=np.uint8)
                expected_gray = grayscale_reference(input_path)
                expected = reference(gray)

                compare(gray, expected_gray, name, "grayscale", block)
                for mode, result in results.items():
                    compare(result, expected, name, mode, block)
                    if mode != "global":
                        compare(result, results["global"], name, f"{mode}/global", block)

    print("All Sobel tests passed.")


if __name__ == "__main__":
    main()
