import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def write_case(path, a, b):
    m, k = a.shape
    _, n = b.shape
    with open(path, "w", encoding="utf-8") as file:
        file.write(f"{m} {k} {n}\n")
        for row in a:
            file.write(" ".join(f"{value:.9g}" for value in row) + "\n")
        for row in b:
            file.write(" ".join(f"{value:.9g}" for value in row) + "\n")


def read_result(path):
    values = np.loadtxt(path, skiprows=1, dtype=np.float64)
    with open(path, encoding="utf-8") as file:
        m, n = map(int, file.readline().split())
    return values.reshape(m, n)


def check_example(binary, directory):
    input_path = Path(__file__).resolve().parents[1] / "data" / "example.txt"
    output_path = directory / "example-output.txt"
    expected = np.array([[58.0, 64.0], [139.0, 154.0]])
    for mode in ("naive", "tiled"):
        subprocess.run(
            [
                binary,
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--mode",
                mode,
                "--warmup",
                "1",
                "--repeat",
                "3",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        result = read_result(output_path)
        if not np.array_equal(result, expected):
            raise RuntimeError(f"Example result differs in mode={mode}")
        print(f"OK: assignment example, mode={mode}")


def check_case(binary, directory, m, k, n, seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-2.0, 2.0, size=(m, k)).astype(np.float32)
    b = rng.uniform(-2.0, 2.0, size=(k, n)).astype(np.float32)
    input_path = directory / "input.txt"
    output_path = directory / "output.txt"
    write_case(input_path, a, b)

    reference = a.astype(np.float64) @ b.astype(np.float64)
    sum_abs = np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64))
    u = 2.0**-24
    q = 2.0 * k * u
    gamma = q / (1.0 - q)
    tolerance = gamma * sum_abs + 8.0 * np.finfo(np.float64).eps * np.maximum.reduce(
        [np.ones_like(reference), np.abs(reference), sum_abs]
    )

    commands = [("naive", 16)] + [("tiled", tile) for tile in (8, 16, 32)]
    for mode, tile in commands:
        subprocess.run(
            [
                binary,
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--mode",
                mode,
                "--tile",
                str(tile),
                "--warmup",
                "1",
                "--repeat",
                "3",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        result = read_result(output_path)
        if result.shape != reference.shape or np.any(np.abs(result - reference) > tolerance):
            raise RuntimeError(f"Failed: {m}x{k} * {k}x{n}, mode={mode}, tile={tile}")
        print(f"OK: {m}x{k} * {k}x{n}, mode={mode}, tile={tile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", help="Path to build/submission")
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        check_example(binary, directory)
        check_case(binary, directory, 2, 3, 2, 1)
        check_case(binary, directory, 19, 11, 23, 2)
        check_case(binary, directory, 127, 65, 257, 3)

    print("All matrix tests passed.")


if __name__ == "__main__":
    main()
