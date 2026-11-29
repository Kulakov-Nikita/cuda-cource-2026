import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=127)
    parser.add_argument("--k", type=int, default=65)
    parser.add_argument("--n", type=int, default=257)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.m <= 0 or args.k <= 0 or args.n <= 0:
        raise SystemExit("M, K and N must be positive")

    rng = np.random.default_rng(args.seed)
    a = rng.uniform(-1.0, 1.0, size=(args.m, args.k)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(args.k, args.n)).astype(np.float32)

    with open(args.output, "w", encoding="utf-8") as file:
        file.write(f"{args.m} {args.k} {args.n}\n")
        for row in a:
            file.write(" ".join(f"{value:.9g}" for value in row) + "\n")
        for row in b:
            file.write(" ".join(f"{value:.9g}" for value in row) + "\n")


if __name__ == "__main__":
    main()
