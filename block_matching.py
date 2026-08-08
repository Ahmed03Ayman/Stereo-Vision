from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_grayscale_image(path: str | Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32)


def _box_sum(image: np.ndarray, window_size: int) -> np.ndarray:
    pad = window_size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad)), mode="edge")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")

    h, w = image.shape
    y0 = np.arange(h)[:, None]
    x0 = np.arange(w)[None, :]
    y1 = y0 + window_size
    x1 = x0 + window_size

    return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]


def block_matching_disparity(
    left: np.ndarray,
    right: np.ndarray,
    window_size: int,
    cost: str = "sad",
    max_disparity: int | None = None,
) -> np.ndarray:
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("left and right must be 2D grayscale arrays.")
    if left.shape != right.shape:
        raise ValueError("left and right must have the same shape.")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be odd and positive.")
    if cost not in {"sad", "ssd"}:
        raise ValueError("cost must be one of: sad, ssd.")

    h, w = left.shape
    if max_disparity is None:
        max_disparity = w - 1
    max_disparity = int(max(0, min(max_disparity, w - 1)))

    best_cost = np.full((h, w), np.inf, dtype=np.float64)
    best_disp = np.zeros((h, w), dtype=np.float32)
    full_window = float(window_size * window_size)

    for d in range(max_disparity + 1):
        diff = np.zeros((h, w), dtype=np.float32)
        valid = np.zeros((h, w), dtype=np.float32)

        if d == 0:
            diff[:, :] = left - right
            valid[:, :] = 1.0
        else:
            diff[:, d:] = left[:, d:] - right[:, : w - d]
            valid[:, d:] = 1.0

        pixel_cost = np.abs(diff) if cost == "sad" else diff * diff

        cost_sum = _box_sum(pixel_cost, window_size)
        valid_sum = _box_sum(valid, window_size)
        cost_sum[valid_sum < full_window] = np.inf

        better = cost_sum < best_cost
        best_cost[better] = cost_sum[better]
        best_disp[better] = d

    best_disp[~np.isfinite(best_cost)] = 0.0
    return best_disp


def compute_six_maps(
    left: np.ndarray,
    right: np.ndarray,
    window_sizes: tuple[int, int, int] = (1, 5, 9),
    max_disparity: int | None = None,
) -> dict[tuple[str, int], np.ndarray]:
    result: dict[tuple[str, int], np.ndarray] = {}
    for w in window_sizes:
        result[("sad", w)] = block_matching_disparity(
            left, right, window_size=w, cost="sad", max_disparity=max_disparity
        )
        result[("ssd", w)] = block_matching_disparity(
            left, right, window_size=w, cost="ssd", max_disparity=max_disparity
        )
    return result


def save_and_plot_block_maps(
    maps: dict[tuple[str, int], np.ndarray], output_dir: Path, show: bool
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    vmax = max(float(np.max(m)) for m in maps.values())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    costs = ("sad", "ssd")
    windows = (1, 5, 9)

    for r, cost_name in enumerate(costs):
        for c, w in enumerate(windows):
            disp = maps[(cost_name, w)]
            ax = axes[r, c]
            im = ax.imshow(disp, cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(f"{cost_name.upper()} - window {w}")
            ax.axis("off")
            plt.imsave(output_dir / f"disparity_{cost_name}_w{w}.png", disp, cmap="magma")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label="Disparity (pixels)")
    fig.savefig(output_dir / "six_disparity_maps.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def dp_scanline_alignment(
    left_row: np.ndarray,
    right_row: np.ndarray,
    sigma: float = 2.0,
    c0: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    left_row = left_row.astype(np.float64, copy=False)
    right_row = right_row.astype(np.float64, copy=False)
    n = left_row.shape[0]
    m = right_row.shape[0]

    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    if c0 < 0:
        raise ValueError("c0 must be non-negative.")

    d = (left_row[:, None] - right_row[None, :]) ** 2 / (sigma * sigma)

    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0
    D[1:, 0] = np.arange(1, n + 1, dtype=np.float64) * c0
    D[0, 1:] = np.arange(1, m + 1, dtype=np.float64) * c0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(
                D[i - 1, j - 1] + d[i - 1, j - 1],
                D[i - 1, j] + c0,
                D[i, j - 1] + c0,
            )

    left_disp = np.zeros(n, dtype=np.float32)
    right_disp = np.zeros(m, dtype=np.float32)
    path: list[tuple[int, int]] = [(n, m)]
    i, j = n, m

    while i > 0 or j > 0:
        diag = D[i - 1, j - 1] if i > 0 and j > 0 else np.inf
        up = D[i - 1, j] if i > 0 else np.inf
        left = D[i, j - 1] if j > 0 else np.inf

        if diag <= up and diag <= left:
            disp = float(abs(i - j))
            left_disp[i - 1] = disp
            right_disp[j - 1] = disp
            i -= 1
            j -= 1
        elif up <= left:
            left_disp[i - 1] = 0.0
            i -= 1
        else:
            right_disp[j - 1] = 0.0
            j -= 1

        path.append((i, j))

    path.reverse()
    return left_disp, right_disp, D, path


def backtrack_bonus_path(
    D: np.ndarray,
) -> tuple[list[tuple[int, int]], list[str]]:
    """
    Backtrack from D(N, N) to (1, 1) for the bonus alignment visualization.

    Returns:
      path: sequence of (i, j) matrix indices from (N, N) down to (1, 1)
      moves: one per segment, each in {"vertical", "horizontal", "diagonal"}
    """
    n = D.shape[0] - 1
    m = D.shape[1] - 1
    i, j = n, m

    path: list[tuple[int, int]] = [(i, j)]
    moves: list[str] = []

    while i > 1 or j > 1:
        diag = D[i - 1, j - 1] if i > 1 and j > 1 else np.inf
        up = D[i - 1, j] if i > 1 else np.inf
        left = D[i, j - 1] if j > 1 else np.inf

        if diag <= up and diag <= left:
            i, j = i - 1, j - 1
            moves.append("diagonal")
        elif up <= left:
            i = i - 1
            moves.append("vertical")
        else:
            j = j - 1
            moves.append("horizontal")

        path.append((i, j))

    return path, moves


def dp_disparity_maps(
    left: np.ndarray,
    right: np.ndarray,
    sigma: float = 2.0,
    c0: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("left and right must be 2D grayscale arrays.")
    if left.shape != right.shape:
        raise ValueError("left and right must have the same shape.")

    h, w = left.shape
    left_map = np.zeros((h, w), dtype=np.float32)
    right_map = np.zeros((h, w), dtype=np.float32)

    for r in range(h):
        row_left_disp, row_right_disp, _, _ = dp_scanline_alignment(
            left[r], right[r], sigma=sigma, c0=c0
        )
        left_map[r] = row_left_disp
        right_map[r] = row_right_disp

    return left_map, right_map


def save_and_plot_dp_maps(
    left_disp: np.ndarray, right_disp: np.ndarray, output_dir: Path, show: bool
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    vmax = float(max(np.max(left_disp), np.max(right_disp)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    im0 = axes[0].imshow(left_disp, cmap="magma", vmin=0, vmax=vmax)
    axes[0].set_title("Dynamic Programming - Left disparity")
    axes[0].axis("off")

    axes[1].imshow(right_disp, cmap="magma", vmin=0, vmax=vmax)
    axes[1].set_title("Dynamic Programming - Right disparity")
    axes[1].axis("off")

    fig.colorbar(im0, ax=axes.ravel().tolist(), shrink=0.8, label="Disparity (pixels)")
    fig.savefig(output_dir / "dp_disparity_maps.png", dpi=150)
    plt.imsave(output_dir / "dp_left_disparity.png", left_disp, cmap="magma")
    plt.imsave(output_dir / "dp_right_disparity.png", right_disp, cmap="magma")

    if show:
        plt.show()
    plt.close(fig)


def save_scanline_alignment_plot(
    left_row: np.ndarray,
    right_row: np.ndarray,
    path: list[tuple[int, int]],
    moves: list[str],
    output_path: Path,
    show: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_title("Bonus: alignment path from D(N,N) to (1,1)")
    ax.set_xlabel("Ir index (horizontal)")
    ax.set_ylabel("Il index (vertical)")

    move_to_color = {
        "vertical": "tab:red",
        "horizontal": "tab:orange",
        "diagonal": "tab:blue",
    }
    move_to_label = {
        "vertical": "Vertical: skip Il pixel",
        "horizontal": "Horizontal: skip Ir pixel",
        "diagonal": "Diagonal: matched pixels",
    }
    drawn_labels: set[str] = set()

    for k, move in enumerate(moves):
        i0, j0 = path[k]
        i1, j1 = path[k + 1]
        label = move_to_label[move] if move not in drawn_labels else None
        drawn_labels.add(move)
        ax.plot([j0, j1], [i0, i1], color=move_to_color[move], linewidth=2.0, label=label)

    ax.scatter([path[0][1]], [path[0][0]], color="black", s=30, zorder=3, label="Start D(N,N)")
    ax.scatter([path[-1][1]], [path[-1][0]], color="green", s=30, zorder=3, label="End (1,1)")

    ax.set_xlim(1, len(right_row))
    ax.set_ylim(1, len(left_row))
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assignment 3 stereo disparity (Block Matching + Dynamic Programming)."
    )
    parser.add_argument("--left", required=True, help="Path to left image")
    parser.add_argument("--right", required=True, help="Path to right image")
    parser.add_argument(
        "--method",
        choices=("block", "dp", "both"),
        default="both",
        help="Which algorithm(s) to run",
    )
    parser.add_argument(
        "--max-disparity",
        type=int,
        default=64,
        help="Maximum searched disparity in block matching (default: 64)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=2.0,
        help="Pixel noise sigma in DP matching cost (default: 2)",
    )
    parser.add_argument(
        "--c0",
        type=float,
        default=1.0,
        help="DP skip cost for occlusions (default: 1)",
    )
    parser.add_argument(
        "--plot-alignment-row",
        type=int,
        default=None,
        help="Optional row index to save DP alignment-path plot for bonus part",
    )
    parser.add_argument(
        "--output-dir",
        default="stereo_outputs",
        help="Output directory for disparity maps",
    )
    parser.add_argument("--show", action="store_true", help="Display plots")
    args = parser.parse_args()

    left = load_grayscale_image(args.left)
    right = load_grayscale_image(args.right)

    out_dir = Path(args.output_dir)
    generated: list[str] = []

    if args.method in ("block", "both"):
        block_maps = compute_six_maps(left, right, max_disparity=args.max_disparity)
        block_out = out_dir / "block_matching"
        save_and_plot_block_maps(block_maps, block_out, show=args.show)
        generated.append(str(block_out))

    if args.method in ("dp", "both"):
        left_dp, right_dp = dp_disparity_maps(left, right, sigma=args.sigma, c0=args.c0)
        dp_out = out_dir / "dynamic_programming"
        save_and_plot_dp_maps(left_dp, right_dp, dp_out, show=args.show)
        generated.append(str(dp_out))

        if args.plot_alignment_row is not None:
            row = int(np.clip(args.plot_alignment_row, 0, left.shape[0] - 1))
            _, _, D, _ = dp_scanline_alignment(left[row], right[row], sigma=args.sigma, c0=args.c0)
            path, moves = backtrack_bonus_path(D)
            save_scanline_alignment_plot(
                left[row],
                right[row],
                path,
                moves,
                dp_out / f"alignment_row_{row}.png",
                show=args.show,
            )

    print("Saved outputs to:")
    for p in generated:
        print(f"- {Path(p).resolve()}")


if __name__ == "__main__":
    main()
