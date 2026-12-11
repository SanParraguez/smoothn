# -*- coding: utf-8 -*-
"""Showcase examples of smoothing curves, surfaces, and vector fields.

Run all examples with ``python examples.py`` or one with
``python examples.py 1`` (choose a number from 1 to 7).
Matplotlib is needed to display the figures.
"""

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from smoothn import smoothn

mpl.rcParams["text.usetex"] = True
mpl.rcParams['text.latex.preamble'] = r'\usepackage{lmodern}\usepackage{amsmath}'
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['figure.dpi'] = 300
mpl.rcParams["font.family"] = "lmodern"
mpl.rcParams["font.size"] = 14


def _random(seed):
    """Return a repeatable random generator for an example."""
    return np.random.default_rng(1729 + seed)


def _smooth_components(*components, robust=False):
    """Smooth each component separately (the Python API accepts one array)."""
    return [smoothn(component, robust=robust) for component in components]


def example_1():
    """Smooth a noisy curve, with and without robust fitting."""
    rng = _random(1)
    x = np.linspace(0, 100, 2**8)
    y = np.cos(x / 10) + (x / 50) ** 2 + rng.normal(size=x.shape) / 8
    y[[70, 75, 80]] = [5.5, 5, 6]

    regular = smoothn(y)
    robust = smoothn(y, robust=True)

    fig, ax = plt.subplots(figsize=(16/3, 9/3), layout='tight')
    ax.plot(x, y, "k.", ms=4)
    ax.plot(x, regular, 'C1', linewidth=2.5, label='regular')
    ax.plot(x, robust, 'C0', linewidth=2.5, label='robust')
    ax.axis('off')
    ax.set_title("smoothn(x)", pad=20)
    ax.legend()

    # fig, axes = plt.subplots(1, 2, figsize=(8, 4.3), layout='constrained')
    # for ax, estimate, title in zip(
    #         axes, (regular, robust), ("Regular smoothing", "Robust smoothing")):
    #     ax.plot(x, y, "r.", markersize=4)
    #     ax.plot(x, estimate, "k", linewidth=2)
    #     ax.set_title(title)
    #     ax.set_box_aspect(1)
    fig.savefig('example_smoothn.png')
    plt.show()


def example_2():
    """Smooth a noisy surface."""
    rng = _random(2)
    points = np.arange(0, 1.0001, 0.02)
    x, y = np.meshgrid(points, points, indexing='xy')
    surface = np.exp(x + y) + np.sin((x - 2 * y) * 3)
    noisy = surface + rng.normal(size=surface.shape) * 0.5
    estimate = smoothn(noisy)

    fig = plt.figure(figsize=(7, 4))
    for index, values, title in (
            (1, noisy, "Noisy surface"), (2, estimate, "Smoothed surface")):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        ax.plot_surface(x, y, values, cmap="viridis")
        ax.set_zlim(0, 8)
        ax.set_xlim(1, 0)
        ax.set_ylim(0, 1)
        ax.set_title(title)
    fig.tight_layout()
    plt.show()


def _peaks(size):
    """Return the standard MATLAB ``peaks`` test surface."""
    points = np.linspace(-3, 3, size)
    x, y = np.meshgrid(points, points)
    return (3 * (1 - x) ** 2 * np.exp(-x**2 - (y + 1) ** 2)
            - 10 * (x / 5 - x**3 - y**5) * np.exp(-x**2 - y**2)
            - np.exp(-(x + 1) ** 2 - y**2) / 3)


def example_3():
    """Recover a noisy 2-D surface with randomly missing data and a hole."""
    rng = _random(3)
    size = 256
    actual = _peaks(size)
    corrupted = actual + rng.normal(size=actual.shape) * 2
    missing = rng.choice(corrupted.size, size=corrupted.size // 2, replace=False)
    corrupted.flat[missing] = np.nan
    corrupted[39:90, 139:190] = np.nan  # MATLAB rows 40:90, columns 140:190
    estimate = smoothn(corrupted)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    images = (
        (np.ma.masked_invalid(corrupted), "Noisy data with gaps"),
        (estimate, "Recovered data"),
        (actual, "Original surface"),
    )
    for ax, (values, title) in zip(axes, images):
        ax.imshow(values, origin="lower", cmap="viridis")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    plt.show()


def example_4():
    """Smooth a noisy 3-D volume and compare its middle slice."""
    rng = _random(4)
    points = np.arange(-2, 2.01, 0.2)
    x, y, z = np.meshgrid(points, points, points)
    noisy = x * np.exp(-x**2 - y**2 - z**2) + rng.normal(size=x.shape) * 0.06
    estimate = smoothn(noisy)
    middle = len(points) // 2
    norm = mpl.colors.Normalize()

    fig, axes = plt.subplots(1, 2, sharey='all', figsize=(9, 4), layout='constrained')
    for ax, values, title in zip(
            axes, (noisy[:, :, middle], estimate[:, :, middle]),
            ("Noisy middle slice", "Smoothed middle slice")):
        image = ax.imshow(values, origin="lower", extent=(-2, 2, -2, 2),
                          cmap="viridis", norm=norm)
        ax.set_title(title)
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(image, ax=axes[1])
    plt.show()


def example_5():
    """Smooth noisy points sampled along a cardioid."""
    rng = _random(5)
    t = np.linspace(0, 2 * np.pi, 1000)
    x = 2 * np.cos(t) * (1 - np.cos(t)) + rng.normal(size=t.shape) * 0.1
    y = 2 * np.sin(t) * (1 - np.cos(t)) + rng.normal(size=t.shape) * 0.1
    smooth_x, smooth_y = _smooth_components(x, y)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(x, y, "r.", markersize=2)
    ax.plot(smooth_x, smooth_y, "k", linewidth=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("Smoothed cardioid")
    plt.show()


def example_6():
    """Smooth noisy coordinates along a 3-D parametric curve."""
    rng = _random(6)
    t = np.linspace(0, 6 * np.pi, 1000)
    x = np.sin(t) + rng.normal(size=t.shape) * 0.1
    y = np.cos(t) + rng.normal(size=t.shape) * 0.1
    z = t + rng.normal(size=t.shape) * 0.1
    smooth_x, smooth_y, smooth_z = _smooth_components(x, y, z)

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x, y, z, "r.", markersize=2)
    ax.plot(smooth_x, smooth_y, smooth_z, "k", linewidth=2)
    ax.set_title("Smoothed 3-D parametric curve")
    plt.show()


def example_7():
    """Robustly smooth a noisy 2-D vector field with gaps and outliers."""
    rng = _random(7)
    points = np.linspace(0, 1, 24)
    x, y = np.meshgrid(points, points)
    vx = np.cos(2 * np.pi * x + np.pi / 2) * np.cos(2 * np.pi * y)
    vy = np.sin(2 * np.pi * x + np.pi / 2) * np.sin(2 * np.pi * y)
    vx += np.sqrt(0.05) * rng.normal(size=vx.shape)
    vy += np.sqrt(0.05) * rng.normal(size=vy.shape)

    indices = rng.permutation(vx.size)
    outliers, missing = indices[:30], indices[30:60]
    vx.flat[outliers] = rng.uniform(-2.5, 2.5, size=outliers.size)
    vy.flat[outliers] = rng.uniform(-2.5, 2.5, size=outliers.size)
    vx.flat[missing] = np.nan
    vy.flat[missing] = np.nan
    smooth_vx, smooth_vy = _smooth_components(vx, vy, robust=True)

    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    axes[0].quiver(x, y, vx, vy, scale=25)
    axes[0].set_title("Noisy velocity field")
    axes[1].quiver(x, y, smooth_vx, smooth_vy)
    axes[1].set_title("Smoothed velocity field")
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    plt.show()


def example_8():
    """Robustly smooth a noisy 3-D vector field with outliers."""
    rng = _random(8)
    points = np.linspace(-2, 2, 12)
    x, y, z = np.meshgrid(points, points, points)
    u = np.sin(np.pi * y / 2) * np.cos(np.pi * z / 2)
    v = np.sin(np.pi * z / 2) * np.cos(np.pi * x / 2)
    w = np.sin(np.pi * x / 2) * np.cos(np.pi * y / 2)
    noisy = [component + rng.normal(scale=0.2, size=component.shape)
             for component in (u, v, w)]

    indices = rng.permutation(u.size)
    outliers = indices[:int(u.size * 0.025)]
    for component in noisy:
        component.flat[outliers] = rng.uniform(-4, 4, size=outliers.size)
    smooth_u, smooth_v, smooth_w = _smooth_components(*noisy, robust=True)

    step = (slice(None, None, 2),) * 3
    fig = plt.figure(figsize=(10, 6))
    for index, field, title in (
            (1, noisy, "Noisy vector field"),
            (2, (smooth_u, smooth_v, smooth_w), "Smoothed vector field")):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        ax.quiver(x[step], y[step], z[step],
                  field[0][step], field[1][step], field[2][step], length=0.4)
        ax.set_title(title)
    fig.tight_layout()
    plt.show()


EXAMPLES = {
    1: example_1,
    2: example_2,
    3: example_3,
    4: example_4,
    5: example_5,
    6: example_6,
    7: example_7,
    # 8: example_8,  # Not working currently
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=int, choices=EXAMPLES, nargs="?",
                        help="number of the example to run (default: all)")
    args = parser.parse_args()
    if args.example is None:
        for example in EXAMPLES.values():
            example()
    else:
        EXAMPLES[args.example]()

if __name__ == "__main__":
    main()
