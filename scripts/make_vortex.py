import math
from pathlib import Path
from PIL import Image

size = 16
n_frames = 24
frame_ms = 75
out_path = Path(__file__).resolve().parent.parent / "public" / "assets" / "vortex.webp"

# -------------------- pure red portal palette with deep shadows and crisp highlights
palette = [
    (58, 0, 4),
    (128, 0, 8),
    (216, 6, 10),
    (255, 24, 24),
    (255, 96, 96),
    (255, 175, 175),
]

# -------------------- deterministic orbiting sparks for seamless looping
particles = [
    (0.00, 0.90, 1.0),
    (0.11, 0.74, 0.8),
    (0.22, 0.86, 0.95),
    (0.33, 0.68, 0.75),
    (0.44, 0.92, 1.0),
    (0.55, 0.78, 0.85),
    (0.66, 0.84, 0.9),
    (0.77, 0.70, 0.8),
    (0.88, 0.88, 1.0),
    (0.94, 0.65, 0.7),
]


def pixel_noise(x, y, frame_idx):
    h = (x * 73856093 ^ y * 19349663 ^ (frame_idx % n_frames) * 83492791) & 255
    return (h / 255.0) - 0.5


def swirl_noise(r, theta, phase):
    # smooth cyclic turbulence that rotates and pulls inward
    n1 = math.sin(r * 1.9 - phase * 2.0 + math.cos(theta * 2.0 + phase))
    n2 = math.cos(theta * 5.0 - phase * 3.0 + r * 1.4)
    return 0.55 * n1 + 0.45 * n2


def sample_palette(intensity):
    t = max(0.0, min(1.0, intensity)) * (len(palette) - 1)
    idx = int(t)
    frac = t - idx
    if idx >= len(palette) - 1:
        return palette[-1]
    c0 = palette[idx]
    c1 = palette[idx + 1]
    return (
        int(c0[0] + (c1[0] - c0[0]) * frac),
        int(c0[1] + (c1[1] - c0[1]) * frac),
        int(c0[2] + (c1[2] - c0[2]) * frac),
    )


def render_frame(frame_idx):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = img.load()
    phase = 2.0 * math.pi * frame_idx / n_frames
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0

    # -------------------- swirling arms and glowing core
    for y in range(size):
        for x in range(size):
            dx = x - cx
            dy = y - cy
            r = math.hypot(dx, dy)
            if r > 7.6:
                continue

            theta = math.atan2(dy, dx)
            turb = swirl_noise(r, theta, phase)
            drift = 0.65 * turb + 0.35 * math.sin(phase + r * 0.6)
            twist = 3.0 * (theta - phase) + r * 1.05 + drift
            arm = 0.5 + 0.5 * math.cos(twist)

            # brighter toward center and along turbulent spiral arms
            core = max(0.0, 1.0 - r / 3.2) ** 1.6
            rim_fade = max(0.0, min(1.0, (7.6 - r) / 1.9))
            grit = pixel_noise(x, y, frame_idx) * 0.28 + turb * 0.14
            intensity = max(0.0, min(1.0, 0.10 + 0.62 * (arm ** 1.35) * rim_fade + 0.78 * core + grit))

            # alpha keeps outer edge airy while core and arms stay solid
            alpha_f = rim_fade * (0.28 + 0.72 * (arm ** 0.85)) + core * 0.92 + turb * 0.08
            alpha = int(max(0, min(255, alpha_f * 255)))
            if alpha < 24:
                continue

            rgb = sample_palette(intensity)
            px[x, y] = (rgb[0], rgb[1], rgb[2], alpha)

    # -------------------- drifting spiral particles with short inward tail
    t_norm = frame_idx / n_frames
    for p_off, p_rad, p_bright in particles:
        life = (t_norm + p_off) % 1.0
        pr = 7.3 * (1.0 - 0.78 * life) * p_rad
        ptheta = 2.0 * math.pi * p_off + phase + life * 4.2
        x = int(round(cx + pr * math.cos(ptheta)))
        y = int(round(cy + pr * math.sin(ptheta)))
        if 0 <= x < size and 0 <= y < size:
            rgb = sample_palette(0.68 + 0.32 * p_bright)
            alpha = int(255 * math.sin(math.pi * life) ** 0.45)
            if alpha > 30:
                px[x, y] = (rgb[0], rgb[1], rgb[2], alpha)

    return img


def main():
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [render_frame(i) for i in range(n_frames)]
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_ms,
        loop=0,
        lossless=True,
    )
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
