import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import matplotlib.pyplot as plt
import tensorflow as tf
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

def visualize_hog(hog, cell_size=8):
    n_cells_y, n_cells_x, num_bins = hog.shape
    bin_width = 180 / num_bins

    H = n_cells_y * cell_size
    W = n_cells_x * cell_size
    canvas_bg = np.ones((H, W), dtype=np.float32)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(canvas_bg, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")

    for i in range(n_cells_y):
        for j in range(n_cells_x):
            cell_hist = hog[i, j]
            if np.max(cell_hist) == 0:
                continue

            cx = j * cell_size + cell_size // 2
            cy = i * cell_size + cell_size // 2

            for b in range(num_bins):
                angle = b * bin_width + bin_width / 2
                angle_rad = np.deg2rad(angle)
                length = cell_hist[b] / (np.max(cell_hist) + 1e-6) * (cell_size // 2)

                dx = length * np.cos(angle_rad)
                dy = length * np.sin(angle_rad)

                ax.plot([cx - dx, cx + dx],
                        [cy - dy, cy + dy],
                        color="black", linewidth=1)

    canvas = FigureCanvas(fig)
    canvas.draw()

    # dostajemy ARGB → konwersja do RGB
    buf = np.frombuffer(canvas.tostring_argb(), dtype=np.uint8)
    buf = buf.reshape(canvas.get_width_height()[::-1] + (4,))
    # zamiana ARGB → RGB
    img = buf[:, :, 1:]  # odcinamy kanał A (alpha)

    plt.close(fig)
    return img
