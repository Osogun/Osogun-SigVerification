import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

def visualize_hog(hog, cell_size=8):
    """
    Zwraca obraz numpy z wizualizacją HOG.
    hog: [n_cells_y, n_cells_x, num_bins]
    """
    n_cells_y, n_cells_x, num_bins = hog.shape
    bin_width = 180 / num_bins

    H = n_cells_y * cell_size
    W = n_cells_x * cell_size
    canvas = np.ones((H, W), dtype=np.float32)  # białe tło

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")

    for i in range(n_cells_y):
        for j in range(n_cells_x):
            cell_hist = hog[i, j]
            if np.max(cell_hist) == 0:
                 continue

            center_y = i * cell_size + cell_size // 2
            center_x = j * cell_size + cell_size // 2

            for b in range(num_bins):
                angle = b * bin_width + bin_width / 2
                angle_rad = np.deg2rad(angle)
                length = cell_hist[b] / (np.max(cell_hist) + 1e-6) * (cell_size // 2)

                dx = length * np.cos(angle_rad)
                dy = length * np.sin(angle_rad)

                ax.plot([center_x - dx, center_x + dx],
                        [center_y - dy, center_y + dy],
                        color="black", linewidth=1)

    # fig → numpy array
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return img
