import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder

def fisher_ratio(X, y):
    """
    Liczy klasyczne Fisher's ratio (trace(S_B) / trace(S_W)).

    X : ndarray, shape (n_samples, n_features)
        Dane wejściowe (np. HOG spłaszczone).
    y : ndarray, shape (n_samples,)
        Etykiety klas (np. writer_id).

    Zwraca:
        float: Fisher’s ratio
    """
    classes = np.unique(y)
    overall_mean = np.mean(X, axis=0)

    # Scatter wewnątrzklasowy (S_W)
    Sw = np.zeros((X.shape[1], X.shape[1]))
    # Scatter międzyklasowy (S_B)
    Sb = np.zeros((X.shape[1], X.shape[1]))

    for c in classes:
        Xc = X[y == c]
        mean_c = np.mean(Xc, axis=0)

        # Wewnątrz klasy
        centered = Xc - mean_c
        Sw += centered.T @ centered

        # Między klasami
        n_c = Xc.shape[0]
        mean_diff = (mean_c - overall_mean).reshape(-1, 1)
        Sb += n_c * (mean_diff @ mean_diff.T)

    # Fisher ratio = stosunek sumy wariancji międzyklasowej do wewnątrzklasowej
    FR = np.trace(Sb) / np.trace(Sw)
    return FR

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder

def plotLDA(embendings, labels, n_components=2, save_path=None):

    lda = LinearDiscriminantAnalysis(n_components=n_components)
    lda_emb = lda.fit_transform(embendings, labels)

    le = LabelEncoder()
    labels_num = le.fit_transform(labels)  # zamienia np. '013' → 0, '017' → 1, itd.

    plt.figure(figsize=(8,6))
    plt.scatter(
        lda_emb[:,0], lda_emb[:,1],
        c=labels_num, cmap="tab20", s=15, alpha=0.7
    )
    plt.colorbar(label="Writer ID (encoded)")
    plt.xlabel("LDA dim 1")
    plt.ylabel("LDA dim 2")
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_embeddings(embeddings, labels, label_names=None, title="Embedding Visualization", save_path=None, return_embendings=True, method="pca", **kwargs  # pozwala przekazać np. perplexity, n_neighbors itd.
):
    """
    embeddings: (n_samples, emb_dim)
    labels: (n_samples,) - numeryczne lub stringi
    label_names: (n_samples,) - opcjonalnie, stringi
    method: 'pca', 'tsne' lub 'umap'
    kwargs: dodatkowe argumenty do metody redukcji
    return_embeddings: jeśli True -> funkcja zwraca zredukowane wektory (np. do obliczeń średniej, rozrzutu)
    """

    le = LabelEncoder()
    labels_num = le.fit_transform(labels)

    # Redukcja wymiarów
    if method == "pca":
        reducer = PCA(n_components=2, **kwargs) #n_components=2 oznacza, że redukujemy do 2D
    elif method == "tsne":
        reducer = TSNE(n_components=2, **kwargs)
    elif method == "umap":
        reducer = umap.UMAP(n_components=2, **kwargs)
    else:
        raise ValueError(f"Nieznana metoda: {method}")

    reduced = reducer.fit_transform(embeddings) #(batch_size, features_num) -> (batch_size, 2)

    # Rysowanie
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(
        reduced[:, 0], reduced[:, 1],
        c=labels_num, cmap="tab20", s=15, alpha=0.7
    )
    plt.colorbar(sc, label="Writer ID (encoded)")
    plt.title(f"{title} ({method.upper()})")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.grid(True)
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

    # Zwracamy zredukowane wektory, żeby można było np. policzyć średnią, wariancję, kowariancję
    if(return_embendings):
        return reduced