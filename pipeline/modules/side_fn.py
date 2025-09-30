import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import tensorflow.keras.backend as K
from sklearn.metrics import confusion_matrix
import seaborn as sns


# Dystans Euklidesowy
class EuclideanDistance(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(EuclideanDistance, self).__init__(**kwargs)

    def call(self, inputs):
        x, y = inputs  # Lista lub krotka dwóch tensorów embeddingów (batch_size, 64)
        x = K.l2_normalize(x, axis=1)
        y = K.l2_normalize(y, axis=1)
        distance = K.sqrt(K.sum(K.square(x - y), axis=1, keepdims=True))
        return distance

    def get_config(self):
        config = super(EuclideanDistance, self).get_config()
        return config

class StackLayer(tf.keras.layers.Layer):
    def __init__(self, axis=1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis

    def call(self, inputs):
        return tf.stack(inputs, axis=self.axis)

    def get_config(self):
        config = super().get_config()
        config.update({"axis": self.axis})
        return config


class ReduceSum(tf.keras.layers.Layer):
    def __init__(self, axis=1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis

    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=self.axis)

    def get_config(self):
        config = super().get_config()
        config.update({"axis": self.axis})
        return config

class SimilarityFromDistance(tf.keras.layers.Layer):
    def __init__(self, margin=3.0, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin
        self.scale = tf.math.log(2.0) / margin  # stała zależna od margin

    def call(self, inputs):
        d = inputs
        return tf.exp(-d * self.scale)

    def get_config(self):
        config = super().get_config()
        config.update({"margin": self.margin})
        return config


def contrastive_loss(margin=1.0, power=2):
    def loss(y_true, y_pred):
        y_true = K.cast(y_true, 'float32') # Konwersja etykiet do float32, ponieważ K.square zmienia y_pred w float32
        # y_true to etykiety (0 lub 1), y_pred to dystans euklidesowy
        #return K.mean(y_true * K.pow(y_pred,power) + (1 - y_true) * K.square(K.maximum(margin - y_pred, 0)))
        return K.mean(y_true * K.square(y_pred) + (1 - y_true) * K.square(K.maximum(margin - y_pred, 0)))
    return loss

def distance_accuracy(y_true, y_pred, thresholds=0.5, log=False):
    if log:
        print(f"y_true: {y_true}, y_pred: {y_pred}")
    y_true = tf.cast(y_true, tf.bool)  # konwersja etykiet do typu boolean; y_true = {0, 1}
    pred = tf.cast(y_pred < thresholds, tf.bool) # porównanie dystansu z progiem, zwraca tensor boolean (True/False) dla każdego przykładu
    return tf.reduce_mean(tf.cast(pred == y_true, tf.float32))  # porównanie predykcji z etykietami i obliczenie dokładności
    # tf.reduce_mean zwraca średnią dokładność dla całego batcha
    # tf.cast konwertuje tensor boolean na float32, aby można było obliczyć średnią


def find_best_threshold(pred_scores, labels, mode=1, save_path=None):
    # mode = 1 - similarity - tj. sieć przewiduje podobieństwo ; mode = 0 - dissimilarity (lub dystans) czyli sieć przewiduje stopień zróznicowania (lub dystans)
    pred_scores = pred_scores.flatten()  # Spłaszcz dystanse do jednego wymiaru (6000,1) => (6000,)

    thresholds = np.linspace(0, 1, 100)
    accuracies = []

    for threshold in thresholds:
        if(mode==1):
            pred = pred_scores > threshold # Uzyskujemy wektor bool typu [False, False, True, ...]
            # Jeżeli predykcja < progu - False, tj. podpisy niezgodne (podrobione); jeżeli predykcje>progu - True, tj. podpisy zgodne
        else:
            pred = pred_scores < threshold
        acc = np.mean(pred == labels) #(pred==labels) daje nowy wektor bool; gdzie True oznacza, że predykcja była porpawna; False - że negatywna;
        # zliczamy średnią czyli stosunek poprawnych predykcji do wszystkich predykcji
        accuracies.append(acc)

    best_threshold = thresholds[np.argmax(accuracies)]
    best_accuracy = np.max(accuracies)

    print(f"Najlepszy próg: {best_threshold:.4f}, dokładność: {best_accuracy:.4f}")

    plt.figure()
    plt.plot(thresholds, accuracies)
    plt.axvline(x=best_threshold, color='red', linestyle='--', label=f"Najlepszy próg = {best_threshold:.4f}")
    plt.xlabel("Próg")
    plt.ylabel("Dokładność")
    plt.title("Dokładność w zależności od progu")
    plt.grid(True)
    if save_path:
        plot_path = os.path.join(save_path, "best_threshold.png")
        plt.savefig(plot_path)
        plt.close()
    else:
        plt.show()


    # confusion matrix dla najlepszego progu
    if mode == 1:
        best_pred = pred_scores > best_threshold
    else:
        best_pred = pred_scores < best_threshold
        
    cm = confusion_matrix(labels, best_pred)

    # Rysujemy heatmapę
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred: 0 (diff)", "Pred: 1 (same)"],
                yticklabels=["True: 0 (diff)", "True: 1 (same)"])
    plt.title(f"Confusion Matrix (threshold={best_threshold:.3f})")
    plt.xlabel("Predykcja")
    plt.ylabel("Rzeczywistość")
    if save_path:
        plot_path = os.path.join(save_path, "confusion_matrix.png")
        plt.savefig(plot_path)
        plt.close()
    else:
        plt.show()


    tn, fp, fn, tp = cm.ravel()
    metrics = classification_metrics(tp, tn, fp, fn)

    return best_threshold, metrics


def classification_metrics(tp, tn, fp, fn):
    acc = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1-score": f1
    }

def plot_predictions_hist(pred_scores, labels, thresholds=0.5, save_path=None):
    plt.figure()
    plt.hist(pred_scores[labels == 1], bins=30, alpha=0.6, label="Podobne (1)")
    plt.hist(pred_scores[labels == 0], bins=30, alpha=0.6, label="Różne (0)")
    plt.axvline(x=thresholds, color='red', linestyle='--', label=f"threshold = {thresholds}")
    plt.xlabel("Similarity_score")
    plt.ylabel("Liczba próbek")
    plt.title("Rozkład dystansów")
    plt.legend()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
