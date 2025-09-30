from pyexpat import model
import cv2
import tensorflow as tf
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

def grad_cam(model, input_data, img, mode='pos', alpha=0.5, threshold=0.8):
    """
    mode: 'pos' – obszary PODBIJAJĄCE wynik,
          'neg' – obszary OBNIŻAJĄCE wynik,

    threshold: poziom redukcji cech: 1 - brak redukcji, 0 - maksymalan redukcja
    """    
    with tf.GradientTape() as tape:
        # tape nagrywa graf operacji po przepuszczeniu danych przez model
        prediction, conv_output = model(input_data)  # prediction: (1, num_classes) lub (1, 1)
        
        # Wybór kanału predykcji
        if prediction.shape[-1] > 1:  # multi-klasowy
            pred_index = tf.argmax(prediction[0])  # indeks klasy
            target = prediction[:, pred_index]
        else:  # binarny lub regresja
            target = prediction[:, 0]

        if mode == "neg":
            target = 1-target
        
    grads = tape.gradient(target, conv_output)  # (1, H', W', C) ; dy/dA
    weights = tf.reduce_mean(grads, axis=(1, 2))  # (1, C) ; alfa = 1/Z sum(sum(dy/dA))

    # Tworzenie CAM
    cam = tf.reduce_sum(conv_output[0] * weights[0][tf.newaxis, tf.newaxis, :], axis=-1) # (H', W') ; cam = sum(alfa*A)
    #conv_output ma kształt (1, H', W', C)
    # weights[tf.newaxis, tf.newaxis, :] ma kształt (1, 1, 1, C)
    # powyżej mnożymy dane w osi C a nastepnie sumujemy wyniki
    cam = tf.nn.relu(cam) # używamy ReLU aby zlikwidować negatywne wartości
    cam = cam / (tf.reduce_max(cam) + tf.keras.backend.epsilon()) # Normalizacja, epsilon to mała wartość, która chroni przed dzieleniem przez 0
    # Przycinanie cama, w celu wyraźniejszego wyodrębnienia ważniejszych cech
    cam = tf.where(cam < 1-threshold, 0.0, cam)

    # Dopasowanie do rozmiaru oryginalnego obrazu
    base_img = img[0] if getattr(img, "ndim", len(img.shape)) == 4 else img
    H, W = base_img.shape[:2]   # zawsze da (H, W)
    cam_resized = tf.image.resize(cam[..., tf.newaxis], (H, W), method='bilinear')
    cam_resized = tf.squeeze(cam_resized)

    # Tworzenie heatmapy
    heat = np.uint8(255 * cam_resized) #cv2 wymaga obrazów w zakresie 0-255 a nie 0-1
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

    # Nałożenie na oryginał
    img_uint8 = np.uint8(255 * base_img) #cv2 wymaga obrazów w zakresie 0-255 a nie 0-1
    if img_uint8.shape[-1]==1: img_uint8 = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2RGB) 
    # COLOR_GRAY2RGB powiela ostatni kanał, tj. R=G=B=Y, gdzie Y to wartośc piksela w greyscale
    overlay = cv2.addWeighted(img_uint8, 1 - alpha, heat, alpha, 0)

    return overlay, prediction, cam_resized

def guided_backprop(guided_model, input_data,branch_index=0):
    # 1. Konwersja wejść na tensory - w funkcji grad_cam nie wykonywaliśmy tej operacji
    # ponieważ liczyliśmy gradient względem wyjścia z modelu (conv_output).
    # Modele wewnętrznie zamieniają typ np.array na Eager tensor,
    # który jest typem tensora danych używanym przez TF (w odróżnieniu od symbolicznego tensora
    # używanego do budowania grafu obliczeniowego).
    #if isinstance(input_data, (list, tuple, dict)):
        #input_data = [tf.convert_to_tensor(x, dtype=tf.float32) for x in input_data]
    #else:
        #input_data = tf.convert_to_tensor(input_data, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(input_data)  # Watch powoduje, że tape obserwuje przepływ main_input przez graf obliczeniowy

        # 2. Obsługa modeli z 1 lub wieloma wyjściami
        outputs, main_inputs = guided_model(input_data)
        if isinstance(outputs, (list, tuple)):
            prediction = outputs[0]
        else:
            prediction = outputs

        # 3. Wybór klasy celu
        if prediction.shape[-1] > 1:
            target_class = tf.argmax(prediction[0])
        else:
            target_class = 0
        target = prediction[:, target_class]

    # 4. Gradient względem wejścia
    grads = tape.gradient(target, main_inputs[branch_index])  # gradient(target, source)
    grads = grads[0]  # Usuwamy batch dimension tj. (1,H,W,C) -> (H,W,C)

    return grads.numpy()

def guided_grad_cam(gradcam_model, guided_model, input_data, img, edges, branch_index=0, mode='pos', cut=True, alpha=0.5, backprop=False):
    # 1. Grad-CAM
    _, _, cam = grad_cam(gradcam_model, input_data, img, mode=mode, alpha=alpha)  # (H, W)
    cam = cam.numpy()
    cam = cam[..., np.newaxis]  # (H, W, 1)

    # 2. Guided Backprop
    guided_grads = guided_backprop(guided_model, input_data, branch_index=branch_index)

    # 3. Tworzenie heatmapy z guided backprop
    if guided_grads.shape[2] == 1:  # Grayscale
        grads_vis = guided_grads[..., 0]
    else:  # RGB -> zredukuj do jednego kanału siły gradientu
        # Wybierz jedną z miar:
        # 1) L2 (najczęściej używana)
        grads_vis = np.linalg.norm(guided_grads, axis=-1)
        # 2) albo L1:
        # grads_vis = np.sum(np.abs(guided_grads), axis=-1)
        # 3) albo MAX:
        # grads_vis = np.max(np.abs(guided_grads), axis=-1)

    # Normalizacja do [0,1] z bezpiecznikiem
    gmin, gmax = grads_vis.min(), grads_vis.max()
    grads_vis = (grads_vis - gmin) / (gmax - gmin + 1e-8)
    grads_vis = grads_vis[..., np.newaxis]
    original_grad = grads_vis
    
    # Przycięcie gradientów tylko do obszaru podpisu
    if(cut==True):
        _, thresh_binary = cv2.threshold(
            (edges.numpy() * 255).astype(np.uint8),
            100, 1, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        thresh_binary = cv2.dilate(thresh_binary, kernel, iterations=1).astype(np.float32)
        grads_vis = grads_vis * thresh_binary[..., np.newaxis]  # dopasowanie wymiaru

    # 4. Mnożenie — Guided Grad-CAM
    guided_cam = grads_vis * cam

    # 5. Opcjonalne wzmocnienie kontrastu
    # guided_cam = np.power(guided_cam, 2.0)

    # Normalizacja ponowna do [0,1]
    guided_cam = (guided_cam - guided_cam.min()) / (guided_cam.max() - guided_cam.min() + 1e-8)

    # 6. Kolorowanie
    if guided_cam.shape[2] == 1:
        heat = np.uint8(255 * guided_cam[..., 0])
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    else:
        heat = np.uint8(255 * guided_cam)

    # 8. Przygotowanie obrazu tła (oryginalny podpis) - skalowanie do uint8
    img_disp = tf.cast(img * 255.0, tf.uint8).numpy()
    
    # Upewnij się, że obraz ma 3 kanały
    gray_bg = cv2.cvtColor(img_disp[0], cv2.COLOR_GRAY2RGB)
    # 9. Łączenie heatmapy z podpisem
    overlay = cv2.addWeighted(gray_bg, 1 - alpha, heat, alpha, 0)
    if(backprop):
        overlay = original_grad # Zwraca guided backprop
        #overlay=grads_vis # Zwraca guided backprop przycięty za pomoca obrazka 'edges'

    return overlay

@tf.custom_gradient
def guided_relu_op(x):
    '''Guided ReLU - modyfikacja ReLU, która propaguje gradienty tylko wtedy, gdy zarówno aktywacja, jak i gradient są dodatnie.

    Mechanika:
        - Przy definicji funkcji z @dekorator Python wykona:
            guided_relu_op = tf.custom_gradient(guided_relu_op)
            gdzie tf.custom_gradient przyjmuje naszą funkcję jako callback i zwraca nową funkcję fn(...).

    - Funkcja callback przekazana do tf.custom_gradient musi:
        * wykonać obliczenia forward i zwrócić wynik forward_output,
        * zwrócić również funkcję grad_fn(dy), która opisuje obliczenia backward.
          Liczba argumentów grad_fn musi odpowiadać liczbie wejść do forward.

    - Funkcja fn zachowuje się jak zwykły guided_relu_op w forward pass, ale
      posiada dodatkową, zarejestrowaną w TensorFlow, niestandardową definicję backward pass.

    Oznacza to, że:
        * przy normalnym wywołaniu guided_relu_op(x) wykonywana jest logika forward zdefiniowana w callbacku,
        * przy liczeniu gradientów (GradientTape, tf.gradients) TensorFlow zamiast standardowej pochodnej ReLU
          wywoła zagnieżdżoną funkcję grad(dy) z naszego callbacku.

    W tym przykładzie pozwala to wstrzyknąć warunki "gate_f" i "gate_b" do obliczeń gradientu,
    co realizuje algorytm Guided Backpropagation.
'''
    def grad(dy):
        # x jest tensorem wejściowym z forward pass (aktywcje przed ReLU)
        gate_f = tf.cast(x > 0.0, tf.float32)   
        # 1. Tworzy maskę bool: True tam, gdzie aktywacja > 0, inaczej False.
        # 2. tf.cast zamienia True → 1.0, False → 0.0 w typie float32.
        #    Dzięki temu można maskę mnożyć przez gradient w sposób element-po-elemencie.

        gate_b = tf.cast(dy > 0.0, tf.float32)  
        # Analogicznie, ale na gradientach z kolejnej warstwy (dy).
        # True → 1.0 gdy gradient jest dodatni (podnosi aktywację),
        # False → 0.0 gdy gradient jest ujemny (obniża aktywację).

        return dy * gate_f * gate_b
        # Gradient końcowy powstaje przez iloczyn:
        # - oryginalnego gradientu dy,
        # - maski gate_f (filtr forward),
        # - maski gate_b (filtr backward).
        # Efekt: gradient przechodzi tylko, jeśli neuron był aktywny w forward
        # i jednocześnie gradient z góry jest dodatni → Guided Backpropagation.
    return tf.nn.relu(x), grad
    # Forward pass działa jak zwykłe ReLU.
    # Backward pass jest nadpisany przez funkcję grad() z filtrami gate_f i gate_b.

class GuidedReLU(layers.Layer):
    '''Warstwa z zaimplementowanym Guided ReLU.'''
    def call(self, x):
        return guided_relu_op(x)
