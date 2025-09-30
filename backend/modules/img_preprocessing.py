import tensorflow as tf
import numpy as np

def preprocess_signature(img, target_size, threshold=0.9):
    """
    Obsługuje numpy [H,W,C] albo tf.Tensor [H,W,C].
    """  
    img = tf.image.decode_image(img, channels=3)   
    img = tf.image.convert_image_dtype(img, tf.float32)  # normalizacja; można też "img = tf.cast(img, tf.float32) / 255.0" ale to zakłąda, że img jest w formacie unit
    img = to_grayscale(img)
    img = avg_filter(img) # Odszumianie obrazu filtrem, niestety tf nie potrafi wykonać filtru medianowego, wiec używamy avg
    img = inversion(img) #zamiana kolorów -> czarne tło, biały napis (lepsza koncentracja sieci neuronowej w pierwszych warstwach)    
    img = soft_binarize(img, threshold=0.1)
    img = morph_close(img, ksize=3) # Operacje morfologiczne - closing, tj. dykatacja i erozja; 
    img = resize_with_black_pad(img, target_size) #resize

    return img

def to_grayscale(img):
    return tf.image.rgb_to_grayscale(img)

def soft_binarize(img, threshold=0.1):
    # Po inwersji -> wartości w [0,1]
    mask = img < threshold
    img = tf.where(mask, 0.0, img)   # wyzeruj tylko piksele poniżej progu
    return img

def binarize(img, threshold=0.5):
    # img: grayscale w [0,1]
    # Zwraca 1.0, jeśli piksel > threshold, w przeciwnym razie 0.0
    return tf.cast(img > threshold, tf.float32)
    
    # Alternatywna forma:
    # tf.where(img > threshold, 1.0, 0.0) 
    # działa identycznie, ale tf.where pozwala podstawić inne wartości niż 1.0 i 0.0.

def avg_filter(img, ksize=3): #redukcja szumu (noise reduction)
    # img: [H,W,1]
    img = tf.expand_dims(img, axis=0)  # dodaj batch, opracje konwolucji/poolingu wymagaja w TensorFlow wymairu batcha -> [B,H,W,1]
    filtered = tf.nn.pool(
        input=img,
        window_shape=[ksize, ksize],
        pooling_type="AVG",  # tf.nn.pool wykonuje tylko poolingi typu MAX i AVG, nie ma filtrów medianowych
        padding="SAME" # Zachowuje rozmiar danych wejściwoych tj H'=H i W'=W
    )
    return tf.squeeze(filtered, axis=0) #usuwamy rozmiar batcha

def morph_close(img, ksize=3): # morphological operations (closing/opening)
    # strukturalny element - kwadrat
    kernel = tf.ones((ksize, ksize, 1), dtype=tf.float32)
    img = tf.expand_dims(img, 0)  # batch
    img = tf.nn.dilation2d(
        img,
        filters=kernel,
        strides=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        padding="SAME",
        data_format="NHWC" # konwekcja ułożenia wymiarów tensora obrazu (N - batch size, H - height, W - width, C - channels) 
    )
    img = tf.nn.erosion2d(
        img,
        filters=kernel,
        strides=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        padding="SAME",
        data_format="NHWC"
    )

    return tf.squeeze(img, 0)

def inversion(img):
    return tf.reduce_max(img) - img

def resize_with_black_pad(img, target_size):
    img.set_shape([None, None, 1])
    # img: [H, W, C], wartości 0..1 (po decode)

    # 1) klasyczne resize_with_pad → dostajemy obraz z CZARNYM paddingiem
    padded_black = tf.image.resize_with_pad(
        img, target_size[0], target_size[1], antialias=True
    )
    
    return padded_black

def fft_magnitude(img):
    """Widmo amplitudy FFT w TensorFlow"""
    # Upewniamy się że mamy grayscale
    if img.shape[-1] == 3:
        img = tf.image.rgb_to_grayscale(img)
    img = tf.cast(img, tf.complex64)  # FFT działa na liczbach zespolonych

    # 2D FFT
    f = tf.signal.fft2d(img[..., 0])  # [H, W]
    fshift = tf.signal.fftshift(f) # Przesunięcie widma do centrum
    magnitude_spectrum = 20 * tf.math.log(tf.abs(fshift) + 1) #Zmiana do skali decybelowej, po to by FFT było czytelne na obrazie
    
    # normalizacja do [0,255]
    magnitude_spectrum = tf.cast(magnitude_spectrum, tf.float32)
    magnitude_spectrum = (magnitude_spectrum - tf.reduce_min(magnitude_spectrum)) / (
        tf.reduce_max(magnitude_spectrum) - tf.reduce_min(magnitude_spectrum) + 1e-8
    )
    magnitude_spectrum = tf.cast(magnitude_spectrum * 255.0, tf.uint8)

    # dodaj wymiar kanału -> [H, W, 1]
    return tf.expand_dims(magnitude_spectrum, axis=-1)

def edge_and_orientation(img):
    ''' Dane wejściowe:
    img - obrazy w grayscale, typ float w predziale 0-1. Size [H,W,1]
    '''
    img = tf.expand_dims(img, 0) # Dodaje wymair batchu, bo takich danych oczekuje tf.image.sobel_edges -> [1,H,W,1]
    sobel = tf.image.sobel_edges(img)  # [1, H, W, 1, 2] - ostatni kanał przechowuje pochodne horyzontalne (dx) i wertykalne (dy)
    sobel = sobel[0]  # [H, W, 1, 2]

    dx = sobel[..., 0] # [H,W,1]
    dy = sobel[..., 1] # [H,W,1]

    mag = tf.sqrt(tf.square(dx) + tf.square(dy))
    angle = tf.atan2(dy, dx)

    thresh = tf.reduce_max(mag) * 0.2
    binary_edges = binarize(mag, threshold=thresh)

    # Heatmap magnitudy w skali szarości
    magnitude_map = tf.clip_by_value(mag / (tf.reduce_max(mag) + 1e-6), 0, 1)  # [H,W,1]      

    hue = (angle + np.pi) / (2 * np.pi) #[-π, π] -> [0, 2π] / 2*π -> [0,1]
    sat = tf.ones_like(hue, dtype=tf.float32) #Nasycenie nie niesie żadnych informajci, więc ustawiamy na maksymalne wszędzie
    val = tf.clip_by_value(mag / (tf.reduce_max(mag) + 1e-6), 0, 1) # Normalizacja siły gradientu
    # clip_bu_value(val,0,1) usuwa wartości poza zakresem 0 i 1 - normalnie normalziacja powinna dać wartość z przedziału [0,1]
    # operacje na zmiennych przecinkowych float moga jednak spowodowac błedy nuemryczne, które usuwamy w ten sposób

    hsv = tf.stack([hue, sat, val], axis=-1)  # [H, W, 1, 3] powstaje dodatkowy kanał w wyniku połączenia trzech tensorów [H,W,1] na nowym kanale
    hsv = tf.squeeze(hsv, axis=-2) # Usuwamy szary kanał
    # orientation_map = hsv
    orientation_map = tf.image.hsv_to_rgb(hsv) # Zamieniamy na obraz z HSV na RGB
 

    return binary_edges, magnitude_map, orientation_map

def hog_features(img, cell_size=4, num_bins=9):
    """
    Oblicza uproszczone HOG features.
    img: [H, W, 1], float32 [0,1]
    """
    # Gradienty
    img = tf.expand_dims(img, 0) # Wymiar batha [H,W,1] -> [1,H,W,1]
    sobel = tf.image.sobel_edges(img)  # [1,H,W,1,2]
    sobel = sobel[0, ..., 0, :]  # [H,W,2]
    dx, dy = sobel[..., 0], sobel[..., 1]

    mag = tf.sqrt(tf.square(dx) + tf.square(dy))       # [H,W] ; mag jest macierzą wielkości [H,W] zawierającą siłe gradientu w każdym pikselu
    angle = tf.atan2(dy, dx)                           # [-pi,pi] ; radiany; angle jest macierzą wielokosci [H,W] zawierająca kąt nachylenia gradientu w kadym pikselu
    #angle = (angle + np.pi) * (180.0 / np.pi)          # [-pi,pi] + pi = [0, 2pi] ; [0, 2pi] * 180/pi = [0,360] ; konwersja na stopnie
    angle = (angle * 180.0 / np.pi) % 180.0 # Konwerjsa na stopnie [0,180]

    mean_angle = tf.reduce_mean(angle) # Potrzebne do EDA

    # Przygotowanie siatki komórek
    H, W = img.shape[1], img.shape[2]
    n_cells_x = W // cell_size # Metoda polega na podzieleniu obrazu na komórki, w których tworzymy histogramy HOG
    n_cells_y = H // cell_size

    # Dyskretyzacja kątów na num_bins przedziałów
    bin_width = 180 / num_bins # Przedziały histogramow HOG odpowidają zakresom oreintacji; 
    # wielkośc słupków sumuje magnitude dla orientacji w danym zakresie
    bin_idx = tf.cast(angle // bin_width, tf.int32) # przypisuje każdemu pikselowi indeks słupka histogramu; 
    # np. szerokość słupka to 20deg; kąt gradientu w pikselu to 90 deg -> 90//20 = 3
    # tj. magnituda z tego piksela trafi do trzeciego słupka w histogramie 
    bin_idx = tf.clip_by_value(bin_idx, 0, num_bins - 1) #usuwa błedy nuemryczne w wyniku operacji na flotach - tj. indexy <0 lub >num-bins-1
    #dla każdego elementu macierzy bin_idx - jeżeli bin_idx<0 - ustaw 0; jeżeli boin)idx>num_bins-1 - ustaw num_bins-1

    # Histogramy dla każdej komórki
    histograms = []
    for i in range(n_cells_y):
        row_hist = []
        for j in range(n_cells_x):
            cell_mag = mag[i*cell_size:(i+1)*cell_size,
                           j*cell_size:(j+1)*cell_size]
            cell_bins = bin_idx[i*cell_size:(i+1)*cell_size,
                                j*cell_size:(j+1)*cell_size]

            hist = tf.math.unsorted_segment_sum(
                tf.reshape(cell_mag, [-1]), #tf.reshape(tensor, shape) przekształca shape tensora. 
                # W szczególności shape = [-1] spłaszcza do wektora 1D, automatycznie licząc jego długość
                tf.reshape(cell_bins, [-1]),
                num_bins
            ) #tf.math.unsorted_segment_sum bierze dwa tensory równej długości: dane oraz tensor opisujący indeksy/segmenty danych
            # i tworzy z nich tensor o długości num_bins, poprzez sumowanie danych z odpowiednich sobie segmentów;
            # PRZYKŁAD: data = [[1,2,3], [4,5,6], [7,8,9]] ; segments = [0,1,0] ; num_segments = 2
            # tf.math.unsorted_segment_sum(data, segments, num_segments) = [[8,10,11], [4,5,6]]
            # czyli zwraca listę o długości num_bins   
            row_hist.append(hist)
        row_hist=tf.stack(row_hist)         
        histograms.append(tf.stack(row_hist)) # [n_cells_x, num_bins]
    hog = tf.stack(histograms)  # [n_cells_y, n_cells_x, num_bins]

    return hog, mean_angle

def extract_features(img1, img2, stack_features=False):
    # --- lewa gałąź ---
    
    gray1 = tf.image.rgb_to_grayscale(img1) if img1.shape[-1] == 3 else img1
    fft1  = fft_magnitude(img1)
    edges1, mag1, orient1 = edge_and_orientation(img1)
    hog1, _ = hog_features(img1, cell_size=8, num_bins=9)
    if(stack_features):
        stack1=tf.concat([edges1, mag1, orient1], axis=-1)
    else:
        stack1=None
    gray2 = tf.image.rgb_to_grayscale(img2) if img2.shape[-1] == 3 else img2
    fft2  = fft_magnitude(img2)
    edges2, mag2, orient2 = edge_and_orientation(img2)
    hog2, _ = hog_features(img2, cell_size=8, num_bins=9)
    if(stack_features):
        stack2=tf.concat([edges2, mag2, orient2], axis=-1)  
    else:
        stack2 = None      

    return {
        "gray_left": tf.expand_dims(gray1, axis=0),
        "mag_left": tf.expand_dims(mag1, axis=0),
        "edges_left": tf.expand_dims(edges1, axis=0),
        "orient_left": tf.expand_dims(orient1, axis=0),
        "stack_left": tf.expand_dims(stack1, axis=0),
        "hog_left": tf.expand_dims(hog1, axis=0),
        "fft_left": tf.expand_dims(fft1, axis=0),

        "gray_right": tf.expand_dims(gray2, axis=0),
        "edges_right": tf.expand_dims(edges2, axis=0),
        "mag_right": tf.expand_dims(mag2, axis=0),
        "orient_right": tf.expand_dims(orient2, axis=0),
        "stack_right": tf.expand_dims(stack2, axis=0),
        "hog_right": tf.expand_dims(hog2, axis=0),
        "fft_right": tf.expand_dims(fft2, axis=0)
    }