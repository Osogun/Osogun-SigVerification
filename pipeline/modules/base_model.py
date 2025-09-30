from types import NoneType
import tensorflow as tf
from tensorflow.keras import layers, Model, Input

# Bazowy model CNN
# Funkcja budująca bazowy model CNN, który będzie używany w sieci bliźniaczej
def build_base_cnn(input_shape=(32,32,3), name="base_cnn"):
    input = Input(shape=input_shape) # Definicja wejścia do sieci CNN
    # Blok konwolucyjny 1
    x = layers.Conv2D(128, (5, 5), padding='valid')(input)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2, 2)(x)  # (15, 15, 64)

    # Blok konwolucyjny 2
    conv_out = layers.Conv2D(256, (3, 3), padding='valid',name='last_conv')(x) #nazwa warstwy, będzie potrzebna do Grad-CAM w przyszłosci
    x = layers.BatchNormalization()(conv_out)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x) # (3, 3, 128)

    # Spłaszczanie - używamu GlobalAveragePooling2D zamiast FLatten. Flatten spłaszcza mapy do wektorów co daje bardzo dużo parametrów do trenownaia
    # GlobalAveragePooling2D robi średnią z każdej mapy cech - znacznie mniejsza liczba parametrów
    x = layers.GlobalAveragePooling2D()(x)  # (batch_size, 1152)

    # Gęste warstwy (embeddingi)
    x = layers.Dense(128)(x) # Jeżeli Dense nie ma zdefiniowanej aktywacji, to domyślnie jest to liniowa
    x = layers.BatchNormalization()(x) # Batch Normalization stosujemy zawsze przed aktywacją, dlatego rozdzieliliśmy Dense i ReLu
    x = layers.ReLU()(x) # Można też napisać Dense(128, activation='relu')(x) ale chcieliśmy zastosowąć Batch Normalization
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(64)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    cnn_out = layers.Dropout(0.2)(x)
    
    # Zwracamy model. inputs to wejście, wyjśca z sieci to embeddingi (64 cechy) i 
    # ostatnia warstwa konwolucyjna (conv_out będzie potrzebna do Grad-CAM)
    return Model(inputs=input, outputs=[cnn_out, conv_out], name=name)


def build_siamese_base(input_shape=(155, 220, 1), name="base_cnn"):
    input = Input(shape=input_shape) # Definicja wejścia do sieci CNN
    # Blok konwolucyjny 1
    x = layers.Conv2D(64, (9, 9), padding='same')(input)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2, 2)(x)  # (15, 15, 64)

    # Blok konwolucyjny 2
    x = layers.Conv2D(128, (5, 5), padding='same')(x) #nazwa warstwy, będzie potrzebna do Grad-CAM w przyszłosci
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x) # (3, 3, 128)

    # Blok konwolucyjny 3
    x = layers.Conv2D(256, (3, 3), padding='same',name='last_conv')(x) #nazwa warstwy, będzie potrzebna do Grad-CAM w przyszłosci
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x) # (3, 3, 128)    

    # Blok konwolucyjny 4 
    conv_out = layers.Conv2D(128, (3, 3), strides=1, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(conv_out)
    x = layers.ReLU()(x)

    # Spłaszczanie - używamu GlobalAveragePooling2D zamiast FLatten. Flatten spłaszcza mapy do wektorów co daje bardzo dużo parametrów do trenownaia
    # GlobalAveragePooling2D robi średnią z każdej mapy cech - znacznie mniejsza liczba parametrów
    x = layers.GlobalAveragePooling2D()(x)  # (batch_size, 1152)

    # Gęste warstwy (embeddingi)
    x = layers.Dense(128)(x) # Jeżeli Dense nie ma zdefiniowanej aktywacji, to domyślnie jest to liniowa
    x = layers.BatchNormalization()(x) # Batch Normalization stosujemy zawsze przed aktywacją, dlatego rozdzieliliśmy Dense i ReLu
    x = layers.ReLU()(x) # Można też napisać Dense(128, activation='relu')(x) ale chcieliśmy zastosowąć Batch Normalization
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(64)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    cnn_out = layers.Dropout(0.2)(x)
    
    # Zwracamy model. inputs to wejście, wyjśca z sieci to embeddingi (64 cechy) i 
    # ostatnia warstwa konwolucyjna (conv_out będzie potrzebna do Grad-CAM)
    return Model(inputs=input, outputs=[cnn_out, conv_out], name=name)



def build_signet(input_shape=(32,32,3), name="base_cnn"):
    inputs = layers.Input(shape=input_shape)

    # 1. Conv 96 x 11 x 11
    x = layers.Conv2D(96, (11, 11), strides=1, activation=None)(inputs)
    x = layers.BatchNormalization()(x) # W oryginalnym SigNet uzywano Local Response Normalization (LRN) zamiast BN
    x = layers.ReLU()(x)

    # 2. Pooling
    x = layers.MaxPooling2D(pool_size=(3, 3), strides=2)(x)

    # 3. Conv 256 x 5 x 5
    x = layers.Conv2D(256, (5, 5), strides=1, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 4. Pooling + Dropout
    x = layers.MaxPooling2D(pool_size=(3, 3), strides=2)(x)
    x = layers.Dropout(0.3)(x)

    # 5. Conv 384 x 3 x 3
    x = layers.Conv2D(384, (3, 3), strides=1, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 6. Conv 256 x 3 x 3
    conv_out = layers.Conv2D(256, (3, 3), strides=1, padding="same", activation=None)(x)
    x = layers.BatchNormalization()(conv_out)
    x = layers.ReLU()(x)

    # 7. Pooling + Dropout
    x = layers.MaxPooling2D(pool_size=(3, 3), strides=2)(x)
    x = layers.Dropout(0.3)(x)

    # 8. Fully Connected + Dropout
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(1024, activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.5)(x)

    # 9. Fully Connected (128) – embedding
    cnn_out = layers.Dense(128, activation=None)(x)

    return Model(inputs=inputs, outputs=[cnn_out, conv_out], name=name)
    

def build_efficientnetB0(input_shape=(224,224,3), name="base_cnn"):
    input = Input(shape=input_shape)

    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=input_shape
    )
    for layer in base.layers:
        layer.trainable = True

    conv_out=base(input)

    x = layers.GlobalAveragePooling2D()(conv_out)
    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    cnn_out = layers.Dropout(0.3)(x)

    return Model(inputs=input, outputs=[cnn_out, conv_out], name=name)

def build_mobilenet (input_shape=(224,224,3), name="base_cnn"):
    input = Input(shape=input_shape)

    base = tf.keras.applications.MobileNet(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )
    for layer in base.layers:
        layer.trainable = False

    for layer in base.layers[-43:]:
        layer.trainable = True        

    conv_out=base(input)

    x = layers.GlobalAveragePooling2D()(conv_out)
    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    cnn_out = layers.Dropout(0.3)(x)

    return Model(inputs=input, outputs=[cnn_out, conv_out], name=name)