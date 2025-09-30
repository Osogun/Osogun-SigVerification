import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from .side_fn import StackLayer, ReduceSum

def build_branch_model(cnnbuilder, input_shapes, num_inputs=3, grad_cam_index=0):
    inputs =[]
    conv_output = None
    cnn_outputs = []
    scores =[]

    if (num_inputs>1):
        for i in range(num_inputs):
            #input = Input(shape=input_shapes[i])  # Definicja wejścia do modelu bazowego CNN (B,H,W,C)
            base_model = cnnbuilder(input_shape=input_shapes[i], name=f"base_cnn_{i}")  # Budujemy bazowy model CNN
            cnn_output, conv_out = base_model(base_model.input)  # Wyciągamy embeddingi i ostatnią warstwę konwolucyjną (B,C)
            score = layers.Dense(1, activation='tanh')(cnn_output) #(B,1)
            scores.append(score)  # Dodajemy score do listy
            cnn_outputs.append(cnn_output)  # Dodajemy embeddingi do listy, (B,C)
            if(i==grad_cam_index):
                conv_output = conv_out  # Dodajemy ostatnią warstwę konwolucyjną do listy
            inputs.append(base_model.input)  # Dodajemy wejście do listy
        
        # Łączymy embeddingi z różnych gałęzi
        emb_stack = StackLayer(axis=1, name="embedding_stack")(cnn_outputs)  # (B, num_inputs, C)
        score_stack = StackLayer(axis=1, name="score_stack")(scores)  # (B, num_inputs, 1)
        # Obliczamy wagi dla każdego embeddingu - attention
        weights = layers.Softmax(axis=1)(score_stack)  # (B, num_inputs, 1)
        # Liczymy ważone embeddingi
        weighted_emb = layers.multiply([emb_stack, weights])  # (B, num_inputs, C)
         # Obliczamy wyjście z gałezi jako suma ważonych embeddingów
        output = ReduceSum(axis=1, name="reduce_sum")(weighted_emb)  # (B, C)
        branch_model = Model(inputs=inputs, outputs=[output, conv_output], name='branch')
    else:
        #input = Input(shape=input_shapes[0])  # Definicja wejścia do modelu bazowego CNN (B,H,W,C)
        base_model = cnnbuilder(input_shape=input_shapes[0], name=f"base_cnn_{0}")  # Budujemy bazowy model CNN
        cnn_output, conv_output = base_model.output  # Wyciągamy embeddin
        branch_model = Model(inputs=base_model.input, outputs=[cnn_output, conv_output], name='branch')

    return branch_model