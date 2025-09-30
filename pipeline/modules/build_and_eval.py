
import tensorflow as tf
import numpy as np
import os
from pathlib import Path
from .process_dataset import make_dataset, get_hog_shape, get_data
from tensorflow.keras import layers, Model, Input
from .side_fn import EuclideanDistance,StackLayer, ReduceSum, SimilarityFromDistance, find_best_threshold, plot_predictions_hist, contrastive_loss
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from modules.process_dataset import extract_embendings
from modules.emb_space import plotLDA, fisher_ratio
from modules.emb_space import plot_embeddings
from modules.grad_cam import guided_model, guided_grad_cam 
import json



def prepare_dataset(dataset_name, size_h, size_w, num_samples, stack_features=False, batch_size=32, val_proportion=0.2, binary_threshold=0.9, visualize_dataset=False):
    ### Przygotowywanie zbiorów danych

    PROJECT_DIR = Path().resolve()
    data_dir = PROJECT_DIR / "data" / dataset_name # Wybór datasetu z katalogu "data" : CEDAR lub SigComp
    train_dataset, val_dataset, test_dataset = make_dataset(size_h=size_h, size_w=size_w, num_samples=num_samples, batch=batch_size, val_proportion = val_proportion, binary_threshold=binary_threshold, stack_features=stack_features, data_dir=data_dir)
    n_cells_y, n_cells_x, n_bins = get_hog_shape(train_dataset, visualize_dataset=visualize_dataset) # pobiera dane o kształcie tenosrów histogramów HOG
    # Opcjonalnie wizualizuje dostępne rodzje danych: grays, mag, edges, orient, hog, fft
    hog_params = {
        'n_cells_y': n_cells_y,
        'n_cells_x': n_cells_x,
        'n_bins': n_bins
    }

    return train_dataset, val_dataset, test_dataset, hog_params

def build_inputs(input_features, size_h=256, size_w=256, 
                 n_cells_y=None, n_cells_x=None, n_bins=None):
    """
    Tworzy wejścia dla sieci bliźniaczej na podstawie listy input_features.
    
    Args:
        input_features (list[str]): np. ["gray", "edges", "hog"]
        size_h (int): wysokość obrazu
        size_w (int): szerokość obrazu
        n_cells_y, n_cells_x, n_bins (int): parametry dla HOG
    
    Returns:
        tuple: (left_inputs, right_inputs, model_inputs, input_shapes)
    """
    
    # jeżeli ktoś chce HOG, a nie poda parametrów -> wywalamy błąd
    if "hog" in input_features:
        if n_cells_y is None or n_cells_x is None or n_bins is None:
            raise ValueError("Dla cechy 'hog' musisz podać n_cells_y, n_cells_x i n_bins")
    
    # definicje wszystkich możliwych wejść
    all_inputs = {
        "gray":   ((size_h, size_w, 1), "gray"),
        "edges":  ((size_h, size_w, 1), "edges"),
        "mag":    ((size_h, size_w, 1), "mag"),
        "orient": ((size_h, size_w, 3), "orient"),
        "stack":  ((size_h, size_w, 5), "stack"),
        "hog":    ((n_cells_y, n_cells_x, n_bins), "hog"),
        "fft":    ((size_h, size_w, 1), "fft"),
    }
    
    left_inputs, right_inputs, input_shapes = [], [], []
    
    for feat in input_features:
        if feat not in all_inputs:
            raise ValueError(f"Nieznana cecha: {feat}")
        
        shape, name = all_inputs[feat]
        left = Input(shape=shape, name=f"{name}_left")
        right = Input(shape=shape, name=f"{name}_right")
        
        left_inputs.append(left)
        right_inputs.append(right)
        input_shapes.append(shape)   # dodajemy shape w tej samej kolejności
    
    model_inputs = [*left_inputs, *right_inputs]
    
    return left_inputs, right_inputs, model_inputs, input_shapes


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

def get_optimizer(optimize, learning_rate: float = None):
    """
    Zwraca obiekt optymalizatora TensorFlow na podstawie nazwy.
    
    Args:
        optimize (str): 'SGD', 'ADAM', 'RMS'
        learning_rate (float): krok uczenia; jeśli None -> używa sensownego domyślnego

    Returns:
        tf.keras.optimizers.Optimizer
    """
    optimize = optimize.upper()
    
    if optimize == 'SGD':
        lr = 0.01 if learning_rate is None else learning_rate
        opti = tf.keras.optimizers.SGD(
            learning_rate=lr,
            momentum=0.9,
            nesterov=False
        )
    elif optimize == 'ADAM':
        lr = 0.001 if learning_rate is None else learning_rate
        opti = tf.keras.optimizers.Adam(
            learning_rate=lr,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07
        )
    elif optimize == 'RMS':
        lr = 0.001 if learning_rate is None else learning_rate
        opti = tf.keras.optimizers.RMSprop(
            learning_rate=lr,
            rho=0.9,
            momentum=0.0,
            epsilon=1e-07
        )
    else:
        raise ValueError(f"Nieznany optimizer: {optimize}")
    
    return opti


def build_siamase(cnn_builder, train_dataset, val_dataset, input_features, size_h,size_w, hog_params=None, margin=3, optimizer='ADAM', epochs=10, grad_cam_index=0, model_name="siamese_model"): 
    # Przygotowanie katalogu docelowego 
    out_dir = os.path.join("models", model_name) 
    os.makedirs(out_dir, exist_ok=True) # tworzy katalog jeśli nie istnieje 
    # ścieżka do pliku
    plot_path = os.path.join(out_dir, "model_plot.png") 

    results = {}
    results['model_name'] = model_name
    
    # Wypakowanie hog_params
    print("Zaczynam budowe modelu.")
    n_cells_y = hog_params.get("n_cells_y") if hog_params else None 
    n_cells_x = hog_params.get("n_cells_x") if hog_params else None 
    n_bins = hog_params.get("n_bins") if hog_params else None 
    
    # Przygotowanie wejść do sieci 
    left_inputs, right_inputs, model_inputs, input_shapes=build_inputs(input_features, size_h=size_h, size_w=size_w, n_cells_y=n_cells_y, n_cells_x=n_cells_x, n_bins=n_bins) 
    
    # Budowa gałęzie sieci 
    branch = build_branch_model(cnnbuilder=cnn_builder, input_shapes=input_shapes, num_inputs=len(input_features), grad_cam_index=grad_cam_index) 
    
    # Zapis diagramu gałęzi do pliku 
    print("Model gałęzi ukończony. Zapisuje diagram.")
    #dot_graph = model_to_dot(branch, show_shapes=True, show_layer_names=True)
    #dot_graph.write("branch.dot")
    tf.keras.utils.plot_model(branch, to_file=plot_path, show_shapes=True, show_layer_names=True, expand_nested=False, show_layer_activations=True, show_trainable=True, dpi=72) 
    
    ### Budowa właściwej sieci bliźnaiczej - konfiguracja umozliwa m.in. hiperparametryzacje funkcji błedu (contrastive_loss) oraz wybór optymalizatora 
    # Tworzenie bliźniakóów 
    left_embending, left_conv_output = branch(left_inputs) 
    right_embending, right_conv_output = branch(right_inputs) 
    
    # Obliczenie odległości euklidesowej miedzy dwoma zakodowanymi tensorami (embeddingami) 
    # Lambda to warstwa, która pozwala na zastosowanie własnych funkcji do tensorów 
    # Jest to jedynie funkcja transformacji danych, która nie ma wag do uczenia 
    distance = EuclideanDistance()([left_embending, right_embending]) 

    # Finalny model 
    distance_model = Model(inputs=model_inputs, outputs=distance, name="core_model") 
    
    # Przygotowanie optymalizatora 
    opti = get_optimizer(optimizer) 
    
    # Kompilacja 
    distance_model.compile(loss=contrastive_loss(margin=margin, power=margin), optimizer=opti) 
    
    # Wyświetlenie podsumowania modelu
    print("Rdzeń sieci ukończony. Wyświetlam podsumowanie i zaczynam trening.")
    distance_model.summary() 

    history = distance_model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=val_dataset,
        callbacks=[
            EarlyStopping(patience=3, restore_best_weights=True)
        ]
    )
    
    best_epoch = np.argmin(history.history['val_loss'])
    best_val_loss = history.history['val_loss'][best_epoch]
    best_train_loss = history.history['loss'][best_epoch]

    results['best_train_loss'] = best_train_loss
    results['best_val_loss'] = best_val_loss

    distance = distance_model.output
    similarity_score = SimilarityFromDistance(margin)(distance)

    siamese_model = Model(inputs=distance_model.inputs,outputs=similarity_score,name=model_name)

    # Zapis diagramu całego modelu
    print("Trening zakończony! Podpinam warstwę przekształcająca wynik na similarity score i zapisuje model.")
    plot_path = os.path.join(out_dir, "siamasae_plot.png")
    tf.keras.utils.plot_model(
        siamese_model,
        to_file=plot_path,
        show_shapes=True,
        show_layer_names=True,
        expand_nested=False,
        show_layer_activations=True,
        show_trainable=True
    )

    # Zapis modelu
    save_path = os.path.join(out_dir, f"{model_name}.keras")
    siamese_model.save(save_path)

    # ścieżka do pliku
    plot_path = os.path.join(out_dir, "loss_history.png")

    # rysowanie wykresu
    print("Rysuje wykres przebiegu treningu i zapisuje do pliku.")
    plt.figure()
    plt.plot(history.history['loss'], label='train loss')
    plt.plot(history.history['val_loss'], label='val loss')
    plt.title('Loss over epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    # zapis
    plt.savefig(plot_path)
    plt.close()

    # Modele Grad-Cam
    print("Buduje i zapisuje modele Grad-Cam.")
    left_gradcam_model = Model(inputs=siamese_model.input, outputs=[siamese_model.output, left_conv_output]) # Distance_model OUTPUT! GRAD CAM POKAZUJE TERAZ ROZNICE
    right_gradcam_model = Model(inputs=siamese_model.input, outputs=[siamese_model.output, right_conv_output])
    save_path = os.path.join(out_dir, f"{model_name}_left_gradcam.keras")
    left_gradcam_model.save(save_path)
    save_path = os.path.join(out_dir, f"{model_name}_right_gradcam.keras")
    right_gradcam_model.save(save_path)

    # Guided Model
    print("Buduje i zapisuje Guided model.")
    save_path = os.path.join(out_dir, f"{model_name}_guided.keras")
    guided_mod = guided_model(siamese_model, [grad_cam_index, grad_cam_index+len(input_features)])
    guided_mod.save(save_path)    

    return siamese_model, distance_model, left_gradcam_model, right_gradcam_model, guided_mod, results

def eval_model(model, distance_model, test_dataset, dataset_name, input_features, size_h, size_w, stack_features=False, binary_threshold=0.9, subfolder=None, results=None):

    # nazwa modelu z obiektu
    model_name = model.name

    # Struktura na wyniki
    if(results==None):
        results = {}
        results['model_name'] = model_name    

    # katalog modelu
    if(subfolder):
        out_dir = os.path.join("models", model_name, subfolder)
        os.makedirs(out_dir, exist_ok=True)
    else:
        out_dir = os.path.join("models", model_name)
        os.makedirs(out_dir, exist_ok=True)

    ### Ewaluacja sieci neuronowej na zbiorze testowym

    # ewaluacja na zbiorze testowym
    print("Testuje rdzeń modelu na zbiorze testowym.")
    loss_on_test = distance_model.evaluate(test_dataset)
    results['loss_on_test'] = loss_on_test

    ### Wyznaczenie progu klasyfikacji sieci neuronowej
    pred_scores = []
    labels = []

    print("Szukam najlepszego progu klasyfikacji.")
    for x, y in test_dataset:
        input_names = [t.name.split(":")[0] for t in model.inputs]
        model_inps = {k: x[k] for k in input_names}
        pred_scores.append(model.predict(model_inps, verbose=0))
        labels.append(y.numpy())

    pred_scores = np.concatenate(pred_scores)
    labels = np.concatenate(labels)

    best_threshold, metrics = find_best_threshold(pred_scores, labels, mode=1, save_path=out_dir) #Mode = 1 dla sie z similarity, 0 - dla sieci z distance lub disimilarity 
    results['best_threshold'] = best_threshold
    results['accuracy'] = metrics['Accuracy']
    results['precision'] = metrics['Precision']
    results['recall'] = metrics['Recall']
    results['specificity'] = metrics['Specificity']
    results['f1_score'] = metrics['F1-score']
   
    # Podsumowanie wyników predykcji - jeżeli histogramy są rozdzielone sieć dobrze radzi sobie z problemem klasyfikacji
    print("Rysuje histogramy rozkładu predykcji dla próbek prawdziwych i fałszywych.")
    plot_path = os.path.join(out_dir, "histograms.png")
    plot_predictions_hist(pred_scores, labels, best_threshold, save_path=plot_path)

    ### Wizualizacja przestrzeni embendingów - jeżel klastry są dorbze rozdzielone, sieć nauczyła się dobrze rozrózniać podpisy pochodzące od róznych autorów
    print("Wizualizuje embeddingi w przestrzeni LDA.")
    branch = distance_model.get_layer('branch')
    plot_path = os.path.join(out_dir, "LDA.png")
    PROJECT_DIR = Path().resolve()
    data_dir = PROJECT_DIR / "data" / dataset_name # Wybór datasetu z katalogu "data" : CEDAR lub SigComp 
    embendings, writers = extract_embendings(branch, input_features=input_features, size_h=size_h, size_w=size_w, binary_threshold=binary_threshold, stack_features=stack_features, data_dir=data_dir)
    plotLDA(embendings, writers, n_components=2, save_path=plot_path)
    FR = fisher_ratio(embendings, np.array(writers))
    results['fisher_ratio'] = FR
    
    # Wizualizacja TSNE
    print("Wizualizuje embeddingi w przestrzeni TSNE.")
    plot_path = os.path.join(out_dir, "TSNE.png")    
    plot_embeddings(embendings, writers, label_names=None, title="Embedding Visualization", save_path=plot_path, return_embendings=False, method="tsne", perplexity=30, max_iter=1000)
    #plot_embeddings(embendings, writers, label_names=None, title="Embedding Visualization", make_plot=True, method="umap", n_neighbors=15, min_dist=0.1)

    # zapis do pliku
    save_path = os.path.join(out_dir, f"{model_name}_results.json")
    with open(save_path, "w") as f:
        json.dump(results, f, indent=4)  # indent=4 = ładne formatowanie

    return results