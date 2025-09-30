import os
from pathlib import Path
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from modules.img_preprocessing import preprocess_signature, fft_magnitude, edge_and_orientation, hog_features
from modules.visualize import visualize_hog

def make_dataset(size_h=128, size_w=128, num_samples=2000, batch=30, val_proportion = 0.2, binary_threshold=0.9, stack_features=False, log=False, data_dir=None):
    
    if(data_dir==None):
        raise Exception("Brak ścieżki do datasetu.")

    train_data = pd.read_csv(data_dir / "train_data_mapped.csv", sep=",")
    test_data  = pd.read_csv(data_dir / "test_data_mapped.csv", sep=",")
    train_data['label'] = 1-train_data['label'] # Odwracamy konwekcje. 1 - podpisy zgodne, 0 - podpisy podrobione
    test_data['label'] = 1-test_data['label'] # To ma znaczenie dla definicji funkcji błedu!!!
    train_data["p1"] = train_data["p1"].apply(lambda x: os.path.join(data_dir, x).replace("\\", "/"))
    train_data["p2"] = train_data["p2"].apply(lambda x: os.path.join(data_dir, x).replace("\\", "/"))
    test_data["p1"] = test_data["p1"].apply(lambda x: os.path.join(data_dir, x).replace("\\", "/"))
    test_data["p2"] = test_data["p2"].apply(lambda x: os.path.join(data_dir, x).replace("\\", "/"))


    if(log):
        print(train_data.head)
        print('\n')
        print(train_data.info())
        print('\n')
        print(test_data.info())

    # Zmienne p to tablice numpy zawierające ścieżki do plików obrazków
    p1_train = train_data["p1"].values[0:num_samples]
    p2_train = train_data["p2"].values[0:num_samples]
    labels_train   = train_data["label"].values[0:num_samples]

    p1_test = test_data["p1"].values
    p2_test = test_data["p2"].values
    labels_test   = test_data["label"].values

    base_dataset = (
        tf.data.Dataset.from_tensor_slices((p1_train, p2_train, labels_train)) # Tworzy zestaw danych z par obrazów i etykiet
        .shuffle(buffer_size=num_samples, reshuffle_each_iteration=False)
        .map(lambda p1, p2, y: load_pair(p1,p2,y, target_size=(size_h,size_w), threshold=binary_threshold), num_parallel_calls=tf.data.AUTOTUNE) # Wczytuje pary obrazów, num_parallel_calls dopasowuje ilość równoległych wątków CPU
        .map(lambda p1,p2,y: extract_features(p1,img2=p2,label=y, stack_features=stack_features), num_parallel_calls=tf.data.AUTOTUNE)  # robi cechy
        # Poniższe argumenty wywołamy po podziale na zbiór treningowy i walidacyjny, pokazuje je tylko podglądowo:
        #.shuffle(buffer_size=1024) # Tasuje dane, tworzy bufor do ktorego wrzuca buffer_size elementow. Tasuje bufor. Wydaje elementy. Na miejsce wydanych elementow pobiera do bufora kolejne. Czym wiekszy buffer_size tym lepsze tasowanie
        #.batch(32) # Grupuje dane w paczki po 32
        #.prefetch(buffer_size=tf.data.AUTOTUNE) # Prefetchuje dane, dzieki czemu nowe dane są ładowane w tle, podczas gdy model trenuje się na już załadowanych
        # buffer_size określa ilość batchy, które będą ładowane w tle
    )

    val_size = int(val_proportion * num_samples)  # val_proportion % danych do walidacji
    val_dataset = base_dataset.take(val_size).cache().batch(batch) # pobieramy val_size pierwszych wartości z base_dataset, grupujemy dane w batche po 30
    # cache pozwala przechowywac dane w pameici RAM, aby nie musialy byc na nowo ladowane przy treningu co epoke
    train_dataset = base_dataset.skip(val_size).shuffle(1024).batch(batch).prefetch(1)

    test_dataset = (
        tf.data.Dataset.from_tensor_slices((p1_test, p2_test, labels_test))
        .map(lambda p1, p2, y: load_pair(p1,p2,y, target_size=(size_h,size_w), threshold=binary_threshold), num_parallel_calls=1)
        .map(lambda p1,p2,y: extract_features(p1,img2=p2,label=y,stack_features=stack_features), num_parallel_calls=1)
        .batch(30)
    )    

    return train_dataset, val_dataset, test_dataset

def get_hog_shape(train_dataset, visualize_dataset=True):

    # weźmy pierwszy batch
    for batch in train_dataset.take(1):
        # dataset.take(1) zwraca dokładnie jeden element datasetu
        # W tym przypadku dataset jest już zbatchowany → więc ten element = cały batch
        # Ponieważ mamy ustawione shuffle to przy każdym wywołaniu otrzymamy inny element ale nie są one usuwane z datasetu
        features, labels = batch #rozpakowanie formatu zwracanego z extract_features
        # ten format jest ważny, dane z dataset zawsze powinny przychodzić w formacie x,y ; ma to znaczenie przy treningu modelu
        # gdzie pod y znajdują się dane etykiet
        break


    gray_left  = features["gray_left"][0].numpy() #pobieramy pierwszy element z batcha, stad 0
    edges_left = features["edges_left"][0].numpy()
    mag_left = features['mag_left'][0].numpy()
    orient_left = features["orient_left"][0].numpy()
    hog_left = features["hog_left"][0].numpy()
    fft_left   = features["fft_left"][0].numpy()

    if(visualize_dataset):
        plt.figure(figsize=(9, 8))

        plt.subplot(2, 3, 1)
        plt.imshow(gray_left, cmap="gray")
        plt.title("Gray")

        plt.subplot(2, 3, 2)
        plt.imshow(edges_left, cmap="gray")
        plt.title("Edges")

        plt.subplot(2, 3, 3)
        plt.imshow(mag_left, cmap="gray")
        plt.title("Mag")

        plt.subplot(2, 3, 4)
        plt.imshow(orient_left)
        plt.title("Orientation")

        plt.subplot(2, 3, 5)
        plt.imshow(visualize_hog(hog_left))
        plt.title("Hog")

        plt.subplot(2, 3, 6)
        plt.imshow(fft_left)
        plt.title("FFT")

        plt.tight_layout()
        plt.show()

    n_cells_y, n_cells_x, n_bins = hog_left.shape
    return n_cells_y, n_cells_x, n_bins    

def extract_embendings(model, input_features=['edges'], size_h=128, size_w=128, binary_threshold=0.9, stack_features=False, data_dir=None):

    if(data_dir==None):
        raise Exception("Brak ścieżki do datasetu.")

    folder = data_dir / "train" / "GENUINE"
    files = [f for f in os.listdir(folder) if f.endswith(".png")]

    pathes = []
    writers = []

    for f in files:
        writer_id = f.split("_")[1].split(".")[0]  # ID twórcy
        file_path = os.path.join(folder, f)
        pathes.append(file_path)
        writers.append(writer_id)



    emb_dataset = (
        tf.data.Dataset.from_tensor_slices(pathes)
        .map(lambda fpath: load_img(fpath, target_size=(size_h,size_w), threshold=binary_threshold)[0], num_parallel_calls=tf.data.AUTOTUNE)
        .map(lambda img: extract_features(img, img2=None, label=None, stack_features=stack_features)[0], num_parallel_calls=tf.data.AUTOTUNE)
        .batch(32)
        )


    embendings = []

    for img in emb_dataset:
        emb, _ = model.predict([img[f] for f in input_features])
        embendings.append(np.vstack(emb))

    embendings=np.vstack(embendings)

    return embendings, writers

def load_pair(p1,p2,label, target_size=(128,128), threshold=0.9):
    # w pętli poniżej będziemy wykorzystywać metodę itertuples, która daje dostęp do kolumn po .
    img1 = preprocess_signature(p1, target_size, threshold=threshold)
    img2 = preprocess_signature(p2, target_size, threshold=threshold)
    return img1, img2, label

def load_img(path, label=None, target_size=(128,128), threshold=0.9):
    img = preprocess_signature(path, target_size, threshold=threshold)
    return img, label

def extract_features(img1, img2= None, label=None, stack_features=False):
    # --- lewa gałąź ---
    gray1 = tf.image.rgb_to_grayscale(img1) if img1.shape[-1] == 3 else img1
    fft1  = fft_magnitude(img1)
    edges1, mag1, orient1 = edge_and_orientation(img1)
    hog1, _ = hog_features(img1, cell_size=8, num_bins=9)
    if(stack_features):
        stack1=tf.concat([edges1, mag1, orient1], axis=-1)
    else:
        stack1=None

    if(img2!=None):
        # --- prawa gałąź ---
        gray2 = tf.image.rgb_to_grayscale(img2) if img2.shape[-1] == 3 else img2
        fft2  = fft_magnitude(img2)
        edges2, mag2, orient2 = edge_and_orientation(img2)
        hog2, _ = hog_features(img2, cell_size=8, num_bins=9)
        if(stack_features):
            stack2=tf.concat([edges2, mag2, orient2], axis=-1)  
        else:
            stack2 = None      

        return {
            "gray_left": gray1,
            "mag_left": mag1,
            "edges_left": edges1,
            "orient_left": orient1,
            "stack_left": stack1,            
            "hog_left": hog1,
            "fft_left": fft1,

            "gray_right": gray2,
            "edges_right": edges2,
            "mag_right": mag2,           
            "orient_right": orient2,
            "stack_right": stack2,            
            "hog_right": hog2,
            "fft_right": fft2            
        }, label
    
    else:
        return {
            "gray": gray1,
            "edges": edges1,
            "mag": mag1,
            "orient": orient1,
            "stack": stack1,            
            "hog": hog1,
            "fft": fft1            
        }, label
    
def get_data(dataset, num=1, features=['gray', 'edges', 'mag', 'orient', 'stack', 'hog', 'fft']):

    batch = dataset.take(num)

    data_sets=[]
    label_set=[]   
    inputs =[]
    raw_imgs=[]
    raw_edges=[]

    for data, labels in batch:
        data_sets.append(data)
        label_set.append(labels)

    if(len(data)==7):
        grays = np.concatenate([data['gray'] for data in data_sets if 'gray' in data], axis=0)
        edges = np.concatenate([data['edges'] for data in data_sets if 'edges' in data], axis=0)
        mag = np.concatenate([data['mag'] for data in data_sets if 'mag' in data], axis=0)       
        orient = np.concatenate([data['orient'] for data in data_sets if 'orient' in data], axis=0)
        if(data['stack']!=None):
            stack = np.concatenate([data['stack'] for data in data_sets if 'stack' in data], axis=0)        
        hog = np.concatenate([data['hog'] for data in data_sets if 'hog' in data], axis=0)        
        fft = np.concatenate([data['fft'] for data in data_sets if 'fft' in data], axis=0)


        if 'gray' in features:
            inputs.append(grays)
        if 'edges' in features:
            inputs.append(edges)
        if 'mag' in features:
            inputs.append(mag)            
        if 'orient' in features:
            inputs.append(orient)
        if ('stack' in features) and (data['stack']!=None):
            inputs.append(stack)            
        if 'hog' in features:
            inputs.append(hog)
        if 'fft' in features:
            inputs.append(fft)  

        raw_imgs.append(grays)
        raw_edges.append(edges)      
      
    else:
        left_grays = np.concatenate([data['gray_left'] for data in data_sets if 'gray_left' in data], axis=0)
        left_edges = np.concatenate([data['edges_left'] for data in data_sets if 'edges_left' in data], axis=0)
        left_mag = np.concatenate([data['mag_left'] for data in data_sets if 'mag_left' in data], axis=0)
        left_orient = np.concatenate([data['orient_left'] for data in data_sets if 'orient_left' in data], axis=0)
        if(data['stack_left']!=None):
            left_stack = np.concatenate([data['stack_left'] for data in data_sets if 'stack_left' in data], axis=0)         
        left_hog = np.concatenate([data['hog_left'] for data in data_sets if 'hog_left' in data], axis=0)
        left_fft = np.concatenate([data['fft_left'] for data in data_sets if 'fft_left' in data], axis=0)        
       
        right_grays = np.concatenate([data['gray_right'] for data in data_sets if 'gray_right' in data], axis=0)
        right_edges = np.concatenate([data['edges_right'] for data in data_sets if 'edges_right' in data], axis=0)
        right_mag = np.concatenate([data['mag_right'] for data in data_sets if 'mag_right' in data], axis=0)
        right_orient = np.concatenate([data['orient_right'] for data in data_sets if 'orient_right' in data], axis=0)
        if(data['stack_right']!=None):
            right_stack = np.concatenate([data['stack_right'] for data in data_sets if 'stack_right' in data], axis=0)          
        right_hog = np.concatenate([data['hog_right'] for data in data_sets if 'hog_right' in data], axis=0)
        right_fft = np.concatenate([data['fft_right'] for data in data_sets if 'fft_right' in data], axis=0)
       
    
        if 'gray' in features:
            inputs.append(left_grays)
        if 'edges' in features:
            inputs.append(left_edges)
        if 'mag' in features:
            inputs.append(left_mag)            
        if 'orient' in features:
            inputs.append(left_orient)
        if ('stack' in features) and (data['stack_left']!=None):
            inputs.append(left_stack)             
        if 'hog' in features:
            inputs.append(left_hog)
        if 'fft' in features:
            inputs.append(left_fft)           

        if 'gray' in features:
            inputs.append(right_grays)
        if 'edges' in features:
            inputs.append(right_edges)
        if 'mag' in features:
            inputs.append(right_mag)            
        if 'orient' in features:
            inputs.append(right_orient)
        if ('stack' in features) and (data['stack_right']!=None):
            inputs.append(right_stack)               
        if 'hog' in features:
            inputs.append(right_hog)
        if 'fft' in features:
            inputs.append(right_fft)
                
        raw_imgs.append(left_grays)
        raw_imgs.append(right_grays)
        raw_edges.append(left_edges)   
        raw_edges.append(right_edges)

    labels = np.concatenate(label_set, axis=0)

    return inputs, labels, raw_imgs, raw_edges

def get_sample(inputs, labels, index=None):
    if (index==None):
        index = np.random.choice(len(labels))
    input = [img[index:index+1] for img in inputs]
    label = labels[index]
    return input, label, index