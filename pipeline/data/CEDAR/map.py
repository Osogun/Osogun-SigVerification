import os
from pathlib import Path
import random
import math
import itertools
import numpy as np
import pandas as pd

### ITERTOOLS
# itertools to moduł standardowej biblioteki Pythona, który dostarcza szybkie, pamięciooszczędne narzędzia do tworzenia i łączenia iteratorów.
# iteratory są elementami, które pozwalają na iterowanie (przechodzenie) przez kolekcje danych, takie jak listy, krotki czy zbiory.
# mają te własnosć, że mogą być używane w pętlach (for) oraz generować wartości na żądanie (next), co jest szczególnie przydatne przy pracy z dużymi zbiorami danych.
# Itertools w szczególności zawiera funkcje do generowania kombinacji, permutacji, wariacji, iloczynów kartezjańskich, 
# oraz różne narzędzia do pracy na nieskończonych sekwencjach i filtrowania danych.

def prepare_data(dir_path="./train"):

    original_files_dir = os.path.join(dir_path, "GENUINE")
    forged_files_dir = os.path.join(dir_path, "FORGED")

    original_files = [f for f in os.listdir(original_files_dir) if f.endswith(".png")]
    forged_files = [f for f in os.listdir(forged_files_dir) if f.endswith(".png")]

    writers = {}

    for file in original_files:
        writer_id = file.split("_")[1] # Extract writer ID
        if writer_id not in writers.keys():
            writers[writer_id] = {
                "original": [],
                "forged": []
            }
        writers[writer_id]["original"].append(Path(original_files_dir,file))
    
    for file in forged_files:
        writer_id = file.split("_")[1] # Extract writer ID
        if writer_id not in writers.keys():
            writers[writer_id] = {
                "original": [],
                "forged": []
            }
        writers[writer_id]["forged"].append(Path(forged_files_dir,file))
    
    return writers

def prepare_dataset(data, ratio=0.9):
    '''
    Przygotowuje zestaw danych do trenowania/testowania modelu.
    Tworzy pary podpisów w trzech kategoriach:
    1. Pary pozytywne (genuine pairs): dwie próbki oryginalnych podpisów tego samego autora.
    2. Pary negatywne (forged pairs): oryginalny podpis i fałszywy podpis tego samego autora.
    3. Pary inne (other pairs): oryginalny podpis i oryginalny podpis innego autora.
    Parametry:
    - data: słownik z danymi autorów i ich podpisami.
    - ratio : stosunek par negatywnych do sumy par negatywnych i innych.
    Zwraca:
    - dataset: tablica NumPy z parami podpisów i etykietami (0 dla par pozytywnych, 1 dla negatywnych i innych - tj. podpisów sfałszowanych).
    '''
    writers_ids = list(data.keys())
    
    dataset = []
    
    for wid in writers_ids:
        writer_data = data[wid]
        original_signatures = writer_data["original"]
        forged_signatures = writer_data["forged"]

        positive_pairs = []
        negative_pairs = []
        other_pairs = []
        
        # --- Genuine pairs (kombinacje) ---
        # Iterujemy bo kombinacjach bez powtózeń, dzięki czemu unikamy powtórek
        for org, org2 in itertools.combinations(original_signatures, 2):
            positive_pairs.append((org, org2, 0))
        
        n_org = len(original_signatures)
        half = n_org // 2
        
        # --- Forged pairs: pierwsza połowa oryginałów ---
        # Tworzymy pary podpis fałszywy - podpis oryginalny
        # Używamy połowy oryginałów, ponieważ drugą połowę wykorzystamy do tworzenia other pairs
        for forg in forged_signatures:
            for org in original_signatures[:half]:
                negative_pairs.append((org, forg, 1))
        
        # --- other pairs: druga połowa oryginałów ---
        # Tworzymy pary podpis oryginalny - podpis innego autora
        all_other_ids = [oid for oid in writers_ids if oid != wid]
        other_cycle = itertools.cycle(all_other_ids)
        # generator cykliczny po innych autorach
        # zwraca iterator z autorami, po niskońcoznej pętli, tj. gdy dojdzie do końca listy, zaczyna od początku
        # np. [A, B, C] -> A, B, C, A, B, C, ...        
        
        for org in original_signatures[half:]:
            for i in range(len(positive_pairs)//half):
                other_id = next(other_cycle)
                other_org = random.choice(data[other_id]['original'])
                other_pairs.append((org, other_org, 1))
            
        # --- BALANSOWANIE ---
        # losowo mieszamy kolejność par
        random.shuffle(positive_pairs)
        random.shuffle(negative_pairs) 
        random.shuffle(other_pairs)

        # ustalamy ilość par w kategoriach fałszywe/zbieżne podpisy
        target = min(len(positive_pairs), len(negative_pairs), len(other_pairs))
        # przycinamy nadmiar par do ustalonej ilości - pary negatywne i trudne współdzielą kategorie
        positive_pairs = random.sample(positive_pairs, target)
        negative_pairs = random.sample(negative_pairs, math.ceil(target * ratio))
        other_pairs     = random.sample(other_pairs, math.ceil(target * (1 - ratio)))

        allpairs = []
        allpairs.extend(positive_pairs)
        allpairs.extend(negative_pairs)
        allpairs.extend(other_pairs)
        
        random.shuffle(allpairs)
        dataset.extend(allpairs)
        
    random.shuffle(dataset)
    dataset = np.array(dataset)
    return dataset
    

train_data = prepare_data(dir_path="./train")
test_data  = prepare_data(dir_path="./test")
train = prepare_dataset(train_data, ratio=0.8)
test = prepare_dataset(test_data, ratio=0.8)
    
 # --- ZAPIS DO CSV ---
train_df = pd.DataFrame(train, columns=["p1", "p2", "label"])
test_df  = pd.DataFrame(test,  columns=["p1", "p2", "label"])
    
train_df.to_csv("train_data_mapped.csv", index=False)
test_df.to_csv("test_data_mapped.csv", index=False)

print("Zapisano train_data_mapped.csv i test_data_mapped.csv")