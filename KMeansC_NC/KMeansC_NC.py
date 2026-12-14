import os
import numpy as np
import pickle
import logging

from datetime import datetime
from dataclasses import dataclass

from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, top_k_accuracy_score, pairwise_distances

from collections import Counter
from imblearn.over_sampling import SMOTE, RandomOverSampler

CV_SPLITS = [5, 10]

versoes_validas = ["v1_media", "v2_media_std", "v3_media_std_freq", "v4_novas_features", "v5_novo_filtro", "v6_perch"]

print("Selecione a versão do dataset:")
for i, v in enumerate(versoes_validas, 1):
    print(f"{i} - {v}")

entrada = input("Digite o número da versão desejada: ").strip()

if not entrada.isdigit():
    logging.error("Entrada inválida! Digite um número.")
    exit()

idx = int(entrada) - 1

if idx < 0 or idx >= len(versoes_validas):
    logging.error("Versão inválida!")
    exit()

DATA_VERSION = versoes_validas[idx]

estrategias_validas = ["none", "ros", "smote"]

NOMES_ESTRATEGIAS = {
    "none":  "Sem balanceamento (baseline)",
    "ros":   "Random Oversampling",
    "smote": "SMOTE (Synthetic Minority Over-sampling)",
}

print("\nSelecione a estratégia de balanceamento:")
for i, e in enumerate(estrategias_validas, 1):
    print(f"{i} - {e:<6s} ({NOMES_ESTRATEGIAS[e]})")

entrada = input("Digite o número da estratégia desejada: ").strip()

if not entrada.isdigit():
    logging.error("Entrada inválida! Digite um número.")
    exit()

idx = int(entrada) - 1

if idx < 0 or idx >= len(estrategias_validas):
    logging.error("Estratégia inválida!")
    exit()
    
REBALANCE = estrategias_validas[idx]

########## CONFIGURAÇÃO LOGGING #################

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

@dataclass
class DatasetConfig:
    nome: str
    path_matrizes: str
    path_modelos: str
    path_folds: str
    
DATASET_CONFIGS = {
    "segmentado": DatasetConfig(
        nome="Áudios Segmentados",
        path_matrizes=f"{DATA_VERSION}/{REBALANCE}/matrizesProba_kmeansc_nc_treinoSegmentado", # NEAREST-CENTROID
        path_modelos=f"{DATA_VERSION}/{REBALANCE}/modelos_kmeansc_nc_treinoSegmentado",
        path_folds=f"../folds/{DATA_VERSION}/segmentado"
    ),
}

########## FUNÇÕES UTILITÁRIAS ##################

def salvar_objeto(obj, caminho):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, "wb") as f:
        pickle.dump(obj, f)

def carregar_objeto(caminho):
    with open(caminho, "rb") as f:
        return pickle.load(f)

def preparar_pastas(*pastas):
    for pasta in pastas:
        os.makedirs(pasta, exist_ok=True)

def balancear(X, y, strategy, random_state=10):
    n_antes = len(y)
    n_classes = len(np.unique(y))
    contagem = Counter(y)
    majoritaria = max(contagem.values())

    if strategy == "none":
        return X, y

    if strategy == "ros":
        Xb, yb = RandomOverSampler(random_state=random_state).fit_resample(X, y)

    elif strategy == "smote":
        min_count = min(contagem.values())
        k = min(5, min_count - 1)
        if k < 1:
            logging.warning(f"Classe minoritária tem {min_count} amostra(s); SMOTE inviável, usando ROS como fallback.")
            Xb, yb = RandomOverSampler(random_state=random_state).fit_resample(X, y)
        else:
            Xb, yb = SMOTE(random_state=random_state, k_neighbors=k).fit_resample(X, y)
    else:
        raise ValueError(f"Estratégia de balanceamento desconhecida: {strategy}")

    logging.info(
        f"Balanceamento ({strategy}): antes={n_antes} | depois={len(yb)} | "
        f"geradas={len(yb) - n_antes} | classes={n_classes} | majoritária={majoritaria}"
    )
    return Xb, yb

def calcular_metricas(y_true, y_proba, classes, ka):
    y_pred = classes[np.argmax(y_proba, axis=1)]
    
    f1 = f1_score(y_true, y_pred, average="macro", labels=np.unique(y_true))
    topk = top_k_accuracy_score(y_true, y_proba, k=ka, labels=classes)
    
    return f1, topk
        
def selecionar_melhor_kmeans(k_values, X_treino, X_val, y_treino, y_val, ka):

    melhor_f1 = -1
    melhor_k = None

    for k in k_values:

        modelo = treinar_kmeansc(X_treino, y_treino, k)
        f1, _, _, _ = prever_kmeansc(modelo, X_val, y_val, ka)

        logging.info(f"k_por_classe={k} | F1 Val={f1:.2f}")

        if f1 > melhor_f1:
            melhor_f1 = f1
            melhor_k = k

    logging.info(f"Melhor k_por_classe: {melhor_k} | F1 Val: {melhor_f1:.2f}")

    return melhor_k, melhor_f1
      
def treinar_kmeansc(X_treino, y_treino, k_por_classe=2):
    
    scaler = StandardScaler()
    X_treino = scaler.fit_transform(X_treino)
    
    centroides = []
    labels_centroides = []
    
    classes = np.unique(y_treino)
    
    for classe in classes:
        X_classe = X_treino[y_treino == classe]
        n_amostras = len(X_classe)

        if n_amostras == 0:
            continue
        
        if n_amostras <= k_por_classe: # se k > amostras, usar numero de amostras como centroides
            
            #logging.info(
            #    f"Classe {classe}: {n_amostras} amostras <= k={k_por_classe} -> usando numero de amostras como centroides"
            #)
            
            centroides.append(X_classe)
            labels_centroides.extend([classe] * n_amostras)
        
        else:
            
            #logging.info(
            #    f"Classe {classe}: {n_amostras} amostras > k={k_por_classe} -> usando KMeans com k={k_por_classe}"
            #)

            kmeans = KMeans(
                n_clusters=k_por_classe,
                random_state=42,
                n_init="auto"
            )

            kmeans.fit(X_classe)

            centroides.append(kmeans.cluster_centers_)
            labels_centroides.extend([classe] * k_por_classe)
    
    centroides = np.concatenate(centroides, axis=0)
    labels_centroides = np.array(labels_centroides)
    
    return {
        "centroides": centroides,
        "labels": labels_centroides,
        "scaler": scaler
    }
    
def prever_kmeansc(modelo, X_teste, y_teste, ka):
    
    scaler = modelo["scaler"]
    centroides = modelo["centroides"]
    labels_centroides = modelo["labels"]
    
    X_teste = scaler.transform(X_teste)
    
    distancias = pairwise_distances(X_teste, centroides, metric="euclidean")
    idx_sorted = np.argsort(distancias, axis=1) #ordenar centroides por distancia (menor p maior)
    y_pred = labels_centroides[idx_sorted[:, 0]]
    
    ## conversão centroide para classe
    classes = np.unique(labels_centroides) 
    n_samples = X_teste.shape[0]

    y_proba_classes = np.full((n_samples, len(classes)), -np.inf)

    for i, classe in enumerate(classes):
        mask = labels_centroides == classe
        # pegar melhor centroide da classe
        y_proba_classes[:, i] = -np.min(distancias[:, mask], axis=1)
    
    ####################
    
    f1, topk = calcular_metricas(y_teste, y_proba_classes, classes, ka)
    
    return f1, topk, y_pred, y_proba_classes

def do_cv_kmeansc(ka, n_splits, config, k_values):
    
    path_matrizes = os.path.join(config.path_matrizes, f"{n_splits}fold")
    path_modelos = os.path.join(config.path_modelos, f"{n_splits}fold")
    
    preparar_pastas(path_matrizes, path_modelos)
    
    path_folds = os.path.join(config.path_folds, f"stratified_group_kfold_{n_splits}.pkl")

    if not os.path.exists(path_folds):
        raise FileNotFoundError("Folds ainda não foram gerados.")

    folds = carregar_objeto(path_folds)

    acuracias = []
    topkScores = []
    
    for fold_dict in folds:

        foldId = fold_dict["fold"]
                                
        X_treino = fold_dict["X_train"]
        y_treino = fold_dict["y_train"]
        
        X_teste = fold_dict["X_test"]
        y_teste = fold_dict["y_test"]
        
        logging.info(f"Amostras treino: {len(X_treino)}")
        logging.info(f"Amostras teste: {len(X_teste)}")
        logging.info(f"Espécies treino: {y_treino.nunique()}")
        logging.info(f"Espécies teste: {y_teste.nunique()}")

        logging.info(f"\n=== {n_splits}-FOLD | Fold {foldId + 1} ===")
        
        matriz_filename = os.path.join(path_matrizes, f"matriz_{foldId + 1}.pkl")
        modelo_filename = os.path.join(path_modelos, f"kmeansc_model_fold_{foldId + 1}.pkl")
        

        if os.path.exists(matriz_filename):
            logging.info("Carregando matriz salva...")

            matriz = carregar_objeto(matriz_filename)

            y_eval = matriz["y_true"]
            y_proba = matriz["y_proba"]
            classes = matriz["classes"]
            
            logging.info("Classes fora do modelo:", set(y_eval) - set(classes))

            f1, topk = calcular_metricas(y_eval, y_proba, classes, ka)

        else:

            if os.path.exists(modelo_filename):
                logging.info("Carregando modelo salvo...")
                modelo = carregar_objeto(modelo_filename)

            else:
                logging.info(f"Treinando modelo {foldId + 1}...")
                
                '''
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X_treino,
                    y_treino,
                    stratify=y_treino,
                    test_size=0.2,
                    random_state=1
                )
                '''
                gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=10)
                tr_idx, val_idx = next(gss.split(X_treino, y_treino, groups=fold_dict["groups_train"]))
                
                X_tr, X_val = X_treino.iloc[tr_idx].values, X_treino.iloc[val_idx].values
                y_tr, y_val = y_treino.iloc[tr_idx].values, y_treino.iloc[val_idx].values
                
                melhor_k, _ = selecionar_melhor_kmeans(
                    k_values,
                    X_tr,
                    X_val,
                    y_tr,
                    y_val,
                    ka
                )
                
                X_full = np.vstack((X_tr, X_val))
                y_full = np.concatenate((y_tr, y_val))
                X_full_bal, y_full_bal = balancear(X_full, y_full, REBALANCE)
                
                modelo = treinar_kmeansc(X_full_bal, y_full_bal, melhor_k)
                
                salvar_objeto(modelo, modelo_filename)
                logging.info("Modelo salvo.")

            logging.info("Calculando matriz...")

            f1, topk, y_pred, y_proba = prever_kmeansc(
                modelo,
                X_teste.values,
                y_teste.values,
                ka
            )

            classes = np.unique(modelo["labels"])

            salvar_objeto({
                "fold": foldId,
                "y_true": y_teste.values,
                "y_proba": y_proba,
                "classes": classes
            }, matriz_filename)

            logging.info("Matriz salva.")

        logging.info(f"F1-score: {f1:.2f}")
        logging.info(f"Top-{ka} Accuracy: {topk:.2f}")

        acuracias.append(f1)
        topkScores.append(topk)
        
    return acuracias, topkScores

def main():

    ka = int(input("Hiperparâmetro K (Top-K): "))
    
    print("\n##########################\n")

    print(f"VERSÃO = {DATA_VERSION}")
    print(f"Top-K = {ka}")
    
    logging.info("Selecione o tipo de dataset:\n1 - Segmentado")

    opcoes = {"1": "segmentado"}
    tipo = opcoes.get(input("Digite sua escolha: ").strip())

    if tipo is None:
        logging.error("Escolha inválida!")
        return

    config = DATASET_CONFIGS[tipo]
    
    resultados = {}
            
    for n_splits in CV_SPLITS:
        logging.info(f"EXPERIMENTO {n_splits}-FOLD")
        
        inicio_experimento = datetime.now()

        acuracias, topkAcuracias = do_cv_kmeansc(ka, n_splits, config, k_values=[1, 5, 10, 20, 50])
        
        final_experimento = datetime.now()
                
        resultados[n_splits] = {
            "f1": acuracias,
            "topk": topkAcuracias
        }
        
        logging.info(f"Tempo de Experimento - {n_splits} FOLD = {final_experimento - inicio_experimento}")

        #print(f"\n-- TESTE {config.nome.upper()} --")
        #print("F1-Score Macro:")
        #print(f"min: {min(acuracias):.2f}, max: {max(acuracias):.2f}, avg ± std: {np.mean(acuracias):.2f} ± {np.std(acuracias):.2f}")
        #print(f"\nTop-{ka} Score:")
        #print(f"min: {min(topkAcuracias):.2f}, max: {max(topkAcuracias):.2f}, avg ± std: {np.mean(topkAcuracias):.2f} ± {np.std(topkAcuracias):.2f}")
    
    for n_splits, resultado in resultados.items():
        f1s = resultado["f1"]
        topks = resultado["topk"]
            
        print(f"\n{n_splits}-FOLD:")
        print(f"F1 Macro = {np.mean(f1s):.2f}±{np.std(f1s):.2f}")
        print(f"Top-{ka} = {np.mean(topks):.2f} ± {np.std(topks):.2f}")

if __name__ == '__main__':
    startTime = datetime.now()
    main()
    endTime = datetime.now()
    print("Tempo de execução = ", endTime - startTime)