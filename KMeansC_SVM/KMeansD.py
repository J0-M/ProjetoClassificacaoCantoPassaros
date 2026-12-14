import os
import numpy as np
import pickle
import itertools
import logging

from datetime import datetime
from dataclasses import dataclass
from joblib import Parallel, delayed

from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, top_k_accuracy_score, pairwise_distances, classification_report

from collections import Counter
from imblearn.over_sampling import SMOTE, RandomOverSampler

CV_SPLITS = [5, 10]

versoes_validas = ["v1_media", "v2_media_std", "v3_media_std_freq", "v4_novas_features", "v6_perch"]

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
        path_matrizes=f"{DATA_VERSION}/{REBALANCE}/matrizesProba_kmeansd_treinoSegmentado",
        path_modelos=f"{DATA_VERSION}/{REBALANCE}/modelos_kmeansd_treinoSegmentado",
        path_folds=f"../folds/{DATA_VERSION}/segmentado"
    ),
}

########## FUNÇÕES UTILITÁRIAS ##################

def to_numpy(X):
    return X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)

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
        
def calcular_metricas(y_true, y_pred, y_proba, classes, k):
    f1 = f1_score(y_true, y_pred, average="macro", labels=np.unique(y_true))

    topk = top_k_accuracy_score(
        y_true,
        y_proba,
        k=k,
        labels=classes
    )

    return f1, topk
    

############################################
# FEATURE EXTRACTION
############################################

def gerar_distancias(X_scaled, centroides):
    return pairwise_distances(X_scaled, centroides, n_jobs=-1)

def extrair_features_agregadas(X_dist, modelo_kmeans, k): # global average pooling sobre o eixo de centroides da classe (distancias para cada classe (n*k) -> min, avg, std (n*3))
    n_amostras = X_dist.shape[0]
    blocos = []

    for _classe, (start, end) in modelo_kmeans["slices"].items():
        usar = min(k, end - start)
        bloco = X_dist[:, start:start + usar]

        f_min = bloco.min(axis=1)
        f_mean = bloco.mean(axis=1)
        f_std = bloco.std(axis=1) if usar > 1 else np.zeros(n_amostras, dtype=bloco.dtype)

        blocos.extend([f_min, f_mean, f_std])

    return np.column_stack(blocos)

############################################

def _fit_classe_kmeans(classe, X_scaled, y_arr, k_max):
    X_classe = X_scaled[y_arr == classe]
    n_amostras = len(X_classe)
    k = min(n_amostras, k_max)
    
    if k == n_amostras:
        return X_classe, classe
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    kmeans.fit(X_classe)
    
    return kmeans.cluster_centers_, classe

def treinar_kmeansc(X_treino_scaled, y_treino, k_max):
    y_arr = np.asarray(y_treino)
    classes = np.unique(y_arr)

    resultados = Parallel(n_jobs=-1)(
        delayed(_fit_classe_kmeans)(c, X_treino_scaled, y_arr, k_max)
        for c in classes
    )

    centroides, labels, slices = [], [], {}
    start = 0
    
    for c_cent, classe in resultados:
        end = start + len(c_cent)
        centroides.append(c_cent)
        labels.extend([classe] * len(c_cent))
        slices[classe] = (start, end)
        start = end

    return {
        "centroides": np.vstack(centroides),
        "labels": np.array(labels),
        "slices": slices,
    }

def _avaliar_combo(k, C, g, X_tr_dist, X_val_dist, modelo_kmeans, y_tr, y_val, labels_val):
    X_tr_k = extrair_features_agregadas(X_tr_dist, modelo_kmeans, k)
    X_val_k = extrair_features_agregadas(X_val_dist, modelo_kmeans, k)

    svm = SVC(C=C, gamma=g, cache_size=1000)
    svm.fit(X_tr_k, y_tr)
    pred = svm.predict(X_val_k)

    return f1_score(y_val, pred, average="macro", labels=labels_val)

def do_cv_kmeansd(ka, n_splits, config, k_values, Cs, gammas):
    path_matrizes = os.path.join(config.path_matrizes, f"{n_splits}fold")
    path_modelos = os.path.join(config.path_modelos, f"{n_splits}fold")
                
    preparar_pastas(path_matrizes, path_modelos)
    
    path_folds = os.path.join(config.path_folds, f"stratified_group_kfold_{n_splits}.pkl")
            
    if not os.path.exists(path_folds):
        raise FileNotFoundError("Folds ainda não foram gerados.")
            
    folds = carregar_objeto(path_folds)

    f1_scores = []
    topk_scores = []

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

        print(f"\n=== {n_splits}-FOLD | Fold {foldId + 1} ===")
        
        modelo_filename = os.path.join(path_modelos,f"kmeansd_model_fold_{foldId + 1}.pkl")
        matriz_filename = os.path.join(path_matrizes, f"matriz_{foldId + 1}.pkl")

        if os.path.exists(matriz_filename):
            logging.info("Carregando matriz salva...")

            matriz = carregar_objeto(matriz_filename)

            y_eval = matriz["y_true"]
            y_proba = matriz["y_proba"]
            classes = matriz["classes"]

            y_pred = classes[np.argmax(y_proba, axis=1)]

            f1, topk = calcular_metricas(y_eval, y_pred, y_proba, classes, ka)
            
            #f1_report = classification_report(y_teste, y_pred)
            #print(f"\n=== Classification Report Fold {foldId + 1} ===")
            #print(f1_report)
            
        else:
            
            if os.path.exists(modelo_filename):
                logging.info("Carregando modelo salvo...")
                modelo = carregar_objeto(modelo_filename)

                modelo_kmeans = modelo["kmeans"]
                scaler_dist = modelo["scaler_dist"]
                scaler_global = modelo["scaler_global"]
                svm = modelo["svm"]
                k_escolhido = modelo["k"]
            
            else:
                logging.info("Treinando modelo...")
                
                X_treino_np = to_numpy(X_treino)
                y_treino_arr = np.asarray(y_treino)
            
                gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=10)
                tr_idx, val_idx = next(gss.split(X_treino_np, y_treino_arr, groups=fold_dict["groups_train"]))
                
                X_tr, X_val = X_treino_np[tr_idx], X_treino_np[val_idx]
                y_tr, y_val = y_treino_arr[tr_idx], y_treino_arr[val_idx]
                
                scaler_global = StandardScaler()
                X_train_scaled = scaler_global.fit_transform(X_tr)
                X_val_scaled = scaler_global.transform(X_val)
                
                k_max = max(k_values)
                modelo_kmeans = treinar_kmeansc(X_train_scaled, y_tr, k_max)

                X_tr_dist = gerar_distancias(X_train_scaled, modelo_kmeans["centroides"])
                X_val_dist = gerar_distancias(X_val_scaled, modelo_kmeans["centroides"])

                scaler_dist = StandardScaler()
                X_tr_dist = scaler_dist.fit_transform(X_tr_dist)
                X_val_dist = scaler_dist.transform(X_val_dist)

                labels_val = np.unique(y_val)
                
                combos = [(k, C, g) for k in k_values for C in Cs for g in gammas]

                scores = Parallel(n_jobs=-1)(
                    delayed(_avaliar_combo)(
                        k, C, g,
                        X_tr_dist, X_val_dist,
                        modelo_kmeans,
                        y_tr, y_val, labels_val,
                    )
                    for k, C, g in combos
                )

                for (k, C, g), score in zip(combos, scores):
                    logging.info(f"[Fold {foldId+1}] k={k:>3} | C={C} | gamma={g} | F1_val={score:.3f}")

                best_idx = int(np.argmax(scores))
                melhor_k, C, g = combos[best_idx]
                melhor_f1 = scores[best_idx]
                
                logging.info(f"SVM final: k={melhor_k}, C={C}, gamma={g}, F1_val={melhor_f1:.3f}")
                
                k_escolhido = melhor_k

                X_full_dist = np.vstack((X_tr_dist, X_val_dist))
                y_full = np.concatenate((y_tr, y_val))
                X_full_bal, y_full_bal = balancear(X_full_dist, y_full, REBALANCE)

                X_full_k = extrair_features_agregadas(X_full_bal, modelo_kmeans, k_escolhido)

                svm = SVC(C=C, gamma=g, probability=True, cache_size=1000)
                svm.fit(X_full_k, y_full_bal)

                salvar_objeto({
                    "kmeans": modelo_kmeans,
                    "scaler_dist": scaler_dist,
                    "scaler_global": scaler_global,
                    "svm": svm,
                    "best_params": (C, g),
                    "k": k_escolhido,
                }, modelo_filename)

                logging.info("Modelo salvo.")
            
            ## Teste

            X_teste_np = to_numpy(X_teste)
            y_teste_arr = np.asarray(y_teste)

            X_teste_scaled = scaler_global.transform(X_teste_np)
            X_teste_dist = gerar_distancias(X_teste_scaled, modelo_kmeans["centroides"])
            X_teste_dist = scaler_dist.transform(X_teste_dist)

            X_teste_k = extrair_features_agregadas(X_teste_dist, modelo_kmeans, k_escolhido)

            y_pred = svm.predict(X_teste_k)
            y_proba = svm.predict_proba(X_teste_k)

            f1, topk = calcular_metricas(y_teste_arr, y_pred, y_proba, svm.classes_, ka)
            
            salvar_objeto({
                "fold": foldId,
                "y_true": y_teste_arr,
                "y_proba": y_proba,
                "classes": svm.classes_
            }, matriz_filename)
            
            logging.info("Matriz salva.")

        logging.info(f"F1={f1:.3f} | Top-{ka}={topk:.3f}")

        f1_scores.append(f1)
        topk_scores.append(topk)

    return f1_scores, topk_scores


def main():
    
    ka = int(input("Hiperparâmetro K (Top-K): "))
    
    print("\n##########################\n")
    
    print(f"VERSÃO = {DATA_VERSION}")
    print(f"Top-K = {ka}")
    
    logging.info("Selecione o tipo de dataset:\n1 - Segmentado\n2 - Completo")
    
    opcoes = {"1": "segmentado", "2": "completo"}
    tipo = opcoes.get(input("Digite sua escolha: ").strip())
    
    if tipo is None:
        logging.error("Escolha inválida!")
        return

    config = DATASET_CONFIGS[tipo]
    
    resultados = {}
        
    for n_splits in CV_SPLITS:
        logging.info(f"EXPERIMENTO {n_splits}-FOLD")
    
        inicio_experimento = datetime.now()
        
        acuracias, topkAcuracias = do_cv_kmeansd(
            ka, n_splits,
            config=config,
            k_values=[10, 20, 50, 100],
            Cs = [100, 1000],
            gammas = ['scale', 2e-2]
        )
        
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