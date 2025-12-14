import os
from collections import Counter
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

N_GRAM = 3
TOP_N  = 1500

def read_sequence(file_path):
    with open(file_path, "r") as f:
        return f.read().strip().split()

def generate_ngrams(sequence, n):
    return [
        tuple(sequence[i:i+n])
        for i in range(len(sequence) - n + 1)
    ]

def build_vocabulary(sequences, n, top_n):
    counter = Counter()
    for seq in sequences:
        counter.update(generate_ngrams(seq, n))
    most_common = counter.most_common(top_n)
    return {ngram: idx for idx, (ngram, _) in enumerate(most_common)}

def vectorize_sequence(sequence, vocabulary, n):
    vector = np.zeros(len(vocabulary), dtype=int)
    for ng in generate_ngrams(sequence, n):
        if ng in vocabulary:
            vector[vocabulary[ng]] += 1
    return vector

def load_normal_data(folder):
    return [
        read_sequence(os.path.join(folder, f))
        for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f))
    ]

def load_signature_train(normal_folder, attack_folder):
    X, y = [], []
    label_map = {}
    current_label = 0

    # NORMAL
    label_map["Normal"] = current_label
    for seq in load_normal_data(normal_folder):
        X.append(seq)
        y.append(current_label)
    current_label += 1

    # ATAQUES
    for attack_type in os.listdir(attack_folder):
        attack_path = os.path.join(attack_folder, attack_type)
        if os.path.isdir(attack_path):
            label_map[attack_type] = current_label
            for f in os.listdir(attack_path):
                X.append(read_sequence(os.path.join(attack_path, f)))
                y.append(current_label)
            current_label += 1

    return X, np.array(y), label_map

if __name__ == "__main__":

    normal_train = load_normal_data("ADFA-LD/Training_Data_Master")
    normal_val   = load_normal_data("ADFA-LD/Validation_Data_Master")
    normal_all   = normal_train + normal_val

    vocab = build_vocabulary(normal_all, N_GRAM, TOP_N)

    # -------- TREINO --------
    X_train_seq, y_train, label_map = load_signature_train(
        "ADFA-LD/Training_Data_Master",
        "ADFA-LD/Attack_Data_Master"
    )

    X_train = np.array([
        vectorize_sequence(seq, vocab, N_GRAM)
        for seq in X_train_seq
    ])

    X_test, y_test = [], []

    # normal (validação)
    for seq in normal_val:
        X_test.append(vectorize_sequence(seq, vocab, N_GRAM))
        y_test.append(label_map["Normal"])

    # ataques
    for attack_type in os.listdir("ADFA-LD/Attack_Data_Master"):
        attack_path = os.path.join("ADFA-LD/Attack_Data_Master", attack_type)
        if os.path.isdir(attack_path):
            for f in os.listdir(attack_path):
                X_test.append(
                    vectorize_sequence(
                        read_sequence(os.path.join(attack_path, f)),
                        vocab,
                        N_GRAM
                    )
                )
                y_test.append(label_map[attack_type])

    X_test = np.array(X_test)
    y_test = np.array(y_test)

    # -------- CLASSIFICADOR --------
    class_weight = {label_map["Normal"]: 2.5}

    clf = DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=10,
        class_weight=class_weight,
        random_state=42
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)

    print("Matriz de Confusão:")
    print(cm)
    print(f"Acurácia: {acc:.4f}")
