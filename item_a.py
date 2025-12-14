import os
from collections import Counter
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

N_GRAM = 3      # valor típico e defensável
TOP_N  = 1000    # dimensão do vetor

def read_sequence(file_path):
    with open(file_path, "r") as f:
        content = f.read().strip()
        return content.split()  # lista de system calls (strings)
    
def generate_ngrams(sequence, n):
    return [
        tuple(sequence[i:i+n])
        for i in range(len(sequence) - n + 1)
    ]

def build_vocabulary(sequences, n, top_n):
    counter = Counter()

    for seq in sequences:
        ngrams = generate_ngrams(seq, n)
        counter.update(ngrams)

    most_common = counter.most_common(top_n)
    vocabulary = {ngram: idx for idx, (ngram, _) in enumerate(most_common)}

    return vocabulary


def vectorize_sequence(sequence, vocabulary, n):
    vector = np.zeros(len(vocabulary), dtype=float)
    ngrams = generate_ngrams(sequence, n)

    for ng in ngrams:
        if ng in vocabulary:
            vector[vocabulary[ng]] += 1

    if vector.sum() > 0:
        vector = vector / vector.sum()  # normalização

    return vector

def load_normal_data(folder):
    sequences = []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        if os.path.isfile(path):
            sequences.append(read_sequence(path))
    return sequences

def load_attack_data(folder):
    sequences = []
    for attack_type in os.listdir(folder):
        attack_path = os.path.join(folder, attack_type)
        if os.path.isdir(attack_path):
            for file in os.listdir(attack_path):
                file_path = os.path.join(attack_path, file)
                sequences.append(read_sequence(file_path))
    return sequences

if __name__ == "__main__":
    print("item a)")
    train_normal = load_normal_data("ADFA-LD/Training_Data_Master")
    val_normal   = load_normal_data("ADFA-LD/Validation_Data_Master")
    attack_sequences = load_attack_data("ADFA-LD/Attack_Data_Master")

    vocab = build_vocabulary(train_normal, N_GRAM, TOP_N)

    X_train = np.array([
        vectorize_sequence(seq, vocab, N_GRAM)
        for seq in train_normal
    ])

    y_train = np.zeros(len(X_train))  # NORMAL = 0

    X_val_normal = np.array([
        vectorize_sequence(seq, vocab, N_GRAM)
        for seq in val_normal
    ])

    y_val_normal = np.zeros(len(X_val_normal))  # NORMAL

    X_attack = np.array([
        vectorize_sequence(seq, vocab, N_GRAM)
        for seq in attack_sequences
    ])

    y_attack = np.ones(len(X_attack))  # ATAQUE = 1

    X_train_full = np.vstack([X_train, X_attack[:len(X_train)//10]])
    y_train_full = np.concatenate([y_train, y_attack[:len(X_train)//10]])

    X_test = np.vstack([X_val_normal, X_attack])
    y_test = np.concatenate([y_val_normal, y_attack])

    clf = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        random_state=42
    )

    clf.fit(X_train_full, y_train_full)
    
    y_pred = clf.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)

    print("Matriz de Confusão:")
    print(cm)

    print(f"Acurácia: {acc:.4f}")





