import re
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "in", "is", "it", "of", "on", "or", "that", "the", "to",
    "using", "with", "this", "these", "can", "into", "their"
}


def preprocess_corpus(documents):
    tokenized_docs = []
    for doc in documents:
        cleaned = re.sub(r"[^a-zA-Z\s]", "", doc.lower())
        tokens = [word for word in cleaned.split() if word not in STOPWORDS and len(word) > 1]
        if tokens:
            tokenized_docs.append(tokens)
    return tokenized_docs


def build_vocabulary(tokenized_docs):
    vocab = sorted({word for doc in tokenized_docs for word in doc})
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    idx_to_word = {idx: word for idx, word in enumerate(vocab)}
    return vocab, word_to_idx, idx_to_word


def generate_skipgram_pairs(tokenized_docs, word_to_idx, window_size):
    pairs = []
    for doc in tokenized_docs:
        indices = [word_to_idx[word] for word in doc]
        for center_pos, center_idx in enumerate(indices):
            start = max(0, center_pos - window_size)
            end = min(len(indices), center_pos + window_size + 1)
            for context_pos in range(start, end):
                if context_pos != center_pos:
                    pairs.append((center_idx, indices[context_pos]))
    return pairs


def softmax(x):
    shifted = x - np.max(x)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


class SkipGramWord2Vec:
    def __init__(self, vocab_size, embedding_dim, seed=42):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.w1 = rng.uniform(-0.5, 0.5, size=(vocab_size, embedding_dim))
        self.w2 = rng.uniform(-0.5, 0.5, size=(embedding_dim, vocab_size))

    def train(self, pairs, epochs=400, learning_rate=0.05):
        loss_history = []
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for center_idx, context_idx in pairs:
                h = self.w1[center_idx]
                logits = h @ self.w2
                probs = softmax(logits)

                total_loss -= np.log(probs[context_idx] + 1e-12)

                grad_out = probs.copy()
                grad_out[context_idx] -= 1.0

                grad_w2 = np.outer(h, grad_out)
                grad_h = self.w2 @ grad_out

                self.w1[center_idx] -= learning_rate * grad_h
                self.w2 -= learning_rate * grad_w2

            avg_loss = total_loss / len(pairs)
            loss_history.append(avg_loss)
            if epoch % 100 == 0 or epoch == 1:
                print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f}")
        return loss_history

    def get_embedding(self, word, word_to_idx):
        return self.w1[word_to_idx[word]]


def cosine_similarity(vec_a, vec_b):
    denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-12
    return float(np.dot(vec_a, vec_b) / denom)


def find_similar_words(target_word, embeddings, word_to_idx, idx_to_word, top_k=4):
    target_vec = embeddings[word_to_idx[target_word]]
    similarities = []
    for idx in range(len(word_to_idx)):
        word = idx_to_word[idx]
        if word != target_word:
            sim = cosine_similarity(target_vec, embeddings[idx])
            similarities.append((word, sim))
    similarities.sort(key=lambda item: item[1], reverse=True)
    return similarities[:top_k]


def main():
    corpus = [
        "Machine learning models learn patterns from numerical data.",
        "Supervised learning includes regression and classification algorithms.",
        "Linear regression and polynomial regression predict continuous target values.",
        "Decision tree and naive bayes classifiers predict discrete class labels.",
        "Unsupervised learning discovers hidden clusters in unlabeled data.",
        "Kmeans clustering groups similar data points around cluster centroids.",
        "Neural networks learn dense vector representations from text data.",
        "Deep neural networks train weights using gradient descent optimization.",
        "Word embeddings map vocabulary words into continuous vector space.",
        "Skipgram neural network predicts surrounding context words from target word.",
        "Similar words share nearby context and have high cosine similarity.",
        "Python libraries support machine learning data preprocessing and visualization.",
        "Feature scaling improves gradient descent convergence and clustering performance.",
        "Principal component analysis reduces high dimensional vectors into two dimensions."
    ]

    tokenized_docs = preprocess_corpus(corpus)
    vocab, word_to_idx, idx_to_word = build_vocabulary(tokenized_docs)
    pairs = generate_skipgram_pairs(tokenized_docs, word_to_idx, window_size=2)

    print("Word Embedding Generation (Skip-Gram Neural Network)")
    print(f"Documents count : {len(tokenized_docs)}")
    print(f"Vocabulary size : {len(vocab)}")
    print(f"Training pairs  : {len(pairs)}\n")

    model = SkipGramWord2Vec(vocab_size=len(vocab), embedding_dim=16, seed=42)
    loss_history = model.train(pairs, epochs=400, learning_rate=0.05)

    selected_words = ["learning", "neural", "regression", "clustering", "data", "word"]
    print("\nGenerated Word Embedding Vectors (first 8 dimensions shown):")
    for word in selected_words:
        if word in word_to_idx:
            vec = model.get_embedding(word, word_to_idx)
            print(f"{word:<12}: {np.round(vec[:8], 4)}")

    print("\nMost Similar Words (Cosine Similarity):")
    for word in ["learning", "neural", "regression", "data"]:
        if word in word_to_idx:
            similar = find_similar_words(word, model.w1, word_to_idx, idx_to_word, top_k=4)
            sim_str = ", ".join(f"{w} ({score:.3f})" for w, score in similar)
            print(f"{word:<12} -> {sim_str}")

    pca = PCA(n_components=2, random_state=42)
    reduced_embeddings = pca.fit_transform(model.w1)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 2.2]})

    axes[0].plot(range(1, len(loss_history) + 1), loss_history, color="purple", linewidth=2)
    axes[0].set_title("Skip-Gram Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], color="teal", alpha=0.75, s=45)
    for idx, word in idx_to_word.items():
        axes[1].annotate(word, (reduced_embeddings[idx, 0] + 0.02, reduced_embeddings[idx, 1] + 0.02), fontsize=8)
    axes[1].set_title("2D PCA Visualization of Learned Word Embeddings")
    axes[1].set_xlabel("PCA Component 1")
    axes[1].set_ylabel("PCA Component 2")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
