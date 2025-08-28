import nltk
import numpy as np
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from gensim.models import Word2Vec
from nltk.corpus import stopwords
import re

# Download necessary NLTK resources (only needs to be done once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# 1. Data Preparation (Synthetic Data)
fake_news = [
    "The Earth is flat. Scientists are hiding the truth.",
    "Vaccines cause autism. A new study proves it.",
    "5G towers spread coronavirus. It's a government conspiracy.",
    "Aliens have landed on Earth. The government is covering it up.",
    "Chocolate is a vegetable. Doctors recommend it daily."
]

real_news = [
    "The Earth is a sphere. Scientific evidence supports this.",
    "Vaccines are safe and effective. They prevent diseases.",
    "5G towers transmit radio waves. They do not spread viruses.",
    "No credible evidence of alien landings exists.",
    "Chocolate is a processed food. It should be consumed in moderation."
]

data = fake_news + real_news
labels = [0] * len(fake_news) + [1] * len(real_news)  # 0: Fake, 1: Real

# 2. Text Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [w for w in tokens if not w in stop_words]
    return tokens

processed_data = [preprocess_text(text) for text in data]

# 3. Knowledge Graph Construction (Simplified - using co-occurrence)
def build_knowledge_graph(processed_data, window_size=2):
    graph = nx.Graph()
    for sentence in processed_data:
        for i, word in enumerate(sentence):
            for j in range(max(0, i - window_size), min(len(sentence), i + window_size + 1)):
                if i != j:
                    graph.add_edge(word, sentence[j])
    return graph

knowledge_graph = build_knowledge_graph(processed_data)

# 4. Knowledge Graph Embedding (Word2Vec for node embeddings)
embedding_size = 100
word2vec_model = Word2Vec(processed_data, vector_size=embedding_size, window=5, min_count=1, workers=4)
word_vectors = word2vec_model.wv

def get_sentence_embedding(sentence, word_vectors, embedding_size):
    embeddings = [word_vectors[word] for word in sentence if word in word_vectors]
    if not embeddings:
        return np.zeros(embedding_size)  # Return zero vector if no words have embeddings
    return np.mean(embeddings, axis=0)

sentence_embeddings = [get_sentence_embedding(sentence, word_vectors, embedding_size) for sentence in processed_data]
X = np.array(sentence_embeddings)
y = np.array(labels)

# 5. Consistency Checking (Simplified - using distance to known facts)
# In a real system, this would involve comparing the news article's embedding
# to embeddings of known facts in a knowledge base. Here, we skip this step
# due to the synthetic nature of the data and the lack of a real knowledge base.
# Instead, we directly train a classifier on the sentence embeddings.

# 6. Classification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 7. Evaluation
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")