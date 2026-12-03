import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Load CSV
df = pd.read_csv('scraped_blogs.csv')  # Replace with your CSV path

# Preprocess (example: drop NaNs, select text column)
df = df.dropna()
texts = df['text'].astype(str).tolist()  

# Generate embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(texts, show_progress_bar=True)

# Store in FAISS vector DB
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

faiss.write_index(index, 'vector_db.index')