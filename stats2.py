import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

fa = pd.read_csv("/home/ida01/ew2218/delta/Data/processed/fa_data_process2_full.csv")
noneed = ['Serial-No:', 'main failure 1', 'Comment Main Failure 1', 'main failure 2', 'main failure 3', 'main failure 4', 'main failure 5', 'Symptom', 'Failure Cause', 'Failure Location', 'Failure Type', 'Failure Topic', 'Failure Topic 2', 'Failure Detail', 'Comment Arne']
fa = fa.drop(columns=noneed)

col1 = 'failure description'
col2 = 'arne'

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from collections import Counter

nltk.download('punkt')
nltk.download('stopwords')

def jaccard_similarity(sentence1, sentence2):
    stop_words = set(stopwords.words('english'))
    tokens1 = set(word_tokenize(str(sentence1).lower())) - stop_words
    tokens2 = set(word_tokenize(str(sentence2).lower())) - stop_words
    intersection = tokens1.intersection(tokens2)
    union = tokens1.union(tokens2)
    return len(intersection) / len(union) if union else 0

fa['nltk-similarity'] = fa.apply(lambda row: jaccard_similarity(row[col1], row[col2]), axis=1)

import spacy
# Load SpaCy model
nlp = spacy.load('en_core_web_lg')

def spacy_similarity(sentence1, sentence2):
    doc1 = nlp(str(sentence1))
    doc2 = nlp(str(sentence2))
    return doc1.similarity(doc2)

fa['spacy-similarity'] = fa.apply(lambda row: spacy_similarity(row[col1], row[col2]), axis=1)

from sentence_transformers import SentenceTransformer, util

# Define model name
model_name = 'all-MiniLM-L6-v2'

# Load Sentence Transformer model
model = SentenceTransformer(model_name)

# Assuming 'fa' DataFrame is already defined and contains 'failure description' and 'arne'
# Compute Sentence Embeddings
embeddings1 = model.encode(fa['failure description'].astype(str).tolist(), convert_to_tensor=True)
embeddings2 = model.encode(fa['arne'].astype(str).tolist(), convert_to_tensor=True)

# Compute Cosine Similarities
similarities = []
for i in range(len(fa)):
    similarity = util.pytorch_cos_sim(embeddings1[i], embeddings2[i]).item()
    similarities.append(similarity)

# Add similarities to DataFrame with model name as column name
similarity_column_name = f'similarity-{model_name.replace("/", "_").replace(":", "_")}'
fa[similarity_column_name] = similarities

# Define a stronger model name
model_name = 'all-mpnet-base-v2'

# Load Sentence Transformer model
model = SentenceTransformer(model_name)

# Assuming 'fa' DataFrame is already defined and contains 'failure description' and 'arne'
# Compute Sentence Embeddings
embeddings1 = model.encode(fa['failure description'].astype(str).tolist(), convert_to_tensor=True)
embeddings2 = model.encode(fa['arne'].astype(str).tolist(), convert_to_tensor=True)

# Compute Cosine Similarities
similarities = []
for i in range(len(fa)):
    similarity = util.pytorch_cos_sim(embeddings1[i], embeddings2[i]).item()
    similarities.append(similarity)

# Add similarities to DataFrame with model name as column name
similarity_column_name = f'similarity-{model_name.replace("/", "_").replace(":", "_")}'
fa[similarity_column_name] = similarities

# Define a strong model name
model_name = 'paraphrase-mpnet-base-v2'

# Load Sentence Transformer model
model = SentenceTransformer(model_name)

# Assuming 'fa' DataFrame is already defined and contains 'failure description' and 'arne'
# Compute Sentence Embeddings
embeddings1 = model.encode(fa['failure description'].astype(str).tolist(), convert_to_tensor=True)
embeddings2 = model.encode(fa['arne'].astype(str).tolist(), convert_to_tensor=True)

# Compute Cosine Similarities
similarities = []
for i in range(len(fa)):
    similarity = util.pytorch_cos_sim(embeddings1[i], embeddings2[i]).item()
    similarities.append(similarity)

# Add similarities to DataFrame with model name as column name
similarity_column_name = f'similarity-{model_name.replace("/", "_").replace(":", "_")}'
fa[similarity_column_name] = similarities

# Define a strong model name
model_name = 'all-distilroberta-v1'

# Load Sentence Transformer model
model = SentenceTransformer(model_name)

# Assuming 'fa' DataFrame is already defined and contains 'failure description' and 'arne'
# Compute Sentence Embeddings
embeddings1 = model.encode(fa['failure description'].astype(str).tolist(), convert_to_tensor=True)
embeddings2 = model.encode(fa['arne'].astype(str).tolist(), convert_to_tensor=True)

# Compute Cosine Similarities
similarities = []
for i in range(len(fa)):
    similarity = util.pytorch_cos_sim(embeddings1[i], embeddings2[i]).item()
    similarities.append(similarity)

# Add similarities to DataFrame with model name as column name
similarity_column_name = f'similarity-{model_name.replace("/", "_").replace(":", "_")}'
fa[similarity_column_name] = similarities

from transformers import GPT2Tokenizer, GPT2Model
from sklearn.metrics.pairwise import cosine_similarity
import torch

# Load the GPT-2 model and tokenizer
model_name = 'gpt2'
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2Model.from_pretrained(model_name)

# Define a function to get GPT-2 embeddings for a sentence
def get_gpt2_embeddings(text):
    inputs = tokenizer(text, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
    # Use the mean of the last hidden states as sentence embeddings
    return outputs.last_hidden_state.mean(dim=1).numpy()

# Assuming 'fa' DataFrame is already defined and contains 'failure description' and 'arne'
def compute_similarity(text1, text2):
    embedding1 = get_gpt2_embeddings(str(text1))
    embedding2 = get_gpt2_embeddings(str(text2))
    return cosine_similarity(embedding1, embedding2)[0][0]

# Compute similarities
fa[f'{model_name}-similarity'] = fa.apply(lambda row: compute_similarity(row['failure description'], row['arne']), axis=1)

from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
import torch
# Load the BERT model and tokenizer
model_name = 'bert-base-multilingual-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)

def get_bert_embeddings(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    # Use the mean of the last hidden states as sentence embeddings
    return outputs.last_hidden_state.mean(dim=1).numpy()

# Compute similarities
def compute_similarity(text1, text2):
    embedding1 = get_bert_embeddings(str(text1).lower())
    embedding2 = get_bert_embeddings(str(text2).lower())
    return cosine_similarity(embedding1, embedding2)[0][0]

fa[f'{model_name}-similarity'] = fa.apply(lambda row: compute_similarity(row['failure description'], row['arne']), axis=1)

from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
import torch

# Load the BERT model and tokenizer
model_name = 'bert-large-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)

def clean_text(text):
    return ' '.join(text.split())

def get_bert_embeddings(text):
    cleaned_text = clean_text(text)
    inputs = tokenizer(cleaned_text, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).numpy()

# Compute similarities
def compute_similarity(text1, text2):
    embedding1 = get_bert_embeddings(str(text1).lower())
    embedding2 = get_bert_embeddings(str(text2).lower())
    return cosine_similarity(embedding1, embedding2)[0][0]

# Compute similarities
fa[f'{model_name}-similarity'] = fa.apply(lambda row: compute_similarity(row['failure description'], row['arne']), axis=1)

fa.to_csv('/home/ida01/ew2218/delta/Data/processed/fa_data_process2_full_stats.csv', index=False)