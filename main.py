import os
import librosa
import noisereduce as nr
import numpy as np
import torch
import whisper
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from sentence_transformers import SentenceTransformer
import faiss
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd

# --------------------------
# Config
# --------------------------
AUDIO_FOLDER = "audio_files"
SAMPLING_RATE = 16000
AUDIO_EMB_DIM = 768
TEXT_EMB_DIM = 384
OUTPUT_CSV = "audio_transcriptions.csv"
AUDIO_INDEX_FILE = "audio_embeddings.index"
TEXT_INDEX_FILE = "text_embeddings.index"

# --------------------------
# Load Models (CPU)
# --------------------------
device = "cpu"
whisper_model = whisper.load_model("small", device=device)
wav2vec_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device)
text_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

# --------------------------
# Initialize / Load FAISS indexes
# --------------------------
if os.path.exists(AUDIO_INDEX_FILE):
    audio_index = faiss.read_index(AUDIO_INDEX_FILE)
else:
    audio_index = faiss.IndexFlatL2(AUDIO_EMB_DIM)

if os.path.exists(TEXT_INDEX_FILE):
    text_index = faiss.read_index(TEXT_INDEX_FILE)
else:
    text_index = faiss.IndexFlatL2(TEXT_EMB_DIM)

# --------------------------
# Load existing CSV
# --------------------------
if os.path.exists(OUTPUT_CSV):
    df_existing = pd.read_csv(OUTPUT_CSV)
    processed_files = set(df_existing["file_name"].tolist())
    csv_rows = df_existing.to_dict(orient="records")
    next_sno = len(df_existing) + 1
else:
    processed_files = set()
    csv_rows = []
    next_sno = 1

# --------------------------
# Helper functions
# --------------------------
def preprocess_audio(file_path):
    y, sr = librosa.load(file_path, sr=SAMPLING_RATE, mono=True)
    y_denoised = nr.reduce_noise(y=y, sr=sr)
    return y_denoised, sr

def compute_audio_embedding(audio_array, sr):
    input_values = wav2vec_processor(audio_array, sampling_rate=sr, return_tensors="pt").input_values.to(device)
    with torch.no_grad():
        outputs = wav2vec_model(input_values).last_hidden_state
        embedding = outputs.mean(dim=1).cpu().numpy()
    return embedding

def transcribe_audio(file_path):
    result = whisper_model.transcribe(file_path)
    return result["text"]

def compute_text_embedding(text):
    embedding = text_model.encode(text)
    return embedding.reshape(1, -1)

def extract_keywords_from_text(text, top_n=5):
    vectorizer = CountVectorizer(stop_words='english')
    X = vectorizer.fit_transform([text])
    feature_names = vectorizer.get_feature_names_out()
    # Sum counts across the single document (just one row)
    counts = X.toarray().sum(axis=0)
    # Get top n keywords
    top_indices = counts.argsort()[-top_n:][::-1]
    keywords = [feature_names[i] for i in top_indices]
    return ", ".join(keywords)


# --------------------------
# Process audio files
# --------------------------

all_transcripts = [row["transcription"] for row in csv_rows]

for audio_file in os.listdir(AUDIO_FOLDER):
    if not audio_file.endswith((".wav", ".mp3")):
        continue
    if audio_file in processed_files:
        print(f"Skipping already processed file: {audio_file}")
        continue

    file_path = os.path.join(AUDIO_FOLDER, audio_file)
    print(f"Processing {audio_file}")

    # Preprocess audio
    y, sr = preprocess_audio(file_path)

    # Audio embedding
    audio_emb = compute_audio_embedding(y, sr)
    audio_index.add(audio_emb)

    # Transcription
    transcript = transcribe_audio(file_path)
    all_transcripts.append(transcript)

    # Text embedding
    text_emb = compute_text_embedding(transcript)
    text_index.add(text_emb)

    keywords = extract_keywords_from_text(transcript, top_n=5)

    # Add row for CSV
    csv_rows.append({
        "s.no": next_sno,
        "file_name": audio_file,
        "transcription": transcript,
        "keywords": keywords   
    })
    next_sno += 1

    # Save CSV and FAISS after each file 
    pd.DataFrame(csv_rows).to_csv("analysis.csv", index=False)
    faiss.write_index(audio_index, AUDIO_INDEX_FILE)
    faiss.write_index(text_index, TEXT_INDEX_FILE)



print("Pipeline complete: embeddings and CSV updated")
