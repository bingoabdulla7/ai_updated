import os
import librosa
import noisereduce as nr
import numpy as np
import torch
import whisper
import json
import re
from transformers import Wav2Vec2Processor, Wav2Vec2Model, AutoTokenizer, AutoModelForSequenceClassification, pipeline
from sentence_transformers import SentenceTransformer
from keybert import KeyBERT
import matplotlib.pyplot as plt
from wordcloud import WordCloud
# Arabic stopwords list (simplified)
ARABIC_STOPWORDS = {
    'في', 'من', 'إلى', 'على', 'هذا', 'هذه', 'ذلك', 'تلك', 'التي', 'الذي', 'التي', 'التي',
    'كان', 'كانت', 'يكون', 'تكون', 'هو', 'هي', 'هم', 'هن', 'أنت', 'أنتم', 'أنتن',
    'أنا', 'نحن', 'له', 'لها', 'لهم', 'لهن', 'لهما', 'لهما', 'بعد', 'قبل', 'عند',
    'مع', 'بدون', 'حول', 'خلال', 'بين', 'ضد', 'لأجل', 'من أجل', 'بسبب', 'بعد',
    'أول', 'ثاني', 'ثالث', 'رابع', 'خامس', 'سادس', 'سابع', 'ثامن', 'تاسع', 'عاشر'
}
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
TEXT_EMB_DIM = 512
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
text_model = SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased-v2", device="cpu")

# Initialize KeyBERT with multilingual model
kw_model = KeyBERT(text_model)

# Load punctuation restoration model (optional)
try:
    punct_model_name = "1-800-BAD-CODE/punct_cap_seg_47_language"
    punct_pipe = pipeline("text2text-generation", model=punct_model_name, tokenizer=punct_model_name)
except Exception:
    punct_pipe = None

# Load sentiment analysis models
try:
    en_model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    en_sentiment = pipeline("sentiment-analysis", model=en_model_name, tokenizer=en_model_name)
except Exception:
    en_sentiment = None

try:
    ar_model_name = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
    ar_sentiment = pipeline("sentiment-analysis", model=ar_model_name, tokenizer=ar_model_name)
except Exception:
    ar_sentiment = None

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

def transcribe_audio(file_path, lang=None):
    # Load audio with librosa and resample to 16kHz (required by whisper)
    audio, sr = librosa.load(file_path, sr=16000, mono=True)
    if lang == "auto":
        lang = None  # Let whisper auto-detect
    result = whisper_model.transcribe(audio, language=lang)
    return result["text"]

def compute_text_embedding(text):
    embedding = text_model.encode(text)
    return embedding.reshape(1, -1)

def clean_arabic_text(text):
    words = text.split()
    return " ".join([w for w in words if w not in ARABIC_STOPWORDS])

def extract_keywords_from_text(text, top_n=5):
    try:
        cleaned = clean_arabic_text(text)
        keywords = kw_model.extract_keywords(cleaned, top_n=top_n, stop_words=None)
        return ", ".join([kw for kw, score in keywords])
    except Exception as e:
        return ""

def restore_punctuation(text):
    if not punct_pipe:
        return text
    try:
        out = punct_pipe(text, max_length=len(text.split()) + 50)
        return out[0].get("generated_text", text)
    except Exception:
        return text

def contains_arabic(text):
    return bool(re.search(r'[\u0600-\u06FF]', text))

def label_to_num(label):
    label_low = label.lower()
    if "neg" in label_low or label_low.endswith("0") or "label_0" in label_low:
        return -1
    if "neu" in label_low or label_low.endswith("1") or "label_1" in label_low:
        return 0
    if "pos" in label_low or label_low.endswith("2") or "label_2" in label_low:
        return 1
    # fallback neutral
    return 0

def chunk_text(text, chunk_size=50, min_size=30):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        ch = words[i:i+chunk_size]
        if len(ch) < min_size and chunks:
            chunks[-1].extend(ch)  # merge into previous
        else:
            chunks.append(ch)
    return [" ".join(ch) for ch in chunks if ch]

def analyze_sentiment_multilingual(text, chunk_words=200):
    punct_text = restore_punctuation(text)
    # Use improved chunking with minimum 30 words
    chunks = chunk_text(punct_text, chunk_size=chunk_words, min_size=30)

    is_ar = contains_arabic(text)
    pipe = ar_sentiment if is_ar and ar_sentiment else en_sentiment
    if not pipe:
        # fallback to any available pipeline
        pipe = ar_sentiment or en_sentiment

    details = []
    negative_chunks = 0
    positive_chunks = 0
    total_chunks = 0
    
    for ch in chunks:
        if not ch.strip():
            continue
        try:
            # Ensemble sentiment for Arabic if both models available
            if is_ar and ar_sentiment and en_sentiment:
                res_ar = ar_sentiment(ch[:512])[0]
                res_en = en_sentiment(ch[:512])[0]
                num_ar = label_to_num(res_ar["label"])
                num_en = label_to_num(res_en["label"])
                num = (num_ar + num_en) / 2
                sc = (res_ar["score"] + res_en["score"]) / 2
                lab = f"AR:{res_ar['label']}|EN:{res_en['label']}"
            else:
                res = pipe(ch[:512])[0]
                lab = res.get("label", "")
                sc = float(res.get("score", 0.0))
                num = label_to_num(lab)
        except Exception:
            lab, sc, num = "ERROR", 0.0, 0
        
        total_chunks += 1
        
        # Count strong sentiments
        if num == -1 and sc > 0.7:  # Strong negative
            negative_chunks += 1
        elif num == 1 and sc > 0.7:  # Strong positive
            positive_chunks += 1
            
        details.append({"text": ch, "label": lab, "score": sc, "num": num})

    # New aggregation rules
    if total_chunks == 0:
        return "NEUTRAL", 0.0, details
        
    negative_ratio = negative_chunks / total_chunks
    positive_ratio = positive_chunks / total_chunks
    
    if negative_ratio >= 0.3:  # At least 30% strong negative
        return "NEGATIVE", round(negative_ratio, 3), details
    elif positive_ratio >= 0.3:  # At least 30% strong positive
        return "POSITIVE", round(positive_ratio, 3), details
    else:
        return "NEUTRAL", 0.0, details


def create_visualizations(df):
    """Create visualizations from the analysis results"""
    print("Creating visualizations...")
    
    # 1. Sentiment Distribution
    sentiment_counts = df['sentiment'].str.extract(r'(\w+)')[0].value_counts()
    plt.figure(figsize=(6,4))
    sentiment_counts.plot(kind='bar', color=['green','red','gray'])
    plt.title("Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("sentiment_distribution.png")
    plt.close()
    print("✓ Saved sentiment_distribution.png")
    
    # 2. Keywords Word Cloud
    all_keywords = " ".join(df['keywords'].dropna().tolist())
    if all_keywords.strip():  # Only create if there are keywords
        # Try to find a font that supports Arabic characters
        import matplotlib.font_manager as fm
        
        # Get available fonts
        available_fonts = [f.name for f in fm.fontManager.ttflist]
        
        # Look for Arabic-compatible fonts
        arabic_fonts = [
            'Arial Unicode MS', 'Tahoma', 'Segoe UI', 'Microsoft YaHei', 
            'Noto Sans Arabic', 'DejaVu Sans', 'Liberation Sans'
        ]
        
        font_path = None
        for font_name in arabic_fonts:
            if font_name in available_fonts:
                font_path = fm.findfont(fm.FontProperties(family=font_name))
                break
        
        # If no Arabic font found, try to use a system font
        if not font_path:
            try:
                # Try to use a default system font that might support Arabic
                font_path = fm.findfont(fm.FontProperties(family='sans-serif'))
            except:
                font_path = None
        
        # Create wordcloud with font support
        wordcloud_params = {
            'width': 800, 
            'height': 400, 
            'background_color': 'white', 
            'colormap': 'viridis',
            'max_words': 100,
            'relative_scaling': 0.5,
            'random_state': 42
        }
        
        if font_path:
            wordcloud_params['font_path'] = font_path
            print(f"Using font: {font_path}")
        else:
            print("⚠ No Arabic-compatible font found, using default font")
        
        wordcloud = WordCloud(**wordcloud_params).generate(all_keywords)
        
        plt.figure(figsize=(10,5))
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("keywords_wordcloud.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved keywords_wordcloud.png")
    else:
        print("⚠ No keywords found for word cloud")

def main():
    """Main processing pipeline"""
    # --------------------------
    # Process audio files
    # --------------------------
    
    # Use global variables
    global csv_rows, next_sno, audio_index, text_index
    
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
        aggregated_label, agg_conf, details = analyze_sentiment_multilingual(transcript)
        sentiment = f"{aggregated_label} ({agg_conf})"
    
        # Debug logging
        punct_text = restore_punctuation(transcript)
        print(f"File: {audio_file} → Transcript snippet: {transcript[:120]}")
        print(f"Punctuated snippet: {punct_text[:120]}")
        print(f"Sentiment: {sentiment}")
        print(f"Chunks analyzed: {len(details)}")
        print("-" * 50)
    
        # Add row for CSV
        csv_rows.append({
            "s.no": next_sno,
            "file_name": audio_file,
            "transcription": transcript,
            "keywords": keywords,
            "sentiment": sentiment
        })
        next_sno += 1
    
        # Save CSV and FAISS after each file 
        pd.DataFrame(csv_rows).to_csv("analysis_new.csv", index=False, encoding="utf-8-sig")
        faiss.write_index(audio_index, AUDIO_INDEX_FILE)
        faiss.write_index(text_index, TEXT_INDEX_FILE)
    
    print("Pipeline complete: embeddings and CSV updated")
    
    # Create visualizations
    if csv_rows:  # Only create visualizations if we have data
        df = pd.DataFrame(csv_rows)
        create_visualizations(df)
    else:
        print("No data to visualize")

if __name__ == "__main__":
    main()
