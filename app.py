import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\..*")

import gradio as gr
import nltk
from nltk.tokenize import word_tokenize
from transformers import AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Setup
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Tab 1 tokenizer
bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Tab 2 sentiment pipeline
sentiment_pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    top_k=None
)

# Tab 3 embedding model
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Tab 4 zero-shot pipeline (Optional)
zero_shot_pipe = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# Tab 5 NER pipeline (Innovation)
ner_pipe = pipeline(
    "token-classification",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"   # groups subwords into full entities
)

# Tab 1
def tokenize_compare(text: str):
    if not text or not text.strip():        return "[]", 0, "[]", 0

    nltk_tokens = word_tokenize(text)
    bert_tokens = bert_tokenizer.tokenize(text)

    return (
        " ".join(nltk_tokens),
        len(nltk_tokens),
        " ".join(bert_tokens),
        len(bert_tokens),
    )

# Tab 2
def analyze_sentiment(text: str):
    if not text or not text.strip():
        return "Please enter some text."

    results = sentiment_pipe(text)[0]
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    lines = []
    top = results[0]["label"].title()
    lines.append(f"Predicted: {top}")

    for r in results:
        label = r["label"].title()
        score_pct = round(r["score"] * 100, 2)
        lines.append(f"{label}: {score_pct}%")

    return "\n".join(lines)

# Tab 3
def semantic_similarity(text1: str, text2: str):
    if not text1 or not text1.strip() or not text2 or not text2.strip():
        return "Please enter both Text 1 and Text 2."

    emb1 = embedder.encode([text1])
    emb2 = embedder.encode([text2])

    score = cosine_similarity(emb1, emb2)[0][0]
    return f"{score:.4f}"

# Tab 4 (Optional): Zero-shot
def zero_shot_classify(text: str, labels: str):
    """
    labels: comma-separated list of categories
    returns: confidence per label
    """
    if not text or not text.strip():
        return "Please enter some text."
    if not labels or not labels.strip():
        return "Please enter comma-separated labels (e.g., Politics, Tech, Sports)."

    label_list = [l.strip() for l in labels.split(",") if l.strip()]
    if len(label_list) == 0:
        return "No valid labels found. Please provide comma-separated labels."

    result = zero_shot_pipe(text, candidate_labels=label_list)

    lines = []
    for label, score in zip(result["labels"], result["scores"]):
        lines.append(f"{label}: {round(score * 100, 2)}%")

    return "\n".join(lines)

# Tab 5 (Innovation): NER
def extract_entities(text: str):
    """
    Returns:
      1) A readable list of extracted entities with confidence
      2) Total number of entities
    """
    if not text or not text.strip():
        return "Please enter some text.", 0

    entities = ner_pipe(text)

    if not entities:
        return "No entities detected.", 0

    lines = []
    for ent in entities:
        label = ent.get("entity_group", "ENTITY")
        word = ent.get("word", "").strip()
        score = round(ent.get("score", 0.0) * 100, 2)
        lines.append(f"{label}: {word} ({score}%)")

    return "\n".join(lines), len(entities)


with gr.Blocks(title="NLP Toolkit - Multi Task Project") as app:
    gr.Markdown("# NICK'S NLP Multi-Task Toolkit")
    gr.Markdown(
        "Interactive NLP application demonstrating tokenization, sentiment analysis, semantic similarity, and more."
    )

    with gr.Tabs():
        #  TAB 1: TOKENIZATION
        with gr.Tab("Tokenization"):
            gr.Markdown("## Text Preprocessing — Tokenization")
            gr.Markdown(
                "Compare **NLTK word-level** tokens vs **BERT subword** tokens (how transformers see text)."
            )

            text_in = gr.Textbox(
                label="Enter text",
                value="Natural Language Processing is fascinating!",
                lines=3,
            )
            run_btn = gr.Button("Tokenize")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### NLTK (word-level)")
                    nltk_tokens_out = gr.Textbox(label="Tokens", lines=6)
                    nltk_count_out = gr.Number(label="Token count", precision=0)

                with gr.Column():
                    gr.Markdown("### BERT (subword-level)")
                    bert_tokens_out = gr.Textbox(label="Tokens", lines=6)
                    bert_count_out = gr.Number(label="Token count", precision=0)

            run_btn.click(
                fn=tokenize_compare,
                inputs=text_in,
                outputs=[nltk_tokens_out, nltk_count_out, bert_tokens_out, bert_count_out],
            )

        # TAB 2: SENTIMENT
        with gr.Tab("Sentiment Analysis"):
            gr.Markdown("## Sentiment & Emotion Analysis")
            gr.Markdown("Transformer-based sentiment with confidence breakdown.")

            sentiment_in = gr.Textbox(
                label="Enter text",
                value="I absolutely love this course, it’s been super helpful.",
                lines=3,
            )
            sentiment_btn = gr.Button("Analyze sentiment")
            sentiment_out = gr.Textbox(label="Result", lines=6)

            sentiment_btn.click(
                fn=analyze_sentiment,
                inputs=sentiment_in,
                outputs=sentiment_out
            )

        #TAB 3: SEMANTIC SIMILARITY
        with gr.Tab("Semantic Similarity"):
            gr.Markdown("## Semantic Similarity Check")
            gr.Markdown(
                "Computes **cosine similarity** between sentence embeddings using MiniLM."
            )

            t1 = gr.Textbox(label="Text 1", value="I like football.", lines=2)
            t2 = gr.Textbox(label="Text 2", value="I enjoy soccer.", lines=2)
            sim_btn = gr.Button("Compute similarity")
            sim_out = gr.Textbox(label="Similarity Score (cosine)", lines=1)

            sim_btn.click(
                fn=semantic_similarity,
                inputs=[t1, t2],
                outputs=sim_out
            )

        # TAB 4: ZERO-SHOT (OPTIONAL)
        with gr.Tab("Zero-Shot Classification"):
            gr.Markdown("## Zero-Shot Topic Classification")
            gr.Markdown("Categorize text into arbitrary labels **without specific training**.")

            zs_text = gr.Textbox(
                label="Enter text",
                value="Apple released a new iPhone with advanced AI features.",
                lines=3
            )
            zs_labels = gr.Textbox(
                label="Comma-separated labels",
                value="Technology, Politics, Sports, Finance"
            )

            zs_btn = gr.Button("Classify")
            zs_out = gr.Textbox(label="Results", lines=6)

            zs_btn.click(
                fn=zero_shot_classify,
                inputs=[zs_text, zs_labels],
                outputs=zs_out
            )

        #  TAB 5: INNOVATION (NER)
        with gr.Tab("Innovation"):
            gr.Markdown("## Innovation — Named Entity Recognition (NER)")
            gr.Markdown("Extract **people, organizations, locations, and dates** from text.")

            ner_in = gr.Textbox(
                label="Enter text",
                value="Barack Obama visited Paris on Monday and met Emmanuel Macron at the Elysee Palace.",
                lines=3,
            )
            ner_btn = gr.Button("Extract entities")

            ner_out = gr.Textbox(label="Detected entities", lines=8)
            ner_count = gr.Number(label="Entity count", precision=0)

            ner_btn.click(
                fn=extract_entities,
                inputs=ner_in,
                outputs=[ner_out, ner_count]
            )

app.launch()