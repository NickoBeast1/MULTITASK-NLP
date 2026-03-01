#  NLP Multi-Task Toolkit (Gradio)

A multi-tab NLP web application built with **Gradio** demonstrating core Natural Language Processing concepts from low-level text processing to advanced semantic understanding.

##  Features

###  Tab 1 – Tokenization
- NLTK word-level tokenization
- BERT subword tokenization
- Token comparison + token count

###  Tab 2 – Sentiment Analysis
- Transformer-based model (DistilBERT)
- Confidence breakdown (Positive vs Negative)

###  Tab 3 – Semantic Similarity
- Sentence embeddings (MiniLM)
- Cosine similarity computation
- Meaning distance comparison between sentences

###  Tab 4 – Zero-Shot Topic Classification
- Dynamic user-defined labels
- Uses `facebook/bart-large-mnli`
- No task-specific training required

###  Tab 5 – Innovation: Named Entity Recognition (NER)
- Extracts:
  - People
  - Organizations
  - Locations
- Confidence score per entity
- Entity count

---

##  Technologies Used

- Python
- Gradio
- HuggingFace Transformers
- Sentence Transformers
- Scikit-Learn
- NLTK

---

##  Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
