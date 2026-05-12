"""Model configuration: HuggingFace model IDs used by the sentiment, ABSA, and
topic-modelling pipelines. Imported as `from src.config import CFG`."""

CFG = {
    # Multilingual XLM-R-base, 3-class sentiment classifier
    "sentiment_model_a": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    # Hungarian-specific XLM-R-base, 5-class HTS5 sentiment classifier
    "sentiment_model_b": "NYTK/sentiment-hts5-xlm-roberta-hungarian",
    # Multilingual sentence embedder used by BERTopic
    "embed_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    # huSpaCy model used for Hungarian sentence segmentation in the ABSA pipeline
    "huspacy_model": "hu_core_news_md",
    "device": "cpu",
    "batch_size": 8,
    "max_length": 512,
}
