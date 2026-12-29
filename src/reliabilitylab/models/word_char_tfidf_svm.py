"""Hybrid word- and character-level TF-IDF + Linear SVM."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def build_word_char_tfidf_svm() -> Pipeline:
    """Build a hybrid word/character TF-IDF Linear SVM.

    Each branch is independently L2-normalized by its vectorizer before the
    feature spaces are concatenated. The word branch captures lexical
    unigrams/bigrams; the character branch captures subword and morphology
    patterns that can survive some surface-form corruption.
    """
    features = FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ],
        transformer_weights={"word": 1.0, "character": 1.0},
    )
    return Pipeline(
        steps=[
            ("features", features),
            (
                "classifier",
                LinearSVC(
                    C=1.0,
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )
