import logging
import re
from typing import List, Optional, Callable, Dict, Any

from spacy.language import Language
from spacy.tokens import Doc, Span

from src.config import (
    DEFAULT_GLINER_MODEL,
    NER_LABELS,
)

from src.utils.spans import filter_spans

logger = logging.getLogger(__name__)

# Lazy imports
_GLiNER = None


def _get_gliner():
    """Lazy import of GLiNER."""
    global _GLiNER
    if _GLiNER is None:
        try:
            from gliner import GLiNER

            _GLiNER = GLiNER
        except ImportError:
            raise ImportError(
                "gliner package required for GLiNER NER. "
                "Install with: pip install gliner"
            )
    return _GLiNER

# ============================================================================
# LELA GLiNER NER Component
# ============================================================================

# @Language.factory(
#     "ner_pipeline_lela_gliner",
#     default_config={
#         "model_name": DEFAULT_GLINER_MODEL,
#         "labels": list(NER_LABELS),
#         "threshold": 0.5,
#         # "context_mode": "sentence",
#     },
# )
# def create_lela_gliner_component(
#     nlp: Language,
#     name: str,
#     model_name: str,
#     labels: List[str],
#     threshold: float,
#     # context_mode: str,
# ):
#     """Factory for LELA GLiNER NER component."""
#     return GLiNERComponent(
#         nlp=nlp,
#         model_name=model_name,
#         labels=labels,
#         threshold=threshold,
#         # context_mode=context_mode,
#     )

class GLiNERComponent:
    """
    Zero-shot GLiNER NER component for spaCy.

    Uses the GLiNER library for zero-shot named entity recognition.
    Entities are added to doc.ents with context stored in span._.context.
    """

    def __init__(
        self,
        # nlp: Language,
        model_name: str = DEFAULT_GLINER_MODEL,
        labels: Optional[List[str]] = None,
        threshold: float = 0.5,
        # context_mode: str = "sentence",
    ):
        # self.nlp = nlp
        self.model_name = model_name
        self.labels = labels if labels is not None else list(NER_LABELS)
        self.threshold = threshold
        # self.context_mode = context_mode

        # ensure_context_extension()
        # Ensure the context extension is registered on Span.
        # if not Span.has_extension("context"):
        #     Span.set_extension("context", default=None)

        GLiNER = _get_gliner()
        logger.info(f"Loading LELA GLiNER model: {model_name}")
        self.model = GLiNER.from_pretrained(model_name)
        logger.info(f"LELA GLiNER loaded with labels: {self.labels}")

    def __call__(self, text: str) -> List[Dict[str, Any]]:
        """Process document and add entities.

        Handles long documents by chunking with overlap to ensure
        entities near chunk boundaries are not missed.
        """
        if not text or not text.strip():
            return []

        # Chunk long documents to handle GLiNER's token limit
        # Use ~1500 chars per chunk with 200 char overlap
        chunk_size = 1500
        overlap = 200

        all_predictions = []

        if len(text) <= chunk_size:
            # Short text, process directly
            all_predictions = self.model.predict_entities(
                text,
                labels=self.labels,
                threshold=self.threshold,
            )
        else:
            # Long text, process in chunks
            start = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))

                # Try to break at sentence boundary
                if end < len(text):
                    # Look for sentence end near chunk boundary
                    for sep in ['. ', '.\n', '? ', '!\n', '\n\n']:
                        last_sep = text[start:end].rfind(sep)
                        if last_sep > chunk_size // 2:
                            end = start + last_sep + len(sep)
                            break

                chunk_text = text[start:end]

                chunk_predictions = self.model.predict_entities(
                    chunk_text,
                    labels=self.labels,
                    threshold=self.threshold,
                )

                # Adjust offsets to document-level
                for pred in chunk_predictions:
                    pred["start"] += start
                    pred["end"] += start
                    all_predictions.append(pred)

                # Move to next chunk with overlap
                start = end - overlap if end < len(text) else len(text)

        all_predictions = filter_spans(all_predictions)
        logger.debug(f"Extracted {len(all_predictions)} entities from document ({len(text)} chars)")

        return all_predictions

        # spans = []
        # for pred in all_predictions:
        #     start_char = pred["start"]
        #     end_char = pred["end"]
        #
        #     # Find token boundaries
        #     span = doc.char_span(start_char, end_char, alignment_mode="expand")
        #     if span is None:
        #         continue
        #
        #     # Create span with label
        #     label = pred.get("label", "ENT")
        #     new_span = Span(doc, span.start, span.end, label=label)
        #
        #     # # Store context
        #     # context = extract_context(text, start_char, end_char, mode=self.context_mode)
        #     # new_span._.context = context
        #
        #     spans.append(new_span)
        #
        # # Filter overlapping spans (keep longest)
        # doc.ents = filter_spans(spans)
        #
        # logger.debug(f"Extracted {len(doc.ents)} entities from document ({len(text)} chars)")
        # return doc

if __name__ == "__main__":
    ner = GLiNERComponent()
    text = "Apple founded in Cupertino by Steve Jobs"
    # text = "Apple founded in Cupertino by Steve Jobs and Steve is also founder of Pixar"
    entities = ner(text)
    print(entities)
    # for ent in entities:
    #     print(f"'{ent['text']}' -> {ent['label']} ({ent['start']}, {ent['end']}): {ent['score']}")

