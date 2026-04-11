import torch
import logging
from typing import List, Any
logger = logging.getLogger(__name__)
class BGEReranker:
    _instance: Any = None
    _model_name: str | None = None
    _tokenizer: Any = None
    _model: Any = None
    @classmethod
    def get_instance(cls, model_name: str = "BAAI/bge-reranker-base"):
        if cls._instance is None:
            cls._instance = cls(model_name)
        elif cls._model_name != model_name:
            logger.warning(f"Reranker already loaded with {cls._model_name}, ignoring request for {model_name}")
        return cls._instance
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        if BGEReranker._instance is not None:
            return
        
        assert model_name in ["BAAI/bge-reranker-base", "BAAI/bge-reranker-large", "BAAI/bge-reranker-v2-m3"], "Model name not supported"
        
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        BGEReranker._model_name = model_name
        logger.info(f"Loading shared reranker: {model_name}")
        BGEReranker._tokenizer = AutoTokenizer.from_pretrained(model_name)
        BGEReranker._model = AutoModelForSequenceClassification.from_pretrained(model_name)
        BGEReranker._model.eval()

    @property
    def tokenizer(self):
        return BGEReranker._tokenizer
    @property
    def model(self):
        return BGEReranker._model


    # def score(self, query: str, texts: List[str]) -> List[float]:
    #     pairs = [[query, text] for text in texts]
    #     with torch.no_grad():
    #         inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)
    #         inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
    #         scores = self.model(**inputs, return_dict=True).logits.view(-1,).float()
    #     return scores.cpu().tolist()
    #
    # def calculate_score(self, pairs):
    #     with torch.no_grad():
    #         inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)
    #         inputs = inputs.to(self.model.device)
    #         scores = self.model(**inputs, return_dict=True).logits.view(-1,).float()
    #         return scores
