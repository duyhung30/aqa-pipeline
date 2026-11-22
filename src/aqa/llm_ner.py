import pandas as pd
import openai
import requests
import argparse
import os
import sys
import logging
from datetime import datetime
from typing import List, Dict, Optional
from tqdm import tqdm

# from utils.llm_clients import llm_client
from src.utils.tools import load_yaml, parse_response

class LLMNER():
    def __init__(self, llm):
        self.llm = llm
        self.prompt = load_yaml("../prompts/entity_prompt.yaml")['entity-extraction']

    def __call__(self, question: str):
        prompt = self.prompt.format(question=question)
        response = self.llm.generate(prompt)
        entity_texts = parse_response(response, r"<entities>(.*?)</entities>")
        entities = [e.strip() for e in entity_texts]
        return entities

if __name__ == "__main__":
    question = "which company is founded later, samsung or sony?"
    print("Identifying entities...")
    from src.utils.llm_clients import llm_client
    ner = LLMNER(llm_client)
    print(ner(question))

        





