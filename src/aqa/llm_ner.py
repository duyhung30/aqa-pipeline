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

from utils.llm_clients import llm_client

def identify_entities_with_LLM(text: str) -> List[str]:
    # Identify entities in the given text using the LLM model.
    # client = openai.Client()
    # response = client.chat.completions.create(
    #     model="gpt-4o-mini",
    #     messages=[
    #         {"role": "system", "content": 
    #          """
    #          You are an expert in named entity recognition. Identify the list of the relevant entities (preferably some entities from attribute 1 and its description, the others from attribute 2 and its description) in wikidata that is helpful to answer the question from the following given text. Respond with only the list of entities with their values, separated by commas.
    #          If you don't know the answer or if you can not found any entities in wikidata, just say null. Do not make anything up.
    #          For example:
    #          "Attribute 1 person-person_id and its description 1 the person domain contains records that uniquely identify each patient in the source data who is time at-risk to have clinical observations recorded within the source systems; a unique identifier for each person. 
    #          Attribute 2 beneficiarysummary-desynpuf_id and its description 2 beneficiarysummary pertain to a synthetic medicare beneficiary; beneficiary code. 
    #          Do attribute 1 and attribute 2 are semantically matched with each other?"
    #          The relevant entities in wikidata are: patient, unique identifier, beneficiary. 
    #          The response should be a list of entities in the given text, separated by commas, like this: patient, unique identifier, beneficiary.      
    #          """
    #         },
    #         {"role": "user", "content": text}
    #     ]
    # )
    response = llm_client.generate(
        [
            {"role": "system", "content": 
             """
             You are an expert in named entity recognition. Identify the list of the relevant entities (preferably some entities from attribute 1 and its description, the others from attribute 2 and its description) in wikidata that is helpful to answer the question from the following given text. Respond with only the list of entities with their values, separated by commas.
             If you don't know the answer or if you can not found any entities in wikidata, just say null. Do not make anything up.
             For example:
             "Attribute 1 person-person_id and its description 1 the person domain contains records that uniquely identify each patient in the source data who is time at-risk to have clinical observations recorded within the source systems; a unique identifier for each person. 
             Attribute 2 beneficiarysummary-desynpuf_id and its description 2 beneficiarysummary pertain to a synthetic medicare beneficiary; beneficiary code. 
             Do attribute 1 and attribute 2 are semantically matched with each other?"
             The relevant entities in wikidata are: patient, unique identifier, beneficiary. 
             The response should be a list of entities in the given text, separated by commas, like this: patient, unique identifier, beneficiary.      
             """
            },
            {"role": "user", "content": text}
        ]
    )
    try:
        entities = response.choices[0].message.content.split(',')
        return [entity.strip() for entity in entities if entity.strip()]
    except (KeyError, AttributeError, IndexError) as e:
        print(f"Error processing response: {e}")
        return []

def query_wikidata_api(entity: str) -> Optional[Dict[str, str]]:
    # Query Wikidata API for the given entity to verify if it exist.
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "format": "json",
        "language": "en",
        "search": entity,
        # "limit": 1
    }
    headers = {

    }

    response = requests.get(url, headers = headers, params=params)
    if response.status_code == 200:
        data = response.json()
        if 'search' in data and len(data['search']) > 0:
            return data['search'][0]
    return None

def identify_wikidata_entities(text: str) -> List[Dict[str, Optional[Dict[str, str]]]]:
    # Identify Wikidata entities in the given text.
    entities = identify_entities_with_LLM(text)
    wikidata_entities = []
    for entity in entities:
        wikidata_entity = query_wikidata_api(entity)
        if wikidata_entity:
            wikidata_entities.append({
                "text": entity,
                "wikidata": wikidata_entity
            })
    return wikidata_entities

def main():
    text = "who influenced samuel taylor coleridge?"
    print("Identifying entities...")
    entities = identify_entities_with_LLM(text)
    print(entities)

if __name__ == '__main__':
     main()

