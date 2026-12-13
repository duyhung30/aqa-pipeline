import os.path as osp
import re
import yaml


def load_yaml(file_path):
    file_path = file_path if file_path.startswith('/') else osp.join(osp.dirname(osp.abspath(__file__)), file_path)
    with open(file_path, 'r') as file:
        content = yaml.safe_load(file)
    return content


def is_valid_qid(text: str) -> bool:
    """
    Kiểm tra xem chuỗi có phải là một Wikidata QID hợp lệ hay không.
    Ví dụ: 'Q42' -> True | 'q42' -> False | 'Q42 is here' -> False
    """
    if not isinstance(text, str):
        return False

    text = text.strip()
    return bool(re.match(r"^Q\d+$", text))


def parse_qid_label(entity_str: str):
    """Parse 'Label [QID]', '[QID]', or 'QID' -> (qid, label)"""
    entity_str = entity_str.strip()

    # Trường hợp Chỉ có mã QID ("[Q90]" hoặc "Q90") -> ("Q90", None)
    match_only_qid = re.match(r"^\[?([QP]\d+)\]?$", entity_str)
    if match_only_qid:
        return match_only_qid.group(1), None

    # Trường hợp Có cả Label và mã QID ("Paris [Q90]") -> ("Q90", "Paris")
    match_label_qid = re.match(r"^(.+?)\s*\[([QP]\d+)\]$", entity_str)
    if match_label_qid:
        return match_label_qid.group(2), match_label_qid.group(1).strip()

    # Trường hợp không khớp format nào (ví dụ: "Paris") -> ("Paris", "Paris")
    return entity_str, entity_str


def parse_response(response, pattern):
    if not isinstance(response, str):
        return []

    match = re.search(pattern, response, flags=re.DOTALL)
    matched = []
    if match:
        graph_text = match.group(1)
        for to_match in graph_text.strip().split('\n'):
            if to_match != "":
                matched.append(to_match)

    return matched
