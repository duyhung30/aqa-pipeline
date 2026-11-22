import yaml
import os.path as osp
from colorama import Fore, Style
import re
import string


def load_yaml(file_path):
    file_path =  file_path if file_path.startswith('/') else osp.join(osp.dirname(osp.abspath(__file__)), file_path)
    with open(file_path, 'r') as file:
        content = yaml.safe_load(file)
    return content

def color_print(text, color):
    print(getattr(Fore, color.upper()) + Style.BRIGHT + text + Style.RESET_ALL)

def is_valid_qid(text: str) -> bool:
    """
    Kiểm tra xem chuỗi có phải là một Wikidata QID hợp lệ hay không.
    Ví dụ: 'Q42' -> True | 'q42' -> False | 'Q42 is here' -> False
    """
    if not isinstance(text, str):
        return False

    # Loại bỏ khoảng trắng thừa ở 2 đầu để tránh lỗi ngớ ngẩn
    text = text.strip()

    # Regex: Bắt đầu (^), theo sau là Q in hoa, sau đó là 1 hoặc nhiều chữ số (\d+), và kết thúc ($)
    pattern = r"^Q\d+$"

    return bool(re.match(pattern, text))

def extract_qid(text):
    """Extract QID từ text, hỗ trợ cả 'Paris [Q90]' và 'Q90'"""
    match = re.search(r'\[(Q\d+)\]', text)
    if match:
        return match.group(1)
    match = re.search(r'^(Q\d+)$', text.strip())
    if match:
        return match.group(1)
    return None

def parse_label_qid(self, entity_str: str):
    """Parse 'Label [QID]' -> (label, qid)"""
    import re
    match = re.match(r"(.+?)\s*\[([QP]\d+)\]$", entity_str.strip())
    if match:
        return match.group(1), match.group(2)
    return entity_str, entity_str

def parse_qid_label(entity_str: str):
    """Parse 'Label [QID]', '[QID]', or 'QID' -> (qid, label)"""
    entity_str = entity_str.strip()

    # Trường hợp  Chỉ có mã QID ("[Q90]" hoặc "Q90")
    # Đầu vào: "[Q90]" -> Trả ra: ("Q90", None)
    match_only_qid = re.match(r"^\[?([QP]\d+)\]?$", entity_str)
    if match_only_qid:
        return match_only_qid.group(1), None

    # Trường hợp Có cả Label và mã QID ("Paris [Q90]")
    # Đầu vào: "Paris [Q90]" -> Trả ra: ("Q90", "Paris")
    match_label_qid = re.match(r"^(.+?)\s*\[([QP]\d+)\]$", entity_str)
    if match_label_qid:
        return match_label_qid.group(2), match_label_qid.group(1).strip()

    # Trường hợp không khớp format nào (ví dụ: "Paris")
    # Trả ra: ("Paris", "Paris")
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

def count_tokens(text: str) -> int:
    """
    Estimate token count for the given text.
    Uses a simple approximation: ~4 characters per token.

    Args:
        text: The text to count tokens for

    Returns:
        int: Estimated token count
    """
    if not text:
        return 0
    return len(text) // 4

def validate_input_length(input_text: str, max_tokens: int = 32000, input_name: str = "input") -> None:
    """
    Validate that input does not exceed the maximum token limit.

    Args:
        input_text: The input text to validate
        max_tokens: Maximum allowed tokens (default: 32000)
        input_name: Name of the input for error message (default: "input")

    Raises:
        ValueError: If input exceeds the maximum token limit
    """
    if not input_text:
        return

    token_count = count_tokens(input_text)

    if token_count > max_tokens:
        raise ValueError(
            f"{input_name} exceeds maximum token limit. "
            f"Provided: ~{token_count} tokens, Maximum: {max_tokens} tokens. "
            f"Please reduce the length of your {input_name}."
        )
