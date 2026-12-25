import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval_utils import BASELINE_RESULTS_PATH, DATASET_PATH
from src.utils.llm_clients import LLMClient
MAX_WORKERS = 10  # Số request chạy song song
def process_single_question(args):
    """Xử lý một câu hỏi - chạy trong thread riêng"""
    idx, item = args
    llm_client = LLMClient(provider="openai")
    
    question = item["question"]
    answer_dict = item["answer"]
    answer_values = list(answer_dict.values())
    
#     prompt = f"""Answer the following question based on your knowledge. Just give the answer without explanation, as simple as possible. If you do not know the answer, just answer "Unknown"
# 
# Question: {question}
# Answer:"""
    prompt = f"""Answer the question concisely:
- If it's a count question (how many, what number, how often), reply with only a number (e.g., "5", "12")
- If it's a Boolean questions question, reply with only "true" or "false"  
- If it's a date question, reply in "yyyy-mm-dd" format.
- If it's a year question, reply with only the year (e.g., "2026").
- For all other questions, reply with the simplest possible answer (a name, place, etc.)
- If you don't know, reply with "Unknown"
Do not use conjunctions, use "," to separate the different answers.
Question: {question}
Answer:"""
    
    predicted = llm_client.generate(prompt)
    predicted = [predicted.strip()]
    
    return idx, {
        "question": question,
        "answer": answer_values,
        "predicted_answer": predicted
    }

def run_baseline_batch(input_path, output_path, max_workers=MAX_WORKERS):
    with open(input_path, "r", encoding="utf-8") as f:
        questions_data = json.load(f)
    
    print(f"Loaded {len(questions_data)} questions. Processing with {max_workers} workers...")
    
    results = {}
    completed = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_question, (idx, item)): idx 
            for idx, item in enumerate(questions_data)
        }
        
        for future in as_completed(futures):
            idx = futures[future]
            try:
                result_idx, result = future.result()
                results[str(result_idx)] = result
                completed += 1
                print(f"[{completed}/{len(questions_data)}] Done: {result['question'][:50]}...")
            except Exception as e:
                print(f"[{idx}] Error: {e}")
                results[str(idx)] = {
                    "question": questions_data[idx]["question"],
                    "answer": list(questions_data[idx]["answer"].values()),
                    "predicted_answer": []
                }
    
    # Sắp xếp theo index gốc
    sorted_results = {str(i): results[str(i)] for i in range(len(questions_data))}
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(sorted_results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to {output_path}")
if __name__ == "__main__":
    input_path = DATASET_PATH
    output_path = BASELINE_RESULTS_PATH
    run_baseline_batch(input_path, output_path)
