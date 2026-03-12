import argparse
from pathlib import Path
import numpy as np
from src.retrieval_extended import PaperRetrieverExtended
from src.part2_utils import load_jsonl
from src.feedback_logic import apply_rocchio
from src.qa_engine import QAGenerator

def normalize_id(paper_id: str) -> str:
    """Standardize IDs to handle 'arxiv:1234.5v1' vs '1234.5' mismatches."""
    pid = str(paper_id).lower().strip()
    if pid.startswith("arxiv:"):
        pid = pid.replace("arxiv:", "")
    return pid.split('v')[0] # Remove versioning like v1, v2

def main():
    parser = argparse.ArgumentParser(description="Part 3: Relevance Feedback & RAG")
    parser.add_argument("--queries", default="data/queries_val.jsonl")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--use_pseudo", action="store_true")
    args = parser.parse_args()

    retriever = PaperRetrieverExtended()
    qa_gen = QAGenerator()
    query_rows = load_jsonl(Path(args.queries))

    for row in query_rows:
        query_text = row["query_text"]
        # Normalize Ground Truth IDs from Part 2
        relevant_ids = {normalize_id(idx) for idx in row.get("relevant_arxiv_ids", [])}
        
        print(f"\nQUERY: {query_text}")
        current_vec = retriever.encode_query(query_text)
        
        final_results = []
        for r in range(args.rounds + 1):
            results = retriever.retrieve_by_vector(current_vec, k=args.top_k)
            final_results = results
            
            # Use normalized IDs for hit detection
            hits = [res for res in results if normalize_id(res.get('arxiv_id', '')) in relevant_ids]
            precision = len(hits) / args.top_k
            print(f"Round {r} | Precision@{args.top_k}: {precision:.2f}")

            if r < args.rounds:
                if hits:
                    # Collect embeddings for Rocchio update
                    pos_vecs = [retriever.dense_embeddings[retriever.paper_ids.index(h['paper_id'])] for h in hits]
                    current_vec = apply_rocchio(current_vec, pos_vecs)
                elif args.use_pseudo:
                    # PRF fallback
                    top_1_vec = retriever.dense_embeddings[retriever.paper_ids.index(results[0]['paper_id'])]
                    current_vec = apply_rocchio(current_vec, [top_1_vec])

        # RAG Generation
        context = qa_gen.format_context(final_results)
        answer = qa_gen.generate_answer(query_text, context)
        print(f"\n[AI Answer]:\n{answer}\n")

if __name__ == "__main__":
    main()