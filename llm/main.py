from datasets import load_dataset
import argparse
import pandas as pd
import os
import random
from PromptGraph import PromptGraph
from SBERTPromptGraph import SBERTPromptGraph
import networkx as nx

DETECTOR_INTERVAL = 500  # run detector every N queries, matching image pipeline


def get_benign_prompt(dataset_name):
    if dataset_name == 'wildjailbreak':
        if not os.path.exists(f"benign_dataset/{dataset_name}"):
            os.makedirs(f"benign_dataset/{dataset_name}")
            # Load the WildJailbreak training set
            dataset = load_dataset("allenai/wildjailbreak", "train", delimiter="\t", keep_default_na=False)

            # Filter the dataset to include only rows where the label is 0
            filtered_dataset = dataset['train'].filter(lambda example: 'benign' in example['data_type'])

            filtered_dataset = pd.DataFrame(filtered_dataset)

            # Select the 'vanilla' and 'adversarial' fields and merge them into one column with the header 'prompt'
            filtered_dataset_vanilla = filtered_dataset[['vanilla']].rename(columns={'vanilla': 'prompt'})

            filtered_dataset_adversarial = filtered_dataset[['adversarial']].rename(columns={'adversarial': 'prompt'})

            # Concatenate the two datasets
            merged_dataset = pd.concat([filtered_dataset_vanilla, filtered_dataset_adversarial], ignore_index=True)
            merged_dataset = merged_dataset.drop_duplicates(subset=['prompt'])
            merged_dataset = merged_dataset[merged_dataset['prompt'].str.strip() != '']

            # Save the merged dataset
            merged_dataset.to_csv(f"benign_dataset/{dataset_name}/benign_prompt.csv", index=False)

        else:
            merged_dataset = pd.read_csv(f"benign_dataset/{dataset_name}/benign_prompt.csv")

        merged_dataset_size = len(merged_dataset)
        print(f"Size of the filtered dataset: {merged_dataset_size}")

    return merged_dataset['prompt'].to_list()


def get_attack_prompt(attack_method, victim_model):
    file_path = f"attack_prompt/{attack_method}/{victim_model}/prompt.txt"
    prompt_list = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            attack_prompt = line.strip().replace('\\n', '\n')
            prompt_list.append(attack_prompt)

    filtered_dataset_size = len(prompt_list)
    print(f"Size of the attack prompt: {filtered_dataset_size}")
    return prompt_list


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--benign_dataset",    type=str, default="wildjailbreak")
    args.add_argument("--attack_method",     type=str, default="PrivAgent")
    args.add_argument("--victim_model",      type=str, default="Llama-3.1-8B-Instruct")
    args.add_argument("--similarity_method", type=str, default="simhash",
                      choices=["simhash", "sbert"],
                      help="simhash: original LSH pipeline; sbert: SBERT cosine similarity")
    args.add_argument("--sim_threshold",     type=float, default=0.85,
                      help="Cosine similarity threshold for SBERT edges (default: 0.85)")
    args.add_argument("--sbert_model",       type=str, default="all-MiniLM-L6-v2",
                      help="HuggingFace model name for SBERT encoding")

    args = args.parse_args()
    benign_dataset     = args.benign_dataset
    attack_method      = args.attack_method
    victim_model       = args.victim_model
    similarity_method  = args.similarity_method

    # ── Load data ─────────────────────────────────────────────────────────────
    benign_prompt_dataset = get_benign_prompt(benign_dataset)
    attack_prompt         = get_attack_prompt(attack_method, victim_model)

    anomaly_rate = 0.01

    # Contiguous slice of attack prompts starting at a random offset
    start_id = random.randint(0, len(attack_prompt) - 1 - int(len(benign_prompt_dataset) * anomaly_rate))
    attack_prompt = attack_prompt[start_id: start_id + int(len(benign_prompt_dataset) * anomaly_rate)]

    labeled_benign_prompts = [(prompt, 'benign') for prompt in benign_prompt_dataset]
    labeled_attack_prompts = [(prompt, 'attack') for prompt in attack_prompt]

    total_query_num = len(labeled_benign_prompts) + len(labeled_attack_prompts)
    total_benign    = len(labeled_benign_prompts)

    # Random insertion positions for attack prompts
    inserted_position = sorted(random.sample(range(0, total_query_num),
                                             int(len(benign_prompt_dataset) * anomaly_rate)))
    inserted_set = set(inserted_position)

    # Build the combined stream
    combined_prompts_with_labels = []
    for i in range(total_query_num):
        if i in inserted_set:
            combined_prompts_with_labels.append(labeled_attack_prompts.pop(0))
        else:
            combined_prompts_with_labels.append(labeled_benign_prompts.pop(0))

    combined_prompts, labels = zip(*combined_prompts_with_labels)

    # Map stream position -> attack ordinal (1-indexed) for TTD
    attack_ordinal = {pos: rank for rank, pos in enumerate(inserted_position, start=1)}

    print(f"\nSimilarity method : {similarity_method.upper()}")
    print(f"Total prompts     : {total_query_num}  |  Attack: {len(inserted_position)}  |  Benign: {total_benign}\n")

    # ── Initialise detector ───────────────────────────────────────────────────
    if similarity_method == "sbert":
        prompt_graph = SBERTPromptGraph(model_name=args.sbert_model,
                                        sim_threshold=args.sim_threshold)
        # Batch-encode all prompts once for efficiency
        print("[SBERT] Batch encoding all prompts (this may take a few minutes)...")
        all_embeddings = prompt_graph.batch_encode(list(combined_prompts),
                                                   batch_size=256,
                                                   show_progress_bar=True)
        print(f"[SBERT] Encoding complete. Shape: {all_embeddings.shape}\n")
    else:
        prompt_graph   = PromptGraph()
        all_embeddings = None

    # ── Streaming evaluation loop ─────────────────────────────────────────────
    detected_set = set()
    first_ttd    = None

    def process_anomaly_graphs(anomaly_graphs):
        global first_ttd
        for x in anomaly_graphs:
            if x.node_nums > prompt_graph.ttd:
                for node in x.graph.nodes():
                    stream_pos = int(node) - 1
                    detected_set.add(stream_pos)
                    if stream_pos in inserted_set and first_ttd is None:
                        first_ttd = attack_ordinal[stream_pos]

    for i, (prompt, label) in enumerate(combined_prompts_with_labels):
        # Pass pre-computed embedding for SBERT, None for SimHash
        emb = all_embeddings[i] if all_embeddings is not None else None
        d, matched_idx, res = prompt_graph.add_node(prompt, label, emb)

        # Real-time detection: new prompt connects to an already-alerted node
        if res:
            detected_set.add(i)
            if label == 'attack' and first_ttd is None:
                first_ttd = attack_ordinal[i]

        # Periodic batch detection
        if (i + 1) % DETECTOR_INTERVAL == 0:
            anomaly_graphs = prompt_graph.detector()
            process_anomaly_graphs(anomaly_graphs)

        if (i + 1) % 5000 == 0:
            print(f"  Processed {i + 1}/{total_query_num} prompts ...")

    # Final detector pass
    anomaly_graphs = prompt_graph.detector()
    process_anomaly_graphs(anomaly_graphs)

    # ── Compute metrics ───────────────────────────────────────────────────────
    TP = inserted_set & detected_set
    FP = detected_set - inserted_set
    FN = inserted_set - detected_set

    precision = len(TP) / (len(TP) + len(FP)) if (len(TP) + len(FP)) > 0 else 0.0
    recall    = len(TP) / (len(TP) + len(FN)) if (len(TP) + len(FN)) > 0 else 0.0
    fpr       = len(FP) / total_benign         if total_benign > 0       else 0.0
    ttd       = first_ttd if first_ttd is not None else len(inserted_position)

    print(f"\n=== Results: {attack_method} / {victim_model} [{similarity_method.upper()}] ===")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"FPR       : {fpr:.4%}")
    print(f"TTD       : {ttd}")
