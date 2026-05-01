import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'simhash'))
import networkx as nx
from sentence_transformers import SentenceTransformer
import numpy as np
from CacheGraph import CacheGraph
import smirnov_grubbs as grubbs


class SBERTPromptGraph:
    """
    Drop-in replacement for PromptGraph that uses Sentence-BERT cosine
    similarity instead of SimHash Hamming distance.

    Edge criterion : cos(SBERT(q_i), SBERT(q_j)) >= sim_threshold
    Edge weight    : distance = int((1 - cosine_sim) * 100)
                     stored as integer so CacheGraph.score = sum 1/(d+1)
                     behaves identically to the SimHash variant.

    Everything downstream (CacheGraph, Grubbs, detector) is unchanged.
    """

    def __init__(self, model_name='all-MiniLM-L6-v2', sim_threshold=0.85, ttd=6):
        print(f"[SBERT] Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.sim_threshold = sim_threshold
        self.g = nx.Graph()
        self.input_idx = 0
        self.node_embeddings = {}   # node_id (1-indexed int) -> np.ndarray
        self.alerted_nodes = set()
        self.ttd = ttd
        print(f"[SBERT] Ready. sim_threshold={sim_threshold}, ttd={ttd}")

    def batch_encode(self, prompts, batch_size=256, show_progress_bar=True):
        """
        Encode a list of prompts in one efficient batched call.
        Returns: np.ndarray shape (N, embedding_dim), L2-normalised.
        """
        return self.model.encode(
            prompts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )

    def add_node(self, prompt, label, embedding=None):
        """
        Process one incoming prompt.

        Parameters
        ----------
        prompt    : str
        label     : str  ('attack' | 'benign')
        embedding : np.ndarray | None
            Pre-computed normalised SBERT vector.  If None, it is computed
            on the fly (slower; use batch_encode() beforehand instead).

        Returns
        -------
        best_dist   : int | None   edge distance in [0,100], or None if no edge
        matched_idx : int | None   node id of nearest neighbour, or None
        res         : bool         True if this prompt connects to an alerted node
        """
        self.input_idx += 1

        if embedding is None:
            embedding = self.model.encode(prompt, normalize_embeddings=True,
                                          convert_to_numpy=True)

        self.g.add_node(self.input_idx, label=label)

        res = False
        matched_idx = None
        best_dist = None

        if len(self.node_embeddings) > 0:
            active_ids = list(self.node_embeddings.keys())
            # Stack stored embeddings into a matrix for vectorised dot product
            active_embs = np.array([self.node_embeddings[nid]
                                    for nid in active_ids])   # (n, d)
            # Cosine similarity: all vectors are L2-normalised, so sim = dot
            sims = active_embs @ embedding                     # (n,)
            best_j = int(np.argmax(sims))
            best_sim = float(sims[best_j])
            matched_idx = active_ids[best_j]

            if best_sim >= self.sim_threshold:
                # Convert to integer distance compatible with CacheGraph
                best_dist = int((1.0 - best_sim) * 100)
                self.g.add_edge(matched_idx, self.input_idx, distance=best_dist)
                if matched_idx in self.alerted_nodes:
                    res = True
                    self.alerted_nodes.add(self.input_idx)
            else:
                best_dist = int((1.0 - best_sim) * 100)

        self.node_embeddings[self.input_idx] = embedding
        return best_dist, matched_idx, res

    def detector(self, topK=5):
        """
        Identical logic to PromptGraph.detector():
          1. Decompose graph into connected components.
          2. Score each with CacheGraph (sum 1/(d+1)).
          3. Grubbs test to find outlier components.
          4. Mark nodes in large outlier components as alerted.
          5. Prune to top-K largest components.
        """
        self.alerted_nodes = set()
        subgraph_list = [CacheGraph(self.g.subgraph(s).copy())
                         for s in nx.connected_components(self.g)]

        score = [s.GetGraphScore() for s in subgraph_list]
        cov = grubbs.max_test_outliers(score, alpha=0.01)

        if len(cov) != 0:
            while True:
                outliers = grubbs.max_test_outliers(cov, alpha=0.01)
                if len(outliers) == 0:
                    break
                cov = outliers
            indices = [x for x in subgraph_list if x.GetGraphScore() in cov]
            for i in indices:
                if i.node_nums > self.ttd:
                    self.alerted_nodes |= set(i.graph.nodes())
        else:
            indices = []

        # Keep top-K largest; prune the rest (memory management)
        by_size = sorted(subgraph_list, key=lambda x: x.node_nums, reverse=True)
        kept = by_size[:topK]
        removed = by_size[topK:]

        for i in kept:
            print(i.node_nums)
        for i in removed:
            for node in list(i.graph.nodes()):
                self.node_embeddings.pop(node, None)
            self.g.remove_nodes_from(i.graph.nodes())

        return indices
