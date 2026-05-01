"""
MultimodalGraph.py — Core provenance graph classes for JMPR.

Three classes:
  ImageGraph      — BlackLight hashing, edge attr 'weight' in [0,1]
                    Node feature after line_graph: [weight]  → shape [N, 1]
  TextGraph       — SimHash hashing,    edge attr 'weight' in [0,1]
                    Node feature after line_graph: [weight]  → shape [N, 1]
  MultimodalGraph — Both + cross-modal edges, edge attrs 'weight' and 'edge_type'
                    Node feature after line_graph: [weight, edge_type] → shape [N, 2]
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'llm', 'simhash'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'non-adaptive'))

import hashlib
import re
import numpy as np
import networkx as nx
from collections import Counter

from simhash import Simhash, SimhashIndex
import smirnov_grubbs as grubbs
from torch_geometric.utils.convert import from_networkx


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _subgraph_score(sg):
    """MM-PAS: sum of normalised edge weights."""
    return sum(d.get('weight', 0.0) for _, _, d in sg.edges(data=True))


def _grubbs_detect(components, alpha=0.01):
    """Iterative Grubbs on component MM-PAS scores. Returns set of outlier scores."""
    scores = [_subgraph_score(c) for c in components]
    outliers = grubbs.max_test_outliers(scores, alpha=alpha)
    if not outliers:
        return set()
    while True:
        nxt = grubbs.max_test_outliers(outliers, alpha=alpha)
        if not nxt:
            break
        outliers = nxt
    return set(outliers)


def _to_pyg(subgraph, feature_keys):
    """
    Convert a NetworkX subgraph to a PyG Data object via line_graph.

    Each edge in `subgraph` becomes a node in the line graph.
    Node features are the edge attributes listed in `feature_keys`
    (each must be a scalar float stored on the edge).
    Returns None if the subgraph has no edges.
    """
    if subgraph.number_of_edges() == 0:
        return None

    lg = nx.line_graph(subgraph)
    orig_edges = {(u, v): subgraph[u][v] for u, v in subgraph.edges()}

    for node in lg.nodes():
        u, v = node
        e = orig_edges.get((u, v)) or orig_edges.get((v, u), {})
        for k in feature_keys:
            lg.nodes[node][k] = float(e.get(k, 0.0))

    return from_networkx(lg, group_node_attrs=feature_keys)


# ─────────────────────────────────────────────────────────────────────────────
# ImageGraph
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_BL = {
    'window_size':     10,
    'num_hashes_keep': 50,
    'round':           50,
    'step_size':       25,
    'threshold':       25,
    'input_shape':     [1, 32, 32],
}


class ImageGraph:
    """
    BlackLight-based image provenance graph.
    Intended for MNIST (greyscale 32×32, values in [0, 1]).
    """

    def __init__(self, config=None, ttd=6):
        cfg = config or _DEFAULT_BL
        self.window_size     = cfg['window_size']
        self.num_hashes_keep = cfg['num_hashes_keep']
        self.round_val       = cfg['round']
        self.step_size       = cfg['step_size']
        self.threshold       = cfg['threshold']
        self.salt = (np.random.rand(*cfg['input_shape']) * 255).astype(np.int16)

        self.hash_dict     = {}     # hash_str → [node_id, ...]
        self.g             = nx.Graph()
        self.node_labels   = {}     # node_id → 'attack' / 'benign'
        self.alerted_nodes = set()
        self.ttd           = ttd
        self._idx          = 0

    # ── hashing ──────────────────────────────────────────────────────────────

    def _preprocess(self, img):
        arr = np.array(img) * 255.
        arr = (arr + self.salt) % 255.
        arr = arr.reshape(-1)
        arr = np.around(arr / self.round_val, decimals=0) * self.round_val
        return arr.astype(np.int16)

    def _get_hashes(self, img):
        flat = self._preprocess(img)
        n = len(flat)
        hashes = [
            hashlib.sha256(flat[i:i + self.window_size].tobytes()).hexdigest()
            for i in range(0, n - self.window_size + 1, self.step_size)
        ]
        hashes = list(set(hashes))
        hashes = [h[::-1] for h in hashes]
        hashes.sort(reverse=True)
        return hashes[:self.num_hashes_keep]

    def _find_best_match(self, hashes):
        candidates = [
            nid
            for h in hashes
            for nid in self.hash_dict.get(h, [])
            if nid in self.g
        ]
        if not candidates:
            return None, 0
        cnt = Counter(candidates)
        best_node, best_overlap = cnt.most_common(1)[0]
        return best_node, best_overlap

    # ── add ──────────────────────────────────────────────────────────────────

    def add(self, img, label='benign'):
        """Add one image query. Returns True if connected to an alerted node."""
        node_id = self._idx
        self._idx += 1
        self.g.add_node(node_id)
        self.node_labels[node_id] = label

        hashes = self._get_hashes(img)
        best_node, overlap = self._find_best_match(hashes)

        alerted = False
        if best_node is not None and overlap > self.threshold:
            weight = overlap / self.num_hashes_keep
            self.g.add_edge(best_node, node_id, weight=weight)
            if best_node in self.alerted_nodes:
                alerted = True
                self.alerted_nodes.add(node_id)

        for h in hashes:
            self.hash_dict.setdefault(h, []).append(node_id)

        return alerted

    # ── detector ─────────────────────────────────────────────────────────────

    def detector(self, topK=5):
        """Grubbs-based anomaly detection.
        Returns (alerted_node_ids: set, suspicious_subgraphs: list[nx.Graph])."""
        self.alerted_nodes = set()
        components = [self.g.subgraph(c).copy() for c in nx.connected_components(self.g)]
        outlier_scores = _grubbs_detect(components)

        suspicious = []
        for sg in components:
            if _subgraph_score(sg) in outlier_scores and len(sg) >= self.ttd:
                suspicious.append(sg)
                self.alerted_nodes |= set(sg.nodes())

        # Pruning: keep top-K by size
        for sg in sorted(components, key=len, reverse=True)[topK:]:
            self.g.remove_nodes_from(sg.nodes())

        return self.alerted_nodes, suspicious

    # ── pyg ──────────────────────────────────────────────────────────────────

    def to_pyg(self, subgraph):
        return _to_pyg(subgraph, ['weight'])

    def majority_label(self, subgraph):
        """1 if majority of nodes are 'attack', else 0."""
        labels = [self.node_labels.get(n, 'benign') for n in subgraph.nodes()]
        return 1 if labels.count('attack') > labels.count('benign') else 0


# ─────────────────────────────────────────────────────────────────────────────
# TextGraph
# ─────────────────────────────────────────────────────────────────────────────

class TextGraph:
    """
    SimHash-based text provenance graph.
    Uses 2-gram features.  Edge weight = (threshold - hamming) / threshold.
    """

    def __init__(self, f=128, k=8, threshold=30, ttd=6):
        self.f         = f
        self.k         = k
        self.threshold = threshold
        self.ttd       = ttd

        dummy = Simhash(['root'], f=f)
        self.index       = SimhashIndex([('0', dummy)], k=k, f=f)
        self.simhash_map = {'0': dummy}

        self.g             = nx.Graph()
        self.node_labels   = {}
        self.alerted_nodes = set()
        self._idx          = 1   # 0 reserved for dummy root

    # ── hashing ──────────────────────────────────────────────────────────────

    @staticmethod
    def _get_features(prompt):
        tokens = re.split(r'[^\w]+', prompt.lower())
        ngrams = [''.join(tokens[i:i + 2]) for i in range(max(len(tokens) - 1, 1))]
        return list(set(ngrams))

    # ── add ──────────────────────────────────────────────────────────────────

    def add(self, prompt, label='benign'):
        node_id = self._idx
        self._idx += 1
        self.g.add_node(node_id)
        self.node_labels[node_id] = label

        sh = Simhash(self._get_features(prompt), f=self.f)
        results = self.index.get_near_dups(sh, self.k)

        alerted = False
        if results:
            matched_id = int(results[0][0])
            dist       = int(results[0][1])
            if dist <= self.threshold and matched_id in self.g:
                weight = (self.threshold - dist) / self.threshold
                self.g.add_edge(matched_id, node_id, weight=weight)
                if matched_id in self.alerted_nodes:
                    alerted = True
                    self.alerted_nodes.add(node_id)

        self.index.add(str(node_id), sh)
        self.simhash_map[str(node_id)] = sh
        return alerted

    # ── detector ─────────────────────────────────────────────────────────────

    def detector(self, topK=5):
        self.alerted_nodes = set()
        components = [self.g.subgraph(c).copy() for c in nx.connected_components(self.g)]
        outlier_scores = _grubbs_detect(components)

        suspicious = []
        for sg in components:
            if _subgraph_score(sg) in outlier_scores and len(sg) >= self.ttd:
                suspicious.append(sg)
                self.alerted_nodes |= set(sg.nodes())

        for sg in sorted(components, key=len, reverse=True)[topK:]:
            removed = list(sg.nodes())
            self.g.remove_nodes_from(removed)
            for n in removed:
                s = str(n)
                if s in self.simhash_map:
                    try:
                        self.index.delete(s, self.simhash_map[s])
                    except Exception:
                        pass
                    del self.simhash_map[s]

        return self.alerted_nodes, suspicious

    # ── pyg ──────────────────────────────────────────────────────────────────

    def to_pyg(self, subgraph):
        return _to_pyg(subgraph, ['weight'])

    def majority_label(self, subgraph):
        labels = [self.node_labels.get(n, 'benign') for n in subgraph.nodes()]
        return 1 if labels.count('attack') > labels.count('benign') else 0


# ─────────────────────────────────────────────────────────────────────────────
# MultimodalGraph
# ─────────────────────────────────────────────────────────────────────────────

class MultimodalGraph:
    """
    Unified image + text provenance graph with cross-modal edges.

    Edge attributes:
        'weight'    : normalised similarity in [0, 1]
        'edge_type' : 0.0 = image intra-modal
                      1.0 = text  intra-modal
                      0.5 = cross-modal (temporal co-occurrence)

    Node features after line_graph conversion:
        [weight, edge_type]  → shape [N, 2]
    """

    def __init__(self, bl_config=None, f=128, k=8,
                 image_threshold=25, text_threshold=30, ttd=6):
        cfg = bl_config or _DEFAULT_BL
        self.window_size     = cfg['window_size']
        self.num_hashes_keep = cfg['num_hashes_keep']
        self.round_val       = cfg['round']
        self.step_size       = cfg['step_size']
        self.image_threshold = image_threshold
        self.salt = (np.random.rand(*cfg['input_shape']) * 255).astype(np.int16)
        self.image_hash_dict = {}

        self.f              = f
        self.k              = k
        self.text_threshold = text_threshold
        dummy = Simhash(['root'], f=f)
        self.index       = SimhashIndex([('0', dummy)], k=k, f=f)
        self.simhash_map = {'0': dummy}

        self.g             = nx.Graph()
        self.node_types    = {}   # node_id → 0 (image) / 1 (text)
        self.node_labels   = {}   # node_id → 'attack' / 'benign'
        self.alerted_nodes = set()
        self.ttd           = ttd
        self._idx          = 1   # 0 reserved for SimHash dummy root

    # ── hashing ──────────────────────────────────────────────────────────────

    def _bl_preprocess(self, img):
        arr = np.array(img) * 255.
        arr = (arr + self.salt) % 255.
        arr = arr.reshape(-1)
        arr = np.around(arr / self.round_val, decimals=0) * self.round_val
        return arr.astype(np.int16)

    def _get_image_hashes(self, img):
        flat = self._bl_preprocess(img)
        n = len(flat)
        hashes = [
            hashlib.sha256(flat[i:i + self.window_size].tobytes()).hexdigest()
            for i in range(0, n - self.window_size + 1, self.step_size)
        ]
        hashes = list(set(hashes))
        hashes = [h[::-1] for h in hashes]
        hashes.sort(reverse=True)
        return hashes[:self.num_hashes_keep]

    @staticmethod
    def _get_text_features(prompt):
        tokens = re.split(r'[^\w]+', prompt.lower())
        ngrams = [''.join(tokens[i:i + 2]) for i in range(max(len(tokens) - 1, 1))]
        return list(set(ngrams))

    # ── add pair ─────────────────────────────────────────────────────────────

    def add_pair(self, img, prompt, img_label='benign', txt_label='benign'):
        """
        Add a paired (image, text) query at the same time-step.
        Creates an image node, a text node, and a cross-modal edge between them.
        Returns (img_alerted: bool, txt_alerted: bool).
        """
        img_id = self._idx;  self._idx += 1
        txt_id = self._idx;  self._idx += 1

        self.g.add_node(img_id);  self.node_types[img_id] = 0;  self.node_labels[img_id] = img_label
        self.g.add_node(txt_id);  self.node_types[txt_id] = 1;  self.node_labels[txt_id] = txt_label

        # ── image intra-modal edge ─────────────────────────────────────────
        img_hashes = self._get_image_hashes(img)
        candidates = [
            nid
            for h in img_hashes
            for nid in self.image_hash_dict.get(h, [])
            if nid in self.g
        ]
        img_alerted = False
        if candidates:
            cnt = Counter(candidates)
            best_img, overlap = cnt.most_common(1)[0]
            if overlap > self.image_threshold:
                w = overlap / self.num_hashes_keep
                self.g.add_edge(best_img, img_id, weight=w, edge_type=0.0)
                if best_img in self.alerted_nodes:
                    img_alerted = True
                    self.alerted_nodes.add(img_id)
        for h in img_hashes:
            self.image_hash_dict.setdefault(h, []).append(img_id)

        # ── text intra-modal edge ──────────────────────────────────────────
        sh = Simhash(self._get_text_features(prompt), f=self.f)
        results = self.index.get_near_dups(sh, self.k)
        txt_alerted = False
        if results:
            matched_id = int(results[0][0])
            dist       = int(results[0][1])
            if dist <= self.text_threshold and matched_id in self.g:
                w = (self.text_threshold - dist) / self.text_threshold
                self.g.add_edge(matched_id, txt_id, weight=w, edge_type=1.0)
                if matched_id in self.alerted_nodes:
                    txt_alerted = True
                    self.alerted_nodes.add(txt_id)
        self.index.add(str(txt_id), sh)
        self.simhash_map[str(txt_id)] = sh

        # ── cross-modal edge (dual-confirmation) ─────────────────────────
        # Only add if BOTH modalities acquired an intra-modal edge this step.
        # Stronger gate than OR: requires evidence of similarity in both
        # image space AND text space before cross-modal propagation fires.
        # This prevents a benign image that incidentally matches an attack
        # image from dragging its paired benign text into an attack cluster.
        img_has_edge = self.g.degree(img_id) > 0
        txt_has_edge = self.g.degree(txt_id) > 0
        if img_has_edge and txt_has_edge:
            self.g.add_edge(img_id, txt_id, weight=1.0, edge_type=0.5)

        return img_alerted, txt_alerted

    # ── detector ─────────────────────────────────────────────────────────────

    def detector(self, topK=5):
        self.alerted_nodes = set()
        components = [self.g.subgraph(c).copy() for c in nx.connected_components(self.g)]
        outlier_scores = _grubbs_detect(components)

        suspicious = []
        for sg in components:
            if _subgraph_score(sg) in outlier_scores and len(sg) >= self.ttd:
                suspicious.append(sg)
                self.alerted_nodes |= set(sg.nodes())

        for sg in sorted(components, key=len, reverse=True)[topK:]:
            removed = list(sg.nodes())
            self.g.remove_nodes_from(removed)
            for n in removed:
                s = str(n)
                if s in self.simhash_map:
                    try:
                        self.index.delete(s, self.simhash_map[s])
                    except Exception:
                        pass
                    del self.simhash_map[s]

        return self.alerted_nodes, suspicious

    # ── pyg conversion ────────────────────────────────────────────────────────

    def to_pyg(self, subgraph, condition='multimodal'):
        """
        Convert a subgraph to PyG Data.
        condition: 'image'  → keep only image intra-modal edges, 1-dim features
                   'text'   → keep only text  intra-modal edges, 1-dim features
                   'multimodal' → all edges, 2-dim features
        """
        if condition == 'image':
            sub = nx.Graph()
            sub.add_nodes_from(subgraph.nodes(data=True))
            sub.add_edges_from(
                (u, v, d) for u, v, d in subgraph.edges(data=True)
                if d.get('edge_type') == 0.0
            )
            return _to_pyg(sub, ['weight'])

        elif condition == 'text':
            sub = nx.Graph()
            sub.add_nodes_from(subgraph.nodes(data=True))
            sub.add_edges_from(
                (u, v, d) for u, v, d in subgraph.edges(data=True)
                if d.get('edge_type') == 1.0
            )
            return _to_pyg(sub, ['weight'])

        else:  # multimodal
            return _to_pyg(subgraph, ['weight', 'edge_type'])

    def majority_label(self, subgraph):
        labels = [self.node_labels.get(n, 'benign') for n in subgraph.nodes()]
        return 1 if labels.count('attack') > labels.count('benign') else 0
