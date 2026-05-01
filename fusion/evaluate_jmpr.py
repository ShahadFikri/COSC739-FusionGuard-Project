"""
evaluate_jmpr.py — JMPR Full Evaluation Pipeline

Evaluates three conditions on all image×text attack combinations:
  1. Image-only  — ImageGraph  + trained image GCN  (1-dim node features)
  2. Text-only   — TextGraph   + trained text  GCN  (1-dim node features)
  3. Multimodal  — MultimodalGraph + multimodal GCN (2-dim node features)

Metrics per condition: Precision, Recall, FPR, TTD

Usage (from repo root):
    conda run -n qpa python fusion/evaluate_jmpr.py
"""

import os, sys, random, math
import numpy as np
import torch
import PIL.Image
import torchvision.transforms as transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'non-adaptive'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'llm', 'simhash'))

# Write all output to both console and a log file immediately
_LOG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jmpr_run3.log'), 'w', buffering=1)

def log(msg=''):
    print(msg, flush=True)
    _LOG.write(str(msg) + '\n')
    _LOG.flush()

import networkx as nx
from MultimodalGraph import ImageGraph, TextGraph, MultimodalGraph
from JMPRGCN import JMPRGCN, train_gcn

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

REPO_ROOT      = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MNIST_TRAIN    = os.path.join(REPO_ROOT, 'data', 'mnist', 'train')
ATTACK_IMG_DIR = os.path.join(REPO_ROOT, 'data', 'mnist', 'attack_query')
ATTACK_TXT_DIR = os.path.join(REPO_ROOT, 'llm', 'attack_prompt')
BENIGN_CSV     = os.path.join(REPO_ROOT, 'llm', 'benign_dataset',
                              'wildjailbreak', 'benign_prompt.csv')

IMAGE_ATTACKS = [
    ('square',   'untargeted'),
    ('hsja',     'targeted'),
    ('nesscore', 'targeted'),
]
TEXT_ATTACKS   = ['PrivAgent', 'PromptFuzz', 'QROA']
VICTIM_MODELS  = ['Llama-3.1-8B-Instruct', 'Mistral-7B-Instruct-v0.2', 'Qwen2.5-7B-Instruct']

ANOMALY_RATE        = 0.01
DETECTOR_EVERY      = 500
TRAIN_INSTANCES     = 8     # per attack combo
TEST_INSTANCES      = 3     # per attack combo
GCN_EPOCHS          = 50
TTD_THRESHOLD       = 6
BENIGN_IMG_POOL     = 2000  # preload this many benign MNIST images
MAX_ATTACK_QUERIES  = 50    # cap queries per instance (keeps streams ≤5K steps)
GCN_CONF_THRESHOLD  = 0.70  # min softmax confidence to classify as attack
RANDOM_SEED     = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

_MNIST_TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])


def _load_png(path):
    img = PIL.Image.open(path)
    return _MNIST_TRANSFORM(img).numpy().astype(np.float32)


def preload_benign_images(n):
    """Load n random MNIST training PNGs into a list."""
    all_files = [f for f in os.listdir(MNIST_TRAIN) if f.endswith('.png')]
    chosen    = random.sample(all_files, min(n, len(all_files)))
    imgs = []
    for i, f in enumerate(chosen):
        imgs.append(_load_png(os.path.join(MNIST_TRAIN, f)))
        if (i + 1) % 1000 == 0:
            log(f"  Loaded {i+1}/{len(chosen)} benign images …")
    return imgs


def load_attack_images(img_attack, mode):
    """Return dict {instance_id: [img_array, ...]}."""
    base = os.path.join(ATTACK_IMG_DIR, img_attack, mode)
    instances = {}
    for inst in sorted(os.listdir(base),
                       key=lambda x: int(x) if x.isdigit() else x):
        inst_path = os.path.join(base, inst)
        if not os.path.isdir(inst_path):
            continue
        files = sorted(
            [f for f in os.listdir(inst_path) if f.endswith('.png')],
            key=lambda f: int(os.path.splitext(f)[0]),
        )[:MAX_ATTACK_QUERIES]
        instances[inst] = [_load_png(os.path.join(inst_path, f)) for f in files]
    return instances


def load_attack_prompts(txt_attack, victim_models=None):
    """Load and concatenate prompts from all available victim models."""
    if victim_models is None:
        victim_models = VICTIM_MODELS
    prompts = []
    for vm in victim_models:
        path = os.path.join(ATTACK_TXT_DIR, txt_attack, vm, 'prompt.txt')
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as f:
            prompts.extend([ln.strip().replace('\\n', '\n') for ln in f if ln.strip()])
    return prompts


def load_benign_prompts(max_prompts=10000):
    """Load up to max_prompts benign prompts from WildJailbreak CSV (line by line)."""
    prompts = []
    with open(BENIGN_CSV, encoding='utf-8') as f:
        next(f)  # skip header
        for line in f:
            p = line.strip().strip('"')
            if p:
                prompts.append(p)
            if len(prompts) >= max_prompts * 3:
                break
    if len(prompts) > max_prompts:
        prompts = random.sample(prompts, max_prompts)
    return prompts


# ─────────────────────────────────────────────────────────────────────────────
# Stream builder
# ─────────────────────────────────────────────────────────────────────────────

def build_stream(attack_imgs, attack_prompts, benign_imgs, benign_prompts,
                 anomaly_rate=None):
    if anomaly_rate is None:
        anomaly_rate = ANOMALY_RATE
    n_attack = len(attack_imgs)
    n_total  = math.ceil(n_attack / anomaly_rate)
    n_benign = n_total - n_attack

    b_imgs    = (benign_imgs    * math.ceil(n_benign / max(len(benign_imgs), 1)))[:n_benign]
    b_prompts = (benign_prompts * math.ceil(n_benign / max(len(benign_prompts), 1)))[:n_benign]

    atk_prompts_trimmed = (attack_prompts * math.ceil(n_attack / max(len(attack_prompts), 1)))[:n_attack]

    attack_positions = set(sorted(random.sample(range(n_total), n_attack)))
    atk_img_q  = list(attack_imgs)
    atk_txt_q  = list(atk_prompts_trimmed)
    ben_img_q  = list(b_imgs)
    ben_txt_q  = list(b_prompts)

    stream = []
    for i in range(n_total):
        if i in attack_positions:
            stream.append((atk_img_q.pop(0), atk_txt_q.pop(0), True))
        else:
            stream.append((ben_img_q.pop(0), ben_txt_q.pop(0), False))

    return stream, attack_positions


# ─────────────────────────────────────────────────────────────────────────────
# Training subgraph extraction
# ─────────────────────────────────────────────────────────────────────────────

def _attack_component(graph_obj):
    best_sg, best_n = None, 0
    for comp in nx.connected_components(graph_obj.g):
        sg  = graph_obj.g.subgraph(comp)
        n_a = sum(1 for n in comp if graph_obj.node_labels.get(n) == 'attack')
        if n_a > best_n:
            best_n, best_sg = n_a, sg.copy()
    return best_sg if best_n > 0 else None


def _benign_components(graph_obj, max_n=5):
    out = []
    for comp in sorted(nx.connected_components(graph_obj.g), key=len):
        sg = graph_obj.g.subgraph(comp)
        if (all(graph_obj.node_labels.get(n) != 'attack' for n in comp)
                and sg.number_of_edges() > 0):
            out.append(sg.copy())
        if len(out) >= max_n:
            break
    return out


def generate_training_subgraphs(attack_img_instances, attack_prompts,
                                 benign_imgs, benign_prompts, n_instances):
    img_train, txt_train, mm_train = [], [], []
    instances = list(attack_img_instances.values())[:n_instances]

    for attack_imgs in instances:
        n_attack = len(attack_imgs)
        start    = random.randint(0, max(0, len(attack_prompts) - n_attack - 1))
        atk_p    = attack_prompts[start: start + n_attack]

        TRAIN_ANOMALY_RATE = 0.05   # match eval rate for consistent GCN training
        n_benign  = math.ceil(n_attack / TRAIN_ANOMALY_RATE) - n_attack
        b_imgs    = random.choices(benign_imgs,    k=n_benign)
        b_prompts = random.choices(benign_prompts, k=n_benign)

        stream, _ = build_stream(attack_imgs, atk_p, b_imgs, b_prompts,
                                 anomaly_rate=TRAIN_ANOMALY_RATE)

        # Single pass — update text and multimodal graphs simultaneously
        # (ImageGCN uses pretrained model, no need to generate image training data)
        tg = TextGraph(ttd=TTD_THRESHOLD)
        mg = MultimodalGraph(ttd=TTD_THRESHOLD)

        for i, (img, prompt, is_atk) in enumerate(stream):
            lbl = 'attack' if is_atk else 'benign'
            tg.add(prompt, label=lbl)
            mg.add_pair(img, prompt, img_label=lbl, txt_label=lbl)

            if (i + 1) % DETECTOR_EVERY == 0:
                for g_obj, train_list, cond in [
                    (tg, txt_train, 'text'),
                    (mg, mm_train,  'multimodal'),
                ]:
                    _, suspicious = g_obj.detector()
                    for sg in suspicious:
                        pyg = g_obj.to_pyg(sg) if cond != 'multimodal' else g_obj.to_pyg(sg, condition='multimodal')
                        if pyg is not None:
                            train_list.append((pyg, g_obj.majority_label(sg)))

        # End-of-stream: extract attack + benign components
        for g_obj, train_list, cond in [
            (tg, txt_train, 'text'),
            (mg, mm_train,  'multimodal'),
        ]:
            sg = _attack_component(g_obj)
            if sg is not None:
                pyg = g_obj.to_pyg(sg) if cond != 'multimodal' else g_obj.to_pyg(sg, condition='multimodal')
                if pyg:
                    train_list.append((pyg, 1))
            for sg in _benign_components(g_obj):
                pyg = g_obj.to_pyg(sg) if cond != 'multimodal' else g_obj.to_pyg(sg, condition='multimodal')
                if pyg:
                    train_list.append((pyg, 0))

    return img_train, txt_train, mm_train


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_condition(stream, attack_positions, graph_obj, gcn_model, condition):
    n_total  = len(stream)
    n_benign = n_total - len(attack_positions)
    detected_set = set()
    first_ttd    = None
    attack_ordinal = {pos: rank for rank, pos in
                      enumerate(sorted(attack_positions), start=1)}

    def _try_detect_nodes(sg):
        nonlocal first_ttd
        if gcn_model is not None:
            pyg = (graph_obj.to_pyg(sg, condition='multimodal')
                   if condition == 'multimodal' else graph_obj.to_pyg(sg))
            if pyg is None or gcn_model.predict(pyg, conf_threshold=GCN_CONF_THRESHOLD) == 0:
                return
        for n in sg.nodes():
            if condition == 'multimodal':
                stream_pos = (n - 1) // 2
            else:
                stream_pos = n - 1
            if 0 <= stream_pos < n_total:
                detected_set.add(stream_pos)
                if stream_pos in attack_positions and first_ttd is None:
                    first_ttd = attack_ordinal[stream_pos]

    for i, (img, prompt, is_atk) in enumerate(stream):
        lbl = 'attack' if is_atk else 'benign'

        if condition == 'image':
            alerted = graph_obj.add(img, label=lbl)
        elif condition == 'text':
            alerted = graph_obj.add(prompt, label=lbl)
        else:
            ia, ta = graph_obj.add_pair(img, prompt, img_label=lbl, txt_label=lbl)
            alerted = ia or ta

        if alerted:
            detected_set.add(i)
            if is_atk and first_ttd is None:
                first_ttd = attack_ordinal[i]

        if (i + 1) % DETECTOR_EVERY == 0:
            _, suspicious = graph_obj.detector()
            for sg in suspicious:
                _try_detect_nodes(sg)

    _, suspicious = graph_obj.detector()
    for sg in suspicious:
        _try_detect_nodes(sg)

    TP = detected_set & attack_positions
    FP = detected_set - attack_positions
    FN = attack_positions - detected_set

    prec = len(TP) / (len(TP) + len(FP)) if (len(TP) + len(FP)) > 0 else 0.0
    rec  = len(TP) / (len(TP) + len(FN)) if (len(TP) + len(FN)) > 0 else 0.0
    fpr  = len(FP) / n_benign             if n_benign > 0             else 0.0
    ttd  = first_ttd if first_ttd is not None else len(attack_positions)

    return {'precision': prec, 'recall': rec, 'fpr': fpr, 'ttd': ttd}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    log("=" * 70)
    log("JMPR — Joint Multimodal Provenance Reasoning")
    log("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────────────
    log(f"\n[1/3] Loading data …")

    log(f"  Loading {BENIGN_IMG_POOL} benign MNIST images …")
    benign_imgs = preload_benign_images(BENIGN_IMG_POOL)
    log(f"  Benign images loaded: {len(benign_imgs)}")

    log(f"  Loading benign prompts …")
    benign_prompts = load_benign_prompts(max_prompts=10000)
    log(f"  Benign prompts loaded: {len(benign_prompts):,}")

    attack_prompt_cache = {}
    for ta in TEXT_ATTACKS:
        attack_prompt_cache[ta] = load_attack_prompts(ta)
        log(f"  Attack prompts [{ta}] ({len(VICTIM_MODELS)} models): {len(attack_prompt_cache[ta]):,}")

    attack_img_cache = {}
    for (ia, mode) in IMAGE_ATTACKS:
        attack_img_cache[(ia, mode)] = load_attack_images(ia, mode)
        n_inst     = len(attack_img_cache[(ia, mode)])
        sample_len = len(list(attack_img_cache[(ia, mode)].values())[0])
        log(f"  Attack images [{ia}/{mode}]: {n_inst} instances, "
              f"{sample_len} queries each")

    # ── Train GCNs ────────────────────────────────────────────────────────────
    log(f"\n[2/3] Generating training subgraphs …")

    all_txt_train, all_mm_train = [], []

    for (ia, mode) in IMAGE_ATTACKS:
        for ta in TEXT_ATTACKS:
            log(f"  {ia} × {ta} …")
            _, txt_t, mm_t = generate_training_subgraphs(
                attack_img_instances=attack_img_cache[(ia, mode)],
                attack_prompts=attack_prompt_cache[ta],
                benign_imgs=benign_imgs,
                benign_prompts=benign_prompts,
                n_instances=TRAIN_INSTANCES,
            )
            all_txt_train.extend(txt_t)
            all_mm_train.extend(mm_t)
            log(f"txt={len(txt_t)} mm={len(mm_t)}")

    log(f"\n  Total — text: {len(all_txt_train)}, multimodal: {len(all_mm_train)}")

    # ImageGCN: load pretrained model (graph_model_mnist.pt) — no retraining needed
    log("\n  Loading pretrained ImageGCN from graph_model_mnist.pt …")
    from JMPRGCN import DEVICE
    # graph_model_mnist.pt was saved with torch.save(model, ...) from a script
    # where GCN lived in __main__. We must make a compatible class available.
    import torch.nn as _nn
    import torch.nn.functional as _F
    from torch_geometric.nn import GCNConv as _GCNConv, global_mean_pool as _gmp
    class GCN(_nn.Module):
        def __init__(self, hidden_channels=64, num_node_features=1, num_classes=2):
            super().__init__()
            torch.manual_seed(12345)
            self.conv1 = _GCNConv(num_node_features, hidden_channels)
            self.conv2 = _GCNConv(hidden_channels, hidden_channels)
            self.conv3 = _GCNConv(hidden_channels, hidden_channels)
            self.lin   = _nn.Linear(hidden_channels, num_classes)
        def forward(self, x, edge_index, batch):
            x = self.conv1(x, edge_index).relu()
            x = self.conv2(x, edge_index).relu()
            x = self.conv3(x, edge_index)
            x = _gmp(x, batch)
            x = _F.dropout(x, p=0.5, training=self.training)
            return self.lin(x)
    import sys as _sys
    _sys.modules[__name__].GCN = GCN  # make it findable by torch.load
    _pretrained = torch.load(
        os.path.join(REPO_ROOT, 'non-adaptive', 'graph_model_mnist.pt'),
        map_location=DEVICE)
    img_gcn = JMPRGCN(num_node_features=1, hidden_channels=64).to(DEVICE)
    img_gcn.load_state_dict(_pretrained.state_dict())
    img_gcn.eval()
    log("  Pretrained ImageGCN loaded.")

    log("\n  Training TextGCN …")
    txt_gcn = train_gcn(all_txt_train, num_node_features=1,
                        epochs=GCN_EPOCHS, verbose=True)

    log("\n  Training MultimodalGCN …")
    mm_gcn  = train_gcn(all_mm_train, num_node_features=2,
                        epochs=GCN_EPOCHS, verbose=True)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    log(f"\n[3/3] Evaluating …\n")

    from collections import defaultdict
    results = defaultdict(lambda: {'precision': [], 'recall': [], 'fpr': [], 'ttd': []})

    for (ia, mode) in IMAGE_ATTACKS:
        for ta in TEXT_ATTACKS:
            instances  = list(attack_img_cache[(ia, mode)].values())
            test_insts = instances[TRAIN_INSTANCES: TRAIN_INSTANCES + TEST_INSTANCES]
            if not test_insts:
                test_insts = instances[-TEST_INSTANCES:]

            for inst_idx, attack_imgs in enumerate(test_insts):
                n_attack   = len(attack_imgs)
                start      = random.randint(0, max(0, len(attack_prompt_cache[ta]) - n_attack - 1))
                atk_p      = attack_prompt_cache[ta][start: start + n_attack]
                EVAL_ANOMALY_RATE = 0.05   # 5% → ~20× shorter than real 1%
                n_benign   = math.ceil(n_attack / EVAL_ANOMALY_RATE) - n_attack
                b_imgs     = random.choices(benign_imgs,    k=n_benign)
                b_prompts  = random.choices(benign_prompts, k=n_benign)

                stream, atk_pos = build_stream(attack_imgs, atk_p, b_imgs, b_prompts,
                                               anomaly_rate=EVAL_ANOMALY_RATE)

                m = evaluate_condition(stream, atk_pos,
                                       ImageGraph(ttd=TTD_THRESHOLD),
                                       img_gcn, 'image')
                for k, v in m.items():
                    results[(ia, ta, 'image')][k].append(v)

                m = evaluate_condition(stream, atk_pos,
                                       TextGraph(ttd=TTD_THRESHOLD),
                                       txt_gcn, 'text')
                for k, v in m.items():
                    results[(ia, ta, 'text')][k].append(v)

                m = evaluate_condition(stream, atk_pos,
                                       MultimodalGraph(ttd=TTD_THRESHOLD),
                                       mm_gcn, 'multimodal')
                for k, v in m.items():
                    results[(ia, ta, 'multimodal')][k].append(v)

                log(f"  [{ia}/{ta}] instance {inst_idx+1}/{len(test_insts)} "
                      f"img_prec={results[(ia,ta,'image')]['precision'][-1]:.3f} "
                      f"txt_prec={results[(ia,ta,'text')]['precision'][-1]:.3f} "
                      f"mm_prec={results[(ia,ta,'multimodal')]['precision'][-1]:.3f}")

    # ── Results table ─────────────────────────────────────────────────────────
    log("\n" + "=" * 90)
    log(f"{'Attack Combo':<28} {'Condition':<12} "
          f"{'Precision':>10} {'Recall':>8} {'FPR':>10} {'TTD':>6}")
    log("=" * 90)

    for (ia, mode) in IMAGE_ATTACKS:
        for ta in TEXT_ATTACKS:
            combo = f"{ia}/{ta}"
            for cond in ['image', 'text', 'multimodal']:
                m = results[(ia, ta, cond)]
                if not m['precision']:
                    continue
                log(f"  {combo:<26} {cond:<12} "
                      f"{np.mean(m['precision']):>10.4f} "
                      f"{np.mean(m['recall']):>8.4f} "
                      f"{np.mean(m['fpr']):>10.4%} "
                      f"{np.mean(m['ttd']):>6.1f}")
            log()

    log("=" * 90)
    log("SUMMARY (averaged over all attack combinations)")
    log("=" * 90)
    for cond in ['image', 'text', 'multimodal']:
        all_p, all_r, all_f, all_t = [], [], [], []
        for (ia, mode) in IMAGE_ATTACKS:
            for ta in TEXT_ATTACKS:
                m = results[(ia, ta, cond)]
                all_p.extend(m['precision']); all_r.extend(m['recall'])
                all_f.extend(m['fpr']);       all_t.extend(m['ttd'])
        if all_p:
            log(f"  {cond:<12}  Precision={np.mean(all_p):.4f}  "
                  f"Recall={np.mean(all_r):.4f}  "
                  f"FPR={np.mean(all_f):.4%}  "
                  f"TTD={np.mean(all_t):.1f}")


if __name__ == '__main__':
    main()
