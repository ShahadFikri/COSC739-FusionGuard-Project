import os
import sys
import numpy as np
import random
import shutil

# Cross-platform defaults: use environment variable or repo-relative data folder
dataset = os.environ.get('OPERATE_DATASET', 'imagenet')
data_path = os.environ.get('ATTACK_QUERY_ROOT', os.path.join(os.getcwd(), 'data', dataset, 'attack_query'))

if not os.path.isdir(data_path):
    raise FileNotFoundError(f"attack query root not found: {data_path}")

dir_list = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]
print(dir_list)

train_query = []
for d in dir_list:
    if d == 'boundary':
        is_target = 'untargeted'
    elif d == 'hsja':
        is_target = 'targeted'
    elif d == 'nesscore':
        is_target = 'targeted'
    elif d == 'qeba':
        is_target = 'untargeted'
    elif d == 'square':
        is_target = 'untargeted'
    elif d == 'surfree':
        is_target = 'untargeted'
    else:
        # skip unknown folders
        continue

    instance_dir = os.path.join(data_path, d, is_target)
    instance_list = [i for i in os.listdir(instance_dir) if os.path.isdir(os.path.join(instance_dir, i))]
    print(d, len(instance_list))
    total_queries = 0
    for instance in instance_list:
        instance_path = os.path.join(instance_dir, instance)
        query_list = os.listdir(instance_path)
        total_queries += len(query_list)
    print(total_queries / max(1, len(instance_list)))

    train_instance = random.sample(instance_list, min(5, len(instance_list)))
    print(train_instance)
    train_query += [os.path.join(instance_dir, instance) for instance in train_instance]

anomaly_base = os.path.join(os.path.dirname(data_path), 'anomaly_query')
tmp_dir = os.path.join(anomaly_base, 'tmp')
os.makedirs(tmp_dir, exist_ok=True)
os.makedirs(anomaly_base, exist_ok=True)

for i, query in enumerate(train_query):
    print(query)
    # copy directory of query into tmp
    dest_tmp = os.path.join(tmp_dir, os.path.basename(query))
    if os.path.exists(dest_tmp):
        shutil.rmtree(dest_tmp)
    shutil.copytree(query, dest_tmp)
    # move into anomaly_query with indexed name
    dest_final = os.path.join(anomaly_base, str(i))
    if os.path.exists(dest_final):
        shutil.rmtree(dest_final)
    shutil.move(dest_tmp, dest_final)