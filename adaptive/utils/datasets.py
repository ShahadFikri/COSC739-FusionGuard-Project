import os
import torch
import torchvision
from torchvision import transforms
import torchvision.transforms.functional as F
import json
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt


class StatefulDefenseDataset(torch.utils.data.Dataset):
    def __init__(self, name=None, transform=None, size=None, start_idx=0):
        data_root = os.environ.get(
            'DATA_ROOT',
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))
        json_path = os.path.join(data_root, name, '{}.json'.format(name))
        images_json = list(json.load(open(json_path)).items())
        self.transform = transform
        self.name = name

        if size:
            images_json = images_json[start_idx:start_idx + size]
        self.data = []
        for img, label in tqdm(images_json, desc="Loading images"):
            img_path = os.path.join(data_root, name, img)
            self.data.append((img_path, torch.tensor(label)))

        # Targeted attack images, i.e., one image per class
        try:
            self.targeted_dict = json.load(
                open(os.path.join(data_root, name, '{}_targeted.json'.format(name))))
            self.targeted_dict = {int(k): v for k, v in self.targeted_dict.items()}
            for k, v in self.targeted_dict.items():
                img_path = os.path.join(data_root, name, v[0])
                if name == 'imagenet':
                    self.targeted_dict[k] = transform(Image.open(img_path).convert("RGB"))
                else:
                    self.targeted_dict[k] = transform(Image.open(img_path))
        except:
            pass

    def initialize_targeted(self, label):
        return self.targeted_dict[label].unsqueeze(0)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data[idx][0]
        if self.name == 'imagenet':
            image = self.transform(Image.open(image_path).convert("RGB"))
        else:
            image = self.transform(Image.open(image_path))
        label = self.data[idx][1]
        sample = (image, label, image_path)
        return sample
