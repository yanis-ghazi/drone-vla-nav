import json
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

N_POINTS = 8
END = "<end_of_utterance>"


def setup_processor(processor, tiles=True):
    processor.image_processor.do_image_splitting = tiles
    processor.image_processor.size = {"longest_edge": 1024 if tiles else 512}
    return processor


def prompt_text(instruction, start):
    return (f"{instruction}\nYou are the magenta robot at {start[0]} {start[1]}. "
            f"Answer with {N_POINTS} waypoints as 'x y' pairs on a 100x100 grid.")


def format_traj(traj):
    return " ".join(f"{x} {y}" for x, y in traj)


def parse_traj(text):
    nums = [int(n) for n in re.findall(r"\d+", text)]
    if len(nums) != 2 * N_POINTS or max(nums) > 99:
        return None
    return np.array(nums).reshape(N_POINTS, 2)


def chat_prompt(processor, instruction, start):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text(instruction, start)}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


class NavDataset(Dataset):
    def __init__(self, jsonl, image_dir, key="instruction"):
        with open(jsonl) as f:
            self.records = [json.loads(line) for line in f]
        self.image_dir, self.key = image_dir, key

    def __len__(self):
        return len(self.records)

    def subset(self, idx):
        self.records = [self.records[i] for i in idx]
        return self

    def __getitem__(self, i):
        r = self.records[i]
        img = Image.open(f"{self.image_dir}/{r['image']}").convert("RGB")
        return img, r[self.key], r["start"], r["traj"]


class Collator:
    def __init__(self, processor):
        self.processor = processor
        self.tok = processor.tokenizer

    def __call__(self, batch):
        self.tok.padding_side = "right"
        texts, answer_lens = [], []
        for _, instruction, start, traj in batch:
            completion = f" {format_traj(traj)}{END}"
            texts.append(chat_prompt(self.processor, instruction, start) + completion)
            answer_lens.append(len(self.tok(completion, add_special_tokens=False).input_ids))
        enc = self.processor(text=texts, images=[[b[0]] for b in batch], return_tensors="pt", padding=True)
        labels = torch.full_like(enc.input_ids, -100)
        lengths = enc.attention_mask.sum(1)
        for b, (n, k) in enumerate(zip(lengths.tolist(), answer_lens)):
            labels[b, n - k:n] = enc.input_ids[b, n - k:n]
        enc["labels"] = labels
        return enc


@torch.no_grad()
def generate(model, processor, images, instructions, starts, k=1, sample=False, temperature=0.9, top_p=0.95,
             max_new_tokens=64):
    processor.tokenizer.padding_side = "left"
    texts = [chat_prompt(processor, ins, st) for ins, st in zip(instructions, starts)]
    enc = processor(text=texts, images=[[im] for im in images], return_tensors="pt", padding=True).to(model.device)
    kwargs = dict(do_sample=True, temperature=temperature, top_p=top_p) if sample else dict(do_sample=False)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, num_return_sequences=k, **kwargs)
    texts = processor.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return [texts[i * k:(i + 1) * k] for i in range(len(images))]
