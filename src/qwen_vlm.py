import re

import numpy as np
import torch

N_POINTS = 8
END = "<|im_end|>"
MIN_PIXELS, MAX_PIXELS = 256 * 28 * 28, 512 * 512


def to_qwen(p):
    return int(p) * 10 + 5


def prompt_text(instruction, start):
    return (f"{instruction}\nYou are the magenta robot at ({to_qwen(start[0])},{to_qwen(start[1])}). "
            f"Give {N_POINTS} waypoints of your path as (x,y) points, coordinates in [0,1000).")


def format_traj(traj):
    return ",".join(f"({to_qwen(x)},{to_qwen(y)})" for x, y in traj)


def parse_traj(text):
    pts = [(int(x), int(y)) for x, y in re.findall(r"\((\d+),\s*(\d+)\)", text)]
    if len(pts) != N_POINTS or max(max(p) for p in pts) > 999:
        return None
    return np.array(pts) // 10


def chat_prompt(processor, instruction, start):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text(instruction, start)}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class Collator:
    def __init__(self, processor):
        self.processor = processor
        self.tok = processor.tokenizer

    def __call__(self, batch):
        self.tok.padding_side = "right"
        texts, answer_lens = [], []
        for _, instruction, start, traj in batch:
            completion = format_traj(traj) + END
            texts.append(chat_prompt(self.processor, instruction, start) + completion)
            answer_lens.append(len(self.tok(completion, add_special_tokens=False).input_ids))
        enc = self.processor(text=texts, images=[b[0] for b in batch], return_tensors="pt", padding=True)
        labels = torch.full_like(enc.input_ids, -100)
        for b, (n, k) in enumerate(zip(enc.attention_mask.sum(1).tolist(), answer_lens)):
            labels[b, n - k:n] = enc.input_ids[b, n - k:n]
        enc["labels"] = labels
        return enc


@torch.no_grad()
def generate(model, processor, images, instructions, starts, k=1, sample=False, temperature=0.9, top_p=0.95,
             max_new_tokens=110):
    processor.tokenizer.padding_side = "left"
    texts = [chat_prompt(processor, ins, st) for ins, st in zip(instructions, starts) for _ in range(k)]
    images = [im for im in images for _ in range(k)]
    enc = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
    kwargs = dict(do_sample=True, temperature=temperature, top_p=top_p) if sample else dict(do_sample=False)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, **kwargs)
    texts = processor.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return [texts[i * k:(i + 1) * k] for i in range(len(images) // k)]
