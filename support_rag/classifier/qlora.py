"""QLoRA fine-tuning of a small open-weight LLM as a ticket triage classifier.

The base model is loaded in 4-bit NF4 (bitsandbytes), LoRA adapters are trained on the
attention and MLP projections (PEFT), and only the adapter is saved. One sequence
classification head predicts a joint ``category|priority`` label.

Needs a CUDA GPU and ``pip install -r requirements-gpu.txt``::

    python -m support_rag.classifier.qlora --output artifacts/triage-qlora --epochs 3

At serving time set ``CLASSIFIER_ADAPTER_DIR=artifacts/triage-qlora`` and the triage service
loads the adapter (see ``loader.py``); without it the CPU baseline is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baseline import TriageResult
from .data import CATEGORIES, PRIORITIES, load_tickets, train_test_split

LABELS = [f"{c}|{p}" for c in CATEGORIES for p in PRIORITIES]
DEFAULT_BASE = "Qwen/Qwen2.5-0.5B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _quant_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16)


def train(output: str, base_model: str = DEFAULT_BASE, epochs: int = 3, lr: float = 2e-4,
          rank: int = 16, data_path: str | None = None) -> dict:
    import numpy as np
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    label2id = {name: i for i, name in enumerate(LABELS)}
    train_rows, test_rows = train_test_split(load_tickets(data_path))
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode(rows):
        ds = Dataset.from_list([{"text": r["text"], "label": label2id[f"{r['category']}|{r['priority']}"]} for r in rows])
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=label2id,
        quantization_config=_quant_config(), device_map="auto")
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="SEQ_CLS"))
    model.print_trainable_parameters()

    def metrics(pred):
        guess = np.argmax(pred.predictions, axis=-1)
        cat = np.mean([LABELS[g].split("|")[0] == LABELS[t].split("|")[0] for g, t in zip(guess, pred.label_ids)])
        pri = np.mean([LABELS[g].split("|")[1] == LABELS[t].split("|")[1] for g, t in zip(guess, pred.label_ids)])
        return {"category_accuracy": float(cat), "priority_accuracy": float(pri)}

    args = TrainingArguments(output_dir=output, num_train_epochs=epochs, learning_rate=lr,
                             per_device_train_batch_size=16, per_device_eval_batch_size=32,
                             gradient_accumulation_steps=1, warmup_ratio=0.05, lr_scheduler_type="cosine",
                             bf16=True, logging_steps=20, eval_strategy="epoch", save_strategy="no",
                             report_to=[])
    trainer = Trainer(model=model, args=args, train_dataset=encode(train_rows), eval_dataset=encode(test_rows),
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    trainer.train()
    result = trainer.evaluate()
    model.save_pretrained(output)
    tok.save_pretrained(output)
    Path(output, "triage_meta.json").write_text(json.dumps({"base_model": base_model, "labels": LABELS,
                                                            "eval": result}, indent=2))
    return result


class QLoRATriageClassifier:
    """Inference wrapper around a saved adapter directory."""

    name = "qlora"

    def __init__(self, adapter_dir: str):
        import torch
        from peft import AutoPeftModelForSequenceClassification
        from transformers import AutoTokenizer

        self.torch = torch
        meta = json.loads(Path(adapter_dir, "triage_meta.json").read_text())
        self.labels = meta["labels"]
        self.tok = AutoTokenizer.from_pretrained(adapter_dir)
        kwargs = {"quantization_config": _quant_config(), "device_map": "auto"} if torch.cuda.is_available() else {}
        self.model = AutoPeftModelForSequenceClassification.from_pretrained(adapter_dir, **kwargs).eval()

    def predict(self, text: str) -> TriageResult:
        inputs = self.tok(text, return_tensors="pt", truncation=True, max_length=128).to(self.model.device)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(**inputs).logits[0].float(), dim=-1).cpu()
        cat_p: dict[str, float] = {}
        pri_p: dict[str, float] = {}
        for label, p in zip(self.labels, probs.tolist()):
            c, pr = label.split("|")
            cat_p[c] = cat_p.get(c, 0.0) + p
            pri_p[pr] = pri_p.get(pr, 0.0) + p
        cat = max(cat_p, key=cat_p.get)
        pri = max(pri_p, key=pri_p.get)
        return TriageResult(cat, pri, round(cat_p[cat], 4), round(pri_p[pri], 4), self.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="artifacts/triage-qlora")
    ap.add_argument("--base-model", default=DEFAULT_BASE)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--data", default=None, help="JSONL with text, category, priority (default: synthetic set)")
    a = ap.parse_args()
    print(json.dumps(train(a.output, a.base_model, a.epochs, a.lr, a.rank, a.data), indent=2))


if __name__ == "__main__":
    main()
