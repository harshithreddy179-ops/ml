"""Packs the story writer of this site in the format of the transformers library, so that the lessons can work with a real model of 2 MB.

    python3 training/pack_storyteller.py <next.pt, the exact weights>

It is the same model as assets/data/stories-next.bin (see train_stories.py), stored with 16 bits instead of 8 for each number.
Its parts have the same shape as in GPT-2, only smaller and with ReLU, so the library can run it as a small GPT-2.
Writes assets/data/storyteller.zip. Needs PyTorch, transformers and tokenizers.
"""
import json
import pathlib
import sys
import tempfile
import zipfile

import torch
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

DATA = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"
CARD = """The storyteller of MINDCRAFT, a language model with one million numbers.
It has read Alice's Adventures in Wonderland, Stories to Tell to Children, The Adventures of Buster Bear and The Parent's Assistant
(all in the public domain) and nothing else. Trained by training/train_stories.py. MIT licence, like the rest of the site.
"""


def tokenizer(book):
    tok = Tokenizer(models.BPE({t: i for i, t in enumerate(book["tokens"])}, [tuple(m.split("\t")) for m in book["merges"]]))
    tok.normalizer = normalizers.Sequence([normalizers.Lowercase(), normalizers.Replace(Regex("[“”]"), '"'), normalizers.Replace(Regex("[‘’]"), "'"), normalizers.Replace(Regex("[–—]"), "-"), normalizers.Replace(Regex(r"\s+"), " "), normalizers.Replace(Regex(r"[^a-z0-9 .,;:!?'\"¶-]"), "")])
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r" ?[a-z0-9']+| ?[^a-z0-9' ]| "), "isolated")
    tok.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="¶", pad_token="<pad>", model_max_length=book["long"], padding_side="left", clean_up_tokenization_spaces=False)


def model(book, weights, tok):
    wide = book["wide"]
    config = GPT2Config(vocab_size=len(book["tokens"]) + 1, n_positions=book["long"], n_embd=wide, n_layer=book["deep"], n_head=book["heads"], n_inner=4 * wide, activation_function="relu", resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=tok.bos_token_id, eos_token_id=None, pad_token_id=tok.pad_token_id)
    out = GPT2LMHeadModel(config)
    names = {"words.weight": "transformer.wte.weight", "places.weight": "transformer.wpe.weight", "norm.weight": "transformer.ln_f.weight", "norm.bias": "transformer.ln_f.bias"}
    parts = {"norm1": "ln_1", "norm2": "ln_2", "qkv": "attn.c_attn", "join": "attn.c_proj", "up": "mlp.c_fc", "down": "mlp.c_proj"}
    state = {}
    for name, value in weights.items():
        if name.startswith("blocks."):
            _, block, part, kind = name.split(".")
            flat = kind == "weight" and not part.startswith("norm")                  # GPT-2 stores its tables lying on the side
            state[f"transformer.h.{block}.{parts[part]}.{kind}"] = value.T if flat else value
        elif name in names:
            state[names[name]] = value
    missing, extra = out.load_state_dict(state, strict=False)
    assert missing == ["lm_head.weight"] and not extra, (missing, extra)
    out.tie_weights()
    return out.eval()


if __name__ == "__main__":
    book = json.loads((DATA / "stories.json").read_text())
    tok = tokenizer(book)
    ready = model(book, torch.load(sys.argv[1], weights_only=True), tok)
    ids = tok("Once upon a time there was a little “bear”, who lived in the wood.", return_tensors="pt").input_ids
    print([tok.decode([i]) for i in ids[0].tolist()])
    print("mean surprise on this sentence:", round(ready(ids, labels=ids).loss.item(), 3))
    with tempfile.TemporaryDirectory() as folder:
        ready.half().save_pretrained(folder)
        tok.save_pretrained(folder)
        for name, change in {"config.json": {"dtype": "float32", "loss_type": "ForCausalLMLoss"}, "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast"}}.items():
            path = pathlib.Path(folder) / name                                   # the file has 16 bits, the model runs with 32; the general class name also works in older versions
            path.write_text(json.dumps(json.loads(path.read_text()) | change, indent=1, ensure_ascii=False) + "\n")
        (pathlib.Path(folder) / "README.txt").write_text(CARD)
        with zipfile.ZipFile(DATA / "storyteller.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(pathlib.Path(folder).iterdir()):
                info = zipfile.ZipInfo(path.name)                                # a fixed date keeps the file identical when it is made again
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, path.read_bytes())
                print(path.name, path.stat().st_size)
    print("wrote storyteller.zip", (DATA / "storyteller.zip").stat().st_size, "bytes")
