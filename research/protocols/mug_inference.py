"""Offline inference process. Input is messages only, with no expected answers or scene IDs."""
import hashlib
import json
import sys
from pathlib import Path

import torch
import transformers


def infer(directory, request):
    for name, expected in request["sha256"].items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Model file mismatch: " + name)
    tokenizer = transformers.AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    print(json.dumps({"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
                      "gpu": torch.cuda.get_device_name(), "model_type": type(model).__name__, "dtype": str(model.dtype)}), flush=True)
    with torch.inference_mode():
        for messages in request["prompts"]:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            output = model.generate(**tokens, do_sample=False, max_new_tokens=request["max_tokens"],
                                    pad_token_id=tokenizer.eos_token_id)
            ids = output[0, tokens.input_ids.shape[1]:].tolist()
            print(json.dumps({"text": tokenizer.decode(ids, skip_special_tokens=True), "ids": ids,
                              "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                              "eos": bool(ids and ids[-1] == tokenizer.eos_token_id)}), flush=True)


if __name__ == "__main__":
    infer(Path(sys.argv[1]), json.load(sys.stdin))
