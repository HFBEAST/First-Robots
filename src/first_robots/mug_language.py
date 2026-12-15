"""A bounded, local-only text worker. No access to simulation state or action dispatch."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from threading import Timer

SYSTEM = """你为桌面机械臂提取本轮中文指令。桌上只有一只带把空杯，甲区靠窗，乙区靠门。
只输出一行三个字段，用半角竖线分开，不解释。只提取本轮明确说的内容，不猜目的地。
第一项：搬杯（明确要求搬杯子）、补充（对已有任务更改或补充）、取消（整单取消）、冲突（要求矛盾）、未知（其他物品、疑问、无法判断或不支持的要求）。
第二项：甲、乙、撤回（明确撤回目的地）、未提（本句没指定目的地）。
第三项：杯把（只能碰把手或不要碰杯身）、杯身（只能碰杯体或把手要留给人）、不限（明确解除抓法限制）、未提（本句没指定）。
只能选一项。不要把没有提到的条件改成不限。两个最终目的地或同时要求碰和禁止碰同一部位应标冲突。
例：把马克杯搬去窗户那边，只许抓手柄 → 搬杯|甲|杯把
例：帮我移动一下杯子 → 搬杯|未提|未提
例：还是门边吧 → 补充|乙|未提
撤销放置地点、还没决定放哪时保留搬杯任务。只有不要再搬才取消整单。
例：地点我再想想 → 补充|撤回|未提
例：撤回刚才的目的地 → 补充|撤回|未提
例：不用搬了 → 取消|未提|未提
例：把茶壶拿过来 → 未知|未提|未提"""


def serve(weights):
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        weights, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    info = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                python=sys.version.split()[0], model=type(model).__name__)
    print(json.dumps(info), flush=True)
    with torch.inference_mode():
        for _ in range(32):
            line = sys.stdin.readline()
            if not line:
                return
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.loads(line)}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            generated = model.generate(**tokens, do_sample=False, max_new_tokens=32, pad_token_id=tokenizer.eos_token_id)
            ids = generated[0, tokens.input_ids.shape[1]:].tolist()
            print(json.dumps(dict(text=tokenizer.decode(ids, skip_special_tokens=True),
                                  eos=bool(ids and ids[-1] == tokenizer.eos_token_id), ids=ids)), flush=True)


@contextmanager
def local_model(python, weights):
    if not (Path(weights) / "config.json").is_file():
        raise ValueError("缺少本地 Qwen3-4B-Instruct-2507 权重，请指定 --weights。")
    with subprocess.Popen([str(python), "-I", "-X", "utf8", str(Path(__file__).resolve()), str(weights)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8") as worker:
        def read():
            timer = Timer(120, worker.kill)
            timer.start()
            try:
                line = worker.stdout.readline()
                if not line:
                    raise RuntimeError("本地模型进程退出或超时，未派发任务。")
                return json.loads(line)
            finally:
                timer.cancel()

        def infer(text):
            print(json.dumps(text), file=worker.stdin, flush=True)
            return read()

        try:
            yield read(), infer
        finally:
            if worker.poll() is None:
                worker.terminate()


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
