"""Opt-in Azure language proposals for the virtual mug. No device or execution access."""
from contextlib import contextmanager
import http.client
import json
import os
import re
import subprocess

MODEL = "gpt-6.2-astra"
VERSION = "2026-11-17"
LIMIT = 6
OPTIONS = dict(model=MODEL, max_completion_tokens=1536, reasoning_effort="low")
SYSTEM = """你负责一只带把空杯的中文搬运对话。甲区靠窗，乙区靠门。输入为当前指令、前一轮任务、双深度观测和独立仿真预演。预演是能力证据，绝不代表用户偏好或已经搬运。
只返回一行四个字段，用半角竖线分开，不要解释。前三项只写本轮变化，第四项根据合并后的任务和预演判断。
一、搬杯（明确要求移动杯子）、补充（已有任务的补充或改口）、取消（整单取消）、冲突（约束互斥）、未知（疑问、其他物品、不支持或无法理解）。
二、甲、乙、撤回（只撤销目标区）、未提。禁止猜目的地。否定旧区并给出新区时只填新区。
三、杯把（只能碰把手或禁止碰杯身）、杯身（只能碰杯体或要把手留给人）、不限（明确解除限制）、未提。未提沿用上轮限制，不得擅自放宽。
四、杯把、杯身、追问、受阻、停止。取消填停止。缺目标、未知或冲突填追问。有目的地时只从该区预演 passed 为 true 且满足用户限制的部位中选择，优先满足用户偏好。没有合规部位填受阻。不得把受阻的硬限制改为偏好。不要输出执行确认或控制量。"""


def request(host, token, messages):
    connection = http.client.HTTPSConnection(host, timeout=60)
    try:
        body = json.dumps(dict(OPTIONS, messages=messages), ensure_ascii=False).encode()
        connection.request("POST", "/openai/v1/chat/completions", body,
                           {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Azure HTTP {response.status}，未重试。")
        result = json.loads(response.read())
        choice = result["choices"][0]
        if result["model"] not in (MODEL, MODEL + "-" + VERSION):
            raise ValueError("Astra 版本不匹配")
        return dict(text=choice["message"]["content"] or "", eos=choice["finish_reason"] == "stop",
                    model=result["model"], usage=result["usage"], finish=choice["finish_reason"])
    except (KeyError, IndexError, TypeError, http.client.HTTPException) as exc:
        raise RuntimeError("Astra 响应异常，未重试。") from exc
    finally:
        connection.close()


@contextmanager
def astra_model():
    host = os.environ.get("AZURE_OPENAI_HOST", "")
    if not re.fullmatch(r"[a-z0-9-]+\.openai\.azure\.com", host):
        raise ValueError("请设置 AZURE_OPENAI_HOST，仅填写 Azure OpenAI 主机名。")
    auth = subprocess.run(["az.cmd" if os.name == "nt" else "az", "account", "get-access-token",
                           "--resource", "https://cognitiveservices.azure.com", "--query", "accessToken",
                           "--output", "tsv", "--only-show-errors"], capture_output=True, timeout=30)
    if auth.returncode or not auth.stdout.strip():
        raise RuntimeError("请检查 Azure CLI 登录状态和资源访问权限。")
    token = auth.stdout.decode("ascii").strip()
    attempts = 0

    def infer(text, context):
        nonlocal attempts
        if attempts >= LIMIT:
            raise RuntimeError("本次会话已达 6 次模型调用上限。")
        attempts += 1
        payload = json.dumps(dict(instruction=text, **context), ensure_ascii=False, allow_nan=False)
        return request(host, token, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": payload}])

    yield MODEL, infer
