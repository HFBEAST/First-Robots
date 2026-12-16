"""Opt-in Azure language proposals for the virtual mug. No device or execution access."""
from contextlib import contextmanager
import http.client
import json
import os
import re
import subprocess

MODEL = "gpt-6.2-astra"
VERSION = "2026-11-17"
LIMIT = 6  # Frozen 019 protocol only. Interactive sessions use MAX_TURNS.
OPTIONS = dict(model=MODEL, max_completion_tokens=1536, reasoning_effort="low")
SYSTEM = """你负责一只带把空杯的中文搬运对话。甲区靠窗，乙区靠门。输入为当前指令、前一轮任务、双深度观测和独立仿真预演。预演是能力证据，绝不代表用户偏好或已经搬运。
只返回一行四个字段，用半角竖线分开，不要解释。前三项只写本轮变化，第四项根据合并后的任务和预演判断。
一、搬杯（明确要求移动杯子）、补充（已有任务的补充或改口）、取消（整单取消）、冲突（约束互斥）、未知（疑问、其他物品、不支持或无法理解）。
二、甲、乙、撤回（只撤销目标区）、未提。禁止猜目的地。否定旧区并给出新区时只填新区。
三、杯把（只能碰把手或禁止碰杯身）、杯身（只能碰杯体或要把手留给人）、不限（明确解除限制）、未提。未提沿用上轮限制，不得擅自放宽。
四、杯把、杯身、追问、受阻、停止。取消填停止。缺目标、未知或冲突填追问。有目的地时只从该区预演 passed 为 true 且满足用户限制的部位中选择，优先满足用户偏好。没有合规部位填受阻。不得把受阻的硬限制改为偏好。不要输出执行确认或控制量。"""


TRAY_SYSTEM = """你负责桌上一只带把空杯的中文搬运对话。输入含当前指令、上一轮任务、双深度观测与仿真预演。唯一可选目的地是托盘，看到托盘不代表用户已经选择。禁止猜目的地、发出确认或控制量。
只返回一行四个字段，用半角竖线分开。前三项只写本轮变化，第四项按合并后的任务和预演判断。
一、搬杯（明确要求搬杯）、补充（已有任务的补充或改口）、取消（整单取消或暂停）、冲突（互斥要求）、未知（提问、其他物品或不支持）。
二、托盘（明确要求放进托盘）、撤回（只否定目的地）、未提（未改变）。
三、杯把（只允许碰把手或禁碰杯身）、杯身（只允许碰杯身或禁碰把手）、不限（明确解除限制）、未提（沿用原限制）。不擅自解除限制。
四、杯把、杯身、追问、受阻、停止。取消填停止。缺目的地、未知、冲突或撤回目的地填追问。仅从满足部位限制且预演 passed 为 true 的部位中选择。没有可行部位填受阻。"""


STAGED_SYSTEM = """你负责单只带把空杯的中文仿真操作。输入为本轮原话、上轮状态、相机观测和各任务独立物理预演。
只输出一行四个字段，以半角竖线分隔。不得给关节控制量或发出执行确认。
一、搬杯（含拿起）、补充、取消、未知、冲突。唯一杯子可由它、他、这个或省略主语指代。不把其他物品当成杯子。
二、拿起（提起后停住，任务完整，不需要目的地）、托盘（用户明确要求放到盘内）、未提（沿用）、撤回。
“只拿起来”“端着别放下”“先举起来”等选拿起。禁止擅自加上放到托盘。只说挪一下或没说明去哪里时追问。
三、杯把（只许夹把或禁碰杯身）、杯身（只许夹身或给人留把手）、未提（沿用）、不限（明确解除）。
四、杯身（建议夹身）、杯把（建议夹把）、受阻、追问、停止。按合并后的任务读取对应 previews，只能选 passed 为 true 且不违背限制的抓法。
没有符合条件的可行抓法就是受阻，取消为停止。未知、冲突、缺任务、要求未支持的动作或指定未支持的高度距离则追问，不能把复合要求偷偷截短。"""

HELD_SYSTEM = """唯一杯子已经在夹爪中，仿真暂停。只输出以下一个词，无解释：
移动（明确指定一个方向和一个距离，继续夹持），放回（明确放回原处并松爪），托盘（明确放进托盘），取消（取消待执行动作，仍然持杯），追问。
禁止把裸“放下”、换抓、仅询问、含糊距离、矛盾、同时多个动作或其他未支持要求推测为动作。不输出坐标、控制量或确认。"""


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


def astra_model(*, tray=False):
    return astra_inference(TRAY_SYSTEM if tray else SYSTEM)


@contextmanager
def astra_inference(system):
    """Use a fixed system instruction for the lifetime of a text-only session."""
    host = os.environ.get("AZURE_OPENAI_HOST", "")
    if not re.fullmatch(r"[a-z0-9-]+\.openai\.azure\.com", host):
        raise ValueError("请设置 AZURE_OPENAI_HOST，仅填写 Azure OpenAI 主机名。")
    auth = subprocess.run(["az.cmd" if os.name == "nt" else "az", "account", "get-access-token",
                           "--resource", "https://cognitiveservices.azure.com", "--query", "accessToken",
                           "--output", "tsv", "--only-show-errors"], capture_output=True, timeout=30)
    if auth.returncode or not auth.stdout.strip():
        raise RuntimeError("请检查 Azure CLI 登录状态和资源访问权限。")
    token = auth.stdout.decode("ascii").strip()

    def infer(text, context):
        payload = json.dumps(dict(instruction=text, **context), ensure_ascii=False, allow_nan=False)
        return request(host, token, [{"role": "system", "content": system}, {"role": "user", "content": payload}])

    yield MODEL, infer
