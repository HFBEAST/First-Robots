"""Sign in to Azure in the browser, and only when it is needed. Double-click research/sign-in.cmd, or start a page: both come here.

Why it has to be done again and again: the organisation that owns the account ends every sign-in after 12 hours. Windows writes it down in its
log Microsoft-Windows-AAD/Operational: AADSTS70043, "sign-in frequency checks by conditional access", maximum lifetime 43200 (seconds).
The time counts from the last sign-in by a person (Microsoft Learn, Conditional Access session lifetime), so a program that keeps renewing
its token does not make it longer, and nothing here tries to. Only the organisation can change it, or give the program an identity of its own.

Why in the browser: `az login` opens a dialog of Windows (Web Account Manager). It went on using one stored sign-in of 16 December 2026: all
50 refusals up to 1 January 2027 name that same day. So every `az login` there gave a pass for about an hour and no new 12 hours. Once its
window did not come up at all for ten minutes. A sign-in in the browser is a new one. It is Microsoft's own fallback, asked for here by an
environment variable; no setting of the computer is changed. Fetching a token must go the same way: seen on 1 January 2027, after a sign-in in
the browser az still asked the Windows account first and was refused, and let in at once with the variable set. So whoever imports this
module, and everything it starts, leaves Windows out. Elsewhere set the same variable, or once `az config set core.enable_broker_on_windows=false`.
Nothing of the account is printed or kept. Standard library only.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess
import sys
import tempfile

LOOK_UP, ASK = "", "https://cognitiveservices.azure.com"      # finding the deployment, the place az asks by itself; talking to it
os.environ.update(AZURE_CORE_ENABLE_BROKER_ON_WINDOWS="false", AZURE_CORE_LOGIN_EXPERIENCE_V2="off")      # the browser, and no question which subscription
WAIT_S = 240
WHY = {"AADSTS70043": "登录已满 12 小时，到期了", "AADSTS50076": "还需要手机验证", "AADSTS50079": "还需要手机验证", "AADSTS53003": "被组织的规定拦下了，要问管理员"}


def az(*args, limit=60):
    """(went well, code of the refusal). No pipes: when az.cmd is stopped its child would hold them open and nobody would ever return."""
    with tempfile.TemporaryFile() as told:
        p = subprocess.Popen(["az.cmd" if os.name == "nt" else "az", *args, "--only-show-errors", "--output", "none"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=told)
        try:
            good = p.wait(limit) == 0
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            p.kill()
            return False, "timeout"
        told.seek(0)
        code = re.search(r"AADSTS\d+", told.read().decode("utf-8", "replace"))
        return good, code.group() if code else ""


def missing():
    """The two places that do not let us in at the moment. """
    look = lambda r: az("account", "get-access-token", *(("--resource", r) if r else ()))[0]
    with ThreadPoolExecutor(2) as pool:
        return [r for r, good in zip((LOOK_UP, ASK), pool.map(look, (LOOK_UP, ASK))) if not good]


def sign_in(say=print):
    """True when signed in. Opens the browser at most twice: some organisations want a second proof for the model itself."""
    if not missing():
        say("Azure 已经登录，不用再登。")
        return True
    say("Azure 登录到期了。浏览器会打开登录页，请在那里选账号登录，4 分钟内有效。")
    good, code = az("login", limit=WAIT_S)
    left = missing() if good else []
    if ASK in left:
        say("还差一步，请在浏览器里再确认一次。")
        good, code = az("login", "--scope", ASK + "/.default", limit=WAIT_S)
        left = missing() if good else []
    good = good and not left
    say("登录好了，12 小时内不用再登。" if good else "没有登录成功：" + ("等了 4 分钟没有完成。" if code == "timeout" else WHY.get(code, "原因不明 " + code).strip() + "。"))
    return good


if __name__ == "__main__":
    sys.exit(0 if sign_in() else 1)
