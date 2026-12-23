import hashlib
import json
import os
import pickle
import random
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests
from requests.auth import HTTPBasicAuth

from .alpha import Alpha, AlphaStage
from .paths import PROJECT_ROOT, SESSION_CACHE_PATH

BRAIN_API_URL = "https://api.worldquantbrain.com"

_SESSION_CACHE = str(SESSION_CACHE_PATH)
# DB/session_cache.pkl, a sibling of DB/AlphaDB (not inside it): driver scripts wipe
# DB_PATH at the start of every run to avoid stale-alpha reuse, and that must not force
# a re-login too.
SIM_LIMIT = 3
MULTI_SIM_SIZE = 10  # BRAIN's multi-simulation endpoint accepts arrays of length 2..10
# SIM_LIMIT * MULTI_SIM_SIZE = 30 concurrent alphas at once. Keep this below the account's
# concurrency limit, which can differ by region.


def _load_credentials() -> Tuple[str, str]:
    env_user = os.getenv("WQ_BRAIN_USERNAME")
    env_password = os.getenv("WQ_BRAIN_PASSWORD")
    if env_user and env_password:
        return env_user, env_password
    cred_path = PROJECT_ROOT / "credential.txt"
    if cred_path.exists():
        username, password = json.loads(cred_path.read_text(encoding="utf-8"))
        return str(username), str(password)
    raise FileNotFoundError(
        "BRAIN credentials not found. Set WQ_BRAIN_USERNAME/WQ_BRAIN_PASSWORD "
        'or create an untracked credential.txt with ["your_username", "your_password"].'
    )


class BrainSession:
    def __init__(self, force_relogin: bool = False):
        self.login(force_relogin=force_relogin)

    def login(self, force_relogin: bool = False):
        # No time-based expiry check here on purpose: we used to guess the platform's session
        # lifetime (previously a hardcoded 4-hour TIMEOUT) and re-login proactively once that
        # guess elapsed. That number is BRAIN's to change, not ours to keep re-tuning every
        # time their policy shifts. Instead we just try the cached session; _request() below
        # already re-logs-in reactively the moment BRAIN itself says 401. The platform's own
        # response is the only authority on whether a session is still good.
        if not force_relogin and os.path.exists(_SESSION_CACHE):
            with open(_SESSION_CACHE, "rb") as f:
                self._sess = pickle.load(f)
            return

        self._sess = requests.Session()
        self._sess.auth = HTTPBasicAuth(*_load_credentials())
        resp = self._sess.post(f"{BRAIN_API_URL}/authentication")
        if resp.status_code == 401 and resp.headers.get("WWW-Authenticate") == "persona":
            # Biometric step-up required. The inquiry is tied to this session's cookies,
            # so we must confirm on the SAME session (POST to the same Location URL) instead
            # of restarting login from scratch, or the inquiry never resolves.
            verify_url = urljoin(resp.url, resp.headers["Location"])
            print(f"Complete biometrics at: {verify_url}")
            input("Press Enter when done...")
            confirm = self._sess.post(verify_url)
            if confirm.status_code not in (200, 201):
                raise Exception(f"Biometric confirmation failed: {confirm.status_code} {confirm.text[:200]}")
        elif resp.status_code not in (200, 201):
            raise Exception(f"BRAIN authentication failed: {resp.status_code} {resp.text[:200]}")

        os.makedirs(os.path.dirname(_SESSION_CACHE), exist_ok=True)
        with open(_SESSION_CACHE, "wb") as f:
            pickle.dump(self._sess, f)

    @property
    def cache_account(self):
        """Partition simulation IDs by the actual session, including cached sessions."""
        username = getattr(self._sess.auth, "username", None)
        if not username:
            return None
        return hashlib.sha256(str(username).encode()).hexdigest()

    def _call(self, method_name: str, url: str, conn_retries: int = 8, **kwargs) -> requests.Response:
        # 連線層級的例外(RemoteDisconnected、Timeout等)發生在拿到status code之前,
        # 跟 429/401 是不同層次的問題,之前完全沒重試,一次網路瞬斷就直接判失敗。
        for attempt in range(conn_retries):
            try:
                return getattr(self._sess, method_name)(url, **kwargs)
            except requests.exceptions.RequestException as e:
                if attempt == conn_retries - 1:
                    raise
                # 2026-12-18 Claude:DNS 斷線常持續好幾分鐘,原本 3 次共 9 秒不夠,
                # 兩輪 live run 都因此中斷。改成 8 次指數退避(3,6,12,...,上限 60 秒,共約 3.5 分鐘)。
                wait = min(60, 3 * 2 ** attempt)
                print(f"    [連線例外] {method_name.upper()} {url} -> {e}; 等待 {wait}s 後重試...")
                time.sleep(wait)

    def _request(self, method_name: str, url: str, retries: int = 5, **kwargs) -> requests.Response:
        resp = self._call(method_name, url, **kwargs)
        # 2026-08-24 加:之前401只給「重登入+重打一次」這一次機會,跟429/502/503/504共用的
        # 重試迴圈完全分開。實測過重登入後那一次retry還是照樣401(BRAIN那端暫時性的認證狀況,
        # 不一定是帳號真的有問題),當場直接放棄丟例外,把跑了快1小時的live run整個砍掉。
        # 現在401也併進同一套迴圈,一樣有到 retries 次的機會,每次都重登入再重試。
        for attempt in range(retries):
            if resp.status_code == 401:
                self.login(force_relogin=True)
            elif resp.status_code not in (429, 502, 503, 504):
                break
            else:
                wait = int(resp.headers.get("Retry-After", 5 * (attempt + 1)))
                time.sleep(wait)
            resp = self._call(method_name, url, **kwargs)
        if resp.status_code in (200, 201, 204):
            return resp
        raise Exception(f"{method_name.upper()} {url} failed: {resp.status_code} {resp.text[:300]}")

    def get(self, url: str, **kwargs) -> requests.Response:
        return self._request("get", url, **kwargs)

    def post(self, url: str, **kwargs) -> requests.Response:
        return self._request("post", url, **kwargs)

    def patch(self, url: str, **kwargs) -> requests.Response:
        return self._request("patch", url, **kwargs)

    def delete(self, url: str, **kwargs) -> requests.Response:
        return self._request("delete", url, **kwargs)


class Worker:
    def __init__(self, multi_simulation: bool = True):
        self.sess = BrainSession()
        self.multi_simulation = multi_simulation
        self._last_error = ""

    def _mark_error(self, alpha: Alpha):
        # 之前這裡只呼叫 update_stage(ERROR),完全不記錄原因,錯誤檔案的 result 永遠是空的 {},
        # 事後完全查不出來為什麼失敗。現在把 _last_error(在 _post_payload/_get_status 等裡設定)
        # 存進去,診斷失敗原因才有依據。
        alpha._json["result"] = {"error": self._last_error or "unknown"}
        alpha.update_stage(AlphaStage.ERROR)

    @staticmethod
    def _safe_load(filepath: str):
        # 2026-08-23 加:實測發現這個 thread 讀 pending/ 裡的檔案時,檔案有機率已經不在了
        # (FileNotFoundError,把整條背景 thread 直接崩潰,主 thread 完全不知道、無限空等下去)。
        # 不管確切的競態成因是什麼,「檔案讀不到」都不該讓整個 worker thread 掛掉——
        # 當作已經被別的地方處理掉,跳過繼續,才不會一次偶發的檔案系統時序問題癱瘓整個搜尋。
        try:
            return Alpha.load(filepath)
        except FileNotFoundError:
            print(f"    [警告] {filepath} 讀取時已經不存在,跳過(可能已被其他地方處理)")
            return None

    @staticmethod
    def get_pending_filepaths(running_filepaths: List[str]) -> List[str]:
        pending_dir = AlphaStage.PENDING.value
        result = []
        for fname in os.listdir(pending_dir):
            if not fname.endswith(".json") or fname.startswith("tmp"):
                continue
            fp = os.path.join(pending_dir, fname)
            if fp not in running_filepaths:
                result.append(fp)
        return result

    def _post_payload(self, alpha: Alpha) -> Tuple[bool, str]:
        try:
            resp = self.sess.post(f"{BRAIN_API_URL}/simulations", json=alpha.payload)
        except Exception as e:
            self._last_error = f"post_payload exception: {e}"
            return False, ""
        if resp.status_code in (200, 201) and "Location" in resp.headers:
            return True, resp.headers["Location"]
        self._last_error = f"post_payload status={resp.status_code} body={resp.text[:300]}"
        return False, ""

    def _post_multi_payload(self, alphas: List[Alpha]) -> Tuple[bool, str]:
        try:
            resp = self.sess.post(f"{BRAIN_API_URL}/simulations", json=[a.payload for a in alphas])
        except Exception as e:
            self._last_error = f"post_multi_payload exception: {e}"
            return False, ""
        if resp.status_code in (200, 201) and "Location" in resp.headers:
            return True, resp.headers["Location"]
        self._last_error = f"post_multi_payload status={resp.status_code} body={resp.text[:300]}"
        return False, ""

    def _get_status(self, location_url: str) -> Tuple[bool, str, str]:
        try:
            resp = self.sess.get(location_url)
        except Exception as e:
            self._last_error = f"get_status exception: {e}"
            return False, "0", ""
        if resp.status_code not in (200, 201):
            self._last_error = f"get_status status={resp.status_code} body={resp.text[:300]}"
            return False, "0", ""
        retry_after = resp.headers.get("Retry-After", "0")
        data = resp.json() if resp.text.strip() else {}
        if retry_after == "0":
            if "alpha" not in data:
                self._last_error = f"get_status: no 'alpha' key in response: {json.dumps(data)[:300]}"
                return False, "0", ""
            return True, "0", data["alpha"]
        return True, retry_after, ""

    def _get_multi_status(self, location_url: str) -> Tuple[bool, str, List[str]]:
        try:
            resp = self.sess.get(location_url)
        except Exception as e:
            self._last_error = f"get_multi_status exception: {e}"
            return False, "0", []
        if resp.status_code not in (200, 201):
            self._last_error = f"get_multi_status status={resp.status_code} body={resp.text[:300]}"
            return False, "0", []
        retry_after = resp.headers.get("Retry-After", "0")
        data = resp.json() if resp.text.strip() else {}
        if retry_after == "0":
            if "children" not in data:
                self._last_error = f"get_multi_status: no 'children' key in response: {json.dumps(data)[:300]}"
                return False, "0", []
            return True, "0", data["children"]
        return True, retry_after, []

    def _get_result(self, alpha_id: str) -> dict:
        return self.sess.get(f"{BRAIN_API_URL}/alphas/{alpha_id}").json()

    def run(self):
        running_simulations: Dict[str, List[str]] = {}
        try:
            while True:
                # ---- fill up to SIM_LIMIT concurrent (multi-)simulations ----
                while len(running_simulations) < SIM_LIMIT:
                    running_filepaths = [fp for fps in running_simulations.values() for fp in fps]
                    pending = self.get_pending_filepaths(running_filepaths)
                    if not pending:
                        break

                    if not self.multi_simulation:
                        filepath = pending[0]
                        alpha = self._safe_load(filepath)
                        if alpha is None:
                            continue  # 已經消失,下一輪 get_pending_filepaths 自然就不會再看到它
                        ok, location = self._post_payload(alpha)
                        if ok:
                            running_simulations[location] = [filepath]
                        else:
                            self._mark_error(alpha)
                    else:
                        batch_filepaths = pending[:MULTI_SIM_SIZE]
                        loaded = [(fp, self._safe_load(fp)) for fp in batch_filepaths]
                        valid_filepaths = [fp for fp, a in loaded if a is not None]
                        alphas = [a for _, a in loaded if a is not None]
                        if len(alphas) >= 2:
                            ok, location = self._post_multi_payload(alphas)
                            if ok:
                                running_simulations[location] = valid_filepaths
                            else:
                                for a in alphas:
                                    self._mark_error(a)
                        elif len(alphas) == 1:
                            alpha = alphas[0]
                            ok, location = self._post_payload(alpha)
                            if ok:
                                running_simulations[location] = valid_filepaths
                            else:
                                self._mark_error(alpha)
                        # len(alphas) == 0: 整批都消失了,這輪什麼都不用做,回到while外層重新掃描
                    time.sleep(1)

                # ---- poll running (multi-)simulations ----
                for location_url, filepaths in list(running_simulations.items()):
                    if len(filepaths) == 1:
                        ok, retry_after, alpha_id = self._get_status(location_url)
                        if not ok:
                            alpha = self._safe_load(filepaths[0])
                            if alpha is not None:
                                self._mark_error(alpha)
                            del running_simulations[location_url]
                            break
                        if retry_after == "0":
                            alpha = self._safe_load(filepaths[0])
                            if alpha is not None:
                                alpha._json["result"] = self._get_result(alpha_id)
                                alpha.update_stage(AlphaStage.COMPLETE)
                            del running_simulations[location_url]
                            break
                        time.sleep(float(retry_after))
                    else:
                        ok, retry_after, children = self._get_multi_status(location_url)
                        if not ok:
                            for fp in filepaths:
                                alpha = self._safe_load(fp)
                                if alpha is not None:
                                    self._mark_error(alpha)
                            del running_simulations[location_url]
                            break
                        if retry_after == "0":
                            for child_id, filepath in zip(children, filepaths):
                                c_ok, _, alpha_id = self._get_status(f"{BRAIN_API_URL}/simulations/{child_id}")
                                alpha = self._safe_load(filepath)
                                if alpha is None:
                                    continue  # 這顆已經消失,不影響批次裡其他還在的alpha
                                if not c_ok:
                                    self._mark_error(alpha)
                                else:
                                    alpha._json["result"] = self._get_result(alpha_id)
                                    alpha.update_stage(AlphaStage.COMPLETE)
                            del running_simulations[location_url]
                            break
                        time.sleep(float(retry_after))

                if not running_simulations:
                    time.sleep(5)
        finally:
            for location_url in list(running_simulations.keys()):
                try:
                    self.sess.delete(location_url)
                except Exception:
                    pass


class FakeWorker(Worker):
    """No-network stand-in for Worker; lets AlphaList/GeneticAlgorithmProcess be
    exercised end-to-end (including file staging) without spending BRAIN quota."""

    def __init__(self, multi_simulation: bool = True):
        self.sess = requests.Session()
        self.multi_simulation = multi_simulation
        self._counter = 0

    def _post_payload(self, alpha: Alpha) -> Tuple[bool, str]:
        # Real BRAIN gives every submission its own Location URL; a constant URL here
        # would make concurrent (multi-)simulation batches collide and overwrite each
        # other's entry in Worker.run()'s running_simulations dict.
        self._counter += 1
        return True, f"https://fake.url/{self._counter}"

    def _post_multi_payload(self, alphas: List[Alpha]) -> Tuple[bool, str]:
        self._counter += 1
        return True, f"https://fake.url/multi/{self._counter}"

    def _get_status(self, location_url: str) -> Tuple[bool, str, str]:
        return True, "0", "fake_id"

    def _get_multi_status(self, location_url: str) -> Tuple[bool, str, List[str]]:
        return True, "0", ["fake_id"] * MULTI_SIM_SIZE

    def _get_result(self, alpha_id: str) -> dict:
        return {
            "is": {
                "sharpe": random.uniform(-0.6, 2.4),
                "turnover": random.uniform(0, 1),
                "fitness": 0,
                "returns": 0,
                "drawdown": 0,
                "margin": 0,
                "longCount": 0,
                "shortCount": 0,
            },
            "startDate": "2012-07-15",
        }


def run_worker_in_background(worker, on_crash: Optional[Callable[[Exception], None]] = None) -> threading.Thread:
    """啟動背景 worker 執行緒,而且不讓它「靜默死掉」——實測過的真實案例:worker.run()
    裡一個沒接住的例外會讓整條 thread 直接消失,Python 的執行緒例外不會傳回主執行緒,
    主執行緒(比如 AlphaList.sim_and_wait() 的 while True 輪詢)完全不知道、永遠空等下去,
    使用者只會看到 process 卡住,連個錯誤訊息都不會有。

    這裡包一層:worker 掛了就呼叫 on_crash(通常是 send_telegram)通知,然後直接
    os._exit(1) 讓整個 process 硬停——而不是留一個主執行緒卡死的殭屍 process。
    """
    def _run():
        try:
            worker.run()
        except Exception as e:
            print(f"\n[worker thread 掛了] {e}")
            if on_crash is not None:
                try:
                    on_crash(e)
                except Exception:
                    pass  # 連通知都失敗也不該再拋例外,還是要往下 os._exit
            os._exit(1)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread
