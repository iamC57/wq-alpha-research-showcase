import os
import time
from typing import Dict, List, Tuple

from tqdm import tqdm

from .alpha import Alpha, AlphaStage


class AlphaList:
    def __init__(self, alphas: List[Alpha], names: List[str]):
        self._alphas = alphas
        self._names = [alpha.filename for alpha in alphas]

    @staticmethod
    def check_alpha_stage(filename: str) -> AlphaStage:
        for stage in (AlphaStage.PENDING, AlphaStage.COMPLETE, AlphaStage.ERROR):
            if os.path.exists(os.path.join(stage.value, filename)):
                return stage
        return AlphaStage.NONE

    def update_and_check_status(self) -> Tuple[int, int, int, int]:
        counts = {AlphaStage.NONE: 0, AlphaStage.PENDING: 0, AlphaStage.COMPLETE: 0, AlphaStage.ERROR: 0}
        for i, alpha in enumerate(self._alphas):
            actual_stage = self.check_alpha_stage(alpha.filename)
            if actual_stage != AlphaStage.NONE and actual_stage != alpha.stage:
                filepath = os.path.join(actual_stage.value, alpha.filename)
                self._alphas[i] = Alpha.load(filepath)
            counts[actual_stage] += 1
        return (
            counts[AlphaStage.NONE],
            counts[AlphaStage.PENDING],
            counts[AlphaStage.COMPLETE],
            counts[AlphaStage.ERROR],
        )

    def sim_and_wait(self, on_stall=None, stall_threshold: float = 900):
        """on_stall(elapsed_seconds) 在連續 stall_threshold 秒(預設15分鐘)都沒有新的
        complete/error 出現時觸發一次(不會每秒重複觸發)。2026-08-24加:今天好幾次GLB壅塞或
        session壞掉導致process卡住不動但沒有崩潰,原本的Telegram通知(只在跑完或丟例外時發)
        完全不會觸發,使用者只能自己盯著terminal才知道卡住了。"""
        for alpha in self._alphas:
            if self.check_alpha_stage(alpha.filename) == AlphaStage.NONE:
                alpha.dump()

        total = len(self._alphas)
        done = 0
        last_progress_at = time.time()
        stall_notified = False
        with tqdm(total=total) as pbar:
            while True:
                _, _, complete_c, error_c = self.update_and_check_status()
                new_done = complete_c + error_c
                if new_done > done:
                    pbar.update(new_done - done)
                    done = new_done
                    last_progress_at = time.time()
                    stall_notified = False
                elif not stall_notified and on_stall is not None:
                    elapsed = time.time() - last_progress_at
                    if elapsed >= stall_threshold:
                        on_stall(elapsed)
                        stall_notified = True
                if done >= total:
                    break
                time.sleep(1)

    def get_alphas(self) -> Dict[str, Alpha]:
        self.update_and_check_status()
        return dict(zip(self._names, self._alphas))
