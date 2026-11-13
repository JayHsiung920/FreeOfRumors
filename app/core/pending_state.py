import time

# 保險用的過期時間：遠大於目前最慢案例（影片約 75 秒處理完），避免 worker.py 萬一沒有
# 正常清除（例如 Cloud Run instance 被中斷、程式意外崩潰）時，使用者永遠卡在「查核中」
# 狀態送不出下一次請求。跟 rate limiting 一樣是記憶體內狀態，僅限單一 Cloud Run instance
# 準確；多 instance 時同一人的請求剛好分散到不同 instance 仍可能同時放行，屬已知限制
# （跟 rate limiting 相同的取捨，展覽規模小、流量低，可接受）。
_PENDING_TIMEOUT_SECONDS = 300
_pending_since: dict[str, float] = {}


def try_mark_pending(user_id: str) -> bool:
    """回傳 True 表示成功標記為處理中（可以送出這次查核）；
    False 表示這個人已經有一則查核在處理中，不應該再送出新的一次。
    """
    now = time.monotonic()
    started = _pending_since.get(user_id)
    if started is not None and now - started < _PENDING_TIMEOUT_SECONDS:
        return False
    _pending_since[user_id] = now
    return True


def clear_pending(user_id: str) -> None:
    """查核處理完成（不論成功或失敗）、或確定不會派發任務時呼叫，讓這個人可以送下一次。"""
    _pending_since.pop(user_id, None)
