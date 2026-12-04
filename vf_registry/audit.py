"""
vf_registry/audit.py - 白盒审计日志模块
结构化追加 JSONL 审计日志，记录资产创建、注册、CLI 调用的全流程元数据与哈希
"""

from datetime import datetime
import json
import os
from typing import Any, Dict, Optional


class AuditLogger:
    """结构化审计日志追加记录器"""

    def __init__(self, log_path: str = "registry/audit.jsonl"):
        self.log_path = os.path.abspath(log_path)
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def log_event(
        self,
        action: str,
        voice_id: str,
        version: int = 1,
        operator: str = "system",
        command_line: Optional[str] = None,
        input_sha256: Optional[str] = None,
        output_sha256: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        """记录单次结构化审计事件并落盘"""
        event = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "voice_id": voice_id,
            "version": version,
            "operator": operator,
            "command_line": command_line,
            "input_sha256": input_sha256,
            "output_sha256": output_sha256,
            "details": details or {},
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def query_events_for_voice(self, voice_id: str) -> list:
        """检索特定 voice_id 的所有历史审计记录"""
        if not os.path.exists(self.log_path):
            return []
        matched = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                    if ev.get("voice_id") == voice_id:
                        matched.append(ev)
                except Exception:
                    continue
        return matched
