"""
vf_service/run.py - FastAPI + Gradio 统一服务入口
由 FastAPI 挂载 Gradio 交互式工作台，共享单 GPU 显存互斥锁，暴露全部 REST API 与 Web UI。
"""

import os
import sys
import uvicorn
import gradio as gr

# 将工程根目录添加到 sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from vf_service.api import app
from vf_service.config import get_server_host, get_server_port
from vf_service.workbench import WORKBENCH_CSS, build_workbench


def main():
    host = get_server_host()
    port = get_server_port()
    print("==================================================")
    print(" 启动 VisuForge Voice Fusion Lab 服务与工作台")
    print(f" 监听地址: http://{host}:{port}")
    print(f" API 文档: http://127.0.0.1:{port}/docs")
    print("==================================================")

    demo = build_workbench()
    # 将 Gradio 挂载到 FastAPI app 的根路径（显式传入 WORKBENCH_CSS 防止明暗主题样式竞态）
    try:
        app_with_gradio = gr.mount_gradio_app(app, demo, path="/", css=WORKBENCH_CSS)
    except TypeError:
        app_with_gradio = gr.mount_gradio_app(app, demo, path="/")

    uvicorn.run(app_with_gradio, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
