# 台州话 AI 助手的单用户服务

本服务在一个 CPU 实例上运行 Qwen3-1.7B。手机本地完成吴语识别和语音朗读。外部接口仅接受文字消息，语音无需上传。服务处理当前问题和客户端带来的近期对话，不把聊天写入文件。托管平台可能保留网络和运行日志。

## 在 Altare 部署

1. 选择「模板」中的公共仓库入口，使用项目的 main 分支和根目录。使用一个 Python 3.12 或 3.13 实例，Linux x86-64，glibc 2.34+，需要 libgomp、libstdc++ 和 OpenSSL 3。
2. 安装命令为 `python -m pip install -r requirements.txt`。启动命令见 Procfile。实例只开一个 worker，健康路径填 `/health`。请勿将内部推理端口暴露到公网。
3. 在本地生成高强度随机手机访问码。设置应用变量 `PHONE_TOKEN_SHA256` 为访问码原文 UTF-8 字节的 SHA-256 十六进制摘要。原文只交给获准使用的手机，绝不写进仓库。未设置时禁止聊天。更换摘要并重启可停用旧码。
4. 首次启动从官方 [llama.cpp 发行页](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) 及 [Unsloth 的 Qwen3-1.7B 量化仓库](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) 获取固定版本，核对 SHA-256 后运行。模型约 1.11 GB，下载和加载期间健康接口仍可访问。可用 `MODEL_CACHE` 指定可写的缓存目录。实例需要允许 HTTPS 出站。
5. `GET /health` 返回进程状态。只有 `ready` 为真、`GET /ready` 携带手机凭证返回 200，且实际聊天成功，才算部署完成。部署或重启后请复查。不要用定时请求维持运行。

## 手机协议

- 只用自己控制的 HTTPS 域名，`Authorization: Bearer <手机访问码>`。
- `POST /v1/chat/completions` 接受 `{"model":"qwen3-1.7b","stream":false,"messages":[{"role":"user","content":"你好"}]}`。回答从 `choices[0].message.content` 读取。
- 单并发，单推理线程，每分钟最多 12 次生成，每次最多 96 个生成词元。401 表示访问码不匹配，429 表示忙，503 表示正在启动或缺少配置，502 或 504 表示推理失败或超时。
- 使用单个实例的自托管模型，无需外部大模型 API Key。托管资源、可用性和费用按所选平台账户为准。代码不包含模型权重，也不自动购买资源。
