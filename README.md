# 台州话 AI 助手的单用户服务

本服务在一个 CPU 实例上运行 Qwen3-1.7B。手机本地完成吴语识别和语音朗读。手机聊天接口仅接受文字消息，语音无需上传。服务处理当前问题和客户端带来的近期对话，不把聊天写入文件。托管平台可能保留网络和运行日志。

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

## 云端学习

学习服务只处理已登记并获许可的公开媒体，不接收手机录音。采集、转写、人工校对和模型发布分开进行。自动转写不会自动训练模型，也不会替换手机上的识别器。

### 部署到现有聊天实例

使用同一域名和一个 worker，Python 3.12。安装 requirements.txt 即包含学习依赖。保留现有 PHONE_TOKEN_SHA256。管理码需独立随机生成，原文只在本地私密保存，服务端只设其 SHA-256 摘要。管理摘要缺失或与手机摘要相同会禁用所有管理接口。

| 变量 | 配置 |
| --- | --- |
| LEARNING_ADMIN_TOKEN_SHA256 | 64 位十六进制摘要，禁止填原文 |
| LEARNING_WENLING | 设为 1 启用温岭语料，每次至多新增 12 条 |
| LEARNING_FETCH_ASR | 设为 1 从 [sherpa-onnx 官方吴语模型](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/wenet/index.html) 下载固定版，校验压缩包、模型和词表 |
| LEARNING_ASR_MODEL_DIR | 禁用自动下载时提供，含 model.int8.onnx 和 tokens.txt |
| LEARNING_DATA_DIR | SQLite、录音和模型的可写目录。Altare 默认使用用户主目录下的 .taizhou-learning。应使用持久存储并另做备份，部署切换前后核对数据 |
| LEARNING_COLLECT_INTERVAL_SECONDS | 默认 86400，最短 3600。保留批次记录后重启会等到下次到期。预览环境不启用后台采集 |
| LEARNING_ONLY | 仅在独立运行学习服务时设为 1。与聊天共用实例时保持未设置 |
| LEARNING_AUTO_TRAIN | 设为 1 后，每次采集批次结束会检查训练门槛并尝试生成候选。默认关闭 |
| LEARNING_TRAIN_COMMAND | 受控训练器命令模板，必须包含 `{manifest}`、`{output}`、`{version}` 三个占位符。命令以无 shell 子进程运行 |
| LEARNING_TRAIN_MIN_CLIPS | 默认 50。只有人工 accepted 且来源有许可的录音才计入 |
| LEARNING_TRAIN_MIN_SECONDS | 默认 300。人工 accepted 录音累计时长门槛 |
| LEARNING_TRAIN_TIMEOUT_SECONDS | 默认 7200，最长 21600。训练超时会标记失败，不产生候选 |

当前仓库内置的 `train_wenet_candidate.py` 是受控的 CTC 输出层校准器。它读取训练清单中的已接受文本，更新兼容 ONNX 图的最终 CTC bias，并把样本摘要写入模型元数据。编码器、词表和手机验签格式保持不变。它需要 `onnx` 依赖，产物仍必须经过可信机器的固定样本回归、私钥签名和手机端完整性检查。原始 WenetSpeech-Wu PyTorch checkpoint 不在服务端，因此本工具不执行完整声学网络微调。

内置来源为 [温岭田野录音](https://zenodo.org/records/21759387)，Karl Brugmannn，CC BY 4.0。按范围读取已核对的 WAV，转为 16 kHz 单声道 PCM 并切段。文件名只用作待核对的提示。其他来源需先经管理员登记许可和地区，将确切的 HTTPS 域名加入 LEARNING_ALLOWED_HOSTS。LEARNING_SOURCE_URLS 仅接受登记过的直链，两者用逗号分隔。禁止填写含凭证的地址。拒绝重定向、播放列表及未允许的域名。

### 接口和验收

管理接口统一使用 X-Learning-Admin 请求头，禁止在 URL 中传码。所有路径均相对 /v1/learning。

- GET /status 查看音频数、时长、状态分布、忙闲、最近批次错误及当前提交。手动 POST /run 会真实采集下一批。若正在处理则返回 409。
- POST /sources 登记 url、title、region、license。POST /collect 接受 url。POST /transcribe 接受 1 到 100 的 limit。已处理项不会再次入队。
- GET /clips 可按 status、limit 筛选，before 填上一页最后一条 id。GET /clips/{id}/audio 读取校验通过的片段。POST /clips/{id}/label 提交 status 和 text。只有人工听校后才可标 accepted，尚未确认的保留 review 或 candidate。文本分数仅供筛选。
- GET /training 查看人工训练集门槛和最近作业。POST /train 可手动启动受门槛保护的训练。训练器只接收人工 accepted、已核验完整性且有许可来源的 WAV 与文本，产物只进入 candidate，不会直接上线。训练命令不能读取服务令牌。
- 管理员可用 GET /models/{version}/candidate 取回候选做离线评测。手机凭证只能访问已批准的 `/v1/models/latest`，无法读取 candidate。
- POST /models/{version}/artifact 以请求体传 ONNX 文件。POST /models/{version}/approve 需要通过离线评测并提供匹配的签名，单个 passed 标志无效。版本须严格递增，已提交的版本不可覆盖。私钥只在离线评测机保管。
- 自动评测和签名由受信任的离线流水线运行。它把 candidate 送入 `voice-android/tests/evaluate_update.py`，只有基线无回归、关键样本通过且签名匹配时，才调用 approve。服务端没有私钥，服务端或训练器异常只会留下 blocked/failed 记录。
- 手机用原配对 Bearer 码查询 GET /v1/models/latest 和 GET /v1/models/{version}/download。没有合格版本时返回 404。0.7.0 候选客户端支持同源获取、验签及回退，0.6.14 使用内置模型。

上线检查须分别核对健康、配对聊天、管理权限隔离、最近一批 processed 与 errors、音频校验、重启后数据保留。正式服务不上传演练模型。记录最近成功批次和条数，避免把仅能访问健康页误认为学习已生效。

