# ShopMind

**电商多 Agent 智能客服系统**

面向电商咨询与售后场景，结合三路意图识别、主辅 Agent 编排、混合检索、动态 Skills 和跨会话记忆，为订单、物流、退款账单、账户及技术问题提供咨询与处理指引。配套 Vue 工作台，可查看对话、知识库、评测结果和运行状态。

![ShopMind 对话工作台](docs/images/workspace.png)

## 核心能力

| 模块 | 实现 |
| --- | --- |
| 意图识别 | 融合 LLM Few-shot、Embedding 相似度与关键词规则，输出细粒度意图、置信度、实体和紧急程度；支持领域分组、细类细化与失败降级。 |
| 多 Agent 编排 | 根据意图、关键词和实体生成主辅路由决策；同类实例按运行表现选择，跨领域请求并行处理后汇总，支持人工升级与通用兜底。 |
| Agentic RAG | Agent 按需调用知识库工具；章节切分与 Overlap 入库，多角度查询改写、向量与 BM25 并行召回、全局 RRF 融合去重和模型重排。 |
| 三级记忆 | Redis 保存当前会话消息与滚动摘要；ChromaDB 保存结构化用户画像和跨会话业务事件，支持候选提取、旧记忆比较及增量更新。 |
| Skills 与工具 | 从 Markdown/JSON 加载业务规范，按 Agent 类型与消息关键词注入；统一工具白名单、参数校验、超时、缓存、熔断和调用轨迹。 |
| 标准 MCP | 支持 Streamable HTTP、stdio 外部工具接入，并提供本地知识库 MCP 服务端。 |
| 评测与监控 | 意图分类指标、RAG 检索指标、LLM-as-Judge 回复质量评测；采集调用统计，支持阈值告警、异常检测与路由惩罚反馈。 |

## 系统架构

```mermaid
flowchart TD
    UI[Vue 工作台 / API 调用方] --> API[FastAPI /chat]
    API --> READ[读取会话记忆、用户画像、相关业务事件]
    READ --> INTENT[LLM + Embedding + Pattern 意图识别]
    INTENT --> ROUTER[主辅 Agent 路由]
    ROUTER --> AGENT[单 Agent 执行 / 多 Agent 并行协作]
    SKILLS[角色规则 + 动态 Skills] --> AGENT
    AGENT <-->|按需调用| TOOLS[统一工具管理层]
    TOOLS --> RAG[查询改写 → 向量 + BM25 → RRF → 重排]
    TOOLS --> MCP[外部 MCP 工具]
    AGENT --> RESULT[回复 / 协作结果汇总]
    RESULT --> WRITE[写入 Redis 会话消息]
    WRITE --> RETURN[返回回答、路由信息与请求标识]
    WRITE -.后台任务.-> MEMORY[提取候选记忆 → 比较旧记忆 → 校验并写入 ChromaDB]
    MONITOR[Monitor] -.采集统计与反馈惩罚.-> ROUTER
    TOOLS -.调用统计.-> MONITOR
    EVAL[Evaluator] -.执行用例与评估回答.-> AGENT
```

### Agent 分工

| Agent | 职责 |
| --- | --- |
| General | 通用接待、需求澄清、普通咨询与专业 Agent 失败后的兜底。 |
| Technical | 登录认证、错误码、崩溃及网络问题的排查指引。 |
| Billing | 支付、扣款、退款、发票等问题的规则解释与信息核验。 |
| Logistics | 配送延误、丢件、破损、签收异议及地址变更的处理指引。 |
| Escalation | 紧急问题与转人工请求的上下文整理和交接说明。 |

### 检索与记忆

- **检索链路**：保留原始问题，最多生成两个改写；每个查询分别执行向量和 BM25 召回，按 `chunk_id` 去重并进行一次全局 RRF 融合，再重排候选集，默认返回 Top-5。
- **重排输入**：正文优先截取查询中英文数字标识命中位置附近的 200 个字符，未命中则使用正文开头。默认使用专用重排模型，未配置时使用 LLM 重排。
- **工作记忆**：会话消息与摘要保存于 Redis，TTL 为 24 小时；达到压缩阈值后保留最近 5 条消息，其余内容更新为一条滚动摘要。
- **长期记忆**：每个用户维护一份结构化画像，业务事件按用户隔离进行语义检索。后台结合当前问答与最近历史提取候选，比较旧记忆后提出新增、更新、删除或忽略操作；写库前校验用户归属、目标 ID、字段与事件状态。

## 技术栈

| 层级 | 技术 |
| --- | --- |
| 后端 | Python 3.12、FastAPI、Pydantic、异步任务与线程池 |
| 前端 | Vue 3、Vite、CSS 设计变量、SVG 图标 |
| 模型 | Anthropic 兼容聊天接口、在线 Embedding、专用 Rerank |
| 数据 | Redis、ChromaDB、进程内 BM25 索引 |
| 工具与观测 | MCP Python SDK、Prometheus、调用轨迹 |
| 部署 | Docker Compose、Nginx |

## 快速启动

准备 Docker Desktop 或 Docker Engine，以及支持 Compose 的 Docker CLI。构建时需要能够访问镜像仓库、Python/npm 依赖源及 Chroma 默认模型下载地址。

### 1. 配置模型

进入项目根目录，首次运行时复制配置模板：

```shell
cp .env.example .env
```

在 `.env` 填写 `DASHSCOPE_API_KEY`。模板默认使用以下模型，聊天、向量和重排模型需要分别具有调用权限：

| 用途 | 默认模型 |
| --- | --- |
| 对话、查询改写及评测 | `qwen3.7-flash` |
| 意图识别与 RAG 向量 | `qwen3.7-text-embedding-flash` |
| 检索结果重排 | `qwen3.7-text-rerank` |

长期记忆保持使用 Chroma 默认向量模型，与 RAG 知识库的在线向量配置分开。

### 2. 启动服务

```shell
docker compose up -d --build --wait
```

启动后访问：

| 服务 | 地址 |
| --- | --- |
| 前端工作台 | <http://localhost:5173> |
| API 文档 | <http://localhost:8000/docs> |
| 后端健康检查 | <http://localhost:8000/health> |
| Prometheus | <http://localhost:9090> |

首次启动会初始化组件并导入内置电商知识文档。外部 MCP 服务需要网络可达。

### 3. 日常启停

已有本地镜像、代码未变时，可跳过构建和镜像拉取：

```shell
docker compose up -d --no-build --pull never --wait
```

修改代码后重新构建；仅修改 `.env` 时重新创建后端容器：

```shell
docker compose up -d --force-recreate --no-build backend
```

查看日志与停止服务：

```shell
docker compose logs -f backend
docker compose down
```

`down` 保留命名数据卷。默认 Redis 使用本机 `6380`，ChromaDB 使用 `8001`；Compose 内部使用服务名通信，不需要将本地 `.env` 中的地址改成容器地址。

## 配置说明

完整模板见 [`.env.example`](.env.example)。

| 配置 | 用途 |
| --- | --- |
| `DASHSCOPE_API_KEY` | 在线向量与专用重排凭据，默认同时供聊天接口使用。 |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` / `ANTHROPIC_MODEL` | Anthropic 兼容聊天接口的凭据、地址与模型。 |
| `DASHSCOPE_BASE_URL` / `EMBEDDING_MODEL` | 在线向量接口地址与模型名称。 |
| `INTENT_EMBEDDING_PROVIDER` | `dashscope`、`siliconflow`、`local` 或 `auto`；意图向量失败时可退回本地 n-gram。 |
| `RAG_EMBEDDING_PROVIDER` | `dashscope`、`siliconflow`、`chroma` 或 `auto`；知识库使用独立向量空间，避免混用不同模型。 |
| `RERANK_MODEL` / `RERANK_URL` | 专用重排模型与接口地址。 |
| `REDIS_PASSWORD` / `REDIS_URL` | Redis 密码和本地开发连接地址。 |
| `CHROMA_HOST` / `CHROMA_PORT` | 本地开发时的 ChromaDB 地址。 |
| `MCP_EXTERNAL_ENABLED` | 是否加载外部 MCP 服务配置。 |

前端统一请求 `/api`：开发环境由 Vite 代理，容器环境由 Nginx 转发。配置入口为 [`frontend/vite.config.js`](frontend/vite.config.js) 与 [`config/nginx.conf`](config/nginx.conf)。

## 使用方式

### 对话与知识库

在工作台选择用户、发送问题，即可查看回复和本轮路由信息。继续同一段对话时保留会话 ID；选择“新建会话”会清空当前页面记录并创建新的会话上下文。

知识库页面支持文本录入及 TXT、Markdown、JSON 文件上传。JSON 文档使用以下结构，`section` 可省略：

```json
[
  {
    "title": "退款规则",
    "section": "审核与到账",
    "content": "填写实际业务规则正文。"
  }
]
```

知识片段的来源元数据用于展示与排查，不用于意图过滤或召回加权。可通过 `POST /search` 的 `pipeline=vector` 参数体验基础向量检索，默认 `pipeline=hybrid` 使用完整混合检索链路。

### Skills 与 MCP

业务规范位于 [`backend/skills`](backend/skills)，支持目录中的 `SKILL.md` 及 Markdown/JSON 文件。修改运行环境中的文件后，可在 Skills 页面重新加载。使用 Docker 镜像内的文件时，需要先重新构建，将修改带入容器。

外部工具配置见 [`config/mcp_servers.json`](config/mcp_servers.json)。默认接入 Microsoft Learn 文档搜索与抓取，仅向 General、Technical 开放，用于补充技术文档，不提供订单查询、退款执行或物流轨迹接口。

`GET /integrations/mcp` 查看连接状态与工具名称，`POST /integrations/mcp/call` 可独立调试白名单中的工具。本地知识库通过 `/mcp/` 暴露标准 MCP 服务。

### 评测与监控

评测页面接受调用方提供的 JSON 或文件，支持 `intent_cases` 与 `dialog_cases`。以下仅为输入格式示例：

```json
{
  "intent_cases": [
    { "message": "我想申请退款", "expected_intent": "refund" }
  ],
  "dialog_cases": [
    { "question": "退款审核通过后多久到账？" },
    { "turns": ["快递没收到", "显示签收了，但我没有拿到"] }
  ]
}
```

`POST /eval/run` 同步返回报告，空用例返回 422。意图评测计算 Accuracy、每类 Precision/Recall/F1 与 Macro-F1；LLM-as-Judge 从相关性、准确性、完整性和有用性评价回复。仓库不附带历史题集和实验报告。

独立 RAG 评测器通过 `/search` 按 `chunk_id` 匹配相关片段，计算 Hit@K、Recall@K、Precision@K 和 MRR。用例文件通过 `--cases` 指定，输出通过 `--output` 指定，支持 `--pipeline vector` 与 `--pipeline hybrid` 对比。

监控页展示 Agent 的调用次数、成功率、平均耗时与路由状态，工具统计保留在后台监控数据中。同一对象的同一指标只保留一条活跃阈值告警，恢复后解除。调用轨迹通过请求 ID 查询，监控统计与近期轨迹保存在进程内，服务重启后重新累计。

## API 入口

在 API 文档中可直接填写参数并调用；通过前端端口访问时，在以下路径前加 `/api`。

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| POST | `/chat` | 对话；请求体包含 `message`、`user_id`、可选 `conv_id`。 |
| POST | `/search` | 检索；通过查询参数传入 `query`、`top_k`、`pipeline`。 |
| POST | `/knowledge/add` / `/knowledge/upload` | 批量文档或文件导入。 |
| GET | `/knowledge/stats` | 知识片段数量、向量和重排配置。 |
| GET / POST | `/skills` / `/skills/reload` | 查看或重新加载业务规范。 |
| POST | `/eval/run` | 执行调用方提供的评测用例。 |
| GET | `/monitor` / `/metrics` | 监控摘要与 Prometheus 指标。 |
| GET | `/trace/tool/{request_id}` / `/trace/tools` | 单次或近期工具调用轨迹。 |
| GET | `/integrations/embedding` / `/integrations/mcp` | 意图向量及外部工具连接状态。 |

## 项目结构

```text
ShopMind/
├── backend/
│   ├── app/
│   │   ├── api/           # FastAPI 入口
│   │   ├── agents/        # Agent、路由和协作
│   │   ├── core/          # 意图识别、Skills、模型配置
│   │   ├── memory/        # 会话记忆与长期记忆
│   │   ├── tooling/       # 知识库、工具管理与 MCP
│   │   ├── evaluation/    # 意图、对话及检索评测
│   │   └── monitor/       # 统计采集、告警与路由反馈
│   ├── knowledge/         # 电商规则文档
│   ├── skills/            # 业务处理规范
│   └── tests/
├── frontend/              # Vue 工作台
├── config/                # Nginx、Prometheus、MCP 配置
├── docs/images/           # 界面截图
├── docker-compose.yml
└── .env.example
```

## 本地开发与测试

后端使用 Python 3.12，前端使用 Node.js 22。先启动 Redis 和 ChromaDB：

```shell
docker compose up -d redis chromadb
```

在独立终端中启动后端：

```shell
cd backend
python -m venv .venv
```

Windows PowerShell 激活虚拟环境使用 `.\.venv\Scripts\Activate.ps1`；Linux/macOS 使用 `source .venv/bin/activate`。激活后：

```shell
pip install -r requirements-dev.txt
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --reload
```

再在另一个终端启动前端：

```shell
cd frontend
npm ci
npm run dev
```

已运行 Docker 全套服务时，先停止其中的前后端容器，避免与本地开发端口冲突。Chroma 默认记忆向量模型在本地开发时可能需要首次下载。

单元测试与前端构建：

```shell
# 在 backend 目录，激活虚拟环境后执行
python -m pytest -q

# 在 frontend 目录执行
npm test
npm run build
```

真实存储及模型集成测试默认跳过，需要额外提供测试环境。模型调用、检索改写、评分与后台记忆整理都会消耗实际 API 额度。

## 业务范围

内置知识库为固定的电商规则样例，系统目前提供咨询、排查建议与交接说明。真实订单、物流轨迹、退款执行及人工工单需要接入相应业务系统；业务事件中的状态表示对话里最后已知的情况。

