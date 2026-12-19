![GrokSearch banner](./images/groksearch-banner-v2.png)

[简体中文](README.md) · 繁體中文 · [English](README.en.md) · [日本語](README.ja.md) · [Русский](README.ru.md)

# GrokSearch

GrokSearch 是在本機執行的 MCP 伺服器。助理可透過 Grok 搜尋資料，分別讀取答案和來源，再用 Tavily 或 Firecrawl 擷取原文。複雜問題建議先用 `plan_* -> web_search` 拆解查詢。長時間的研究工作可透過 `deep_research_*` 或 `grok-search-research` CLI 追蹤與續跑。

## 第一次搜尋就核對出處

1. 依照[安裝說明](#安裝)設定本機 `stdio` 用戶端。只需在本機設定 `GROK_API_URL` 和 `GROK_API_KEY`。請勿將金鑰貼到對話中。
2. 請助理呼叫 `get_config_info`。診斷時會嘗試發送實際請求。搜尋可用時，`feature_readiness.web_search.status` 會是 `ready`。未設定 Tavily 和 Firecrawl 時，`web_fetch` 與 `web_map` 會顯示 `not_ready`，此時 `doctor.status` 可能是 `partial`。
3. 在同一個 MCP 伺服器程序中試試以下要求。

> 用 web_search 查 Python 3.11 標準函式庫新增的 tomllib 能否寫入 TOML 檔案。將傳回的 session_id 交給 get_sources，列出可佐證結論的 Python 官方文件連結。

若 `source_state=empty`，這次搜尋沒有可核對的來源。若出現 `session_id_not_found_or_expired`，請重新搜尋並使用新 ID。擷取網頁可選用 Tavily 或 Firecrawl，`web_map` 則需要啟用 Tavily。

[用戶端設定](docs/HOSTS.md) · [來源快取與錯誤處理](docs/GET_SOURCES_LIFECYCLE.md)

## 功能概覽

- `web_search`：AI 驅動的網頁搜尋並快取信源
- `get_sources`：讀取 `web_search` 快取的信源
- `web_fetch`：優先 Tavily，失敗時回退 Firecrawl
- `web_map`：網站結構映射
- `plan_*`：複雜或含糊搜尋的分階段規劃工具
- `deep_research_*`：非互動、可恢復的進階深度研究 job 工具
- `get_config_info`：檢查設定、`/models` 連通性與輕量 doctor
- `switch_model`：切換預設 Grok 模型
- `toggle_builtin_tools`：切換 Claude Code 內建 WebSearch / WebFetch

目前公開 MCP 工具共 `21` 個：

- `web_search`
- `get_sources`
- `web_fetch`
- `web_map`
- `get_config_info`
- `switch_model`
- `toggle_builtin_tools`
- `plan_intent`
- `plan_complexity`
- `plan_sub_query`
- `plan_search_term`
- `plan_tool_mapping`
- `plan_execution`
- `deep_research_start`
- `deep_research_status`
- `deep_research_events`
- `deep_research_result`
- `deep_research_artifact`
- `deep_research_resume`
- `deep_research_cancel`
- `deep_research_list`

`plan_search_term` 會在首次建立 `search_strategy` 時設定 `approach` / `fallback_plan`；後續非 `is_revision` 呼叫只會追加 `search_terms`，不會隱式改寫既有 strategy metadata。
planning `session_id` 是目前進程內的 transient handle，預設 TTL 約 1 小時、LRU 上限 256；若進程重啟、TTL 到期或快取淘汰，應從新的 `plan_intent` 重新開始。
wrapper 目前刻意維持標量 shim 輸入，例如 CSV 形式的 `depends_on`、分號分組的 `parallel_groups`，以及字串化 JSON 的 `params_json`；首次建立 `search_strategy` 時必須提供 `approach`。

`deep_research_result` / `deep_research_status` 會暴露 additive artifact diagnostics，例如 `artifact_errors`、`artifact_visibility_reason`、resolved `batch_id` 與 `operator_summary`。`deep_research_artifact(job_id, artifact)` 與 CLI `grok-search-research result --artifact <kind>` 使用同一套 artifact 可見性規則，會優先讀取 resolved final batch；Provider Accounting 也可能作為最終報告正文與 `report.json` / `citations.json` 的 additive section 出現，用於說明 provider attempts、failed fetch、warnings 與 budget usage。

## 安裝

### 前置條件

- Python `3.10+`
- `uv`
- 支援 stdio MCP 的客戶端，例如 Claude Code、Codex CLI、Cherry Studio

### 支援等級

- `Officially tested`：Claude Code（以倉庫內已驗證的本地 `stdio` 路徑與專案級設定路徑為準，並不等同完整宿主 E2E 矩陣）
- `Community-tested`：Codex 風格 MCP 客戶端、Cherry Studio
- `Planned`：Dify、n8n、Coze

說明：

- 公開安裝文件目前只承諾本地 `stdio` 路徑。
- `toggle_builtin_tools` 僅適用於 Claude Code 專案級設定。
- `get_config_info` 中 `toggle_builtin_tools` 的 readiness 只代表偵測到本地 Git 專案上下文，並不等同於完整的 Claude Code host 驗證。
- 下方安裝片段預設使用目前維護中的公開來源 `Boulea7/GrokSearchTool`。
- 本地工作樹或歷史遠端命名，不應被理解成目前的公開安裝來源。

### 安裝為 MCP

**只用 Grok 搜尋**時，若用戶端能將 `GROK_API_URL` 和 `GROK_API_KEY` 傳給 MCP 子行程，可使用下方的伺服器設定，省略整個 `env`。若從專案的 `.env.local` 讀取選用服務設定，請從各用戶端範例中刪除對應欄位，避免空值覆蓋本機設定。

```json
{
  "command": "uvx",
  "args": ["--from", "git+https://github.com/Boulea7/GrokSearchTool@v1.2.0", "grok-search"]
}
```

**完整用戶端設定**

請在本機替換兩個 `GROK_*` 範例值。以下三種用戶端設定都包含選填項目。未使用 Tavily 時請刪除 `TAVILY_API_KEY` 和 `TAVILY_API_URL`，未使用 Firecrawl 時請刪除 `FIRECRAWL_API_KEY`。空字串會覆蓋專案環境檔中的值。編輯 JSON 後請移除結尾多餘的逗號。

```bash
claude mcp add-json grok-search --scope user '{
  "type": "stdio",
  "command": "uvx",
  "args": [
    "--from",
    "git+https://github.com/Boulea7/GrokSearchTool@v1.2.0",
    "grok-search"
  ],
  "env": {
    "GROK_API_URL": "https://api.example.com/v1",
    "GROK_API_KEY": "your-grok-api-key",
    "TAVILY_API_KEY": "",
    "TAVILY_API_URL": "https://api.tavily.com",
    "FIRECRAWL_API_KEY": ""
  }
}'
```

如需使用系統憑證庫，請在 `uvx` 參數中加入 `--native-tls`。這是 `uvx` 啟動/安裝層的 TLS 排障選項，適合企業代理或自簽憑證鏈；不應將它理解成通用的關閉驗證替代方案。

### 其他 `stdio` 客戶端最小設定

#### Codex CLI / Codex 風格 MCP 客戶端

```toml
[mcp_servers.grok-search]
command = "uvx"
args = ["--from", "git+https://github.com/Boulea7/GrokSearchTool@v1.2.0", "grok-search"]

[mcp_servers.grok-search.env]
GROK_API_URL = "https://api.example.com/v1"
GROK_API_KEY = "your-grok-api-key"
TAVILY_API_KEY = ""
TAVILY_API_URL = "https://api.tavily.com"
FIRECRAWL_API_KEY = ""
```

若使用專案級 `.codex/config.toml`，建議不要直接把真實 key 提交到倉庫；本倉庫預設忽略 `.codex/`。本地開發更推薦把敏感變數寫入已忽略的 `.env.local`。

`grok-search` 會依「進程環境 > 專案 `.env.local` > 專案 `.env` > 持久化設定 > 程式預設」自動讀取設定，因此通常不需要把 `.env.local` 當成 shell 腳本去 `source`。專案級環境變數回退目前同時支援 `KEY=value` 與可選 `export KEY=value`；如果你確實需要把變數導出到目前 shell，請只對 shell-safe 的 env 檔使用顯式導出流程。若會呼叫 `toggle_builtin_tools`，也請避免提交專案級 `.claude/settings.json`；本倉庫同樣預設忽略 `.claude/`。

#### Cherry Studio

```json
{
  "name": "grok-search",
  "type": "stdio",
  "command": "uvx",
  "args": ["--from", "git+https://github.com/Boulea7/GrokSearchTool@v1.2.0", "grok-search"],
  "env": {
    "GROK_API_URL": "https://api.example.com/v1",
    "GROK_API_KEY": "your-grok-api-key",
    "TAVILY_API_KEY": "",
    "TAVILY_API_URL": "https://api.tavily.com",
    "FIRECRAWL_API_KEY": ""
  }
}
```

### 核心環境變數

| 變數 | 必填 | 說明 |
| --- | --- | --- |
| `GROK_API_URL` | 是 | 由你的服務商提供的 OpenAI-compatible Grok base URL；常見路徑形式包含 `/v1`。程式碼路徑不會僅因省略 `/v1` 就預先攔截，但不少 OpenAI-compatible 端點仍可能因此在執行期失敗，並通常伴隨相容性 warning |
| `GROK_API_KEY` | 是 | Grok API Key |
| `GROK_MODEL` | 否 | 預設模型；優先級為進程 env > 專案 `.env.local` > 專案 `.env` > 持久化 config > 程式預設 |
| `GROK_MCP_DISABLED_TOOL_GROUPS` | 否 | 可選 MCP 工具組禁用列表，支援 `planning`、`deep_research`、`host_controls`；未知值會在啟動時直接報錯，避免拼寫錯誤被靜默忽略。留空時公開完整 `21` 個工具，核心搜尋 / 抓取工具不會被此設定關閉 |
| `GROK_TIME_CONTEXT_MODE` | 否 | 時間上下文注入模式：`always` / `auto` / `never` |
| `TAVILY_API_KEY` | 否 | `web_fetch` / `web_map` 用的 Tavily Key，也用於 Tavily supplemental `web_search` |
| `TAVILY_API_URL` | 否 | Tavily API 端點 |
| `TAVILY_ENABLED` | 否 | 是否啟用 Tavily 路徑 |
| `TAVILY_FALLBACK_API_URL` | 否 | 當主 Tavily 端點是不可用的本機 loopback 時可使用的遠端 HTTP API fallback；預設沒有內建端點，必須顯式設定 |
| `TAVILY_FALLBACK_API_KEY` | 否 | Tavily fallback Bearer token；預設復用 `TAVILY_API_KEY`，不要提交到公開倉庫 |
| `TAVILY_FALLBACK_ENABLED` | 否 | 是否啟用本機 loopback Tavily fallback；預設為 `false` |
| `FIRECRAWL_API_KEY` | 否 | Firecrawl fallback Key，也可用於 supplemental `web_search` |
| `FIRECRAWL_API_URL` | 否 | Firecrawl API 端點 |
| `GROK_DEBUG` | 否 | 是否啟用除錯日誌；同時控制 debug-only progress 與 `ctx.info()` 中間進度轉發 |
| `GROK_LOG_LEVEL` | 否 | 日誌等級 |
| `GROK_LOG_DIR` | 否 | 日誌目錄；`get_config_info` 會回傳解析後的執行期路徑 |
| `GROK_OUTPUT_CLEANUP` | 否 | 是否啟用 `web_search` 輸出清洗 |
| `GROK_FILTER_THINK_TAGS` | 否 | `GROK_OUTPUT_CLEANUP` 的舊別名 |
| `GROK_RETRY_MAX_ATTEMPTS` | 否 | 最大重試次數 |
| `GROK_RETRY_MULTIPLIER` | 否 | 重試退避倍數 |
| `GROK_RETRY_MAX_WAIT` | 否 | 最大等待秒數 |

補充：

- 模型解析優先級為進程 `GROK_MODEL` 環境變數 > 專案 `.env.local` > 專案 `.env` > `~/.config/grok-search/config.json` 持久化值 > 程式預設值 `grok-4.20-0309`；若使用 OpenRouter 相容位址，執行期會自動補上 `:online` 後綴。
- 環境變數優先權按「鍵是否存在」判定：只要進程環境裡顯式設了某個鍵，即使值是空字串，也不會回落到專案 `.env.local` / `.env`。
- 目前內建預設首選模型是 `grok-4.20-0309`；對 Grok 4.1+ 族的執行期選型會保持彈性，若請求模型不在 `/models` 清單裡，但存在相容的 Grok 4.1+ 可用模型，系統會優先回退到更合適的可用模型，而不是只因後綴不同就直接失敗。
- `switch_model` 只會更新 `~/.config/grok-search/config.json` 的持久化層；若同時設了 `GROK_MODEL`，仍以環境變數為準。
- `get_config_info` 的基礎設定快照現在會額外回傳 `GROK_MODEL_SOURCE`，用來標示目前活動模型實際來自哪一層（如 `process_env`、`project_env_local`、`project_env`、`persisted_config`、`default`）。若這裡顯示的是 `process_env`、`project_env_local` 或 `project_env`，單獨呼叫 `switch_model` 不會改變目前進程。
- 這種 override 情況下，`switch_model` 仍會更新持久化設定，但回傳中的 `current_model` 會維持目前執行期實際生效的模型；可用 `runtime_model_source` 判斷仍在生效的高優先層。
- `GROK_TIME_CONTEXT_MODE` 預設為 `always`，保持目前一律注入本地時間上下文的行為。
- `GROK_DEBUG=false` 時，這類 helper progress log 不會寫入 logger，也不會透過 `ctx.info()` 對外轉發；僅在 `GROK_DEBUG=true` 時才作為 debug-only progress/debug signal 暴露。
- 如需節省上下文，可將 `GROK_TIME_CONTEXT_MODE` 設為 `auto`（僅在明顯時效查詢或顯式時效控制下注入）或 `never`。
- 若只想保留基礎搜尋與抓取工具，可在 MCP 設定的 `env` 區塊或本地 `.env.local` 中加入 `GROK_MCP_DISABLED_TOOL_GROUPS=planning,deep_research,host_controls`。未設定或留空時會公開完整工具面；設定後只會保留 `web_search`、`get_sources`、`web_fetch`、`web_map`、`get_config_info`、`switch_model`。此設定在 MCP server 進程啟動時讀取，修改後需重啟對應客戶端或 MCP server。未知工具組名稱會讓 MCP server 啟動失敗，方便及早發現拼寫錯誤。

說明：

- 推薦的核心路徑是 `plan_* -> web_search`；明確單跳查詢可直接使用 `web_search`。
- 互動式 `deep research` 體驗將優先放在 CLI，而不是 MCP / skill 的對話式互動。
- `web_fetch` 在只配置 Firecrawl 時仍可使用。
- `web_map` 需要 Tavily，且 `TAVILY_ENABLED=true`。
- `web_search` 會依 `GROK_TIME_CONTEXT_MODE` 決定是否注入本地時間上下文（預設 `always`）。
- 若上游 endpoint 指向 loopback 位址，該次請求會強制 `trust_env=False`，因此也會一併繞過 `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` / `NO_PROXY` 與 `SSL_CERT_FILE` / `SSL_CERT_DIR`。
- `get_config_info` 會保留基礎設定快照與 `connection_test`，並由 server 層補充輕量 `doctor`、`feature_readiness` 與最小真實 `search/fetch` 探針；但仍不是完整的端到端保證。
- `web_fetch`、`web_map` 與 Tavily 補充搜尋目前只暴露 provider 能力的受控子集，不等同於 Tavily / Firecrawl 的全量原生參數面。
- `web_fetch` 回傳的是提取後的 Markdown 文字，不會透傳 provider 的完整原始結構化 payload。
- Tavily `web_map` 可能包含外部網域連結；若需要更接近站內 sitemap 的結果，請搭配 `instructions` 收斂並自行過濾。
- `web_fetch` / `web_map` 預設會拒絕非 `http/https`、loopback、明顯私網目標、單標籤主機名、常見私網後綴主機（如 `.internal` / `.local` / `.lan` / `.home` / `.corp`）、常見 loopback helper 網域（如 `localtest.me` / `lvh.me`），以及常見把私網 IP 編進公開 DNS 名的 alias 形態（如 `nip.io` / `xip.io` / `sslip.io`）。
- 對通過靜態檢查的目標，`web_fetch` / `web_map` 還會在真正呼叫 provider 前繼續複檢可見的 redirect 目標。
- 目前這層可見 redirect 複檢使用 `GET` 而非 `HEAD`；對 presigned URL、one-shot token 或具有副作用的讀取型連結，可能存在額外一次預檢讀取，應視為已知邊界。
- 目前可見 redirect 複檢最多只會發起 `5` 次預檢；如果到第 `5` 次預檢時仍然看到新的可見重定向，就會直接以「目標 URL 重定向次數過多」硬拒絕，不再繼續呼叫下游 provider。
- 若 redirect 預檢發生 timeout 或 request-level error，當前實作會直接 fail-closed，並阻斷 `web_fetch` / `web_map` 的下游 provider 呼叫；`skipped_due_to_error` 僅保留為內部診斷 reason code。
- 這層邊界目前仍不會只因本機 DNS 將某個看似公開的 hostname 解析到私網就直接拒絕，因此不應被理解成對 split-horizon / 本地 DNS 私有解析的 hard-stop 強保證；但對可見 redirect 失敗路徑已改成 hard-stop。

### 最小 smoke check

對任何本地 `stdio` host，建議至少做以下驗證：

1. 先呼叫 `get_config_info`，確認基礎設定快照、`connection_test`、`doctor` 與 `feature_readiness` 符合你的安裝目標；未配置對應 provider 時，可選的 `search/fetch` 探針允許跳過
2. 再執行一次 `web_search`
3. 若需要核對來源，再呼叫 `get_sources`
4. 僅在已配置 Tavily / Firecrawl 時驗證 `web_fetch`；僅在已配置並啟用 Tavily 時驗證 `web_map`

補充：

- `doctor.recommendations_detail` 會提供和 `check_id` / feature 關聯的結構化修復建議。
- `get_config_info` 現在支援可選 `detail="full" | "summary"`；預設仍為 `full`，`summary` 只保留基礎設定快照、`connection_test`、`doctor.status/summary/recommendations` 與 `feature_readiness`。
- `detail="summary"` 目前只是同一次診斷結果的緊湊欄位投影，不是額外的輕量執行路徑。
- `connection_test` 目前只反映 `/models` 的可達性，不代表目前活動模型一定能通過真實 `chat/completions` 路徑；若 `web_search` 顯示 `degraded`，應一併查看 `doctor`、`feature_readiness`、`GROK_MODEL_SOURCE` 與 `grok_model_selection` / `grok_model_runtime_fallback` / `grok_search_probe`。
- `grok_model_selection` 表示在 `/models` 可見性階段就已發現目前模型不適合直接使用；`grok_model_runtime_fallback` 則表示真實 `/chat/completions` 路徑只能靠執行期二次回退到另一個 Grok 候選模型才成功。這兩個 check 可能同時出現。
- `feature_readiness.web_fetch.providers` 會附帶 provider 級狀態；`verified_path` 表示真實抓取探針實際打通的後端，穩定包含 `check_id`，並會在可判定時附帶 `reason_code`，未執行的 provider 仍可能帶有 `skipped_reason`。
- `feature_readiness.get_sources` 只有在目前進程內至少存在一個非 error、可讀取的 source session 時才會顯示 `ready`；若快取裡只有失敗搜尋留下的 session，狀態會維持 `partial_ready`。即使 `web_search` 目前尚未 ready，只要進程裡仍保有可讀 session，`get_sources` 仍可能維持 `ready`，並透過 `degraded_by` 暴露上游問題。
- 即使 API Key 已脫敏，診斷結果仍可能包含本機絕對路徑、endpoint/hostname 與精簡後的上游錯誤摘要；顯而易見的 bearer、token、簽名 query / fragment，以及高置信度 cloud-signed credential 鍵（如 `X-Amz-Credential`、`X-Goog-Credential`、`GoogleAccessId`）也會做遮罩，但對外分享前仍請先複核。
- `get_sources` 成功返回時固定包含 `session_id`、`sources`、`sources_count`、`search_status`、`search_error` 與 `source_state`；只有 `session_id` 缺失或過期時才會額外回傳 `error=session_id_not_found_or_expired`。
- `get_sources` 使用目前進程內的記憶體型 LRU 快取（預設 TTL 約 1 小時、上限 256 個 session）；`session_id` 是 shared-daemon transient handle，不是 durable、caller-bound capability，也不是 secret token。進程重啟、TTL 到期或快取淘汰後，先前的 `session_id` 會失效。
- `sources_count` 目前等於標準化、去重與過濾後最終寫入快取的信源數量，不等於上游原始 citations 條數。
- `get_sources` 回傳的 `rank` 目前會依 `score`、來源身分清晰度與穩定去重順序生成，不再對 Grok 引用額外偏置；`standardize_sources` 在去重時也會規範 URL 的 scheme/host 大小寫，因此同一頁面的 mixed-case 變體可能折疊為單一 source。同時仍會保留安全 fragment、剝離 URL `userinfo`、遮罩常見簽名參數，以及高置信度 cloud-signed credential 鍵（如 `X-Amz-Credential`、`X-Goog-Credential`、`GoogleAccessId`）；顯式預設埠（如 `:443` / `:80`）目前仍會保留，不會和隱式預設埠 URL 自動折疊。
- 去重後的單條 source 目前應理解為 lossy aggregate display row；若需要 contributor 級 attribution，應優先讀取 additive `contributors`。
- `source` 目前仍帶有 legacy 重載語義：當 `origin_type` 缺失時，它仍可能被當作舊快取裡的 provider alias。

## Companion Skill

本倉庫同時提供 companion skill：[`skills/research-with-grok-search`](skills/research-with-grok-search/SKILL.md)

```bash
mkdir -p ~/.codex/skills
ln -s /absolute/path/to/GrokSearch/skills/research-with-grok-search ~/.codex/skills/research-with-grok-search
```

## 開發

```bash
PYTHONPATH=src uv run python -m grok_search.server
uv run --with pytest --with pytest-asyncio pytest -q
uv run --with ruff ruff check .
python3 -m py_compile src/grok_search/*.py src/grok_search/providers/*.py tests/*.py
```

## 倉庫文件

- [貢獻指南](CONTRIBUTING.md)
- [安全策略](SECURITY.md)
- [行為準則](CODE_OF_CONDUCT.md)
- [相容性說明](docs/COMPATIBILITY.md)
- [路線圖](docs/ROADMAP.md)
- [更新記錄](CHANGELOG.md)

## 致謝

本專案最初基於 [GuDaStudio/GrokSearch](https://github.com/GuDaStudio/GrokSearch) 的思路與早期實作演進而來；目前的公開發佈線已作為獨立維護的 MCP + deep research + CLI + companion skill 專案繼續開發。

## License

[MIT](LICENSE)
