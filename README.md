# Vertex OpenAI Compatibility Worker

将 Vertex AI Express Mode 的 Gemini `generateContent` / `streamGenerateContent` 接口适配为 OpenAI Chat Completions API。

> 本项目的上游是 Vertex AI，不是 Gemini Developer API Interactions。请继续使用 Vertex 模型与密钥；不要把上游地址改为 `/interactions`。

## Cloudflare Workers：通过 GitHub 自动部署（推荐）

不要再将 `main.mjs` 或 Wrangler 打包后的 `worker.js` 手工粘贴到 Dashboard。项目已提供 `wrangler.toml` 和 `nodejs_compat`，Cloudflare 构建时会正确处理 `node:buffer`。

### 1. 推送仓库

1. 在 GitHub 创建一个私有或公开仓库。
2. 将本项目提交并推送到目标分支（建议 `main`）。
3. 不要把 Vertex API Key、服务账号 JSON 或其他密钥写入 Git、README、`wrangler.toml`。

### 2. 在 Cloudflare 连接 GitHub

1. 登录 [Cloudflare Dashboard](https://dash.cloudflare.com/)，进入 **Workers & Pages**。
2. 点击 **Create application** → **Workers** → **Import a repository**。
3. 连接 GitHub，选择此仓库与生产分支（例如 `main`）。
4. 构建设置填写：
   - **Root directory**：留空（仓库根目录）
   - **Build command**：`pnpm install --frozen-lockfile`
   - **Deploy command**：`pnpm deploy`
5. 首次部署时将 Worker 名称设为所需名称；如需自定义名称，也可同步修改 `wrangler.toml` 的 `name`。
6. 点击 **Save and Deploy**。后续推送到生产分支将自动构建和部署。

> 如果 Cloudflare 的构建环境未预装 pnpm，可将 Build command 改为：
> `corepack enable && pnpm install --frozen-lockfile`

### 3. 调用方式

部署完成后，使用：

```text
https://<你的-worker>.<你的-subdomain>.workers.dev/v1
```

作为 OpenAI API Base URL，并将 **Vertex API Key** 放在请求头：

```text
Authorization: Bearer <VERTEX_API_KEY>
```

不要在 Cloudflare Worker Variables、GitHub Secrets 或代码中保存调用方的 Vertex API Key；Worker 会将客户端请求头中的密钥透传给 Vertex 上游。

## 本地验证与手动部署

使用 pnpm：

```powershell
pnpm install
pnpm dev:worker
```

登录 Cloudflare 后可手动部署：

```powershell
pnpm deploy
```

`pnpm deploy` 会写入线上 Worker；GitHub 自动部署场景通常不需要在本地运行它。

## 本地 Node 服务器

`server.mjs` 仅用于本地 Node 调试（含可选 HTTP 代理），不是 Cloudflare Worker 入口。Cloudflare 使用 `main.mjs`，由 `wrangler.toml` 指定。
