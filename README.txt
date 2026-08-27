Git 仓库：https://github.com/TmkShink/myAgent

运行方法：安装 Python 3.11 以上版本，在项目目录执行 `python -m venv .venv`、`source .venv/bin/activate`、`pip install -e .`。OpenAI 兼容服务通过环境变量设置 CRAFT_API_KEY、CRAFT_MODEL 和可选 CRAFT_BASE_URL；TRAE 模式读取本机 traecli 登录态，无需模型 API key。运行 `craft web --provider trae --model DeepSeek-V4-Flash` 打开本地 Web 客户端；也可运行 `craft` 进入终端交互模式，或执行 `craft run "任务"`。`craft plan "任务"` 为只读规划，`craft sessions` 和 `craft resume ID` 可恢复会话。

特色功能：项目未使用任何 agent 框架。自行实现流式模型调用与 tool calling 解析、显式 inspect/plan/execute/verify/repair/review 状态机、文件与命令工具、本地权限判断、上下文压缩、会话恢复、重复调用熔断及程序化完成门禁。另实现独立 Agent Harness：可否决的模型/工具 Hook、中立脱敏轨迹、轮数/费用/时间预算、轨迹 Replay 一致性检查，以及 YAML/JSON 批量评测。本地 Web 客户端直接复用同一 AgentLoop，支持 SSE 流式对话、工具卡片、计划和 token 状态、危险操作审批、取消任务、文件树及历史会话。模型只有在计划完成、修改经过验证且失败已解决时才能结束任务。

安全说明：API key 仅从环境变量读取，执行命令时会从子进程环境中移除密钥。工具安全策略用于降低风险，不等同于强操作系统沙箱；处理不可信项目时建议在容器或虚拟机中运行。
