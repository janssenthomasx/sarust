# 通用差分结果门

仅用 Python 3.9+ 标准库；将本目录文件原样放入各仓的 `tools/diff_gate/` 即可。此门**校验收据，不运行编译器、不生成真值**。先由各仓自己的 harness 独立运行源语言真值和候选程序，再写收据并调用：

```sh
python3 tools/diff_gate/diff_gate.py --manifest expected.json --results receipts/observed.jsonl
python3 -B tools/diff_gate/test_diff_gate.py
```

**清单**：UTF-8 JSON 非空数组，例如 `["integer-add", {"case_id":"syntax-reject"}]`。ID 是非空字符串、不能带首尾空白或 ASCII 控制字符；同一个 suite 内只出现一次。只使用对象里的 `case_id`。清单应由已评审语料确定，不从候选运行结果回填。

**收据**：UTF-8 JSONL，每个非空行是一个对象，一个预期 ID 正好一行。最小例子：

```jsonl
{"case_id":"integer-add","outcome":"match","phases":[{"name":"oracle-run","returncode":0},{"name":"candidate-run","returncode":0}],"oracle_stdout_path":"integer-add.ref","candidate_stdout_path":"integer-add.actual"}
{"case_id":"syntax-reject","outcome":"expected_reject","phases":[{"name":"candidate-check","returncode":1,"expected_returncode":1}]}
```

- 绿态：`match`、`expected_reject`（由调用者对照预期的拒绝阶段和诊断类；此门不会自行认定拒绝是否合理）。具名红态：`mismatch`、`silent_accept`、`false_reject`、`unsupported`、`trap`、`timeout`、`tool_error`、`blocked`、`not_run`。没写、未知、任何红态均失败。
- 可选 `phases` 是列表，条目有唯一 `name`、整数 `returncode`，可选 `expected_returncode`（默认 0，必须非负）。预期非零必须显式标出，信号退出不靠“预期任意非零”混过。
- `oracle_stdout_path` / `candidate_stdout_path`、`oracle_stderr_path` / `candidate_stderr_path` 各自成对可选。相对路径相对于 JSONL 的父目录；真实文件必须位于该目录内。按原始字节比较，不改变换行、编码、NUL 或尾部空白。不应在打算用稳定诊断类比较的语料里同时要求两端原始 stderr 相等。路径都没提供时，门不声称字节已实核。
- 退出 0：清单非空、所有 ID 一一覆盖且所有已提供结果为绿。退出 1：缺失、重复、意外项、输入数据无效或差分失败，诊断打印至 stderr。参数错误由 argparse 返回 2。没有‘更新成功预期’命令，也不删除失败项。

## 可选：运行已评审的编译器测试定义

`run_cases.py` 只接受调用者编写并审过的 config。不把外来 JSON 当命令执行。它不提供联网功能或隔离沙箱；需要禁网、受限权限或宿主资源配额时，在 CI 层设置。命令直接使用 argv 列表，不经过 shell 或拼接；相对路径按**调用时的项目目录**处理。

```sh
python3 tools/diff_gate/run_cases.py --config cases.json --out 新建或空的收据目录
python3 -B tools/diff_gate/test_run_cases.py
```

`cases.json` 是同一 suite 的非空数组。例如两个 `python3` 进程分别扮演真值与候选：

```json
[{
  "case_id": "integer-add",
  "oracle": ["python3", "-c", "print(6 * 7)"],
  "candidate": ["python3", "-c", "print(40 + 2)"],
  "oracle_exit": 0,
  "candidate_exit": 0,
  "compare_stdout": true,
  "compare_stderr": false,
  "timeout_s": 30,
  "oracle_phase": "source_check",
  "candidate_phase": "run"
}]
```

除 ID 和命令外其余字段均可省略，默认如例，阶段默认名为 `oracle_run` / `candidate_run`。生成的 `expected.json` 只取自预先审过的配置，不由观察生成；`observed.jsonl` 保留每项和独立 raw streams，再由同一个差分门复核。0 通过，1 候选语义不符或意外退出，2 配置/基础设施失败、真值未达到预先约定状态或超时，2 不宣称差分已完成。退出码相符只表示 `match`；如需专门判断语法拒绝类，先由各端的具名诊断 harness 判定 `expected_reject`。跨阶段构建和运行可调用仓内已评审的单个 driver，再由该 driver 自己管理临时构建输出。

## 此仓的本地原生回归

在本仓根目录运行 `python3 -B -m unittest discover -s tools/diff_gate -v` 验证门本身。
工具链准备好后执行 `python3 -B tools/diff_gate/run_chain.py --out /path/to/new-output-dir`。
`native-suite.json` 固定了 case_id、源程序、独立真值和真实候选程序的阶段。
日志目录必须是新的或空的；脚本保留各阶段 stdout/stderr，默认逐字节比较
两端运行 stdout。这个用例也比较运行 stderr，且显式要求退出码正确。
软件缺失、超时、构建或运行失败都计为非绿，而非误报测试通过。
命令由 argv 数组定义，不经过 shell。

工具命令需要在 PATH 上，或以 suite 中的 `@env:变量:默认命令` 指定绝对路径。
本仓用例为 **format-repeats-value-not-effect**。应锁定实际的源语言版本、被测前端、SLA、SA 与 sa_std；
该单例是可复跑的最低门，不代替相应前端已有的语言回归和多平台矩阵。

Additional case: `format-source-order`.
