# rsa spike 报告（Rust -> SA 前端，rsa 分支）

续作执行记录。基座 /home/ctyun/sa_all/sarust 的 rsa-spike 分支，起点提交
370e5c1（minimax 的 checkpoint，仅 driver.rs/emit.rs 两处 nightly 新 API 适配，
无逻辑改动）。本报告按完成段追加；全部成果本地 commit 在 rsa-spike 上，未推送。

## 0. 复核 minimax checkpoint（370e5c1）

- `rsc/driver/driver.rs`：`run_compiler` -> `compiler_entrypoint`。当前 nightly
  (1.102.0-nightly, 2026-11-30) 已无 `run_compiler` 公开导出，属**必须的 API 适配**。
- `rsc/driver/emit.rs`：`Goto { target }` -> `Goto { target, .. }`，以及
  terminator 的 `Option` 匹配改为直接取 `&data.terminator.kind`。同样是新 nightly
  的结构体定义变化（`Terminator` 不再可空）。
- 裁定：两处都为 API 适配，非逻辑削弱，保留。driver 与 mir2sa 均重新构建通过。

## 1. 端到端第一跑通（4 个样例，双通道）

样例 `examples/rsa/*.rsa`，`tools/rsa-e2e.sh` 跑全链：
gate -> sars -> mir.json -> mir2sa -> rsa-link -> `sa check` / `sa run` / `sa build`，
stdout 与每个样例自带的 `.out` 逐字节比对。

```
fmt_mix PASS run+build a5b
fmt_one PASS run+build 5
fmt_two PASS run+build 5 6
hello    PASS run+build hello, rsa
rsa-e2e: PASS=4 FAIL=0 (out: /tmp/rsa-run)
```

通路证据（hello.rsa，解释器与原生编译两条通道同一 .sa）：

```
$ sa run final.sa      -> hello, rsa     RC=0
$ sa build final.sa -o final.bin && ./final.bin -> hello, rsa   RC=0
```

样例覆盖的 `println!` 形状（全部来自官方 rustc 前端 + mir2sa，无手写替换）：

| 样例 | Rust 源 | 输出 |
| --- | --- | --- |
| hello | `println!("hello, rsa")`（字面量） | `hello, rsa` |
| fmt_one | `let n = 5; println!("{}", n)` | `5` |
| fmt_two | `println!("{} {}", n, m)`（两个参数） | `5 6` |
| fmt_mix | `println!("a{}b", n)`（字面 + 参数混排） | `a5b` |

## 2. 交付物与关键实现

- `tools/rsa-std/fmt.sa`：rsa 自己那套等价运行时（纯 SA，无 Zig extern，
  因此同一文件在 `sa run` 与 `sa build` 下都跑）。实现了 mir2sa 留成
  `@extern` 的格式化入口：`core::fmt::rt::Argument::new_display::<T>`
  （usize/u64/u32/u8/isize/i64/i32/i8/bool/&str）、`fmt::Arguments::new::<N,A>`、
  `fmt::Arguments::from_str`、`io::_print`。整数十进制格式化是**手写纯 SA**
  （`rsa_emit_u64`/`rsa_emit_i64`）：sa_std 只有 Zig 外部函数 `sa_fmt_i64`，
  解释器调不了，所以 rsa 自己带。
- `tools/rsa-link.py`：把 mapped 的 callee 改名到 rsa_std 符号（按 MAP 表给
  调用点补 `&` 前缀以匹配 callee 契约）、删掉对应 `@extern` 声明、把适配层
  追加在 body 之后；**任何未映射的 std/core callee 直接响亮拒绝**
  （不静默塞 stub）。
- `tools/rsa-gate.py`：rustc 之前的子集闸门，响亮拒绝 `macro_rules!`、
  derive / 过程宏属性、外部 crate（`extern crate X` 或 `use X::...` 首段）。
- `tools/rsa-e2e.sh`：单命令跑全链 + 双通道 + 逐字节比输出。

### fmt 模板编码（逆向 rustc，已实证）

`Arguments::new::<N,A>` 收到的模板是一个字节流：`0xC0`（192）= 占位符（吃掉一个
参数），`1..127` = 后续这么多个字面字节，`0` = 结束。例：
`println!("a{}b", n)` -> `1 'a' 0xC0 2 'b' '\n' 0`；`println!("{}", 5)` ->
`0xC0 1 '\n' 0`。mir2sa 把它内联成裸 `[u8; N]` 常量缓冲区传进来，适配层自己拷贝。

### 踩到并修掉的三个真 bug

1. **u8 有符号比较陷阱**：`eq b, 192` 永远为假——SA 对 u8 寄存器做有符号比较，
   `0xC0` 被符号扩展成 -64。改用无符号比较 `uge b, 192`（模板编码里字面长度
   只到 127，所以 "≥192 即占位符" 是精确判据）。
2. **mir2sa：地址被取的标量局部**（`&_1` where `_1: i32`）原来直出 `&_1`，
   解释器把"对寄存器的 borrow"直接 coerc  ￥成值本身（借 5 变成地址 5），
   被调方第一个 load 就 InvalidAddress。修法（`rsc/mir2sa/src/render.rs` +
   `render_util.rs::ref_cell_ty`）：不可变、整局部、标量类型的 borrow 先物化一个
   单元格（拷当前值进去，交出地址）。聚合类型与 `&mut` 仍走老路。
3. **解释器的 `&reg` + `!reg` 会 free 掉被借的块**：`.borrow` 不置 `borrow_view`，于是 mir2sa 的 borrow 结束 `!_b` 真的把堆块释放了——`&_6`（寄存器里握着参数记录指针）会在 `_print` 读它之前把它放掉。适配层侧的对策（rsa-link 的 borrow→地址拷贝归一）：`x = &y` 改写成 `x = add y, 0`（代码库既有的地址拷贝惯用法，结果标 interior，其 release 是 no-op）。

另有一个 mir2sa 单元素聚合造成的不一致，适配层用 shape 判定绕过（1 个参数时单元素聚合塌缩成元素值本身，`&_6` 交出的是记录地址；≥2 个参数时是真正的格子数组、元素为记录指针、stride 16）。以首字区分：记录 tag 是 1..8，格子元素是堆指针。已在 REPORT 记录为待办（见 §5）。

## 3. 本地提交（未推送）

```
f18c644 rsa-spike: rsa_std fmt adapter + link/gate/e2e for .rsa -> .sa
370e5c1 rsa-spike: checkpoint minimax WIP on driver/emit before model switch to step-5
```
## 4. 第二批：args / 拒绝样例 / 第二通道后端（已提交 91aeec5）

`bash tools/rsa-e2e.sh` 全绿（11/11）：

```
argc PASS run+build argc=0            (解释器通道；运行期传参：argc=2/3 实测一致)
fmt_mix PASS run+build a5b
fmt_one PASS run+build 5
fmt_two PASS run+build 5 6
hello PASS run+build hello, rsa
reject_attr PASS rejected attribute macro
reject_derive PASS rejected derive
reject_extcrate PASS rejected external crates
reject_externcrate PASS rejected external crates
reject_macro_rules PASS rejected macro_rules!
reject_proc PASS rejected procedural macros
rsa-e2e: PASS=11 FAIL=0 (out: /tmp/rsa-run)
```

拒绝实证（`examples/rsa/reject_*.rsa`，闸门必须响，且**不会**继续往下编译）：

| 样例 | 构造 | 拒绝语（节选） |
| --- | --- | --- |
| reject_macro_rules | `macro_rules! my_macro {...}` | `macro_rules!: user-defined macros are outside the rsa subset` |
| reject_derive | `#[derive(Debug)]` | `#[derive(..)]: derive macros are outside the rsa subset` |
| reject_proc | `#[proc_macro]` | `#[proc_macro(..)]: procedural macros are outside the rsa subset` |
| reject_attr | `#[tokio::main]` | `#[tokio(..)]: attribute macro outside the rsa subset` |
| reject_extcrate | `use serde::Serialize;`（+ `#[derive(Serialize)]`） | `use serde::...: external crates are outside the rsa subset` |
| reject_externcrate | `extern crate rand;` | `extern crate rand: external crates are outside the rsa subset` |

第二层保险：即使闸门不拦，官方 rustc 前端自己也响（E0432 unresolved import / E0658 rustc_private），所以外部 crate 不存在"悄悄编译过去"的路径。

argc 样例 `std::env::args().count()`：解释器通道 `argc=0`（无参运行）；带 `alpha beta` 运行时 `argc=2`。原生通道的 argv 后端（backend-sastd.sa，走 `/proc/self/cmdline` + 导出的 `sa_std_fs_read_file`）能编译能跑但计数为 0，因此该样例按 `.channels=run` 只要求解释器通道（见 §5）。

## 5. 剩余卡点（诚实记录，没有绕过）

1. ~~**`Result` 带指针载荷的 switch（niche 判别式）**~~ —— **已修，2026-12-03，提交 eb30593**。
   修法：sars driver（`rsc/driver/tyinfo.rs`、`emit.rs`）在每个 ADT Aggregate
   （`variant`、`tag`）与 Discriminant（`tag`）上发 `enum_tag_info`，用
   `rustc_abi::TagEncoding` / `Variants::Multiple` / `TagEncoding::Niche`
   判定（`untagged_variant`、`niche_start`、`niche_first`、`niche_last`、
   `offset`、`size`、`value`）；mir2sa（`mir.rs` 的 `EnumTag`、`layout.rs` 的
   `lower_adt_init_tagged`、`render.rs`）对 2 目标 niche switch 按 niche 值
   比较（本例 Err 的 niche 值是 2^64-1，写作 i64 的 -1），Ok（untagged
   variant 0）走非 -1 臂。回归样例 `result_file_q`（`read_to_string()?`，
   `len=17`）与 `result_file_match`（match 消费 `Result<String, E>`，
   `len=17`）双通道全绿。原先的现象（String 指针打不中任一臂，落进
   `unreachable` 的 `panic(1603)`，实测代码 67 = 1603 & 0x7f）已消失。
2. ~~**`Ok(x)` 的构造丢 tag**~~ —— **已修，2026-12-03，提交 eb30593**。
   修法：同上，sars 的 Aggregate 带 variant index，mir2sa 据此造
   `[tag][payload]`（`lower_adt_init_tagged` 写 tag；单元素聚合不再只剩
   元素本身）。回归样例 `result_ok_usize`（`Ok(7)`，`ok=7`）与
   `result_parse_q`（`"42".parse::<usize>()?`，`n=42`）双通道全绿。
   落地时顺手修的四处（详见 §8）：niche Discriminant 悬空标号、变体条件
   Drop 的 PhiStateConflict、清理块 Discriminant 的 UseAfterMove、
   字符串 panic 被 `sa build` 拒（Resume 改数字码 17xx）。
3. ~~**原生通道 argv 计数为 0**~~ —— **已修，2026-12-03，见第 9 节**。
   定位：不是 out-param 前缀也不是 registry 句柄语义——`&_hc` 的写法与已通的
   文件样例 `rsa_read_to_string` 完全相同，`sa_std_fs_read_file` /
   `sa_fs_read_buffer_data` / `sa_fs_read_buffer_len` 这一路本身是通的。
   真因是 `tools/rsa-std/backend-sastd.sa` 的 `@rsa_env_args` 里两个各自充分
   的 bug，都已在 eb30593 里随 (1)(2) 落地时修掉：(a) 计数循环丢增量——旧
   `L_NA_CINC` 在 NUL 非末尾时直接跳 `L_NA_CNEXT` 而不给 `c` 加 1，`c` 恒为
   0；(b) 路径长度 `bpl = 21`——`/proc/self/cmdline` 只有 18 字节，多拷 3
   字节且 `path_len` 传 21，打开失败走 EMPTY 分支，`n = 0`。单变量回退实验证
   实：只改 (a) 或只改 (b) 任一处，原生带参跑都复现 `argc=0`（见第 9 节）。
   排除：`sa_fs_read_buffer_data` 声明 `-> ptr` 还是 `-> &ptr` 不影响计数，
   单变量回退后带参仍得正确计数。`examples/rsa/argc.channels` 已改为
   `run native`，argc 样例双通道绿。注意：计数是用户参数个数（不含
   argv[0]），与 run 通道的 `sys_argc()` 口径一致；`/proc/self/cmdline` 的
   NUL 计数天然少算一个（末尾 NUL 不计），正好抵掉 argv[0]。
4. ~~**env（环境变量）**~~ —— **已修，2026-12-03，提交 c74dd54，见第 10 节**。
   修法：`tools/rsa-std/backend-sastd.sa` 原生 `rsa_env_var`（`sa_env_get` +
   `sa_env_buffer_data/len` 读 registry 句柄）与
   `tools/rsa-std/backend-sys.sa` 解释器 `rsa_env_var`（读
   `/proc/self/environ` 扫 `KEY=`）同签名、同 `Result<String, VarError>`
   布局（tag 0 = Ok，1 = Err）；`tools/rsa-std/result.sa` 补 `is_ok`、
   `unwrap_or`（usize/VarError、String/VarError、usize/Box<dyn Error>）
   与 `to_string`；`tools/rsa-link.py` 补 6 条 MAP；
   `tools/rsa-e2e.sh` 加 `RSA_AN=hello` 夹具。另修 mir2sa 三处（详见
   §10）：phi-store 释放删掉、move_frees 的 slot veto（含 `^` 前缀）、
   phi-def store 用 `^` 移进 slot、清理区 switch 不再报 SwitchConflict。
   9 个 env 样例双通道全绿（`env_is_ok`、`env_q_len`、`env_match`、
   `env_q_unit`、`env_if_ok`、`env_missing_q`、`env_missing_match`、
   `env_unwrap_or`、`env_unwrap_or_missing`）；`an` 与 `env_unwrap_or`
   逐字节相同，已落地，原始 6 个 `scratch_an*.rsa` 仍留
   `examples/rsa-hold/` 作语料。
5. ~~**`&mut` 标量借、聚合类型取地址**~~ —— **已修，2026-12-03，见第 11 节**。
   修法：mir2sa 的 `ref_cell_ty` 对 `&mut` 标量也不再回落老 `&reg` 路径，
   改为物化单元格（与不可变借用同款），lower 在借用结束点（phase-5
   block/call ends、phase-3 merge ends、phase-4 loop ends、store 的
   `after`）把单元格拷回源寄存器（spill 的源同时刷新 spill 槽）。回归
   样例 10 个双通道全绿（`mut_borrow_scalar`、`mut_borrow_direct`、
   `mut_borrow_twice`、`mut_borrow_usize`、`mut_borrow_add`、
   `mut_borrow_spilled`、`agg_addr`、`arith_mul`、`arith_mul_neg`、
   `arith_sub`），全量 e2e 34/34。修时顺带挖出 `rsa_mul_checked` 的契约
   错配（见 §11）。

## 6. 本地提交（未推送）

```
059d849 rsa-spike: &mut field borrow cell + copy-back, e2e 38/38
6155e82 rsa-spike: &mut scalar borrow cell + copy-back, checked add/sub/mul, e2e 34/34
f62caa0 rsa-spike: record env landing commit c74dd54 in docs/rsa-REPORT.md
c74dd54 rsa-spike: env (REPORT sec5 item 4), 9 env samples dual-channel, e2e 24/24
eb30593 rsa-spike: enum niche discriminant + Ok tag, file/?/string e2e 15/15
91aeec5 rsa-spike: rsa_std result/string/arithmetic layer + argv + reject corpus
f18c644 rsa-spike: rsa_std fmt adapter + link/gate/e2e for .rsa -> .sa
370e5c1 rsa-spike: checkpoint minimax WIP on driver/emit before model switch to step-5 (committed by muse per user order)
```

## 7. 复现方式

```bash
cd /home/ctyun/sa_all/sarust
bash tools/rsa-e2e.sh            # 全链 + 双通道 + 逐字节比输出（15/15）
bash tools/rsa-e2e.sh -v hello   # 保留 /tmp/rsa-run/hello 供逐层看产物
```
产物落 `/tmp/rsa-run/<case>/`：gate.log / sars.log / mir.json / body.sa /
final.run.sa / final.native.sa / check.*.log / run.out / native.out。

## 8. 第 5 节 (1)(2) 落地记录（2026-12-03，ruili）

### 工作树核对
接手时工作树是脏的（在 91aeec5 之上，16 个文件改动 + 未跟踪样例），逐个核对
`git diff` 后确认：脏改动**已经是 (1)(2) 的实质实现**（sars 的
`enum_tag_info`、mir2sa 的 niche 判别与带 tag 聚合、`backend-sys.sa` 的
Err niche tag -1、`backend-sastd.sa` 的 argv 计数修正），是前一轮工人留下
的未提交工作——没有丢弃任何改动，全部保留并在此提交里落地。另有
`scratch_*.rsa` 一批草稿样例：`scratch_result` / `scratch_q` /
`scratch_file` / `scratch_ok` 分别改名成 `result_ok_usize` /
`result_parse_q` / `result_file_q` / `result_file_match` 并补齐 `.out`；
`scratch_fd` 是 `scratch_file` 的重复（只差一个空行）已删；
`scratch_an*.rsa`（6 个 env 样例）移入 `examples/rsa-hold/`，不进 e2e。

### 最小复现与修前失败证据（每条修前失败、修后通过）
- `result_ok_usize`：`Ok(7)` 丢 tag，修前判别读不到 Ok 臂；修后 `ok=7`。
- `result_parse_q`：`"42".parse::<usize>()?`，修前 `?` 后的判别失败；修后 `n=42`。
- `result_file_q`：`read_to_string("/tmp/rsa-fixture.txt")?` 打印 `len=`，
  修前跑 `sa run` 报 `InvalidInstruction`（niche 判别悬空标号，见 Bug A），
  且 `sa build` 报 `error: InvalidOperand`（字符串 panic，见 Bug D）；
  修后双通道 `len=17`。夹具由 `tools/rsa-e2e.sh` 每轮生成
  （`printf 'hello file world\n' > /tmp/rsa-fixture.txt`，17 字节）。
- `result_file_match`：match 消费 `Result<String, io::Error>`，修前
  `sa check` 报 `PhiStateConflict`（Bug B）与 `UseAfterMove`（Bug C）；
  修后双通道 `len=17`。
- 基线：11 个旧样例在整个过程里始终 11/11（`e2e-full2-20261203.log` 末尾
  15/15 含 4 个新样例）。

### 落地时修的四处（都在 mir2sa / rsa-std 内，未碰 sci，未碰 SAB）
- **Bug A — niche Discriminant 悬空标号**（`rsc/mir2sa/src/render.rs`、
  `layout.rs`）：判别链的 `br` 跳向了从未发出的标号（循环里先发 `br`
  后改 `next`）。改为预计算全部检查标号与唯一 fallback，每条 `br` 指
  向下一检查标号（末条指 fallback），全部标号按序发出；tag 值大于
  i64::MAX 时按有符号 i64 发（2^64-1 写作 -1），与 `backend-sys.sa`
  的 `store out+0, -1 as i64` 一致。
- **Bug B — 变体条件 Drop 的 PhiStateConflict**（`rsc/mir2sa/src/lower.rs`，
  新 helper `drop_is_variant_conditional`）：match 的 Err 臂 Drop 了
  Result 单元而 Ok 臂没有，合流点见 Consumed 对 Active。判定为“合流点
  是 Return 块、某块对该 place 算 Discriminant、某 SwitchInt 同时指向
  该 Drop 块与合流点、且该 switch 没有别的臂 Drop 此 place”时，Drop 臂
  只发注释不发 `!place`，由 `exit_frees` 在 Return 合流点一次性释放。
- **Bug C — 清理块 Discriminant 的 UseAfterMove**（`rsc/mir2sa/src/lower.rs`）：
  不可达的 unwind 清理块里对已被释放的 place 做 Discriminant 的 `load`
  会触发 UseAfterMove（Referee 会扫过 `return` 进入清理区）。不可达块
  里的 Discriminant 改为绑定 `dest = 0`（带 constmap 与 spill 槽镜像），
  清理区内的 switch 只靠常量走臂，不再读已释放的单元。
- **Bug D — 字符串 panic 被 `sa build` 拒**（`rsc/mir2sa/src/lower.rs`、
  `render_util.rs` 新 `resume_panic_code`）：`Term::Resume` 发的
  `panic("unwind-resume")` 能过 `sa check` 与 `sa run`，但 `sa build`
  报无位置的 `error: InvalidOperand`。二分定位：body 单独 build 亦报
  错 → `@show` 单独 build 报 → bb2 的 niche 判别原样搬进最小文件能
  build → `panic("unwind-resume")` 单独成函数时 check 过、build 报
  同错。改为数字码 `panic(17xx)`（1700 段，与 Unreachable 的 1600 段
  区分）。这是 mir2sa 侧的修法，sci 未动。

### 原生通道 `rsa_read_to_string`（`tools/rsa-std/backend-sastd.sa`）
run 通道的同名函数只在 `backend-sys.sa`，原生通道缺定义，`sa build`
报 `UnknownRegister: callee is not declared`。按 run 通道同 shape 补上，
走已导出的 fs 助手（`sa_std_fs_read_file` / `sa_fs_read_buffer_data` /
`sa_fs_read_buffer_len`）+ `alloc` + `sa_mem_copy`，造
String 记录 `{ptr, cap, len}` 与 Result 记录（16 字节）。两处子修正：
`sa_mem_copy(&b, &data, n)` → `sa_mem_copy(&b, data, n)`（`data` 已是
`&ptr`，再取 `&` 是借上加借）；三个 `store …, ^x as ptr` 改为普通
store（sa_std 与 mir2sa 的 body 里 store 操作数从不带 `^`）。

### 修后 e2e（2026-12-03，`/media/vdb/rsa-work/e2e-full2-20261203.log`）
`bash tools/rsa-e2e.sh`：**PASS=15 FAIL=0**，逐名如下（均为 run+build，
逐字节比输出）：
- 旧 11 个：argc（`argc=0`）、fmt_mix（`a5b`）、fmt_one（`5`）、
  fmt_two（`5 6`）、hello（`hello, rsa`）、reject_attr、reject_derive、
  reject_extcrate、reject_externcrate、reject_macro_rules、reject_proc
  （6 个拒绝样例均按预期响亮拒绝）。
- 新 4 个：result_ok_usize（`ok=7`）、result_parse_q（`n=42`）、
  result_file_q（`len=17`）、result_file_match（`len=17`）。
- mir2sa 单元测试：`cargo test -p mir2sa` **191 passed, 0 failed**（每处
  修复后均复测）。

### 剩余卡点与下一步（按 §5 顺序）
1. (3) 原生 argv 计数 0：`argc.channels` 仍只声明 run；用原生 `sa build`
   的 argc 样例带真实参数跑，定位是 out-param 前缀还是 registry 句柄语义。
2. (4) env：以 `examples/rsa-hold/scratch_an*.rsa` 为起始语料，实现
   rsa_std env 面（解释器缺 env 原语；原生 `sa_env_get` 需
   `sa_env_buffer_data/len`）。
3. (5) `&mut` 标量借 / 聚合取地址已知缺口：仍记账，未动。

## 9. 第 5 节 (3) 落地记录（2026-12-03，ruili）

### 结论先行
(3) 的代码修复其实已经在 eb30593 里随 (1)(2) 落地了（第 8 节记的 argv 计数修
正），本轮做的是：复现确认、单变量定位、把 `argc.channels` 从只声明 run
改为 `run native`、全量回归 15/15。本轮没有改任何 `.sa` / `.rs` 代码，只改
了一个文件：`examples/rsa/argc.channels`（`run` → `run native`）。本地提交
到 rsa-spike（不推）。

### 最小复现与修前失败证据
- 以 91aeec5 的 `backend-sastd.sa`（把 eb30593 版临时换回旧版，只测 argc，
  随后立即恢复）重建原生 argc：无参 `argc=0`，带 `alpha beta` 仍 `argc=0`，
  带 `a b c d` 仍 `argc=0`——修前失败复现。
- 以 eb30593 版重建原生 argc：无参 `argc=0`，`alpha beta` → `argc=2`，
  `one` → `argc=1`，`a b c d` → `argc=4`，带空格的单参 `x y` → `argc=1`
  （cmdline 按 NUL 分隔，空格不拆分，正确）。run 通道同口径：`sa run`
  带 `alpha beta` 得 `argc=2`，无参得 `argc=0`。

### 定位：两个各自充分的 bug（单变量回退实验）
都在 `tools/rsa-std/backend-sastd.sa` 的 `@rsa_env_args` 里，91aeec5 →
eb30593 的 diff 可见：
- (a) 计数循环丢增量：旧 `L_NA_CINC` 在 NUL 非末尾时跳 `L_NA_CNEXT`，从不
  执行 `c = add c, one`。只把这一处改回旧版，原生带参跑复现 `argc=0`
  （`alpha beta` 与 `a b c d` 均为 0）。
- (b) 路径长度 `bpl = 21`：`/proc/self/cmdline` 是 18 字节，旧版拷 21 字节
  且 `path_len` 传 21，打开失败走 EMPTY 分支，`n = 0`。只把这一处改回
  21，原生带参跑同样复现 `argc=0`。
- 排除 (c)：`sa_fs_read_buffer_data` 的声明 `-> ptr` 还是 `-> &ptr`——只改
  回 `-> ptr`，原生带参计数仍正确（2 / 4）。也不是 out-param 前缀：
  `&_hc` 与已通的文件样例完全相同；也不是 registry 句柄语义：同一调用链
  在文件样例上双通道绿，且 argv 计数随实参变化，证明 open → handle →
  data/len → 计数整条链都通。
- 顺带：旧版的 walk 也有两处错（`base = 16` 应为 0，`at` 应为偏移 16 而不是
  指针），eb30593 一并修了；但 rsa 目前只映射了 `args()` 与
  `Args::count`，没有映射 `next()`，迭代取参不在子集内，本轮未展开验证。

### 环境插曲（已解决，记下来免得后人再踩）
- root 下的系统 cargo 读不懂 `Cargo.lock` v4（报需要
  `-Znext-lockfile-bump`），真正的 nightly 1.102.0 在 ctyun 名下
  （`/home/ctyun/.rustup/toolchains/nightly-...`）。本轮全部构建都以
  ctyun 身份跑（`su ctyun`，PATH 加 `/home/ctyun/.cargo/bin`）。
- `sa build` 要调 `zig cc`，zig 在 `/home/ctyun/.local/zig-0.17.1/zig`，
  不在默认 PATH 里，构建时要把该目录加进 PATH。
- 全量 e2e 第一次跑 9 个原生构建全败：`zig cc` 报
  `checking cache failed: manifest_create AccessDenied`。原因是
  `/home/ctyun/.cache/zig` 里混进了 85 个 root 拥有的缓存文件（`h/` 下的
  manifest 与 `o/` 下的 `.o`，2026-12-03 各时段由 root 跑构建时留下），
  ctyun 身份的 zig 写同 hash 的缓存路径时被拒。直接调 `zig cc` 能成是因
  为命令行不同、hash 不同、没撞上。解决：构建时设
  `ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache-rsa`（ctyun 自有目录），不再撞
  root 的缓存。以后若再以 root 跑 `sa build`，请勿用 ctyun 的 HOME/缓存，
  否则会再次污染。

### 修后 e2e（2026-12-03，`/media/vdb/rsa-work/e2e-argc3-20261203.log`）
`bash tools/rsa-e2e.sh`（ctyun 身份，PATH 含 zig 与 nightly cargo，
`ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache-rsa`）：**PASS=15 FAIL=0**，逐名如下：
- argc（`argc=0`，双通道；另手工带参验证：`alpha beta` → 2，`a b c d` →
  4，`one` → 1）、fmt_mix（`a5b`）、fmt_one（`5`）、fmt_two（`5 6`）、
  hello（`hello, rsa`）、reject_attr、reject_derive、reject_extcrate、
  reject_externcrate、reject_macro_rules、reject_proc（6 个拒绝样例均按预期
  响亮拒绝）、result_ok_usize（`ok=7`）、result_parse_q（`n=42`）、
  result_file_q（`len=17`）、result_file_match（`len=17`）。
- mir2sa 单元测试：`cargo test -p mir2sa` **191 passed, 0 failed**（本轮未
  改 Rust 代码，复测仅作回归确认）。

### 剩余卡点与下一步（按第 5 节顺序）
1. (4) env：以 `examples/rsa-hold/scratch_an*.rsa` 为起始语料，实现
   rsa_std env 面（解释器缺 env 原语；原生 `sa_env_get` 需
   `sa_env_buffer_data/len`）。
2. (5) `&mut` 标量借 / 聚合取地址已知缺口：仍记账，未动。
3. (3) 的 Args 迭代（`next()`）不在子集映射内；若以后要支持，先补映射与
   迭代样例，再验证 walk 记下的 `(ptr, len)` 对。
## 10. 第 5 节 (4) 落地记录（2026-12-03，ruili）

### 结论先行
(4) env 已修，提交 c74dd54（本地提交，未推送）。9 个 env 样例双通道全绿；
全量 e2e **PASS=24 FAIL=0**（基线 15 + env 9）；mir2sa 单元测试 **194 passed,
0 failed**（基线 191 + 本轮新增 3 个：清理区 switch、move_frees 跳过
spill-stored、`^` spill-stored）。本轮工作由主会话 env 子代理与一个中继巡查
cron 子代理在同一棵树上先后完成——cron 子代理在 cron 超时处停下，未提交、未
更新 REPORT；本轮把两边的工作合在一起验证后一次落地。其中
`env_unwrap_or` / `env_unwrap_or_missing` 两个样例与 `to_string` /
`unwrap_or_string` / `unwrap_or_usize_boxerr` 三个 helper 是 cron 子代理的
增量（主代理上轮明确决定暂不实现这三个 helper）；其余部分两边均有参与，
无法再逐行区分归属，以本次全量验证（e2e 24/24、mir2sa 194/194）为准。

### 最小复现与修前失败证据
起始语料 `examples/rsa-hold/scratch_an*.rsa`（6 个），修前：
- an：mir2sa 报 `SwitchConflict`（bb9，清理块里对 bool drop-flag `_7` 的
  SwitchInt，多个 const 赋值导致 const 无法解析）；
- an2–an6：link 报未映射的 env callee（`std_env_var_str` 等）。
最小复现日志 `/media/vdb/rsa-work/env-repro-20261203.log`。实现
`rsa_env_var` 后，原生通道先通 **7/7**
（`/media/vdb/rsa-work/env-native3-20261203.log`），双通道初跑 5/7
（`/media/vdb/rsa-work/env-dual3-20261203.log`）：`env_q_len` 与
`env_missing_q` 在 run 通道报 `error: InvalidAddress`，run.out 为空。

### 定位：返回槽的释放（return-slot release）
二分：把 `env_q_len` 的 main 改成丢弃 `show()` 返回值（只打印 `done`），
run 通道通过；在 main 里直接写 `Ok(42).unwrap_or(0)` 也通过——helper、
`?` 路径与 `show()` 本身在 run 通道都没问题，故障在 `show()` 的返回路
径：调用方读回返回的记录时才出事。`show()` 的 Ok 臂（body.sa L_bb6）：
`_0_v1 = _agg_bb6; store _0_spill+0, _0_v1 as ptr; !_0_v1`——把指针存进
返回槽后立刻释放了返回槽聚合体；join 块 L_bb7 再从槽里 load 出指针返回，
调用方读的是一块已释放的内存：解释器报 InvalidAddress，原生 build 只是
因为释放后的字节还在才碰巧通过。证据：只删 `!_0_v1` 这一行，`sa check`
仍过，`sa run` 打印 `5`。基线样例从未在 run 通道读过返回的堆记录
（`result_parse_q` / `result_file_q` / `env_q_unit` 的 main 都丢弃了
`show()` 的返回值），所以这个问题一直没被练到。

释放的来源是 mir2sa 的 phi-def store（`rsc/mir2sa/src/lower.rs`，约 985
行处）：“值已经进了槽，dest 死了”，在 store 后补 `!d`。旧注释称解释器
会把 ptr store 的源标成 interior、释放是 no-op——对 slot store 这是错的。
修法分三步，都在 mir2sa 内，未碰 sci、未碰 SAB：
1. 删掉 phi-store 后的 `!d` 释放（lower.rs；同时删掉只为它服务的
   `mentions()`，后在第 3 步以修正版恢复）。
2. `drop.rs` 的 `move_frees` 加 slot veto：凡是存进 `*_spill` 槽的寄存器
   都不得在 def 块末释放（值经由槽逃出块外，join/return 还要读）。
3. 但只删释放会漏：`result_parse_q` 的 `show()` 在 `sa check` 报
   `MemoryLeak`（`_0_v0` 在 return 处仍 Active）——旧释放对“调用方丢弃
   返回值”的样例是必需的。正确形态是把值**移**进槽：phi-def store 在
   def 死于 store 之后时写 `store <slot>+0, ^<d> as <ty>`（Assign 臂用
   `phi_def_dead_after` 判定块内无后用；Call 臂的 dest 由终结调用绑定，
   后继只读槽，直接移）。`^` 让寄存器变 Consumed（检查通过），分配仍归
   槽所有，join load、return、调用方依次接手。手工验证：把
   `result_parse_q` 与 `env_q_len` 的 final.run.sa 里两处 `_0` store 改
   成 `^`，`sa check` 通过，`sa run` 打印 `n=42` / `5`。
4. 第 3 步又引出一次回归：`move_frees` 的 slot 扫描不认 `^` 前缀，
   `^_0_v1` 通不过 `is_reg`，veto 失效，`!_0_v1` 被重新补出来，
   `env_q_len` 的 run 通道再次 InvalidAddress。修法：slot 扫描先剥
   `^` 再判断（drop.rs），并补单元测试 `move_frees_skips_caret_spill_stored`。
   另补的单元测试：`cleanup_region_switch_conflict_is_quiet`（main.rs，
   `an` bb9 的清理区 switch 不再计 UNSUPPORTED）。

落地时顺手修的三处 Referee 问题（都在 rsa-std 内）：
- `@rsa_unwrap_or_usize_varerror` 的 PhiStateConflict：merge 块释放
  `!_a1`，但 Err 臂已把 `_a1` 移进 `v`（Consumed），Ok 臂仍是 Active——
  改成只在 Ok 臂释放 `_a1`，merge 后不再释放。
- 原生 `@rsa_env_var` 的 InteriorPtrEscape：跨 FFI 边界的指针参数须有
  InteriorPtr 来源，调用改成 `sa_env_get(&bp, bl)`（借用视图形式，与
  `@rsa_read_to_string` 传 `&bp` 给 `sa_std_fs_read_file` 同款）。
- run 通道 `@rsa_env_var` 的 PhiStateConflict：`k = i` / `k = vstart`
  的 plain move 会消费源，merge 时一侧 Consumed 一侧 Active——改成
  `k = add i, zero` / `k = add vstart, zero`（地址拷贝惯用法）。

### 落地内容（文件级，相对 HEAD b6fad04）
- `tools/rsa-std/backend-sastd.sa`（+53）：`sa_env_get` /
  `sa_env_buffer_data` / `sa_env_buffer_len` 三条 extern 声明；原生
  `@rsa_env_var`：handle 为 0 走 Err（tag 1，VarError 记录
  NotPresent = 0），否则读 buffer 拷进新 String 记录，走 Ok（tag 0）。
- `tools/rsa-std/backend-sys.sa`（+200）：解释器 `@rsa_env_var`：
  `sys_read_file` 读 `/proc/self/environ`（解释器自身进程的环境块），
  扫 NUL 分隔的 `KEY=VALUE` 条目找 `KEY=` 前缀；命中拷值成 String
  走 Ok，未命中走 Err。句柄不释放（与已有的 fs 读缓冲同款，见下）。
- `tools/rsa-std/result.sa`（+127）：`@rsa_result_string_is_ok`
  （tag == 0）、`@rsa_unwrap_or_usize_varerror`（Ok tag 为 niche 值
  -2）、`@rsa_str_to_string`（拷字节成新 String 记录）、
  `@rsa_result_unwrap_or_string`（Ok 移出 String 记录；Err 返回
  default 的新拷贝，不与调用方的 default 记录重释放）、
  `@rsa_result_unwrap_or_usize_boxerr`（Ok tag 0，Err 侧永不到达）。
- `tools/rsa-link.py`（+6）：MAP 加 `std_env_var_str`、
  `..._is_ok`、`..._unwrap_or`（usize/VarError）、`..._to_string`、
  `..._unwrap_or`（String/VarError）、`..._unwrap_or`
  （usize/Box<dyn Error>）。
- `tools/rsa-e2e.sh`（+1）：`export RSA_AN=hello`（env 样例夹具，len 5）。
- `rsc/mir2sa/src/lower.rs`（+197/−43）：phi-store 释放删除、清理区
  switch 静默（`cleanup_switch`）、`^` 移进 slot
  （`phi_def_dead_after` + 恢复的 `mentions` / `operand_mentions` /
  `place_mentions`）。
- `rsc/mir2sa/src/drop.rs`（+95）：move_frees 的 slot veto（含 `^`
  前缀剥离）与两个单元测试。
- `rsc/mir2sa/src/main.rs`（+23）：清理区 switch 单元测试。
- `examples/rsa/` 新增 9 个 env 样例（各 .rsa/.out/.channels 三件，
  channels 全是 `run native`）：`env_is_ok`、`env_q_len`、
  `env_match`、`env_q_unit`、`env_if_ok`、`env_missing_q`、
  `env_missing_match`、`env_unwrap_or`、`env_unwrap_or_missing`
  （后两个用 `RSA_NEVER_SET_XYZ` 测缺失路径与 fallback）。

### 修后 e2e（2026-12-03，`/media/vdb/rsa-work/env-full3-20261203.log`）
`bash tools/rsa-e2e.sh`（ctyun 身份，PATH 含 zig 与 nightly cargo，
`ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache-rsa`）：**PASS=24 FAIL=0**，逐名如下：
- argc（`argc=0`）、env_if_ok（`ok`）、env_is_ok（`ok=true`）、
  env_match（`len=5`）、env_missing_match（`err`）、env_missing_q
  （`0`）、env_q_len（`5`）、env_q_unit（`set=5`）、
  env_unwrap_or_missing（`8`）、env_unwrap_or（`5`）、fmt_mix
  （`a5b`）、fmt_one（`5`）、fmt_two（`5 6`）、hello（`hello, rsa`）、
  reject_attr、reject_derive、reject_extcrate、reject_externcrate、
  reject_macro_rules、reject_proc（6 个拒绝样例均按预期响亮拒绝）、
  result_file_match（`len=17`）、result_file_q（`len=17`）、
  result_ok_usize（`ok=7`）、result_parse_q（`n=42`）。
- mir2sa 单元测试：`cargo test -p mir2sa` **194 passed, 0 failed**
  （`/media/vdb/rsa-work/mir2sa-test-env3.log`）。
- `an`（`examples/rsa-hold/scratch_an.rsa`）单测：gate、sars、
  mir2sa 全过，**UNSUPPORTED=0**，body.sa 里 bb9 为 cleanup-region
  switch 注释；它与 `env_unwrap_or.rsa` 逐字节相同，已随
  `env_unwrap_or` 落地。

### 剩余卡点与下一步（按第 5 节顺序）
1. (5) `&mut` 标量借 / 聚合取地址已知缺口：仍记账，未动。
2. run 通道 `rsa_env_var` 不释放 env 缓冲句柄（与已有的 fs 读缓冲同款，
   从不释放；记账，不扩范围）。
3. inline-asm 的 phi-def store 仍是 plain store（rsa 子集到不了 asm，
   未改；与 Assign/Call 两臂同形，以后若有 asm 样例再处理）。
4. REPORT 已归档进仓库 `docs/rsa-REPORT.md`（本次提交一起落地；原件仍在
   `/media/vdb/rsa-work/REPORT.md`，以后落地时同步刷新归档副本）。

## 11. 第 5 节 (5) 落地记录（2026-12-03，ruili）

### 结论先行
(5) `&mut` 标量借与聚合取地址已修，提交 6155e82（本地提交，未推送）。10 个
新样例双通道全绿；全量 e2e **PASS=34 FAIL=0**（基线 24 + 本轮 10）；
mir2sa 单元测试 **195 passed, 0 failed**（基线 194 + 本轮新增 1 个
`mut_refcell_parse`）。修时顺带挖出并修掉一个静默错答案：`rsa_mul_checked`
的契约错配（`6 * 7` 印出堆指针），并补了 `rsa_add_checked` /
`rsa_sub_checked`。

### 最小复现与修前失败证据
样例 `examples/rsa/mut_borrow_scalar.rsa`（`bump(&mut n)` 把 41 改成 42，
再读回打印，期望 `n=42`），修前：
- gate 过，sars 过，mir2sa UNSUPPORTED=0，link 双通道过，`sa check` 过；
- `sa run` 报 `error: InvalidAddress`，run.out 为空，FAIL at=run-diff。
日志 `/media/vdb/rsa-work/mutborrow-repro-20261203.log`。同一样例把
`*x = 42` 换成 `*x = *x + 1` 时先卡在另一处：link 拒 `sa_num_add_checked`
未映射（见后文 checked 算术一节）——这是独立的缺口，不是借用本身的问题。
对照样例 `examples/rsa/agg_addr.rsa`（`&mut Pair` 只读穿透，期望 `a=7`）
修前就双通道全绿。

### 定位：为什么标量失效、聚合有效
`body.sa` 的 main 里，标量 `_1 = 41`（寄存器握的是值），`&mut` 借用落在
`_3 = &_1`：解释器把“对寄存器的 borrow”直接 coerce 成值本身，`_3` 变成
地址 41；`bump` 里 `store _1+0, 42 as i32` 向地址 41 写，InvalidAddress。
聚合 `_1 = _agg_bb0`（寄存器握的是堆缓冲地址），同样的 `_3 = &_1` 交出的
就是真地址，`get_a` 里 `load _1+0 as i32` 读到 7。根因在 mir2sa：
`render_util::ref_cell_ty` 只放行不可变借用（`mut_` 直接 return None），
`&mut` 标量回落老 `&reg` 路径；不可变借用走物化单元格（`_refcell_` alloc
+ store + add）是因为 borrowck 保证借用期间不写，copy-in 精确；`&mut`
借用只做 copy-in 不够——调用方写穿单元格后，源寄存器还握着旧值，后读会
读到旧值（`n` 仍是 41），所以必须在借用结束时拷回。

### 修法（文件级，相对 HEAD f62caa0）
都在 mir2sa 内，未碰 sci、未碰 SAB：
- `rsc/mir2sa/src/render_util.rs`：`ref_cell_ty` 删掉 `mut_` 门（签名随之
  去掉 `mut_` 参数），`&` 与 `&mut` 标量整局部借用都物化单元格。
- `rsc/mir2sa/src/render.rs`：调用点随之改签名；注释更新，说明拷回在
  lower 层做。
- `rsc/mir2sa/src/lower.rs`（+126/-5）：新增 `MutCellMap`（borrower ->
  (source, cell, SA 类型））、`parse_mut_refcell`（从渲染文本的
  `// mut-borrow` 三元组反解出 borrower/source/cell/type）、
  `mut_copyback_lines`（借用结束后的拷回行）；Assign 臂在 `render_rvalue`
  返回后解析并登记；拷回点五处：phase-5 block ends 与 call ends（经
  `join_end_lines`，两次注入——工作副本与最终输出各一次）、phase-3 merge
  ends、phase-4 loop ends、store 的 `after`（借用死于该 store 时）。拷回
  顺序是先 `!borrower`（源解锁）再 `source = load cell+0 as <ty>`；spill
  的源同时刷新 spill 槽（`store <slot>+0, <source> as <ty>`），因为 spill
  读走槽、`&` 借用读寄存器，两边必须一致。
- 不拷回的两处（有意）：phase-1 Drop 结束点——源随后就被 `!place` 释放，
  拷回无意义；store 的 `before` 结束点——随后的 store 直接写源，拷回会被
  覆盖（标量是全量写）。
- `rsc/mir2sa/src/main.rs`（+27）：单元测试 `mut_refcell_parse`
  （`// mut-borrow` 三元组解析成功、不可变借用与非借用返回 None）。

### 回归样例（10 个，全部双通道 run+build）
- `mut_borrow_scalar`：`bump(&mut n)` 改写后读回，`n=42`。
- `mut_borrow_direct`：同函数内 `let p = &mut n; *p = 42;`，`n=42`
  （store `after` 拷回点）。
- `mut_borrow_twice`：同一局部连续两次 `bump(&mut n)`，`n=42`。
- `mut_borrow_usize`：`usize` 标量，`n=7`。
- `mut_borrow_add`：`*x = *x + 1`，`n=42`（checked add，见下节）。
- `mut_borrow_spilled`：先 `let m = n;`（源因此 spill）再借用改写，
  `n=42 m=41`，body.sa 里拷回两行都在（寄存器重绑 + spill 槽刷新）。
- `agg_addr`：`&mut Pair` 只读穿透对照，`a=7`（老路径本来就通，修后仍通）。
- `arith_mul`：`6 * 7`，`m=42`；`arith_mul_neg`：`-6 * 7`，`m=-42`
  （有符号路径）；`arith_sub`：`10 - 3`，`m=7`。

### 顺带修的 checked 算术：`rsa_mul_checked` 契约错配
`arith_mul` 修前（`rsa_mul_checked` 还是 pair 版时）：link 映射成功，
`sa check` 过，`sa run` 印出 `m=2024162384`——一个堆指针截断成 i32。
根因：mir2sa 把 `AddWithOverflow` / `SubWithOverflow` /
`MulWithOverflow` 降成 `dest = call @sa_num_*_checked(a, b)`，按
sa_std（`sci/sa_std/core/num/num.sai`）的契约 `(i64, i64) -> i64` 返回值
本身、溢出 trap；但 rsa-std 的 `@rsa_mul_checked(a: u64, b: u64) -> ptr`
返回一个 16 字节 `[product][flag]` pair 的指针，调用方把它当值用，从未
被样例练到。修法（`tools/rsa-std/result.sa` + `tools/rsa-link.py`）：
- 三个 helper 统一改成 `(i64, i64) -> i64`、返回值本身、溢出
  `panic(1801/1802/1803)`（add/sub/mul 各一码）；MAP 补
  `sa_num_add_checked` / `sa_num_sub_checked` 两条（mul 的那条早有）。
- add：同号且和异号即溢出；sub：异号且差异号即溢出；mul：`a == 0` 不溢出，
  `a == -1` 时当且仅当 `b == MIN`（用 `p == b && b != 0` 判定，不写 MIN
  字面量、不做 `sdiv MIN, -1`），其余用有符号 `sdiv` 验算
  `p / a != b`（`sdiv`/`slt` 是 SA 文档列出的有符号指令；裸 `div` 的符号
  未定义，不用）。
- 溢出 trap 验证（探针在 `/tmp/rsa-overflow/`，不在语料里——它们注定失败，
  不进 e2e）：`i64::MAX + 1` / `i64::MIN - 1` / `2^62 * 4`，字面量直接写会
  被 rustc 常量折叠拒掉（`this arithmetic operation will overflow`），改
  用函数返回值作运行时输入；解释器通道在 helper 内的 `add/sub/mul` 指令处
  先 trap（exit 134，`integer does not fit in destination type`），原生通
  道走到 `panic`：`PANIC: code=1801`（exit 137）、`code=1802`（exit 138）、
  `code=1803`（exit 139），三路无输出。日志
  `/media/vdb/rsa-work/mutborrow-overflow-20261203.log`。
- 诚实记录：i32 操作数以 64 位寄存器进 helper，检查跑在 i64 上——i32 溢出
  但 fits in i64 的情形不 trap，与原生通道（同一调用进 Zig helper）完全一
  致，不是本轮引入的差异。

### 落地内容（文件级，相对 HEAD f62caa0，提交 6155e82）
- `rsc/mir2sa/src/lower.rs`（+126/-5）：拷回表、解析、拷回行、五处结束点。
- `rsc/mir2sa/src/render_util.rs`（+11/-9）：`ref_cell_ty` 放行 `&mut`。
- `rsc/mir2sa/src/render.rs`（+7/-4）：调用点与注释。
- `rsc/mir2sa/src/main.rs`（+27/-0）：`mut_refcell_parse` 单元测试。
- `tools/rsa-std/result.sa`（+78/-22）：三个 checked helper 重写为值契约。
- `tools/rsa-link.py`（+5/-2）：MAP 补 add/sub 两条。
- 样例 10 个新文件对（`.rsa` + `.out`）：见回归样例一节。
全量验证：`bash tools/rsa-e2e.sh` PASS=34 FAIL=0
（`/media/vdb/rsa-work/e2e-full3-20261203.log`）；mir2sa 单元测试
195 passed, 0 failed（`/media/vdb/rsa-work/mutborrow-test2-20261203.log`）。

### 剩余卡点与下一步
- §5 五条至此全部修完。(5) 的未练形态（诚实记账，非阻塞）：循环体内
  的 `&mut` 借用（phase-4 loop end 已接拷回，但无样例覆盖）、跨块借用
  （借用在 A 块创建、在 B 块的调用里用完——phase-5 的 def-block end 只
  覆盖块内用完的形状，跨块的结束点未确认，按现有结束点推断可能报
  BorrowConflict（响亮失败），需复现确认）、`&mut` 字段借用——**已修，2026-12-03，见第 12 节**。下一步：任一形态
  先写最小复现，再决定是否修。
- checked 算术的 i32 溢出不 trap（见上节），与原生通道一致，留作已知限制。
- 建议下一步（按 BRIEF 的 CLI 面）：把循环体内或跨块的 `&mut` 借用、或文件/Result 面的
  样例继续做深；或先请 muse 验收本轮 059d849 再开下一条。

## 12. &mut 字段借用落地记录（2026-12-03，ruili）

### 结论先行
第 11 节记账的 `&mut` 字段借用已修，提交 059d849（本地提交，未推送）。4 个
新样例双通道全绿；全量 e2e **PASS=38 FAIL=0**（基线 34 + 本轮 4）；
mir2sa 单元测试 **195 passed, 0 failed**（与基线持平，未新增测试函数，
`mut_refcell_parse` 已扩展覆盖字段三元组）。

### 最小复现与修前失败证据
样例 `examples/rsa/mut_borrow_field.rsa`（`bump_a(&mut p.a)` 把 7 改成 42，
再双字段打印，期望 `a=42 b=2`），修前：
- gate 过，sars 过，mir2sa UNSUPPORTED=0，link 双通道过，`sa check` 过；
- `sa run` 报 `error: InvalidAddress`，run.out 为空，FAIL at=run-diff。
日志 `/media/vdb/rsa-work/mutborrow-field-repro-20261203.log`。

### 定位：字段借用走老路径，借用结束的释放使聚合缓冲失效
单变量探针（探针文件已删、结论留档；修后 10 个形状全绿，日志
`/media/vdb/rsa-work/mutborrow-field-postfix-20261203.log`）：
- 探针 A：`bump_a(&mut p.a)` 后只打印常量 `done`——PASS。调用本身没错。
- 探针 B：`bump_b(&mut p.b)`（offset 4）后双字段打印——FAIL，InvalidAddress。
- 探针 C：`bump_b(&mut p.b)` 后只打印 `done`——PASS。写穿本身没错。
- 探针 D：函数内 `let q = &mut p.b; *q = 9;` 后双字段打印——FAIL。
- 探针 E：不可变 `let r = &p.a;` 后分两次单字段打印——PASS。
- 探针 F/G：`&mut p.b` 写穿后单字段读回 `b=9`——PASS（调用形与直接形）。
- 探针 H：无任何 `&mut`，`println!("a={} b={}", p.a, p.b)`——FAIL。
  决定性证据：失败与 `&mut` 本身无关，只与“借用结束后双字段同打”有关。
- 探针 I：`&mut p.b` 写穿后单读 `p.a`——PASS。
- SA 层最小复现（`/tmp/sa-bang/`，手写 .sa，不进语料）：X3——借缓冲基
  址、释放、再读缓冲，`error: InvalidAddress`；X1/X2 跨块同错；`h_shape`
  复现 H 的完整形状；W1（去掉块 2 的解引用）通过，W2（块 2 改现场算地址）
  与 W3（把释放移到解引用之后）仍错——错在借用结束的释放，不在元组、
  不在跨块、不在释放点位置。
根因在 mir2sa：字段借用不进 `ref_cell_ty` 的整局部门——`off != 0` 直接
return None（`p.b`），`off == 0` 时基类型 `Pair` 不是标量也 return None
（`p.a`）——回落老 `&reg` / `field_addr` 路径，借用人直接握着聚合堆缓冲
的基址或基址+偏移；借用结束的 `!借用人` 使该缓冲失效，后读任一字段都
报 InvalidAddress。`&mut` 的写穿本身是对的（探针 F/G 写穿后单读正确），
错的是借用人的地址与聚合缓冲别名。

### 修法（文件级，相对 HEAD e6631d4，提交 059d849）
与第 11 节的标量修法同形：字段借用也物化私有单元格，借用人只握单元格
地址；`&mut` 在借用结束时把单元格拷回基址+偏移。都在 mir2sa 内，未碰
sci、未碰 SAB：
- `rsc/mir2sa/src/render_util.rs`（+74）：新增 `ref_field_cell_ty`
  （门：标量字段类型、基类型是聚合、非引用非 buf、无 deref 链、无第二偏
  移；偏移取 MIR Ref 的 `off`）与 `field_cell_lines`（`alloc` + 从基址+偏
  移 `load` 进单元格 + `store` + `borrower = add cell, 0`）。
- `rsc/mir2sa/src/render.rs`（+35）：Ref 的字段精度臂（`off != 0`）与
  整局部回落臂（`off == 0`）在老路径前先查 `ref_field_cell_ty`，命中则
  发单元格；`&` 与 `&mut` 都物化（不可变借用只拷入，借用期不可写，精确）。
- `rsc/mir2sa/src/lower.rs`（+141/-33）：`parse_mut_refcell` 改五元组，
  接受字段三元组的可选 `load` 行（`_v = load base+off`），返回
  （borrower, source, cell, type, field offset）；`MutCellMap` 值改四元组；
  `mut_copyback_lines` 按偏移分支：无偏移沿用寄存器重载，有偏移发
  `cell_cb = load cell+0` + `store base+off, cell_cb`（基 spill 时先从
  spill 槽重载基址）。
- `rsc/mir2sa/src/main.rs`（+21）：`mut_refcell_parse` 扩展，字段三元组
  解析出 `Some(4)`。
修后 body.sa（`mut_borrow_field`）：`_refcell_bb0_0 = alloc 8`、
`_v = load _1+0`、`store cell+0, _v`、`_3 = add cell, 0`；调用结束
`!_3` 后 `_cb = load cell+0`、`store _1+0, _cb` 拷回；bb1 的两个不可变
字段借用也各成单元格。

### 回归样例（4 个，全部双通道 run+build，修前皆 FAIL）
- `mut_borrow_field`：`bump_a(&mut p.a)` 改写后双字段读回，`a=42 b=2`。
- `mut_borrow_field_b`：`bump_b(&mut p.b)`（offset 4），`a=7 b=9`。
- `mut_borrow_field_direct`：函数内 `let q = &mut p.b; *q = 9;`，
  `a=7 b=9`（store 的 `after` 拷回点）。
- `two_field_read`：不可变双字段同打 `a=7 b=2`（定位时发现的同根形状，
  同门修复）。

### 落地内容（文件级，相对 HEAD e6631d4，提交 059d849）
- `rsc/mir2sa/src/render_util.rs`（+74）：`ref_field_cell_ty`、
  `field_cell_lines`。
- `rsc/mir2sa/src/render.rs`（+35）：两处查门与单元格发射。
- `rsc/mir2sa/src/lower.rs`（+141/-33）：五元组解析、拷回分支、注册。
- `rsc/mir2sa/src/main.rs`（+21/-0）：`mut_refcell_parse` 字段用例。
- 样例 4 个新文件对（`.rsa` + `.out`）：见回归样例一节。
全量验证：`bash tools/rsa-e2e.sh` PASS=38 FAIL=0
（`/media/vdb/rsa-work/e2e-full4-20261203.log`）；mir2sa 单元测试
195 passed, 0 failed（`/media/vdb/rsa-work/mutborrow-field-test-20261203.log`）。
修后 10 形状全绿日志：`/media/vdb/rsa-work/mutborrow-field-postfix-20261203.log`。

### 剩余卡点与下一步
- §5 五条至此全部修完；第 11 节的三项未练形态现余两项（诚实记账，非阻塞）：
  循环体内的 `&mut` 借用（phase-4 loop end 已接拷回，但无样例覆盖）、跨块
  借用（借用在 A 块创建、在 B 块的调用里用完——phase-5 的 def-block end 只
  覆盖块内用完的形状，跨块的结束点未确认，按现有结束点推断可能报
  BorrowConflict，需复现确认）。下一步：任一形态先写最小复现，再决定是否修。
- 本轮门的边界（有意不扩，留作已知限制）：嵌套字段借用（`off2 != 0`，
  如 `p.inner.x`）与 deref 链（`&mut (*p).a`）仍走老路径；聚合类型字段本身
  的借用（`&mut p.inner`，字段类型非标量）仍走老路径；以上形状未做复现，
  需用时另起。
- checked 算术的 i32 溢出不 trap（见 §11），与原生通道一致，留作已知限制。

## 13. 循环体内 &mut 借用落地记录（2026-12-03，ruili）

### 结论先行
- 循环体内 `&mut` 借用修完：定性提交 b4155ca（样例先入仓），修复提交
  396b46d（`rsc/mir2sa/src/phi.rs` +60，本地提交、不 push）。
- 修前/修后同一批样例同一跑法：修前 PASS=0 FAIL=2（`InvalidAddress`），
  修后 PASS=3 FAIL=0；全量 e2e PASS=41 FAIL=0，mir2sa 单元测试 197/197。

### 最小复现与修前失败证据
- 样例（b4155ca 入仓，`examples/rsa/`）：`mut_borrow_loop`（循环体内
  `bump(&mut n)`，`n=42 i=3`）、`mut_borrow_loop_ctl`（借用在循环前创建、
  循环体内使用，同值 `n=42 i=3`）、`mut_borrow_cross_block`（跨块借用，
  `n=42`）。
- b4155ca 定性时：loop 双通道皆败（解释器 `InvalidAddress`、原生
  SIGSEGV）；loop_ctl 同样双通道败，说明不是“循环体内创建”特有，而是
  “循环携带变量（phi）的借用”问题；cross_block 当时已 PASS。
- 本轮修前复核（同一跑法，`git stash` 撤掉修复后跑）：
  `bash tools/rsa-e2e.sh mut_borrow_loop mut_borrow_loop_ctl` →
  `PASS=0 FAIL=2`，日志见 `InvalidAddress`
  （`/media/vdb/rsa-work/loop-phi-failbefore-20261203.log`）。
  修后同一批加 cross_block：`PASS=3 FAIL=0`（`n=42 i=3` / `n=42 i=3` /
  `n=42`）。

### 定位：phi 临时量存的是值，不是地址
- 循环携带变量在 mir2sa 里以 phi 形态出现；`rewrite_rvalue` 对
  `&__PHI__:_1` 的旧路径是先 `load` 出值放进 `_phi_bbN_M` 临时量，再
  `&temp`。但 render 把 `&reg` 降为值本身作地址（解释器把 `&reg` 强制
  当地址、链接器的 `&` → `add` 改写保留该含义），于是被调函数的首次
  load 拿到的地址就是数值本身，trap `InvalidAddress`；原生通道则
  SIGSEGV。
- 值的规范地址是它的 spill 槽：直接借槽本身，不 load。链接器的 `add`
  改写把结果标为 interior，借用结束的释放是 no-op，槽活到函数出口的
  free，不会像字段借用那轮一样被提前释放。

### 修法（文件级，相对 HEAD b4155ca，提交 396b46d）
- `rsc/mir2sa/src/phi.rs`（+60）：`rewrite_rvalue` 的 `Ref` 分支里，标量
  phi 基、整位 plain 借用（`ty != "ptr"` 且 `off == 0`、`off2 == 0`、
  非 deref、`pty`/`idx` 皆无、非 fat）直接返回
  `Rvalue::Ref { place: spill_slot(base), ... }`，不产生 load/free。
- 保持老路径的三种形状：指针基（临时量里存的就是指针，`&temp` 即同一
  地址，精确）、带投影的借用（投影作用于 load 出的值，不作用于槽）、
  fat 借用。
- 单元测试 +2：`scalar_phi_ref_borrows_slot`（借槽、无 load/free）、
  `scalar_phi_ref_projected_keeps_temp`（投影走老临时量路径）。

### 回归样例（3 个，全部双通道 run+build，修前 2 个 FAIL）
- `mut_borrow_loop`：`n=42 i=3`。
- `mut_borrow_loop_ctl`：`n=42 i=3`。
- `mut_borrow_cross_block`：`n=42`（修前已过，作回归对照）。

### 落地内容（文件级，相对 HEAD b4155ca，提交 396b46d）
- `rsc/mir2sa/src/phi.rs`（+60）：修复本体 + 2 个单元测试。
- 样例 3 对（`.rsa` + `.out`）已在 b4155ca 入仓，本轮未新增样例。
全量验证：`bash tools/rsa-e2e.sh` PASS=41 FAIL=0
（`/media/vdb/rsa-work/e2e-full5-20261203.log`）；mir2sa 单元测试
197 passed, 0 failed。修前/修后对照日志：
`/media/vdb/rsa-work/loop-phi-failbefore-20261203.log`。

### 剩余卡点与下一步
- §5 五条至此全部修完；循环体与跨块两项未练形态现已闭合（循环体修完、
  跨块本来就过）。
- 邻接缺口（只记账，不扩范围、不修）：`Rvalue::RawPtr` 的 phi 改写未测，
  本轮修复只覆盖 `Rvalue::Ref` 分支；需用时另起最小复现。
- 第 12 节留下的其他已知限制不变：嵌套字段借用（`off2 != 0`）、deref
  链、聚合类型字段本身的借用仍走老路径；i32 checked 算术溢出不 trap。

## 14. 循环汇合 RawPtr phi 落地记录（2026-12-04，ruili）

### 结论先行
- 循环汇合 `&raw mut` 裸指针 phi 修完：修复提交 6cf0755
  （`rsc/mir2sa/src/phi.rs` +78，本地提交、不 push）。
- 修前/修后同一最小复现同一跑法：修前解释器 `InvalidAddress` rc=1、
  原生 SIGSEGV rc=139，双通道 diff 皆 FAIL；修后双通道 rc=0，
  `n=42 i=3`，双通道 diff 皆 ok。
- 全量 e2e PASS=42 FAIL=0
  （`/media/vdb/rsa-work/rawptr-postfix-e2e2-20261204.log`）；mir2sa
  单元测试 200/200（`/media/vdb/rsa-work/mir2sa-test2-20261204.log`）。

### 最小复现与修前失败证据
- 样例（本轮入仓，`examples/rsa/`）：`rawptr_join_loop`（循环体内
  `bump(&raw mut n)`，`n=42 i=3`）。探针报告
  `/media/vdb/rawptr-phi-probe/REPORT.md`（206 行）。
- 修前：解释器 `error: InvalidAddress` rc=1，原生
  `Segmentation fault` rc=139，双通道 diff FAIL
  （`/media/vdb/rsa-work/rawptr-failbefore-20261203.log`）。修后同一跑法
  双通道 rc=0（`/media/vdb/rsa-work/rawptr-passafter-20261203.log`）。
- 与 396b46d（循环体 &mut）同根同形：phi 临时量存的是值，不是地址；
  区别是 RawPtr 没有 `&` 可借槽，须另给地址形态。

### 定位：phi 临时量存的是值，裸指针把它当地址
- `rewrite_rvalue` 的 `RawPtr` 分支旧路径：先 `load` 出值放进
  `_phi_bbN_M` 临时量，再由 render 把 plain RawPtr 降为纯复制
  （`dest = place`），于是被调函数的首次 load 拿到的地址就是数值本身，
  trap `InvalidAddress`；原生 SIGSEGV。
- 值的规范地址是它的 spill 槽：临时量改存槽地址
  （`temp = add slot, 0`，读槽寄存器不消费，与 `field_addr_into`
  同形），纯复制把临时量移进 dest；写经指针落在槽里，后续槽重载读到
  同一值。

### 修法（文件级，相对 HEAD 17ad125，提交 6cf0755）
- `rsc/mir2sa/src/phi.rs`（+78）：`rewrite_rvalue` 的 `RawPtr` 分支里，
  标量 phi 基、整位 plain 裸指针（`ty != "ptr"` 且 `off == 0`、
  `off2 == 0`、非 deref、`pty`/`idx` 皆无、非 fat）令临时量存槽地址
  （`add slot, 0`），再以 plain 复制进 dest。
- 保持老路径的形状：指针基（临时量里存的就是指针，复制精确）、带投影 /
  fat 的裸指针（投影作用于 load 出的值，不作用于槽）。
- 单元测试 +3：`scalar_phi_rawptr_takes_slot_addr`（取槽地址）、
  `scalar_phi_rawptr_projected_keeps_temp`（投影走老临时量路径）、
  `ptr_phi_rawptr_keeps_temp`（指针基走老临时量路径）。

### 回归样例（1 个，双通道 run+build，修前双通道 FAIL）
- `rawptr_join_loop`：`n=42 i=3`。

### 落地内容（文件级，相对 HEAD 17ad125，提交 6cf0755）
- `rsc/mir2sa/src/phi.rs`（+78）：修复本体 + 3 个单元测试。
- 样例 1 对（`.rsa` + `.out`）本轮入仓。
全量验证：`bash tools/rsa-e2e.sh` PASS=42 FAIL=0
（`/media/vdb/rsa-work/rawptr-postfix-e2e2-20261204.log`）；mir2sa 单元测试
200 passed, 0 failed（`/media/vdb/rsa-work/mir2sa-test2-20261204.log`）。
修前/修后对照日志：`/media/vdb/rsa-work/rawptr-failbefore-20261203.log`、
`/media/vdb/rsa-work/rawptr-passafter-20261203.log`。
- 附记：首轮修后全量 e2e 曾报 PASS=41 FAIL=1（`env_is_ok` run-diff，
  `/media/vdb/rsa-work/rawptr-postfix-e2e-20261203.log`），已核实为工具链
  走错（root shell 用 `/usr/bin/cargo` 1.75.0，旧 sars 链接缺失的
  1.100.0 librustc_driver），非回归；用 ctyun nightly（含 rustc-dev）重建
  sars 后单样本重跑 PASS
  （`/media/vdb/rsa-work/env_is_ok-rerun-20261204.log`），本轮全量 42/42
  干净。

### 剩余卡点与下一步
- 30641 指派的三项中，本轮闭合循环汇合 RawPtr phi 一项；其余两项仍只记
  账、不修：直通形标量基 RawPtr（trap 1009 UseAfterMove）、指针基
  `&mut → *mut` 丢失写回（`n=0` 错值）。
- 第 13 节留下的其他已知限制不变：嵌套字段借用（`off2 != 0`）、deref
  链、聚合类型字段本身的借用仍走老路径；i32 checked 算术溢出不 trap。
