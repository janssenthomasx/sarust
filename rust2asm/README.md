# rust2asm — 自研 .rsa 子集解析器，直降 SLA

- 来源：muse 中继 32343（2026-12-04 19:10 CST，用户亲定优先；投票全票 B，Jev 0.99）
- 计划：/media/vdb/rust2asm-work/PLAN.md
- 链路：`.rsa` →（本前端）→ `.sla` → SLA → SA → asm，全链无 rustc、无 LLVM。
- MIR 路（sarust/mir2sa、sars）已封存（muse 32421，用户令）：冻结、不再投入；本目录不依赖 rustc、不依赖 MIR 慢线，差分对拍改用自家参照系（rosetta demos main.sla/main.sa、各前端已验语料）。

## 目录

- `src/`：lexer / parser / lowering（.rsa → .sla）/ CLI
- `tests/reject/`：响亮拒绝样例（宏、外部 crate、unsafe 等，逐个给报错原文）
- `tests/e2e/`：端到端样例（最小 CLI 工具一路编到 asm 真跑）

## 里程碑

M0 骨架（已完成）→ M1 第一端到端切片（已完成，双通道一致性 7/7，bundle /media/vdb/rust2asm-work/preview/ 与 m1-dual/）→ M2 类型面（首切片已完成：struct 具名字段 + enum/Option/Result + match，bundle /media/vdb/rust2asm-work/m2-struct-enum/；`?` 与多文件模块树已落地（bundle /media/vdb/rust2asm-work/m2-step-two/）（M2 差分批已做，muse 33735：corpus f_match 部分/f_struct 改写/f_parse 问号骨架/f_cast 整数核 4 项全绿，bundle /media/vdb/rust2asm-work/m2-diff-batch/；as 转换吞运算符缺陷 D1 已修复（muse 33770，bundle /media/vdb/rust2asm-work/d1-cast-fix/））→ M3 容器面 → M4 控制流/借用面 → M5 与自家参照系同语料对照 → M6 接 Kit 缓存契约。

## 纪律

小步自验、证据优先；本地 commit、不 push；不碰 SAB；不派活给别人。
