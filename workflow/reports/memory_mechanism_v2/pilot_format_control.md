# v2 格式兼容性与 E 策略 pilot

状态：**NOT_RUN**。当前不启动新模型。若后续授权，第一批上限为 376 reader、0 writer，不能自动执行 B 或 main。

## 固定输入

top20 只把原 system prompt 要求数量的两处 ten 改成 twenty，不全局替换其他内容。user JSON 原字节序列化、字段顺序 candidates,source_evidence,target_domain、F/M 内容、候选 CF 顺序、别名、temperature、输出 token 限制及其他参数沿用原值。冻结两份 system hash 与相同 user hash，断言只有两处数量词变化。预算不能容纳 top20 就失败停止，不能暗中增预算继续同一 gate。

## 样本与调用

main320 每域×CF bucket 各40；pilot96 每格12；format60 每格7/8，共每域30、每bucket15。名单已固定。technical4 从 main 外按原 source_text 字符长度排序，长度相同按稳定 hash 打破平局，等分四段后各取中位序号案例；不是按效果挑选。technical 不进入正式效应统计。

| 阶段 | 条件 | 人数 | reader |
|---|---|---:|---:|
| technical | F10/F20/M10/M20 | 4 | 16 |
| A | F10a/F10b/F20/M10a/M10b/M20 | 60 | 360 |
| B1 | F20/M20 | 其余36 | 72 |
| B2 | E20 | 全96 | 96 |

合计528 formal +16 technical=544，0 writer。technical 通过后才能在第一批授权内继续 A；A gate 通过后仍需另行授权 B。每次 a/b 为新鲜请求，不用历史输出。同一受控会话中交错表示与格式，保存执行版本、prompt 和日志；不能把重复当新用户。

## 冻结 gate

| 检查 | 固定分母 | 必须满足 |
|---|---:|---|
| technical 合法且无截断 | 16 | 16/16 |
| format60 的 F20/M20 合法 | 120 | 至少118/120 |
| F10a/F10b、M10a/M10b exact ordered 相同 | 120对 | 至少114/120 |
| F10a/F20前十、M10a/M20前十 exact ordered 相同 | 120对 | 至少114/120 |

无效输出在所有分母中算失败。合法性包括冻结 parser 的项目数、唯一且属于候选池的别名、无污染内容与无截断。后两个检查要求顺序完全相同，不能改成集合重合；prefix 比较固定用 a，不能选 a/b 中更好的一次。

全部门槛满足才通过。它们只说明操作兼容性，不是等价检验，不恢复旧隐藏排名，也不保证主样本完全相同。报告全部分子/分母和失败原因。任一失败即停止，不自动 full50、不改 prompt、parser 或 budget，不追加样本使 gate 通过。另行修订须保留失败并建立新版本。

## E 的确定性抽取与预算

E 是 source-only、无 writer 的固定字段抽取，只用同用户冻结 F 的原字段，不看 target、候选、CF 或旧输出。冻结规则如下：事实按 timestamp 从新到旧，平局按原 fact_id；外层依次遍历 Title、Brand、Category、rating、date，内层遍历事实。每个候选单元为 `fact_id + ': ' + 字段名 + ': ' + 原字段值`，单元间以换行连接。每次尝试追加整个单元，超过同用户 M 的 reader-token 上限就跳过该单元并继续；不截断原字段、不补推断、不用重复内容填充。rating/date 使用原 source_text 中的字面值。没有单元能容纳时保留空 E，记录 empty_extraction；不得事后换规则以改善结果。

预算按实际 reader tokenizer 对 JSON 转义后的 source_evidence 字符串计数，M/E 使用相同计数函数和 special-token 规则；另记录完整 chat prompt token 数与模型上下文上限检查。具体 tokenizer artifact/hash 和抽取字节检查在执行 B2 前完成；缺失时 B2 为 NOT_READY。上述优先序是一个预设策略，不宣称它最优或保真。实现与规范须比对，不能依 pilot 效果更换。

token(E)≤同用户 token(M)，采用实际 reader tokenizer、同一封装与计数规则。v1 embedding token、字符数或词数不得冒充 reader token。记录 tokenizer 版本、M/E token、字段原长度、保留/省略项、预算余量、不可匹配原因、空输入与 fallback。不能默默截断字段而改变事实含义。

E 即使胜过 M，也只是该预算限制抽取策略的效果；事实选择、覆盖和格式共同变化，不能称为信息损失的独立因果证据。预算上限匹配不等于内容、长度和结构全部匹配。

## 当前状态与授权边界

technical/A/gate/B1/B2 均 NOT_RUN，无人工核查完成记录。第一批最多376次后停止并报告；B 的168次和 main 的2,560次分别需要后续授权。main 四prompt各两次须全部新鲜，pilot F20/M20不能充当其重复。

调用上限包括实际发出的请求，不设置隐含重试额度。传输失败计入额度并保留状态；格式 gate 将其算作失败。未发出的请求因基础设施故障停止时只报告已完成分母，不能宣布完整 gate 已通过。
