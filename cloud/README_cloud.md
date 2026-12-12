# 在 AutoDL 上训练 FoodMind（一步一步）

> 第一阶段用过的脚本（run_sft / run_p2 / run_grpo / run_final / run_s1 / run_sweep / run_qwen3 / eval_sft）已挪到 `cloud/old/`，下面写的 `bash cloud/run_xxx.sh` 对应 `bash cloud/old/run_xxx.sh`。

预计总花费：**约 15~25 元**（RTX 4090，约 2 元/小时，全部跑完约 8~10 小时机时；其中很多步骤可以挂机）。

| 阶段 | 脚本 | 机时 |
|---|---|---|
| 环境准备 | `cloud/setup.sh` | 15~20 分钟 |
| P1 SFT（0.5B、1.5B、数据规模曲线）+ 验证集评测 | `cloud/run_sft.sh` | 约 1.5 小时 |
| P2 自采样 → RFT + DPO + 验证集评测 | `cloud/run_p2.sh` | 约 1.5 小时 |
| P3 GRPO + 挑存档 | `cloud/run_grpo.sh` | 约 2~3 小时 |
| P4 最终评测（测试集 + 未见食材） | `cloud/run_final.sh` | 约 1 小时 |

---

## 0. 在自己电脑上：打包

PowerShell，项目根目录：
```
powershell -ExecutionPolicy Bypass -File cloud\pack.ps1
```
得到 `foodmind_cloud.tar.gz`（约 100~200MB：代码 + 知识库 + 训练数据 + 划分文件）。

## 1. 注册、充值、租机器

1. 打开 https://www.autodl.com ，手机号注册，实名认证（微信/支付宝扫脸，1 分钟）。
2. 充值 30 元（支付宝/微信）。
3. 「算力市场」→ 地区随便选一个有空闲卡的 → GPU 选 **RTX 4090（24GB）**，1 卡 → 计费方式 **按量计费**。
4. 镜像：「基础镜像」→ **PyTorch → 2.5 或更新 → Python 3.12 → CUDA 12.4**（选列表里最新的组合即可）。
5. 创建并开机。

> 省钱小技巧：只是上传/下载文件时，可以在控制台对实例选「无卡模式开机」（约 0.1 元/小时），传完再关机、正常开机训练。

## 2. 上传压缩包

控制台 → 实例右边「快捷工具」→ **JupyterLab** → 左侧文件栏进入 `autodl-tmp` 文件夹 → 把 `foodmind_cloud.tar.gz` 拖进去（上传进度在底部）。

`/root/autodl-tmp` 是数据盘：关机后数据保留；系统盘空间小，不要放大文件。

## 3. 准备环境

JupyterLab → 新建「Terminal」，依次运行：
```
cd /root/autodl-tmp && mkdir -p foodmind && tar -xzf foodmind_cloud.tar.gz -C foodmind && cd foodmind
bash cloud/setup.sh
```
最后打印「环境就绪」就成功了。它会装 vLLM / transformers / peft，从国内镜像下载 Qwen 0.5B、1.5B 和检索用的向量模型，并跑一遍测试。

## 4. 开始训练（用 tmux，网页断开也不会中断）

```
tmux new -s fm            # 进入一个“不会因为关网页而中断”的终端
cd /root/autodl-tmp/foodmind
bash cloud/run_sft.sh
```
- 想离开：按 `Ctrl+B` 然后按 `D`（程序继续在后台跑）。
- 回来看：`tmux attach -t fm`。
- 进度日志都在 `logs/` 里，例如 `tail -f logs/sft-1.5b.log`。

`run_sft.sh` 跑完会打印验证集上各模型的分数。**把这段输出发给我**，确认 SFT 有效后再依次运行：
```
bash cloud/run_p2.sh       # RFT + DPO
bash cloud/run_grpo.sh     # GRPO（结束时打印 iter20/40/60 三个存档的验证集分数）
bash cloud/run_final.sh iter40   # 参数填 GRPO 里验证集分数最高的存档
```
每一步的输出都发给我看一眼再继续。

## 5. 把结果拿回自己电脑

终端里打包：
```
cd /root/autodl-tmp
zip -r results.zip foodmind/data/eval foodmind/data/train/*.jsonl foodmind/logs ckpt -x "ckpt/*/base_merged/*" "ckpt/*/checkpoint-*/*"
```
（不打包合并后的完整模型，只要 LoRA，几十 MB 一个）

JupyterLab 左侧找到 `results.zip` → 右键 → Download。解压到项目文件夹里，`data\eval\summary.jsonl` 就是全部评测结果。

## 6. 关机！

控制台 → 实例 → **关机**。按量计费关机后不再扣 GPU 费用；数据盘内容保留 15 天。全部做完、结果下载好以后，可以「释放实例」。

---

## 常见问题

- **pip 安装很慢 / 失败**：AutoDL 默认用国内镜像。仍然失败时，先运行 `source /etc/network_turbo`（AutoDL 的学术加速）再重跑 `setup.sh`。
- **模型下载失败**：同上开学术加速；或者改用 ModelScope：`pip install modelscope && modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct`。
- **vLLM 启动失败**：看 `logs/vllm.log` 最后几行，截图发我。
- **显存不够（out of memory）**：训练命令末尾加 `--max-len 4096`。


---

## 第 1 次开机（11.29）：换种子重训 + 6 个模型重复评测 + 选配置 + 最终 SFT 训练曲线

1. 本地打包改过的代码：`powershell -ExecutionPolicy Bypass -File cloud\pack_small.ps1` → `foodmind_small.tar.gz`（几百 KB）。
2. 开机 → JupyterLab → 拖进 `autodl-tmp` → 终端：
   ```
   cd /root/autodl-tmp/foodmind && tar -xzf ../foodmind_small.tar.gz
   tmux new -s s1
   bash cloud/run_s1.sh 2>&1 | tee logs/s1.log
   ```
3. 前 3 分钟是冒烟测试，看到「✅ 冒烟测试通过」就可以离开（tmux 里按 Ctrl+B 再按 D 退出，不影响运行）。
4. 跑完自动关机（约 3 小时）。下次开机后下载 `/root/autodl-tmp/s1_results.tar.gz`（图 + 汇总表 + 日志）。

新功能：
- 评测：单题最多 15 分钟、单次请求 120 秒（重试 1 次），超时记 0 分单独统计；卡住时线程堆栈写到 `data/eval/hang_*.txt`。
- 验证集：问做法、多轮各 80 题（原来 40）。
- 训练：`--val-frac 0.05` 留出验证集、`--save-half` 每半轮存档；日志里多了 `loss_mb`（每条样本的真实 loss）、`token_acc`、`val_loss`、`val_token_acc`。
- `python -m agent.repeat_stats`：重复评测汇总；用换种子重训的两个模型量“训练运气”；差距必须同时超过评测噪声（95% 区间不含 0）和训练运气才算真的；据此选超参数和数据。
- `train_sft --seed`：换随机种子重训。
- `python -m agent.plot_training`：所有训练 / 评测指标画图，存到 `data/plots/`。


---

## 新机器重来：完整档一次跑完（11.29 起用这个，`run_s1.sh` 作废）

1. 本地打包（代码 + 知识库 + 训练数据，约 150MB）：`powershell -ExecutionPolicy Bypass -File cloud\pack.ps1` → 用网盘传到 `autodl-tmp`。
2. 开机（5090，固定一个地区）→ 终端：
   ```
   cd /root/autodl-tmp && mkdir -p foodmind && tar -xzf foodmind_cloud.tar.gz -C foodmind && cd foodmind
   bash cloud/setup.sh                      # 约 20 分钟，最后显示「✅ 环境就绪」
   tmux new -s full
   bash cloud/run_full.sh 2>&1 | tee -a logs/full.log
   ```
3. 看到「✅ 冒烟测试通过」→ Ctrl+B 再按 D 离开。全部约 7.5 小时，跑完自动关机。
4. 进度：`cat logs/progress.md`（文件存储 `/root/autodl-fs/foodmind_bk/progress.md` 里也有）。
5. 结果：`/root/autodl-tmp/results_full.tar.gz`（文件存储里也有一份），下载后把 `logs/summary.md` 发给 Claude。

中途出事（机器下架、手动停了）：换机器 → 传压缩包 → `setup.sh` → 再运行 `run_full.sh`。
它会先从文件存储恢复做完的训练和评测，跳过它们，从断的地方接着跑。
