# PandemicLLM 数据调用与 SFT 代码走查（中文）

本文摘录并解读项目中负责数据准备与指令微调（SFT）的核心代码，便于快速理解和复用。

## 1. 数据载入与提示构建：`CovidData`

`CovidData` 在初始化时会加载序列化后的增强数据、选择目标标签、构造标签描述，并裁剪时间序列长度。核心片段如下：

```python
class CovidData:
    @uf.time_logger("dataset initialization")
    def __init__(self, cfg: DictConfig):
        self.raw_data = raw_data = uf.pickle_load(cfg.data.raw_data_file)
        self.df = df = raw_data.sta_dy_aug_data
        self.mse_val_map = raw_data.mse_val_map
        self.split_ids = splits = raw_data[cfg.splits_type][cfg.data.split]
        target_type = {'t': 'trend', 'r': 'risk'}[cfg.target[0]]
        self.label_info = label_info = label_info[label_info['label_type'] == target_type]
        ...
        assert (col := f"label_{cfg.data.label_text}") in self.label_info.columns
        cfg.data.label_description = "[" + ", ".join(
            f'{_.label_token}: {_[col]}' for i, _ in self.label_info.iterrows()) + "]"
        self.prompt = hydra.utils.instantiate(cfg.prompt)
        process_seq_col = lambda x, col: x[col][:cfg.in_weeks]
        for col in tqdm(cfg.data.dynamic_cols, 'Processing sequential data'):
            self.df[col] = df.apply(partial(process_seq_col, col=col), axis=1)
```

要点：
- 通过 `cfg.data.raw_data_file` 读取增强后的 PandmicLLM 数据，并按 `splits_type` 和 `data.split` 取出 train/val/test 索引。
- 根据 `target` 选择趋势或风险标签，自动生成“类别 token → 文本描述”的映射放入 `cfg.data.label_description`，供提示模板使用。
- 对 `dynamic_cols` 中的时间序列字段按 `in_weeks` 进行截断，以保证输入长度受控。

## 2. 指令式数据集与采样：`InstructionDataset` / `load_sft_dataset`

`InstructionDataset` 将样本装配为对话格式，并支持在训练时拼接演示示例（few-shot）。`load_sft_dataset` 根据 split 构建 DataLoader：

```python
def load_sft_dataset(cfg, full_dataset, split, split_ids, batch_size, world_size=1, rank=0):
    dataset = Subset(full_dataset, split_ids)
    sampler = th.utils.data.RandomSampler(dataset) if split == "train" else th.utils.data.SequentialSampler(dataset)
    if split == "train" and world_size > 1:
        batch_sampler = DistributedBatchSampler(sampler, batch_size, True, rank, world_size)
        iter_ = DataLoader(dataset, batch_sampler=batch_sampler, collate_fn=partial(full_dataset.collate), ...)
    else:
        iter_ = DataLoader(dataset, sampler=sampler, batch_size=batch_size,
                           collate_fn=partial(full_dataset.collate), ...)
    return dataset, iter_, sampler

class InstructionDataset(Dataset):
    def __getitem__(self, id):
        support_tree_list = []
        if self.cfg.use_demo:
            demo_center_nodes = self.data.select_demo(self.cfg.demo.select_method, id)
            support_tree_list = [self.data.build_prompt_tree(center_node, supervised=True)
                                 for center_node in demo_center_nodes]
        query_tree = self.data.build_prompt_tree(id, supervised=False, use_variant_prompt=self.use_variant_prompt)
        demo = self.data.build_demo_prompt(support_tree_list)
        question = self.data.prompt.question(info=query_tree.prompt)
        in_text = self.data.prompt.human(demo=demo, question=question)
        out_text = self.data.prompt.gpt(answer=self.data[id][self.cfg.target]) if self.mode == 'sft' else None
        conversation = [{"from": "human", "value": in_text}, {"from": "gpt", "value": out_text}]
        return int(id), prompt_tree_list, in_text, out_text, demo, question, conversation
```

要点：
- 训练集使用随机采样，验证/测试使用顺序采样；在多卡训练时用 `DistributedBatchSampler` 做分布式批采样。
- 每个样本可以附带若干 demonstration，生成包含 human 问题和 gpt 答案的两轮对话，后续由模型编码器自动构建监督信号。

## 3. 模型初始化与特殊 token 注入：`CovidLLM`

`CovidLLM` 包装了 LLaMA 权重加载、4bit/LoRA 适配以及特殊 token 的扩展：

```python
self.tokenizer = AutoTokenizer.from_pretrained(cfg.llm.local_dir, use_fast=False,
    model_max_length=max_tgt_len, padding_side="right", trust_remote_code=True)
self.tokenizer.pad_token = '<pad>'
...
self.cls_token_names = class_tokens = [r.label_token for i, r in data.label_info.iterrows()]
field_tokens = [f'<{f.upper()}-EMB>' for f in data.in_cont_fields]
fields_to_add = cfg.data.static_cols + cfg.data.dynamic_cols
field_names = [cfg.tree_node_alias.get(f, f) for f in fields_to_add]
field_tokens += sum([[f'<{f}>', f'</{f}>'] for f in field_names], [])
...
smart_tokenizer_and_embedding_resize(
    special_tokens_dict={'additional_special_tokens': special_tokens},
    tokenizer=self.tokenizer,
    model=self.llm,
)
if self.cfg.lora.r > 0:
    peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM, ...)
    self.llm = get_peft_model(self.llm, peft_config)
```

要点：
- 下载/加载预训练权重，可选 4bit 量化并调用 `prepare_model_for_kbit_training` 做梯度安全配置。
- 自动把类别 token、字段 token 以及 `<information>` 包裹 token 注入 tokenizer 和 embedding，保证提示中出现的标签/字段都能被模型识别。
- 若配置了 LoRA，则在指定模块上插入可训练适配器，实现参数高效微调。

## 4. 训练脚本主流程：`run_covid_llm_sft.py`

`train_covid_llm` 将前面组件串成完整的 SFT 流程：

```python
cfg, logger = init_experiment(cfg)
data = CovidData(cfg=cfg)
initialize_distributed(cfg, logger); initialize_deepspeed(cfg)
model = CovidLLM(cfg, data, logger)
agent = DeepSpeedAgent(model, cfg, data, logger) if cfg.use_deepspeed else Agent(model.to(device), cfg, data, logger)
full_dataset = InstructionDataset(data, cfg, cfg.mode, use_variant_prompt=cfg.training_variant_prompt)
train_data, train_iter, _ = load_sft_dataset(cfg, full_dataset, split='train', split_ids=data.split_ids['train'][:cfg.data.max_train_samples],
                                            batch_size=cfg.world_size * cfg.ds['train_micro_batch_size_per_gpu'],
                                            world_size=cfg.world_size, rank=cfg.local_rank)
val_data, val_iter, _ = load_sft_dataset(cfg, full_dataset, split='val', split_ids=data.split_ids['val'][:cfg.data.max_eval_samples],
                                        batch_size=cfg.inf_batch_size, world_size=cfg.world_size, rank=cfg.local_rank)
...
for epoch_i in range(epochs):
    for batch in train_iter:
        results = agent.train_model_batch(batch, current_step=current_step)
        if is_eval and current_step % cfg.eval_freq == 0 and current_step >= cfg.min_eval_step:
            eval_results = agent.evaluate({'val': val_iter, 'test_with_variant': test_with_variant_iter}, logger)
            ...
        logger.wandb_metric_log({**results, **{'train/epoch': epoch_i}})
        if current_step % cfg.save_freq == 0 and epoch_i > 0 and th.cuda.is_available():
            agent.save_model(cfg.save_path, current_step)
        ...
```

要点：
- 初始化配置后自动检测 GPU/FlashAttention、设置分布式和 DeepSpeed，创建模型与训练 Agent。
- 构建 train/val/test（包含或不包含变异信息）四类迭代器，等价批大小由 `world_size × train_micro_batch_size_per_gpu` 决定。
- 训练循环按 step 触发评估与保存最佳模型，同时将预测结果写入 DataFrame 并导出 CSV、混淆矩阵与预测分布直方图到 wandb。

### 4.1 DataLoader 及训练循环逐行解读

下面摘录的初始化和训练片段来自同一脚本，按行解释它是如何组装数据、循环训练与评估的：

```python
# 初始化 DataLoaders
batch_size = cfg.world_size * cfg.ds['train_micro_batch_size_per_gpu']
full_dataset = InstructionDataset(data, cfg, cfg.mode, use_variant_prompt=cfg.training_variant_prompt)

# 选择 train/val/test 的样本 id（可按 max_*_samples 截断）并构建迭代器
train_ids = data.split_ids['train'][:cfg.data.max_train_samples]
train_data, train_iter, _ = load_sft_dataset(cfg, full_dataset, train_ids, batch_size, 'train', cfg.world_size, cfg.local_rank)
val_data, val_iter, _ = load_sft_dataset(cfg, full_dataset, data.split_ids['val'][:cfg.data.max_eval_samples], cfg.inf_batch_size, 'val', cfg.world_size, cfg.local_rank)
test_with_variant_data, test_with_variant_iter, _ = load_sft_dataset(cfg, full_dataset, data.split_ids['test'][:cfg.data.max_test_samples], cfg.inf_batch_size, 'test', cfg.world_size, cfg.local_rank)

# 可选：测试时不带变异信息的提示
if cfg.test_without_variant:
    test_without_variant_dataset = InstructionDataset(data, cfg, cfg.mode, use_variant_prompt=False)
    _, test_without_variant_iter, _ = load_sft_dataset(cfg, test_without_variant_dataset, data.split_ids['test'][:cfg.data.max_test_samples], cfg.inf_batch_size, 'test', cfg.world_size, cfg.local_rank)

# 根据总步数反推 epoch 数，并启动训练循环
epochs = min(cfg.get('max_epochs', 1000), ceil(ceil(cfg.total_steps / (len(train_data) / cfg.eq_batch_size))))
current_step = 0; is_eval = cfg.local_rank == 0
pbar_refresh_freq = max(agent.total_batch_steps // 100, 10)
for epoch_i in range(epochs):
    for batch in train_iter:
        results = agent.train_model_batch(batch, current_step=current_step)
        # 按频率在 rank0 上做验证/测试，可同时跑带/不带变异提示的版本
        if is_eval and current_step % cfg.eval_freq == 0 and current_step >= cfg.min_eval_step:
            eval_results = agent.evaluate({'val': val_iter, 'test_with_variant': test_with_variant_iter}, logger)
            if cfg.test_without_variant:
                eval_results.update(agent.evaluate({'test_without_variant': test_without_variant_iter}, logger, df_suffix='without_variant'))
            results.update(eval_results)

            # 如刷新最佳指标则缓存预测 DataFrame，并（可选）保存模型
            if logger.is_the_best_metric(cfg.best_eval_metrics, results, cfg.max_best_eval_metrics):
                df_to_save = agent.data.df.copy()
                if cfg.save_model:
                    agent.save_model(cfg.save_path, current_step, is_final=True)

        logger.wandb_metric_log({**results, **{'train/epoch': epoch_i}})
        agent.torch_distributed_barrier()  # 多卡同步

        # 周期性存盘；进度条按 refresh_freq 更新
        if current_step % cfg.save_freq == 0 and epoch_i > 0 and th.cuda.is_available():
            agent.save_model(cfg.save_path, current_step)
        if current_step % pbar_refresh_freq == 0:
            pbar.update(pbar_refresh_freq)

        current_step += 1
        if current_step >= agent.total_batch_steps:
            break
```

解释：
- **DataLoader 构建**：`InstructionDataset` 将样本转换为对话格式；`load_sft_dataset` 负责按 split 取子集、设定采样器（训练随机、验证/测试顺序），并在多卡时使用 `DistributedBatchSampler` 做批划分。
- **批大小与等效 batch**：`batch_size` 按 `world_size × train_micro_batch_size_per_gpu` 得到单步累积的物理 batch；`cfg.eq_batch_size` 用于计算与总步数对应的 epoch 数。
- **评估与模型保存**：仅 rank0 执行评估与“最佳”判断；满足条件时保存预测 DataFrame 与模型权重。常规 `save_freq` 则定期 checkpoint，防止长程训练中断。
- **同步与进度**：每步 `torch_distributed_barrier` 保证多卡步调一致，进度条刷新频率随总步数自适应。

### 4.2 `CovidData` 不是“函数”

`CovidData` 是一个 Python 类，用于：
- 在 `__init__` 里读取序列化数据、划分 train/val/test id、构造标签描述与提示模板。
- 暴露索引访问（`__getitem__`）以便 `InstructionDataset` 读取单样本的字段和标签。

因此它并非函数，而是数据管道的类封装；实例化后可像数组一样按样本 id 访问数据内容。

## 5. 训练循环细节：`Agent.train_model_batch` 等

上面 for-loop 中真正的训练与评估逻辑由 `Agent`/`DeepSpeedAgent` 承担：

```python
for batch in train_iter:
    # 前向 + 反向
    results = agent.train_model_batch(batch, current_step=current_step)

    # 按步评估（仅 rank0 执行），同时根据配置记录最佳模型
    if is_eval and current_step % cfg.eval_freq == 0 and current_step >= cfg.min_eval_step:
        eval_results = agent.evaluate({'val': val_iter, 'test_with_variant': test_with_variant_iter}, logger)
        ...
        if logger.is_the_best_metric(...):
            if cfg.save_model:
                agent.save_model(cfg.save_path, current_step, is_final=True)

    logger.wandb_metric_log({**results, **{'train/epoch': epoch_i}})
    agent.torch_distributed_barrier()

    if current_step % cfg.save_freq == 0 and epoch_i > 0 and th.cuda.is_available():
        agent.save_model(cfg.save_path, current_step)
    ...
```

其中 `train_model_batch` 会执行一次完整的前向/反向：

```python
outputs, targets = self.forward(batch)  # Model forward
loss = outputs.loss
chosen_tokens = th.max(outputs.logits, dim=-1)[1][:, 1:-1]
labels = targets[:, 2:]
gen_acc = ...  # 仅对非 IGNORE_INDEX 的 token 统计准确率
self.backward(loss)  # 普通 Adam 或 DeepSpeed Engine 反向更新
return {'train/step': current_step, 'train/loss': ..., 'train/token_acc': ...}
```

关键实现要点：

- **前向/反向解耦**：`Agent.forward` 直接调用模型（普通/DeepSpeed）并返回 logits 与标签；`backward` 负责清空梯度、反传并步进优化器。`DeepSpeedAgent` 覆写这两步以复用 DeepSpeed engine。
- **步频评估与模型保存**：主循环根据 `eval_freq`/`min_eval_step` 在 rank0 做验证，并用 `logger.is_the_best_metric` 判断是否刷新最佳；周期性 (`save_freq`) 或最佳时会调用 `save_model` 仅存可训练参数和 tokenizer。
- **分布式同步**：每步都会 `torch_distributed_barrier`，确保多卡进度对齐；进度条刷新频率由总步数百分位控制。
- **训练结束输出**：循环结束后从缓存的最佳预测 `df_to_save` 切出测试集，生成 CSV、混淆矩阵、类别分布直方图并上传 wandb，保证可复现的评估记录。

以上内容即 PandemicLLM 的数据调用与 SFT 主干代码，可据此快速替换数据与标签，复用于其他医学场景的指令微调。
