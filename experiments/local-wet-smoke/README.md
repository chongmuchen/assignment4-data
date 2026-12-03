# Common Crawl 数据管线短跑

来源是 [Common Crawl 2026-12 WARC 索引](https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/warc.paths.gz) 与 [WET 索引](https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/wet.paths.gz) 的首条配对记录。WARC 和 WET 分别读取了 2 MiB、8 MiB 压缩前缀。使用前缀内完整记录，排除重复 URL，以种子 336 分层抽取英语和其他语言。此样本的语言比例只描述文件前缀，不能用于估计整个 Common Crawl。

- **HTML 提取**。对照 16 对同 URL 页面。Resiliparse 提取后的字符数中位数为 1,747.5，WET 为 1,532。统一空白后 16 对内容仍有差异。页面级字数不能直接反映正文质量。
- **语言识别**。分层抽样前扫描 1,691 条完整、非空、不重复 URL 的记录，官方压缩版 FastText 将其中 351 条判为英语且置信度至少 0.70，约 20.8%。配对 HTML 的分类覆盖中、英、俄、德、希腊语。
- **质量分类**。用斯坦福哲学百科的 [Plato](https://plato.stanford.edu/entries/plato/)、[Consciousness](https://plato.stanford.edu/entries/consciousness/) 和 [Evolution](https://plato.stanford.edu/entries/evolution/) 作为正例，用同一 Common Crawl 前缀内另取的 40 条英语文档作弱标记负例。模型实际接收 205 个正例块与 162 个负例块，官方独立测试的百科参考页与低质爬网页均分类正确。该样本的正例来自单一网站，类别分数还不能代表通用网页质量。
- **两进程过滤**。训练分片共 96 页，56 页被淘汰。语言门槛 0.70 淘汰 16 页，Gopher 规则淘汰 8 页，FastText 把 32 页判为 CC 且置信度至少 0.95。三者占全部淘汰量的 28.6%、14.3%、57.1%。保留 40 页，遮盖 46 处邮箱和 38 处电话号码，耗时约 0.456 秒。短跑未启用 Dolma 内容过滤。另一组互不重叠的 29 个 URL 作为本地评估输入，过滤后保留 7 页。
- **GPT-2 分词**。训练和评估分别得到 219,970 和 11,607 个 `uint16` token，文档 EOS 数为 40 和 7。用 NumPy 读回原始文件核对了长度、首文档 token ID 和结束标记。[GPT-2 分词器来源](https://huggingface.co/openai-community/gpt2)
- **训练验证**。复用课程原训练循环，在 CPU 上运行 1 层、隐藏宽度 32、上下文 16 的模型 12 步，共抽样处理 768 个训练 token。在独立 WET 抽样上，四次评估的最低损失为 10.8215 nats/token。短跑用于核验产物能接入训练。课程 430M 模型、8 张 B200、16,384 步和 Paloma C4-100 正式评估尚未运行。[学习曲线](validation.svg) · [完整测量](metrics.json)
