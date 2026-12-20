# AMI 真实会议：人数、独白归属和重叠覆盖

使用 [AMI Meeting Corpus 的公开 IHM 版本](https://huggingface.co/datasets/diarizers-community/ami/tree/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0)，录音与说话人时间标注来自 AMI Consortium（CC BY 4.0）。输入是头戴麦克风的**混合**声道。BVR 只收到混音；标注只用于选段与导出后的评分。仓库不分发录音。新版本的对照和个人麦克风评分见[真实会议分轨](MEETING_TURN_RECOVERY.md)。

为 EN2002b、TS3003a、ES2004c 三场会议各固定四个互不相交的 8 秒片段：单人、两人轮流、两人有重叠、三人有重叠。按标注选择，要求每人至少 0.8 秒发言、0.4 秒独白，选择时没有参考 BVR 的输出。完整起点见 [评测脚本](../benchmarks/ami_meeting_trials.py)。这一小组偏向有独白锚点的片段，不代表整个 AMI，也不测试长录音的跨段身份保持。

用 [固定版本的 test 分片 0](https://huggingface.co/datasets/diarizers-community/ami/resolve/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0/ihm/test-00000-of-00003.parquet) 重现；脚本核验 SHA-256，再逐条读取。需安装本地 BVR、评测用的 pyarrow，并事先准备模型。

~~~sh
python -m pip install pyarrow
python benchmarks/ami_meeting_trials.py test-00000-of-00003.parquet ami-projects --models-dir models
~~~

每 20 毫秒统计有声音的轨道，门槛为 −55 dBFS、轨道峰值功率的 −35 dB、原混音该帧功率的 2.5% 三者中的最高值。在有独白标注的帧，正确轨还须比最响的其他轨高 6 dB。全段只进行一次一对一匹配；每位真实说话人分别报独白准确率、召回率和 F1，未分到轨的人记零，静音段内的错误发声计入误报。重叠段单独报“可闻轨数等于标注人数”的时间占比。把混音复制到两轨可能骗过重叠轨数，却无法通过独白归属。两项均不是 SI-SDR，也不能证明重叠时没有串音。

基线 6f7b224，默认未知人数、3 线程。在 12 段中 8 段人数正确，但人数对不等于轨道可用：ES2004c 的三人段虽然出了三轨，独白宏平均 F1 只有 0.285，重叠段可闻人数符合标注的时间占 4.0%。EN2002b 的三人段只出两轨，TS3003a 的三人段只出一轨，两段在有重叠时均未给出正确的可闻人数。ES2004c 的两人轮流段和两人重叠段则都多出一轨。
