P2 RL 碰撞简化版

目录结构（从 xml_model/ 看）
- p2_complete_reconfigurable.xml：完整模型。
- p2_rl.xml：已更新的 RL 模型。
- meshes/：模型网格，XML 加载时需要。
- scripts/：构建、质量归组和校验脚本。
- data/：组件、质量、关节、控制映射和碰撞清单。
- docs/：说明、验证报告和预览图片。

入口：../p2_rl.xml
参考：robot_description/mujoco/p1_rl.xml 的结构包络、轮胎圆柱和肢体碰撞位策略。
尺寸来自本目录 P2 可视网格与 ../data/component_manifest.json，没有套用 P1 几何尺寸或零位。
完整检查版 p2_complete_reconfigurable.xml 与本文件使用同一套最新质量参数。
复制或移动时，请同时保留 xml_model/meshes/；XML 不是独立的网格文件包。

碰撞几何
- 机器人碰撞 geom：1,370 -> 169，减少约 88%；不含 ground。
- 22 个 box、40 个 cylinder、107 个低顶点凸包；每个凸包最多 48 个顶点。
- 四个主轮胎：半径 60 mm、宽 25 mm，轴线严格对齐各自 wheel_spin；轮毂单独包络。
  拟合增加 0.0001 mm 数值余量；并非人为加厚轮胎。
- 保留四条腿的大腿框、小腿分段轮廓、四连杆曲柄和推杆、辅助小轮。
- 三段机身的折叠侧板分段拟合；前后四块侧板各分成 10 段，避免大凸包填满折叠空隙。
  电池、主控、电脑机身及两侧天线分别包络。
  电池保留用户备份的原整包凸包，只将所属 body 改为独立 battery，装配位置不变。
  本轮只细化前后四块折叠侧板，没有重新拟合电池或其他部件。
- 每条腿的三台电机及配套转接件归入同一个 hip，保持三段圆柱碰撞包络，
  CAD 零位的位置和尺寸保留；这些包络随 hip 运动，不再跟随机身或 upper_leg。
- 双臂保持独立薄板，腕部两侧分开；每根夹指三段包络加两块支板，保留夹爪开口。
- 螺钉、轴承、垫圈、皮带及部分内部转接件不再拥有独立精细碰撞体。
  各可见组件的参与情况和未单独拟合的固定件清单见
  ../data/rl_collision_manifest.json。此处没有声称覆盖每个小零件的所有凸起。
- 所有可见与隐藏外观 geom 保留。group 2 为可见外观，group 3 为新碰撞体，
  group 5 为原 CAD 隐藏参考，仿真默认关闭；网页副本直接移除，避免 COM 开关
  把 alpha=0 改为 0.5 后重新显示备用电池和重复电机。
- 新凸包资源在 meshes/collision_rl/；原 meshes/collision/ 留给完整检查版使用。

动力学与接口
- 33 个原刚体 + 1 个固定 battery + 4 个被动 aux_wheel；
  floating_base、36 个 hinge；nq=43、nv=42、nu=24。
- 四个 aux_wheel_spin 是无电机驱动、无限位的被动关节，轴线取自 CAD 同心配合。
  外观与圆柱碰撞一起转动；接地滚动测试使用实际轮子惯量和碰撞，未添加驱动器。
- 总质量 25.500000000 kg（2026-11-15 按用户备份恢复）：base_link=2 kg、
  body_middle=3.5 kg、body_front 本体=2 kg，独立 battery=2 kg。
  每个 hip 含三台电机及转接件，整组=2 kg，四组共 8 kg；外观和碰撞也统一归属 hip。
  upper_leg 的质量保持；四个辅助轮的既有质量从 lower_leg 转入新子 link。
  小腿本体与辅助轮合计质量、CAD 零位质心和惯量不变，其余 link 不受此次拆分影响。
  逐刚体质量、质心、惯量与当前完整检查版一致。body 变换、关节轴、阻尼、
  四连杆约束、两台 RH-17 抱闸、执行器顺序与力矩限幅保持原值。
- 仿真步长仍为 1 ms，求解器与接触摩擦使用原设置；未额外标定摩擦或控制增益。
  机器人碰撞体摩擦沿用检查版的 0.8 / 0.005 / 0.0001，由 build_rl.py 从源 XML 读取，
  validate_rl.py 会核对；地面仍为 1.0。
- 关节、body、actuator 名称和索引与 P2 检查版一致；新增被动轮会改变后续关节索引，可按 ../data/control_map.json 的
  名称/索引接入；该文件的源 XML 哈希仍属于检查版，新来源哈希在
  p2_rl.xml 的 custom/rl_source_sha256 及 ../data/rl_collision_manifest.json 中。
- 轮胎碰撞名：{right|left}_{front|rear}_wheel_collision；其他碰撞名使用
  <body>_collision[_<part>]。匹配全部机器人碰撞请用 .*_collision.*，
  仅 .*_collision 的 fullmatch 会漏掉分段。base_link_collision_top_plate 可用于 IMU 定位。

自碰撞规则
- 地形 bit 1；机身 bit 2；右前腿 4；左前腿 8；右后腿 16；左后腿 32；
  右臂 64；左臂 128。
- 每个机器人 geom：contype=本组位，conaffinity=255 XOR 本组位。
- 掩码过滤同组内部碰撞，包括同腿四连杆、同臂组件。
  电池使用机身位；归入 hip 的电机包络使用所属腿的碰撞位。
  不同组及地形参与碰撞，仍使用 MuJoCo 默认父子 body 过滤。
- 三段机身另用 contact/pair 显式启用相互碰撞，绕过同组及父子过滤。
  共 1,584 对，电池随 body_front 参与与另外两段的接触。
  仅豁免轴套与孔的配合包络，以及折叠电机与电脑壳包络的装配重叠，共 7 对；
  名单见 ../data/rl_collision_manifest.json 的 chassis_contacts。
  不关闭全局父子过滤，避免四连杆和轴承等装配件互相顶开。
  显式 pair 的摩擦与原 geom 一致，没有加厚侧板或改变接触求解参数。
- 地面为 contype=1/conaffinity=254；mjlab 默认地形 1/1 也能正确接触。
- 无 Python 接触回调；碰撞配置直接存于 XML。RL 配置请保留掩码和 contact/pair，
  不要套用 P1 的 FEET_ONLY_COLLISION 或用 CollisionCfg 重写掩码而丢失自碰撞。
- 夹爪保持源模型固定开口，不新增抓握自由度；这不是精细夹爪接触标定模型。

接入 RL
- 可直接用 mujoco.MjModel.from_xml_path 或 mujoco.MjSpec.from_file 加载 p2_rl.xml。
- 环境自行创建地形/执行器时，按现有 P1 get_spec 的方式删除 XML ground 和 motor，
  再添加环境的地形与控制器；保留 equality 中四连杆及抱闸定义。
- 本次只交付 P2 模型与验证，rl/ 下已有训练任务仍加载 P1，未切换训练入口。
- P2 使用新的 CAD 装配零位和坐标；不要直接复用 P1 STAND_ANGLE_DEG、
  LAY_ANGLE_DEG、INIT_STATE 或几何扫描关节限位。当前 CAD 零位后轮朝上，
  不属于平衡站立 reset。训练环境需按 P2 确定 reset、动作范围与姿态约定。
- 原 P2 未提供实测机械限位；本文件沿用其 unlimited joints。
  不要把 P1 几何限位当成 P2 的硬件限位。

查看与复现（仓库根目录，使用安装了 MuJoCo 的 mujoco_base 环境）
  python -m mujoco.viewer --mjcf=xml_model/p2_rl.xml
  python xml_model/scripts/recalibrate_mass.py
  python xml_model/scripts/build_rl.py
  python xml_model/scripts/validate_rl.py --render --warp
  python xml_model/scripts/build_web_viewer.py
在查看器中启用 geom group 3、关闭 group 2，可查看简化碰撞体。
build_rl.py 读取 P2 XML、可视网格、../data/component_manifest.json；不需要 output/ 的旧脚本。
构建依赖：mujoco、numpy、scipy、trimesh。
验证渲染另需 Pillow；--warp 另需 mujoco_warp、warp 和可用 CUDA。

验证结果与范围
- 2026-11-15 已重新通过质量/惯量、几何、接触和 9,000 步 CPU 检查；
  find_angle.py 保留原界面角度、PD、力矩参数和动作序列；通过 10 秒四轮站立、
  前进、后退、复位以及 PD 驱动折叠接触检查，电池保持朝上。
  为消除原站姿前后侧板重叠，Params/p2_zero.py 中后折叠偏移 +6.5°、前折叠偏移 -6.5°，
  前腿两关节同时作运动学补偿，四个轮子的初始位置保持不变。
  两个前后机身板的方向不变，质量、质心、惯量及原 CAD 外观均未修改。
  旧动作序列角度未重新标定；遇到实体接触会受阻，不能再依靠穿模完成运动。
  本轮未重跑 GPU 和渲染性能测试，下列旧 GPU 数据仅作历史记录。
- rl_validation_report.json：完整动力学与外观一致性、所有碰撞位组合、轮胎轴线、
  参与拟合组件的全部源顶点包络覆盖检查通过，当前数量见报告。
- CAD 零位无初始穿透；下移底座 30 mm 能检测到前轮与地面接触。
- 三段机身的三种组合均检测到接触，包括父子刚体。
  固定底座和后折叠轴的测试中，前折叠轴受 10 Nm 力矩后转动约 2.63°，被侧板接触阻挡；
  接触反力峰值约 107 N。关闭碰撞的对照测试则继续穿过侧板，证明阻挡来自碰撞求解。
- 160 组大范围随机姿态检测到跨肢体自碰撞；随机姿态仅用于检测测试，不能用作 reset。
- 3 组被动重力仿真，各 3,000 步，共 9,000 步，无数值警告或状态重置。
- CPU：同样的 90 个接触姿态、同样肢体掩码进行 mj_forward 对照；
  RL 版还额外包含机身显式配对，因此不是单纯几何简化的等条件比较，
  也不是完整训练吞吐量，当前测量数值见 rl_validation_report.json。
- GPU：RTX 5080 Laptop 上的 MuJoCo Warp，64 个环境各 1,001 步，状态有限，
  接触/约束缓冲区无溢出。实测约 7.41 万环境步/秒（仅计内核运行，不含编译，
  是这组 64 环境接触测试的测量，不是大规模策略训练吞吐量）。
  结果见 rl_warp_validation.json；使用默认抱闸和上述自碰撞位。
  当前 Warp 对 cylinder-cylinder、cylinder-box、cylinder-mesh 最多生成一个接触点，
  其加载提示属于后端能力限制；不代表轮胎与平面的接触失效。
- rl_collision_preview.png：同一姿态、同一相机下的外观与碰撞体对照。
- 上述验证是接触和数值稳定性检查，未运行 RL 训练，也未验证平衡控制器。

方法参考
MuJoCo collision filtering / convex meshes:
https://mujoco.readthedocs.io/en/stable/computation/index.html#collision-detection
