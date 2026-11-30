P2 完整 CAD 检查版：碰撞修复与渲染优化（2026-11-09）

目录结构（从 xml_model/ 看）
- p2_complete_reconfigurable.xml：完整模型。
- p2_rl.xml：已更新的 RL 模型。
- meshes/：模型网格，XML 加载时需要。
- scripts/：构建、质量归组和校验脚本。
- data/：组件、质量、关节、控制映射和碰撞清单。
- docs/：说明、验证报告和预览图片。

2026-11-15 当前口径：以用户保留的根目录 p2_rl_web_viewer/ 为恢复基准。
base_link=2 kg、body_middle=3.5 kg、body_front=2 kg，独立 battery=2 kg，固定在 body_front 下。
每条腿的三台 DM6248P 电机及转接件统一归入对应 hip，整组 2 kg（四组共 8 kg）。
原来的质量已归入 hip，本次同步修正外观和碰撞归属，不再挂在机身和 upper_leg 上。
upper_leg、hip 和主轮的质量、质心和惯量保持；不新增电机或重复计重。
四个辅助小全向轮从 lower_leg 拆为独立子 link，各增加一个无驱动、无限位的转轴。
沿用轮子已有的校准质量；小腿本体与辅助轮合计的质量、CAD 零位质心和惯量不变。
网页开启 COM 会把透明参考件的 alpha 从 0 改为 0.5；网页导出时直接移除隐藏参考，
避免备用电池重新出现。原始参考几何仍保存在仿真 XML/CAD 中，用户备份不改动。
关节、站姿角度、PD、力矩限幅和 Ubuntu 控制逻辑保持。
当前验证见 compatibility_audit.json / validation_report.json；下面的减面与渲染
数据属于 2026-11-09 的历史优化记录，并非本次重新测得的性能。

独立 RL 碰撞版：p2_rl.xml。机器人碰撞由 1,370 个简化为 169 个，
沿用 P1 RL 肢体掩码，另显式启用三段机身之间的碰撞；尺寸按 P2 拟合，完整检查版保持不变。
find_angle 的界面角度保持，站姿零位换算另作侧板避让修正，详见 README_RL.txt。
使用、验证与训练接入说明见 README_RL.txt；对照图见 rl_collision_preview.png。

独立复核：compatibility_audit.txt（结论与全部 body 质量表）、compatibility_audit.json
（逐 body 质心/惯量误差、逐 joint 轴线核验）。运行 python xml_model/scripts/validate_model.py
可重新核验当前 XML；需要保留 output/ 中的原生 CAD 导出和减面前备份。

入口：../p2_complete_reconfigurable.xml
网格：../meshes/（必须与 XML 一起保留，可整体移动 xml_model 文件夹）
预览：preview.png；新旧对比：optimization_comparison.png（左旧、右新）
专用调角度工具：在仓库根目录执行 python model_evaluation/find_angle.py。
保留原站立姿态，通过 P1→P2 零位换算控制；V/H 切换动作、B 切换抱闸。
用途：检查完整外观、质量分配、关节连接和旋转方向，等待人工确认后再进入下一步。
参考：robot_description/mujoco/p1_reconfigurable.xml
来源：raw_model/Body Design 11.03.2026/Body Design 1.SLDASM

完整保留与优化范围
- 1,353 个未抑制叶零件实例全部保留：1,313 个可见，40 个隐藏参考。
- 隐藏参考包括 4 个重叠电机、1 套电池组的 30 个零件、6 个旧手臂零件。
  仿真 XML 保留在默认关闭的 geom group 5；不计质量，也不参与碰撞。
  网页副本移除这 40 个组件对应的 44 个 geom，以免 COM 开关强制恢复透明度。
- 原 CAD 的 2 个已抑制皮带实例没有活动几何，未重新启用，名称记录在 ../data/component_manifest.json。
- 可见外壳、电子件、线束、螺钉、轴承、轮组、传动件和手爪均保留。
- 每个独立连通结构分别减面；3,204 个连通结构全部保留。
  保留边界、拓扑与封闭性，无法通过检查的结构使用原网格。
  双向采样表面最大偏差 0.07953 mm；这是采样结果，并非严格的全表面误差上界。
- 原始独立三角面 5,824,400；优化后的可视三角面 2,316,902。
  按实际可见实例计：14,623,003 -> 5,652,935，减少 61.34%。
- 可视网格使用带折角法线的索引二进制 MuJoCo MSH，最多 80,000 面一块。
  255 个可视资源 + 264 个独立碰撞资源，共 519 个网格文件。
  网格文件总大小：291,242,176 -> 81,574,846 字节，减少约 72%。
- 模型单位为米；保留 CAD 零件级颜色。源 STL 不含 CAD 贴图或面级外观。
- 2026-11-09 减面只调整碰撞掩码、网格和显示数据；后续质量修正见下方当前口径。

实测渲染
- MuJoCo 3.11.0，RTX 5080 Laptop GPU，1200 x 900，同一相机和显示设置。
- 90 帧计时，中位单帧：10.858 ms -> 6.500 ms，约快 1.67 倍。
- 加载编译：2.456 s -> 1.383 s；编译网格顶点：9,353,126 -> 2,095,235。
- 计时不含物理步进；实际交互帧率还会受窗口大小、视角、标签和仿真负载影响。
- 已核对实际 MuJoCo GPU 输出的全机、背面、侧面、手部和腿部图像。
  图形窗口内鼠标点击未单独测试；无窗口加载、控制逻辑和 GPU 渲染已测试。
- 详细记录：optimization_report.json；原始测量和对比图在 output/mesh_optimization_20261109/。

碰撞修复
- 原来地面和机器人同时为 contype=2 / conaffinity=1，互相不匹配，地面接触失效。
  现已将地面修正为 contype=1 / conaffinity=2；机器人仍为 2 / 1。
- 所有可视 geom 均为 contype=0 / conaffinity=0；不直接用减面外观参与碰撞。
- 原有 1,370 个碰撞 geom 的名称、CAD 零位装配位置和接触参数保留；电池的
  碰撞属于 battery，三台腿部电机及转接件的碰撞统一属于对应 hip，并随该 hip 运动。
  每个碰撞资源保留对应原网格块的凸包，降低资源大小与加载量。
- 接触范围仍为机器人与地面；尚未进行精细自碰撞配置。
- 下移底座 30 mm 检查得到 4 个初始地面接触；随后 1,000 步（1 s）动力学无数值警告。
  此检查用于接触和数值稳定性，不代表已完成整机平衡控制。

质量口径（2026-11-15 用户修正）
- 可见装配计重，隐藏参考全部排除；总质量 25.500000000 kg。
- base_link=2.000 kg、body_middle=3.500 kg、body_front=2.000 kg；这些本体
  质量采用原备份的归属规则；battery 固定在 body_front 下，整套=2.000 kg。
- 每条腿的 hip=2.000 kg，包含三台电机及配套转接件，整组计重一次。
  三台电机的外观、碰撞、质量归属一致；机身和 upper_leg 不包含这三台腿部电机。
  此次只同步几何归属，不重新分配已校准质量，也不新增或重复叠加电机质量。
- 原大腿 upper_leg + knee_crank + pushrod 合计 0.300 kg；
  lower_leg + aux_wheel + wheel 合计 0.750 kg，与用户备份一致。
- 每侧手臂 arm_link / wrist_link / hand_link 分别为 0.900 / 0.450 / 0.550 kg。
- 机身和电池的目标质量按组内 CAD 零件质量比例分配；其他固定件保留原校准质量。
  29 个原 link 的 inertial pos 与原模型逐项一致，新电池使用自己的 CAD 质心。
  四个 lower_leg 拆出辅助轮已有的质量与惯量，合计质量、零位质心和惯量保持。
  除三段机身和四个拆分小腿外，其余 26 个原 link 的 inertial 逐项复制备份。
  使用显式 inertial，inertiafromgeom=false。
- 原始可见 CAD 质量 19.249003950 kg；全部叶零件 22.525386407 kg，
  与 SolidWorks 整体属性相差约 0.955 mg，未人为补重。
- 六个手臂电机使用 CAD 保存的质量/质心/惯量覆盖值。
- 四个 REF-J0 适配件和一根风扇线没有实体质量/覆盖值；几何保留，
  这些零件保留原有零质量记录，没有额外虚构质量。
- Edge Fixture 使用装配引用的 70 mm 配置属性。
详情：../data/inertial_sources.json、../data/component_manifest.json；这不是重新实测的整机质量。
复现质量修正（需要保留 output/ 中的原生 CAD 导出和原校准备份）：
  python xml_model/scripts/recalibrate_mass.py
  python xml_model/scripts/build_rl.py
  python xml_model/scripts/validate_model.py
  python xml_model/scripts/validate_rl.py
  python xml_model/scripts/build_web_viewer.py
网页交付包：output/web_viewer_20261109/p2_web_viewer.zip（完整模型，机械优先用）；
以及 p2_rl_web_viewer.zip（RL 碰撞版）。两包的质量和原 link 质心一致。

关节与电机（保持不变）
- 33 个原 body + 1 个固定 battery + 4 个被动 aux_wheel，共 38 个实体 body；
  36 个 hinge、floating_base；nq=43、nv=42，24 路力矩输入。
  四个 aux_wheel_spin 使用 CAD 同心配合的轮轴，无驱动、无限位、零关节阻尼和摩擦损失。
  原有关节名称及相对顺序保持；新增自由度导致后续索引变化，data/control_map.json 已更新。
- 与 P1 保持 joint 名称、遍历顺序和 actuator 顺序。
- 四条腿均保留 hip swing / thigh pitch / knee motor / wheel spin。
  八个被动关节按原有 +q / -q 耦合；四连杆长边 240 mm，短边 40 mm。
- 两个机身折叠关节默认抱闸，折叠电机 group 1 默认禁用。
- 两侧手臂各三轴；手爪和传动完整显示，没有新增手指、皮带或齿轮独立动力学。
- 初姿是新 CAD 保存姿态，CAD +Y 向上转为 MuJoCo +Z；正角按 axis 右手规则，单位 rad。
  旧版动作角度和零位偏置仍需人工复核。
- 未新增机械限位、摩擦、阻尼或转子惯量。
- 电机按 model_evaluation/motors.txt：2 台 RH-17、12 台 DM6248P、
  4 台 M3508 P19+C620、6 台 DM4340P；额定数据、限幅、gear 和控制映射保持不变。
详情：../data/joint_sources.json、../data/control_map.json。

显示分组与验证
- 2：完整可见结构；3：碰撞检查层（默认关闭）；5：默认关闭的 CAD 隐藏参考。
  网页副本中没有 group 5 参考几何。
- find_angle.py：B 切换抱闸；Backspace 复位；V/H 执行动作；J 记录力矩。
- 原有关节轴/连接/范围、body 变换、阻尼、约束和电机参数保持；
  新增四个辅助轮转轴，轮子现有的外观、碰撞和质量随新子 link 运动。
- 两份网页包已实测反复切换 COM/惯量，隐藏参考不会再次出现。
- 36 组四连杆姿态闭合检查通过，最大端点误差约 2.56e-14 m。
- 1,353 个实例编译后包围盒逐一与 CAD 核对，最大偏差 0.06343 mm。
- 143 个源 CAD 文件和旧版 P1 XML 哈希未变。
- 详细验证见 validation_report.json。

备份与复现
- 原版 XML、264 个完整原始 STL 及元数据：output/mesh_optimization_20261109/baseline/。
  该备份的 XML 已修复地面掩码；修复前原 XML 为同级 original_before_collision_fix.xml。
- CAD 导出和初始建模脚本：output/complete_model_20261109/。
- 本次减面、碰撞、对比、发布脚本和详细审计：output/mesh_optimization_20261109/。
  原始完整网格没有删除。正式 meshes/ 仅放当前 XML 使用的文件。
