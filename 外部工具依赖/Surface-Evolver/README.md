# Surface Evolver 外部工具依赖

本目录收编 Ken Brakke 开发的 Surface Evolver（表面演化器）配套命令脚本与数据文件，供 Plateau 角泡沫网格验证线复现使用。版权归原作者（www.susqu.edu/brakke），本项目仅作验证环境依赖保存，脚本内标注版本 Surface Evolver 2.40。

| 文件 | 类型 | 用途 |
| --- | --- | --- |
| `foamface.cmd` | 命令脚本 | 识别完整泡沫胞面与三重边，给出最小面面积、最小三重边长与多边形签名（2008-06-24） |
| `foamface_jvx.cmd` | 命令脚本 | 将胞面导出为 JavaView 的 `.jvx` 可视化文件，内含 `detorus` 不可逆变换 |
| `wetfoam2.cmd` | 命令脚本 | 将干泡沫转为带 Plateau 边界体的湿泡沫，替代旧版 `wetfoam.cmd`（2010-09-15 修订） |
| `popstr.fe` | 数据文件 | `STRING` 弦模型顶点弹出测试样例，四固定角点、一活动中心点与四条边 |

`.cmd` 为 Evolver 自有命令脚本，与 Windows 批处理同扩展名而语法无关；`.fe` 为其数据文件格式。

关联验证线：第 2183、2191、2194 号 Plateau 角与泡沫网格判据注记。运行 `foamface_jvx` 前须先存盘，脚本中的 `detorus` 会不可逆改变曲面。

原 `fe/` 目录已并入本目录；`fe/` 现保留为空目录占位，便于追溯。
