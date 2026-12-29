"""路线2 泛癌空间生态位图谱：跨癌种单细胞—空间整合、保守/特异生态位鉴定与 TNBC 重点拆解。

模块划分
    data       公开数据下载（GEO/GDC/cBioPortal/10x）、bulk 队列、空间数据、清单管理
    analysis   跨癌种图谱整合、保守/特异生态位、保守度评分、配受体比较、细胞注释
    modeling   生态位风险评分、生存分析、ICB 响应评估
    reporting  统一作图

设计约束
    仅使用公开观测数据，输出一律为关联性统计量；
    scanpy / harmonypy / scvi / squidpy 等重型依赖在函数内部懒加载，模块导入不因缺依赖失败。
"""

__version__ = "0.1.0"
__all__ = ["config", "io_utils", "logging_utils"]
