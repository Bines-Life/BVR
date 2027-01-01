"""BVR 的公开异常层级，全部继承自 ``Exception``喵。

调用方可以按基类捕获一大类错误，也可以细到某个具体子类；别在本模块外
乱加新的异常类型啦，统一挂在这棵树上不好吗。"""


class BvrError(Exception):
    """BVR 所有预期内失败的基类，用来和真正的程序 bug 区分开喵。"""


class PipelineCancelledError(BvrError):
    """联合分轨转写任务在工程发布前被取消。"""


class PairSeparationError(BvrError):
    """分离结果不可用或无法可靠对齐双路波形。"""


class AudioLoadError(BvrError):
    """输入无法被解码成音频时抛出喵。"""


class ModelError(BvrError):
    """本地模型缺失、损坏或不可用时抛出喵。"""


class ModelChecksumError(ModelError):
    """下载的模型 SHA-256 与锁定的摘要不一致时抛出喵。"""


class ModelUnavailableError(ModelError):
    """模型不存在且自动下载被关闭时抛出喵。"""


class GalleryError(BvrError):
    """声纹库相关失败的基类喵。"""


class ModelMismatchError(GalleryError):
    """声纹库与当前 embedding 模型不兼容时抛出喵。"""


class ProfileExistsError(GalleryError):
    """档案已存在且未要求替换时抛出喵。"""


class ProfileNotFoundError(GalleryError):
    """请求的说话人档案不存在时抛出喵。"""


class CalibrationError(BvrError):
    """校准输入格式不对，或算不出可用阈值时抛出喵。"""


class EnrollmentError(BvrError):
    """注册音频不足、前后不一致或无法使用时抛出喵。"""
